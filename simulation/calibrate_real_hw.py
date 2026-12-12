# -*- coding: utf-8 -*-
"""
Step 1: Real 1000 Hz Hardware System Identification & Calibrated Twin Verification.

Uses:
  1. 1000 Hz COM8 binary telemetry (scratch/phase2_hw/*.csv, scratch/hw_r5_lqr_then_nn.csv)
     for high-SNR open-loop motor/gearbox/pendulum identification and held-out validation.
  2. Manual hands-off self-lock logs (log/telemetry_20261116_184550.csv)
     for potentiometer static friction cone width and empirical discrete ADC step-jump noise.
  3. Optional macro sanity checks on historical 20 Hz (50 ms) LQR logs (Gowin/logs).

Evaluates coupled 2-DOF Karnopp stiction physics, anti-fake-gluing inertial breakaway,
held-out 35 ms trajectory RMSE vs legacy twins, and dwell-aware SustainLock metrics.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SIM_DIR)
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from nn_env import FurutaTorchEnv, apply_hw_friction_comp, compute_sustain_lock_metrics
from train_nn_ctrl import MLPControllerQ88


def extract_manual_lock_stats(manual_csv: str) -> Dict[str, object]:
    """Extract hands-off static lock equilibrium range and discrete 10-bit ADC jump PMF."""
    df = pd.read_csv(manual_csv)
    adc = df["raw_adc"].values.astype(np.float64)
    pc = df["pulse_cnt"].values.astype(np.float64)
    al = df["alpha_deg_precise"].values.astype(np.float64)

    still_p = (np.abs(np.diff(pc, prepend=pc[0])) == 0) & (adc >= 3100) & (adc <= 3300)
    m = still_p.astype(np.int32)
    d = np.diff(np.concatenate(([0], m, [0])))
    s_idx = np.where(d == 1)[0]
    e_idx = np.where(d == -1)[0]

    holds: List[Dict[str, float]] = []
    residuals: List[float] = []
    for s, e in zip(s_idx, e_idx):
        cs, ce = s + 25, e - 25
        if ce - cs < 40:
            continue
        sa = adc[cs:ce]
        med4 = round(float(np.median(sa)) / 4.0) * 4.0
        sa_core = sa[np.abs(sa - med4) <= 16.0]
        if len(sa_core) < max(40, int(0.85 * len(sa))):
            continue
        residuals.extend((sa_core - med4).tolist())
        holds.append({
            "alpha_deg": float(np.mean(al[cs:ce])),
            "median_adc": float(np.median(sa_core)),
            "mean_adc": float(np.mean(sa_core)),
            "std_counts": float(np.std(sa_core)),
            "samples": int(len(sa_core)),
        })

    # Bin residuals in units of 10-bit LSB (4 counts in 12-bit scale) into [-3..+3]
    res_arr = np.asarray(residuals, dtype=np.float64)
    lsb_offsets = np.clip(np.round(res_arr / 4.0).astype(np.int32), -3, 3)
    counts_sym = np.zeros(7, dtype=np.float64)
    for k in range(-3, 4):
        counts_sym[k + 3] = float(np.sum(lsb_offsets == k))
    # Symmetrize around 0 to avoid baking single-session rounding asymmetry into domain noise
    sym = 0.5 * (counts_sym + counts_sym[::-1])
    probs = sym / max(1.0, float(np.sum(sym)))

    meds = [h["median_adc"] for h in holds]
    return {
        "n_clean_holds": len(holds),
        "median_adc_min": float(min(meds)) if meds else 3196.0,
        "median_adc_max": float(max(meds)) if meds else 3196.0,
        "adc_jump_probs_neg3_to_pos3": [round(float(p), 4) for p in probs],
        "holds": holds,
    }


def collect_1000hz_windows(paths: List[str], horizon: int = 35, stride: int = 25) -> List[Tuple]:
    """Collect clean contiguous 1000 Hz trajectory windows without wrap/dropouts."""
    wins: List[Tuple] = []
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        du = np.diff(df["uptime_ms"].values, prepend=df["uptime_ms"].values[0] - 1)
        th = np.radians(df["theta_deg"].values)
        al = np.radians(df["alpha_deg"].values)
        pwm = df["pwm"].values.astype(np.float64)
        fsm = df["fsm"].values
        th_step = np.diff(th, prepend=th[0])
        for t in range(15, len(df) - horizon - 15, stride):
            if fsm[t] < 1 or np.any(du[t - 10 : t + horizon + 10] != 1):
                continue
            if np.any(np.abs(th_step[t - 5 : t + horizon + 5]) > 0.25):
                continue
            vth0 = (np.mean(th[t + 1 : t + 6]) - np.mean(th[t - 5 : t])) / 0.0055
            vth1 = (np.mean(th[t + horizon + 1 : t + horizon + 6]) - np.mean(th[t + horizon - 5 : t + horizon])) / 0.0055
            val0 = (al[t + 8] - al[t - 8]) / 0.016
            val1 = (al[t + horizon + 8] - al[t + horizon - 8]) / 0.016
            th0 = float(np.mean(th[t - 2 : t + 3]))
            th1 = float(np.mean(th[t + horizon - 2 : t + horizon + 3]))
            al0 = float(al[t])
            al1 = float(al[t + horizon])
            wins.append((th0, float(vth0), al0, float(val0), th1, float(vth1), al1, float(val1), pwm[t : t + horizon]))
    return wins


def _rollout_windows_rmse(
    wins: List[Tuple],
    device: torch.device,
    J1: float,
    km_scale: float,
    b1: float,
    tau_c_kin: float,
    tau_c_static_ratio: float,
    v_dead: float,
    tau_p_c: float,
    bias_rad: float = 0.007,
) -> Dict[str, float]:
    """Evaluate open-loop 35 ms trajectory RMSE across real hardware windows."""
    th0 = torch.tensor([w[0] for w in wins], device=device, dtype=torch.float32)
    vth0 = torch.tensor([w[1] for w in wins], device=device, dtype=torch.float32)
    al0 = torch.tensor([w[2] for w in wins], device=device, dtype=torch.float32)
    val0 = torch.tensor([w[3] for w in wins], device=device, dtype=torch.float32)
    th1 = torch.tensor([w[4] for w in wins], device=device, dtype=torch.float32)
    vth1 = torch.tensor([w[5] for w in wins], device=device, dtype=torch.float32)
    al1 = torch.tensor([w[6] for w in wins], device=device, dtype=torch.float32)
    val1 = torch.tensor([w[7] for w in wins], device=device, dtype=torch.float32)
    pwm_seq = torch.tensor(np.array([w[8] for w in wins]), device=device, dtype=torch.float32)

    L1, l2, m2, Jp, b2, g = 0.152, 0.075, 0.090, 0.000600, 0.00015, 9.81
    J0 = J1 + m2 * L1 * L1
    m12_c = m2 * L1 * l2
    km = (0.150 / 4.0) * km_scale
    b_emf = (0.150 * 0.150 / 4.0) * km_scale
    tau_c_stat = tau_c_kin * tau_c_static_ratio

    with torch.no_grad():
        al = al0.clone()
        da = val0.clone()
        th = th0 - bias_rad
        dth = vth0.clone()
        pwm_prev = pwm_seq[:, 0].clone()
        for t in range(pwm_seq.shape[1]):
            pc = apply_hw_friction_comp(pwm_seq[:, t], enable_comp=True, mode="legacy_steep")
            peff = 0.90 * pc + 0.10 * pwm_prev
            pwm_prev = pc
            vm = (peff / 1000.0) * 12.0
            veff = torch.where(vm > v_dead, vm - v_dead, torch.where(vm < -v_dead, vm + v_dead, torch.zeros_like(vm)))
            dt = 0.0005
            for _ in range(2):
                sin_th = torch.sin(th)
                cos_th = torch.cos(th)
                sin_2th = torch.sin(2.0 * th)
                tc_eff = tau_c_kin + (tau_c_stat - tau_c_kin) * torch.exp(-((da / 0.08) ** 2))
                tau_m = km * veff - b_emf * da
                tau_p_f = tau_p_c * torch.tanh(dth / 0.015) if tau_p_c > 0.0 else 0.0
                f2 = m2 * g * l2 * sin_th + 0.5 * Jp * sin_2th * (da ** 2) - b2 * dth - tau_p_f
                f1 = tau_m - b1 * da - tc_eff * torch.tanh(da / 0.020) - Jp * sin_2th * da * dth + m12_c * sin_th * (dth ** 2)
                m11 = J0 + Jp * (sin_th ** 2)
                m12 = m12_c * cos_th
                m22 = Jp
                det = m11 * m22 - m12 * m12
                dda = (m22 * f1 - m12 * f2) / det
                ddth = (-m12 * f1 + m11 * f2) / det
                al = al + dt * da
                da = da + dt * dda
                th = th + dt * dth
                dth = dth + dt * ddth

        rms_al = math.degrees(float(torch.sqrt(torch.mean((al - al1) ** 2)).item()))
        rms_da = float(torch.sqrt(torch.mean((da - val1) ** 2)).item())
        rms_th = math.degrees(float(torch.sqrt(torch.mean((th + bias_rad - th1) ** 2)).item()))
        rms_dth = float(torch.sqrt(torch.mean((dth - vth1) ** 2)).item())
    return {"rms_al_deg": rms_al, "rms_da_rad_s": rms_da, "rms_th_deg": rms_th, "rms_dth_rad_s": rms_dth}


def fit_gearbox_parameters(train_wins: List[Tuple], device: torch.device) -> Dict[str, float]:
    """Identify calibrated J1, km_scale, b1, tau_c_kin, tau_c_static_ratio, v_dead via bounded BPTT."""
    th0 = torch.tensor([w[0] for w in train_wins], device=device, dtype=torch.float32)
    vth0 = torch.tensor([w[1] for w in train_wins], device=device, dtype=torch.float32)
    al0 = torch.tensor([w[2] for w in train_wins], device=device, dtype=torch.float32)
    val0 = torch.tensor([w[3] for w in train_wins], device=device, dtype=torch.float32)
    th1 = torch.tensor([w[4] for w in train_wins], device=device, dtype=torch.float32)
    vth1 = torch.tensor([w[5] for w in train_wins], device=device, dtype=torch.float32)
    al1 = torch.tensor([w[6] for w in train_wins], device=device, dtype=torch.float32)
    val1 = torch.tensor([w[7] for w in train_wins], device=device, dtype=torch.float32)
    pwm_seq = torch.tensor(np.array([w[8] for w in train_wins]), device=device, dtype=torch.float32)

    p_J1 = torch.tensor(math.log(0.0033), device=device, requires_grad=True)
    p_km = torch.tensor(math.log(1.30), device=device, requires_grad=True)
    p_b1 = torch.tensor(math.log(0.025), device=device, requires_grad=True)
    p_tc = torch.tensor(math.log(0.045), device=device, requires_grad=True)
    p_ex = torch.tensor(math.log(0.010), device=device, requires_grad=True)
    p_vd = torch.tensor(0.16, device=device, requires_grad=True)
    bias_rad = 0.007  # empirical ~0.40 deg static offset measured on balanced runs

    opt = torch.optim.Adam([p_J1, p_km, p_b1, p_tc, p_ex, p_vd], lr=0.025)
    L1, l2, m2, Jp, b2, g = 0.152, 0.075, 0.090, 0.000600, 0.00015, 9.81
    m12_c = m2 * L1 * l2

    for _ in range(90):
        opt.zero_grad()
        J1 = torch.exp(p_J1).clamp(0.00145, 0.0050)
        km_s = torch.exp(p_km).clamp(0.70, 1.80)
        b1 = torch.exp(p_b1).clamp(0.005, 0.060)
        tc_kin = torch.exp(p_tc).clamp(0.015, 0.100)
        tc_stat = tc_kin + torch.exp(p_ex).clamp(0.002, 0.030)
        vd = p_vd.clamp(0.08, 0.35)
        J0 = J1 + m2 * L1 * L1
        km = (0.150 / 4.0) * km_s
        b_emf = (0.150 * 0.150 / 4.0) * km_s

        al = al0.clone()
        da = val0.clone()
        th = th0 - bias_rad
        dth = vth0.clone()
        pwm_prev = pwm_seq[:, 0]
        for t in range(pwm_seq.shape[1]):
            pc = apply_hw_friction_comp(pwm_seq[:, t], enable_comp=True, mode="legacy_steep")
            peff = 0.90 * pc + 0.10 * pwm_prev
            pwm_prev = pc
            vm = (peff / 1000.0) * 12.0
            veff = torch.where(vm > vd, vm - vd, torch.where(vm < -vd, vm + vd, torch.zeros_like(vm)))
            dt = 0.0005
            for _ in range(2):
                sin_th = torch.sin(th)
                cos_th = torch.cos(th)
                sin_2th = torch.sin(2.0 * th)
                tc_eff = tc_kin + (tc_stat - tc_kin) * torch.exp(-((da / 0.08) ** 2))
                tau_m = km * veff - b_emf * da
                f2 = m2 * g * l2 * sin_th + 0.5 * Jp * sin_2th * (da ** 2) - b2 * dth
                f1 = tau_m - b1 * da - tc_eff * torch.tanh(da / 0.020) - Jp * sin_2th * da * dth + m12_c * sin_th * (dth ** 2)
                m11 = J0 + Jp * (sin_th ** 2)
                m12 = m12_c * cos_th
                m22 = Jp
                det = m11 * m22 - m12 * m12
                dda = (m22 * f1 - m12 * f2) / det
                ddth = (-m12 * f1 + m11 * f2) / det
                al = al + dt * da
                da = da + dt * dda
                th = th + dt * dth
                dth = dth + dt * ddth

        # Arm-dominant trajectory fit + gentle physical prior so J1/km don't drift unboundedly
        loss = (
            120.0 * torch.mean((al - al1) ** 2)
            + 6.0 * torch.mean((da - val1) ** 2)
            + 12.0 * torch.mean((th + bias_rad - th1) ** 2)
            + 0.15 * torch.mean((dth - vth1) ** 2)
            + 0.02 * ((J1 - 0.0033) / 0.001) ** 2
        )
        loss.backward()
        opt.step()

    tc_val = float(torch.exp(p_tc).clamp(0.015, 0.100).item())
    tc_stat_val = tc_val + float(torch.exp(p_ex).clamp(0.002, 0.030).item())
    return {
        "J1_nom": round(float(torch.exp(p_J1).clamp(0.00145, 0.0050).item()), 5),
        "motor_gain_nom": round(float(torch.exp(p_km).clamp(0.70, 1.80).item()), 4),
        "b1_nom": round(float(torch.exp(p_b1).clamp(0.005, 0.060).item()), 4),
        "tau_c_nom": round(tc_val, 4),
        "tau_c_static_ratio": round(tc_stat_val / max(1e-6, tc_val), 3),
        "v_dead_nom": round(float(p_vd.clamp(0.08, 0.35).item()), 3),
    }


def run_step1_physics_tests(calib: Dict[str, object], device: torch.device) -> Dict[str, object]:
    """Run coupled 2-DOF stiction, anti-fake-gluing, and dwell-aware closed-loop sanity checks."""
    phys = calib["fitted_physics"]
    jump_probs = tuple(calib["manual_lock"]["adc_jump_probs_neg3_to_pos3"])
    common_kw = dict(
        device=str(device),
        profile="real_hw_2026",
        J1_nom=phys["J1_nom"],
        motor_gain_nom=phys["motor_gain_nom"],
        b1_nom=phys["b1_nom"],
        tau_c_nom=phys["tau_c_nom"],
        tau_c_static_ratio=phys["tau_c_static_ratio"],
        tau_p_c_nom=0.00072,
        empirical_adc_jump=True,
        adc_jump_probs=jump_probs,
    )

    # Test 1: Hands-off static friction cone holds 5000 ms cleanly at motor=0
    env1 = FurutaTorchEnv(batch_size=3, domain_rand=False, **common_kw)
    init1 = torch.tensor([
        [0.0, 0.0, math.radians(-0.40), 0.0],
        [0.0, 0.0, math.radians(0.00), 0.0],
        [0.0, 0.0, math.radians(+0.40), 0.0],
    ], device=device)
    env1.reset(init_state=init1)
    u_zero = torch.zeros(3, device=device)
    for _ in range(5000):
        env1.step(u_zero)
    locked_5s_ok = bool(
        torch.all(env1.last_stick_arm).item()
        and torch.all(env1.last_stick_pend).item()
        and float(torch.max(torch.abs(env1.state[:, 3])).item()) == 0.0
    )

    # Test 2a/2b: Zero fake gluing - inside cone (0.2deg) breaks stiction on kick; outside cone (1.8deg) falls under gravity
    env2 = FurutaTorchEnv(batch_size=2, domain_rand=False, **common_kw)
    init2 = torch.tensor([
        [0.0, 0.0, math.radians(0.20), 0.0],  # receives kick
        [0.0, 0.0, math.radians(1.80), 0.0],  # outside cone, motor=0 -> falls under gravity
    ], device=device)
    env2.reset(init_state=init2)
    u_test = torch.tensor([250.0 * 2560.0 / 1000.0, 0.0], device=device)
    kick_broke_pend_stiction = False
    for step_idx in range(180):
        env2.step(u_test)
        if step_idx == 39:
            kick_broke_pend_stiction = bool(abs(float(env2.state[0, 3].item())) > 0.15 and not bool(env2.last_stick_pend[0].item()))
    gravity_fell_outside_cone = bool(abs(math.degrees(float(env2.state[1, 2].item()))) > 3.0 and not bool(env2.last_stick_pend[1].item()))

    # Test 3: Evaluate legacy mlp_ctrl_q88.pt under calibrated real_hw_2026 variants using true dwell metrics
    ckpt_path = os.path.join(SIM_DIR, "mlp_ctrl_q88.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = MLPControllerQ88().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    closed_loop_audit = {}
    for variant_name, notch_flag, dz_flag, fmode in [
        ("legacy_notchT_steep", True, True, "legacy_steep"),
        ("no_notch_no_dz_steep", False, False, "legacy_steep"),
        ("no_notch_no_dz_mute_only", False, False, "mute_only"),
    ]:
        env_cl = FurutaTorchEnv(
            batch_size=4,
            domain_rand=False,
            use_nn_notch=notch_flag,
            use_theta_deadzone=dz_flag,
            fric_comp_mode=fmode,
            **{k: v for k, v in common_kw.items() if k not in ("tau_p_c_nom",)},
            tau_p_c_nom=0.00072,
        )
        init_cl = torch.zeros((4, 4), device=device)
        init_cl[:, 2] = 0.015
        obs = env_cl.reset(init_state=init_cl, target_alpha=torch.zeros(4, device=device))
        env_cl.theta_zero_bias = torch.tensor([-0.015, 0.000, +0.007, +0.025], device=device)  # covers 3180..3220
        pwms, das, ths = [], [], []
        with torch.no_grad():
            for t in range(4000):
                u = model.forward_bit_exact_gpu(obs["x_q88"]).reshape(-1)
                obs, pwm_c = env_cl.step(u)
                if t >= 1000:
                    pwms.append(pwm_c.cpu().numpy())
                    das.append(env_cl.state[:, 1].cpu().numpy())
                    ths.append(np.degrees(env_cl.state[:, 2].cpu().numpy()))
        pwms_arr = np.asarray(pwms)
        das_arr = np.asarray(das)
        ths_arr = np.asarray(ths)
        per_env = [compute_sustain_lock_metrics(pwms_arr[:, i], das_arr[:, i]) for i in range(4)]
        closed_loop_audit[variant_name] = {
            "mean_quiet_pct": round(float(np.mean([m["quiet_pct"] for m in per_env])), 2),
            "mean_sustain_200ms_pct": round(float(np.mean([m["sustain_200ms_pct"] for m in per_env])), 2),
            "max_lock_streak_ms": round(float(np.max([m["max_lock_streak_ms"] for m in per_env])), 1),
            "mean_cross14_hz": round(float(np.mean([m["cross14_hz"] for m in per_env])), 1),
            "th_std_deg": round(float(np.mean(np.std(ths_arr, axis=0))), 2),
        }

    return {
        "manual_5s_hands_off_lock_passed": locked_5s_ok,
        "kick_breaks_pend_stiction_passed": kick_broke_pend_stiction,
        "gravity_falls_outside_cone_passed": gravity_fell_outside_cone,
        "legacy_nn_audit_on_real_hw": closed_loop_audit,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manual_csv = os.path.join(ROOT_DIR, "log", "telemetry_20261116_184550.csv")
    print(f"Running Step 1 calibration & verification on {device}...")

    manual_stats = extract_manual_lock_stats(manual_csv)
    print(
        f"[Manual Self-Lock] {manual_stats['n_clean_holds']} clean holds | "
        f"med ADC range=[{manual_stats['median_adc_min']:.0f}, {manual_stats['median_adc_max']:.0f}] | "
        f"jump PMF(-3..+3 10b-LSB)={manual_stats['adc_jump_probs_neg3_to_pos3']}"
    )

    train_paths = [
        os.path.join(ROOT_DIR, "scratch", "phase2_hw", "hw_p2_lqr_baseline.csv"),
        os.path.join(ROOT_DIR, "scratch", "phase2_hw", "hw_p2_lqr_then_nn_0.csv"),
    ]
    val_paths = [
        os.path.join(ROOT_DIR, "scratch", "phase2_hw", "hw_p2_step45_settled.csv"),
    ]
    train_wins = collect_1000hz_windows(train_paths, horizon=35, stride=25)
    val_wins = collect_1000hz_windows(val_paths, horizon=35, stride=30)
    rng = np.random.default_rng(42)
    train_sub = [train_wins[i] for i in rng.choice(len(train_wins), size=min(900, len(train_wins)), replace=False)]
    val_sub = [val_wins[i] for i in rng.choice(len(val_wins), size=min(450, len(val_wins)), replace=False)]
    print(f"[1000 Hz Windows] train={len(train_sub)}, held-out val(step45)={len(val_sub)}")

    fitted = fit_gearbox_parameters(train_sub, device)
    print(f"[Fitted Gearbox Physics] {fitted}")

    # Held-out RMSE comparison: Legacy Nominal vs Legacy COM8 vs Calibrated Real-HW Twin
    rmse_legacy_nom = _rollout_windows_rmse(val_sub, device, J1=0.00145, km_scale=1.0, b1=0.0025, tau_c_kin=0.0012, tau_c_static_ratio=1.0, v_dead=0.14, tau_p_c=0.0)
    rmse_legacy_com8 = _rollout_windows_rmse(val_sub, device, J1=0.00145, km_scale=1.15, b1=0.044, tau_c_kin=0.010, tau_c_static_ratio=1.0, v_dead=0.28, tau_p_c=0.0)
    rmse_real_hw = _rollout_windows_rmse(
        val_sub, device,
        J1=fitted["J1_nom"], km_scale=fitted["motor_gain_nom"], b1=fitted["b1_nom"],
        tau_c_kin=fitted["tau_c_nom"], tau_c_static_ratio=fitted["tau_c_static_ratio"],
        v_dead=fitted["v_dead_nom"], tau_p_c=0.00072,
    )
    print("\n=== Held-Out 35ms Trajectory RMSE Comparison (hw_p2_step45_settled.csv) ===")
    print(f"  Legacy Nominal   : {rmse_legacy_nom}")
    print(f"  Legacy COM8 Twin : {rmse_legacy_com8}")
    print(f"  Step1 Real-HW    : {rmse_real_hw}")

    calib = {
        "manual_lock": {k: v for k, v in manual_stats.items() if k != "holds"},
        "fitted_physics": fitted,
        "tau_p_c_nom": 0.00072,
        "max_zero_bias_rad": 0.038,
        "heldout_rmse": {
            "legacy_nominal": rmse_legacy_nom,
            "legacy_com8": rmse_legacy_com8,
            "step1_real_hw": rmse_real_hw,
        },
    }
    tests = run_step1_physics_tests(calib, device)
    calib["physics_verification"] = tests
    print("\n=== Step 1 Physics & Integrity Verification ===")
    for k, v in tests.items():
        print(f"  {k}: {v}")

    # Macro check on historical Gowin/logs 20Hz Mode0 & Nov04 LQR if available
    mode0_hist = r"C:\Users\28399\Desktop\Gowin\Gowin\logs\tuning\runs\mode0_lock_v2_run2.csv"
    if os.path.exists(mode0_hist):
        d_m0 = pd.read_csv(mode0_hist)
        bal_m0 = d_m0[d_m0["state"] == 2]
        col_a = "alpha_deg_precise" if "alpha_deg_precise" in bal_m0 else "alpha_deg"
        m0_stats = compute_sustain_lock_metrics(
            bal_m0["pwm_duty"].values,
            np.diff(bal_m0[col_a].values, prepend=bal_m0[col_a].values[0]),
            dalpha_thresh=0.1,
            sample_dt_ms=50.0,
        )
        calib["historical_mode0_reference"] = {k: round(float(v), 2) if isinstance(v, float) else v for k, v in m0_stats.items()}
        print(f"\n[Historical Mode0 Macro Reference (50ms)] {calib['historical_mode0_reference']}")

    out_path = os.path.join(SIM_DIR, "real_hw_calib.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Step 1 calibration artifact to {out_path}")


if __name__ == "__main__":
    main()
