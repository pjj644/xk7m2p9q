"""
eval_nn_v2_bench.py - Step 2 Comprehensive Offline Benchmark & Legacy Comparison

Compares legacy 6-32-32-1 MLP (`simulation/mlp_ctrl_q88.pt`) vs Step 2 12-dim HardGRU+MLP
(`simulation/mlp_ctrl_v2_q88.pt`, strictly pure int64 execution matching Step 3 Verilog):
  1. 0° Steady Hold (domain_rand=True, ±2.2° bias, empirical ADC jumps)
  2. ±6° Capture & Settle
  3. +45° & +120° Mode-2 Target Ramps + Dwell
  4. Systematic ±2.2° Zero-Bias Sweep (-2.2° .. +2.2°)
  5. High-Spike ADC Noise Stress (1.5x nominal jump amplitude)
  6. Real Hardware Failed Phase-2 Initial Slices (hw_p2_lqr_then_nn_0.csv, hw_p2_step45_settled.csv)
  7. Bit-Exact Q8.8 Parity Audit (QAT vs pure int64 closed-loop 0 LSB check)
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SIM_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from simulation.nn_env import FurutaTorchEnv, compute_sustain_lock_metrics
from simulation.nn_v2_ctrl import (
    MultiScalePreprocQ88,
    StatefulMultiHorizonNNQ88,
    verify_q88_integer_parity,
)
from simulation.train_nn_ctrl import MLPControllerQ88
from simulation.train_nn_v2 import load_real_phase2_init_states, step_mode2_ramp


def _load_real_nn_failure_slices(device: str, max_n: int = 32) -> torch.Tensor:
    rows: List[np.ndarray] = []
    for fn in ("hw_p2_lqr_then_nn_0.csv", "hw_p2_step45_settled.csv"):
        path = os.path.join(_ROOT_DIR, "scratch", "phase2_hw", fn)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        sub = df[(df["fsm"] == 2) & (df["nn_en"] == True) & (df["theta_deg"].abs() < 10.0)]
        if len(sub) < 10:
            sub = df[(df["fsm"] == 2) & (df["theta_deg"].abs() < 10.0)]
        al = np.deg2rad((sub["alpha_deg"] - sub["target_deg"]).to_numpy(dtype=np.float32))
        dal = sub["dalpha_rad_s"].to_numpy(dtype=np.float32)
        th = np.deg2rad(sub["theta_deg"].to_numpy(dtype=np.float32))
        dth = sub["dtheta_rad_s"].to_numpy(dtype=np.float32)
        rows.append(np.stack([al, dal, th, dth], axis=-1))
    if not rows:
        pool = load_real_phase2_init_states(device)
        return pool[:max_n] if pool is not None else torch.zeros((max_n, 4), device=device)
    arr = np.concatenate(rows, axis=0)
    idx = np.linspace(0, len(arr) - 1, max_n, dtype=np.int64)
    return torch.tensor(arr[idx], dtype=torch.float32, device=device)


@torch.no_grad()
def _rollout_policy(
    controller: str,
    model_v1: Optional[MLPControllerQ88],
    model_v2: Optional[StatefulMultiHorizonNNQ88],
    batch: int,
    steps: int,
    init_state: torch.Tensor,
    final_tgt: torch.Tensor,
    eval_start: int,
    domain_rand: bool = True,
    fixed_bias_rad: Optional[float] = None,
    adc_noise_lsb: Optional[float] = None,
    fric_mode: str = "mute_only",
    seed: int = 202611,
) -> Dict[str, float]:
    env = FurutaTorchEnv(
        batch_size=batch,
        device="cpu",
        domain_rand=domain_rand,
        adc_noise_lsb=adc_noise_lsb,
        profile="real_hw_2026",
        fric_comp_mode=fric_mode,
    )
    torch.manual_seed(seed)
    obs = env.reset(init_state=init_state, target_alpha=final_tgt)
    env.applied_target_alpha = init_state[:, 0].clone()
    # Keep targets cleanly starting from 0 when step ramps start at 0
    if float(init_state[:, 0].abs().max()) < 0.3:
        env.applied_target_alpha.zero_()
    if fixed_bias_rad is not None:
        env.theta_zero_bias = torch.full((batch,), float(fixed_bias_rad))
        obs = env.get_observation()

    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    pre.reset(batch, torch.device("cpu"))
    h_i64 = torch.zeros(batch, 24, dtype=torch.int64)

    pws = np.zeros((steps, batch), dtype=np.float64)
    das = np.zeros((steps, batch), dtype=np.float64)
    ths = np.zeros((steps, batch), dtype=np.float64)
    als = np.zeros((steps, batch), dtype=np.float64)

    for t in range(steps):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, final_tgt)
        al_err_q16 = (env._last_alpha_meas - env.applied_target_alpha) * 17039.36
        if controller == "v1":
            obs_u = env._build_obs_from_cached()
            u_cmd = model_v1(obs_u["x_q88"]).squeeze(-1)
        else:
            xi = pre.step_int_exact(
                torch.floor(obs["theta_q16"]),
                torch.floor(obs["dtheta_q16"]),
                torch.floor(al_err_q16),
                torch.floor(obs["dalpha_ctrl_q16"]),
                torch.round(env.u_prev_q88),
            )
            u0_i64, _, h_i64 = model_v2.forward_step_int_exact(xi, h_i64)
            u_cmd = u0_i64.to(torch.float32)

        obs, p = env.step(u_cmd)
        pws[t] = p.numpy()
        das[t] = env.state[:, 1].numpy()
        ths[t] = env.state[:, 2].numpy()
        als[t] = (env.state[:, 0] - env.applied_target_alpha).numpy()

    w_pw = pws[eval_start:]
    w_da = das[eval_start:]
    w_th = ths[eval_start:]
    w_al = als[eval_start:]

    falls = float(np.mean(np.max(np.abs(ths), axis=0) > 0.5236)) * 100.0
    s100, s200, s500, cr, mean_str, max_str, true_l = [], [], [], [], [], [], []
    for b in range(batch):
        m = compute_sustain_lock_metrics(w_pw[:, b], w_da[:, b], pwm_thresh=14.0, dalpha_thresh=0.02, sample_dt_ms=1.0)
        s100.append(m["sustain_100ms_pct"])
        s200.append(m["sustain_200ms_pct"])
        s500.append(m["sustain_500ms_pct"])
        cr.append(m["cross14_hz"])
        mean_str.append(m["mean_lock_streak_ms"])
        max_str.append(m["max_lock_streak_ms"])
        true_l.append(m["true_lock_pct"])

    return {
        "fall_pct": falls,
        "th_std_deg": math.degrees(float(np.std(w_th))),
        "al_rms_deg": math.degrees(float(np.sqrt(np.mean(w_al ** 2)))),
        "true_lock_pct": float(np.mean(true_l)),
        "sustain_100ms_pct": float(np.mean(s100)),
        "sustain_200ms_pct": float(np.mean(s200)),
        "sustain_500ms_pct": float(np.mean(s500)),
        "mean_streak_ms": float(np.mean(mean_str)),
        "max_streak_ms": float(np.mean(max_str)),
        "best_env_streak_ms": float(np.max(max_str)),
        "cross14_hz": float(np.mean(cr)),
    }


def main() -> None:
    v1_path = os.path.join(_SIM_DIR, "mlp_ctrl_q88.pt")
    v2_path = os.path.join(_SIM_DIR, "mlp_ctrl_v2_q88.pt")

    m_v1 = MLPControllerQ88()
    ckpt1 = torch.load(v1_path, map_location="cpu", weights_only=False)
    m_v1.load_state_dict(ckpt1["model_state_dict"])
    m_v1.eval()

    m_v2 = StatefulMultiHorizonNNQ88()
    ckpt2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    m_v2.load_state_dict(ckpt2["state_dict"])
    m_v2.eval()
    fric_mode = ckpt2.get("fric_mode", "mute_only")

    # 1. Exact closed-loop QAT vs int64 parity verification on trained weights
    parity_rnd = verify_q88_integer_parity("cpu", n_vec=10000)
    env_p = FurutaTorchEnv(batch_size=16, device="cpu", domain_rand=True, profile="real_hw_2026", fric_comp_mode=fric_mode)
    torch.manual_seed(777)
    obs_p = env_p.reset(init_state=torch.zeros(16, 4), target_alpha=torch.zeros(16))
    pre_q = MultiScalePreprocQ88(); pre_q.reset(16, torch.device("cpu"))
    pre_i = MultiScalePreprocQ88(); pre_i.reset(16, torch.device("cpu"))
    h_q = m_v2.init_hidden(16, torch.device("cpu"))
    h_i = torch.zeros(16, 24, dtype=torch.int64)
    u_prev_i = torch.zeros(16, dtype=torch.int64)
    m_v2.set_qat(True)
    max_cl_u_diff = 0
    max_cl_h_diff = 0
    with torch.no_grad():
        for _ in range(500):
            # Feed identical exact integer inputs to both QAT float graph and pure int64 path
            th_i = torch.floor(obs_p["theta_q16"]).to(torch.int64)
            dth_i = torch.floor(obs_p["dtheta_q16"]).to(torch.int64)
            al_i = torch.floor(obs_p["alpha_err_ctrl_q16"]).to(torch.int64)
            dal_i = torch.floor(obs_p["dalpha_ctrl_q16"]).to(torch.int64)
            obs_i_f = {k: v.to(torch.float32) for k, v in zip(["theta_q16", "dtheta_q16", "alpha_err_ctrl_q16", "dalpha_ctrl_q16"], [th_i, dth_i, al_i, dal_i])}
            xq = pre_q.step_qat(obs_i_f, u_prev_i.to(torch.float32))
            xi = pre_i.step_int_exact(th_i, dth_i, al_i, dal_i, u_prev_i)
            uq, _, h_q, _ = m_v2.forward_step(xq, h_q, False)
            ui, _, h_i = m_v2.forward_step_int_exact(xi, h_i)
            max_cl_u_diff = max(max_cl_u_diff, int((torch.round(uq).to(torch.int64) - ui).abs().max()))
            max_cl_h_diff = max(max_cl_h_diff, int((torch.round(h_q).to(torch.int64) - h_i).abs().max()))
            u_prev_i = ui
            obs_p, _ = env_p.step(ui.to(torch.float32))
    print(f"[Parity Trained Model] random_u0={parity_rnd['max_u0_diff_lsb']} LSB, closed_loop_500ms_u0={max_cl_u_diff} LSB, h={max_cl_h_diff} LSB")
    assert max_cl_u_diff == 0 and max_cl_h_diff == 0

    scenarios: List[Tuple[str, Dict]] = []
    # Scen 1: 0 deg settled hold
    s_set = torch.zeros(32, 4)
    s_set[:, 2] = torch.linspace(-0.025, 0.025, 32)
    s_set[:, 0] = torch.linspace(-0.02, 0.02, 32)
    scenarios.append(("0deg_settled", dict(batch=32, steps=4000, init_state=s_set, final_tgt=torch.zeros(32), eval_start=600)))

    # Scen 2: +-6 deg catch
    s_cat = torch.zeros(32, 4)
    s_cat[:, 2] = torch.linspace(-0.105, 0.105, 32)
    s_cat[:, 3] = torch.tensor([(1.0 if i % 2 == 0 else -1.0) * 0.7 for i in range(32)])
    scenarios.append(("catch_6deg", dict(batch=32, steps=3500, init_state=s_cat, final_tgt=torch.zeros(32), eval_start=800)))

    # Scen 3: +45 deg Mode-2 ramp + dwell
    scenarios.append(("step_45deg", dict(batch=24, steps=4500, init_state=torch.zeros(24, 4), final_tgt=torch.full((24,), math.radians(45.0)), eval_start=2600)))

    # Scen 4: +120 deg Mode-2 ramp + dwell (5948 ms ramp)
    scenarios.append(("step_120deg", dict(batch=24, steps=8000, init_state=torch.zeros(24, 4), final_tgt=torch.full((24,), math.radians(120.0)), eval_start=6300)))

    # Scen 5: High ADC spike stress (1.75 LSB = 1.5x nominal jump)
    scenarios.append(("adc_spike_1.5x", dict(batch=24, steps=3500, init_state=s_set[:24], final_tgt=torch.zeros(24), eval_start=600, adc_noise_lsb=1.75)))

    # Scen 6: Real Phase-2 failure slices
    s_real = _load_real_nn_failure_slices("cpu", max_n=32)
    scenarios.append(("real_hw_p2_fail", dict(batch=32, steps=3500, init_state=s_real, final_tgt=torch.zeros(32), eval_start=700)))

    report: Dict[str, Dict] = {"parity": {**parity_rnd, "closed_loop_u0_diff_lsb": max_cl_u_diff, "closed_loop_h_diff_lsb": max_cl_h_diff}, "fric_mode": fric_mode, "scenarios": {}, "bias_sweep": {}}

    print("\n=== Step 2 Benchmark: Old 6-32-32-1 (v1) vs New 12-dim HardGRU+MLP (v2 int64) on real_hw_2026 ===")
    for name, kw in scenarios:
        r1 = _rollout_policy("v1", m_v1, None, fric_mode=fric_mode, **kw)
        r2 = _rollout_policy("v2", None, m_v2, fric_mode=fric_mode, **kw)
        report["scenarios"][name] = {"v1": r1, "v2": r2}
        print(
            f"[{name:16s}] v1(fall={r1['fall_pct']:4.1f}% s200={r1['sustain_200ms_pct']:5.1f}% str={r1['max_streak_ms']:4.0f}ms cross={r1['cross14_hz']:5.1f}Hz th={r1['th_std_deg']:.2f}° al={r1['al_rms_deg']:5.2f}°) | "
            f"v2(fall={r2['fall_pct']:4.1f}% s200={r2['sustain_200ms_pct']:5.1f}% str={r2['max_streak_ms']:4.0f}ms best={r2['best_env_streak_ms']:4.0f}ms cross={r2['cross14_hz']:5.1f}Hz th={r2['th_std_deg']:.2f}° al={r2['al_rms_deg']:5.2f}°)"
        )

    print("\n=== Systematic +-2.2 deg Zero-Bias Sweep (v2 int64 vs v1) ===")
    s_bias = torch.zeros(16, 4)
    s_bias[:, 2] = torch.linspace(-0.02, 0.02, 16)
    for b_deg in (-2.2, -1.5, -0.8, 0.0, 0.8, 1.5, 2.2):
        r1 = _rollout_policy("v1", m_v1, None, batch=16, steps=4000, init_state=s_bias, final_tgt=torch.zeros(16), eval_start=800, domain_rand=True, fixed_bias_rad=math.radians(b_deg), fric_mode=fric_mode)
        r2 = _rollout_policy("v2", None, m_v2, batch=16, steps=4000, init_state=s_bias, final_tgt=torch.zeros(16), eval_start=800, domain_rand=True, fixed_bias_rad=math.radians(b_deg), fric_mode=fric_mode)
        report["bias_sweep"][f"{b_deg:+.1f}deg"] = {"v1": r1, "v2": r2}
        print(
            f"[bias {b_deg:+.1f}°] v1(s200={r1['sustain_200ms_pct']:5.1f}% al={r1['al_rms_deg']:5.1f}° th={r1['th_std_deg']:.2f}°) | "
            f"v2(fall={r2['fall_pct']:4.1f}% s200={r2['sustain_200ms_pct']:5.1f}% str={r2['max_streak_ms']:4.0f}ms cross={r2['cross14_hz']:5.1f}Hz th={r2['th_std_deg']:.2f}° al={r2['al_rms_deg']:5.2f}°)"
        )

    out_json = os.path.join(_SIM_DIR, "nn_v2_bench_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full Step 2 benchmark report -> {out_json}")


if __name__ == "__main__":
    main()
