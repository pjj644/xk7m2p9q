"""
train_nn_v2.py - Step 2 Trainer & Int64 Offline Validator for 12-Dim Stateful Multi-Horizon NN

Trains StatefulMultiHorizonNNQ88 + MultiScalePreprocQ88 on FurutaTorchEnv(profile="real_hw_2026"):
  - Full ±2.2° (±0.038 rad) zero-bias + empirical discrete ADC jumps
  - 2-DOF coupled Karnopp stiction (gearbox + potentiometer pivot stiction cone)
  - Multi-condition replay mix (settled lock, catch, Mode-2 smooth ramp arrival, real failed phase-2 CSV states)
  - Long truncated-BPTT rollouts (chunks carry env state, sensor buffers, preproc EMA/dwell, and HardGRU h_t)
  - Anti-reward-hacking sustain-lock + hysteresis + lookahead planning loss (NO u_prev penalty, NO DAgger anchor)
  - Strict pure int64 closed-loop checkpoint selection (saves best checkpoint to simulation/mlp_ctrl_v2_q88.pt)
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SIM_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from simulation.nn_env import (
    FurutaTorchEnv,
    compute_sustain_lock_metrics,
    u_q88_to_pwm,
)
from simulation.nn_v2_ctrl import (
    LOOKAHEAD_STEPS,
    MultiScalePreprocQ88,
    StatefulMultiHorizonNNQ88,
)

# Mode 2 traj_gen.v ramp rate: +-6 control_q16/ms / 17039.36 control_q16/rad
MODE2_RAMP_RAD_PER_MS = 6.0 / 17039.36
ARM_TOLERANCE_RAD = 0.032  # +-1.83 deg terminal deadband prioritizing upright pole lock


def load_real_phase2_init_states(device: str) -> Optional[torch.Tensor]:
    """Sample real hardware balance states (fsm==3) from scratch/phase2_hw/*.csv as [N, 4]."""
    pattern = os.path.join(_ROOT_DIR, "scratch", "phase2_hw", "hw_p2_*.csv")
    paths = sorted(glob.glob(pattern))
    rows: List[np.ndarray] = []
    for p in paths:
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        req = {"fsm", "theta_deg", "dtheta_rad_s", "alpha_deg", "dalpha_rad_s", "target_deg"}
        if not req.issubset(df.columns):
            continue
        sub = df[(df["fsm"] == 2) & (df["theta_deg"].abs() < 12.0)]
        if len(sub) < 10:
            continue
        al_err = np.deg2rad((sub["alpha_deg"] - sub["target_deg"]).to_numpy(dtype=np.float32))
        dal = sub["dalpha_rad_s"].to_numpy(dtype=np.float32)
        th = np.deg2rad(sub["theta_deg"].to_numpy(dtype=np.float32))
        dth = sub["dtheta_rad_s"].to_numpy(dtype=np.float32)
        arr = np.stack([al_err, dal, th, dth], axis=-1)
        rows.append(arr)
    if not rows:
        return None
    all_arr = np.concatenate(rows, axis=0)
    if len(all_arr) > 4096:
        idx = np.linspace(0, len(all_arr) - 1, 4096, dtype=np.int64)
        all_arr = all_arr[idx]
    return torch.tensor(all_arr, dtype=torch.float32, device=device)


def sample_init_batch(
    batch_size: int,
    device: str,
    real_pool: Optional[torch.Tensor],
    stage: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample diverse physical initial states (alpha, dalpha, theta, dtheta),
    applied_target_alpha, and final target_alpha for Mode 2 training.
    """
    draw = torch.rand(batch_size, device=device)
    alpha0 = torch.empty(batch_size, device=device).uniform_(-0.04, 0.04)
    dalpha0 = torch.zeros(batch_size, device=device)
    theta0 = torch.zeros(batch_size, device=device)
    dtheta0 = torch.zeros(batch_size, device=device)
    app_tgt = torch.zeros(batch_size, device=device)
    fin_tgt = torch.zeros(batch_size, device=device)

    for i in range(batch_size):
        r = float(draw[i])
        if r < 0.35:
            # Scenario 1: Near-upright settled / drift entry (teach bias discovery & sustained lock)
            al = float(torch.empty(1).uniform_(-0.035, 0.035))
            dal = float(torch.empty(1).uniform_(-0.18, 0.18))
            th = float(torch.empty(1).uniform_(-0.025, 0.025))
            dth = float(torch.empty(1).uniform_(-0.22, 0.22))
            base = float(torch.empty(1).uniform_(-1.6, 1.6))
            alpha0[i] = base + al
            dalpha0[i] = dal
            theta0[i] = th
            dtheta0[i] = dth
            app_tgt[i] = base
            fin_tgt[i] = base
        elif r < 0.62:
            # Scenario 2: Post-swingup catch / disturbance recovery (up to +-10 deg, +-1.4 rad/s)
            base = float(torch.empty(1).uniform_(-1.5, 1.5))
            alpha0[i] = base + float(torch.empty(1).uniform_(-0.14, 0.14))
            dalpha0[i] = float(torch.empty(1).uniform_(-0.9, 0.9))
            th_lim = 0.14 if stage == 1 else 0.17
            theta0[i] = float(torch.empty(1).uniform_(-th_lim, th_lim))
            dtheta0[i] = float(torch.empty(1).uniform_(-1.3, 1.3))
            app_tgt[i] = base
            fin_tgt[i] = base
        elif r < 0.85 or real_pool is None:
            # Scenario 3: Mode-2 ramp arrival & target step settling (+-15..45 deg remaining ramp)
            base = float(torch.empty(1).uniform_(-1.0, 1.0))
            step_rem = float(torch.empty(1).uniform_(0.08, 0.40)) * (1.0 if torch.rand(1).item() > 0.5 else -1.0)
            alpha0[i] = base + float(torch.empty(1).uniform_(-0.03, 0.03))
            dalpha0[i] = math.copysign(min(0.35, abs(step_rem) * 1.5), step_rem)
            theta0[i] = float(torch.empty(1).uniform_(-0.03, 0.03))
            dtheta0[i] = float(torch.empty(1).uniform_(-0.25, 0.25))
            app_tgt[i] = base
            fin_tgt[i] = base + step_rem
        else:
            # Scenario 4: Real hardware failure/oscillation snapshots from Phase 2 logs
            idx = int(torch.randint(0, real_pool.shape[0], (1,)).item())
            s = real_pool[idx]
            base = float(torch.empty(1).uniform_(-1.2, 1.2))
            alpha0[i] = base + s[0]
            dalpha0[i] = s[1]
            theta0[i] = s[2]
            dtheta0[i] = s[3]
            app_tgt[i] = base
            fin_tgt[i] = base

    init_s = torch.stack([alpha0, dalpha0, theta0, dtheta0], dim=-1)
    return init_s, app_tgt, fin_tgt


def step_mode2_ramp(applied: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    delta = torch.clamp(target - applied, -MODE2_RAMP_RAD_PER_MS, MODE2_RAMP_RAD_PER_MS)
    return applied + delta


def run_chunk_and_loss(
    env: FurutaTorchEnv,
    preproc: MultiScalePreprocQ88,
    model: StatefulMultiHorizonNNQ88,
    obs: Dict[str, torch.Tensor],
    h_state: torch.Tensor,
    final_target: torch.Tensor,
    chunk_steps: int,
    step_offset: int,
    stage: int,
    quiet_scale: float,
    lock_width: float = 0.020,
    disturb_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor], torch.Tensor]:
    """Execute a truncated BPTT chunk and compute anti-reward-hacking multi-horizon lock loss."""
    u0_hist: List[torch.Tensor] = []
    uhor_hist: List[torch.Tensor] = []
    aux_hist: List[torch.Tensor] = []
    pwm_hist: List[torch.Tensor] = []
    pwm_prev_hist: List[torch.Tensor] = []
    th_hist: List[torch.Tensor] = []
    dth_hist: List[torch.Tensor] = []
    al_err_hist: List[torch.Tensor] = []
    dal_hist: List[torch.Tensor] = []
    state_hist: List[torch.Tensor] = []

    B = env.batch_size
    for t in range(chunk_steps):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, final_target)
        # Recompute alpha_err relative to potentially ramped applied_target_alpha cleanly
        alpha_err_phys = env._last_alpha_meas - env.applied_target_alpha
        alpha_err_ctrl_q16 = alpha_err_phys * 17039.36

        obs_step = {
            "theta_q16": obs["theta_q16"],
            "dtheta_q16": obs["dtheta_q16"],
            "alpha_err_ctrl_q16": alpha_err_ctrl_q16,
            "dalpha_ctrl_q16": obs["dalpha_ctrl_q16"],
        }
        x12 = preproc.step_qat(obs_step, env.u_prev_q88)
        u0, u_hor, h_state, aux_ds = model.forward_step(x12, h_state, return_aux=True)

        pwm_prev_cmd = u_q88_to_pwm(env.u_prev_q88.detach())

        disturb = None
        if disturb_mask is not None and 80 <= t < 115:
            disturb = disturb_mask

        obs, pwm_cmd = env.step(u0, disturb_pend_torque=disturb)

        u0_hist.append(u0)
        uhor_hist.append(u_hor)
        aux_hist.append(aux_ds)
        pwm_hist.append(pwm_cmd)
        pwm_prev_hist.append(pwm_prev_cmd)
        th_hist.append(env.state[:, 2])
        dth_hist.append(env.state[:, 3])
        al_err_hist.append(env.state[:, 0] - env.applied_target_alpha)
        dal_hist.append(env.state[:, 1])
        state_hist.append(env.state)

    th_t = torch.stack(th_hist, dim=0)         # [K, B]
    dth_t = torch.stack(dth_hist, dim=0)       # [K, B]
    al_t = torch.stack(al_err_hist, dim=0)     # [K, B]
    dal_t = torch.stack(dal_hist, dim=0)       # [K, B]
    pwm_t = torch.stack(pwm_hist, dim=0)       # [K, B]
    pwm_p = torch.stack(pwm_prev_hist, dim=0)  # [K, B]
    u0_t = torch.stack(u0_hist, dim=0)         # [K, B]
    uhor_t = torch.stack(uhor_hist, dim=0)     # [K, B, 5]
    aux_t = torch.stack(aux_hist, dim=0)       # [K, B, 8]
    st_t = torch.stack(state_hist, dim=0)      # [K, B, 4]

    # Mask trajectories only after true hard fall (> 31 deg) so dead states don't invert gradients
    fell = (th_t.abs() > 0.55).float()
    alive = torch.cumprod(1.0 - fell, dim=0)
    alive_sum = alive.sum().clamp(min=1.0)

    # 1. Upright equilibrium stabilization & strict safety barrier
    fall_hinge = F.relu(th_t.abs() - 0.065)
    loss_th = (
        16.0 * (alive * (th_t ** 2)).sum()
        + 3.2 * (alive * (dth_t ** 2)).sum()
        + 650.0 * (fall_hinge ** 2).sum()
        + 250.0 * fell.sum()
    ) / float(chunk_steps * B)

    # 2. Minimum-phase outer-loop velocity & position tracking with +-1.43..1.83 deg lock tolerance plateau
    rem_ramp = (final_target - env.applied_target_alpha).abs()
    is_ramp_settled = (rem_ramp < 0.04).float().unsqueeze(0)
    al_excess = F.relu(al_t.abs() - ARM_TOLERANCE_RAD)
    al_excess_signed = torch.sign(al_t) * F.relu(al_t.abs() - 0.025)
    v_des = (-2.2 * torch.tanh(2.5 * al_excess_signed)).detach()
    # Terminal window upweight over final 80ms prevents short-horizon gain collapse
    term_w = torch.ones((chunk_steps, 1), device=env.device)
    if chunk_steps >= 80:
        term_w[-80:] = 2.5
    loss_arm = (
        (alive * term_w * (20.0 * (al_excess ** 2) + 0.35 * (al_t ** 2))).sum()
        + (alive * 3.5 * ((dal_t - v_des) ** 2)).sum()
        + (alive * is_ramp_settled * 1.2 * (dal_t ** 2)).sum()
    ) / alive_sum

    # 3. Anti-chatter quiet-cone latching & hysteresis (prioritized as upright settles)
    t_idx = torch.arange(chunk_steps, device=env.device, dtype=torch.float32).unsqueeze(1) + float(step_offset)
    dwell_ramp = torch.sigmoid(0.012 * (t_idx - 160.0))
    # Compute lockable physical regime (gradually funneling width lock_width -> 0.013 rad over Stage 2)
    w_lockable = (
        alive
        * is_ramp_settled
        * torch.exp(-(th_t / lock_width) ** 2 - (dth_t / (lock_width * 10.0)) ** 2 - (al_excess / 0.05) ** 2)
    ).detach()

    pwm_abs = pwm_t.abs()
    pwm_margin_excess = F.relu(pwm_abs - 10.5) / 14.0
    loss_quiet_gate = (
        w_lockable * dwell_ramp * (
            4.5 * (pwm_margin_excess ** 2)
            + 0.85 * F.relu(pwm_abs - 13.5) / 14.0
            + 0.12 * ((pwm_t / 14.0) ** 2)
        )
    ).sum() / alive_sum

    # Hysteresis + approach damping: slash cross14_hz chatter near/inside cone without buying larger theta sway
    was_quiet_prev = (pwm_p.abs() <= 14.0).float()
    du_pwm = (pwm_t - pwm_p) / 20.0
    quiet_exit_jump = was_quiet_prev * w_lockable * F.relu(pwm_abs - 14.0) / 14.0
    loss_smooth_hyst = (
        alive * (
            (0.22 + 3.2 * torch.maximum(w_lockable, was_quiet_prev * is_ramp_settled)) * (du_pwm ** 2)
            + 4.5 * (quiet_exit_jump ** 2)
        )
    ).sum() / alive_sum

    loss_quiet_total = quiet_scale * (loss_quiet_gate + loss_smooth_hyst)

    # Global safety ceiling on torque magnitude away from hard recovery
    loss_effort = 0.04 * (alive * ((u0_t / 256.0) ** 2)).sum() / alive_sum

    # 4. Multi-horizon lookahead planning consistency ([u_+4, u_+12, u_+32, u_+80])
    loss_horizon = torch.tensor(0.0, device=env.device)
    for idx_k, offset_ms in enumerate(LOOKAHEAD_STEPS[1:], start=1):
        if offset_ms < chunk_steps:
            u_pred = uhor_t[:-offset_ms, :, idx_k]
            u_fut = u0_t[offset_ms:, :].detach()
            a_mask = alive[offset_ms:, :]
            loss_horizon = loss_horizon + 0.18 * F.smooth_l1_loss(
                u_pred * a_mask / 256.0, u_fut * a_mask / 256.0
            )
    # Coherent trajectory landing at +32ms/+80ms when settled
    loss_horizon = loss_horizon + quiet_scale * 0.45 * (
        w_lockable * ((uhor_t[:, :, 3] / 128.0) ** 2 + (uhor_t[:, :, 4] / 128.0) ** 2)
    ).sum() / alive_sum

    # 5. Auxiliary physical future dynamics head (+15ms, +40ms)
    loss_aux = torch.tensor(0.0, device=env.device)
    if chunk_steps > 40:
        ds15 = (st_t[15:-25] - st_t[:-40]).detach() * torch.tensor([10.0, 2.0, 20.0, 2.0], device=env.device)
        ds40 = (st_t[40:] - st_t[:-40]).detach() * torch.tensor([10.0, 2.0, 20.0, 2.0], device=env.device)
        target_ds = torch.cat([ds15, ds40], dim=-1)
        m40 = alive[40:, :].unsqueeze(-1)
        loss_aux = 0.25 * F.smooth_l1_loss(aux_t[:-40] * m40, target_ds * m40)

    total_loss = loss_th + loss_arm + loss_quiet_total + loss_effort + loss_horizon + loss_aux

    with torch.no_grad():
        quiet_pct = 100.0 * float((pwm_abs <= 14.0).float().mean())
        fall_pct = 100.0 * float((th_t[-1].abs() > 0.50).float().mean())
        th_deg_rms = math.degrees(float(torch.sqrt((th_t ** 2).mean())))
        stats = {
            "loss": float(total_loss),
            "l_th": float(loss_th),
            "l_al": float(loss_arm),
            "l_qt": float(loss_quiet_total),
            "quiet_raw": quiet_pct,
            "fall_pct": fall_pct,
            "th_rms_deg": th_deg_rms,
        }

    # Prepare detached carryover
    obs_det = env.detach_state()
    preproc.detach_state()
    h_det = h_state.detach()
    return total_loss, stats, obs_det, h_det


@torch.no_grad()
def evaluate_int64_suite(
    model: StatefulMultiHorizonNNQ88,
    device: str,
    fric_comp_mode: str,
    real_pool: Optional[torch.Tensor],
) -> Dict[str, float]:
    """Batched pure-int64 closed-loop offline validation across all 4 hardware regimes in 1 pass."""
    model.eval()
    g = 24  # per group -> total batch B = 96
    B = 4 * g
    steps = 4000

    init_s = torch.zeros(B, 4, device=device)
    app_tgt = torch.zeros(B, device=device)
    fin_tgt = torch.zeros(B, device=device)

    # Group 0 [0:g]: settled_0deg across full +-2.2 deg zero bias
    init_s[0:g, 2] = torch.linspace(-0.025, 0.025, g, device=device)
    init_s[0:g, 0] = torch.linspace(-0.02, 0.02, g, device=device)

    # Group 1 [g:2g]: catch recovery (+-6 deg, +-0.8 rad/s)
    init_s[g : 2 * g, 2] = torch.linspace(-0.105, 0.105, g, device=device)
    init_s[g : 2 * g, 3] = torch.tensor([(1.0 if i % 2 == 0 else -1.0) * 0.7 for i in range(g)], device=device)

    # Group 2 [2g:3g]: Mode-2 +45 deg ramp step (2230 ms ramp + 1770 ms settled lock)
    fin_tgt[2 * g : 3 * g] = math.radians(45.0)

    # Group 3 [3g:4g]: Real Phase-2 hardware states or kick disturbances
    if real_pool is not None and real_pool.shape[0] >= g:
        idx = torch.linspace(0, real_pool.shape[0] - 1, g, dtype=torch.long)
        init_s[3 * g : 4 * g] = real_pool[idx].to(device)
    else:
        init_s[3 * g : 4 * g] = init_s[0:g]

    env = FurutaTorchEnv(
        batch_size=B,
        device=device,
        domain_rand=True,
        profile="real_hw_2026",
        fric_comp_mode=fric_comp_mode,
    )
    torch.manual_seed(90125)
    obs = env.reset(init_state=init_s, target_alpha=fin_tgt)
    env.applied_target_alpha = app_tgt.clone()

    preproc = MultiScalePreprocQ88(enc_scale_shift=0)
    preproc.reset(B, torch.device(device))
    h_i64 = torch.zeros(B, model.gru_hidden, dtype=torch.int64, device=device)

    pwm_arr = np.zeros((steps, B), dtype=np.float64)
    da_arr = np.zeros((steps, B), dtype=np.float64)
    th_arr = np.zeros((steps, B), dtype=np.float64)
    al_err_arr = np.zeros((steps, B), dtype=np.float64)

    for t in range(steps):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, fin_tgt)
        alpha_err_phys = env._last_alpha_meas - env.applied_target_alpha
        alpha_err_ctrl_q16 = alpha_err_phys * 17039.36

        x_i64 = preproc.step_int_exact(
            torch.floor(obs["theta_q16"]),
            torch.floor(obs["dtheta_q16"]),
            torch.floor(alpha_err_ctrl_q16),
            torch.floor(obs["dalpha_ctrl_q16"]),
            torch.round(env.u_prev_q88),
        )
        u0_i64, _, h_i64 = model.forward_step_int_exact(x_i64, h_i64)
        obs, pwm_cmd = env.step(u0_i64.to(torch.float32))

        pwm_arr[t] = pwm_cmd.cpu().numpy()
        da_arr[t] = env.state[:, 1].cpu().numpy()
        th_arr[t] = env.state[:, 2].cpu().numpy()
        al_err_arr[t] = (env.state[:, 0] - env.applied_target_alpha).cpu().numpy()

    def _summarize(sl: slice, start_ms: int, end_ms: int) -> Dict[str, float]:
        w_pwm = pwm_arr[start_ms:end_ms, sl]
        w_da = da_arr[start_ms:end_ms, sl]
        w_th = th_arr[start_ms:end_ms, sl]
        w_al = al_err_arr[start_ms:end_ms, sl]
        falls = float(np.mean(np.max(np.abs(th_arr[:end_ms, sl]), axis=0) > 0.5236)) * 100.0
        s200_l, mstr_l, xstr_l, cr_l = [], [], [], []
        for b in range(w_pwm.shape[1]):
            m = compute_sustain_lock_metrics(w_pwm[:, b], w_da[:, b], pwm_thresh=14.0, dalpha_thresh=0.02, sample_dt_ms=1.0)
            s200_l.append(m["sustain_200ms_pct"])
            mstr_l.append(m["mean_lock_streak_ms"])
            xstr_l.append(m["max_lock_streak_ms"])
            cr_l.append(m["cross14_hz"])
        return {
            "fall_pct": falls,
            "th_std_deg": math.degrees(float(np.std(w_th))),
            "al_rms_deg": math.degrees(float(np.sqrt(np.mean(w_al ** 2)))),
            "sustain_200ms": float(np.mean(s200_l)),
            "mean_streak_ms": float(np.mean(mstr_l)),
            "max_streak_ms": float(np.mean(xstr_l)),
            "cross14_hz": float(np.mean(cr_l)),
        }

    res_settled = _summarize(slice(0, g), 600, 3000)
    res_catch = _summarize(slice(g, 2 * g), 800, 3000)
    res_step45 = _summarize(slice(2 * g, 3 * g), 2500, 4000)
    res_real = _summarize(slice(3 * g, 4 * g), 600, 3000)

    max_fall = max(res_settled["fall_pct"], res_catch["fall_pct"], res_step45["fall_pct"], res_real["fall_pct"])
    avg_s200 = 0.35 * res_settled["sustain_200ms"] + 0.25 * res_catch["sustain_200ms"] + 0.20 * res_step45["sustain_200ms"] + 0.20 * res_real["sustain_200ms"]
    avg_cross = 0.35 * res_settled["cross14_hz"] + 0.25 * res_catch["cross14_hz"] + 0.20 * res_step45["cross14_hz"] + 0.20 * res_real["cross14_hz"]
    max_al_rms = max(res_settled["al_rms_deg"], res_catch["al_rms_deg"], res_step45["al_rms_deg"], res_real["al_rms_deg"])

    arm_penalty = (
        max(0.0, res_step45["al_rms_deg"] - 6.5) * 20.0
        + max(0.0, res_settled["al_rms_deg"] - 4.8) * 18.0
        + max(0.0, res_catch["al_rms_deg"] - 6.5) * 15.0
    )
    th_penalty = max(0.0, res_settled["th_std_deg"] - 1.5) * 25.0 + max(0.0, res_step45["th_std_deg"] - 1.6) * 20.0
    score = avg_s200 - 0.5 * avg_cross - 50.0 * max_fall - arm_penalty - th_penalty

    return {
        "score": float(score),
        "max_fall_pct": float(max_fall),
        "avg_sustain_200ms": float(avg_s200),
        "avg_cross14_hz": float(avg_cross),
        "max_al_rms_deg": float(max_al_rms),
        "settled_s200": res_settled["sustain_200ms"],
        "settled_streak": res_settled["max_streak_ms"],
        "settled_cross": res_settled["cross14_hz"],
        "settled_th_std": res_settled["th_std_deg"],
        "catch_s200": res_catch["sustain_200ms"],
        "catch_fall": res_catch["fall_pct"],
        "step45_s200": res_step45["sustain_200ms"],
        "step45_al_rms": res_step45["al_rms_deg"],
        "step45_fall": res_step45["fall_pct"],
        "real_s200": res_real["sustain_200ms"],
        "real_fall": res_real["fall_pct"],
    }


@torch.no_grad()
def collect_teacher_sequences(
    device: str,
    fric_comp_mode: str,
    real_pool: Optional[torch.Tensor],
    n_seqs: int = 96,
    seq_len: int = 3600,
    mix_model: Optional[StatefulMultiHorizonNNQ88] = None,
    mix_alpha: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out cliff-free 12-feature calibrated DARE + continuous hysteresis funnel (with optional on-policy mix)."""
    env = FurutaTorchEnv(
        batch_size=n_seqs,
        device=device,
        domain_rand=True,
        profile="real_hw_2026",
        fric_comp_mode=fric_comp_mode,
    )
    init_s, app_t, fin_t = sample_init_batch(n_seqs, device, real_pool, stage=2)
    g = n_seqs // 4
    fin_t[:g] = init_s[:g, 0]
    app_t[:g] = init_s[:g, 0]
    fin_t[g : 2 * g] = init_s[g : 2 * g, 0] + math.radians(45.0)
    app_t[g : 2 * g] = init_s[g : 2 * g, 0]
    obs = env.reset(init_state=init_s, target_alpha=fin_t)
    env.applied_target_alpha = app_t.clone()

    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    pre.reset(n_seqs, torch.device(device))
    u_prev = torch.zeros(n_seqs, device=device)
    h_mix = mix_model.init_hidden(n_seqs, torch.device(device)) if mix_model is not None else None

    xi_buf = torch.empty((seq_len, n_seqs, 12), dtype=torch.float32, device=device)
    u_buf = torch.empty((seq_len, n_seqs), dtype=torch.float32, device=device)
    st_buf = torch.empty((seq_len, n_seqs, 4), dtype=torch.float32, device=device)

    for t in range(seq_len):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, fin_t)
        al_m = env._last_alpha_meas - env.applied_target_alpha
        obs_cur = {
            "theta_q16": obs["theta_q16"],
            "dtheta_q16": obs["dtheta_q16"],
            "alpha_err_ctrl_q16": al_m * 17039.36,
            "dalpha_ctrl_q16": obs["dalpha_ctrl_q16"],
        }
        xi = pre.step_int_exact(
            torch.floor(obs_cur["theta_q16"]),
            torch.floor(obs_cur["dtheta_q16"]),
            torch.floor(obs_cur["alpha_err_ctrl_q16"]),
            torch.floor(obs_cur["dalpha_ctrl_q16"]),
            torch.round(u_prev),
        ).float()

        th64 = xi[:, 7] / 8192.0
        dth_bp = (xi[:, 8] * 8.0) / (0.048 * 65536.0)
        x1_dth, x2_alc, x3_dal, x4_alf, x9_ali = xi[:, 1], xi[:, 2], xi[:, 3], xi[:, 4], xi[:, 9]
        th_eq_est = -1.8125 * x9_ali / (2.075 * 8192.0)
        th_rel_lp = th64 - th_eq_est
        al_obs = (x2_alc * 16.0) / 17039.36
        dal_obs = (x3_dal * 64.0) / 17039.36

        # Continuous cliff-free quadratic funnel with x10 dwell hysteresis (matches task-4158)
        r2 = (th_rel_lp / 0.0085) ** 2 + (dth_bp / 0.085) ** 2 + (al_obs / 0.040) ** 2 + (dal_obs / 0.035) ** 2
        r = torch.sqrt(r2 + 1e-6)
        dwell_norm = torch.clamp(xi[:, 10] / 30.0, 0.0, 1.0)
        thresh_low = 0.72 + 0.42 * dwell_norm
        gate = torch.clamp((r - thresh_low) / 0.45, 0.0, 1.0)
        r_app = torch.clamp((r - 1.35) / 0.65, 0.0, 1.0)
        u_clean = (
            2.075 * (xi[:, 6] - th_eq_est * 8192.0)
            + r_app * 8.50 * x1_dth
            + (1.0 - r_app) * 6.5 * (dth_bp * 256.0)
            + 2.80 * x2_alc
            + 5.30 * x3_dal
            + 0.25 * x4_alf
            + 1.8125 * x9_ali
            + 2.075 * th_eq_est * 8192.0
        )
        u_tea = torch.clamp(gate * u_clean, -2560.0, 2560.0)

        if mix_model is not None and mix_alpha > 0.0 and h_mix is not None:
            u_nn, _, h_mix, _ = mix_model.forward_step(xi, h_mix, return_aux=False)
            u_exec = torch.round((1.0 - mix_alpha) * u_tea + mix_alpha * u_nn)
        else:
            u_exec = torch.round(u_tea)

        xi_buf[t] = xi
        u_buf[t] = torch.round(u_tea)
        st_buf[t] = env.state
        u_prev = u_exec
        dist = None
        if 700 <= t < 730:
            dist = (torch.rand(n_seqs, device=device) < 0.4).float() * torch.empty(n_seqs, device=device).uniform_(-0.004, 0.004)
        obs, _ = env.step(u_exec, disturb_pend_torque=dist)
    return xi_buf, u_buf, st_buf


def stage0_distill_teacher(
    model: StatefulMultiHorizonNNQ88,
    device: str,
    fric_comp_mode: str,
    real_pool: Optional[torch.Tensor],
    steps: int = 360,
) -> None:
    """Two-round sequence distillation (Round 1 pure teacher, Round 2 on-policy DAgger refresh to cure covariate shift)."""
    if steps <= 0:
        return
    t0 = time.perf_counter()
    model.set_qat(False)
    half = steps // 2
    rounds = [
        (1, half, None, 0.0, 5.0e-3),
        (2, steps - half, model, 0.65, 2.5e-3),
    ]
    win = 96
    max_off = 80
    st_scale = torch.tensor([10.0, 2.0, 20.0, 2.0], device=device)
    hor_w = torch.tensor([4.0, 0.25, 0.15, 0.08, 0.04], device=device).view(1, 5)

    for rnd_idx, rnd_steps, m_mix, alpha_mix, lr0 in rounds:
        if rnd_steps <= 0:
            continue
        model.eval()
        xi_buf, u_buf, st_buf = collect_teacher_sequences(
            device, fric_comp_mode, real_pool, n_seqs=96, seq_len=3600, mix_model=m_mix, mix_alpha=alpha_mix
        )
        T, B, _ = xi_buf.shape
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=1e-6, eps=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rnd_steps, eta_min=2.0e-4)
        for s in range(1, rnd_steps + 1):
            t_start = int(torch.randint(0, T - win - max_off - 1, (1,)).item())
            h = model.init_hidden(B, torch.device(device))
            loss = torch.tensor(0.0, device=device)
            u0_loss_acc = 0.0
            for dt in range(win):
                tt = t_start + dt
                u0, u_hor, h, aux = model.forward_step(xi_buf[tt], h, return_aux=True)
                targets_h = torch.stack([u_buf[tt + k] for k in LOOKAHEAD_STEPS], dim=-1)
                in_q = (u_buf[tt].abs() <= 40.0).float().unsqueeze(-1)
                w_h = (1.0 + 4.0 * in_q) * hor_w
                err_mat = F.smooth_l1_loss(u_hor / 256.0, targets_h / 256.0, reduction="none")
                loss = loss + (w_h * err_mat).mean()
                u0_loss_acc += float(err_mat[:, 0].mean().detach())
                ds15 = (st_buf[tt + 15] - st_buf[tt]) * st_scale
                ds40 = (st_buf[tt + 40] - st_buf[tt]) * st_scale
                loss = loss + 0.12 * F.smooth_l1_loss(aux, torch.cat([ds15, ds40], dim=-1))
            loss = loss / float(win)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if s % 90 == 0 or s == rnd_steps:
                print(f"[S0_R{rnd_idx} {s:3d}/{rnd_steps} {time.perf_counter()-t0:4.1f}s] seq_loss={float(loss.detach()):.4f} u0_err={u0_loss_acc/win:.4f}", flush=True)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    print(f"[Train NN v2] device={device}, fric_comp_mode={args.fric_mode}, save={args.save_path}")

    real_pool = load_real_phase2_init_states(device)
    print(f"[InitPool] real phase-2 hardware states loaded: {0 if real_pool is None else real_pool.shape[0]}")

    model = StatefulMultiHorizonNNQ88().to(device)
    preproc = MultiScalePreprocQ88(enc_scale_shift=0)

    # Initial baseline evaluation before training
    init_eval = evaluate_int64_suite(model, device, args.fric_mode, real_pool)
    print(
        f"[Iter 0 Baseline int64] fall={init_eval['max_fall_pct']:.1f}%, "
        f"s200={init_eval['avg_sustain_200ms']:.2f}%, cross={init_eval['avg_cross14_hz']:.2f} Hz, "
        f"al_rms={init_eval['max_al_rms_deg']:.2f}°, th_std={init_eval['settled_th_std']:.2f}°",
        flush=True,
    )

    best_score = init_eval["score"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_eval = init_eval

    if args.stage0_steps > 0:
        stage0_distill_teacher(model, device, args.fric_mode, real_pool, steps=args.stage0_steps)
        s0_eval = evaluate_int64_suite(model, device, args.fric_mode, real_pool)
        print(
            f"[S0_POST int64] fall={s0_eval['max_fall_pct']:.1f}%, s200={s0_eval['avg_sustain_200ms']:.2f}%, "
            f"settle={s0_eval['settled_s200']:.2f}%@{s0_eval['settled_streak']:.0f}ms, "
            f"step45={s0_eval['step45_s200']:.2f}%, cross={s0_eval['avg_cross14_hz']:.1f}Hz, "
            f"al_rms={s0_eval['max_al_rms_deg']:.2f}°",
            flush=True,
        )
        if s0_eval["score"] > best_score and s0_eval["max_fall_pct"] <= 5.0:
            best_score = s0_eval["score"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_eval = s0_eval
            torch.save({"state_dict": best_state, "fric_mode": args.fric_mode, "eval": s0_eval}, args.save_path)

    env = FurutaTorchEnv(
        batch_size=args.batch_size,
        device=device,
        domain_rand=True,
        profile="real_hw_2026",
        fric_comp_mode=args.fric_mode,
    )

    def _run_stage(
        stage_num: int,
        n_episodes: int,
        chunks_per_ep: int,
        chunk_steps: int,
        lr_start: float,
        lr_end: float,
        use_qat: bool,
    ) -> None:
        nonlocal best_score, best_state, best_eval
        if n_episodes <= 0:
            return
        model.set_qat(use_qat)
        gru_params = [p for n, p in model.named_parameters() if "gru." in n or "aux_dyn_head." in n]
        trunk_params = [p for n, p in model.named_parameters() if "gru." not in n and "aux_dyn_head." not in n]
        opt = torch.optim.AdamW(
            [
                {"params": gru_params, "lr": lr_start * (2.0 if not use_qat else 1.5)},
                {"params": trunk_params, "lr": lr_start},
            ],
            weight_decay=1e-6,
            eps=1e-6,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_episodes), eta_min=lr_end)
        t0 = time.perf_counter()

        for ep in range(1, n_episodes + 1):
            model.train()
            init_s, app_tgt, fin_tgt = sample_init_batch(args.batch_size, device, real_pool, stage=min(stage_num, 2))
            obs = env.reset(init_state=init_s, target_alpha=fin_tgt)
            env.applied_target_alpha = app_tgt.clone()
            preproc.reset(args.batch_size, torch.device(device))
            h_state = model.init_hidden(args.batch_size, torch.device(device))

            ep_stats: List[Dict[str, float]] = []
            prog = ep / max(1, n_episodes)
            if stage_num == 1:
                q_scale = 0.02 + 0.08 * prog
                lock_w = 0.022
            elif stage_num == 2:
                q_scale = 0.30 + 0.65 * prog
                lock_w = 0.020 - 0.007 * prog
            else:
                q_scale = 0.90
                lock_w = 0.013

            for ch in range(chunks_per_ep):
                if ch > 0:
                    fell_mask = env.state[:, 2].abs() > 0.45
                    if fell_mask.any():
                        idx_f = torch.nonzero(fell_mask, as_tuple=False).squeeze(-1)
                        sub_s, sub_app, sub_fin = sample_init_batch(int(idx_f.numel()), device, real_pool, stage=min(stage_num, 2))
                        env.state[idx_f] = sub_s
                        env.applied_target_alpha[idx_f] = sub_app
                        fin_tgt[idx_f] = sub_fin
                        env.u_prev_q88[idx_f] = 0.0
                        env.pwm_prev[idx_f] = 0.0
                        sub_th = (sub_s[:, 2] + env.theta_zero_bias[idx_f]).unsqueeze(0)
                        sub_al = sub_s[:, 0].unsqueeze(0)
                        env._theta_ma4_buf[:, idx_f] = sub_th
                        env._theta_fir8_buf[:, idx_f] = sub_th
                        env._alpha_fir16_buf[:, idx_f] = sub_al
                        env.dtheta_iir[idx_f] = sub_s[:, 3]
                        env.dalpha_iir[idx_f] = sub_s[:, 1]
                        env._last_theta_deadzone[idx_f] = sub_th.squeeze(0)
                        env._last_dtheta_soft[idx_f] = 0.5 * sub_s[:, 3]
                        env._last_alpha_meas[idx_f] = sub_al.squeeze(0)
                        env._last_dalpha_blend[idx_f] = sub_s[:, 1]
                        h_state[idx_f] = 0.0
                        preproc.acc_th16_cont[idx_f] = 0.0
                        preproc.acc_th64_cont[idx_f] = 0.0
                        preproc.acc_al_cont[idx_f] = 0.0
                        preproc.acc_th16_int[idx_f] = 0
                        preproc.acc_th64_int[idx_f] = 0
                        preproc.acc_al_int[idx_f] = 0
                        preproc.dwell_ms[idx_f] = 0
                        obs = env.detach_state()

                dist = None
                if stage_num >= 2 and ch == 1:
                    dist = (torch.rand(args.batch_size, device=device) < 0.35).float() * torch.empty(args.batch_size, device=device).uniform_(-0.005, 0.005)

                opt.zero_grad(set_to_none=True)
                loss, st, obs, h_state = run_chunk_and_loss(
                    env=env,
                    preproc=preproc,
                    model=model,
                    obs=obs,
                    h_state=h_state,
                    final_target=fin_tgt,
                    chunk_steps=chunk_steps,
                    step_offset=ch * chunk_steps,
                    stage=min(stage_num, 2),
                    quiet_scale=q_scale,
                    lock_width=lock_w,
                    disturb_mask=dist,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_stats.append(st)

            sched.step()
            mean_loss = float(np.mean([s["loss"] for s in ep_stats]))
            mean_q = float(np.mean([s["quiet_raw"] for s in ep_stats]))
            mean_fall = float(np.mean([s["fall_pct"] for s in ep_stats]))
            mean_th = float(np.mean([s["th_rms_deg"] for s in ep_stats]))

            if ep % args.eval_every == 0 or ep == n_episodes:
                ev = evaluate_int64_suite(model, device, args.fric_mode, real_pool)
                elapsed = time.perf_counter() - t0
                improved = ""
                if ev["score"] > best_score and ev["max_fall_pct"] <= max(5.0, init_eval["max_fall_pct"]):
                    best_score = ev["score"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_eval = ev
                    torch.save({"state_dict": best_state, "fric_mode": args.fric_mode, "eval": ev}, args.save_path)
                    improved = " *BEST*"
                print(
                    f"[S{stage_num}{'_QAT' if use_qat else '_FLT'} {ep:3d}/{n_episodes} {elapsed:5.1f}s] "
                    f"tr(loss={mean_loss:6.3f} q={mean_q:4.1f}% th={mean_th:4.2f}° f={mean_fall:4.1f}%) | "
                    f"int64(fall={ev['max_fall_pct']:4.1f}% s200={ev['avg_sustain_200ms']:5.2f}% "
                    f"settle={ev['settled_s200']:5.2f}%@{ev['settled_streak']:4.0f}ms "
                    f"step45={ev['step45_s200']:5.2f}% cross={ev['avg_cross14_hz']:5.1f}Hz "
                    f"al_rms={ev['max_al_rms_deg']:5.2f}°){improved}",
                    flush=True,
                )

    _run_stage(1, args.stage1_eps, chunks_per_ep=3, chunk_steps=380, lr_start=4.0e-4, lr_end=1.0e-4, use_qat=False)
    if args.stage2_eps > 0:
        _run_stage(2, args.stage2_eps, chunks_per_ep=3, chunk_steps=420, lr_start=1.1e-4, lr_end=2.0e-5, use_qat=False)
    if args.stage3_eps > 0:
        model.load_state_dict(best_state)
        _run_stage(3, args.stage3_eps, chunks_per_ep=3, chunk_steps=420, lr_start=2.0e-5, lr_end=4.0e-6, use_qat=True)

    torch.save({"state_dict": best_state, "fric_mode": args.fric_mode, "eval": best_eval}, args.save_path)
    print(f"\n[Done] Best checkpoint saved to {args.save_path}: {best_eval}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train Step 2 12-dim Q8.8 StatefulMultiHorizonNNQ88 controller")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--fric-mode", type=str, default="mute_only", choices=["mute_only", "smooth_deadband"])
    p.add_argument("--batch-size", type=int, default=80)
    p.add_argument("--stage0-steps", type=int, default=400)
    p.add_argument("--stage1-eps", type=int, default=0)
    p.add_argument("--stage2-eps", type=int, default=28)
    p.add_argument("--stage3-eps", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=7)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--save-path", type=str, default=os.path.join(_SIM_DIR, "mlp_ctrl_v2_q88.pt"))
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
