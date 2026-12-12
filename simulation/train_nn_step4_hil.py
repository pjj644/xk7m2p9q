# -*- coding: utf-8 -*-
"""
simulation/train_nn_step4_hil.py - Step 4 Real-Hardware Closed-Loop HIL Trainer (Plan A)

Trains / refines 6,041-word StatefulMultiHorizonNNQ88 strictly under exact j280_hw_top.v
hardware observation & actuator contract (NO RTL rebuild required; deployed via 0xEA 0xAE Bank 1):
  1. Exact Hardware Observations (matches j280_hw_top.v lines 840-845):
     - theta_in_q16: raw 10-bit unwrapped theta (NO 4-tap MA, NO 0.45 deg soft deadzone)
     - dtheta_in_q16: raw dtheta_iir from 8-Tap+IIR(0.12) (NO 50% dtheta_soft attenuation)
     - alpha_err_q16: arm error in control Q16
     - dalpha_in_q16: 0-lag dalpha_blend
     - Actuator: exact hardware mute_only (|PWM| <= 14 -> 0 PWM to motor), while u_prev tracks raw u0
  2. Real Rig Physics & Failure Slices:
     - Randomizes motor_gain in [1.55, 2.35], J1 in [0.0024, 0.0040] covering both real_hw_2026
       and today's COM4 fit (mg~2.15, J1~0.00280), plus empirical +-3 LSB ADC jumps & +-2.2 deg bias.
     - Loads recorded states from log/hil_baseline/v2_boot_nn_0deg.csv & scratch/phase2_hw/*.csv,
       including the AL=+33.9 deg handoff condition that tripped v2 baseline at 210 ms.
  3. Dual-Regime Stiction-Breakaway-Safe Teacher & QAT BPTT:
     - High 0-lag stiffness above +-1.4 deg (k_th=16800 Q8.8/rad) breaks 132-PWM gearbox stiction early;
     - Calm damping (k_dth=1450 Q8.8/(rad/s), NO 9x 8Hz cliff) & smoothly capped arm torque (arm_cap=520);
     - Dual-regime inner cone suppresses +-3 LSB ADC spikes into [-14, +14] PWM self-lock.
"""

from __future__ import annotations

import argparse
import glob
import json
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

MODE2_RAMP_RAD_PER_MS = 6.0 / 17039.36
ARM_TOLERANCE_RAD = 0.032


def load_real_hw_init_pool(device: str) -> Optional[torch.Tensor]:
    """Loads recorded balance & handoff states from today's COM4 runs and phase2 logs."""
    patterns = [
        os.path.join(_ROOT_DIR, "log", "hil_*", "*.csv"),
        os.path.join(_ROOT_DIR, "scratch", "phase2_hw", "hw_p2_*.csv"),
    ]
    rows: List[np.ndarray] = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            fsm_col = "fsm_state" if "fsm_state" in df.columns else ("fsm" if "fsm" in df.columns else None)
            if fsm_col is None:
                continue
            req = {"theta_deg", "dtheta_rad_s", "alpha_deg", "dalpha_rad_s", "target_deg"}
            if not req.issubset(df.columns):
                continue
            sub = df[(df[fsm_col] == 2) & (df["theta_deg"].abs() < 6.0)]
            if len(sub) < 10:
                continue
            al_err = np.deg2rad((sub["alpha_deg"] - sub["target_deg"]).to_numpy(dtype=np.float32))
            al_err = np.clip(al_err, -0.78, 0.78)
            dal = sub["dalpha_rad_s"].to_numpy(dtype=np.float32)
            th = np.deg2rad(sub["theta_deg"].to_numpy(dtype=np.float32))
            dth = sub["dtheta_rad_s"].to_numpy(dtype=np.float32)
            rows.append(np.stack([al_err, dal, th, dth], axis=-1))
    if not rows:
        return None
    all_arr = np.concatenate(rows, axis=0)
    if len(all_arr) > 4096:
        idx = np.linspace(0, len(all_arr) - 1, 4096, dtype=np.int64)
        all_arr = all_arr[idx]
    return torch.tensor(all_arr, dtype=torch.float32, device=device)


def extract_exact_hw_obs_from_env(env: FurutaTorchEnv, eval_mode: bool = False) -> Dict[str, torch.Tensor]:
    """Reconstructs raw theta_err_q16 + raw dtheta_iir entering u_nn_preproc in j280_hw_top.v."""
    if torch.is_grad_enabled() and not eval_mode:
        theta_raw_meas = env._theta_fir8_buf[0]
    else:
        theta_raw_meas = env._theta_fir8_buf[env._fir8_ptr]
    alpha_err_phys = env._last_alpha_meas - env.applied_target_alpha
    return {
        "theta_q16": theta_raw_meas * 65536.0,
        "dtheta_q16": env.dtheta_iir * 65536.0,
        "alpha_err_ctrl_q16": alpha_err_phys * 17039.36,
        "dalpha_ctrl_q16": env._last_dalpha_blend * 17039.36,
    }


def apply_hw_domain_rand_rig_span(env: FurutaTorchEnv) -> None:
    B = env.batch_size
    dev = env.device
    env.motor_gain_scale = torch.empty(B, device=dev).uniform_(1.55, 2.35)
    env.J1_eff = torch.empty(B, device=dev).uniform_(0.0024, 0.0040)


class HardwareLagWrapper:
    """Differentiable FIFO transport delay + 1st-order motor electrical lag matching real J280 phase margin."""

    def __init__(self, batch_size: int, device: str, max_delay: int = 3) -> None:
        self.B = int(batch_size)
        self.dev = torch.device(device)
        self.max_delay = int(max_delay)
        self.buf = torch.zeros((self.B, self.max_delay + 1), dtype=torch.float32, device=self.dev)
        self.u_filt = torch.zeros(self.B, dtype=torch.float32, device=self.dev)
        self.delay_idx = torch.zeros(self.B, dtype=torch.int64, device=self.dev)
        self.alpha_m = torch.ones(self.B, dtype=torch.float32, device=self.dev)

    def reset(self, delay_ms: int = 0, tau_m_s: float = 0.0, rand_lag: bool = False) -> None:
        self.buf = torch.zeros((self.B, self.max_delay + 1), dtype=torch.float32, device=self.dev)
        self.u_filt = torch.zeros(self.B, dtype=torch.float32, device=self.dev)
        if rand_lag:
            is_lag = torch.rand(self.B, device=self.dev) < 0.78
            d_rand = torch.randint(1, self.max_delay + 1, (self.B,), device=self.dev)
            tm_rand = torch.empty(self.B, device=self.dev).uniform_(0.002, 0.0085)
            self.delay_idx = torch.where(is_lag, d_rand, torch.zeros_like(d_rand))
            self.alpha_m = torch.where(is_lag, 0.001 / (tm_rand + 0.001), torch.ones_like(tm_rand))
        else:
            d = max(0, min(self.max_delay, int(delay_ms)))
            self.delay_idx = torch.full((self.B,), d, dtype=torch.int64, device=self.dev)
            a = 1.0 if tau_m_s <= 0.0 else (0.001 / (float(tau_m_s) + 0.001))
            self.alpha_m = torch.full((self.B,), a, dtype=torch.float32, device=self.dev)

    def step_motor(self, u_in: torch.Tensor) -> torch.Tensor:
        self.buf = torch.cat([self.buf[:, 1:], u_in.unsqueeze(1)], dim=1)
        col = (self.max_delay - self.delay_idx).unsqueeze(1)
        u_del = self.buf.gather(1, col).squeeze(1)
        self.u_filt = (1.0 - self.alpha_m) * self.u_filt + self.alpha_m * u_del
        return self.u_filt

    def detach_state(self) -> None:
        self.buf = self.buf.detach()
        self.u_filt = self.u_filt.detach()


def step_mode2_ramp(applied: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    delta = torch.clamp(target - applied, -MODE2_RAMP_RAD_PER_MS, MODE2_RAMP_RAD_PER_MS)
    return applied + delta


def sample_step4_batch(
    batch_size: int,
    device: str,
    real_pool: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    draw = torch.rand(batch_size, device=device)
    alpha0 = torch.zeros(batch_size, device=device)
    dalpha0 = torch.zeros(batch_size, device=device)
    theta0 = torch.zeros(batch_size, device=device)
    dtheta0 = torch.zeros(batch_size, device=device)
    app_tgt = torch.zeros(batch_size, device=device)
    fin_tgt = torch.zeros(batch_size, device=device)

    for i in range(batch_size):
        r = float(draw[i])
        base = float(torch.empty(1).uniform_(-1.2, 1.2))
        if r < 0.35:
            alpha0[i] = base + float(torch.empty(1).uniform_(-0.03, 0.03))
            dalpha0[i] = float(torch.empty(1).uniform_(-0.15, 0.15))
            theta0[i] = float(torch.empty(1).uniform_(-0.025, 0.025))
            dtheta0[i] = float(torch.empty(1).uniform_(-0.20, 0.20))
            app_tgt[i] = base
            fin_tgt[i] = base
        elif r < 0.65:
            # Boot-from-hang handoff (|th|<=3.8 deg, |dth|<=1.3 rad/s, |al|<=42 deg)
            alpha0[i] = base + float(torch.empty(1).uniform_(-0.72, 0.72))
            dalpha0[i] = float(torch.empty(1).uniform_(-0.5, 0.5))
            theta0[i] = float(torch.empty(1).uniform_(-0.066, 0.066))
            dtheta0[i] = float(torch.empty(1).uniform_(-1.3, 1.3))
            app_tgt[i] = base
            fin_tgt[i] = base
        elif r < 0.85 or real_pool is None:
            step_rad = float(torch.empty(1).uniform_(0.20, 0.80)) * (1.0 if torch.rand(1).item() > 0.5 else -1.0)
            alpha0[i] = base + float(torch.empty(1).uniform_(-0.02, 0.02))
            theta0[i] = float(torch.empty(1).uniform_(-0.025, 0.025))
            dtheta0[i] = float(torch.empty(1).uniform_(-0.20, 0.20))
            app_tgt[i] = base
            fin_tgt[i] = base + step_rad
        else:
            idx = int(torch.randint(0, real_pool.shape[0], (1,)).item())
            s = real_pool[idx]
            alpha0[i] = base + s[0]
            dalpha0[i] = s[1]
            theta0[i] = s[2]
            dtheta0[i] = s[3]
            app_tgt[i] = base
            fin_tgt[i] = base

    return torch.stack([alpha0, dalpha0, theta0, dtheta0], dim=-1), app_tgt, fin_tgt


def init_gentle_lqr_seed(model: StatefulMultiHorizonNNQ88) -> None:
    """
    Dual-zone gain-margin-safe ReLU seed:
      - Channels 0,1: Gentle inner PD + bandpass x8 (0.65) + arm (x2,x3,x4,x9), zero x5 feedback.
      - Channels 2,3: Emergency catch boost outside |theta_raw| > 2.45 deg (|x0| > 88).
      - Channels 4,5: Arm saturation plateau above |x2| > 140 (~7.5 deg) so large handoffs never slam.
    """
    with torch.no_grad():
        nn.init.orthogonal_(model.fc1.weight, gain=0.05)
        nn.init.orthogonal_(model.fc2.weight, gain=0.05)
        model.fc1.bias.zero_()
        model.fc2.bias.zero_()
        model.fc_out.weight.zero_()
        model.fc_out.bias.zero_()

        w_lp = torch.tensor(
            [1.80, 0.90, 1.25, 2.30, 0.18, 0.0, 0.45, 0.0, 0.65, 0.50, 0.0, 0.0],
            dtype=torch.float32,
        )
        t_inner = 20.0 / 256.0  # +-20 Q8.8 (~7.8 PWM subtle inner deadband)
        model.fc1.weight[0].zero_(); model.fc1.weight[0, :12].copy_(w_lp);  model.fc1.bias[0] = -t_inner
        model.fc1.weight[1].zero_(); model.fc1.weight[1, :12].copy_(-w_lp); model.fc1.bias[1] = -t_inner

        # Channels 2,3: Zero-lag emergency catch boost outside |theta_raw| > 2.45 deg (|x0| > 88)
        model.fc1.weight[2].zero_(); model.fc1.weight[2, 0] = 4.50;  model.fc1.bias[2] = -(88.0 * 4.50) / 256.0
        model.fc1.weight[3].zero_(); model.fc1.weight[3, 0] = -4.50; model.fc1.bias[3] = -(88.0 * 4.50) / 256.0

        # Channels 4,5: Soft clamp subtraction on arm error x2 above |x2| > 140
        model.fc1.weight[4].zero_(); model.fc1.weight[4, 2] = 1.25;  model.fc1.bias[4] = -(140.0 * 1.25) / 256.0
        model.fc1.weight[5].zero_(); model.fc1.weight[5, 2] = -1.25; model.fc1.bias[5] = -(140.0 * 1.25) / 256.0

        model.fc2.weight[0].zero_(); model.fc2.weight[0, 0] = 1.0; model.fc2.weight[0, 2] = 1.0; model.fc2.weight[0, 5] = 1.0
        model.fc2.weight[1].zero_(); model.fc2.weight[1, 1] = 1.0; model.fc2.weight[1, 3] = 1.0; model.fc2.weight[1, 4] = 1.0

        horizon_scales = (1.0, 0.90, 0.75, 0.50, 0.25)
        for k, sc in enumerate(horizon_scales[: model.out_dim]):
            model.fc_out.weight[k, 0] = sc
            model.fc_out.weight[k, 1] = -sc
            for c in range(2, min(10, model.fc2_dim)):
                model.fc_out.weight[k, c] = 0.008 * (1.0 if c % 2 == 0 else -1.0)


_DF16_CASES = (
    ("df_0p5", 0.5, 0.0, 0.0),
    ("df_1p5", 1.5, 0.0, 0.0),
    ("df_2p2", 2.2, 0.0, 0.0),
    ("df_3p5", 3.5, 0.0, 0.0),
    ("df_open_al12", 1.5, 0.0, 12.0),
    ("df_open_th1p0", 1.5, 1.0, 0.0),
)


@torch.no_grad()
def build_16hz_df_probe_features(device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes exact FPGA 16.2 Hz probe trajectories (Case 0 u_prev=0, Cases 1..5 unlocked u_prev=64 -> x10=0)."""
    T = 140
    B = len(_DF16_CASES)
    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    pre.reset(B, torch.device("cpu"))

    ts = np.arange(T, dtype=np.float64) * 0.001
    th_q16 = np.zeros((T, B), dtype=np.int64)
    al_q16 = np.zeros((T, B), dtype=np.int64)
    amps_rad = []
    for b, (_, amp_d, th_dc_d, al_dc_d) in enumerate(_DF16_CASES):
        amps_rad.append(math.radians(amp_d))
        th_rad = math.radians(th_dc_d) + math.radians(amp_d) * np.sin(2.0 * math.pi * 16.2 * ts)
        th_q16[:, b] = np.round(th_rad * 65536.0).astype(np.int64)
        al_q16[:, b] = int(round(math.radians(al_dc_d) * 17039.36))

    # Exact FPGA angle_sensor_reader.v 8-tap*125 + IIR(7864/65536) dtheta filter
    dth_iir = np.zeros(B, dtype=np.int64)
    steps_buf = np.zeros((8, B), dtype=np.int64)
    x_buf = torch.empty((T, B, 12), dtype=torch.float32)
    zeros_i = torch.zeros(B, dtype=torch.int64)
    u_prev_probe = torch.tensor([0, 64, 64, 64, 64, 64], dtype=torch.int64)

    for t in range(T):
        diff = th_q16[t] - (th_q16[t - 1] if t > 0 else th_q16[0])
        steps_buf[1:] = steps_buf[:-1]
        steps_buf[0] = diff
        raw_dth = steps_buf.sum(axis=0) * 125
        dth_iir = dth_iir + (((raw_dth - dth_iir) * 7864) >> 16)
        x_buf[t] = pre.step_int_exact(
            torch.from_numpy(th_q16[t]),
            torch.from_numpy(dth_iir),
            torch.from_numpy(al_q16[t]),
            zeros_i,
            u_prev_probe,
        ).float()

    dev = torch.device(device)
    return x_buf.to(dev), torch.tensor(amps_rad, dtype=torch.float32, device=dev)


def compute_16hz_df_loss(
    model: StatefulMultiHorizonNNQ88,
    probe_x: torch.Tensor,
    probe_amps: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 16.2 Hz describing-function gain penalty with closed-loop u_prev feedback."""
    T, B, _ = probe_x.shape
    dev = probe_x.device
    h = model.init_hidden(B, dev)
    u_prev = torch.zeros(B, dtype=torch.float32, device=dev)
    pwm_list = []
    for t in range(T):
        x_step = torch.cat(
            [
                probe_x[t, :, :5],
                torch.clamp(u_prev, -2560.0, 2560.0).unsqueeze(-1),
                probe_x[t, :, 6:11],
                torch.clamp(u_prev * 8.0, -512.0, 512.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        u0, _, h, _ = model.forward_step(x_step, h, return_aux=False)
        pwm_list.append(u0 * (25.0 / 64.0))
        u_prev = u0

    pwm_tail = torch.stack(pwm_list[78:], dim=0)  # [62, B] (~1 full 16.2 Hz cycle)
    pwm_ac = pwm_tail - pwm_tail.mean(dim=0, keepdim=True)
    ts = torch.arange(78, T, device=dev, dtype=torch.float32) * 0.001
    phase = (2.0 * math.pi * 16.2) * ts
    a1 = 2.0 * (pwm_ac * torch.sin(phase).unsqueeze(1)).mean(dim=0)
    b1 = 2.0 * (pwm_ac * torch.cos(phase).unsqueeze(1)).mean(dim=0)
    df_gains = torch.sqrt(a1 * a1 + b1 * b1 + 1e-6) / probe_amps

    loss_df = (
        2.5 * (F.relu(df_gains[0] - 300.0) / 1000.0) ** 2
        + 5.0 * (F.relu(df_gains[1] - 9200.0) / 1200.0) ** 2
        + 5.5 * (F.relu(df_gains[2] - 9600.0) / 1200.0) ** 2
        + 2.0 * (F.relu(df_gains[3] - 15800.0) / 2000.0) ** 2
        + 5.0 * (F.relu(df_gains[4] - 9600.0) / 1200.0) ** 2
        + 5.5 * (F.relu(df_gains[5] - 9600.0) / 1200.0) ** 2
    ) / 6.0
    return loss_df, df_gains.detach()


@torch.no_grad()
def evaluate_16hz_df_int64(model: StatefulMultiHorizonNNQ88, device: str = "cpu") -> Dict[str, float]:
    """Pure int64 hardware-exact 16.2 Hz Describing-Function & Gain-Margin verification."""
    model.eval()
    m_cpu = model.to(device)
    T = 600
    B = len(_DF16_CASES)
    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    pre.reset(B, torch.device(device))
    h = torch.zeros((B, m_cpu.gru_hidden), dtype=torch.int64, device=device)
    up = torch.zeros(B, dtype=torch.int64, device=device)

    ts = np.arange(T, dtype=np.float64) * 0.001
    th_q16 = np.zeros((T, B), dtype=np.int64)
    al_q16 = np.zeros((T, B), dtype=np.int64)
    amps_rad = np.zeros(B, dtype=np.float64)
    for b, (_, amp_d, th_dc_d, al_dc_d) in enumerate(_DF16_CASES):
        amps_rad[b] = math.radians(amp_d)
        th_rad = math.radians(th_dc_d) + math.radians(amp_d) * np.sin(2.0 * math.pi * 16.2 * ts)
        th_q16[:, b] = np.round(th_rad * 65536.0).astype(np.int64)
        al_q16[:, b] = int(round(math.radians(al_dc_d) * 17039.36))

    dth_iir = np.zeros(B, dtype=np.int64)
    steps_buf = np.zeros((8, B), dtype=np.int64)
    zeros_i = torch.zeros(B, dtype=torch.int64, device=device)
    pwms = np.zeros((T, B), dtype=np.float64)

    for t in range(T):
        diff = th_q16[t] - (th_q16[t - 1] if t > 0 else th_q16[0])
        steps_buf[1:] = steps_buf[:-1]
        steps_buf[0] = diff
        raw_dth = steps_buf.sum(axis=0) * 125
        dth_iir = dth_iir + (((raw_dth - dth_iir) * 7864) >> 16)
        x = pre.step_int_exact(
            torch.from_numpy(th_q16[t]).to(device),
            torch.from_numpy(dth_iir).to(device),
            torch.from_numpy(al_q16[t]).to(device),
            zeros_i,
            up,
        )
        u0_i, _, h = m_cpu.forward_step_int_exact(x, h)
        p_raw = torch.clamp((u0_i * 25) >> 6, -1000, 1000)
        p_mute = torch.where(p_raw.abs() <= 14, torch.zeros_like(p_raw), p_raw)
        pwms[t] = p_mute.cpu().numpy()
        up = u0_i

    pw_tail = pwms[250:]
    pw_ac = pw_tail - pw_tail.mean(axis=0, keepdims=True)
    phase = 2.0 * math.pi * 16.2 * ts[250:]
    a1 = 2.0 * np.mean(pw_ac * np.sin(phase)[:, None], axis=0)
    b1 = 2.0 * np.mean(pw_ac * np.cos(phase)[:, None], axis=0)
    gains = np.hypot(a1, b1) / amps_rad

    out = {name: round(float(gains[idx]), 1) for idx, (name, _, _, _) in enumerate(_DF16_CASES)}
    df_active_max = float(np.max(gains[[1, 2, 4, 5]]))
    out["df_active_max"] = round(df_active_max, 1)
    out["gm_16hz_db"] = round(-20.0 * math.log10(max(1.0, df_active_max) * 0.000053), 2)
    return out


@torch.no_grad()
def collect_teacher_sequences(
    device: str,
    real_pool: Optional[torch.Tensor],
    n_seqs: int = 80,
    seq_len: int = 2400,
    mix_model: Optional[StatefulMultiHorizonNNQ88] = None,
    mix_alpha: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collects trajectories using Bandpass + Soft-Dth-Knee Gain-Margin-Safe teacher."""
    env = FurutaTorchEnv(
        batch_size=n_seqs,
        device=device,
        domain_rand=True,
        profile="real_hw_2026",
        fric_comp_mode="mute_only",
        ode_method="heun",
    )
    init_s, app_t, fin_t = sample_step4_batch(n_seqs, device, real_pool)
    env.reset(init_state=init_s, target_alpha=fin_t)
    apply_hw_domain_rand_rig_span(env)
    env.applied_target_alpha = app_t.clone()

    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    pre.reset(n_seqs, torch.device(device))
    u_prev = torch.zeros(n_seqs, device=device)
    h_mix = mix_model.init_hidden(n_seqs, torch.device(device)) if mix_model is not None else None

    xi_buf = torch.empty((seq_len, n_seqs, 12), dtype=torch.float32, device=device)
    u_buf = torch.empty((seq_len, n_seqs), dtype=torch.float32, device=device)
    st_buf = torch.empty((seq_len, n_seqs, 4), dtype=torch.float32, device=device)

    lag = HardwareLagWrapper(n_seqs, device)
    lag.reset(rand_lag=True)

    # Verified Dual-Zone Gain-Margin-Safe Teacher (DZ5_lock):
    #   Zone 1 (<=2.45°): low 16.2 Hz DF (mid <= 9,800 PWM/rad; GM >= +5.7 dB), 0/96 Rigid trips
    #   Zone 2 (>2.45°): strong catch (14000) + outward damping (580) + zero-lag gate override
    k_th, k_dth, k_bp = 7400.0, 225.0, 165.0
    k_al, k_dal, arm_cap = 1550.0, 640.0, 470.0
    k_x9, x9_sat = 0.70, 360.0
    catch_rad, catch_p, catch_d = math.radians(2.45), 14000.0, 580.0
    cone_th, cone_dbp, cone_dlp, cone_al, cone_dal = math.radians(1.35), 0.50, 0.90, math.radians(7.0), 0.60
    th_lp = torch.zeros(n_seqs, device=device)
    dth_lp = torch.zeros(n_seqs, device=device)

    for t in range(seq_len):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, fin_t)
        obs_hw = extract_exact_hw_obs_from_env(env, eval_mode=True)
        xi = pre.step_int_exact(
            torch.floor(obs_hw["theta_q16"]).to(torch.int64),
            torch.floor(obs_hw["dtheta_q16"]).to(torch.int64),
            torch.floor(obs_hw["alpha_err_ctrl_q16"]).to(torch.int64),
            torch.floor(obs_hw["dalpha_ctrl_q16"]).to(torch.int64),
            torch.round(u_prev).to(torch.int64),
        ).float()

        th_raw = obs_hw["theta_q16"] / 65536.0
        dth_raw = obs_hw["dtheta_q16"] / 65536.0
        dth_bp = xi[:, 8] / 393.0
        al_obs = obs_hw["alpha_err_ctrl_q16"] / 17039.36
        dal_obs = obs_hw["dalpha_ctrl_q16"] / 17039.36
        u_int = k_x9 * torch.clamp(xi[:, 9], -x9_sat, x9_sat)
        th_c = th_raw + u_int / k_th

        th_lp = 0.86 * th_lp + 0.14 * th_c
        dth_lp = 0.86 * dth_lp + 0.14 * dth_raw

        excess_th = torch.relu(th_raw.abs() - catch_rad)
        u_catch_p = catch_p * torch.sign(th_raw) * excess_th
        catch_blend = torch.clamp(excess_th / math.radians(0.6), 0.0, 1.0)
        outward_mask = ((th_raw * dth_raw) > 0.0).float()
        u_catch_d = catch_d * catch_blend * outward_mask * dth_raw

        u_arm = torch.clamp(k_al * al_obs, -arm_cap, arm_cap) + k_dal * dal_obs
        u_pd = k_th * th_c + k_dth * dth_raw + k_bp * dth_bp + u_catch_p + u_catch_d + u_arm

        e = torch.sqrt(
            (th_lp / cone_th) ** 2
            + (dth_bp / cone_dbp) ** 2
            + (dth_lp / cone_dlp) ** 2
            + (al_obs / cone_al) ** 2
            + (dal_obs / cone_dal) ** 2
            + 1e-6
        )
        dwell_norm = torch.clamp(xi[:, 10] / 25.0, 0.0, 1.0)
        gate = torch.maximum(
            torch.clamp((e - (0.90 + 0.35 * dwell_norm)) / 0.45, 0.0, 1.0),
            catch_blend,
        )
        u_tea = torch.clamp(gate * u_pd, -2560.0, 2560.0)

        if mix_model is not None and mix_alpha > 0.0 and h_mix is not None:
            u_nn, _, h_mix, _ = mix_model.forward_step(xi, h_mix, return_aux=False)
            u_exec = torch.round((1.0 - mix_alpha) * u_tea + mix_alpha * u_nn)
        else:
            u_exec = torch.round(u_tea)

        xi_buf[t] = xi
        u_buf[t] = torch.round(u_tea)
        st_buf[t] = env.state
        u_prev = u_exec

        pwm_raw = u_q88_to_pwm(u_exec)
        u_motor = torch.where(pwm_raw.abs() <= 14.0, torch.zeros_like(u_exec), u_exec)
        u_lag = lag.step_motor(u_motor)
        dist = None
        if 700 <= t < 730:
            dist = (torch.rand(n_seqs, device=device) < 0.35).float() * torch.empty(n_seqs, device=device).uniform_(-0.004, 0.004)
        env.step(u_lag, disturb_pend_torque=dist)
        env.u_prev_q88 = u_exec

    return xi_buf, u_buf, st_buf


def stage0_distill(
    model: StatefulMultiHorizonNNQ88,
    sim_dev: str,
    sgd_dev: str,
    real_pool_sim: Optional[torch.Tensor],
    steps: int = 480,
) -> None:
    if steps <= 0:
        return
    t0 = time.perf_counter()
    half = steps // 2
    rounds = [
        (1, half, None, 0.0, 5.5e-3),
        (2, steps - half, model, 0.25, 2.5e-3),
    ]
    win = 112
    max_off = 80
    st_scale = torch.tensor([10.0, 2.0, 20.0, 2.0], device=sgd_dev)
    hor_w = torch.tensor([6.0, 0.20, 0.12, 0.06, 0.03], device=sgd_dev).view(1, 5)
    probe_x, probe_amps = build_16hz_df_probe_features(sgd_dev)

    for rnd_idx, rnd_steps, m_mix, alpha_mix, lr0 in rounds:
        if rnd_steps <= 0:
            continue
        model_cpu = model.to(sim_dev).eval() if m_mix is not None else None
        if model_cpu is not None:
            model_cpu.set_qat(False)
        xi_buf, u_buf, st_buf = collect_teacher_sequences(
            sim_dev, real_pool_sim, n_seqs=96, seq_len=2800, mix_model=model_cpu, mix_alpha=alpha_mix
        )
        xi_s = xi_buf.to(sgd_dev)
        u_s = u_buf.to(sgd_dev)
        st_s = st_buf.to(sgd_dev)
        T, B, _ = xi_s.shape

        model.to(sgd_dev).train()
        model.set_qat(False)
        opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=1e-5, eps=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rnd_steps, eta_min=1.5e-4)
        t_cur = 0
        h = model.init_hidden(B, torch.device(sgd_dev))
        for s in range(1, rnd_steps + 1):
            if t_cur + win + max_off + 1 >= T:
                t_cur = 0
                h = model.init_hidden(B, torch.device(sgd_dev))
            loss = torch.tensor(0.0, device=sgd_dev)
            u0_acc = 0.0
            for dt in range(win):
                tt = t_cur + dt
                u0, u_hor, h, aux = model.forward_step(xi_s[tt], h, return_aux=True)
                targets_h = torch.stack([u_s[tt + k] for k in LOOKAHEAD_STEPS], dim=-1)
                in_q = (u_s[tt].abs() <= 40.0).float().unsqueeze(-1)
                w_h = (1.0 + 1.0 * in_q) * hor_w
                err_mat = F.smooth_l1_loss(u_hor / 256.0, targets_h / 256.0, reduction="none")
                loss = loss + (w_h * err_mat).mean()
                u0_acc += float(err_mat[:, 0].mean().detach())
                ds15 = (st_s[tt + 15] - st_s[tt]) * st_scale
                ds40 = (st_s[tt + 40] - st_s[tt]) * st_scale
                loss = loss + 0.12 * F.smooth_l1_loss(aux, torch.cat([ds15, ds40], dim=-1))
            loss = loss / float(win)
            if s % 2 == 0:
                loss_df, _ = compute_16hz_df_loss(model, probe_x, probe_amps)
                loss = loss + 0.85 * loss_df
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            h = h.detach()
            t_cur += win
            if s % 80 == 0 or s == rnd_steps:
                print(f"[S0_R{rnd_idx} {s:3d}/{rnd_steps} {time.perf_counter()-t0:4.1f}s] loss={float(loss.detach()):.4f} u0_err={u0_acc/win:.4f}", flush=True)
    model.to(sim_dev)


def run_bptt_chunk(
    env: FurutaTorchEnv,
    preproc: MultiScalePreprocQ88,
    model: StatefulMultiHorizonNNQ88,
    h_state: torch.Tensor,
    final_target: torch.Tensor,
    chunk_steps: int,
    step_offset: int,
    quiet_scale: float,
    lock_width: float = 0.016,
    disturb_mask: Optional[torch.Tensor] = None,
    lag: Optional[HardwareLagWrapper] = None,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor]:
    u0_hist, uhor_hist, aux_hist = [], [], []
    pwm_hist, pwm_prev_hist = [], []
    th_hist, dth_hist, al_err_hist, dal_hist, st_hist = [], [], [], [], []

    B = env.batch_size
    for t in range(chunk_steps):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, final_target)
        obs_hw = extract_exact_hw_obs_from_env(env, eval_mode=False)
        x12 = preproc.step_qat(obs_hw, env.u_prev_q88)
        u0, u_hor, h_state, aux_ds = model.forward_step(x12, h_state, return_aux=True)

        pwm_raw = u_q88_to_pwm(u0)
        pwm_prev_cmd = u_q88_to_pwm(env.u_prev_q88.detach())

        muted = (pwm_raw.abs() <= 14.0)
        u_motor = torch.where(muted, 0.05 * u0 + (0.0 - 0.05 * u0).detach(), u0)
        u_eff = lag.step_motor(u_motor) if lag is not None else u_motor

        dist = disturb_mask if (disturb_mask is not None and 80 <= t < 110) else None
        env.step(u_eff, disturb_pend_torque=dist)
        env.u_prev_q88 = torch.clamp(u0, -2560.0, 2560.0)

        u0_hist.append(u0)
        uhor_hist.append(u_hor)
        aux_hist.append(aux_ds)
        pwm_hist.append(pwm_raw)
        pwm_prev_hist.append(pwm_prev_cmd)
        th_hist.append(env.state[:, 2])
        dth_hist.append(env.state[:, 3])
        al_err_hist.append(env.state[:, 0] - env.applied_target_alpha)
        dal_hist.append(env.state[:, 1])
        st_hist.append(env.state)

    th_t = torch.stack(th_hist, dim=0)
    dth_t = torch.stack(dth_hist, dim=0)
    al_t = torch.stack(al_err_hist, dim=0)
    dal_t = torch.stack(dal_hist, dim=0)
    pwm_t = torch.stack(pwm_hist, dim=0)
    pwm_p = torch.stack(pwm_prev_hist, dim=0)
    u0_t = torch.stack(u0_hist, dim=0)
    uhor_t = torch.stack(uhor_hist, dim=0)
    aux_t = torch.stack(aux_hist, dim=0)
    st_t = torch.stack(st_hist, dim=0)

    fell = (th_t.abs() > 0.49).float()
    alive = torch.cumprod(1.0 - fell, dim=0)
    alive_sum = alive.sum().clamp(min=1.0)

    wd_hinge1 = F.relu(th_t.abs() - 0.042)
    wd_hinge2 = F.relu(th_t.abs() - 0.075)
    loss_th = (
        22.0 * (alive * (th_t ** 2)).sum()
        + 4.5 * (alive * (dth_t ** 2)).sum()
        + 1000.0 * (wd_hinge1 ** 2).sum()
        + 5500.0 * (wd_hinge2 ** 2).sum()
        + 400.0 * fell.sum()
    ) / float(chunk_steps * B)

    rem_ramp = (final_target - env.applied_target_alpha).abs()
    is_ramp_settled = (rem_ramp < 0.04).float().unsqueeze(0)
    al_excess = F.relu(al_t.abs() - ARM_TOLERANCE_RAD)
    v_des = (-1.6 * torch.tanh(2.0 * torch.sign(al_t) * F.relu(al_t.abs() - 0.025))).detach()
    term_w = torch.ones((chunk_steps, 1), device=env.device)
    if chunk_steps >= 60:
        term_w[-60:] = 2.5
    loss_arm = (
        (alive * term_w * (22.0 * (al_excess ** 2) + 0.45 * (al_t ** 2))).sum()
        + (alive * 3.0 * ((dal_t - v_des) ** 2)).sum()
        + (alive * is_ramp_settled * 1.2 * (dal_t ** 2)).sum()
    ) / alive_sum

    t_idx = torch.arange(chunk_steps, device=env.device, dtype=torch.float32).unsqueeze(1) + float(step_offset)
    dwell_ramp = torch.sigmoid(0.015 * (t_idx - 420.0))
    w_lockable = (
        alive
        * is_ramp_settled
        * torch.exp(-(th_t / lock_width) ** 2 - (dth_t / (lock_width * 10.0)) ** 2 - (al_excess / 0.05) ** 2)
    ).detach()

    pwm_abs = pwm_t.abs()
    pwm_margin_excess = F.relu(pwm_abs - 10.0) / 14.0
    loss_quiet_gate = (
        w_lockable * dwell_ramp * (
            5.5 * (pwm_margin_excess ** 2)
            + 0.95 * F.relu(pwm_abs - 13.0) / 14.0
            + 0.12 * ((pwm_t / 14.0) ** 2)
        )
    ).sum() / alive_sum

    was_quiet_prev = (pwm_p.abs() <= 14.0).float()
    du_pwm = (pwm_t - pwm_p) / 20.0
    quiet_exit_jump = was_quiet_prev * w_lockable * F.relu(pwm_abs - 14.0) / 14.0
    loss_smooth = (
        alive * (
            (1.10 + 4.0 * torch.maximum(w_lockable, was_quiet_prev * is_ramp_settled)) * (du_pwm ** 2)
            + 5.0 * (quiet_exit_jump ** 2)
        )
    ).sum() / alive_sum

    # Explicit 15-30Hz anti-chatter second-difference regularization (crushes 17Hz oscillation cleanly)
    loss_hf = torch.tensor(0.0, device=env.device)
    if chunk_steps >= 4:
        d2_pwm = (pwm_t[2:] - 2.0 * pwm_t[1:-1] + pwm_t[:-2]) / 22.0
        a2 = alive[2:] * alive[:-2]
        loss_hf = 1.60 * (a2 * (d2_pwm ** 2)).sum() / alive_sum

    loss_quiet_total = quiet_scale * (loss_quiet_gate + loss_smooth) + 0.25 * loss_smooth + loss_hf
    loss_effort = (
        0.08 * (alive * ((u0_t / 256.0) ** 2)).sum()
        + 0.90 * (alive * (F.relu(pwm_abs - 300.0) / 300.0) ** 2).sum()
    ) / alive_sum

    loss_horizon = torch.tensor(0.0, device=env.device)
    for idx_k, offset_ms in enumerate(LOOKAHEAD_STEPS[1:], start=1):
        if offset_ms < chunk_steps:
            u_pred = uhor_t[:-offset_ms, :, idx_k]
            u_fut = u0_t[offset_ms:, :].detach()
            a_mask = alive[offset_ms:, :]
            loss_horizon = loss_horizon + 0.15 * F.smooth_l1_loss(u_pred * a_mask / 256.0, u_fut * a_mask / 256.0)

    loss_aux = torch.tensor(0.0, device=env.device)
    if chunk_steps > 40:
        ds15 = (st_t[15:-25] - st_t[:-40]).detach() * torch.tensor([10.0, 2.0, 20.0, 2.0], device=env.device)
        ds40 = (st_t[40:] - st_t[:-40]).detach() * torch.tensor([10.0, 2.0, 20.0, 2.0], device=env.device)
        m40 = alive[40:, :].unsqueeze(-1)
        loss_aux = 0.20 * F.smooth_l1_loss(aux_t[:-40] * m40, torch.cat([ds15, ds40], dim=-1) * m40)

    total_loss = loss_th + loss_arm + loss_quiet_total + loss_effort + loss_horizon + loss_aux

    with torch.no_grad():
        stats = {
            "loss": float(total_loss),
            "quiet": 100.0 * float((pwm_abs <= 14.0).float().mean()),
            "max_th_deg": math.degrees(float(th_t.abs().max())),
        }

    env.detach_state()
    preproc.detach_state()
    if lag is not None:
        lag.detach_state()
    return total_loss, stats, h_state.detach()


@torch.no_grad()
def evaluate_step4_int64_gate(
    model: StatefulMultiHorizonNNQ88,
    device: str = "cpu",
    steps: int = 3600,
    delay_ms: int = 0,
    tau_m_s: float = 0.0,
) -> Dict[str, object]:
    """Single-pass batched pure-int64 offline gate across 4 regimes (total B=96) + HW 2ms watchdog + optional lag."""
    model.eval()
    m_cpu = model.to(device)
    g = 24
    B = 4 * g

    init_s = torch.zeros(B, 4, device=device)
    fin_t = torch.zeros(B, device=device)
    # G0: settled_0
    init_s[0:g, 2] = torch.linspace(-0.02, 0.02, g, device=device)
    init_s[0:g, 0] = torch.linspace(-0.015, 0.015, g, device=device)
    # G1: hw_entry_34 (both +-34 deg)
    init_s[g:2*g] = torch.tensor([math.radians(33.92), -0.01, math.radians(1.76), -1.05], device=device)
    init_s[g+g//2:2*g] = -init_s[g+g//2:2*g]
    # G2: catch_4deg
    init_s[2*g:3*g, 0] = torch.linspace(-0.25, 0.25, g, device=device)
    init_s[2*g:3*g, 2] = torch.linspace(-0.07, 0.07, g, device=device)
    init_s[2*g:3*g, 3] = torch.tensor([(1.0 if i % 2 == 0 else -1.0) * 1.1 for i in range(g)], device=device)
    # G3: step_45 (Mode 2 ramp finishes at 2230ms, lock evaluated 2400..3600ms)
    fin_t[3*g:4*g] = math.radians(45.0)

    torch.manual_seed(90125)
    env = FurutaTorchEnv(
        batch_size=B,
        device=device,
        domain_rand=True,
        profile="real_hw_2026",
        fric_comp_mode="mute_only",
        ode_method="heun",
    )
    env.reset(init_state=init_s, target_alpha=fin_t)
    apply_hw_domain_rand_rig_span(env)
    env.applied_target_alpha = torch.zeros(B, device=device)

    lag = HardwareLagWrapper(B, device) if (delay_ms > 0 or tau_m_s > 0.0) else None
    if lag is not None:
        lag.reset(delay_ms=delay_ms, tau_m_s=tau_m_s, rand_lag=False)

    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    pre.reset(B, torch.device(device))
    h = torch.zeros((B, m_cpu.gru_hidden), dtype=torch.int64, device=device)

    pwms = np.zeros((steps, B), dtype=np.float64)
    ths_phys = np.zeros((steps, B), dtype=np.float64)
    ths_meas = np.zeros((steps, B), dtype=np.float64)
    als = np.zeros((steps, B), dtype=np.float64)

    for t in range(steps):
        env.applied_target_alpha = step_mode2_ramp(env.applied_target_alpha, fin_t)
        obs_hw = extract_exact_hw_obs_from_env(env, eval_mode=True)
        feats = pre.step_int_exact(
            torch.floor(obs_hw["theta_q16"]).to(torch.int64),
            torch.floor(obs_hw["dtheta_q16"]).to(torch.int64),
            torch.floor(obs_hw["alpha_err_ctrl_q16"]).to(torch.int64),
            torch.floor(obs_hw["dalpha_ctrl_q16"]).to(torch.int64),
            torch.round(env.u_prev_q88).to(torch.int64),
        )
        u0_i, _, h = m_cpu.forward_step_int_exact(feats, h)
        u0_f = u0_i.to(torch.float32)
        pwm_raw = u_q88_to_pwm(u0_f)
        u_motor = torch.where(pwm_raw.abs() <= 14.0, torch.zeros_like(u0_f), u0_f)
        p_mute = torch.where(pwm_raw.abs() <= 14.0, torch.zeros_like(pwm_raw), pwm_raw)
        if lag is not None:
            u_eff = lag.step_motor(u_motor)
            env.pwm_prev.copy_(u_q88_to_pwm(u_eff))
            env.step(u_eff)
        else:
            env.step(u_motor)
        env.u_prev_q88 = u0_f
        pwms[t] = p_mute.numpy()
        ths_phys[t] = np.degrees(env.state[:, 2].numpy())
        ths_meas[t] = np.degrees(obs_hw["theta_q16"].numpy() / 65536.0)
        als[t] = np.degrees((env.state[:, 0] - env.applied_target_alpha).numpy())

    per_scen = {}
    s200_list, cross_list, al_list, trip_hw_list, trip_phys_list, maxth_list = [], [], [], [], [], []
    names_and_win = [("settled_0", 800, 3600), ("hw_entry_34", 1600, 3600), ("catch_4deg", 1000, 3600), ("step_45", 2400, 3600)]

    for gi, (gname, ws, we) in enumerate(names_and_win):
        sl = slice(gi * g, (gi + 1) * g)
        tp = ths_phys[:, sl]
        tm = ths_meas[:, sl]
        # Hardware exact watchdog: |th_meas| > 8.5 (1ms) OR |th_meas| > 6.5 (2 consec ms)
        over65 = np.abs(tm) > 6.5
        consec65 = over65[1:] & over65[:-1]
        hw_tripped = np.any(np.abs(tm) > 8.5, axis=0) | np.any(consec65, axis=0)
        phys_tripped = np.any(np.abs(tp) > 6.5, axis=0)
        falls = int(np.sum(np.any(np.abs(tp) > 30.0, axis=0)))

        sp = pwms[ws:we, sl]
        sa = als[ws:we, sl]
        s200s, crosses = [], []
        for b in range(g):
            mm = compute_sustain_lock_metrics(sp[:, b])
            s200s.append(mm["sustain_200ms_pct"])
            crosses.append(mm["cross14_hz"])

        t_hw = int(np.sum(hw_tripped))
        t_ph = int(np.sum(phys_tripped))
        m_s200 = float(np.mean(s200s))
        m_cross = float(np.mean(crosses))
        m_alrms = float(np.sqrt(np.mean(sa ** 2)))
        m_maxth = float(np.max(np.abs(tp)))
        m_quiet = float(np.mean(np.abs(sp) <= 14.0) * 100.0)
        per_scen[gname] = {
            "hw_trips": t_hw,
            "phys_trips": t_ph,
            "B": g,
            "falls": falls,
            "max_th_phys": m_maxth,
            "sustain_200ms": m_s200,
            "quiet": m_quiet,
            "cross14_hz": m_cross,
            "al_rms": m_alrms,
            "pwm_std": float(np.std(sp)),
        }
        trip_hw_list.append(t_hw / g * 100.0)
        trip_phys_list.append(t_ph / g * 100.0)
        s200_list.append(m_s200)
        cross_list.append(m_cross)
        al_list.append(m_alrms)
        maxth_list.append(m_maxth)

    max_hw_trip_pct = float(max(trip_hw_list))
    max_phys_trip_pct = float(max(trip_phys_list))
    avg_s200 = float(np.mean(s200_list))
    avg_cross = float(np.mean(cross_list))
    max_al_rms = float(max(al_list))
    worst_th = float(max(maxth_list))

    score = (
        avg_s200
        - 0.4 * avg_cross
        - 1.2 * max(0.0, max_al_rms - 6.0)
        - 30.0 * max_hw_trip_pct
        - 20.0 * max_phys_trip_pct
        - 5.0 * max(0.0, worst_th - 5.2)
    )
    return {
        "score": score,
        "max_hw_trip_pct": max_hw_trip_pct,
        "max_phys_trip_pct": max_phys_trip_pct,
        "worst_th_deg": worst_th,
        "avg_s200": avg_s200,
        "settled_s200": per_scen["settled_0"]["sustain_200ms"],
        "entry34_s200": per_scen["hw_entry_34"]["sustain_200ms"],
        "step45_s200": per_scen["step_45"]["sustain_200ms"],
        "avg_cross": avg_cross,
        "max_al_rms": max_al_rms,
        "per_scen": per_scen,
    }


def export_bank1_hex(model: StatefulMultiHorizonNNQ88, hex_path: str) -> None:
    d = model.export_deployed_integer_dict()
    order = [
        d["gru_z_w"], d["gru_z_b"], d["gru_r_w"], d["gru_r_b"], d["gru_n_w"], d["gru_n_b"],
        d["fc1_w"], d["fc1_b"], d["fc2_w"], d["fc2_b"], d["fc_out0_w"], d["fc_out0_b"],
    ]
    flat = []
    for arr in order:
        flat.extend(arr.flatten().astype(np.int32).tolist())
    assert len(flat) == 6041
    with open(hex_path, "w", encoding="utf-8") as f:
        for w in flat:
            f.write(f"{(int(w) & 0xFFFF):04X}\n")
    print(f"[Export] Wrote 6,041 words to {hex_path}", flush=True)


@torch.no_grad()
def run_diag_probe(model: StatefulMultiHorizonNNQ88, device: str = "cpu") -> None:
    """Prints integer Q8.8 PWM probe responses before touching COM4 hardware."""
    model.eval()
    m_cpu = model.to(device)
    pre = MultiScalePreprocQ88(enc_scale_shift=0)
    print("\n=== Step 4 Pure-Int64 Diag Sensitivity Probe ===", flush=True)
    cases = [
        ("zero_lock (0,0,0)", 0.0, 0.0, 0.0, 0.0),
        ("small_th (1.0,0,0)", 1.0, 0.0, 0.0, 0.0),
        ("med_th (2.11,0,0)", 2.11, 0.0, 0.0, 0.0),
        ("deriv_1 (0,1.0,0)", 0.0, 1.0, 0.0, 0.0),
        ("boot_nn (+1.76,-1.05,al=33.9)", 1.76, -1.05, 33.92, -0.01),
        ("nn1_entry (-1.06,-0.60,al=8.65)", -1.06, -0.60, 8.65, 0.19),
    ]
    for label, th_d, dth_r, al_d, dal_r in cases:
        pre.reset(1, torch.device(device))
        h = torch.zeros((1, m_cpu.gru_hidden), dtype=torch.int64, device=device)
        up = torch.zeros(1, dtype=torch.int64, device=device)
        p_t0 = 0
        p_steady = 0
        for step_k in range(120):
            x = pre.step_int_exact(
                torch.tensor([int(round(math.radians(th_d) * 65536.0))], dtype=torch.int64),
                torch.tensor([int(round(dth_r * 65536.0))], dtype=torch.int64),
                torch.tensor([int(round(math.radians(al_d) * 17039.36))], dtype=torch.int64),
                torch.tensor([int(round(dal_r * 17039.36))], dtype=torch.int64),
                up,
            )
            u0_i, _, h = m_cpu.forward_step_int_exact(x, h)
            pwm_i = int(max(-1000, min(1000, (int(u0_i.item()) * 25) >> 6)))
            if step_k == 0:
                p_t0 = pwm_i
            p_steady = pwm_i
            up = u0_i
        print(f"  {label:32s}: pwm_t0={p_t0:+5d}, pwm_steady={p_steady:+5d}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Step 4 Plan-A Hardware-Aligned NN Trainer (Fast CPU/GPU)")
    p.add_argument("--sim-device", type=str, default="cpu")
    p.add_argument("--sgd-device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--stage0-steps", type=int, default=600)
    p.add_argument("--stage1-eps", type=int, default=14)
    p.add_argument("--stage2-eps", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--seed", type=int, default=202611)
    p.add_argument("--save-pt", type=str, default="simulation/mlp_ctrl_v2_step4_bank1.pt")
    p.add_argument("--save-hex", type=str, default="furuta_lqr_ctrl/src/nn_v2_weights_bank1.hex")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"[Step 4 Plan-A] sim={args.sim_device}, sgd={args.sgd_device}", flush=True)

    real_pool = load_real_hw_init_pool(args.sim_device)
    print(f"[InitPool] Loaded {0 if real_pool is None else real_pool.shape[0]} recorded HW states", flush=True)

    model = StatefulMultiHorizonNNQ88().to(args.sim_device)
    init_gentle_lqr_seed(model)
    preproc = MultiScalePreprocQ88(enc_scale_shift=0)

    def _dual_gate() -> Tuple[Dict[str, object], Dict[str, object], Dict[str, float], float, float]:
        ev_r = evaluate_step4_int64_gate(model, device=args.sim_device, delay_ms=0, tau_m_s=0.0)
        ev_l = evaluate_step4_int64_gate(model, device=args.sim_device, delay_ms=2, tau_m_s=0.006)
        df16 = evaluate_16hz_df_int64(model, device=args.sim_device)
        tot_tr = ev_r["max_hw_trip_pct"] + ev_r["max_phys_trip_pct"] + ev_l["max_hw_trip_pct"] + ev_l["max_phys_trip_pct"]
        if df16["df_active_max"] > 11000.0 or df16["df_3p5"] > 17200.0 or df16["df_0p5"] > 1400.0:
            tot_tr += 100.0
        df_pen = 0.02 * max(0.0, df16["df_active_max"] - 10200.0) + 0.03 * max(0.0, df16["df_0p5"] - 800.0)
        comb_score = 0.5 * (float(ev_r["score"]) + float(ev_l["score"])) - df_pen
        return ev_r, ev_l, df16, tot_tr, comb_score

    init_r, init_l, init_df, init_tr, _ = _dual_gate()
    print(
        f"[Iter 0 LQR Seed int64] Rigid(trip={init_r['max_hw_trip_pct']:.1f}%/{init_r['max_phys_trip_pct']:.1f}% wth={init_r['worst_th_deg']:.2f}°) | "
        f"Lag2+6(trip={init_l['max_hw_trip_pct']:.1f}%/{init_l['max_phys_trip_pct']:.1f}% wth={init_l['worst_th_deg']:.2f}°) | "
        f"DF16(0.5={init_df['df_0p5']:.0f}, mid={init_df['df_active_max']:.0f}, 3.5={init_df['df_3p5']:.0f}, GM={init_df['gm_16hz_db']:+.1f}dB)",
        flush=True,
    )

    best_trips = 1e9
    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ev = {"rigid": init_r, "lag26": init_l, "df16": init_df}

    stage0_distill(model, args.sim_device, args.sgd_device, real_pool, steps=args.stage0_steps)
    s0_r, s0_l, s0_df, s0_tr, s0_sc = _dual_gate()
    print(
        f"[S0 POST int64] Rigid(trip={s0_r['max_hw_trip_pct']:.1f}%/{s0_r['max_phys_trip_pct']:.1f}% wth={s0_r['worst_th_deg']:.2f}° s2={s0_r['avg_s200']:.1f}% al={s0_r['max_al_rms']:.1f}°) | "
        f"Lag2+6(trip={s0_l['max_hw_trip_pct']:.1f}%/{s0_l['max_phys_trip_pct']:.1f}% wth={s0_l['worst_th_deg']:.2f}° s2={s0_l['avg_s200']:.1f}% cr={s0_l['avg_cross']:.1f}Hz) | "
        f"DF16(0.5={s0_df['df_0p5']:.0f}, mid={s0_df['df_active_max']:.0f}, 3.5={s0_df['df_3p5']:.0f}, GM={s0_df['gm_16hz_db']:+.1f}dB)",
        flush=True,
    )
    best_trips = s0_tr
    best_score = s0_sc
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ev = {"rigid": s0_r, "lag26": s0_l, "df16": s0_df}
    torch.save({"state_dict": best_state, "eval": best_ev}, args.save_pt)

    env = FurutaTorchEnv(
        batch_size=args.batch_size,
        device=args.sim_device,
        domain_rand=True,
        profile="real_hw_2026",
        fric_comp_mode="mute_only",
        ode_method="heun",
    )
    lag = HardwareLagWrapper(args.batch_size, args.sim_device)
    probe_x_sim, probe_amps_sim = build_16hz_df_probe_features(args.sim_device)

    def _run_stage(stage_num: int, n_eps: int, lr_start: float, lr_end: float, use_qat: bool) -> None:
        nonlocal best_trips, best_score, best_state, best_ev
        if n_eps <= 0:
            return
        model.to(args.sim_device).set_qat(use_qat)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-5, eps=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_eps, eta_min=lr_end)
        t0 = time.perf_counter()

        for ep in range(1, n_eps + 1):
            model.train()
            init_s, app_t, fin_t = sample_step4_batch(args.batch_size, args.sim_device, real_pool)
            env.reset(init_state=init_s, target_alpha=fin_t)
            apply_hw_domain_rand_rig_span(env)
            env.applied_target_alpha = app_t.clone()
            lag.reset(rand_lag=True)
            preproc.reset(args.batch_size, torch.device(args.sim_device))
            h_state = model.init_hidden(args.batch_size, torch.device(args.sim_device))

            prog = ep / max(1, n_eps)
            q_scale = (0.35 + 0.55 * prog) if stage_num == 1 else 0.90
            lock_w = 0.017 if stage_num == 1 else 0.013

            ep_loss, ep_maxth, ep_q = [], [], []
            for ch in range(6):
                dist = None
                if ch == 1:
                    dist = (torch.rand(args.batch_size, device=args.sim_device) < 0.35).float() * torch.empty(args.batch_size, device=args.sim_device).uniform_(-0.004, 0.004)
                opt.zero_grad(set_to_none=True)
                loss, st, h_state = run_bptt_chunk(
                    env=env,
                    preproc=preproc,
                    model=model,
                    h_state=h_state,
                    final_target=fin_t,
                    chunk_steps=260,
                    step_offset=ch * 260,
                    quiet_scale=q_scale,
                    lock_width=lock_w,
                    disturb_mask=dist,
                    lag=lag,
                )
                if ch in (1, 3, 5):
                    loss_df, _ = compute_16hz_df_loss(model, probe_x_sim, probe_amps_sim)
                    loss = loss + 8.0 * loss_df
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                ep_loss.append(st["loss"])
                ep_maxth.append(st["max_th_deg"])
                ep_q.append(st["quiet"])

            sched.step()
            if ep % args.eval_every == 0 or ep == n_eps:
                ev_r, ev_l, ev_df, ev_tr, ev_sc = _dual_gate()
                improved = ""
                if (ev_tr < best_trips) or (ev_tr == best_trips and ev_sc > best_score):
                    best_trips = ev_tr
                    best_score = ev_sc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_ev = {"rigid": ev_r, "lag26": ev_l, "df16": ev_df}
                    torch.save({"state_dict": best_state, "eval": best_ev}, args.save_pt)
                    improved = " *BEST*"
                print(
                    f"[S{stage_num}{'_QAT' if use_qat else '_FLT'} {ep:2d}/{n_eps} {time.perf_counter()-t0:4.1f}s] "
                    f"tr(l={np.mean(ep_loss):.3f} q={np.mean(ep_q):.1f}% maxth={max(ep_maxth):.2f}°) | "
                    f"R({ev_r['max_hw_trip_pct']:.1f}%/{ev_r['max_phys_trip_pct']:.1f}% w={ev_r['worst_th_deg']:.1f}° s2={ev_r['avg_s200']:.1f}%) "
                    f"L26({ev_l['max_hw_trip_pct']:.1f}%/{ev_l['max_phys_trip_pct']:.1f}% w={ev_l['worst_th_deg']:.1f}° s2={ev_l['avg_s200']:.1f}% cr={ev_l['avg_cross']:.1f}) "
                    f"DF16(0.5={ev_df['df_0p5']:.0f}, mid={ev_df['df_active_max']:.0f}, 3.5={ev_df['df_3p5']:.0f}, GM={ev_df['gm_16hz_db']:+.1f}dB){improved}",
                    flush=True,
                )

    _run_stage(1, args.stage1_eps, lr_start=1.4e-4, lr_end=2.5e-5, use_qat=False)
    model.load_state_dict(best_state)
    _run_stage(2, args.stage2_eps, lr_start=2.2e-5, lr_end=4.0e-6, use_qat=True)

    model.load_state_dict(best_state)
    final_r = evaluate_step4_int64_gate(model, device=args.sim_device, delay_ms=0, tau_m_s=0.0)
    final_l26 = evaluate_step4_int64_gate(model, device=args.sim_device, delay_ms=2, tau_m_s=0.006)
    final_l38 = evaluate_step4_int64_gate(model, device=args.sim_device, delay_ms=3, tau_m_s=0.008)
    final_df16 = evaluate_16hz_df_int64(model, device=args.sim_device)
    final_all = {"rigid": final_r, "lag26": final_l26, "lag38": final_l38, "df16": final_df16}
    torch.save({"state_dict": best_state, "eval": final_all}, args.save_pt)
    export_bank1_hex(model, args.save_hex)
    run_diag_probe(model, device=args.sim_device)
    print("\n=== Final Bank-1 Offline Safety & Stiction Gate Summary ===", flush=True)
    print(json.dumps(final_all, indent=2), flush=True)


if __name__ == "__main__":
    main()
