# -*- coding: utf-8 -*-
"""
J280 旋转倒立摆 (Furuta Pendulum) 神经网络高保真 PyTorch 训练与仿真环境
=========================================================================
对齐硬件特性 (j280_hw_top.v / angle_sensor_reader.v / encoder_quad_reader.v):
1. 物理动力学: 完整非线性 Euler-Lagrange 方程 + 4 阶 Runge-Kutta (dt_phys=0.2ms, Ts=1ms)。
2. 硬件量化与滤波链路:
   - 摆杆: 3PA1030 10-bit ADC 量化 (12位域步长 4 码 = 0.3516°) + Phase 2 0-DSP Q24 CSD 陷波器 (16.55 Hz, Q=1.81) + 4点滑动均值 + ±0.45° 软死区
   - 摆杆角速度: 8-Tap 窗口差分 FIR (8ms) + 一阶 IIR (FILTER_ALPHA_Q16=7872 ≈ 0.1201) + ±0.45 rad/s 50% 软衰减
   - 转臂: 1040 CPR 正交编码器量化 + 8-Tap 滑窗差分 (8ms) + 一阶 IIR (alpha=0.05) + 0-Lag ±13.46 rad/s 限幅 + 二阶 0.25 IIR 混合 (对齐 encoder_quad_reader.v + j280_hw_top.v)
   - 控制环路延迟: 1 拍 (1ms) 严格 z^-1 采样-计算-驱动延迟
3. 零 DSP 定点预处理对齐 (nn_state_preproc.v):
   - 严格复现 Q12.16 -> Q8.8 算术右移与饱和截断，保证 Python 与 FPGA RTL 100% 逐比特一致。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List, Sequence
import math
import numpy as np
import torch

try:
    from . import triton_ops as _triton_ops
    _HAS_TRITON = True
except Exception:
    try:
        import triton_ops as _triton_ops
        _HAS_TRITON = True
    except Exception:
        _triton_ops = None
        _HAS_TRITON = False

# Phase 2 0-DSP Q24 CSD biquad notch (16.55 Hz @ 1kHz, Q=1.81) 对齐 j280_hw_top.v
_NN_NOTCH_B0 = 1.0 - 2.0 ** -5 + 2.0 ** -8 - 2.0 ** -11
_NN_NOTCH_NA1 = 2.0 - 2.0 ** -4 - 2.0 ** -8 + 2.0 ** -12


@dataclass
class HardwareQuantConfig:
    """硬件定点与传感器量化配置 (与 j280_hw_top.v / nn_state_preproc.v 逐位对齐)"""
    # Q8.8 定点数基准
    q88_scale: int = 256
    q88_min: int = -32768
    q88_max: int = 32767

    # Q16 定点数基准
    q16_scale: int = 65536

    # 硬件 1040 CPR 下的 control_q16 比例: 1040 * 105414 / 1024 = 107061 LSB/圈 = 17039.36 LSB/rad
    ctrl_q16_per_phys_rad: float = 17039.36

    # 摆杆 1 LSB 软死区 (j280_hw_top.v: THETA_DEADZONE_1LSB_Q16 = 515, ~0.45°)
    theta_deadzone_q16: int = 515

    # 摆杆微动角速度软衰减阈值 (j280_hw_top.v: 29491 Q16, ~0.45 rad/s)
    dtheta_soft_thresh_q16: int = 29491

    # 转臂粗误差限幅 (±30° physical -> ±8922 in 1040-CPR control_q16, or ±34314 in 4000-CPR Q16)
    arm_err_sat_ctrl_q16: int = 8922      # 1040-CPR 下 ±30° 物理角度对应的 control_q16
    arm_err_sat_hil_q16: int = 34314      # 4000-CPR 下 ±30° 物理角度对应的 control_q16

    # 精细误差通道 x4 饱和限幅 (±1024 in Q8.8 = ±4.0 float)
    x4_fine_bound_q88: int = 1024

    # 控制器输出 u_out 饱和限幅 (±2560 in Q8.8 = ±10.0 float -> ±1000 PWM / ±12V)
    u_max_q88: int = 2560
    pwm_max: int = 1000


def sat_signed(x: torch.Tensor, min_val: int, max_val: int) -> torch.Tensor:
    """有符号整数饱和截断 (带 STE 直通梯度)"""
    x_clamped = torch.clamp(x, float(min_val), float(max_val))
    x_int = torch.floor(x_clamped)
    return x_clamped + (x_int - x_clamped).detach()


def rshift_signed_ste(x_int: torch.Tensor, shift: int) -> torch.Tensor:
    """
    Verilog 算术右移 `>>> shift` 的精确等价实现 (向负无穷取整 floor(x / 2^shift))，
    使用 Straight-Through Estimator (STE) 保持反向传播梯度平滑可微。
    """
    scale = float(1 << shift)
    x_float = x_int / scale
    x_shifted = torch.floor(x_float)
    return x_float + (x_shifted - x_float).detach()


def build_nn_inputs_q88(
    theta_q16: torch.Tensor,
    dtheta_q16: torch.Tensor,
    alpha_err_ctrl_q16: torch.Tensor,
    dalpha_ctrl_q16: torch.Tensor,
    u_prev_q88: torch.Tensor,
    enc_scale_shift: int = 0,
) -> torch.Tensor:
    """
    与 Verilog `nn_state_preproc.v` 100% 逐位对齐的 6 维 Q8.8 状态特征构造器。

    参数:
        theta_q16:          摆杆倾角误差 (signed 32-bit Q12.16, rad)
        dtheta_q16:         摆杆角速度 (signed 32-bit Q12.16, rad/s)
        alpha_err_ctrl_q16: 转臂位置误差 (signed 32-bit control_q16)
        dalpha_ctrl_q16:    转臂角速度 (signed 32-bit control_q16/s)
        u_prev_q88:         上一拍网络输出 u_{k-1} (signed 16-bit Q8.8, [-2560, +2560])
        enc_scale_shift:    0 表示真实硬件 1040 CPR 标度; 2 表示 HIL 仿真 4000 CPR 标度

    返回:
        x_q88: shape (..., 6), 取值在 [-32768, 32767] 的整数 Q8.8 张量
    """
    # x0: 摆杆倾角 theta_q16 >>> 5 (放大 8.0x: 1 rad = 2048 in Q8.8)
    x0 = sat_signed(rshift_signed_ste(theta_q16, 5), -32768, 32767)

    # x1: 摆杆角速度 dtheta_q16 >>> 8 (1.0x: 1 rad/s = 256 in Q8.8)
    x1 = sat_signed(rshift_signed_ste(dtheta_q16, 8), -32768, 32767)

    # x2: 转臂粗位置误差 (先按 ±30° 物理角度钳位，再算术右移 4 + enc_scale_shift)
    err_sat = 8922 * (1 << enc_scale_shift)
    alpha_err_clamped = sat_signed(alpha_err_ctrl_q16, -err_sat, err_sat)
    x2 = sat_signed(rshift_signed_ste(alpha_err_clamped, 4 + enc_scale_shift), -32768, 32767)

    # x3: 转臂角速度 (算术右移 6 + enc_scale_shift)
    x3 = sat_signed(rshift_signed_ste(dalpha_ctrl_q16, 6 + enc_scale_shift), -32768, 32767)

    # x4: 转臂靶心精细误差放大通道 (算术右移 2 + enc_scale_shift，再钳位至 ±1024 即 ±4.0 Q8.8)
    x4 = sat_signed(rshift_signed_ste(alpha_err_ctrl_q16, 2 + enc_scale_shift), -1024, 1024)

    # x5: 上一拍控制输出记忆 u_{k-1} ([-2560, +2560])
    x5 = sat_signed(u_prev_q88, -2560, 2560)

    return torch.stack([x0, x1, x2, x3, x4, x5], dim=-1)


def u_q88_to_pwm(u_q88: torch.Tensor) -> torch.Tensor:
    """
    与 Verilog `mlp_controller.v` 100% 逐位对齐的 0-DSP 占空比换算:
    pwm_raw = ((u_out <<< 4) + (u_out <<< 3) + u_out) >>> 6   (即 u_out * 25 >>> 6)
    在 u_out in [-2560, +2560] 时精确映射到 [-1000, +1000]。
    """
    u_clamped = sat_signed(u_q88, -2560, 2560)
    u_x25 = u_clamped * 25.0
    pwm = rshift_signed_ste(u_x25, 6)
    return sat_signed(pwm, -1000, 1000)


def apply_hw_friction_comp(
    pwm_duty: torch.Tensor,
    enable_comp: bool = True,
    mode: str = "legacy_steep",
) -> torch.Tensor:
    """
    Reproduce motor friction feedforward/mute mapping for FurutaTorchEnv:
    - mode="legacy_steep": Phase 2 j280_hw_top.v 13b (|u|<=14 -> u, 14..30 -> 14..60, >30 -> u+30)
    - mode="mute_only": Keep |u|<=14 hardware silent deadband untouched, pass |u|>14 linearly (no 2.875x cliff)
    - mode="smooth_deadband": Gentle deadband transition above 14 (1.5x slope up to 34, +10 above 34)
    """
    if not enable_comp or mode == "mute_only":
        return pwm_duty
    abs_u = torch.abs(pwm_duty)
    sign_u = torch.sign(pwm_duty)
    if mode == "smooth_deadband":
        du = torch.clamp(abs_u - 14.0, min=0.0, max=20.0)
        trans_mag = 14.0 + du * 1.5
        comp_mag = torch.where(
            abs_u > 34.0,
            abs_u + 10.0,
            torch.where(abs_u > 14.0, trans_mag, abs_u),
        )
        return torch.clamp(sign_u * comp_mag, -1000.0, 1000.0)
    du = torch.clamp(abs_u - 14.0, min=0.0, max=16.0)
    # du * 2.875 = (du << 1) + du - (du >> 3)
    trans_mag = 14.0 + du * 2.875
    comp_mag = torch.where(
        abs_u > 30.0,
        abs_u + 30.0,
        torch.where(abs_u > 14.0, trans_mag, abs_u),
    )
    pwm_comp = sign_u * comp_mag
    return torch.clamp(pwm_comp, -1000.0, 1000.0)


def compute_sustain_lock_metrics(
    pwm: np.ndarray,
    dalpha: Optional[np.ndarray] = None,
    pwm_thresh: float = 14.0,
    dalpha_thresh: float = 0.02,
    sample_dt_ms: float = 1.0,
) -> Dict[str, float]:
    """
    Anti-reward-hacking static-friction self-lock metrics over contiguous dwell streaks.
    Measures genuine sustained holds where |PWM| <= pwm_thresh (and |dalpha| < dalpha_thresh when supplied)
    rather than point-wise zero-crossings.
    """
    pwm_arr = np.asarray(pwm, dtype=np.float64).reshape(-1)
    n = int(pwm_arr.shape[0])
    if n == 0:
        return {
            "quiet_pct": 0.0,
            "arm_still_pct": 0.0,
            "true_lock_pct": 0.0,
            "sustain_50ms_pct": 0.0,
            "sustain_100ms_pct": 0.0,
            "sustain_200ms_pct": 0.0,
            "sustain_500ms_pct": 0.0,
            "mean_lock_streak_ms": 0.0,
            "max_lock_streak_ms": 0.0,
            "lock_runs": 0,
            "cross14_hz": 0.0,
        }
    q_mask = np.abs(pwm_arr) <= float(pwm_thresh)
    if dalpha is not None:
        da_arr = np.asarray(dalpha, dtype=np.float64).reshape(-1)
        still_mask = np.abs(da_arr) < float(dalpha_thresh)
        lock_mask = q_mask & still_mask
        arm_still_pct = 100.0 * float(np.mean(still_mask))
    else:
        arm_still_pct = 100.0 * float(np.mean(q_mask))
        lock_mask = q_mask

    m = lock_mask.astype(np.int32)
    diff = np.diff(np.concatenate(([0], m, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths_ms = (ends - starts).astype(np.float64) * float(sample_dt_ms)

    q_int = q_mask.astype(np.int32)
    n_cross = int(np.sum(np.abs(np.diff(q_int))))
    dur_sec = max(1e-6, (n * float(sample_dt_ms)) / 1000.0)

    def _sustain_pct(min_ms: float) -> float:
        if lengths_ms.size == 0:
            return 0.0
        kept = lengths_ms[lengths_ms >= min_ms]
        return 100.0 * float(np.sum(kept)) / max(1e-6, float(n) * float(sample_dt_ms))

    return {
        "quiet_pct": 100.0 * float(np.mean(q_mask)),
        "arm_still_pct": arm_still_pct,
        "true_lock_pct": 100.0 * float(np.mean(lock_mask)),
        "sustain_50ms_pct": _sustain_pct(50.0),
        "sustain_100ms_pct": _sustain_pct(100.0),
        "sustain_200ms_pct": _sustain_pct(200.0),
        "sustain_500ms_pct": _sustain_pct(500.0),
        "mean_lock_streak_ms": float(np.mean(lengths_ms)) if lengths_ms.size else 0.0,
        "max_lock_streak_ms": float(np.max(lengths_ms)) if lengths_ms.size else 0.0,
        "lock_runs": int(lengths_ms.size),
        "cross14_hz": float(n_cross) / dur_sec,
    }


class FurutaTorchEnv:
    """
    支持批量并行与可微物理反向传播 (BPTT) 的旋转倒立摆高保真环境。
    同时复现 FPGA 内部传感器滑动均值、FIR 差分滤波、IIR 低通滤波与 1ms 环路延迟。
    """

    def __init__(
        self,
        batch_size: int = 256,
        device: str = "cpu",
        domain_rand: bool = True,
        quantize_sensors: bool = True,
        use_hw_fric_comp: bool = True,
        deadzone_rad: float = 0.0,  # 对齐 j280_hw_top.v & nn_state_preproc.v 无转臂位置死区
        ode_method: str = "heun",   # "heun" (2-substep Heun, 提速 5 倍且精度相差仅 0.002°) 或 "rk4"
        max_zero_bias_rad: Optional[float] = None, # None -> auto by profile (0.012 legacy, 0.038 real_hw_2026)
        adc_noise_lsb: Optional[float] = None,     # None -> auto by profile (0.0 legacy, 1.15 real_hw_2026)
        dth_iir_alpha: float = 7872.0 / 65536.0,   # 对齐 angle_sensor_reader.v FILTER_ALPHA_Q16 = 7872 (~0.1201)
        theta_ma_weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25), # 对齐 j280_hw_top.v 4-tap 等权均值
        use_nn_notch: Optional[bool] = None,       # None -> auto by profile (True legacy, False real_hw_2026)
        b1_scale_range: Tuple[float, float] = (0.7, 1.4),
        tau_c_scale_range: Tuple[float, float] = (0.65, 1.45),
        v_dead_range: Tuple[float, float] = (0.06, 0.34),
        profile: str = "legacy",                   # "legacy" (Triton-compatible) or "real_hw_2026"
        J1_nom: Optional[float] = None,
        motor_gain_nom: Optional[float] = None,
        b1_nom: Optional[float] = None,
        tau_c_nom: Optional[float] = None,
        tau_c_static_ratio: Optional[float] = None,
        v_stribeck: float = 0.08,
        tau_p_c_nom: Optional[float] = None,
        use_theta_deadzone: Optional[bool] = None,
        fric_comp_mode: Optional[str] = None,
        empirical_adc_jump: Optional[bool] = None,
        adc_jump_probs: Optional[Tuple[float, ...]] = None,
    ):
        self.profile = str(profile)
        is_real_hw = (self.profile == "real_hw_2026")

        self.batch_size = batch_size
        self.device = torch.device(device)
        self.domain_rand = domain_rand
        self.quantize_sensors = quantize_sensors
        self.use_hw_fric_comp = use_hw_fric_comp
        self.deadzone_rad = deadzone_rad
        self.ode_method = ode_method
        self.max_zero_bias_rad = float(max_zero_bias_rad) if max_zero_bias_rad is not None else (0.038 if is_real_hw else 0.012)
        self.adc_noise_lsb = float(adc_noise_lsb) if adc_noise_lsb is not None else (1.15 if is_real_hw else 0.0)
        self.dth_iir_alpha = float(dth_iir_alpha)
        self.theta_ma_weights = tuple(float(w) for w in theta_ma_weights)
        self.use_nn_notch = bool(use_nn_notch) if use_nn_notch is not None else (False if is_real_hw else True)
        self.b1_scale_range = (float(b1_scale_range[0]), float(b1_scale_range[1]))
        self.tau_c_scale_range = (float(tau_c_scale_range[0]), float(tau_c_scale_range[1]))
        self.v_dead_range = (float(v_dead_range[0]), float(v_dead_range[1]))

        # Physical parameters: default "legacy" preserves exact 0-ULP Triton parity;
        # "real_hw_2026" aligns inertia, 1:20 gearbox Stribeck stiction, pivot friction cone, and ADC jump noise.
        self.L1 = 0.152
        self.J1_nom = float(J1_nom) if J1_nom is not None else (0.00364 if is_real_hw else 0.00145)
        self.J1 = self.J1_nom
        self.motor_gain_nom = float(motor_gain_nom) if motor_gain_nom is not None else (1.80 if is_real_hw else 1.0)
        self.b1_nom = float(b1_nom) if b1_nom is not None else (0.026 if is_real_hw else 0.0025)
        self.tau_c_nom = float(tau_c_nom) if tau_c_nom is not None else (0.0831 if is_real_hw else 0.0012)
        self.tau_c_static_ratio = float(tau_c_static_ratio) if tau_c_static_ratio is not None else (1.03 if is_real_hw else 1.0)
        self.v_stribeck = float(v_stribeck)
        self.tau_p_c_nom = float(tau_p_c_nom) if tau_p_c_nom is not None else (0.00072 if is_real_hw else 0.0)

        self.use_theta_deadzone = bool(use_theta_deadzone) if use_theta_deadzone is not None else (False if is_real_hw else True)
        self.fric_comp_mode = str(fric_comp_mode) if fric_comp_mode is not None else ("mute_only" if is_real_hw else "legacy_steep")
        self.empirical_adc_jump = bool(empirical_adc_jump) if empirical_adc_jump is not None else (True if is_real_hw else False)
        # Empirical stationary 10-bit ADC jump offsets [-3, -2, -1, 0, +1, +2, +3] LSB (from log/telemetry_20261116_184550.csv)
        default_jump_probs = (0.0212, 0.1214, 0.2206, 0.2737, 0.2206, 0.1214, 0.0212)
        probs = tuple(float(p) for p in (adc_jump_probs if adc_jump_probs is not None else default_jump_probs))
        probs_sum = max(1e-8, sum(probs))
        self.adc_jump_probs = tuple(p / probs_sum for p in probs)
        self._adc_jump_cdf = torch.cumsum(torch.tensor(self.adc_jump_probs, device=self.device, dtype=torch.float32), dim=0)
        self._adc_jump_vals = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], device=self.device, dtype=torch.float32)

        self.l2 = 0.075
        self.m2_nom = 0.090
        self.Jp_nom = 0.000600
        self.b2_nom = 0.00015
        self.g = 9.81

        self.V_max = 12.0
        self.Rm_nom = 4.0
        self.Kt_nom = 0.150       # km_nom = 0.0375 N*m/V (实机 J280 高带宽/快响应校准中值)
        self.Kb_nom = 0.150
        self.v_dead_nom = 0.35 if is_real_hw else 0.14    # 实机电刷+驱动死区 (~0.35V in real_hw_2026)

        if self.ode_method == "heun":
            self.dt_phys = 0.0005
            self.substeps = 2
        else:
            self.dt_phys = 0.0002
            self.substeps = 5
        self.Ts = 0.001

        # Preallocated GPU/tensor ring buffers & cached feature weights
        dev = self.device
        B = self.batch_size
        self._theta_ma4_buf = torch.zeros((4, B), device=dev, dtype=torch.float32)
        self._theta_fir8_buf = torch.zeros((8, B), device=dev, dtype=torch.float32)
        self._alpha_fir16_buf = torch.zeros((16, B), device=dev, dtype=torch.float32)
        self._notch_buf = torch.zeros((4, B), device=dev, dtype=torch.float32)  # [nx1, nx2, ny1, ny2]
        self._ma4_ptr = 0
        self._fir8_ptr = 0
        self._fir16_ptr = 0
        self._idx8 = torch.arange(8, device=dev, dtype=torch.float32).unsqueeze(1)
        self._idx16 = torch.arange(16, device=dev, dtype=torch.float32).unsqueeze(1)
        self._ma_w_tensor = torch.tensor(self.theta_ma_weights, device=dev, dtype=torch.float32).unsqueeze(1)

        self._custom_get_obs = type(self).get_observation is not FurutaTorchEnv.get_observation
        self._uses_legacy_triton_physics = (
            self.profile == "legacy"
            and abs(self.J1_nom - 0.00145) < 1e-9
            and abs(self.motor_gain_nom - 1.0) < 1e-9
            and self.tau_p_c_nom == 0.0
            and abs(self.tau_c_static_ratio - 1.0) < 1e-9
            and self.use_theta_deadzone
            and self.fric_comp_mode == "legacy_steep"
            and not self.empirical_adc_jump
        )
        self._use_triton_fast = (_HAS_TRITON and dev.type == "cuda" and not self._custom_get_obs and self._uses_legacy_triton_physics)

        self.reset()

    @property
    def theta_ma4_hist(self) -> List[torch.Tensor]:
        return [self._theta_ma4_buf[(self._ma4_ptr + i) & 3] for i in range(4)]

    @theta_ma4_hist.setter
    def theta_ma4_hist(self, vals: Sequence[torch.Tensor]) -> None:
        self._theta_ma4_buf = torch.stack(list(vals), dim=0).contiguous()
        self._ma4_ptr = 0

    @property
    def theta_fir8_hist(self) -> List[torch.Tensor]:
        return [self._theta_fir8_buf[(self._fir8_ptr + i) & 7] for i in range(8)]

    @theta_fir8_hist.setter
    def theta_fir8_hist(self, vals: Sequence[torch.Tensor]) -> None:
        self._theta_fir8_buf = torch.stack(list(vals), dim=0).contiguous()
        self._fir8_ptr = 0

    @property
    def alpha_fir16_hist(self) -> List[torch.Tensor]:
        return [self._alpha_fir16_buf[(self._fir16_ptr + i) & 15] for i in range(16)]

    @alpha_fir16_hist.setter
    def alpha_fir16_hist(self, vals: Sequence[torch.Tensor]) -> None:
        self._alpha_fir16_buf = torch.stack(list(vals), dim=0).contiguous()
        self._fir16_ptr = 0

    def _normalize_ring_buffers(self) -> None:
        """Rotates circular buffers back to logical [0=newest] order when ptr != 0."""
        if self._ma4_ptr != 0:
            idx = (torch.arange(4, device=self.device) + self._ma4_ptr) & 3
            self._theta_ma4_buf = self._theta_ma4_buf.index_select(0, idx).contiguous()
            self._ma4_ptr = 0
        if self._fir8_ptr != 0:
            idx = (torch.arange(8, device=self.device) + self._fir8_ptr) & 7
            self._theta_fir8_buf = self._theta_fir8_buf.index_select(0, idx).contiguous()
            self._fir8_ptr = 0
        if self._fir16_ptr != 0:
            idx = (torch.arange(16, device=self.device) + self._fir16_ptr) & 15
            self._alpha_fir16_buf = self._alpha_fir16_buf.index_select(0, idx).contiguous()
            self._fir16_ptr = 0

    def reset(
        self,
        init_state: Optional[torch.Tensor] = None,
        target_alpha: Optional[torch.Tensor] = None,
        docking_ratio: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B = self.batch_size
        dev = self.device

        if init_state is not None:
            self.state = init_state.to(dev).clone()
        else:
            # 随机初始化状态: 覆盖起摆捕获区 (±16°)、平衡微扰区与大角度定点偏离
            alpha0 = torch.empty(B, device=dev).uniform_(-1.2, 1.2)
            dalpha0 = torch.empty(B, device=dev).uniform_(-1.5, 1.5)
            # 70% 样本在平衡/定点区 (±4.5°), 30% 样本在起摆刚切入的大倾角捕获区 (±16°)
            is_capture = (torch.rand(B, device=dev) < 0.30).float()
            theta_small = torch.empty(B, device=dev).uniform_(-0.08, 0.08)
            theta_large = torch.empty(B, device=dev).uniform_(-0.28, 0.28)
            theta0 = is_capture * theta_large + (1.0 - is_capture) * theta_small

            dtheta_small = torch.empty(B, device=dev).uniform_(-0.6, 0.6)
            dtheta_large = torch.empty(B, device=dev).uniform_(-2.2, 2.2)
            dtheta0 = is_capture * dtheta_large + (1.0 - is_capture) * dtheta_small

            # 相平面相干进站微流形初态采样 (Phase-Coherent Docking-Entry Initialization)
            if docking_ratio > 0.0:
                is_dock = (torch.rand(B, device=dev) < docking_ratio).float()
                dock_alpha = torch.empty(B, device=dev).uniform_(-0.14, 0.14)  # ±8.0° 进站走廊
                v_des0 = -0.90 * torch.tanh(2.0 * dock_alpha)
                dock_dalpha = v_des0 + torch.empty(B, device=dev).uniform_(-0.06, 0.06)
                theta_ref0 = -0.040 * torch.tanh(0.25 * dock_alpha + 1.20 * dock_dalpha)
                dock_theta = theta_ref0 + torch.empty(B, device=dev).uniform_(-0.008, 0.008)
                dock_dtheta = torch.empty(B, device=dev).uniform_(-0.15, 0.15)
                alpha0 = is_dock * dock_alpha + (1.0 - is_dock) * alpha0
                dalpha0 = is_dock * dock_dalpha + (1.0 - is_dock) * dalpha0
                theta0 = is_dock * dock_theta + (1.0 - is_dock) * theta0
                dtheta0 = is_dock * dock_dtheta + (1.0 - is_dock) * dtheta0

            self.state = torch.stack([alpha0, dalpha0, theta0, dtheta0], dim=-1)

        if target_alpha is not None:
            self.target_alpha = target_alpha.to(dev).clone()
        else:
            if docking_ratio > 0.0:
                self.target_alpha = torch.zeros(B, device=dev)
            else:
                # 覆盖 Mode 0 (0°), Mode 1 (+120° = 2.094 rad), Mode 2 任意角度 (-180° ~ +180°)
                mode_draw = torch.rand(B, device=dev)
                tgt_zero = torch.zeros(B, device=dev)
                tgt_step = torch.empty(B, device=dev).uniform_(-2.2, 2.2)
                # 25% 从当前位置附近小步进 (<15°)，练习精准进站静摩擦锁死; 25% 0°保持; 50% 大跨度阶跃
                tgt_near = self.state[:, 0] + torch.empty(B, device=dev).uniform_(-0.25, 0.25)
                self.target_alpha = torch.where(
                    mode_draw < 0.25,
                    tgt_zero,
                    torch.where(mode_draw < 0.50, tgt_near, tgt_step),
                )

        # 域随机化参数 (Domain Randomization: 覆盖实机高低增益角点、低死区至高死区与零偏抖动)
        adc_step_rad = (2.0 * math.pi) / 1024.0
        if self.domain_rand:
            if self._uses_legacy_triton_physics:
                self.motor_gain_scale = torch.empty(B, device=dev).uniform_(0.68, 1.45)
                self.J1_eff = torch.full((B,), self.J1_nom, device=dev)
                self.tau_p_c = torch.zeros(B, device=dev)
            else:
                self.motor_gain_scale = self.motor_gain_nom * torch.empty(B, device=dev).uniform_(0.78, 1.25)
                self.J1_eff = self.J1_nom * torch.empty(B, device=dev).uniform_(0.85, 1.15)
                self.tau_p_c = self.tau_p_c_nom * torch.empty(B, device=dev).uniform_(0.65, 1.35)
            self.b1 = self.b1_nom * torch.empty(B, device=dev).uniform_(*self.b1_scale_range)
            self.tau_c = self.tau_c_nom * torch.empty(B, device=dev).uniform_(*self.tau_c_scale_range)
            # 正反转非对称摩擦力矩 (模拟换向器电刷与齿轮偏载)
            self.tau_c_pos = self.tau_c * torch.empty(B, device=dev).uniform_(0.88, 1.12)
            self.tau_c_neg = self.tau_c * torch.empty(B, device=dev).uniform_(0.88, 1.12)
            self.tau_c_static_pos = self.tau_c_pos * self.tau_c_static_ratio
            self.tau_c_static_neg = self.tau_c_neg * self.tau_c_static_ratio
            # 覆盖从低死区高灵敏实机到高静摩擦减速箱破摩死区
            self.v_dead_pos = torch.empty(B, device=dev).uniform_(*self.v_dead_range)
            self.v_dead_neg = torch.empty(B, device=dev).uniform_(*self.v_dead_range)
            # 传感器残余零位微偏 (legacy 覆盖 ±0.7°, real_hw_2026 覆盖实测 3180~3220 即 ±2.2°)
            self.theta_zero_bias = torch.empty(B, device=dev).uniform_(-self.max_zero_bias_rad, self.max_zero_bias_rad)
            if self.adc_noise_lsb > 0.0:
                self.theta_noise_std = torch.empty(B, device=dev).uniform_(0.0, self.adc_noise_lsb * adc_step_rad)
            else:
                self.theta_noise_std = torch.zeros(B, device=dev)
        else:
            self.motor_gain_scale = torch.full((B,), self.motor_gain_nom, device=dev)
            self.J1_eff = torch.full((B,), self.J1_nom, device=dev)
            self.b1 = torch.full((B,), self.b1_nom, device=dev)
            self.tau_c = torch.full((B,), self.tau_c_nom, device=dev)
            self.tau_c_pos = self.tau_c.clone()
            self.tau_c_neg = self.tau_c.clone()
            self.tau_c_static_pos = self.tau_c_pos * self.tau_c_static_ratio
            self.tau_c_static_neg = self.tau_c_neg * self.tau_c_static_ratio
            self.tau_p_c = torch.full((B,), self.tau_p_c_nom, device=dev)
            self.v_dead_pos = torch.full((B,), self.v_dead_nom, device=dev)
            self.v_dead_neg = torch.full((B,), self.v_dead_nom, device=dev)
            self.theta_zero_bias = torch.zeros(B, device=dev)
            self.theta_noise_std = torch.full((B,), self.adc_noise_lsb * adc_step_rad, device=dev)

        self.last_stick_arm = torch.zeros(B, device=dev, dtype=torch.bool)
        self.last_stick_pend = torch.zeros(B, device=dev, dtype=torch.bool)

        # 初始化硬件滤波流水线历史状态 (对齐 angle_sensor_reader.v & j280_hw_top.v)
        # 用与传感器量化对齐的初值初始化历史队列，消除前 8~16ms 虚假的量化阶跃速度尖峰
        enc_step_rad = (2.0 * math.pi) / 1040.0
        theta_init = self.state[:, 2] + self.theta_zero_bias
        dtheta_init = self.state[:, 3]
        alpha_init = self.state[:, 0]
        dalpha_init = self.state[:, 1]

        theta_hist_raw = theta_init.unsqueeze(0) - dtheta_init.unsqueeze(0) * (self._idx8 * self.Ts)
        alpha_hist_raw = alpha_init.unsqueeze(0) - dalpha_init.unsqueeze(0) * (self._idx16 * self.Ts)

        theta_hist_q = self._quantize_ste(theta_hist_raw, adc_step_rad)
        alpha_hist_q = self._quantize_ste(alpha_hist_raw, enc_step_rad)

        # Preallocated GPU ring buffers [4, B], [8, B], [16, B]
        self._theta_ma4_buf = theta_hist_q[:4].clone()
        self._theta_fir8_buf = theta_hist_q.clone()
        self._alpha_fir16_buf = alpha_hist_q.clone()
        self._notch_buf = theta_hist_q[0:1].repeat(4, 1).clone()  # [nx1, nx2, ny1, ny2] 静态稳态预装载
        self._ma4_ptr = 0
        self._fir8_ptr = 0
        self._fir16_ptr = 0
        self.dtheta_iir = dtheta_init.clone()
        self.dalpha_iir = dalpha_init.clone()
        dalpha_sat = 229376.0 / 17039.36
        self._last_dalpha_blend = torch.clamp(dalpha_init, -dalpha_sat, dalpha_sat)

        # 上一拍控制量记忆 (模拟 1ms 采样-输出延迟 z^-1 与 u_prev_q88)
        self.u_prev_q88 = torch.zeros(B, device=dev)
        self.pwm_prev = torch.zeros(B, device=dev)

        # Mode 2 平滑目标斜坡 (6 control_q16/ms ≈ 0.352 rad/s)
        self.applied_target_alpha = self.target_alpha.clone()

        return self.get_observation()

    def _quantize_ste(self, val: torch.Tensor, step: float) -> torch.Tensor:
        if not self.quantize_sensors:
            return val
        q = torch.round(val / step) * step
        return val + (q - val).detach()

    def _effective_theta_bias(self) -> torch.Tensor:
        if self.empirical_adc_jump and self.adc_noise_lsb > 0.0:
            adc_step_rad = (2.0 * math.pi) / 1024.0
            u = torch.rand_like(self.theta_zero_bias)
            idx = torch.searchsorted(self._adc_jump_cdf, u).clamp(0, len(self._adc_jump_vals) - 1)
            jump_rad = self._adc_jump_vals[idx] * adc_step_rad * (self.adc_noise_lsb / 1.15)
            return self.theta_zero_bias + jump_rad
        if self.adc_noise_lsb <= 0.0:
            return self.theta_zero_bias
        return self.theta_zero_bias + torch.randn_like(self.theta_zero_bias) * self.theta_noise_std

    def get_observation(
        self,
        theta_bias_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """计算当前节拍经过 FPGA 传感器滤波链路后的定点状态与 Q8.8 网络输入"""
        # 1. 摆杆角度采样 + 10-bit ADC 量化 (1 LSB = 2*pi/1024 = 0.0061359 rad)
        adc_step_rad = (2.0 * math.pi) / 1024.0
        bias_t = theta_bias_override if theta_bias_override is not None else self._effective_theta_bias()
        raw_theta = self.state[:, 2] + bias_t
        theta_meas = self._quantize_ste(raw_theta, adc_step_rad)

        if self.use_nn_notch:
            nx1 = self._notch_buf[0]
            nx2 = self._notch_buf[1]
            ny1 = self._notch_buf[2]
            ny2 = self._notch_buf[3]
            a_n = theta_meas + nx2 - 2.0 * ny2
            b_n = ny1 - nx1
            theta_flt = ny2 + _NN_NOTCH_B0 * a_n + _NN_NOTCH_NA1 * b_n
            if torch.is_grad_enabled():
                self._notch_buf = torch.stack([theta_meas, nx1, theta_flt, ny1], dim=0)
            else:
                self._notch_buf[1] = nx1.clone()
                self._notch_buf[0] = theta_meas
                self._notch_buf[3] = ny1.clone()
                self._notch_buf[2] = theta_flt
        else:
            theta_flt = theta_meas

        if torch.is_grad_enabled():
            self._normalize_ring_buffers()
            self._theta_ma4_buf = torch.cat([theta_flt.unsqueeze(0), self._theta_ma4_buf[:3]], dim=0)
            theta_ma4 = (self._theta_ma4_buf * self._ma_w_tensor).sum(dim=0)

            theta_old8 = self._theta_fir8_buf[7]
            self._theta_fir8_buf = torch.cat([theta_flt.unsqueeze(0), self._theta_fir8_buf[:7]], dim=0)
        else:
            ma_new = (self._ma4_ptr - 1) & 3
            ma_0 = self._ma4_ptr
            ma_1 = (self._ma4_ptr + 1) & 3
            ma_2 = (self._ma4_ptr + 2) & 3
            self._theta_ma4_buf[ma_new] = theta_flt
            self._ma4_ptr = ma_new
            w0, w1, w2, w3 = self.theta_ma_weights
            theta_ma4 = (
                w0 * theta_flt
                + w1 * self._theta_ma4_buf[ma_0]
                + w2 * self._theta_ma4_buf[ma_1]
                + w3 * self._theta_ma4_buf[ma_2]
            )

            fir8_new = (self._fir8_ptr - 1) & 7
            theta_old8 = self._theta_fir8_buf[fir8_new].clone()
            self._theta_fir8_buf[fir8_new] = theta_flt
            self._fir8_ptr = fir8_new

        dtheta_raw = (theta_flt - theta_old8) * 125.0  # / 8ms
        self.dtheta_iir = self.dtheta_iir + self.dth_iir_alpha * (dtheta_raw - self.dtheta_iir)

        # 摆杆软死区 (THETA_DEADZONE_1LSB_Q16 = 515, ~0.450°; 可由 use_theta_deadzone=False 解除蒙蔽)
        if self.use_theta_deadzone:
            theta_dz_rad = 515.0 / 65536.0
            theta_deadzone = torch.where(
                theta_ma4 > theta_dz_rad,
                theta_ma4 - theta_dz_rad,
                torch.where(
                    theta_ma4 < -theta_dz_rad,
                    theta_ma4 + theta_dz_rad,
                    torch.zeros_like(theta_ma4),
                ),
            )
        else:
            theta_deadzone = theta_ma4

        # 摆杆微动角速度软衰减 (dtheta_soft_thresh_q16 = 29491, ~0.45 rad/s 下衰减 50%, C0 连续)
        # 对齐 j280_hw_top.v: dtheta_mode0_soft
        dtheta_thresh_rad = 29491.0 / 65536.0
        dtheta_offset_rad = 14745.0 / 65536.0
        abs_dtheta_iir = torch.abs(self.dtheta_iir)
        dtheta_soft = torch.where(
            abs_dtheta_iir <= dtheta_thresh_rad,
            0.5 * self.dtheta_iir,
            torch.where(
                self.dtheta_iir > 0.0,
                self.dtheta_iir - dtheta_offset_rad,
                self.dtheta_iir + dtheta_offset_rad,
            ),
        )

        # 2. 转臂编码器采样 + 1040 CPR 量化 (1 pulse = 2*pi/1040 = 0.0060415 rad)
        # 对齐 encoder_quad_reader.v (8-Tap FIR + 0.05 IIR) 与 j280_hw_top.v (±229376 ctrl_q16/s 限幅 + 0.25 IIR)
        enc_step_rad = (2.0 * math.pi) / 1040.0
        alpha_meas = self._quantize_ste(self.state[:, 0], enc_step_rad)
        if torch.is_grad_enabled():
            alpha_old8 = self._alpha_fir16_buf[7]
            self._alpha_fir16_buf = torch.cat([alpha_meas.unsqueeze(0), self._alpha_fir16_buf[:15]], dim=0)
        else:
            old8_slot = (self._fir16_ptr + 7) & 15
            alpha_old8 = self._alpha_fir16_buf[old8_slot].clone()
            fir16_new = (self._fir16_ptr - 1) & 15
            self._alpha_fir16_buf[fir16_new] = alpha_meas
            self._fir16_ptr = fir16_new

        dalpha_raw8 = (alpha_meas - alpha_old8) * 125.0  # / 8ms
        dalpha_sat = 229376.0 / 17039.36
        # Phase 2 0-Lag 对齐: encoder_quad_reader 在 sample_done 同拍先更新 dalpha_iir，j280_hw_top 再混合新值
        self.dalpha_iir = self.dalpha_iir + 0.05 * (dalpha_raw8 - self.dalpha_iir)
        enc_clamped = torch.clamp(self.dalpha_iir, -dalpha_sat, dalpha_sat)
        dalpha_blend = 0.75 * self._last_dalpha_blend + 0.25 * enc_clamped

        self._last_theta_deadzone = theta_deadzone
        self._last_dtheta_soft = dtheta_soft
        self._last_alpha_meas = alpha_meas
        self._last_dalpha_blend = dalpha_blend

        return self._build_obs_from_cached()

    def _build_obs_from_cached(self) -> Dict[str, torch.Tensor]:
        theta_q16 = self._last_theta_deadzone * 65536.0
        dtheta_q16 = self._last_dtheta_soft * 65536.0
        alpha_err_phys = self._last_alpha_meas - self.applied_target_alpha
        if self.deadzone_rad > 0.0:
            dz = self.deadzone_rad
            alpha_err_dz = torch.where(
                alpha_err_phys > dz,
                alpha_err_phys - dz,
                torch.where(alpha_err_phys < -dz, alpha_err_phys + dz, torch.zeros_like(alpha_err_phys)),
            )
        else:
            alpha_err_dz = alpha_err_phys
        alpha_err_ctrl_q16 = alpha_err_dz * 17039.36
        dalpha_ctrl_q16 = self._last_dalpha_blend * 17039.36

        x_q88 = build_nn_inputs_q88(
            theta_q16=theta_q16,
            dtheta_q16=dtheta_q16,
            alpha_err_ctrl_q16=alpha_err_ctrl_q16,
            dalpha_ctrl_q16=dalpha_ctrl_q16,
            u_prev_q88=self.u_prev_q88,
            enc_scale_shift=0,
        )

        return {
            "x_q88": x_q88,
            "theta_q16": theta_q16,
            "dtheta_q16": dtheta_q16,
            "alpha_err_ctrl_q16": alpha_err_ctrl_q16,
            "dalpha_ctrl_q16": dalpha_ctrl_q16,
            "alpha_err_phys": alpha_err_phys,
            "dalpha_blend": self._last_dalpha_blend,
        }

    def update_target(self, new_target_alpha: torch.Tensor) -> Dict[str, torch.Tensor]:
        """更新当前转臂目标位置并重算位置误差特征，不重复推进传感器 FIR/IIR 滤波器"""
        self.applied_target_alpha = new_target_alpha.to(self.device)
        if self._use_triton_fast and not torch.is_grad_enabled():
            B = self.batch_size
            dev = self.device
            x_out = torch.empty((B, 6), device=dev, dtype=torch.float32)
            aux = torch.empty((5, B), device=dev, dtype=torch.float32)
            _triton_ops.triton_update_target_obs(
                self._last_theta_deadzone,
                self._last_dtheta_soft,
                self._last_alpha_meas,
                self._last_dalpha_blend,
                self.u_prev_q88,
                self.applied_target_alpha,
                x_out,
                aux[0], aux[1], aux[2], aux[3], aux[4],
                self.deadzone_rad,
            )
            return {
                "x_q88": x_out,
                "theta_q16": aux[0],
                "dtheta_q16": aux[1],
                "alpha_err_ctrl_q16": aux[2],
                "dalpha_ctrl_q16": aux[3],
                "alpha_err_phys": aux[4],
                "dalpha_blend": self._last_dalpha_blend.clone(),
            }
        return self._build_obs_from_cached()

    def _derivatives(
        self,
        s: torch.Tensor,
        v_motor: torch.Tensor,
        disturb_pend_torque: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """与 simulation/dynamics.py 及 furuta_plant_model.v 完全一致的非线性动力学导数"""
        alpha = s[:, 0]
        dalpha = s[:, 1]
        theta = s[:, 2]
        dtheta = s[:, 3]

        sin_th = torch.sin(theta)
        cos_th = torch.cos(theta)
        sin_2th = torch.sin(2.0 * theta)

        # 电机死区与电磁力矩
        v_clamped = torch.clamp(v_motor, -self.V_max, self.V_max)
        v_eff = torch.where(
            v_clamped > self.v_dead_pos,
            v_clamped - self.v_dead_pos,
            torch.where(
                v_clamped < -self.v_dead_neg,
                v_clamped + self.v_dead_neg,
                torch.zeros_like(v_clamped),
            ),
        )

        km = (self.Kt_nom / self.Rm_nom) * self.motor_gain_scale
        b_emf = (self.Kt_nom * self.Kb_nom / self.Rm_nom) * self.motor_gain_scale
        tau_motor = km * v_eff - b_emf * dalpha

        J0 = self.J1_eff + self.m2_nom * (self.L1 ** 2)
        Jp = self.Jp_nom
        m11 = J0 + Jp * (sin_th ** 2)
        m12 = self.m2_nom * self.L1 * self.l2 * cos_th
        m22 = Jp

        # Smooth potentiometer/pivot friction during integration (coupled Karnopp handles exact stiction post-step)
        tau_p_coulomb = (
            self.tau_p_c * torch.tanh(dtheta / 0.015)
            if self.tau_p_c_nom > 0.0
            else 0.0
        )

        # 计算摆杆广义动力学受力 f2 (含重力、离心力、阻尼与摆轴摩擦、外部扰动力矩)
        f2 = (
            self.m2_nom * self.g * self.l2 * sin_th
            + 0.5 * Jp * sin_2th * (dalpha ** 2)
            - self.b2_nom * dtheta
            - tau_p_coulomb
            + (disturb_pend_torque if disturb_pend_torque is not None else 0.0)
        )

        # RK4/Heun 子步内 C^inf 光滑库仑/Stribeck 摩擦
        tau_c_kin = torch.where(dalpha >= 0.0, self.tau_c_pos, self.tau_c_neg)
        if self.tau_c_static_ratio != 1.0 or self.tau_p_c_nom > 0.0:
            tau_c_stat = torch.where(dalpha >= 0.0, self.tau_c_static_pos, self.tau_c_static_neg)
            tau_c_eff = tau_c_kin + (tau_c_stat - tau_c_kin) * torch.exp(-((dalpha / self.v_stribeck) ** 2))
            tau_coulomb = tau_c_eff * torch.tanh(dalpha / 0.015)
        else:
            tau_coulomb = tau_c_kin * torch.tanh(50.0 * dalpha)

        f1 = (
            tau_motor
            - self.b1 * dalpha
            - tau_coulomb
            - Jp * sin_2th * dalpha * dtheta
            + self.m2_nom * self.L1 * self.l2 * sin_th * (dtheta ** 2)
        )

        det = m11 * m22 - m12 * m12
        ddalpha = (m22 * f1 - m12 * f2) / det
        ddtheta = (-m12 * f1 + m11 * f2) / det

        return torch.stack([dalpha, ddalpha, dtheta, ddtheta], dim=-1)

    def step_bptt_x(
        self,
        u_q88: torch.Tensor,
        disturb_pend_torque: Optional[torch.Tensor] = None,
        theta_bias_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast differentiable 1ms step returning only (x_q88, pwm_cmd) for BPTT loops."""
        if self._use_triton_fast and self.ode_method == "heun" and torch.is_grad_enabled():
            self._normalize_ring_buffers()
            bias_t = theta_bias_override if theta_bias_override is not None else self._effective_theta_bias()
            (
                state_out, u_prev_out, pwm_prev_out,
                ma4_out, fir8_out, dth_iir_out, fir16_out, da_iir_out,
                thdz_out, dthsoft_out, almeas_out, dalblend_out,
                notch_out, x_out, pwm_cmd,
            ) = _triton_ops.triton_furuta_step_bptt(
                self.state, u_q88, self.pwm_prev,
                self._theta_ma4_buf, self._theta_fir8_buf, self.dtheta_iir,
                self._alpha_fir16_buf, self.dalpha_iir,
                self.applied_target_alpha, disturb_pend_torque,
                self.motor_gain_scale, self.b1, self.tau_c_pos, self.tau_c_neg,
                self.v_dead_pos, self.v_dead_neg, bias_t,
                self.deadzone_rad, self.dth_iir_alpha, self.theta_ma_weights,
                self.use_hw_fric_comp, self.quantize_sensors,
                dalblend_in=self._last_dalpha_blend,
                notch_in=self._notch_buf,
                use_nn_notch=self.use_nn_notch,
            )
            self.state = state_out
            self.u_prev_q88 = u_prev_out
            self.pwm_prev = pwm_prev_out
            self._theta_ma4_buf = ma4_out
            self._theta_fir8_buf = fir8_out
            self.dtheta_iir = dth_iir_out
            self._alpha_fir16_buf = fir16_out
            self.dalpha_iir = da_iir_out
            self._notch_buf = notch_out
            self._ma4_ptr = 0
            self._fir8_ptr = 0
            self._fir16_ptr = 0
            self._last_theta_deadzone = thdz_out
            self._last_dtheta_soft = dthsoft_out
            self._last_alpha_meas = almeas_out
            self._last_dalpha_blend = dalblend_out
            return x_out, pwm_cmd

        obs, pwm_cmd = self.step(
            u_q88,
            disturb_pend_torque=disturb_pend_torque,
            theta_bias_override=theta_bias_override,
        )
        return obs["x_q88"], pwm_cmd

    def step(
        self,
        u_q88: torch.Tensor,
        disturb_pend_torque: Optional[torch.Tensor] = None,
        theta_bias_override: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        推进 1ms 控制周期 (Heun 2 次或 RK4 5 次子步):
        注意硬件真实时序: 当前节拍采样计算出的 u_q88 在本拍结束锁存，
        本 1ms 窗口内电机实际承受的是上一拍锁存的占空比 (或者同拍延迟 ~30us 后的占空比)。
        """
        if self._use_triton_fast:
            B = self.batch_size
            dev = self.device
            if not torch.is_grad_enabled():
                x_out = torch.empty((B, 6), device=dev, dtype=torch.float32)
                pwm_cmd = torch.empty(B, device=dev, dtype=torch.float32)
                aux_obs = torch.empty((5, B), device=dev, dtype=torch.float32)
                bias_t = theta_bias_override if theta_bias_override is not None else self._effective_theta_bias()
                self._ma4_ptr, self._fir8_ptr, self._fir16_ptr = _triton_ops.triton_furuta_step_inplace(
                    self.state, u_q88, self.u_prev_q88, self.pwm_prev,
                    self._theta_ma4_buf, self._theta_fir8_buf, self.dtheta_iir,
                    self._alpha_fir16_buf, self.dalpha_iir,
                    self.applied_target_alpha, disturb_pend_torque,
                    self.motor_gain_scale, self.b1, self.tau_c_pos, self.tau_c_neg,
                    self.v_dead_pos, self.v_dead_neg, bias_t,
                    self._last_theta_deadzone, self._last_dtheta_soft,
                    self._last_alpha_meas, self._last_dalpha_blend,
                    x_out, pwm_cmd,
                    self._ma4_ptr, self._fir8_ptr, self._fir16_ptr,
                    self.deadzone_rad, self.dth_iir_alpha, self.theta_ma_weights,
                    self.use_hw_fric_comp, self.quantize_sensors,
                    self.ode_method != "heun",
                    aux_obs=aux_obs,
                    notch_buf=self._notch_buf,
                    use_nn_notch=self.use_nn_notch,
                )
                obs = {
                    "x_q88": x_out,
                    "theta_q16": aux_obs[0],
                    "dtheta_q16": aux_obs[1],
                    "alpha_err_ctrl_q16": aux_obs[2],
                    "dalpha_ctrl_q16": aux_obs[3],
                    "alpha_err_phys": aux_obs[4],
                    "dalpha_blend": self._last_dalpha_blend.clone(),
                }
                return obs, pwm_cmd
            elif self.ode_method == "heun":
                x_out, pwm_cmd = self.step_bptt_x(
                    u_q88,
                    disturb_pend_torque=disturb_pend_torque,
                    theta_bias_override=theta_bias_override,
                )
                theta_q16 = self._last_theta_deadzone * 65536.0
                dtheta_q16 = self._last_dtheta_soft * 65536.0
                alpha_err_phys = self._last_alpha_meas - self.applied_target_alpha
                if self.deadzone_rad > 0.0:
                    dz = self.deadzone_rad
                    alpha_err_dz = torch.where(
                        alpha_err_phys > dz,
                        alpha_err_phys - dz,
                        torch.where(alpha_err_phys < -dz, alpha_err_phys + dz, torch.zeros_like(alpha_err_phys)),
                    )
                else:
                    alpha_err_dz = alpha_err_phys
                alpha_err_ctrl_q16 = alpha_err_dz * 17039.36
                dalpha_ctrl_q16 = self._last_dalpha_blend * 17039.36
                obs = {
                    "x_q88": x_out,
                    "theta_q16": theta_q16,
                    "dtheta_q16": dtheta_q16,
                    "alpha_err_ctrl_q16": alpha_err_ctrl_q16,
                    "dalpha_ctrl_q16": dalpha_ctrl_q16,
                    "alpha_err_phys": alpha_err_phys,
                    "dalpha_blend": self._last_dalpha_blend,
                }
                return obs, pwm_cmd

        pwm_cmd = u_q88_to_pwm(u_q88)
        pwm_applied = apply_hw_friction_comp(
            pwm_cmd,
            enable_comp=self.use_hw_fric_comp,
            mode=self.fric_comp_mode,
        )

        # 考虑 30us 推理延时: 97% 当前拍 + 3% 上一拍
        # 0.1ms 等效执行器开关/传输延迟，与 triton_ops.py 严格对齐
        pwm_eff = 0.90 * pwm_applied + 0.10 * self.pwm_prev
        v_motor = (pwm_eff / 1000.0) * self.V_max

        dt = self.dt_phys
        s = self.state
        if self.ode_method == "heun":
            for _ in range(self.substeps):
                k1 = self._derivatives(s, v_motor, disturb_pend_torque)
                k2 = self._derivatives(s + dt * k1, v_motor, disturb_pend_torque)
                s = s + 0.5 * dt * (k1 + k2)
        else:
            for _ in range(self.substeps):
                k1 = self._derivatives(s, v_motor, disturb_pend_torque)
                k2 = self._derivatives(s + 0.5 * dt * k1, v_motor, disturb_pend_torque)
                k3 = self._derivatives(s + 0.5 * dt * k2, v_motor, disturb_pend_torque)
                k4 = self._derivatives(s + dt * k3, v_motor, disturb_pend_torque)
                s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # 积分后物理状态更新: 耦合 2-DOF Karnopp 静摩擦自锁检查
        alpha = s[:, 0]
        dalpha = s[:, 1]
        theta = s[:, 2]
        dtheta = s[:, 3]

        sin_th = torch.sin(theta)
        cos_th = torch.cos(theta)
        sin_2th = torch.sin(2.0 * theta)
        v_clamped = torch.clamp(v_motor, -self.V_max, self.V_max)
        v_eff = torch.where(
            v_clamped > self.v_dead_pos,
            v_clamped - self.v_dead_pos,
            torch.where(
                v_clamped < -self.v_dead_neg,
                v_clamped + self.v_dead_neg,
                torch.zeros_like(v_clamped),
            ),
        )
        km = (self.Kt_nom / self.Rm_nom) * self.motor_gain_scale
        b_emf = (self.Kt_nom * self.Kb_nom / self.Rm_nom) * self.motor_gain_scale
        tau_motor = km * v_eff - b_emf * dalpha

        f2_no_fric = (
            self.m2_nom * self.g * self.l2 * sin_th
            + 0.5 * self.Jp_nom * sin_2th * (dalpha ** 2)
            - self.b2_nom * dtheta
            + (disturb_pend_torque if disturb_pend_torque is not None else 0.0)
        )
        f1_no_fric = (
            tau_motor
            - self.b1 * dalpha
            - self.Jp_nom * sin_2th * dalpha * dtheta
            + self.m2_nom * self.L1 * self.l2 * sin_th * (dtheta ** 2)
        )
        J0 = self.J1_eff + self.m2_nom * (self.L1 ** 2)
        m11 = J0 + self.Jp_nom * (sin_th ** 2)
        m12 = self.m2_nom * self.L1 * self.l2 * cos_th
        m22 = self.Jp_nom

        if self.tau_p_c_nom > 0.0 or self.tau_c_static_ratio != 1.0:
            tau_a_stat = torch.where(dalpha >= 0.0, self.tau_c_static_pos, self.tau_c_static_neg)
            tau_a_kin = torch.where(dalpha >= 0.0, self.tau_c_pos, self.tau_c_neg)
            arm_slow = torch.abs(dalpha) < 0.008
            pend_slow = torch.abs(dtheta) < 0.008

            # Regime 1: both stuck (ddalpha=0, ddtheta=0)
            both_stick = arm_slow & pend_slow & (torch.abs(f1_no_fric) <= tau_a_stat) & (torch.abs(f2_no_fric) <= self.tau_p_c)
            # Regime 2: arm stuck, pendulum free (ddalpha=0 => ddtheta = (f2_no_fric - tau_p_coulomb)/m22)
            tau_p_coul = self.tau_p_c * torch.tanh(dtheta / 0.015)
            ddtheta_arm_stuck = (f2_no_fric - tau_p_coul) / m22
            tau_a_req = f1_no_fric - m12 * ddtheta_arm_stuck
            arm_only_stick = arm_slow & (~both_stick) & (torch.abs(tau_a_req) <= tau_a_stat)
            # Regime 3: pendulum stuck, arm moving (ddtheta=0 => ddalpha = (f1_no_fric - tau_a_coul)/m11)
            tau_a_coul = tau_a_kin * torch.tanh(dalpha / 0.015)
            ddalpha_pend_stuck = (f1_no_fric - tau_a_coul) / m11
            tau_p_req = f2_no_fric - m12 * ddalpha_pend_stuck
            pend_only_stick = pend_slow & (~both_stick) & (~arm_only_stick) & (torch.abs(tau_p_req) <= self.tau_p_c)

            stick_arm = both_stick | arm_only_stick
            stick_pend = both_stick | pend_only_stick
            dalpha_latched = torch.where(stick_arm, torch.zeros_like(dalpha), dalpha)
            dtheta_latched = torch.where(stick_pend, torch.zeros_like(dtheta), dtheta)
            self.last_stick_arm = stick_arm.detach()
            self.last_stick_pend = stick_pend.detach()
            self.state = torch.stack([alpha, dalpha_latched, theta, dtheta_latched], dim=-1)
        else:
            tau_drive_net = f1_no_fric - (m12 / m22) * f2_no_fric
            tau_c_eff = torch.where(dalpha >= 0.0, self.tau_c_pos, self.tau_c_neg)
            is_stiction = (torch.abs(dalpha) < 0.005) & (torch.abs(tau_drive_net) <= tau_c_eff)
            dalpha_latched = torch.where(is_stiction, torch.zeros_like(dalpha), dalpha)
            self.last_stick_arm = is_stiction.detach()
            self.last_stick_pend = torch.zeros_like(is_stiction, dtype=torch.bool)
            self.state = torch.stack([alpha, dalpha_latched, theta, dtheta], dim=-1)

        self.u_prev_q88 = sat_signed(u_q88, -2560, 2560)
        self.pwm_prev = pwm_applied

        obs = self.get_observation(theta_bias_override=theta_bias_override)
        return obs, pwm_cmd

    def detach_state(self) -> Dict[str, torch.Tensor]:
        """分段截断反传 (Truncated BPTT): 截断物理状态与全部传感器滤波器历史队列的 autograd 计算图，并返回完全解耦的 observation"""
        self.state = self.state.detach()
        self.u_prev_q88 = self.u_prev_q88.detach()
        self.pwm_prev = self.pwm_prev.detach()
        self.applied_target_alpha = self.applied_target_alpha.detach()
        self._theta_ma4_buf = self._theta_ma4_buf.detach()
        self._theta_fir8_buf = self._theta_fir8_buf.detach()
        self._notch_buf = self._notch_buf.detach()
        self.dtheta_iir = self.dtheta_iir.detach()
        self._alpha_fir16_buf = self._alpha_fir16_buf.detach()
        self.dalpha_iir = self.dalpha_iir.detach()
        self._last_theta_deadzone = self._last_theta_deadzone.detach()
        self._last_dtheta_soft = self._last_dtheta_soft.detach()
        self._last_alpha_meas = self._last_alpha_meas.detach()
        self._last_dalpha_blend = self._last_dalpha_blend.detach()
        return self._build_obs_from_cached()

    def rollout_mlp(
        self,
        model,
        steps: int,
        targets: Optional[torch.Tensor] = None,
        disturbs: Optional[torch.Tensor] = None,
        x_scale: Optional[torch.Tensor] = None,
        out_scale: Optional[torch.Tensor] = None,
        record_deg_pwm: bool = True,
        record_states_xs: bool = False,
        theta_noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single-launch GPU closed-loop rollout for 6-32-32-1 MLPControllerQ88 (falls back to loop on CPU)."""
        if self._use_triton_fast:
            if hasattr(model, "get_packed_q88_params"):
                w1_pad, b1, w2, b2, w3, b3 = model.get_packed_q88_params(self.device)
            else:
                w1_i, b1_i = model.fc1.get_integer_params()
                w2_i, b2_i = model.fc2.get_integer_params()
                w3_i, b3_i = model.fc3.get_integer_params()
                w1_pad, b1, w2, b2, w3, b3 = _triton_ops.pack_mlp_q88_weights(
                    torch.tensor(w1_i, device=self.device),
                    torch.tensor(b1_i, device=self.device),
                    torch.tensor(w2_i, device=self.device),
                    torch.tensor(b2_i, device=self.device),
                    torch.tensor(w3_i, device=self.device),
                    torch.tensor(b3_i, device=self.device),
                )
            return _triton_ops.triton_rollout_mlp_q88(
                self, w1_pad, b1, w2, b2, w3, b3, steps,
                targets=targets, disturbs=disturbs,
                x_scale=x_scale, out_scale=out_scale,
                record_deg_pwm=record_deg_pwm, record_states_xs=record_states_xs,
                theta_noise=theta_noise,
            )

        # Fallback PyTorch loop
        T = int(steps)
        B = self.batch_size
        dev = self.device
        rad_to_deg = 180.0 / math.pi
        obs = self._build_obs_from_cached()
        th_rec = torch.empty((T, B), device=dev) if record_deg_pwm else None
        al_rec = torch.empty((T, B), device=dev) if record_deg_pwm else None
        pwm_rec = torch.empty((T, B), device=dev) if record_deg_pwm else None
        xs_rec = torch.empty((T, B, 6), device=dev) if record_states_xs else None
        st_rec = torch.empty((T, B, 4), device=dev) if record_states_xs else None
        with torch.no_grad():
            for t in range(T):
                if targets is not None:
                    obs = self.update_target(targets[t])
                x_in = obs["x_q88"]
                if x_scale is not None:
                    xs_step = x_scale.to(device=dev)
                    x_in = torch.round(x_in * xs_step)
                if record_states_xs:
                    xs_rec[t] = x_in
                    st_rec[t] = self.state
                u = model.forward_bit_exact_gpu(x_in) if hasattr(model, "forward_bit_exact_gpu") else model(x_in)
                if out_scale is not None:
                    u = torch.clamp(torch.round(u * out_scale.to(device=dev)), -2560.0, 2560.0)
                dist_t = disturbs[t] if disturbs is not None else None
                bias_t = (self.theta_zero_bias + theta_noise[t]) if theta_noise is not None else None
                obs, pwm_c = self.step(u, disturb_pend_torque=dist_t, theta_bias_override=bias_t)
                if record_deg_pwm:
                    th_rec[t] = self.state[:, 2] * rad_to_deg
                    al_rec[t] = self.state[:, 0] * rad_to_deg
                    pwm_rec[t] = pwm_c
        out = {"final_state": self.state.clone()}
        if record_deg_pwm:
            out.update({"th_deg": th_rec, "al_deg": al_rec, "pwm": pwm_rec})
        if record_states_xs:
            out.update({"xs": xs_rec, "states": st_rec})
        return out

    def rollout_expert(
        self,
        steps: int,
        targets: Optional[torch.Tensor] = None,
        disturbs: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        record_deg_pwm: bool = True,
        record_states_xs_ys: bool = False,
        expert_fn=None,
        theta_noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single-launch GPU closed-loop rollout for the Q8.8 nonlinear expert policy."""
        if self._use_triton_fast:
            return _triton_ops.triton_rollout_expert_q88(
                self, steps,
                targets=targets, disturbs=disturbs, noise=noise,
                record_deg_pwm=record_deg_pwm, record_states_xs_ys=record_states_xs_ys,
                theta_noise=theta_noise,
            )
        if expert_fn is None:
            raise RuntimeError("expert_fn required for CPU fallback in rollout_expert")
        T = int(steps)
        B = self.batch_size
        dev = self.device
        rad_to_deg = 180.0 / math.pi
        obs = self._build_obs_from_cached()
        th_rec = torch.empty((T, B), device=dev) if record_deg_pwm else None
        al_rec = torch.empty((T, B), device=dev) if record_deg_pwm else None
        pwm_rec = torch.empty((T, B), device=dev) if record_deg_pwm else None
        xs_rec = torch.empty((T, B, 6), device=dev) if record_states_xs_ys else None
        ys_rec = torch.empty((T, B), device=dev) if record_states_xs_ys else None
        st_rec = torch.empty((T, B, 4), device=dev) if record_states_xs_ys else None
        with torch.no_grad():
            for t in range(T):
                if targets is not None:
                    obs = self.update_target(targets[t])
                x_in = obs["x_q88"]
                y_exp = expert_fn(x_in)
                if record_states_xs_ys:
                    xs_rec[t] = x_in
                    ys_rec[t] = y_exp
                    st_rec[t] = self.state
                u = torch.clamp(y_exp + noise[t], -2560.0, 2560.0) if noise is not None else y_exp
                dist_t = disturbs[t] if disturbs is not None else None
                bias_t = (self.theta_zero_bias + theta_noise[t]) if theta_noise is not None else None
                obs, pwm_c = self.step(u, disturb_pend_torque=dist_t, theta_bias_override=bias_t)
                if record_deg_pwm:
                    th_rec[t] = self.state[:, 2] * rad_to_deg
                    al_rec[t] = self.state[:, 0] * rad_to_deg
                    pwm_rec[t] = pwm_c
        out = {"final_state": self.state.clone()}
        if record_deg_pwm:
            out.update({"th_deg": th_rec, "al_deg": al_rec, "pwm": pwm_rec})
        if record_states_xs_ys:
            out.update({"xs": xs_rec, "ys": ys_rec, "states": st_rec})
        return out


def sweep_mlp_configs(
    model,
    x_scales: Optional[torch.Tensor],
    out_scales: Optional[torch.Tensor],
    steps: int = 2500,
    batch_per_cfg: int = 32,
    device: str = "cuda",
    ode_method: str = "rk4",
    domain_rand: bool = True,
    quantize_sensors: bool = True,
    use_hw_fric_comp: bool = True,
    deadzone_rad: float = 0.0,
    dth_iir_alpha: float = 7872.0 / 65536.0,
    theta_ma_weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    use_nn_notch: bool = True,
    init_state_proto: Optional[torch.Tensor] = None,
    targets_proto: Optional[torch.Tensor] = None,
    disturbs_proto: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Runs N gain/input-scaling configs x batch_per_cfg episodes in ONE fused GPU batch rollout.
    x_scales: optional [N, 6] (or [N]) tensor/sequence; out_scales: optional [N] tensor/sequence.
    Returns dict with th_deg/al_deg/pwm reshaped as [steps, N, batch_per_cfg].
    """
    dev_obj = torch.device(device)
    if x_scales is not None:
        x_scales_t = torch.as_tensor(x_scales, device=dev_obj, dtype=torch.float32)
        if x_scales_t.ndim == 1:
            x_scales_t = x_scales_t.unsqueeze(1).expand(-1, 6)
        n_cfg = int(x_scales_t.shape[0])
    else:
        x_scales_t = None
    if out_scales is not None:
        out_scales_t = torch.as_tensor(out_scales, device=dev_obj, dtype=torch.float32)
        if x_scales_t is None:
            n_cfg = int(out_scales_t.shape[0])
    else:
        out_scales_t = None
    if x_scales_t is None and out_scales_t is None:
        n_cfg = 1

    total_B = n_cfg * int(batch_per_cfg)
    env = FurutaTorchEnv(
        batch_size=total_B,
        device=device,
        domain_rand=domain_rand,
        quantize_sensors=quantize_sensors,
        use_hw_fric_comp=use_hw_fric_comp,
        deadzone_rad=deadzone_rad,
        ode_method=ode_method,
        dth_iir_alpha=dth_iir_alpha,
        theta_ma_weights=theta_ma_weights,
        use_nn_notch=use_nn_notch,
    )
    if init_state_proto is not None:
        proto = torch.as_tensor(init_state_proto, device=env.device, dtype=torch.float32)
        if proto.ndim == 1:
            init_full = proto.unsqueeze(0).expand(total_B, 4).contiguous()
        elif proto.shape[0] == batch_per_cfg:
            init_full = proto.unsqueeze(0).expand(n_cfg, batch_per_cfg, 4).reshape(total_B, 4).contiguous()
        else:
            init_full = proto.contiguous()
        env.reset(init_state=init_full)

    xs_full = None
    if x_scales_t is not None:
        xs_full = x_scales_t.unsqueeze(1).expand(n_cfg, batch_per_cfg, 6).reshape(total_B, 6).contiguous()
    os_full = None
    if out_scales_t is not None:
        os_full = out_scales_t.unsqueeze(1).expand(n_cfg, batch_per_cfg).reshape(total_B).contiguous()

    def _tile_seq(seq: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if seq is None:
            return None
        s = seq.to(device=env.device, dtype=torch.float32)
        if s.ndim == 1:
            return s.unsqueeze(1).expand(steps, total_B).contiguous()
        if s.shape[1] == batch_per_cfg:
            return s.unsqueeze(1).expand(steps, n_cfg, batch_per_cfg).reshape(steps, total_B).contiguous()
        return s.contiguous()

    res = env.rollout_mlp(
        model,
        steps=steps,
        targets=_tile_seq(targets_proto),
        disturbs=_tile_seq(disturbs_proto),
        x_scale=xs_full,
        out_scale=os_full,
        record_deg_pwm=True,
        record_states_xs=False,
    )
    return {
        "th_deg": res["th_deg"].reshape(steps, n_cfg, batch_per_cfg),
        "al_deg": res["al_deg"].reshape(steps, n_cfg, batch_per_cfg),
        "pwm": res["pwm"].reshape(steps, n_cfg, batch_per_cfg),
        "final_state": res["final_state"].reshape(n_cfg, batch_per_cfg, 4),
    }
