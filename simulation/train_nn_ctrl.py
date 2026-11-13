# -*- coding: utf-8 -*-
"""
J280 旋转倒立摆 6-32-32-1 定点 Q8.8 神经网络控制器三阶段混合训练与导出脚本
=============================================================================
训练架构 (时序感知与未来状态预测型 - Predictive & History-Aware):
  - Stage 1: 辅助未来预测世界模型 + 闭环回放行为克隆 (Multi-Task World Model Warm-Start)
  - Stage 2: 600ms 长视界进站微流形前瞻分段截断反传 (Truncated NMP-Consistent QAT-BPTT)
  - Stage 3: 真实硬件零偏/非对称静摩擦/电机增益浮动鲁棒精调 (Hardware Invariance Fine-Tuning)

硬件对齐保证:
  - 辅助动力学预测头仅在 Python 训练期挂载于 Layer 2 (归一化 h2 / 256.0) 参与梯度反传，
    导出 BSRAM .hex 权重时完全切除，FPGA 部署端保持 6-32-32-1 0-DSP RTL 100% 逐比特一致 (0 LSB 误差)。
"""

from __future__ import annotations
import os
import copy
import math
import json
import time
import argparse
from typing import Tuple, Dict, List, Optional, Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_env import (
    FurutaTorchEnv,
    build_nn_inputs_q88,
    u_q88_to_pwm,
    sat_signed,
    rshift_signed_ste,
)

try:
    from triton_ops import (
        pack_mlp_q88_weights,
        triton_mlp_q88_eval,
        FusedMLPControllerQ88Fn,
        FakeQuantLinearQ88Fn,
        triton_nonlinear_expert_policy_q88,
        triton_bptt_step_loss,
        TRITON_AVAILABLE as _TRITON_AVAILABLE,
    )
except ImportError:
    try:
        from .triton_ops import (
            pack_mlp_q88_weights,
            triton_mlp_q88_eval,
            FusedMLPControllerQ88Fn,
            FakeQuantLinearQ88Fn,
            triton_nonlinear_expert_policy_q88,
            triton_bptt_step_loss,
            TRITON_AVAILABLE as _TRITON_AVAILABLE,
        )
    except Exception:
        _TRITON_AVAILABLE = False

_USE_TRITON = bool(_TRITON_AVAILABLE)


class FakeQuantLinearQ88(nn.Module):
    """
    严格对齐 FPGA 硬件 `mlp_controller.v` 的 Q8.8 定点全连接层:
      1. 权重 W 与偏置 b 量化为有符号 16-bit Q8.8 整数 (范围限制在 [-16384, +16383] 即 ±64.0)
      2. 累加器: acc_int = (b_int <<< 8) + sum_i (x_int[i] * w_int[n, i])
      3. 输出:   out_int = acc_int >>> 8 (向负无穷算术右移 8 位)
    """

    def __init__(self, in_features: int, out_features: int, weight_limit_q88: int = 16383, non_positive_bias: bool = False, zero_bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_limit_q88 = weight_limit_q88
        self.non_positive_bias = non_positive_bias
        self.zero_bias = zero_bias

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _effective_bias(self) -> torch.Tensor:
        if self.zero_bias:
            return torch.zeros_like(self.bias)
        if self.non_positive_bias:
            return torch.clamp(self.bias, max=0.0)
        return self.bias

    def get_quantized_float_params_ste(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lim_float = float(self.weight_limit_q88) / 256.0
        w_clamped = torch.clamp(self.weight, -lim_float, lim_float)
        b_eff = self._effective_bias()
        b_clamped = torch.clamp(b_eff, -lim_float, lim_float)

        w_q = torch.round(w_clamped * 256.0) / 256.0
        b_q = torch.round(b_clamped * 256.0) / 256.0

        w_ste = w_clamped + (w_q - w_clamped).detach()
        b_ste = b_clamped + (b_q - b_clamped).detach()
        return w_ste, b_ste

    def get_integer_params(self) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            lim = float(self.weight_limit_q88)
            b_eff = self._effective_bias()
            w_int = torch.round(torch.clamp(self.weight * 256.0, -lim, lim)).cpu().numpy().astype(np.int32)
            b_int = torch.round(torch.clamp(b_eff * 256.0, -lim, lim)).cpu().numpy().astype(np.int32)
        return w_int, b_int

    def get_integer_params_gpu(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """缓存式显存整型权重/偏置/量化浮点视图 (零 CPU-GPU 同步，版本自动失效)"""
        dev = self.weight.device
        key = (dev, self.weight.data_ptr(), self.weight._version, self.bias.data_ptr(), self.bias._version)
        cached = getattr(self, "_gpu_param_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], cached[3]
        with torch.no_grad():
            lim = float(self.weight_limit_q88)
            w_int = torch.round(torch.clamp(self.weight.detach() * 256.0, -lim, lim)).to(torch.int32)
            b_eff = self._effective_bias().detach()
            b_int = torch.round(torch.clamp(b_eff * 256.0, -lim, lim)).to(torch.int32)
            w_q = w_int.to(torch.float32) * (1.0 / 256.0)
        self._gpu_param_cache = (key, w_int, b_int, w_q)
        return w_int, b_int, w_q

    def forward(self, x_q88: torch.Tensor) -> torch.Tensor:
        if (
            _USE_TRITON
            and x_q88.is_cuda
            and x_q88.dtype == torch.float32
            and self.in_features <= 64
            and self.out_features <= 64
        ):
            w_int, b_int, w_q = self.get_integer_params_gpu()
            return FakeQuantLinearQ88Fn.apply(
                x_q88,
                self.weight,
                self.bias,
                w_int,
                b_int,
                w_q,
                float(self.weight_limit_q88) / 256.0,
                self.non_positive_bias,
                self.zero_bias,
            )

        w_f, b_f = self.get_quantized_float_params_ste()
        x_f = x_q88 / 256.0
        y_f = b_f + F.linear(x_f, w_f)
        y_cont_q88 = y_f * 256.0

        with torch.no_grad():
            w_int = torch.round(w_f * 256.0)
            b_int = torch.round(b_f * 256.0)
            x_int = torch.round(x_q88)
            acc_q16 = b_int * 256.0 + F.linear(x_int, w_int)
            y_int_q88 = torch.floor(acc_q16 / 256.0)

        return y_cont_q88 + (y_int_q88 - y_cont_q88).detach()


class MLPControllerQ88(nn.Module):
    """
    6 -> 32 (ReLU) -> 32 (ReLU) -> 1 (Clamp ±2560) 定点 Q8.8 神经网络控制器
    训练期外挂辅助未来动力学预测头 (Auxiliary Forward Dynamics Head)
    """

    def __init__(self):
        super().__init__()
        # 主干控制网络 (与 FPGA RTL 100% 对应)
        self.fc1 = FakeQuantLinearQ88(6, 32, non_positive_bias=False)
        self.fc2 = FakeQuantLinearQ88(32, 32, non_positive_bias=False)
        self.fc3 = FakeQuantLinearQ88(32, 1, zero_bias=False)
        self._init_lqr_decompose_seed()

        # 辅助未来预测头 (仅在 Python 训练期存在，导出 .hex 时完全不包含)
        # 输入: Layer 2 的 32 维特征向量 (归一化为 O(1) 浮点)
        # 输出: 预测未来 40ms 后的状态增量 [\Delta\alpha, \Delta\dot{\alpha}, \Delta\theta, \Delta\dot{\theta}]
        self.aux_dynamics_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )

    def _init_lqr_decompose_seed(self) -> None:
        """
        使用正负双通道 ReLU 恒等分解将前 2 个神经元初始化为稳定闭环线性控制律，
        其余 30 个神经元在 fc3 中清零，保证初始状态 100% 纯净继承稳定基础增益。
        """
        with torch.no_grad():
            w_lin = torch.tensor([6.00, 3.60, 0.20, 2.00, 0.10, 0.30], dtype=torch.float32)

            self.fc1.weight.mul_(0.6)
            self.fc2.weight.mul_(0.6)
            self.fc3.weight.mul_(0.6)

            self.fc1.weight[0].copy_(w_lin)
            self.fc1.weight[1].copy_(-w_lin)
            self.fc1.bias.zero_()

            self.fc2.weight[0].zero_()
            self.fc2.weight[0, 0] = 1.0
            self.fc2.weight[1].zero_()
            self.fc2.weight[1, 1] = 1.0
            self.fc2.bias.zero_()

            self.fc3.weight[0, 0] = 1.0
            self.fc3.weight[0, 1] = -1.0
            self.fc3.weight[0, 2:].zero_()
            self.fc3.bias.zero_()

    def _get_packed_q88_train_params(self):
        """缓存打包后的显存整型权重与量化浮点副本 (随权重 version 自动更新，零 CPU-GPU 同步)"""
        dev = self.fc1.weight.device
        key = (
            dev,
            self.fc1.weight.data_ptr(), self.fc1.weight._version,
            self.fc1.bias.data_ptr(), self.fc1.bias._version,
            self.fc2.weight.data_ptr(), self.fc2.weight._version,
            self.fc2.bias.data_ptr(), self.fc2.bias._version,
            self.fc3.weight.data_ptr(), self.fc3.weight._version,
            self.fc3.bias.data_ptr(), self.fc3.bias._version,
        )
        cached = getattr(self, "_packed_q88_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        w1_i, b1_i, w1_q = self.fc1.get_integer_params_gpu()
        w2_i, b2_i, w2_q = self.fc2.get_integer_params_gpu()
        w3_i, b3_i, w3_q = self.fc3.get_integer_params_gpu()
        w1_pad, b1_p, w2_p, b2_p, w3_p, b3_p = pack_mlp_q88_weights(w1_i, b1_i, w2_i, b2_i, w3_i, b3_i)
        bundle = (w1_pad, b1_p, w2_p, b2_p, w3_p, b3_p, w1_q, w2_q, w3_q)
        self._packed_q88_cache = (key, bundle)
        return bundle

    def get_packed_q88_params(self, device: Optional[torch.device] = None):
        """供 FurutaTorchEnv.rollout_mlp 使用的显存打包权重接口"""
        if device is not None and device != self.fc1.weight.device:
            w1_i, b1_i, _ = self.fc1.get_integer_params_gpu()
            w2_i, b2_i, _ = self.fc2.get_integer_params_gpu()
            w3_i, b3_i, _ = self.fc3.get_integer_params_gpu()
            return pack_mlp_q88_weights(
                w1_i.to(device), b1_i.to(device),
                w2_i.to(device), b2_i.to(device),
                w3_i.to(device), b3_i.to(device),
            )
        bundle = self._get_packed_q88_train_params()
        return bundle[:6]

    def forward_with_features(self, x_q88: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播并返回 Layer 2 隐藏特征向量 h2 (用于辅助预测头)"""
        if (
            _USE_TRITON
            and x_q88.is_cuda
            and x_q88.dtype == torch.float32
            and not (
                self.fc1.non_positive_bias or self.fc2.non_positive_bias or self.fc3.non_positive_bias
                or self.fc1.zero_bias or self.fc2.zero_bias or self.fc3.zero_bias
            )
            and self.fc1.weight_limit_q88 == self.fc2.weight_limit_q88 == self.fc3.weight_limit_q88
        ):
            w1_pad, b1_p, w2_p, b2_p, w3_p, b3_p, w1_q, w2_q, w3_q = self._get_packed_q88_train_params()
            return FusedMLPControllerQ88Fn.apply(
                x_q88,
                self.fc1.weight, self.fc1.bias,
                self.fc2.weight, self.fc2.bias,
                self.fc3.weight, self.fc3.bias,
                w1_pad, b1_p, w2_p, b2_p, w3_p, b3_p,
                w1_q, w2_q, w3_q,
                float(self.fc1.weight_limit_q88) / 256.0,
            )

        z1 = self.fc1(x_q88)
        h1 = sat_signed(F.relu(z1), 0, 32767)

        z2 = self.fc2(h1)
        h2 = sat_signed(F.relu(z2), 0, 32767)

        z3 = self.fc3(h2).squeeze(-1)
        u_out = sat_signed(z3, -2560, 2560)
        return u_out, h2

    def forward(self, x_q88: torch.Tensor) -> torch.Tensor:
        u_out, _ = self.forward_with_features(x_q88)
        return u_out

    def predict_future_delta(self, h2_q88: torch.Tensor) -> torch.Tensor:
        """
        防呆要点 1: h2_q88 为 [0, 32767] Q8.8 整数标度，必须除以 256.0 归一化至 O(1) 浮点，
        防止辅助头反传梯度过大冲垮主干预训练权重!
        """
        h2_norm = h2_q88 / 256.0
        return self.aux_dynamics_head(h2_norm)

    def forward_bit_exact_numpy(self, x_q88_np: np.ndarray) -> np.ndarray:
        """纯整数 Numpy 推理 (100% 镜像 Verilog 硬件寄存器行为)"""
        w1, b1 = self.fc1.get_integer_params()
        w2, b2 = self.fc2.get_integer_params()
        w3, b3 = self.fc3.get_integer_params()

        x = x_q88_np.astype(np.int64)

        acc1 = (b1.astype(np.int64) << 8) + (x @ w1.T.astype(np.int64))
        s1 = acc1 >> 8
        h1 = np.clip(s1, 0, 32767)

        acc2 = (b2.astype(np.int64) << 8) + (h1 @ w2.T.astype(np.int64))
        s2 = acc2 >> 8
        h2 = np.clip(s2, 0, 32767)

        acc3 = (b3.astype(np.int64) << 8) + (h2 @ w3.T.astype(np.int64))
        s3 = (acc3 >> 8).reshape(-1)
        u_out = np.clip(s3, -2560, 2560)
        return u_out.astype(np.int32)

    def forward_bit_exact_gpu(self, x_q88: torch.Tensor) -> torch.Tensor:
        """严格镜像 Verilog RTL 的纯定点 Q8.8 显存张量推理 (零 CPU 拷贝, 逐位完全对齐)"""
        if _USE_TRITON and x_q88.is_cuda and x_q88.dtype == torch.float32:
            w1_pad, b1_p, w2_p, b2_p, w3_p, b3_p = self.get_packed_q88_params(x_q88.device)
            return triton_mlp_q88_eval(x_q88, w1_pad, b1_p, w2_p, b2_p, w3_p, b3_p)

        w1_i, b1_i, _ = self.fc1.get_integer_params_gpu()
        w2_i, b2_i, _ = self.fc2.get_integer_params_gpu()
        w3_i, b3_i, _ = self.fc3.get_integer_params_gpu()

        dev = x_q88.device
        w1_t = w1_i.to(device=dev, dtype=torch.float32)
        b1_t = b1_i.to(device=dev, dtype=torch.float32)
        w2_t = w2_i.to(device=dev, dtype=torch.float32)
        b2_t = b2_i.to(device=dev, dtype=torch.float32)
        w3_t = w3_i.to(device=dev, dtype=torch.float32)
        b3_t = b3_i.to(device=dev, dtype=torch.float32)

        x = x_q88.float()
        acc1 = b1_t * 256.0 + x @ w1_t.T
        h1 = torch.clamp(torch.floor(acc1 / 256.0), 0.0, 32767.0)

        acc2 = b2_t * 256.0 + h1 @ w2_t.T
        h2 = torch.clamp(torch.floor(acc2 / 256.0), 0.0, 32767.0)

        acc3 = b3_t * 256.0 + (h2 @ w3_t.T).squeeze(-1)
        u_out = torch.clamp(torch.floor(acc3 / 256.0), -2560.0, 2560.0)
        return u_out


def compute_aux_predict_loss(pred_delta: torch.Tensor, true_delta: torch.Tensor) -> torch.Tensor:
    """
    防呆要点 1: 预测目标量纲均衡加权
    true_delta: [B, 4] 对应 [Delta_alpha, Delta_dalpha, Delta_theta, Delta_dtheta]
    位移增量 ~0.02 rad 乘以高权重 (10x, 20x)，角速度增量 ~0.5 rad/s 保持 1x，使 4 通道梯度均衡!
    """
    scale = torch.tensor([10.0, 1.0, 20.0, 1.0], device=pred_delta.device)
    diff = (pred_delta - true_delta) * scale
    return torch.mean(diff ** 2)


def nonlinear_expert_policy_q88(x_q88: torch.Tensor) -> torch.Tensor:
    """线性稳定 + 0.45°死区微脉冲捕获 + 过阻尼巡航与静摩擦自锁专家策略:
    - 内环: k_theta = 60.0, k_dtheta = 4.50 (闭环特征根全在左半平面) + ±0.45° 死区边缘微脉冲捕获 (+0.26V*tanh)
      并在仅 1-LSB 跳字且摆角处于死区内时柔顺衰减微分毛刺；
    - 外环: 巡航期望速度 v_des = -0.90*tanh(2.0*e_alpha) 与柔和破摩蠕动，在 ±1.0° 内平滑沉入 [-14, +14] PWM 静音窗。
    """
    if _USE_TRITON and x_q88.is_cuda and x_q88.dtype == torch.float32 and not x_q88.requires_grad:
        return triton_nonlinear_expert_policy_q88(x_q88)

    theta_dz_rad = x_q88[..., 0] / 2048.0
    dtheta_rad_s = x_q88[..., 1] / 256.0
    e_alpha_coarse_rad = x_q88[..., 2] / 1064.96
    dalpha_rad_s = x_q88[..., 3] / 266.24
    e_alpha_fine_rad = x_q88[..., 4] / 4259.84
    u_prev_volt = x_q88[..., 5] / 213.333

    # 1. 内环救杆力矩 + ±0.45° 死区微脉冲补偿 + 死区内 1-LSB 微分抖动柔顺抑制
    in_th_dz = torch.exp(-((theta_dz_rad / 0.0015) ** 2))
    dth_quiet = torch.sign(dtheta_rad_s) * F.relu(torch.abs(dtheta_rad_s) - 0.14)
    dth_eff = in_th_dz * dth_quiet + (1.0 - in_th_dz) * dtheta_rad_s

    v_th_boost = 0.26 * torch.tanh(theta_dz_rad / 0.0015)
    v_pole = (
        60.0 * theta_dz_rad
        + v_th_boost
        + 4.50 * dth_eff
        + 70.0 * (theta_dz_rad ** 3)
    )

    # 2. 外环速度包络与柔和破摩蠕动
    v_des = -0.90 * torch.tanh(2.0 * e_alpha_coarse_rad)
    creep_gate = 1.0 - torch.exp(-((F.relu(torch.abs(e_alpha_fine_rad) - 0.015) / 0.012) ** 2))
    v_creep = 0.24 * torch.tanh(e_alpha_fine_rad / 0.005) * creep_gate
    v_arm = 2.50 * (dalpha_rad_s - v_des) + 0.25 * torch.tanh(2.0 * e_alpha_coarse_rad) + v_creep

    # 3. 靶心静摩擦自锁漏斗: 在 ±1.0° (0.018 rad) 且低速时平息外环牵引
    arm_lock_funnel = torch.exp(-((e_alpha_fine_rad / 0.018) ** 2)) * torch.exp(
        -((dalpha_rad_s / 0.14) ** 2)
    )
    pole_safe_gate = torch.exp(-16.0 * (theta_dz_rad ** 2))
    v_active = v_pole + pole_safe_gate * v_arm * (1.0 - 0.94 * arm_lock_funnel)

    # 4. 当摆杆处于 0.45° 死区内部且转臂已停稳时，沉入 [-14, +14] PWM 静音窗
    quiet_lock = (
        arm_lock_funnel
        * in_th_dz
        * torch.exp(-((dtheta_rad_s / 0.22) ** 2))
    )
    v_damped = v_active * (1.0 - 0.92 * quiet_lock)

    # 5. 一阶平滑记忆滤波
    v_smooth = 0.70 * v_damped + 0.30 * u_prev_volt
    return torch.clamp(v_smooth * (2560.0 / 12.0), -2560.0, 2560.0)


def collect_closed_loop_rollout_buffer(
    device: torch.device,
    batch_size: int = 128,
    rollout_steps: int = 360,
    horizon: int = 40,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    在真实量化 + FIR/IIR滤波 + 摩擦环境中运行专家策略，收集闭环时序轨迹与精确 40ms 未来状态增量标签。
    采用干净进站轨迹为主 + 轻量离流形探索噪声，保证死区边缘微脉冲样本不被大噪声淹没。
    """
    env = FurutaTorchEnv(
        batch_size=batch_size,
        device=str(device),
        domain_rand=True,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        deadzone_rad=0.006,
        ode_method="heun",
    )
    all_x, all_y, all_ds = [], [], []
    valid_T = rollout_steps - horizon
    with torch.no_grad():
        for dock_r, noise_amp in ((0.70, 0.0), (0.30, 10.0), (0.0, 12.0)):
            obs = env.reset(docking_ratio=dock_r)
            if getattr(env, "_use_triton_fast", False) and hasattr(env, "rollout_expert"):
                noise_t = (
                    torch.empty((rollout_steps, batch_size), device=device, dtype=torch.float32).uniform_(
                        -noise_amp, noise_amp
                    )
                    if noise_amp > 0.0
                    else None
                )
                ro = env.rollout_expert(
                    steps=rollout_steps,
                    noise=noise_t,
                    record_deg_pwm=False,
                    record_states_xs_ys=True,
                    expert_fn=nonlinear_expert_policy_q88,
                )
                states_t = ro["states"]
                xs_t = ro["xs"]
                ys_t = ro["ys"]
            else:
                xs, ys, states = [], [], []
                for _ in range(rollout_steps):
                    x_k = obs["x_q88"]
                    y_exp = nonlinear_expert_policy_q88(x_k)
                    if noise_amp > 0.0:
                        u_noisy = torch.clamp(
                            y_exp + torch.empty_like(y_exp).uniform_(-noise_amp, noise_amp),
                            -2560.0,
                            2560.0,
                        )
                    else:
                        u_noisy = y_exp
                    states.append(env.state.clone())
                    xs.append(x_k.clone())
                    ys.append(y_exp.clone())
                    obs, _ = env.step(u_noisy)
                states_t = torch.stack(states, dim=0)  # [T, B, 4]
                xs_t = torch.stack(xs, dim=0)          # [T, B, 6]
                ys_t = torch.stack(ys, dim=0)          # [T, B]
            ds_t = states_t[horizon:] - states_t[:valid_T]
            all_x.append(xs_t[:valid_T].reshape(-1, 6))
            all_y.append(ys_t[:valid_T].reshape(-1))
            all_ds.append(ds_t.reshape(-1, 4))
    return torch.cat(all_x, dim=0), torch.cat(all_y, dim=0), torch.cat(all_ds, dim=0)


def sample_expert_dataset(
    n_samples: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    生成全域覆盖样本 + 专家控制量 + 物理一致 40ms 状态增量估计 (强化死区进站细粒度采样)
    """
    n_dock = int(n_samples * 0.45)
    n_mid = int(n_samples * 0.35)
    n_wide = n_samples - n_dock - n_mid

    th1 = torch.empty(n_dock, device=device).uniform_(-0.025, 0.025)
    dth1 = torch.empty(n_dock, device=device).uniform_(-0.28, 0.28)
    ea1 = torch.empty(n_dock, device=device).uniform_(-0.05, 0.05)
    da1 = torch.empty(n_dock, device=device).uniform_(-0.25, 0.25)

    th2 = torch.empty(n_mid, device=device).uniform_(-0.10, 0.10)
    dth2 = torch.empty(n_mid, device=device).uniform_(-1.0, 1.0)
    ea2 = torch.empty(n_mid, device=device).uniform_(-1.8, 1.8)
    da2 = torch.empty(n_mid, device=device).uniform_(-1.5, 1.5)

    th3 = torch.empty(n_wide, device=device).uniform_(-0.30, 0.30)
    dth3 = torch.empty(n_wide, device=device).uniform_(-3.0, 3.0)
    ea3 = torch.empty(n_wide, device=device).uniform_(-2.5, 2.5)
    da3 = torch.empty(n_wide, device=device).uniform_(-3.0, 3.0)

    th = torch.cat([th1, th2, th3])
    dth = torch.cat([dth1, dth2, dth3])
    ea = torch.cat([ea1, ea2, ea3])
    da = torch.cat([da1, da2, da3])

    theta_q16 = th * 65536.0
    dtheta_q16 = dth * 65536.0
    alpha_err_ctrl_q16 = ea * 17039.36
    dalpha_ctrl_q16 = da * 17039.36

    x_base_q88 = build_nn_inputs_q88(
        theta_q16=theta_q16,
        dtheta_q16=dtheta_q16,
        alpha_err_ctrl_q16=alpha_err_ctrl_q16,
        dalpha_ctrl_q16=dalpha_ctrl_q16,
        u_prev_q88=torch.zeros(n_samples, device=device),
        enc_scale_shift=0,
    )
    u_base = nonlinear_expert_policy_q88(x_base_q88)
    u_prev_q88 = torch.clamp(
        u_base + torch.empty_like(u_base).uniform_(-80.0, 80.0),
        -2560.0,
        2560.0,
    )

    x_q88 = build_nn_inputs_q88(
        theta_q16=theta_q16,
        dtheta_q16=dtheta_q16,
        alpha_err_ctrl_q16=alpha_err_ctrl_q16,
        dalpha_ctrl_q16=dalpha_ctrl_q16,
        u_prev_q88=u_prev_q88,
        enc_scale_shift=0,
    )
    y_q88 = nonlinear_expert_policy_q88(x_q88)

    v_cmd = y_q88 * (12.0 / 2560.0)
    delta_alpha = da * 0.040
    delta_dalpha = (-1.1 * da + 8.2 * v_cmd) * 0.040
    delta_theta = dth * 0.040
    delta_dtheta = (144.3 * torch.sin(th) - 12.0 * v_cmd) * 0.040
    true_delta = torch.stack([delta_alpha, delta_dalpha, delta_theta, delta_dtheta], dim=-1)

    return x_q88, y_q88, true_delta


def train_stage1_bc(model: MLPControllerQ88, device: torch.device, epochs: int = 1500) -> None:
    print("=== [Stage 1] 辅助未来预测世界模型 + 分区加权闭环回放行为克隆 (Multi-Task World Model BC) ===")
    buf_x, buf_y, buf_ds = collect_closed_loop_rollout_buffer(device)
    n_buf = buf_x.shape[0]
    print(f"  Collected {n_buf} closed-loop rollout transitions (with exact 40ms future deltas)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
    x_zero = torch.zeros((1, 6), device=device)

    for ep in range(1, epochs + 1):
        idx = torch.randint(0, n_buf, (2048,), device=device)
        x_syn, y_syn, ds_syn = sample_expert_dataset(2048, device)
        x_q88 = torch.cat([buf_x[idx], x_syn], dim=0)
        y_q88 = torch.cat([buf_y[idx], y_syn], dim=0)
        true_delta = torch.cat([buf_ds[idx], ds_syn], dim=0)

        pred_q88, h2 = model.forward_with_features(x_q88)
        pred_delta = model.predict_future_delta(h2)

        # 对真实闭环进站流形及死区边缘微角度给予高权重，避免大角度饱和样本掩盖死区捕获脉冲精度
        sample_w = torch.ones_like(y_q88)
        sample_w[:2048] = 2.5
        sample_w = sample_w * torch.where(torch.abs(x_q88[:, 0]) < 40.0, 2.5, 1.0)
        loss_bc = torch.mean(sample_w * (((pred_q88 - y_q88) / 256.0) ** 2))
        loss_aux = compute_aux_predict_loss(pred_delta, true_delta)

        u_zero = model(x_zero)
        pred_neg_q88, _ = model.forward_with_features(-x_q88)
        sym_loss = torch.mean(((pred_q88 + pred_neg_q88) / 256.0) ** 2)

        loss = loss_bc + 0.06 * loss_aux + 2.0 * torch.mean((u_zero / 256.0) ** 2) + 0.1 * sym_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if ep % 300 == 0 or ep == 1:
            mae_pwm = torch.mean(torch.abs(pred_q88 - y_q88)).item() * (1000.0 / 2560.0)
            print(
                f"  Epoch {ep:4d}/{epochs} | Loss: {loss.item():.4f} (BC: {loss_bc.item():.4f}, AuxPred: {loss_aux.item():.4f}) | "
                f"MAE: {mae_pwm:.2f} PWM | u(0): {u_zero.item():.1f}",
                flush=True,
            )


def compute_bptt_step_loss(
    env: FurutaTorchEnv,
    u_q88: torch.Tensor,
    u_prev: torch.Tensor,
    u_exp: torch.Tensor,
    w_dagger: float,
    lock_w: float = 0.45,
    smooth_w: float = 0.02,
    step_scale: float = 1.0,
) -> torch.Tensor:
    """
    NMP 一致平坦坐标流形损失 + 有界 Sigmoid 静摩擦自锁损失:
    - 使用打击中心平坦坐标 z1 = e_alpha + 0.6871*theta, z2 = dalpha + 0.6871*dtheta
      消除短窗口 BPTT 下非最小相位反向垫步导致的反相梯度冲突;
    - 移除 3.0*dtheta^2 短窗负向压制项与冲突强 theta_ref 倾角项，保护内环高刚度不坍塌;
    - 自锁损失采用有界 Sigmoid((|u_pwm| - 13.0) / 1.2)，仅在 ±14 PWM 边界平滑诱导沉底:
      在 |u_pwm| <= 10 PWM 已锁区及 |u_pwm| > 22 PWM 救杆区梯度天然趋零，配合 4 维直立门控
      内适度放松 DAgger 锚定，既绝不拉垮救杆刚度又释放 BPTT 定点静摩擦自锁优化空间。
    """
    if _USE_TRITON and u_q88.is_cuda and u_q88.dtype == torch.float32:
        return triton_bptt_step_loss(
            env.state,
            env.applied_target_alpha,
            u_q88,
            u_prev,
            u_exp,
            w_dagger,
            lock_w,
            smooth_w,
            step_scale=step_scale,
        )

    lambda_cop = 0.6871
    alpha = env.state[:, 0]
    dalpha = env.state[:, 1]
    theta = env.state[:, 2]
    dtheta = env.state[:, 3]
    e_alpha = alpha - env.applied_target_alpha

    z1 = e_alpha + lambda_cop * theta
    z2 = dalpha + lambda_cop * dtheta
    v_des_flat = -0.90 * torch.tanh(2.0 * z1)

    loss_manifold = (
        6.0 * (theta ** 2)
        + 2.0 * ((z2 - v_des_flat.detach()) ** 2)
        + 1.5 * (z1 ** 2)
        + 200.0 * (F.relu(torch.abs(theta) - 0.16) ** 2)
    )

    arm_gate = torch.exp(-((e_alpha / 0.022) ** 2) - ((dalpha / 0.12) ** 2))
    pole_lock_gate = torch.exp(-((theta / 0.0055) ** 2) - ((dtheta / 0.14) ** 2))
    dock_gate_4d = (arm_gate * pole_lock_gate).detach()

    u_pwm_est = u_q88 * (1000.0 / 2560.0)
    abs_u_smooth = torch.sqrt(u_pwm_est ** 2 + 1.0)
    prob_violate = torch.sigmoid((abs_u_smooth - 13.0) / 1.2)
    loss_lock = dock_gate_4d * lock_w * prob_violate

    w_dag_eff = w_dagger * (1.0 - 0.65 * dock_gate_4d)
    loss_dagger = w_dag_eff * (((u_q88 - u_exp) / 256.0) ** 2) if w_dagger > 0.0 else 0.0
    loss_smooth = smooth_w * (((u_q88 - u_prev) / 256.0) ** 2)

    out = torch.mean(loss_manifold + loss_lock + loss_smooth + loss_dagger)
    return out * step_scale if step_scale != 1.0 else out


def _compute_anchor_reg(
    model: MLPControllerQ88,
    x_seq: List[torch.Tensor],
    device: torch.device,
    stride: int = 6,
    x_zero: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """保持过零点 u(0)=0 与奇函数反对称性，防止 BPTT 训练漂移出直流偏置"""
    if x_zero is None:
        x_zero = torch.zeros((1, 6), device=device)
    u_zero = model(x_zero)
    x_sym = torch.cat(x_seq[::stride], dim=0)
    u_pos, _ = model.forward_with_features(x_sym)
    u_neg, _ = model.forward_with_features(-x_sym)
    return 2.0 * torch.mean((u_zero / 256.0) ** 2) + 0.2 * torch.mean(((u_pos + u_neg) / 256.0) ** 2)


def train_stage2_bptt(
    model: MLPControllerQ88,
    device: torch.device,
    iterations: int = 60,
    eval_interval: int = 15,
    best_tracker: Optional[Dict] = None,
    batch_size: int = 512,
    lr: float = 2.8e-4,
) -> None:
    print(f"\n=== [Stage 2] 600ms 长视界进站微流形分段截断反传 (5x120ms Truncated NMP-Consistent BPTT, B={batch_size}, lr={lr:.1e}) ===")
    env = FurutaTorchEnv(
        batch_size=batch_size,
        device=str(device),
        domain_rand=True,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        deadzone_rad=0.006,
        ode_method="heun",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=max(lr * 0.1, 1e-5))

    n_segments = 5
    seg_len = 120  # 5 x 120ms = 600ms 总视界
    pred_horizon = 40
    inv_seg_len = 1.0 / float(seg_len)
    x_zero = torch.zeros((1, 6), device=device)
    has_fast_bptt = hasattr(env, "step_bptt_x")

    for it in range(1, iterations + 1):
        obs = env.reset(docking_ratio=0.55)
        x_q88 = obs["x_q88"]

        w_dagger = 1.40 + 0.5 * (2.60 - 1.40) * (1.0 + math.cos(math.pi * (it - 1) / max(1, iterations - 1)))
        w_pred = 0.02 + 0.5 * (0.12 - 0.02) * (1.0 + math.cos(math.pi * (it - 1) / max(1, iterations - 1)))

        iter_loss_val = 0.0

        for seg in range(n_segments):
            seg_loss = torch.zeros((), device=device)
            h2_seq: List[torch.Tensor] = []
            state_seq: List[torch.Tensor] = []
            x_seq: List[torch.Tensor] = []
            if seg == 1:
                dist_mask = (torch.rand((25, batch_size), device=device) < 0.20).float()
                seg1_dist = dist_mask * torch.empty((25, batch_size), device=device).uniform_(-0.020, 0.020)
            else:
                seg1_dist = None

            for step in range(seg_len):
                x_seq.append(x_q88)
                state_seq.append(env.state.detach())
                u_q88, h2 = model.forward_with_features(x_q88)
                h2_seq.append(h2)
                u_prev = env.u_prev_q88

                with torch.no_grad():
                    u_exp = nonlinear_expert_policy_q88(x_q88)

                disturb = seg1_dist[step - 20] if (seg == 1 and 20 <= step < 45) else None

                if has_fast_bptt:
                    x_next, _ = env.step_bptt_x(u_q88, disturb_pend_torque=disturb)
                else:
                    obs_next, _ = env.step(u_q88, disturb_pend_torque=disturb)
                    x_next = obs_next["x_q88"]

                step_loss = compute_bptt_step_loss(
                    env=env,
                    u_q88=u_q88,
                    u_prev=u_prev,
                    u_exp=u_exp,
                    w_dagger=w_dagger,
                    lock_w=0.45,
                    smooth_w=0.02,
                    step_scale=inv_seg_len,
                )
                seg_loss = seg_loss + step_loss
                x_q88 = x_next

            # 联合训练辅助 40ms 动力学未来预测头 (余弦退火 w_pred: 0.12 -> 0.02)
            h2_batch = torch.cat(h2_seq[: seg_len - pred_horizon], dim=0)
            ds_true = torch.cat(
                [state_seq[t + pred_horizon] - state_seq[t] for t in range(seg_len - pred_horizon)],
                dim=0,
            ).detach()
            pred_delta = model.predict_future_delta(h2_batch)
            seg_loss = (
                seg_loss
                + w_pred * compute_aux_predict_loss(pred_delta, ds_true)
                + _compute_anchor_reg(model, x_seq, device, stride=6, x_zero=x_zero)
            )

            optimizer.zero_grad(set_to_none=True)
            seg_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

            iter_loss_val += seg_loss.item() / float(n_segments)
            obs = env.detach_state()
            x_q88 = obs["x_q88"]

        scheduler.step()

        if it % eval_interval == 0 or it == 1:
            mean_th_deg = torch.mean(torch.abs(env.state[:, 2])).item() * (180.0 / math.pi)
            mean_ea_deg = torch.mean(torch.abs(env.state[:, 0] - env.applied_target_alpha)).item() * (180.0 / math.pi)
            print(
                f"  Iter {it:3d}/{iterations} | Loss: {iter_loss_val:.4f} | End |theta|: {mean_th_deg:.2f}° | "
                f"End |e_alpha|: {mean_ea_deg:.2f}° | w_dag: {w_dagger:.2f} | w_pred: {w_pred:.3f}",
                flush=True,
            )
            if best_tracker is not None and it % eval_interval == 0:
                m = evaluate_closed_loop_benchmarks(model, device, label=f"Stage2 It{it}")
                if m["composite_score"] < best_tracker["score"]:
                    best_tracker["score"] = m["composite_score"]
                    best_tracker["state"] = copy.deepcopy(model.state_dict())
                    best_tracker["metrics"] = m
                    best_tracker["tag"] = f"Stage2 It{it}"


def train_stage3_robustness(
    model: MLPControllerQ88,
    device: torch.device,
    iterations: int = 30,
    eval_interval: int = 10,
    best_tracker: Optional[Dict] = None,
    batch_size: int = 512,
    lr: float = 8.5e-5,
) -> None:
    print(f"\n=== [Stage 3] 实机零漂微扰与非对称摩擦鲁棒精调 (Hardware Invariance Fine-Tuning, B={batch_size}, lr={lr:.1e}) ===")
    # 残余零偏限制在 ±0.35° (0.006 rad)，配合硬件 ±0.45° 死区与小学习率微调，守住标称自锁并提升实机偏置鲁棒性
    env = FurutaTorchEnv(
        batch_size=batch_size,
        device=str(device),
        domain_rand=True,
        max_zero_bias_rad=0.006,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        deadzone_rad=0.006,
        ode_method="heun",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=max(lr * (1.0 / 6.0), 1e-5))

    n_segments = 3
    seg_len = 120  # 3 x 120ms = 360ms 视界 (避免突然切换 200ms 引起长窗方差尖峰)
    inv_seg_len = 1.0 / float(seg_len)
    x_zero = torch.zeros((1, 6), device=device)
    has_fast_bptt = hasattr(env, "step_bptt_x")

    for it in range(1, iterations + 1):
        obs = env.reset(docking_ratio=0.60)
        x_q88 = obs["x_q88"]
        iter_loss_val = 0.0

        for seg in range(n_segments):
            seg_loss = torch.zeros((), device=device)
            x_seq: List[torch.Tensor] = []

            for step in range(seg_len):
                x_seq.append(x_q88)
                u_q88, _ = model.forward_with_features(x_q88)
                u_prev = env.u_prev_q88

                with torch.no_grad():
                    u_exp = nonlinear_expert_policy_q88(x_q88)

                if has_fast_bptt:
                    x_next, _ = env.step_bptt_x(u_q88)
                else:
                    obs_next, _ = env.step(u_q88)
                    x_next = obs_next["x_q88"]

                step_loss = compute_bptt_step_loss(
                    env=env,
                    u_q88=u_q88,
                    u_prev=u_prev,
                    u_exp=u_exp,
                    w_dagger=1.50,
                    lock_w=0.35,
                    smooth_w=0.02,
                    step_scale=inv_seg_len,
                )
                seg_loss = seg_loss + step_loss
                x_q88 = x_next

            seg_loss = seg_loss + _compute_anchor_reg(model, x_seq, device, stride=6, x_zero=x_zero)

            optimizer.zero_grad(set_to_none=True)
            seg_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

            iter_loss_val += seg_loss.item() / float(n_segments)
            obs = env.detach_state()
            x_q88 = obs["x_q88"]

        scheduler.step()

        if it % eval_interval == 0 or it == 1:
            mean_th_deg = torch.mean(torch.abs(env.state[:, 2])).item() * (180.0 / math.pi)
            mean_ea_deg = torch.mean(torch.abs(env.state[:, 0] - env.applied_target_alpha)).item() * (180.0 / math.pi)
            print(
                f"  Iter {it:3d}/{iterations} | Robust Loss: {iter_loss_val:.4f} | End |theta|: {mean_th_deg:.2f}° | "
                f"End |e_alpha|: {mean_ea_deg:.2f}°",
                flush=True,
            )
            if best_tracker is not None and it % eval_interval == 0:
                m = evaluate_closed_loop_benchmarks(model, device, label=f"Stage3 It{it}")
                if m["composite_score"] < best_tracker["score"]:
                    best_tracker["score"] = m["composite_score"]
                    best_tracker["state"] = copy.deepcopy(model.state_dict())
                    best_tracker["metrics"] = m
                    best_tracker["tag"] = f"Stage3 It{it}"


def evaluate_policy_benchmarks(
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    label: str = "NN Q8.8",
    _mlp_model: Optional[MLPControllerQ88] = None,
) -> Dict[str, float]:
    """
    在完整闭环时域仿真中并行验证策略的关键指标 (100% 硬件算术对齐):
      - [1..4] 标称环境 (Mode 0 12°起摆、45°阶跃、120°阶跃、0.04N*m 冲击抗扰)
      - [5]    实机摄动压力测试 (±0.35°残余零偏 + ±15%电机增益 + 非对称摩擦)
    """
    print(f"\n=== [Validation: {label}] 纯整数 Q8.8 闭环基准测试 (含实机零偏/摩擦摄动压测) ===")
    metrics: Dict[str, float] = {}

    # 并行 8 条轨迹: 0..3 为标称无摄动，4..7 为最坏硬件摄动角点 (±0.35°零偏 + ±15%增益 + 非对称摩擦)
    env = FurutaTorchEnv(batch_size=8, device=str(device), domain_rand=False, quantize_sensors=True, use_hw_fric_comp=True)

    init_s = torch.zeros((8, 4), device=device)
    init_s[0] = torch.tensor([0.0, 0.0, 12.0 * math.pi / 180.0, 1.0], device=device)
    init_s[1] = torch.tensor([0.0, 0.0, 0.01, 0.0], device=device)
    init_s[2] = torch.tensor([0.0, 0.0, 0.01, 0.0], device=device)
    init_s[3] = torch.tensor([0.0, 0.0, 0.0, 0.0], device=device)
    init_s[4] = torch.tensor([0.0, 0.0, 8.0 * math.pi / 180.0, 0.5], device=device)
    init_s[5] = torch.tensor([0.0, 0.0, -8.0 * math.pi / 180.0, -0.5], device=device)
    init_s[6] = torch.tensor([0.0, 0.0, 0.01, 0.0], device=device)
    init_s[7] = torch.tensor([0.0, 0.0, -0.01, 0.0], device=device)

    obs = env.reset(init_state=init_s, target_alpha=torch.zeros(8, device=device))

    # 为轨迹 4..7 注入固定确定的硬件摄动参数 (零随机波动，保证择优打分严格可比)
    env.theta_zero_bias[4:] = torch.tensor([0.006, -0.006, 0.0045, -0.0045], device=device)
    env.motor_gain_scale[4:] = torch.tensor([0.85, 1.15, 0.90, 1.10], device=device)
    env.tau_c_pos[4:] = env.tau_c_nom * torch.tensor([1.25, 0.80, 1.15, 0.90], device=device)
    env.tau_c_neg[4:] = env.tau_c_nom * torch.tensor([0.90, 1.15, 0.85, 1.20], device=device)
    env.v_dead_pos[4:] = torch.tensor([0.42, 0.32, 0.40, 0.34], device=device)
    env.v_dead_neg[4:] = torch.tensor([0.34, 0.40, 0.32, 0.42], device=device)

    tgt_rad_45 = 45.0 * math.pi / 180.0
    tgt_rad_120 = 120.0 * math.pi / 180.0
    steps = torch.arange(1, 6001, device=device, dtype=torch.float32)
    tgt_45_seq = torch.clamp(steps * 0.00040, max=tgt_rad_45)
    tgt_120_seq = torch.clamp(steps * 0.00065, max=tgt_rad_120)
    targets = torch.zeros((6000, 8), device=device)
    targets[:, 1] = tgt_45_seq
    targets[:, 2] = tgt_120_seq
    targets[:, 6] = tgt_45_seq
    targets[:, 7] = tgt_45_seq

    if _mlp_model is None:
        bound_self = getattr(policy_fn, "__self__", None)
        bound_func = getattr(policy_fn, "__func__", None)
        if isinstance(bound_self, MLPControllerQ88) and bound_func is MLPControllerQ88.forward_bit_exact_gpu:
            _mlp_model = bound_self

    disturbs = torch.zeros((6000, 8), device=device, dtype=torch.float32)
    disturbs[200:250, 3] = 0.040

    if getattr(env, "_use_triton_fast", False) and _mlp_model is not None and hasattr(env, "rollout_mlp"):
        ro = env.rollout_mlp(_mlp_model, 6000, targets=targets, disturbs=disturbs, record_deg_pwm=True)
        th_rec, al_rec, pwm_rec = ro["th_deg"], ro["al_deg"], ro["pwm"]
    elif getattr(env, "_use_triton_fast", False) and policy_fn is nonlinear_expert_policy_q88 and hasattr(env, "rollout_expert"):
        ro = env.rollout_expert(
            6000,
            targets=targets,
            disturbs=disturbs,
            record_deg_pwm=True,
            expert_fn=nonlinear_expert_policy_q88,
        )
        th_rec, al_rec, pwm_rec = ro["th_deg"], ro["al_deg"], ro["pwm"]
    else:
        th_rec = torch.empty((6000, 8), device=device)
        al_rec = torch.empty((6000, 8), device=device)
        pwm_rec = torch.empty((6000, 8), device=device)

        for step_ms in range(6000):
            obs = env.update_target(targets[step_ms])
            with torch.no_grad():
                u_t = policy_fn(obs["x_q88"])
            dist = disturbs[step_ms] if 200 <= step_ms < 250 else None
            obs, pwm_t = env.step(u_t, disturb_pend_torque=dist)
            th_rec[step_ms] = env.state[:, 2] * (180.0 / math.pi)
            al_rec[step_ms] = env.state[:, 0] * (180.0 / math.pi)
            pwm_rec[step_ms] = pwm_t

    th_np = th_rec.cpu().numpy()
    al_np = al_rec.cpu().numpy()
    pwm_np = pwm_rec.cpu().numpy()

    # 场景 1: Mode 0 12° 起摆捕获与自锁 (前 4000ms)
    th_0 = th_np[:4000, 0]
    al_0 = al_np[:4000, 0]
    pwm_0 = pwm_np[:4000, 0]
    mode0_quiet_pct = float(np.mean(np.abs(pwm_0[-1000:]) <= 14.0) * 100.0)
    metrics["mode0_max_theta_deg"] = float(np.max(np.abs(th_0)))
    metrics["mode0_ss_theta_deg"] = float(np.mean(np.abs(th_0[-500:])))
    metrics["mode0_ss_alpha_deg"] = float(np.mean(np.abs(al_0[-500:])))
    metrics["mode0_quiet_pwm_pct"] = mode0_quiet_pct
    print(
        f"  [1] Mode 0 12°起摆捕获与自锁: 峰值|theta|={metrics['mode0_max_theta_deg']:.2f}°, "
        f"稳态|theta|={metrics['mode0_ss_theta_deg']:.3f}°, 稳态|alpha|={metrics['mode0_ss_alpha_deg']:.3f}°, "
        f"静音死区自锁率 (|PWM|<=14)={mode0_quiet_pct:.1f}%"
    )

    # 场景 2: 45° 阶跃 (前 5000ms)
    al_1 = al_np[:5000, 1]
    pwm_1 = pwm_np[:5000, 1]
    ss_err_45 = float(np.mean(np.abs(al_1[-500:] - 45.0)))
    overshoot_45 = float(max(0.0, np.max(al_1) - 45.0))
    step45_quiet_pct = float(np.mean(np.abs(pwm_1[-1000:]) <= 14.0) * 100.0)
    metrics["step45_ss_err_deg"] = ss_err_45
    metrics["step45_overshoot_deg"] = overshoot_45
    metrics["step45_quiet_pwm_pct"] = step45_quiet_pct
    print(
        f"  [2]  45.0° 定点阶跃定位: 稳态误差={ss_err_45:.3f}°, "
        f"超调量={overshoot_45:.2f}°, 稳态自锁率 (|PWM|<=14)={step45_quiet_pct:.1f}%"
    )

    # 场景 3: 120° 阶跃 (前 6000ms)
    al_2 = al_np[:6000, 2]
    pwm_2 = pwm_np[:6000, 2]
    ss_err_120 = float(np.mean(np.abs(al_2[-500:] - 120.0)))
    overshoot_120 = float(max(0.0, np.max(al_2) - 120.0))
    step120_quiet_pct = float(np.mean(np.abs(pwm_2[-1000:]) <= 14.0) * 100.0)
    metrics["step120_ss_err_deg"] = ss_err_120
    metrics["step120_overshoot_deg"] = overshoot_120
    metrics["step120_quiet_pwm_pct"] = step120_quiet_pct
    print(
        f"  [3] 120.0° 定点阶跃定位: 稳态误差={ss_err_120:.3f}°, "
        f"超调量={overshoot_120:.2f}°, 稳态自锁率 (|PWM|<=14)={step120_quiet_pct:.1f}%"
    )

    # 场景 4: 0.04N*m 冲击抗扰 (前 2500ms)
    th_3 = th_np[:2500, 3]
    metrics["disturb_peak_theta_deg"] = float(np.max(np.abs(th_3)))
    metrics["disturb_ss_theta_deg"] = float(np.mean(np.abs(th_3[-400:])))
    print(
        f"  [4] 0.04N*m 50ms 冲击抗扰: 最大偏角={metrics['disturb_peak_theta_deg']:.2f}°, "
        f"恢复后稳态|theta|={metrics['disturb_ss_theta_deg']:.3f}°"
    )

    # 场景 5: 实机零偏 (±0.35°) + 增益浮动 (±15%) + 非对称摩擦压力测试
    stress_th = float(np.mean(np.abs(th_np[3500:4000, 4:6])))
    stress_al = float(np.mean(np.abs(al_np[3500:4000, 4:6])))
    stress_s45 = float(np.mean(np.abs(al_np[4500:5000, 6:8] - 45.0)))
    stress_lk = float(np.mean(np.abs(pwm_np[3000:4000, 4:6]) <= 14.0) * 100.0)
    metrics["stress_ss_theta_deg"] = stress_th
    metrics["stress_ss_alpha_deg"] = stress_al
    metrics["stress_step45_err_deg"] = stress_s45
    metrics["stress_quiet_pwm_pct"] = stress_lk

    avg_lock = 0.5 * mode0_quiet_pct + 0.25 * step45_quiet_pct + 0.25 * step120_quiet_pct
    composite_score = (
        metrics["mode0_ss_theta_deg"]
        + 0.35 * metrics["mode0_ss_alpha_deg"]
        + 0.15 * ss_err_45
        + 0.10 * ss_err_120
        + 0.25 * metrics["disturb_ss_theta_deg"]
        + 0.25 * stress_th
        + 0.15 * stress_al
        + 0.10 * stress_s45
        - 0.012 * avg_lock
    )
    metrics["composite_score"] = float(composite_score)
    print(
        f"  [5] ±0.35°偏置/±15%增益摄动压测: M0稳态|theta|={stress_th:.3f}°, |alpha|={stress_al:.3f}°, "
        f"45°误差={stress_s45:.3f}°, 自锁率={stress_lk:.1f}% | 综合评分(越低越好)={composite_score:.3f}",
        flush=True,
    )

    return metrics


def evaluate_closed_loop_benchmarks(
    model: MLPControllerQ88,
    device: torch.device,
    label: str = "NN Q8.8",
) -> Dict[str, float]:
    return evaluate_policy_benchmarks(
        lambda x: model.forward_bit_exact_gpu(x),
        device,
        label=label,
        _mlp_model=model,
    )


def to_hex16(val: int) -> str:
    """将有符号整数转换为 4 位 16 进制补码字符串 (如 -1 -> ffff)"""
    v = int(val) & 0xFFFF
    return f"{v:04x}"


def to_hex32(val: int) -> str:
    """将有符号整数转换为 8 位 16 进制补码字符串"""
    v = int(val) & 0xFFFFFFFF
    return f"{v:08x}"


def export_fpga_hex_and_test_vectors(model: MLPControllerQ88, out_dir: str) -> None:
    """
    导出 FPGA BSRAM 初始化文件 (.hex) 及 ModelSim 逐位对齐验证向量 (nn_test_vectors.txt)
    注意: 仅提取主干控制网络 fc1, fc2, fc3，辅助未来动力学预测头被完全剥离，严格保持 100% 0-DSP RTL 兼容!
    """
    os.makedirs(out_dir, exist_ok=True)
    w1, b1 = model.fc1.get_integer_params()  # (32, 6), (32,)
    w2, b2 = model.fc2.get_integer_params()  # (32, 32), (32,)
    w3, b3 = model.fc3.get_integer_params()  # (1, 32), (1,)

    files_data = {
        "fc1_w.hex": w1.flatten(),
        "fc1_b.hex": b1.flatten(),
        "fc2_w.hex": w2.flatten(),
        "fc2_b.hex": b2.flatten(),
        "fc3_w.hex": w3.flatten(),
        "fc3_b.hex": b3.flatten(),
    }

    for fname, arr in files_data.items():
        fpath = os.path.join(out_dir, fname)
        with open(fpath, "w", encoding="ascii") as f:
            for v in arr:
                f.write(to_hex16(int(v)) + "\n")
        print(f"  Exported {fpath} ({len(arr)} words, range [{int(arr.min())}, {int(arr.max())}])")

    # 生成 64 组测试向量
    rng = np.random.default_rng(20261111)
    n_vec = 64
    theta_q16 = rng.integers(-25000, 25000, size=n_vec, dtype=np.int32)
    dtheta_q16 = rng.integers(-200000, 200000, size=n_vec, dtype=np.int32)
    alpha_err_q16 = rng.integers(-15000, 15000, size=n_vec, dtype=np.int32)
    dalpha_q16 = rng.integers(-120000, 120000, size=n_vec, dtype=np.int32)
    u_prev_q88 = rng.integers(-2560, 2560, size=n_vec, dtype=np.int32)

    theta_q16[0], dtheta_q16[0], alpha_err_q16[0], dalpha_q16[0], u_prev_q88[0] = 0, 0, 0, 0, 0
    theta_q16[1], dtheta_q16[1], alpha_err_q16[1], dalpha_q16[1], u_prev_q88[1] = 3200, 16384, -4000, 8192, 120
    theta_q16[2], dtheta_q16[2], alpha_err_q16[2], dalpha_q16[2], u_prev_q88[2] = -3200, -16384, 4000, -8192, -120
    theta_q16[3], dtheta_q16[3], alpha_err_q16[3], dalpha_q16[3], u_prev_q88[3] = 18000, 90000, 12000, -50000, 1500

    x0 = np.clip(theta_q16 >> 5, -32768, 32767)
    x1 = np.clip(dtheta_q16 >> 8, -32768, 32767)
    alpha_clamped = np.clip(alpha_err_q16, -8922, 8922)
    x2 = np.clip(alpha_clamped >> 4, -32768, 32767)
    x3 = np.clip(dalpha_q16 >> 6, -32768, 32767)
    x4 = np.clip(alpha_err_q16 >> 2, -1024, 1024)
    x5 = np.clip(u_prev_q88, -2560, 2560)

    x_mat = np.stack([x0, x1, x2, x3, x4, x5], axis=-1)
    u_out = model.forward_bit_exact_numpy(x_mat)
    pwm_out = np.clip((u_out.astype(np.int64) * 25) >> 6, -1000, 1000).astype(np.int32)

    vec_path = os.path.join(out_dir, "nn_test_vectors.txt")
    with open(vec_path, "w", encoding="ascii") as f:
        for i in range(n_vec):
            line = " ".join([
                to_hex32(theta_q16[i]),
                to_hex32(dtheta_q16[i]),
                to_hex32(alpha_err_q16[i]),
                to_hex32(dalpha_q16[i]),
                to_hex16(u_prev_q88[i]),
                to_hex16(x0[i]),
                to_hex16(x1[i]),
                to_hex16(x2[i]),
                to_hex16(x3[i]),
                to_hex16(x4[i]),
                to_hex16(x5[i]),
                to_hex16(u_out[i]),
                to_hex16(pwm_out[i]),
            ])
            f.write(line + "\n")
    print(f"  Exported {vec_path} ({n_vec} bit-exact test vectors)")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="J280 6-32-32-1 Q8.8 NN Controller Training & Evaluation")
    parser.add_argument("--skip-hex", action="store_true", help="Do not write .hex or nn_test_vectors.txt")
    parser.add_argument("--ckpt-out", type=str, default=None, help="Optional checkpoint output path")
    parser.add_argument("--eval-only", type=str, default=None, help="Load checkpoint and run evaluation only")
    parser.add_argument("--stage1-epochs", type=int, default=1500)
    parser.add_argument("--stage2-iters", type=int, default=60)
    parser.add_argument("--stage2-eval", type=int, default=15)
    parser.add_argument("--stage2-batch", type=int, default=512)
    parser.add_argument("--stage2-lr", type=float, default=2.8e-4)
    parser.add_argument("--stage3-iters", type=int, default=30)
    parser.add_argument("--stage3-eval", type=int, default=10)
    parser.add_argument("--stage3-batch", type=int, default=512)
    parser.add_argument("--stage3-lr", type=float, default=8.5e-5)
    args = parser.parse_args(argv)

    start_t = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Step 0: 先行验证专家策略在闭环与最坏硬件摄动下的基准得分
    evaluate_policy_benchmarks(nonlinear_expert_policy_q88, device, label="Step 0 Expert Baseline")

    model = MLPControllerQ88().to(device)
    if args.eval_only:
        obj = torch.load(args.eval_only, map_location=device, weights_only=True)
        sd = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
        model.load_state_dict(sd)
        evaluate_closed_loop_benchmarks(model, device, label=f"Eval ({os.path.basename(args.eval_only)})")
        return

    # Stage 1: 辅助未来预测世界模型 + 分区加权闭环行为克隆
    train_stage1_bc(model, device, epochs=args.stage1_epochs)
    m_s1 = evaluate_closed_loop_benchmarks(model, device, label="Stage1")
    best_tracker = {
        "score": m_s1["composite_score"],
        "state": copy.deepcopy(model.state_dict()),
        "metrics": m_s1,
        "tag": "Stage1",
    }

    # Stage 2: NMP一致 CoP 平坦坐标 + 有界 Sigmoid 自锁分段 BPTT
    train_stage2_bptt(
        model,
        device,
        iterations=args.stage2_iters,
        eval_interval=args.stage2_eval,
        best_tracker=best_tracker,
        batch_size=args.stage2_batch,
        lr=args.stage2_lr,
    )
    model.load_state_dict(copy.deepcopy(best_tracker["state"]))

    # Stage 3: 从 Stage 2 最优权重出发进行 ±0.35° 残余零漂与非对称摩擦鲁棒微调
    train_stage3_robustness(
        model,
        device,
        iterations=args.stage3_iters,
        eval_interval=args.stage3_eval,
        best_tracker=best_tracker,
        batch_size=args.stage3_batch,
        lr=args.stage3_lr,
    )
    model.load_state_dict(copy.deepcopy(best_tracker["state"]))

    print(f"\n>>> 最优闭环择优胜出模型: [{best_tracker['tag']}] (综合评分={best_tracker['score']:.3f}) <<<")
    metrics = evaluate_closed_loop_benchmarks(model, device, label=f"FINAL BEST ({best_tracker['tag']})")

    if not args.skip_hex:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        target_dirs = [
            os.path.join(repo_root, "furuta_lqr_ctrl", "src"),
            os.path.join(repo_root, "furuta_lqr_ctrl", "sim_modelsim"),
            os.path.join(repo_root, "furuta_lqr_ctrl"),
        ]
        for d in target_dirs:
            export_fpga_hex_and_test_vectors(model, d)

    ckpt_path = args.ckpt_out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlp_ctrl_q88.pt")
    torch.save(
        {"model_state_dict": model.state_dict(), "metrics": metrics, "selected_stage": best_tracker["tag"]},
        ckpt_path,
    )
    total_elapsed = time.time() - start_t
    print(f"\nSaved PyTorch checkpoint and metrics to {ckpt_path} (Total elapsed: {total_elapsed:.1f}s)")


if __name__ == "__main__":
    main()
