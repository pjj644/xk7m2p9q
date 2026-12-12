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

        # 动作条件多视界未来预测头 (15ms 滤波恢复 + 40ms 刹停预判; 仅训练期挂载，导出 .hex 时切除)
        # 输入: 32维 h2_norm + 1维 u_k + 1维 u_{k-1} = 34维; 输出: [ds_15ms(4), ds_40ms(4)] = 8维
        self.aux_dynamics_head = nn.Sequential(
            nn.Linear(34, 24),
            nn.SiLU(),
            nn.Linear(24, 8),
        )

    def _init_lqr_decompose_seed(self) -> None:
        """
        使用正负双通道 ReLU 恒等分解将前 2 个神经元初始化为稳定闭环线性控制律，
        其余 30 个神经元在 fc3 中清零，保证初始状态 100% 纯净继承稳定基础增益。
        """
        with torch.no_grad():
            w_lin = torch.tensor([4.6875, 1.4167, 0.15, 1.58, 0.12, 0.00], dtype=torch.float32)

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

    def predict_future_delta(
        self,
        h2_q88: torch.Tensor,
        u_q88: Optional[torch.Tensor] = None,
        u_prev_q88: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        防呆要点 1: h2_q88 为 [0, 32767] Q8.8 整数标度，除以 256.0 归一化至 O(1) 浮点，
        并条件拼接当前/上一拍归一化控制量，隔离策略偏移并预测 15ms+40ms 物理增量。
        """
        h2_norm = h2_q88 / 256.0
        if u_q88 is None:
            u_norm = torch.zeros((*h2_q88.shape[:-1], 1), device=h2_q88.device, dtype=h2_q88.dtype)
        else:
            u_norm = (u_q88 / 2560.0).unsqueeze(-1)
        if u_prev_q88 is None:
            up_norm = torch.zeros_like(u_norm)
        else:
            up_norm = (u_prev_q88 / 2560.0).unsqueeze(-1)
        feat = torch.cat([h2_norm, u_norm, up_norm], dim=-1)
        return self.aux_dynamics_head(feat)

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
    多视界预测目标量纲均衡加权:
    true_delta: [B, 8] 对应 [ds_15ms(4), ds_40ms(4)]
    """
    scale = torch.tensor([10.0, 1.0, 20.0, 1.0, 10.0, 1.0, 20.0, 1.0], device=pred_delta.device)
    diff = (pred_delta - true_delta) * scale
    return torch.mean(diff ** 2)


def nonlinear_expert_policy_q88(x_q88: torch.Tensor) -> torch.Tensor:
    """高相位裕度破摩 + 靶心静摩擦自锁专家策略 (适配实机 COM4 0.12 IIR + 4-Tap + ADC 抖动裕度):
    - 内环 42 V/rad + 0.06V tanh + 2.8 V/(rad/s) + 120*th^3 强相位裕度律，避免 ADC 切换噪声触发 50Hz 极限环;
    - 外环以 2.00 V/(rad/s) 平稳收拢至靶心漏斗 (±1.26°, |dalpha|<0.16)，随即以 94% 衰减沉入 [-14, +14] PWM 静音死区。
    """
    if _USE_TRITON and x_q88.is_cuda and x_q88.dtype == torch.float32 and not x_q88.requires_grad:
        return triton_nonlinear_expert_policy_q88(x_q88)

    theta_dz_rad = x_q88[..., 0] / 2048.0
    dtheta_rad_s = x_q88[..., 1] / 256.0
    e_alpha_coarse_rad = x_q88[..., 2] / 1064.96
    dalpha_rad_s = x_q88[..., 3] / 266.24
    e_alpha_fine_rad = x_q88[..., 4] / 4259.84
    u_prev_volt = x_q88[..., 5] / 213.333

    # 1. 内环高相位裕度稳态律 (+ 零角抗噪衰减 + 微颤死区)
    in_th_dz = torch.exp(-((theta_dz_rad / 0.0028) ** 2))
    dth_quiet = torch.sign(dtheta_rad_s) * F.relu(torch.abs(dtheta_rad_s) - 0.052)
    dth_eff = in_th_dz * (0.75 * dth_quiet) + (1.0 - in_th_dz) * dtheta_rad_s

    v_pole = (
        45.0 * theta_dz_rad
        + 0.05 * torch.tanh(theta_dz_rad / 0.0018)
        + 1.70 * dth_eff
        + 100.0 * (theta_dz_rad ** 3)
    )

    # 2. 外环阻尼对齐 LQR 与低频防摇摆位置回复刚度 (Phase 2 Notch + Flex 安全减速箱标定)
    arm_scale = 0.75
    th_2ea = torch.tanh(2.0 * e_alpha_coarse_rad)
    v_des = -0.85 * arm_scale * th_2ea
    creep_gate = 1.0 - torch.exp(-((F.relu(torch.abs(e_alpha_fine_rad) - 0.015) / 0.012) ** 2))
    v_creep = 0.40 * arm_scale * torch.tanh(e_alpha_fine_rad / 0.005) * creep_gate
    v_arm = 1.98 * (dalpha_rad_s - v_des) + 0.32 * th_2ea + v_creep

    pole_safe_gate = torch.exp(-16.0 * (theta_dz_rad ** 2))
    v_active = v_pole + pole_safe_gate * v_arm

    # 3. 净力矩平衡态静音自锁漏斗: 在偏置平衡点与 0° 原点均可在低速准静态下压入 [-14, +14]
    eq_lock_gate = (
        torch.exp(-((v_active / 0.28) ** 2))
        * torch.exp(-((dtheta_rad_s / 0.26) ** 2))
        * torch.exp(-((dalpha_rad_s / 0.16) ** 2))
    )
    v_damped = v_active * (1.0 - 0.80 * eq_lock_gate)

    # 4. 零 u_prev 噪声回授混合，彻底切断 13Hz 高频抖振自激通道
    return torch.clamp(v_damped * (2560.0 / 12.0), -2560.0, 2560.0)


def _apply_geared_hw_domain_rand(env: FurutaTorchEnv) -> None:
    """前半批保留低阻尼低噪标称域(保5-Bench)，后半批切换至实机 J280 1:20 减速箱高阻尼/中静摩/真噪声域。"""
    half = env.batch_size // 2
    if half >= env.batch_size:
        return
    dev = env.device
    n2 = env.batch_size - half
    adc_step = (2.0 * math.pi) / 1024.0
    env.theta_noise_std[:half] = torch.empty(half, device=dev).uniform_(0.0, 0.45) * adc_step
    env.b1[half:] = env.b1_nom * torch.empty(n2, device=dev).uniform_(12.0, 22.0)
    env.motor_gain_scale[half:] = torch.empty(n2, device=dev).uniform_(0.95, 1.35)
    tc2 = env.tau_c_nom * torch.empty(n2, device=dev).uniform_(3.5, 9.0)
    env.tau_c_pos[half:] = tc2 * torch.empty(n2, device=dev).uniform_(0.88, 1.12)
    env.tau_c_neg[half:] = tc2 * torch.empty(n2, device=dev).uniform_(0.88, 1.12)
    vd2 = torch.empty(n2, device=dev).uniform_(0.22, 0.45)
    env.v_dead_pos[half:] = vd2 * torch.empty(n2, device=dev).uniform_(0.88, 1.12)
    env.v_dead_neg[half:] = vd2 * torch.empty(n2, device=dev).uniform_(0.88, 1.12)
    env.theta_noise_std[half:] = torch.empty(n2, device=dev).uniform_(0.90, 1.85) * adc_step


def collect_closed_loop_rollout_buffer(
    device: torch.device,
    batch_size: int = 128,
    rollout_steps: int = 360,
    horizon: int = 40,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    在真实量化 + FIR/IIR滤波 + 减速箱摩擦环境中运行专家策略，收集闭环时序轨迹与精确 40ms 未来状态增量标签。
    采用干净进站轨迹为主 + 轻量离流形探索噪声，保证死区边缘微脉冲样本不被大噪声淹没。
    """
    env = FurutaTorchEnv(
        batch_size=batch_size,
        device=str(device),
        domain_rand=True,
        max_zero_bias_rad=0.016,
        adc_noise_lsb=1.05,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        deadzone_rad=0.0,
        ode_method="heun",
        b1_scale_range=(0.7, 4.2),
        tau_c_scale_range=(0.65, 16.0),
        v_dead_range=(0.06, 0.56),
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
            ds15_t = states_t[15 : 15 + valid_T] - states_t[:valid_T]
            ds40_t = states_t[horizon:] - states_t[:valid_T]
            ds_t = torch.cat([ds15_t, ds40_t], dim=-1)
            all_x.append(xs_t[:valid_T].reshape(-1, 6))
            all_y.append(ys_t[:valid_T].reshape(-1))
            all_ds.append(ds_t.reshape(-1, 8))

        # 额外采集一组含实机 J280 减速箱阻尼与动态 ADC 噪声的闭环轨迹 (修正阶段一仅见无噪标称分布问题)
        obs = env.reset(docking_ratio=0.75)
        _apply_geared_hw_domain_rand(env)
        env.theta_noise_std[:] = torch.empty(batch_size, device=device).uniform_(0.80, 1.60) * ((2.0 * math.pi) / 1024.0)
        if getattr(env, "_use_triton_fast", False) and hasattr(env, "rollout_expert"):
            ro_hw = env.rollout_expert(
                steps=rollout_steps,
                noise=None,
                record_deg_pwm=False,
                record_states_xs_ys=True,
                expert_fn=nonlinear_expert_policy_q88,
            )
            states_hw = ro_hw["states"]
            xs_hw_t = ro_hw["xs"]
            ys_hw_t = ro_hw["ys"]
        else:
            xs_hw, ys_hw, st_hw = [], [], []
            for _ in range(rollout_steps):
                x_k = obs["x_q88"]
                y_exp = nonlinear_expert_policy_q88(x_k)
                st_hw.append(env.state.clone())
                xs_hw.append(x_k.clone())
                ys_hw.append(y_exp.clone())
                obs, _ = env.step(y_exp)
            states_hw = torch.stack(st_hw, dim=0)
            xs_hw_t = torch.stack(xs_hw, dim=0)
            ys_hw_t = torch.stack(ys_hw, dim=0)
        ds_hw = torch.cat([states_hw[15 : 15 + valid_T] - states_hw[:valid_T], states_hw[horizon:] - states_hw[:valid_T]], dim=-1)
        all_x.append(xs_hw_t[:valid_T].reshape(-1, 6))
        all_y.append(ys_hw_t[:valid_T].reshape(-1))
        all_ds.append(ds_hw.reshape(-1, 8))
    return torch.cat(all_x, dim=0), torch.cat(all_y, dim=0), torch.cat(all_ds, dim=0)


def sample_expert_dataset(
    n_samples: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    生成全域覆盖样本 + 专家控制量 + 物理一致 40ms 状态增量估计 (强化死区进站细粒度采样)
    """
    n_micro = int(n_samples * 0.25)
    n_dock = int(n_samples * 0.30)
    n_mid = int(n_samples * 0.25)
    n_wide = n_samples - n_micro - n_dock - n_mid

    th0 = torch.empty(n_micro, device=device).uniform_(-0.006, 0.006)
    dth0 = torch.empty(n_micro, device=device).uniform_(-0.25, 0.25)
    ea0 = torch.empty(n_micro, device=device).uniform_(-0.03, 0.03)
    da0 = torch.empty(n_micro, device=device).uniform_(-0.20, 0.20)

    th1 = torch.empty(n_dock, device=device).uniform_(-0.028, 0.028)
    dth1 = torch.empty(n_dock, device=device).uniform_(-0.35, 0.35)
    ea1 = torch.empty(n_dock, device=device).uniform_(-0.08, 0.08)
    da1 = torch.empty(n_dock, device=device).uniform_(-0.30, 0.30)

    th2 = torch.empty(n_mid, device=device).uniform_(-0.10, 0.10)
    dth2 = torch.empty(n_mid, device=device).uniform_(-1.0, 1.0)
    ea2 = torch.empty(n_mid, device=device).uniform_(-1.8, 1.8)
    da2 = torch.empty(n_mid, device=device).uniform_(-1.5, 1.5)

    th3 = torch.empty(n_wide, device=device).uniform_(-0.30, 0.30)
    dth3 = torch.empty(n_wide, device=device).uniform_(-3.0, 3.0)
    ea3 = torch.empty(n_wide, device=device).uniform_(-2.5, 2.5)
    da3 = torch.empty(n_wide, device=device).uniform_(-3.0, 3.0)

    th = torch.cat([th0, th1, th2, th3])
    dth = torch.cat([dth0, dth1, dth2, dth3])
    ea = torch.cat([ea0, ea1, ea2, ea3])
    da = torch.cat([da0, da1, da2, da3])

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
    # 彻底打断 u_prev 与 u_t 的共线性，强制 MLP 将 fc1[:,5] 收敛到 0，切断 13Hz 抖振正反馈
    u_indep = torch.empty_like(u_base).uniform_(-2560.0, 2560.0)
    u_indep[: n_micro + n_dock] = torch.empty(n_micro + n_dock, device=device).uniform_(-400.0, 400.0)
    u_jit = u_base + torch.empty_like(u_base).uniform_(-400.0, 400.0)
    mix_mask = torch.rand_like(u_base) < 0.75
    u_prev_q88 = torch.clamp(torch.where(mix_mask, u_indep, u_jit), -2560.0, 2560.0)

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
    delta_alpha_40 = da * 0.040
    delta_dalpha_40 = (-1.8 * da + 21.1 * v_cmd) * 0.040
    delta_theta_40 = dth * 0.040
    delta_dtheta_40 = (219.5 * torch.sin(th) - 36.1 * v_cmd) * 0.040
    scale_15 = 15.0 / 40.0
    true_delta = torch.stack([
        delta_alpha_40 * scale_15, delta_dalpha_40 * scale_15, delta_theta_40 * scale_15, delta_dtheta_40 * scale_15,
        delta_alpha_40, delta_dalpha_40, delta_theta_40, delta_dtheta_40,
    ], dim=-1)

    return x_q88, y_q88, true_delta


def train_stage1_bc(model: MLPControllerQ88, device: torch.device, epochs: int = 2800) -> None:
    print("=== [Stage 1] 辅助未来预测世界模型 + 分区加权闭环回放行为克隆 (Multi-Task World Model BC) ===")
    buf_x, buf_y, buf_ds = collect_closed_loop_rollout_buffer(device)
    n_buf = buf_x.shape[0]
    print(f"  Collected {n_buf} closed-loop rollout transitions (with 15ms+40ms future deltas)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    x_zero = torch.zeros((1, 6), device=device)

    for ep in range(1, epochs + 1):
        idx = torch.randint(0, n_buf, (2048,), device=device)
        x_buf = buf_x[idx].clone()
        # 对闭环轨迹的 75% 样本随机扰动 u_prev (因无抖振专家不依赖 u_prev)，彻底消除虚假因果捷径
        up_rand_mask = torch.rand(2048, device=device) < 0.75
        up_scale = torch.where(torch.abs(x_buf[:, 0]) < 24.0, 400.0, 2560.0)
        up_noise = torch.empty(2048, device=device).uniform_(-1.0, 1.0) * up_scale
        x_buf[:, 5] = torch.where(up_rand_mask, up_noise, x_buf[:, 5])

        x_syn, y_syn, ds_syn = sample_expert_dataset(2048, device)
        x_q88 = torch.cat([x_buf, x_syn], dim=0)
        y_q88 = torch.cat([buf_y[idx], y_syn], dim=0)
        true_delta = torch.cat([buf_ds[idx], ds_syn], dim=0)

        pred_q88, h2 = model.forward_with_features(x_q88)
        pred_delta = model.predict_future_delta(h2, y_q88, x_q88[:, 5])

        # 对微幅靶心自锁带 (|th|<0.45°, |u|<43 PWM) 与进站区给予高权重，避免大角度饱和误差掩盖自锁漏斗精度
        in_core = torch.abs(x_q88[:, 0]) < 24.0
        in_lock = (torch.abs(x_q88[:, 0]) < 16.0) & (torch.abs(y_q88) < 110.0)
        sample_w = torch.ones_like(y_q88)
        sample_w[:2048] = 2.0
        sample_w = sample_w * torch.where(in_lock, 10.0, torch.where(in_core, 3.0, 1.0))
        loss_bc = torch.mean(sample_w * (((pred_q88 - y_q88) / 256.0) ** 2))
        loss_lock_l1 = 0.25 * torch.mean(in_lock.float() * torch.abs(pred_q88 - y_q88) / 25.6)
        loss_aux = compute_aux_predict_loss(pred_delta, true_delta)

        u_zero = model(x_zero)
        pred_neg_q88, _ = model.forward_with_features(-x_q88)
        sym_loss = torch.mean(((pred_q88 + pred_neg_q88) / 256.0) ** 2)
        uprev_reg = 0.25 * torch.mean(model.fc1.weight[:, 5] ** 2)
        w_aux = 0.005 + 0.5 * (0.06 - 0.005) * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs - 1)))

        loss = loss_bc + loss_lock_l1 + w_aux * loss_aux + 2.0 * torch.mean((u_zero / 256.0) ** 2) + 0.06 * sym_loss + uprev_reg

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
    v_des_flat = -0.64 * torch.tanh(1.8 * z1)

    loss_manifold = (
        6.5 * (theta ** 2)
        + 2.4 * ((z2 - v_des_flat.detach()) ** 2)
        + 1.5 * (z1 ** 2)
        + 220.0 * (F.relu(torch.abs(theta) - 0.14) ** 2)
    )

    u_exp_pwm = u_exp * (1000.0 / 2560.0)
    arm_gate = torch.exp(-((e_alpha / 0.14) ** 2) - ((dalpha / 0.14) ** 2))
    pole_lock_gate = torch.exp(-((theta / 0.024) ** 2) - ((dtheta / 0.24) ** 2))
    net_torque_gate = torch.exp(-((u_exp_pwm / 24.0) ** 2))
    dock_gate_4d = (arm_gate * pole_lock_gate * net_torque_gate).detach()

    u_pwm_est = u_q88 * (1000.0 / 2560.0)
    abs_u_smooth = torch.sqrt(u_pwm_est ** 2 + 0.5)
    prob_violate = torch.sigmoid((abs_u_smooth - 12.0) / 1.2)
    excess_pwm = F.relu(abs_u_smooth - 12.0) * 0.1
    loss_lock = dock_gate_4d * lock_w * (prob_violate + 0.35 * (excess_pwm ** 2))

    w_dag_eff = w_dagger * (1.0 - 0.72 * dock_gate_4d)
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


def _inject_stage_step_targets(env: FurutaTorchEnv, frac: float = 0.25) -> Dict[str, torch.Tensor]:
    """为部分批样本注入 ±45°/±90° 阶跃目标指令，防止 BPTT 微调阶段退化外环定位刚度。"""
    n_step = max(1, int(env.batch_size * frac))
    choices = torch.tensor([-1.57, -0.7854, 0.7854, 1.57], device=env.device)
    tgt = env.target_alpha.clone()
    tgt[:n_step] = choices[torch.randint(0, 4, (n_step,), device=env.device)]
    env.target_alpha = tgt
    return env.update_target(tgt)


def train_stage2_bptt(
    model: MLPControllerQ88,
    device: torch.device,
    iterations: int = 45,
    eval_interval: int = 15,
    best_tracker: Optional[Dict] = None,
    batch_size: int = 512,
    lr: float = 9.0e-5,
) -> None:
    print(f"\n=== [Stage 2] 600ms 减速箱摩擦课程分段 BPTT + u_prev 锚定 (5x120ms Truncated BPTT, B={batch_size}, lr={lr:.1e}) ===")
    env = FurutaTorchEnv(
        batch_size=batch_size,
        device=str(device),
        domain_rand=True,
        max_zero_bias_rad=0.015,
        adc_noise_lsb=1.40,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        deadzone_rad=0.0,
        ode_method="heun",
        b1_scale_range=(0.7, 4.2),
        tau_c_scale_range=(0.65, 16.0),
        v_dead_range=(0.06, 0.56),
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
        _apply_geared_hw_domain_rand(env)
        obs = _inject_stage_step_targets(env, frac=0.25)
        x_q88 = obs["x_q88"]

        w_dagger = 2.40 + 0.5 * (3.20 - 2.40) * (1.0 + math.cos(math.pi * (it - 1) / max(1, iterations - 1)))
        w_pred = 0.02 + 0.5 * (0.12 - 0.02) * (1.0 + math.cos(math.pi * (it - 1) / max(1, iterations - 1)))

        iter_loss_val = 0.0

        for seg in range(n_segments):
            seg_loss = torch.zeros((), device=device)
            h2_seq: List[torch.Tensor] = []
            u_seq: List[torch.Tensor] = []
            up_seq: List[torch.Tensor] = []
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
                u_seq.append(u_q88.detach())
                up_seq.append(u_prev.detach())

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
                    lock_w=0.35,
                    smooth_w=0.022,
                    step_scale=inv_seg_len,
                )
                seg_loss = seg_loss + step_loss
                x_q88 = x_next

            # 联合训练动作条件双视界 (15ms + 40ms) 动力学未来预测头 (余弦退火 w_pred: 0.12 -> 0.02)
            n_pred = seg_len - pred_horizon
            h2_batch = torch.cat(h2_seq[:n_pred], dim=0)
            u_batch = torch.cat(u_seq[:n_pred], dim=0)
            up_batch = torch.cat(up_seq[:n_pred], dim=0)
            ds_true = torch.cat(
                [
                    torch.cat([state_seq[t + 15] - state_seq[t], state_seq[t + pred_horizon] - state_seq[t]], dim=-1)
                    for t in range(n_pred)
                ],
                dim=0,
            ).detach()
            pred_delta = model.predict_future_delta(h2_batch, u_batch, up_batch)
            u_prev_col_anchor = 2.5 * torch.mean(model.fc1.weight[:, 5] ** 2)
            seg_loss = (
                seg_loss
                + w_pred * compute_aux_predict_loss(pred_delta, ds_true)
                + _compute_anchor_reg(model, x_seq, device, stride=6, x_zero=x_zero)
                + u_prev_col_anchor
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
                _update_best_tracker(model, device, f"Stage2 It{it}", best_tracker)


def train_stage3_robustness(
    model: MLPControllerQ88,
    device: torch.device,
    iterations: int = 30,
    eval_interval: int = 10,
    best_tracker: Optional[Dict] = None,
    batch_size: int = 512,
    lr: float = 4.5e-5,
) -> None:
    print(f"\n=== [Stage 3] 实机零漂/高静摩擦减速箱非对称鲁棒精调 + u_prev 锚定 (B={batch_size}, lr={lr:.1e}) ===")
    env = FurutaTorchEnv(
        batch_size=batch_size,
        device=str(device),
        domain_rand=True,
        max_zero_bias_rad=0.016,
        adc_noise_lsb=1.65,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        deadzone_rad=0.0,
        ode_method="heun",
        b1_scale_range=(0.7, 4.5),
        tau_c_scale_range=(0.65, 18.0),
        v_dead_range=(0.06, 0.58),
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
        _apply_geared_hw_domain_rand(env)
        obs = _inject_stage_step_targets(env, frac=0.25)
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
                    w_dagger=2.40,
                    lock_w=0.35,
                    smooth_w=0.022,
                    step_scale=inv_seg_len,
                )
                seg_loss = seg_loss + step_loss
                x_q88 = x_next

            u_prev_col_anchor = 2.5 * torch.mean(model.fc1.weight[:, 5] ** 2)
            seg_loss = seg_loss + _compute_anchor_reg(model, x_seq, device, stride=6, x_zero=x_zero) + u_prev_col_anchor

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
                _update_best_tracker(model, device, f"Stage3 It{it}", best_tracker)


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

    # 为轨迹 4..7 注入固定确定的实机校准摄动角点 (覆盖慢速高死区至高速低死区 + ±0.57° 零偏)
    env.theta_zero_bias[4:] = torch.tensor([0.010, -0.010, 0.006, -0.006], device=device)
    env.motor_gain_scale[4:] = torch.tensor([0.72, 1.38, 0.85, 1.25], device=device)
    env.tau_c_pos[4:] = env.tau_c_nom * torch.tensor([1.35, 0.70, 1.15, 0.85], device=device)
    env.tau_c_neg[4:] = env.tau_c_nom * torch.tensor([0.80, 1.25, 0.85, 1.20], device=device)
    env.v_dead_pos[4:] = torch.tensor([0.30, 0.08, 0.24, 0.10], device=device)
    env.v_dead_neg[4:] = torch.tensor([0.10, 0.28, 0.10, 0.24], device=device)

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


def evaluate_com8_twin_benchmark(
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    label: str = "NN Q8.8",
) -> Dict[str, float]:
    """8 角点 COM8 J280 1:20 减速箱 + 16~19 Hz 柔性摆杆模态实机数字孪生评测 (0° 保持 & +45° 斜坡阶跃)。"""
    corners = [
        # (gain_scale, b1, tau_c, v_dead, f_res_hz, zeta, noise_lsb)
        (1.05, 0.044, 0.008, 0.25, 16.0, 0.16, 1.0),
        (1.15, 0.044, 0.010, 0.28, 18.0, 0.15, 1.1),
        (1.25, 0.044, 0.010, 0.28, 18.0, 0.15, 1.1),
        (1.30, 0.048, 0.010, 0.30, 19.0, 0.15, 1.2),
    ]
    cfgs = corners + corners
    B = len(cfgs)
    targets_goal = torch.tensor([0.0] * 4 + [math.radians(45.0)] * 4, device=device, dtype=torch.float32)

    env_hw = FurutaTorchEnv(
        batch_size=B,
        device=str(device),
        domain_rand=False,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        adc_noise_lsb=0.0,
        ode_method="heun",
        use_nn_notch=True,
    )
    init_hw = torch.zeros((B, 4), device=device, dtype=torch.float32)
    init_hw[:, 2] = 0.015
    obs_hw = env_hw.reset(init_state=init_hw, target_alpha=torch.zeros(B, device=device))
    env_hw.motor_gain_scale = torch.tensor([c[0] for c in cfgs], device=device, dtype=torch.float32)
    env_hw.b1 = torch.tensor([c[1] for c in cfgs], device=device, dtype=torch.float32)
    tc_t = torch.tensor([c[2] for c in cfgs], device=device, dtype=torch.float32)
    vd_t = torch.tensor([c[3] for c in cfgs], device=device, dtype=torch.float32)
    env_hw.tau_c_pos = tc_t
    env_hw.tau_c_neg = tc_t
    env_hw.v_dead_pos = vd_t
    env_hw.v_dead_neg = vd_t

    w_res_t = torch.tensor([2.0 * math.pi * c[4] for c in cfgs], device=device, dtype=torch.float32)
    zeta_t = torch.tensor([c[5] for c in cfgs], device=device, dtype=torch.float32)
    noise_t = torch.tensor([c[6] for c in cfgs], device=device, dtype=torch.float32)

    gen_hw = torch.Generator(device=device)
    gen_hw.manual_seed(20261115)
    adc_step = (2.0 * math.pi) / 1024.0
    hw_steps = 4500
    noise_hw = torch.randn((hw_steps, B), device=device, generator=gen_hw) * (noise_t * adc_step).unsqueeze(0)
    noise_hw[2000, 0] += 6.0 * adc_step  # +6 (10b) LSB 单帧干扰毛刺

    th_s = env_hw.state[:, 2].clone()
    dth_s = torch.zeros(B, device=device, dtype=torch.float32)
    tgt_curr = torch.zeros(B, device=device, dtype=torch.float32)
    slew_rad = 6.0 / 17039.36
    dt_sub = 0.001 / 4.0
    base_bias = torch.full((B,), 0.005, device=device, dtype=torch.float32)

    th_hw = torch.empty((hw_steps, B), device=device)
    al_hw = torch.empty((hw_steps, B), device=device)
    pwm_hw = torch.empty((hw_steps, B), device=device)
    with torch.no_grad():
        for k in range(hw_steps):
            if k >= 1000:
                diff = targets_goal - tgt_curr
                tgt_curr = tgt_curr + torch.clamp(diff, -slew_rad, slew_rad)
                obs_hw = env_hw.update_target(tgt_curr)
            th_p = env_hw.state[:, 2]
            for _ in range(4):
                dd = (w_res_t * w_res_t) * (th_p - th_s) - 2.0 * zeta_t * w_res_t * dth_s
                dth_s = dth_s + dd * dt_sub
                th_s = th_s + dth_s * dt_sub
            bias_k = (th_s - th_p) + base_bias + noise_hw[k]
            u_hw = policy_fn(obs_hw["x_q88"])
            obs_hw, pw_hw = env_hw.step(u_hw, theta_bias_override=bias_k)
            th_hw[k] = env_hw.state[:, 2] * (180.0 / math.pi)
            al_hw[k] = (env_hw.state[:, 0] - tgt_curr) * (180.0 / math.pi)
            pwm_hw[k] = pw_hw

    th_win = th_hw[2200:, :].cpu().numpy()
    err_win = al_hw[2200:, :].cpu().numpy()
    pw_win = pwm_hw[2200:, :].cpu().numpy()
    pwm_post = np.where(
        np.abs(pw_win) <= 14.0,
        pw_win,
        np.where(
            np.abs(pw_win) > 30.0,
            pw_win + np.sign(pw_win) * 30.0,
            np.sign(pw_win) * (14.0 + (np.abs(pw_win) - 14.0) * 2.875),
        ),
    )

    freqs = np.fft.rfftfreq(pwm_post.shape[0], d=0.001)
    ps = np.abs(np.fft.rfft(pwm_post - pwm_post.mean(axis=0), axis=0)) * (2.0 / pwm_post.shape[0])
    hi_m = (freqs >= 8.0) & (freqs <= 25.0)
    com8_hi_amp = float(np.max(ps[hi_m]))
    com8_fell = int(np.sum(np.max(np.abs(th_win), axis=0) > 25.0))

    com8_th_std = float(np.mean(np.std(th_win[:, :4], axis=0)))
    com8_al_std = float(np.mean(np.std(err_win[:, :4], axis=0)))
    com8_pwm_std = float(np.mean(np.std(pwm_post[:, :4], axis=0)))
    com8_quiet0 = float(np.mean(np.abs(pw_win[:, :4]) <= 14.0) * 100.0)
    com8_quiet45 = float(np.mean(np.abs(pw_win[:, 4:]) <= 14.0) * 100.0)
    com8_err45 = float(np.mean(np.abs(err_win[:, 4:])))
    com8_spk_pk = float(np.max(np.abs(th_hw[2000:2600, 0].cpu().numpy())))
    com8_avg_quiet = 0.5 * com8_quiet0 + 0.5 * com8_quiet45
    com8_score = (
        0.80 * com8_th_std
        + 0.15 * com8_al_std
        + 0.006 * com8_pwm_std
        + 0.020 * com8_hi_amp
        + 0.20 * com8_err45
        - 0.030 * com8_avg_quiet
    )
    print(
        f"  [{label} COM8柔性孪生] fell={com8_fell}/8, hi8-25Hz={com8_hi_amp:.1f}, TH_std={com8_th_std:.2f}°, "
        f"PWM_std={com8_pwm_std:.1f}, err45={com8_err45:.2f}°, 自锁0°/45°={com8_quiet0:.1f}%/{com8_quiet45:.1f}%, "
        f"毛刺={com8_spk_pk:.2f}° | com8_score={com8_score:.3f}",
        flush=True,
    )
    return {
        "com8_fell": float(com8_fell),
        "com8_hi_amp": com8_hi_amp,
        "com8_th_std_deg": com8_th_std,
        "com8_al_std_deg": com8_al_std,
        "com8_pwm_std": com8_pwm_std,
        "com8_err45_deg": com8_err45,
        "com8_quiet0_pct": com8_quiet0,
        "com8_quiet45_pct": com8_quiet45,
        "com8_spk_peak_deg": com8_spk_pk,
        "com8_score": float(com8_score),
    }


def _compute_selection_score(m_5b: Dict[str, float], m_com8: Dict[str, float]) -> float:
    b5 = float(m_5b["composite_score"])
    fell_pen = 50.0 * float(m_com8["com8_fell"]) + 0.05 * max(0.0, float(m_com8["com8_hi_amp"]) - 35.0)
    return 0.45 * b5 + 10.0 * max(0.0, b5 - 3.00) + 0.85 * float(m_com8["com8_score"]) + fell_pen


def _update_best_tracker(model: MLPControllerQ88, device: torch.device, label: str, best_tracker: Dict) -> None:
    m = evaluate_closed_loop_benchmarks(model, device, label=label)
    m_c8 = evaluate_com8_twin_benchmark(lambda x: model.forward_bit_exact_gpu(x), device, label=label)
    sel = _compute_selection_score(m, m_c8)
    print(f"  >>> [{label}] 综合择优分 (5-Bench + COM8-Twin) = {sel:.3f} (cur best={best_tracker['score']:.3f}) <<<", flush=True)
    if sel < best_tracker["score"]:
        best_tracker["score"] = sel
        best_tracker["state"] = copy.deepcopy(model.state_dict())
        best_tracker["metrics"] = {**m, **m_c8, "selection_score": float(sel)}
        best_tracker["tag"] = label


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
    parser.add_argument("--stage1-epochs", type=int, default=2800)
    parser.add_argument("--stage2-iters", type=int, default=45)
    parser.add_argument("--stage2-eval", type=int, default=15)
    parser.add_argument("--stage2-batch", type=int, default=512)
    parser.add_argument("--stage2-lr", type=float, default=4.0e-5)
    parser.add_argument("--stage3-iters", type=int, default=30)
    parser.add_argument("--stage3-eval", type=int, default=10)
    parser.add_argument("--stage3-batch", type=int, default=512)
    parser.add_argument("--stage3-lr", type=float, default=2.5e-5)
    args = parser.parse_args(argv)

    start_t = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Step 0: 先行验证专家策略在闭环与最坏硬件摄动下的基准得分
    evaluate_policy_benchmarks(nonlinear_expert_policy_q88, device, label="Step 0 Expert Baseline")
    evaluate_com8_twin_benchmark(nonlinear_expert_policy_q88, device, label="Step 0 Expert")

    model = MLPControllerQ88().to(device)
    if args.eval_only:
        obj = torch.load(args.eval_only, map_location=device, weights_only=True)
        sd = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
        model.load_state_dict(sd)
        evaluate_closed_loop_benchmarks(model, device, label=f"Eval ({os.path.basename(args.eval_only)})")
        evaluate_com8_twin_benchmark(lambda x: model.forward_bit_exact_gpu(x), device, label="Eval")
        return

    # Stage 1: 辅助未来预测世界模型 + 分区加权闭环行为克隆
    train_stage1_bc(model, device, epochs=args.stage1_epochs)
    m_s1 = evaluate_closed_loop_benchmarks(model, device, label="Stage1")
    m_c8_s1 = evaluate_com8_twin_benchmark(lambda x: model.forward_bit_exact_gpu(x), device, label="Stage1")
    s1_sel = _compute_selection_score(m_s1, m_c8_s1)
    best_tracker = {
        "score": s1_sel,
        "state": copy.deepcopy(model.state_dict()),
        "metrics": {**m_s1, **m_c8_s1, "selection_score": float(s1_sel)},
        "tag": "Stage1",
    }

    # Stage 2: NMP一致 CoP 平坦坐标 + 减速箱摩擦课程分段 BPTT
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

    # Stage 3: 从 Stage 2 最优权重出发进行实机宽范围摩擦/偏置鲁棒微调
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
    metrics_c8 = evaluate_com8_twin_benchmark(lambda x: model.forward_bit_exact_gpu(x), device, label=f"FINAL BEST ({best_tracker['tag']})")
    metrics = {**metrics, **metrics_c8}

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
