# -*- coding: utf-8 -*-
"""
J280 Furuta Pendulum — Fused Triton Kernels & Custom Autograd Operators
=======================================================================
Provides high-throughput, bit-exact Q8.8 GPU inference, fused physics/sensor/preproc
stepping (both zero-alloc in-place inference and exact-VJP autograd BPTT),
single-launch closed-loop trajectory rollouts, and fused BPTT step loss.

Precision & Parity Guarantees:
  - Q8.8 MLP arithmetic uses exact signed int64 accumulation and arithmetic right-shift
    (`acc >> 8`), matching Verilog RTL `mlp_controller.v` with 0 LSB error.
  - Physics & sensor filters use FP32 arithmetic matching `nn_env.py` (`FurutaTorchEnv`).
  - Analytical VJP backward kernels match PyTorch autograd to <1e-5 relative error.
"""

from __future__ import annotations

import os
import math
from typing import Optional, Tuple

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

TRITON_AVAILABLE = bool(torch.cuda.is_available())

# Physical constants matching FurutaTorchEnv (nn_env.py), wrapped as tl.constexpr for Triton JIT
_L1 = tl.constexpr(0.152)
_J1 = tl.constexpr(0.00145)
_l2 = tl.constexpr(0.075)
_m2 = tl.constexpr(0.090)
_Jp = tl.constexpr(0.000600)
_b2 = tl.constexpr(0.00015)
_g = tl.constexpr(9.81)
_V_MAX = tl.constexpr(12.0)
_RM = tl.constexpr(4.0)
_KT = tl.constexpr(0.150)
_KB = tl.constexpr(0.150)

_J0 = tl.constexpr(0.00145 + 0.090 * (0.152 * 0.152))            # 0.00352936
_M12_C = tl.constexpr(0.090 * 0.152 * 0.075)                       # 0.001026
_G_M2_L2 = tl.constexpr(0.090 * 9.81 * 0.075)                      # 0.0662175
_KM_BASE = tl.constexpr(0.150 / 4.0)                               # 0.0375
_BEMF_BASE = tl.constexpr((0.150 * 0.150) / 4.0)                   # 0.005625

_ADC_STEP_RAD = tl.constexpr((2.0 * math.pi) / 1024.0)
_ENC_STEP_RAD = tl.constexpr((2.0 * math.pi) / 1040.0)
_THETA_DZ_RAD = tl.constexpr(515.0 / 65536.0)
_DTHETA_THRESH_RAD = tl.constexpr(29491.0 / 65536.0)
_DTHETA_OFFSET_RAD = tl.constexpr(14745.0 / 65536.0)
_CTRL_Q16_PER_RAD = tl.constexpr(17039.36)
_Q16_SCALE = tl.constexpr(65536.0)
_DALPHA_SAT_PHYS = tl.constexpr(229376.0 / 17039.36)
_NOTCH_B0 = tl.constexpr(1.0 - 2.0 ** -5 + 2.0 ** -8 - 2.0 ** -11)
_NOTCH_NA1 = tl.constexpr(2.0 - 2.0 ** -4 - 2.0 ** -8 + 2.0 ** -12)


# =============================================================================
# 1. Bit-Exact Q8.8 MLP Kernels (6 -> 32 -> 32 -> 1) & FakeQuantLinear Helper
# =============================================================================

@triton.jit
def _mlp_q88_eval_kernel(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    w3_ptr,
    b3_ptr,
    out_ptr,
    stride_xb,
):
    """Exact int64 Q8.8 inference for 6-32-32-1 MLP (1 CTA per batch element)."""
    pid = tl.program_id(0)
    offs8 = tl.arange(0, 8)
    offs32 = tl.arange(0, 32)

    x_f = tl.load(x_ptr + pid * stride_xb + offs8, mask=offs8 < 6, other=0.0)
    x_i = libdevice.llrint(x_f.to(tl.float64)).to(tl.int64)

    w1 = tl.load(w1_ptr + offs32[:, None] * 8 + offs8[None, :]).to(tl.int64)
    b1 = tl.load(b1_ptr + offs32).to(tl.int64)
    acc1 = (b1 << 8) + tl.sum(w1 * x_i[None, :], axis=1)
    h1 = tl.minimum(tl.maximum(acc1 >> 8, 0), 32767)

    w2 = tl.load(w2_ptr + offs32[:, None] * 32 + offs32[None, :]).to(tl.int64)
    b2 = tl.load(b2_ptr + offs32).to(tl.int64)
    acc2 = (b2 << 8) + tl.sum(w2 * h1[None, :], axis=1)
    h2 = tl.minimum(tl.maximum(acc2 >> 8, 0), 32767)

    w3 = tl.load(w3_ptr + offs32).to(tl.int64)
    b3 = tl.load(b3_ptr).to(tl.int64)
    acc3 = (b3 << 8) + tl.sum(w3 * h2, axis=0)
    u = tl.minimum(tl.maximum(acc3 >> 8, -2560), 2560)
    tl.store(out_ptr + pid, u.to(tl.float32))


@triton.jit
def _mlp_q88_train_fwd_kernel(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    w3_ptr,
    b3_ptr,
    u_ptr,
    h1_ptr,
    h2_ptr,
    m1_ptr,
    m2_ptr,
    m3_ptr,
    stride_xb,
    stride_h1b,
    stride_h2b,
):
    """Exact int64 Q8.8 forward + saves activations & STE masks for 6-32-32-1 MLP."""
    pid = tl.program_id(0)
    offs8 = tl.arange(0, 8)
    offs32 = tl.arange(0, 32)

    x_f = tl.load(x_ptr + pid * stride_xb + offs8, mask=offs8 < 6, other=0.0)
    x_i = libdevice.llrint(x_f.to(tl.float64)).to(tl.int64)

    w1 = tl.load(w1_ptr + offs32[:, None] * 8 + offs8[None, :]).to(tl.int64)
    b1 = tl.load(b1_ptr + offs32).to(tl.int64)
    acc1 = (b1 << 8) + tl.sum(w1 * x_i[None, :], axis=1)
    s1 = acc1 >> 8
    h1 = tl.minimum(tl.maximum(s1, 0), 32767)
    m1 = tl.where((s1 > 0) & (s1 <= 32767), 1.0, 0.0)

    w2 = tl.load(w2_ptr + offs32[:, None] * 32 + offs32[None, :]).to(tl.int64)
    b2 = tl.load(b2_ptr + offs32).to(tl.int64)
    acc2 = (b2 << 8) + tl.sum(w2 * h1[None, :], axis=1)
    s2 = acc2 >> 8
    h2 = tl.minimum(tl.maximum(s2, 0), 32767)
    m2 = tl.where((s2 > 0) & (s2 <= 32767), 1.0, 0.0)

    w3 = tl.load(w3_ptr + offs32).to(tl.int64)
    b3 = tl.load(b3_ptr).to(tl.int64)
    acc3 = (b3 << 8) + tl.sum(w3 * h2, axis=0)
    s3 = acc3 >> 8
    u = tl.minimum(tl.maximum(s3, -2560), 2560)
    m3 = tl.where((s3 >= -2560) & (s3 <= 2560), 1.0, 0.0)

    tl.store(h1_ptr + pid * stride_h1b + offs32, h1.to(tl.float32))
    tl.store(h2_ptr + pid * stride_h2b + offs32, h2.to(tl.float32))
    tl.store(m1_ptr + pid * stride_h1b + offs32, m1.to(tl.float32))
    tl.store(m2_ptr + pid * stride_h2b + offs32, m2.to(tl.float32))
    tl.store(u_ptr + pid, u.to(tl.float32))
    tl.store(m3_ptr + pid, m3.to(tl.float32))


@triton.jit
def _fq_linear_int64_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    B,
    IN_F: tl.constexpr,
    OUT_F: tl.constexpr,
    IN_PAD: tl.constexpr,
    OUT_PAD: tl.constexpr,
    stride_xb,
    stride_yb,
):
    """Exact int64 Q8.8 linear forward for small arbitrary layers (e.g. 7->32, 32->32, 32->1)."""
    pid_b = tl.program_id(0)
    if pid_b >= B:
        return
    offs_in = tl.arange(0, IN_PAD)
    offs_out = tl.arange(0, OUT_PAD)

    x_f = tl.load(x_ptr + pid_b * stride_xb + offs_in, mask=offs_in < IN_F, other=0.0)
    x_i = libdevice.llrint(x_f.to(tl.float64)).to(tl.int64)

    mask_w = (offs_out[:, None] < OUT_F) & (offs_in[None, :] < IN_F)
    w_i = tl.load(w_ptr + offs_out[:, None] * IN_F + offs_in[None, :], mask=mask_w, other=0).to(tl.int64)
    b_i = tl.load(b_ptr + offs_out, mask=offs_out < OUT_F, other=0).to(tl.int64)

    acc = (b_i << 8) + tl.sum(w_i * x_i[None, :], axis=1)
    y_i = acc >> 8
    tl.store(y_ptr + pid_b * stride_yb + offs_out, y_i.to(tl.float32), mask=offs_out < OUT_F)


def triton_mlp_q88_eval(
    x_q88: torch.Tensor,
    w1_pad: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
) -> torch.Tensor:
    orig_shape = x_q88.shape[:-1]
    x_2d = x_q88.reshape(-1, 6).contiguous()
    B = x_2d.shape[0]
    out = torch.empty(B, device=x_q88.device, dtype=torch.float32)
    if B > 0:
        _mlp_q88_eval_kernel[(B,)](
            x_2d, w1_pad, b1, w2, b2, w3, b3, out, x_2d.stride(0), num_warps=4
        )
    return out.reshape(orig_shape)


class FusedMLPControllerQ88Fn(torch.autograd.Function):
    """Fused 1-kernel forward + STE backward for 6-32-32-1 Q8.8 MLPControllerQ88."""

    @staticmethod
    def forward(
        ctx,
        x_q88: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        w3: torch.Tensor,
        b3: torch.Tensor,
        w1_pad_i: torch.Tensor,
        b1_i: torch.Tensor,
        w2_i: torch.Tensor,
        b2_i: torch.Tensor,
        w3_i: torch.Tensor,
        b3_i: torch.Tensor,
        w1_q: torch.Tensor,
        w2_q: torch.Tensor,
        w3_q: torch.Tensor,
        lim_float: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x_q88.shape[:-1]
        x_2d = x_q88.reshape(-1, 6).contiguous()
        B = x_2d.shape[0]
        dev = x_q88.device

        u_out = torch.empty(B, device=dev, dtype=torch.float32)
        h1 = torch.empty((B, 32), device=dev, dtype=torch.float32)
        h2 = torch.empty((B, 32), device=dev, dtype=torch.float32)
        m1 = torch.empty((B, 32), device=dev, dtype=torch.float32)
        m2 = torch.empty((B, 32), device=dev, dtype=torch.float32)
        m3 = torch.empty(B, device=dev, dtype=torch.float32)

        if B > 0:
            _mlp_q88_train_fwd_kernel[(B,)](
                x_2d,
                w1_pad_i, b1_i, w2_i, b2_i, w3_i, b3_i,
                u_out, h1, h2, m1, m2, m3,
                x_2d.stride(0), h1.stride(0), h2.stride(0),
                num_warps=4,
            )

        ctx.orig_shape = orig_shape
        ctx.lim_float = lim_float
        ctx.save_for_backward(x_2d, h1, h2, m1, m2, m3, w1, b1, w2, b2, w3, b3, w1_q, w2_q, w3_q)
        return u_out.reshape(orig_shape), h2.reshape(*orig_shape, 32)

    @staticmethod
    def backward(ctx, grad_u_out: Optional[torch.Tensor], grad_h2: Optional[torch.Tensor]):
        (x_2d, h1, h2, m1, m2, m3, w1, b1, w2, b2, w3, b3, w1_q, w2_q, w3_q) = ctx.saved_tensors
        B = x_2d.shape[0]
        lim = ctx.lim_float

        if grad_u_out is not None:
            gz3 = (grad_u_out.reshape(B) * m3).unsqueeze(-1)
            gw3 = gz3.T @ h2
            gb3 = gz3.sum(dim=0) * 256.0
            gh2 = gz3 @ w3_q
        else:
            gw3 = torch.zeros_like(w3)
            gb3 = torch.zeros_like(b3)
            gh2 = torch.zeros_like(h2)

        if grad_h2 is not None:
            gh2 = gh2 + grad_h2.reshape(B, 32)

        gz2 = gh2 * m2
        gw2 = gz2.T @ h1
        gb2 = gz2.sum(dim=0) * 256.0
        gh1 = gz2 @ w2_q

        gz1 = gh1 * m1
        gw1 = gz1.T @ x_2d
        gb1 = gz1.sum(dim=0) * 256.0
        gx = (gz1 @ w1_q).reshape(*ctx.orig_shape, 6)

        gw1 = gw1 * ((w1 >= -lim) & (w1 <= lim))
        gb1 = gb1 * ((b1 >= -lim) & (b1 <= lim))
        gw2 = gw2 * ((w2 >= -lim) & (w2 <= lim))
        gb2 = gb2 * ((b2 >= -lim) & (b2 <= lim))
        gw3 = gw3 * ((w3 >= -lim) & (w3 <= lim))
        gb3 = gb3 * ((b3 >= -lim) & (b3 <= lim))

        return (
            gx,
            gw1, gb1, gw2, gb2, gw3, gb3,
            None, None, None, None, None, None,
            None, None, None, None,
        )


class FakeQuantLinearQ88Fn(torch.autograd.Function):
    """1-pass exact int64 forward + STE backward for FakeQuantLinearQ88."""

    @staticmethod
    def forward(
        ctx,
        x_q88: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        w_int: torch.Tensor,
        b_int: torch.Tensor,
        w_q: torch.Tensor,
        lim_float: float,
        non_positive_bias: bool,
        zero_bias: bool,
    ) -> torch.Tensor:
        orig_shape = x_q88.shape[:-1]
        in_f = weight.shape[1]
        out_f = weight.shape[0]
        x_2d = x_q88.reshape(-1, in_f).contiguous()
        B = x_2d.shape[0]
        y_2d = torch.empty((B, out_f), device=x_q88.device, dtype=torch.float32)

        if B > 0:
            in_pad = max(8, 1 << (in_f - 1).bit_length())
            out_pad = max(8, 1 << (out_f - 1).bit_length())
            _fq_linear_int64_kernel[(B,)](
                x_2d, w_int, b_int, y_2d,
                B, in_f, out_f, in_pad, out_pad,
                x_2d.stride(0), y_2d.stride(0),
                num_warps=4,
            )

        ctx.orig_shape = orig_shape
        ctx.in_f = in_f
        ctx.out_f = out_f
        ctx.lim_float = lim_float
        ctx.non_positive_bias = non_positive_bias
        ctx.zero_bias = zero_bias
        ctx.save_for_backward(x_2d, weight, bias, w_q)
        return y_2d.reshape(*orig_shape, out_f)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_2d, weight, bias, w_q = ctx.saved_tensors
        gy_2d = grad_y.reshape(-1, ctx.out_f)
        lim = ctx.lim_float

        gx = (gy_2d @ w_q).reshape(*ctx.orig_shape, ctx.in_f)
        gw = (gy_2d.T @ x_2d) * ((weight >= -lim) & (weight <= lim))

        if ctx.zero_bias:
            gb = None
        else:
            gb_raw = gy_2d.sum(dim=0) * 256.0
            if ctx.non_positive_bias:
                b_eff = torch.clamp(bias, max=0.0)
                mask_b = (bias <= 0.0) & (b_eff >= -lim) & (b_eff <= lim)
            else:
                mask_b = (bias >= -lim) & (bias <= lim)
            gb = gb_raw * mask_b

        return gx, gw, gb, None, None, None, None, None, None


# =============================================================================
# 2. Fused Expert Policy Kernel (nonlinear_expert_policy_q88)
# =============================================================================

@triton.jit
def _nonlinear_expert_dev(x0, x1, x2, x3, x4, x5):
    theta_dz = x0 / 2048.0
    dtheta = x1 / 256.0
    e_alpha_c = x2 / 1064.96
    dalpha = x3 / 266.24
    e_alpha_f = x4 / 4259.84
    u_prev_v = x5 / 213.333

    t_in = theta_dz / 0.0028
    in_th_dz = libdevice.exp(-(t_in * t_in))
    abs_dth = tl.abs(dtheta)
    sgn_dth = tl.where(dtheta > 0.0, 1.0, tl.where(dtheta < 0.0, -1.0, 0.0))
    dth_quiet = sgn_dth * tl.maximum(abs_dth - 0.052, 0.0)
    dth_eff = in_th_dz * (0.75 * dth_quiet) + (1.0 - in_th_dz) * dtheta

    v_pole = (
        45.0 * theta_dz
        + 0.05 * libdevice.tanh(theta_dz / 0.0018)
        + 1.70 * dth_eff
        + 100.0 * (theta_dz * theta_dz * theta_dz)
    )

    arm_scale = 0.75
    th_2ea = libdevice.tanh(2.0 * e_alpha_c)
    v_des = -0.85 * arm_scale * th_2ea
    c_ratio = tl.maximum(tl.abs(e_alpha_f) - 0.015, 0.0) / 0.012
    creep_gate = 1.0 - libdevice.exp(-(c_ratio * c_ratio))
    v_creep = 0.40 * arm_scale * libdevice.tanh(e_alpha_f / 0.005) * creep_gate
    v_arm = 1.98 * (dalpha - v_des) + 0.32 * th_2ea + v_creep

    pole_safe_gate = libdevice.exp(-16.0 * (theta_dz * theta_dz))
    v_active = v_pole + pole_safe_gate * v_arm

    va_r = v_active / 0.28
    dth_r = dtheta / 0.26
    da_r = dalpha / 0.16
    eq_lock_gate = libdevice.exp(-(va_r * va_r)) * libdevice.exp(-(dth_r * dth_r)) * libdevice.exp(-(da_r * da_r))
    v_damped = v_active * (1.0 - 0.80 * eq_lock_gate)
    return tl.minimum(tl.maximum(v_damped * (2560.0 / 12.0), -2560.0), 2560.0)


@triton.jit
def _nonlinear_expert_kernel(x_ptr, out_ptr, N, stride_xb, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    base = offs * stride_xb
    x0 = tl.load(x_ptr + base + 0, mask=m, other=0.0)
    x1 = tl.load(x_ptr + base + 1, mask=m, other=0.0)
    x2 = tl.load(x_ptr + base + 2, mask=m, other=0.0)
    x3 = tl.load(x_ptr + base + 3, mask=m, other=0.0)
    x4 = tl.load(x_ptr + base + 4, mask=m, other=0.0)
    x5 = tl.load(x_ptr + base + 5, mask=m, other=0.0)
    u = _nonlinear_expert_dev(x0, x1, x2, x3, x4, x5)
    tl.store(out_ptr + offs, u, mask=m)


def triton_nonlinear_expert_policy_q88(x_q88: torch.Tensor) -> torch.Tensor:
    orig_shape = x_q88.shape[:-1]
    x_2d = x_q88.reshape(-1, 6).contiguous()
    N = x_2d.shape[0]
    out = torch.empty(N, device=x_q88.device, dtype=torch.float32)
    if N > 0:
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _nonlinear_expert_kernel[grid](x_2d, out, N, x_2d.stride(0), BLOCK=BLOCK)
    return out.reshape(orig_shape)


# =============================================================================
# 3. Furuta Physics + Sensor Filters + Q8.8 Preproc Device Helpers & Kernels
# =============================================================================

@triton.jit
def _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1, tau_c_pos, tau_c_neg, disturb):
    sth = libdevice.sin(th)
    cth = libdevice.cos(th)
    s2th = libdevice.sin(2.0 * th)

    tau_motor = km * v_eff - b_emf * da
    m11 = _J0 + _Jp * (sth * sth)
    m12 = _M12_C * cth
    m22 = _Jp

    f2 = _G_M2_L2 * sth + 0.5 * _Jp * s2th * (da * da) - _b2 * dth + disturb
    tau_c_eff = tl.where(da >= 0.0, tau_c_pos, tau_c_neg)
    tau_coul = tau_c_eff * libdevice.tanh(50.0 * da)
    f1 = (
        tau_motor
        - b1 * da
        - tau_coul
        - _Jp * s2th * da * dth
        + _M12_C * sth * (dth * dth)
    )
    det = m11 * m22 - m12 * m12
    ddal = tl.div_rn(m22 * f1 - m12 * f2, det)
    ddth = tl.div_rn(-m12 * f1 + m11 * f2, det)
    return da, ddal, dth, ddth


@triton.jit
def _furuta_deriv_vjp_dev(
    da, th, dth, v_eff, km, b_emf, b1, tau_c_pos, tau_c_neg, disturb,
    g_al_dot, g_da_dot, g_th_dot, g_dth_dot,
):
    sth = libdevice.sin(th)
    cth = libdevice.cos(th)
    s2th = libdevice.sin(2.0 * th)
    c2th = libdevice.cos(2.0 * th)

    tau_motor = km * v_eff - b_emf * da
    m11 = _J0 + _Jp * (sth * sth)
    m12 = _M12_C * cth
    m22 = _Jp

    f2 = _G_M2_L2 * sth + 0.5 * _Jp * s2th * (da * da) - _b2 * dth + disturb
    tau_c_eff = tl.where(da >= 0.0, tau_c_pos, tau_c_neg)
    t_tanh = libdevice.tanh(50.0 * da)
    tau_coul = tau_c_eff * t_tanh
    f1 = (
        tau_motor
        - b1 * da
        - tau_coul
        - _Jp * s2th * da * dth
        + _M12_C * sth * (dth * dth)
    )
    det = m11 * m22 - m12 * m12
    inv_det = tl.div_rn(1.0, det)
    ddal = tl.div_rn(m22 * f1 - m12 * f2, det)
    ddth = tl.div_rn(-m12 * f1 + m11 * f2, det)

    g_f1 = (m22 * g_da_dot - m12 * g_dth_dot) * inv_det
    g_f2 = (-m12 * g_da_dot + m11 * g_dth_dot) * inv_det
    g_m12 = (-f2 * g_da_dot - f1 * g_dth_dot) * inv_det
    g_m11 = (f2 * g_dth_dot) * inv_det
    g_det = -(ddal * g_da_dot + ddth * g_dth_dot) * inv_det

    g_m11 = g_m11 + m22 * g_det
    g_m12 = g_m12 - 2.0 * m12 * g_det

    g_th_m = _Jp * s2th * g_m11 - _M12_C * sth * g_m12
    dtau_coul_dda = tau_c_eff * 50.0 * (1.0 - t_tanh * t_tanh)

    g_veff = km * g_f1
    g_da = (
        g_al_dot
        + (-b_emf - b1 - dtau_coul_dda - _Jp * s2th * dth) * g_f1
        + (_Jp * s2th * da) * g_f2
    )
    g_dth = (
        g_th_dot
        + (-_Jp * s2th * da + 2.0 * _M12_C * sth * dth) * g_f1
        - _b2 * g_f2
    )
    g_th = (
        g_th_m
        + (-2.0 * _Jp * c2th * da * dth + _M12_C * cth * (dth * dth)) * g_f1
        + (_G_M2_L2 * cth + _Jp * c2th * (da * da)) * g_f2
    )
    return g_da, g_th, g_dth, g_veff


@triton.jit
def _actuator_fwd_dev(
    u_q88, pwm_prev, v_dead_pos, v_dead_neg,
    ENABLE_COMP: tl.constexpr,
):
    u_clamped = tl.minimum(tl.maximum(u_q88, -2560.0), 2560.0)
    u_int = tl.floor(u_clamped)
    pwm_raw = tl.floor((u_int * 25.0) * (1.0 / 64.0))
    pwm_cmd = tl.minimum(tl.maximum(pwm_raw, -1000.0), 1000.0)

    if ENABLE_COMP:
        abs_u = tl.abs(pwm_cmd)
        sgn_u = tl.where(pwm_cmd > 0.0, 1.0, tl.where(pwm_cmd < 0.0, -1.0, 0.0))
        du = tl.minimum(tl.maximum(abs_u - 14.0, 0.0), 16.0)
        trans_mag = 14.0 + du * 2.875
        comp_mag = tl.where(abs_u > 30.0, abs_u + 30.0, tl.where(abs_u > 14.0, trans_mag, abs_u))
        pwm_applied = tl.minimum(tl.maximum(sgn_u * comp_mag, -1000.0), 1000.0)
    else:
        pwm_applied = pwm_cmd

    pwm_eff = 0.90 * pwm_applied + 0.10 * pwm_prev
    v_motor = tl.div_rn(pwm_eff, 1000.0) * _V_MAX
    v_clamped = tl.minimum(tl.maximum(v_motor, -_V_MAX), _V_MAX)
    v_eff = tl.where(
        v_clamped > v_dead_pos,
        v_clamped - v_dead_pos,
        tl.where(v_clamped < -v_dead_neg, v_clamped + v_dead_neg, 0.0),
    )
    return u_int, pwm_cmd, pwm_applied, v_eff


@triton.jit
def _build_inputs_dev(theta_dz, dtheta_soft, alpha_meas, dalpha_blend, applied_target, u_prev_q88, deadzone_rad):
    theta_q16 = theta_dz * _Q16_SCALE
    dtheta_q16 = dtheta_soft * _Q16_SCALE
    alpha_err_phys = alpha_meas - applied_target
    dz_active = deadzone_rad > 0.0
    alpha_err_dz = tl.where(
        dz_active & (alpha_err_phys > deadzone_rad),
        alpha_err_phys - deadzone_rad,
        tl.where(
            dz_active & (alpha_err_phys < -deadzone_rad),
            alpha_err_phys + deadzone_rad,
            alpha_err_phys * tl.where(dz_active, 0.0, 1.0),
        ),
    )

    alpha_err_ctrl_q16 = alpha_err_dz * _CTRL_Q16_PER_RAD
    dalpha_ctrl_q16 = dalpha_blend * _CTRL_Q16_PER_RAD

    x0 = tl.floor(tl.minimum(tl.maximum(tl.floor(theta_q16 * (1.0 / 32.0)), -32768.0), 32767.0))
    x1 = tl.floor(tl.minimum(tl.maximum(tl.floor(dtheta_q16 * (1.0 / 256.0)), -32768.0), 32767.0))
    a_c = tl.floor(tl.minimum(tl.maximum(alpha_err_ctrl_q16, -8922.0), 8922.0))
    x2 = tl.floor(tl.minimum(tl.maximum(tl.floor(a_c * (1.0 / 16.0)), -32768.0), 32767.0))
    x3 = tl.floor(tl.minimum(tl.maximum(tl.floor(dalpha_ctrl_q16 * (1.0 / 64.0)), -32768.0), 32767.0))
    x4 = tl.floor(tl.minimum(tl.maximum(tl.floor(alpha_err_ctrl_q16 * (1.0 / 4.0)), -1024.0), 1024.0))
    x5 = tl.floor(tl.minimum(tl.maximum(u_prev_q88, -2560.0), 2560.0))
    return x0, x1, x2, x3, x4, x5


@triton.jit
def _post_stiction_dev(al, da, th, dth, v_eff, km, b_emf, b1, tau_c_pos, tau_c_neg, disturb):
    sth = libdevice.sin(th)
    cth = libdevice.cos(th)
    s2th = libdevice.sin(2.0 * th)
    tau_motor = km * v_eff - b_emf * da
    f2 = _G_M2_L2 * sth + 0.5 * _Jp * s2th * (da * da) - _b2 * dth + disturb
    f1_nf = tau_motor - b1 * da - _Jp * s2th * da * dth + _M12_C * sth * (dth * dth)
    tau_net = f1_nf - tl.div_rn(_M12_C * cth, _Jp) * f2
    tau_c_eff = tl.where(da >= 0.0, tau_c_pos, tau_c_neg)
    is_stic = (tl.abs(da) < 0.005) & (tl.abs(tau_net) <= tau_c_eff)
    da_l = tl.where(is_stic, 0.0, da)
    return da_l, is_stic


@triton.jit
def _furuta_step_inplace_kernel(
    state_ptr,
    u_q88_ptr,
    u_prev_ptr,
    pwm_prev_ptr,
    ma4_ptr,
    fir8_ptr,
    dth_iir_ptr,
    fir16_ptr,
    da_iir_ptr,
    notch_ptr,
    tgt_ptr,
    dist_ptr,
    gain_ptr,
    b1_ptr,
    tcp_ptr,
    tcn_ptr,
    vdp_ptr,
    vdn_ptr,
    zbias_ptr,
    last_thdz_ptr,
    last_dth_ptr,
    last_al_ptr,
    last_dal_ptr,
    x_out_ptr,
    pwm_cmd_ptr,
    aux_obs_ptr,
    B,
    ma4_slot_new, ma4_slot_0, ma4_slot_1, ma4_slot_2,
    fir8_slot,
    fir16_slot,
    deadzone_rad,
    dth_iir_alpha,
    ma_w0, ma_w1, ma_w2, ma_w3,
    ENABLE_COMP: tl.constexpr,
    QUANTIZE: tl.constexpr,
    HAS_DISTURB: tl.constexpr,
    HAS_AUX_OBS: tl.constexpr,
    IS_RK4: tl.constexpr,
    USE_NN_NOTCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B

    al = tl.load(state_ptr + offs * 4 + 0, mask=m, other=0.0)
    da = tl.load(state_ptr + offs * 4 + 1, mask=m, other=0.0)
    th = tl.load(state_ptr + offs * 4 + 2, mask=m, other=0.0)
    dth = tl.load(state_ptr + offs * 4 + 3, mask=m, other=0.0)

    u_q88 = tl.load(u_q88_ptr + offs, mask=m, other=0.0)
    pwm_prev = tl.load(pwm_prev_ptr + offs, mask=m, other=0.0)
    dth_iir = tl.load(dth_iir_ptr + offs, mask=m, other=0.0)
    da_iir = tl.load(da_iir_ptr + offs, mask=m, other=0.0)
    tgt = tl.load(tgt_ptr + offs, mask=m, other=0.0)
    dist = tl.load(dist_ptr + offs, mask=m, other=0.0) if HAS_DISTURB else 0.0

    gain = tl.load(gain_ptr + offs, mask=m, other=1.0)
    b1 = tl.load(b1_ptr + offs, mask=m, other=0.0025)
    tcp = tl.load(tcp_ptr + offs, mask=m, other=0.0018)
    tcn = tl.load(tcn_ptr + offs, mask=m, other=0.0018)
    vdp = tl.load(vdp_ptr + offs, mask=m, other=0.36)
    vdn = tl.load(vdn_ptr + offs, mask=m, other=0.36)
    zbias = tl.load(zbias_ptr + offs, mask=m, other=0.0)

    km = _KM_BASE * gain
    b_emf = _BEMF_BASE * gain

    u_int, pwm_cmd, pwm_applied, v_eff = _actuator_fwd_dev(
        u_q88, pwm_prev, vdp, vdn, ENABLE_COMP=ENABLE_COMP
    )

    if IS_RK4:
        dt = 0.0002
        for _ in range(5):
            k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1, tcp, tcn, dist)
            k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
                da + 0.5 * dt * k1_1, th + 0.5 * dt * k1_2, dth + 0.5 * dt * k1_3,
                v_eff, km, b_emf, b1, tcp, tcn, dist
            )
            k3_0, k3_1, k3_2, k3_3 = _furuta_deriv_dev(
                da + 0.5 * dt * k2_1, th + 0.5 * dt * k2_2, dth + 0.5 * dt * k2_3,
                v_eff, km, b_emf, b1, tcp, tcn, dist
            )
            k4_0, k4_1, k4_2, k4_3 = _furuta_deriv_dev(
                da + dt * k3_1, th + dt * k3_2, dth + dt * k3_3,
                v_eff, km, b_emf, b1, tcp, tcn, dist
            )
            al = al + (dt / 6.0) * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
            da = da + (dt / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
            th = th + (dt / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
            dth = dth + (dt / 6.0) * (k1_3 + 2.0 * k2_3 + 2.0 * k3_3 + k4_3)
    else:
        dt = 0.0005
        for _ in range(2):
            k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1, tcp, tcn, dist)
            k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
                da + dt * k1_1, th + dt * k1_2, dth + dt * k1_3,
                v_eff, km, b_emf, b1, tcp, tcn, dist
            )
            al = al + 0.5 * dt * (k1_0 + k2_0)
            da = da + 0.5 * dt * (k1_1 + k2_1)
            th = th + 0.5 * dt * (k1_2 + k2_2)
            dth = dth + 0.5 * dt * (k1_3 + k2_3)

    da, _ = _post_stiction_dev(al, da, th, dth, v_eff, km, b_emf, b1, tcp, tcn, dist)

    tl.store(state_ptr + offs * 4 + 0, al, mask=m)
    tl.store(state_ptr + offs * 4 + 1, da, mask=m)
    tl.store(state_ptr + offs * 4 + 2, th, mask=m)
    tl.store(state_ptr + offs * 4 + 3, dth, mask=m)
    tl.store(u_prev_ptr + offs, u_int, mask=m)
    tl.store(pwm_prev_ptr + offs, pwm_applied, mask=m)
    tl.store(pwm_cmd_ptr + offs, pwm_cmd, mask=m)

    # Sensor filtering
    raw_th = th + zbias
    theta_meas = (libdevice.rint(tl.div_rn(raw_th, _ADC_STEP_RAD)) * _ADC_STEP_RAD) if QUANTIZE else raw_th
    if USE_NN_NOTCH:
        nx1 = tl.load(notch_ptr + 0 * B + offs, mask=m, other=0.0)
        nx2 = tl.load(notch_ptr + 1 * B + offs, mask=m, other=0.0)
        ny1 = tl.load(notch_ptr + 2 * B + offs, mask=m, other=0.0)
        ny2 = tl.load(notch_ptr + 3 * B + offs, mask=m, other=0.0)
        theta_flt = ny2 + _NOTCH_B0 * (theta_meas + nx2 - 2.0 * ny2) + _NOTCH_NA1 * (ny1 - nx1)
        tl.store(notch_ptr + 0 * B + offs, theta_meas, mask=m)
        tl.store(notch_ptr + 1 * B + offs, nx1, mask=m)
        tl.store(notch_ptr + 2 * B + offs, theta_flt, mask=m)
        tl.store(notch_ptr + 3 * B + offs, ny1, mask=m)
    else:
        theta_flt = theta_meas

    ma_h0 = tl.load(ma4_ptr + ma4_slot_0 * B + offs, mask=m, other=0.0)
    ma_h1 = tl.load(ma4_ptr + ma4_slot_1 * B + offs, mask=m, other=0.0)
    ma_h2 = tl.load(ma4_ptr + ma4_slot_2 * B + offs, mask=m, other=0.0)
    tl.store(ma4_ptr + ma4_slot_new * B + offs, theta_flt, mask=m)
    theta_ma4 = ma_w0 * theta_flt + ma_w1 * ma_h0 + ma_w2 * ma_h1 + ma_w3 * ma_h2

    theta_old8 = tl.load(fir8_ptr + fir8_slot * B + offs, mask=m, other=0.0)
    tl.store(fir8_ptr + fir8_slot * B + offs, theta_flt, mask=m)
    dtheta_raw = (theta_flt - theta_old8) * 125.0
    dth_iir_new = dth_iir + dth_iir_alpha * (dtheta_raw - dth_iir)
    tl.store(dth_iir_ptr + offs, dth_iir_new, mask=m)

    theta_dz = tl.where(
        theta_ma4 > _THETA_DZ_RAD,
        theta_ma4 - _THETA_DZ_RAD,
        tl.where(theta_ma4 < -_THETA_DZ_RAD, theta_ma4 + _THETA_DZ_RAD, 0.0),
    )
    abs_dth = tl.abs(dth_iir_new)
    dtheta_soft = tl.where(
        abs_dth <= _DTHETA_THRESH_RAD,
        0.5 * dth_iir_new,
        tl.where(dth_iir_new > 0.0, dth_iir_new - _DTHETA_OFFSET_RAD, dth_iir_new + _DTHETA_OFFSET_RAD),
    )

    alpha_meas = (libdevice.rint(tl.div_rn(al, _ENC_STEP_RAD)) * _ENC_STEP_RAD) if QUANTIZE else al
    old8_slot = (fir16_slot + 8) & 15
    alpha_old8 = tl.load(fir16_ptr + old8_slot * B + offs, mask=m, other=0.0)
    tl.store(fir16_ptr + fir16_slot * B + offs, alpha_meas, mask=m)
    dalpha_raw8 = (alpha_meas - alpha_old8) * 125.0
    dal_blend_prev = tl.load(last_dal_ptr + offs, mask=m, other=0.0)
    da_iir_new = da_iir + 0.05 * (dalpha_raw8 - da_iir)
    enc_clamped = tl.minimum(tl.maximum(da_iir_new, -_DALPHA_SAT_PHYS), _DALPHA_SAT_PHYS)
    dalpha_blend = 0.75 * dal_blend_prev + 0.25 * enc_clamped
    tl.store(da_iir_ptr + offs, da_iir_new, mask=m)

    tl.store(last_thdz_ptr + offs, theta_dz, mask=m)
    tl.store(last_dth_ptr + offs, dtheta_soft, mask=m)
    tl.store(last_al_ptr + offs, alpha_meas, mask=m)
    tl.store(last_dal_ptr + offs, dalpha_blend, mask=m)

    x0, x1, x2, x3, x4, x5 = _build_inputs_dev(
        theta_dz, dtheta_soft, alpha_meas, dalpha_blend, tgt, u_int, deadzone_rad
    )
    tl.store(x_out_ptr + offs * 6 + 0, x0, mask=m)
    tl.store(x_out_ptr + offs * 6 + 1, x1, mask=m)
    tl.store(x_out_ptr + offs * 6 + 2, x2, mask=m)
    tl.store(x_out_ptr + offs * 6 + 3, x3, mask=m)
    tl.store(x_out_ptr + offs * 6 + 4, x4, mask=m)
    tl.store(x_out_ptr + offs * 6 + 5, x5, mask=m)

    if HAS_AUX_OBS:
        ea_phys = alpha_meas - tgt
        dz_active = deadzone_rad > 0.0
        ea_dz = tl.where(
            dz_active & (ea_phys > deadzone_rad),
            ea_phys - deadzone_rad,
            tl.where(
                dz_active & (ea_phys < -deadzone_rad),
                ea_phys + deadzone_rad,
                ea_phys * tl.where(dz_active, 0.0, 1.0),
            ),
        )
        tl.store(aux_obs_ptr + 0 * B + offs, theta_dz * _Q16_SCALE, mask=m)
        tl.store(aux_obs_ptr + 1 * B + offs, dtheta_soft * _Q16_SCALE, mask=m)
        tl.store(aux_obs_ptr + 2 * B + offs, ea_dz * _CTRL_Q16_PER_RAD, mask=m)
        tl.store(aux_obs_ptr + 3 * B + offs, dalpha_blend * _CTRL_Q16_PER_RAD, mask=m)
        tl.store(aux_obs_ptr + 4 * B + offs, ea_phys, mask=m)


@triton.jit
def _update_target_obs_kernel(
    last_thdz_ptr,
    last_dth_ptr,
    last_al_ptr,
    last_dal_ptr,
    u_prev_ptr,
    tgt_ptr,
    x_out_ptr,
    th_q16_ptr,
    dth_q16_ptr,
    ea_ctrl_ptr,
    da_ctrl_ptr,
    ea_phys_ptr,
    B,
    deadzone_rad,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B
    theta_dz = tl.load(last_thdz_ptr + offs, mask=m, other=0.0)
    dtheta_soft = tl.load(last_dth_ptr + offs, mask=m, other=0.0)
    alpha_meas = tl.load(last_al_ptr + offs, mask=m, other=0.0)
    dalpha_blend = tl.load(last_dal_ptr + offs, mask=m, other=0.0)
    u_prev = tl.load(u_prev_ptr + offs, mask=m, other=0.0)
    tgt = tl.load(tgt_ptr + offs, mask=m, other=0.0)

    theta_q16 = theta_dz * _Q16_SCALE
    dtheta_q16 = dtheta_soft * _Q16_SCALE
    ea_phys = alpha_meas - tgt
    dz_active = deadzone_rad > 0.0
    ea_dz = tl.where(
        dz_active & (ea_phys > deadzone_rad),
        ea_phys - deadzone_rad,
        tl.where(
            dz_active & (ea_phys < -deadzone_rad),
            ea_phys + deadzone_rad,
            ea_phys * tl.where(dz_active, 0.0, 1.0),
        ),
    )
    ea_ctrl = ea_dz * _CTRL_Q16_PER_RAD
    da_ctrl = dalpha_blend * _CTRL_Q16_PER_RAD

    x0 = tl.floor(tl.minimum(tl.maximum(tl.floor(theta_q16 * (1.0 / 32.0)), -32768.0), 32767.0))
    x1 = tl.floor(tl.minimum(tl.maximum(tl.floor(dtheta_q16 * (1.0 / 256.0)), -32768.0), 32767.0))
    a_c = tl.floor(tl.minimum(tl.maximum(ea_ctrl, -8922.0), 8922.0))
    x2 = tl.floor(tl.minimum(tl.maximum(tl.floor(a_c * (1.0 / 16.0)), -32768.0), 32767.0))
    x3 = tl.floor(tl.minimum(tl.maximum(tl.floor(da_ctrl * (1.0 / 64.0)), -32768.0), 32767.0))
    x4 = tl.floor(tl.minimum(tl.maximum(tl.floor(ea_ctrl * (1.0 / 4.0)), -1024.0), 1024.0))
    x5 = tl.floor(tl.minimum(tl.maximum(u_prev, -2560.0), 2560.0))

    tl.store(x_out_ptr + offs * 6 + 0, x0, mask=m)
    tl.store(x_out_ptr + offs * 6 + 1, x1, mask=m)
    tl.store(x_out_ptr + offs * 6 + 2, x2, mask=m)
    tl.store(x_out_ptr + offs * 6 + 3, x3, mask=m)
    tl.store(x_out_ptr + offs * 6 + 4, x4, mask=m)
    tl.store(x_out_ptr + offs * 6 + 5, x5, mask=m)
    tl.store(th_q16_ptr + offs, theta_q16, mask=m)
    tl.store(dth_q16_ptr + offs, dtheta_q16, mask=m)
    tl.store(ea_ctrl_ptr + offs, ea_ctrl, mask=m)
    tl.store(da_ctrl_ptr + offs, da_ctrl, mask=m)
    tl.store(ea_phys_ptr + offs, ea_phys, mask=m)


# =============================================================================
# 4. Autograd FurutaStepFunction (Fused Forward + Exact Analytical VJP Backward)
# =============================================================================

@triton.jit
def _furuta_step_bptt_fwd_kernel(
    state_in_ptr,
    u_q88_ptr,
    pwm_prev_in_ptr,
    ma4_in_ptr,
    fir8_in_ptr,
    dth_iir_in_ptr,
    fir16_in_ptr,
    da_iir_in_ptr,
    dalblend_in_ptr,
    notch_in_ptr,
    tgt_ptr,
    dist_ptr,
    gain_ptr,
    b1_ptr,
    tcp_ptr,
    tcn_ptr,
    vdp_ptr,
    vdn_ptr,
    zbias_ptr,
    state_out_ptr,
    u_prev_out_ptr,
    pwm_prev_out_ptr,
    ma4_out_ptr,
    fir8_out_ptr,
    dth_iir_out_ptr,
    fir16_out_ptr,
    da_iir_out_ptr,
    thdz_out_ptr,
    dthsoft_out_ptr,
    almeas_out_ptr,
    dalblend_out_ptr,
    notch_out_ptr,
    x_out_ptr,
    pwm_cmd_ptr,
    B,
    deadzone_rad,
    dth_iir_alpha,
    ma_w0, ma_w1, ma_w2, ma_w3,
    ENABLE_COMP: tl.constexpr,
    QUANTIZE: tl.constexpr,
    HAS_DISTURB: tl.constexpr,
    USE_NN_NOTCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Out-of-place Heun 2-substep + sensor filters + Q8.8 preproc forward for autograd BPTT."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B

    al = tl.load(state_in_ptr + offs * 4 + 0, mask=m, other=0.0)
    da = tl.load(state_in_ptr + offs * 4 + 1, mask=m, other=0.0)
    th = tl.load(state_in_ptr + offs * 4 + 2, mask=m, other=0.0)
    dth = tl.load(state_in_ptr + offs * 4 + 3, mask=m, other=0.0)

    u_q88 = tl.load(u_q88_ptr + offs, mask=m, other=0.0)
    pwm_prev = tl.load(pwm_prev_in_ptr + offs, mask=m, other=0.0)
    dth_iir = tl.load(dth_iir_in_ptr + offs, mask=m, other=0.0)
    da_iir = tl.load(da_iir_in_ptr + offs, mask=m, other=0.0)
    dal_blend_in = tl.load(dalblend_in_ptr + offs, mask=m, other=0.0)
    tgt = tl.load(tgt_ptr + offs, mask=m, other=0.0)
    dist = tl.load(dist_ptr + offs, mask=m, other=0.0) if HAS_DISTURB else 0.0

    gain = tl.load(gain_ptr + offs, mask=m, other=1.0)
    b1 = tl.load(b1_ptr + offs, mask=m, other=0.0025)
    tcp = tl.load(tcp_ptr + offs, mask=m, other=0.0018)
    tcn = tl.load(tcn_ptr + offs, mask=m, other=0.0018)
    vdp = tl.load(vdp_ptr + offs, mask=m, other=0.36)
    vdn = tl.load(vdn_ptr + offs, mask=m, other=0.36)
    zbias = tl.load(zbias_ptr + offs, mask=m, other=0.0)

    km = _KM_BASE * gain
    b_emf = _BEMF_BASE * gain

    u_int, pwm_cmd, pwm_applied, v_eff = _actuator_fwd_dev(
        u_q88, pwm_prev, vdp, vdn, ENABLE_COMP=ENABLE_COMP
    )

    dt = 0.0005
    for _ in range(2):
        k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1, tcp, tcn, dist)
        k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
            da + dt * k1_1, th + dt * k1_2, dth + dt * k1_3,
            v_eff, km, b_emf, b1, tcp, tcn, dist
        )
        al = al + 0.5 * dt * (k1_0 + k2_0)
        da = da + 0.5 * dt * (k1_1 + k2_1)
        th = th + 0.5 * dt * (k1_2 + k2_2)
        dth = dth + 0.5 * dt * (k1_3 + k2_3)

    da, _ = _post_stiction_dev(al, da, th, dth, v_eff, km, b_emf, b1, tcp, tcn, dist)

    tl.store(state_out_ptr + offs * 4 + 0, al, mask=m)
    tl.store(state_out_ptr + offs * 4 + 1, da, mask=m)
    tl.store(state_out_ptr + offs * 4 + 2, th, mask=m)
    tl.store(state_out_ptr + offs * 4 + 3, dth, mask=m)
    tl.store(u_prev_out_ptr + offs, u_int, mask=m)
    tl.store(pwm_prev_out_ptr + offs, pwm_applied, mask=m)
    tl.store(pwm_cmd_ptr + offs, pwm_cmd, mask=m)

    # Sensor pipeline (out-of-place shifted history [0] = newest)
    raw_th = th + zbias
    theta_meas = (libdevice.rint(tl.div_rn(raw_th, _ADC_STEP_RAD)) * _ADC_STEP_RAD) if QUANTIZE else raw_th
    if USE_NN_NOTCH:
        nx1 = tl.load(notch_in_ptr + 0 * B + offs, mask=m, other=0.0)
        nx2 = tl.load(notch_in_ptr + 1 * B + offs, mask=m, other=0.0)
        ny1 = tl.load(notch_in_ptr + 2 * B + offs, mask=m, other=0.0)
        ny2 = tl.load(notch_in_ptr + 3 * B + offs, mask=m, other=0.0)
        theta_flt = ny2 + _NOTCH_B0 * (theta_meas + nx2 - 2.0 * ny2) + _NOTCH_NA1 * (ny1 - nx1)
        tl.store(notch_out_ptr + 0 * B + offs, theta_meas, mask=m)
        tl.store(notch_out_ptr + 1 * B + offs, nx1, mask=m)
        tl.store(notch_out_ptr + 2 * B + offs, theta_flt, mask=m)
        tl.store(notch_out_ptr + 3 * B + offs, ny1, mask=m)
    else:
        theta_flt = theta_meas
        tl.store(notch_out_ptr + 0 * B + offs, 0.0, mask=m)
        tl.store(notch_out_ptr + 1 * B + offs, 0.0, mask=m)
        tl.store(notch_out_ptr + 2 * B + offs, 0.0, mask=m)
        tl.store(notch_out_ptr + 3 * B + offs, 0.0, mask=m)

    ma0 = tl.load(ma4_in_ptr + 0 * B + offs, mask=m, other=0.0)
    ma1 = tl.load(ma4_in_ptr + 1 * B + offs, mask=m, other=0.0)
    ma2 = tl.load(ma4_in_ptr + 2 * B + offs, mask=m, other=0.0)
    tl.store(ma4_out_ptr + 0 * B + offs, theta_flt, mask=m)
    tl.store(ma4_out_ptr + 1 * B + offs, ma0, mask=m)
    tl.store(ma4_out_ptr + 2 * B + offs, ma1, mask=m)
    tl.store(ma4_out_ptr + 3 * B + offs, ma2, mask=m)
    theta_ma4 = ma_w0 * theta_flt + ma_w1 * ma0 + ma_w2 * ma1 + ma_w3 * ma2

    tl.store(fir8_out_ptr + 0 * B + offs, theta_flt, mask=m)
    for k in tl.static_range(0, 7):
        v_f8 = tl.load(fir8_in_ptr + k * B + offs, mask=m, other=0.0)
        tl.store(fir8_out_ptr + (k + 1) * B + offs, v_f8, mask=m)
    theta_old8 = tl.load(fir8_in_ptr + 7 * B + offs, mask=m, other=0.0)
    dtheta_raw = (theta_flt - theta_old8) * 125.0
    dth_iir_new = dth_iir + dth_iir_alpha * (dtheta_raw - dth_iir)
    tl.store(dth_iir_out_ptr + offs, dth_iir_new, mask=m)

    theta_dz = tl.where(
        theta_ma4 > _THETA_DZ_RAD,
        theta_ma4 - _THETA_DZ_RAD,
        tl.where(theta_ma4 < -_THETA_DZ_RAD, theta_ma4 + _THETA_DZ_RAD, 0.0),
    )
    abs_dth = tl.abs(dth_iir_new)
    dtheta_soft = tl.where(
        abs_dth <= _DTHETA_THRESH_RAD,
        0.5 * dth_iir_new,
        tl.where(dth_iir_new > 0.0, dth_iir_new - _DTHETA_OFFSET_RAD, dth_iir_new + _DTHETA_OFFSET_RAD),
    )

    alpha_meas = (libdevice.rint(tl.div_rn(al, _ENC_STEP_RAD)) * _ENC_STEP_RAD) if QUANTIZE else al
    tl.store(fir16_out_ptr + 0 * B + offs, alpha_meas, mask=m)
    for k in tl.static_range(0, 15):
        v_f16 = tl.load(fir16_in_ptr + k * B + offs, mask=m, other=0.0)
        tl.store(fir16_out_ptr + (k + 1) * B + offs, v_f16, mask=m)
    alpha_old8 = tl.load(fir16_in_ptr + 7 * B + offs, mask=m, other=0.0)
    dalpha_raw8 = (alpha_meas - alpha_old8) * 125.0
    da_iir_new = da_iir + 0.05 * (dalpha_raw8 - da_iir)
    enc_clamped = tl.minimum(tl.maximum(da_iir_new, -_DALPHA_SAT_PHYS), _DALPHA_SAT_PHYS)
    dalpha_blend = 0.75 * dal_blend_in + 0.25 * enc_clamped
    tl.store(da_iir_out_ptr + offs, da_iir_new, mask=m)

    tl.store(thdz_out_ptr + offs, theta_dz, mask=m)
    tl.store(dthsoft_out_ptr + offs, dtheta_soft, mask=m)
    tl.store(almeas_out_ptr + offs, alpha_meas, mask=m)
    tl.store(dalblend_out_ptr + offs, dalpha_blend, mask=m)

    x0, x1, x2, x3, x4, x5 = _build_inputs_dev(
        theta_dz, dtheta_soft, alpha_meas, dalpha_blend, tgt, u_int, deadzone_rad
    )
    tl.store(x_out_ptr + offs * 6 + 0, x0, mask=m)
    tl.store(x_out_ptr + offs * 6 + 1, x1, mask=m)
    tl.store(x_out_ptr + offs * 6 + 2, x2, mask=m)
    tl.store(x_out_ptr + offs * 6 + 3, x3, mask=m)
    tl.store(x_out_ptr + offs * 6 + 4, x4, mask=m)
    tl.store(x_out_ptr + offs * 6 + 5, x5, mask=m)


@triton.jit
def _furuta_step_bptt_bwd_kernel(
    state_in_ptr,
    u_q88_ptr,
    pwm_prev_in_ptr,
    ma4_out_ptr,
    dth_iir_out_ptr,
    da_iir_out_ptr,
    dalblend_out_ptr,
    tgt_ptr,
    dist_ptr,
    gain_ptr,
    b1_ptr,
    tcp_ptr,
    tcn_ptr,
    vdp_ptr,
    vdn_ptr,
    g_state_out_ptr,
    g_uprev_out_ptr,
    g_pwm_prev_out_ptr,
    g_ma4_out_ptr,
    g_fir8_out_ptr,
    g_dth_iir_out_ptr,
    g_fir16_out_ptr,
    g_da_iir_out_ptr,
    g_thdz_ptr,
    g_dthsoft_ptr,
    g_almeas_ptr,
    g_dalblend_ptr,
    g_notch_out_ptr,
    g_x_out_ptr,
    g_pwm_cmd_ptr,
    g_state_in_ptr,
    g_u_q88_ptr,
    g_pwm_prev_in_ptr,
    g_ma4_in_ptr,
    g_fir8_in_ptr,
    g_dth_iir_in_ptr,
    g_fir16_in_ptr,
    g_da_iir_in_ptr,
    g_dalblend_in_ptr,
    g_notch_in_ptr,
    B,
    deadzone_rad,
    dth_iir_alpha,
    ma_w0, ma_w1, ma_w2, ma_w3,
    ENABLE_COMP: tl.constexpr,
    QUANTIZE: tl.constexpr,
    HAS_DISTURB: tl.constexpr,
    USE_NN_NOTCH: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Exact VJP backward kernel for FurutaStepFunction (Heun 2-substep + Karnopp + filters + preproc)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B

    al0 = tl.load(state_in_ptr + offs * 4 + 0, mask=m, other=0.0)
    da0 = tl.load(state_in_ptr + offs * 4 + 1, mask=m, other=0.0)
    th0 = tl.load(state_in_ptr + offs * 4 + 2, mask=m, other=0.0)
    dth0 = tl.load(state_in_ptr + offs * 4 + 3, mask=m, other=0.0)

    u_q88 = tl.load(u_q88_ptr + offs, mask=m, other=0.0)
    pwm_prev = tl.load(pwm_prev_in_ptr + offs, mask=m, other=0.0)
    tgt = tl.load(tgt_ptr + offs, mask=m, other=0.0)
    dist = tl.load(dist_ptr + offs, mask=m, other=0.0) if HAS_DISTURB else 0.0

    gain = tl.load(gain_ptr + offs, mask=m, other=1.0)
    b1 = tl.load(b1_ptr + offs, mask=m, other=0.0025)
    tcp = tl.load(tcp_ptr + offs, mask=m, other=0.0018)
    tcn = tl.load(tcn_ptr + offs, mask=m, other=0.0018)
    vdp = tl.load(vdp_ptr + offs, mask=m, other=0.36)
    vdn = tl.load(vdn_ptr + offs, mask=m, other=0.36)

    km = _KM_BASE * gain
    b_emf = _BEMF_BASE * gain

    # Recompute actuator forward & derivatives
    u_clamped = tl.minimum(tl.maximum(u_q88, -2560.0), 2560.0)
    u_int = tl.floor(u_clamped)
    du_clamp = tl.where((u_q88 >= -2560.0) & (u_q88 <= 2560.0), 1.0, 0.0)
    pwm_raw_f = (u_int * 25.0) * (1.0 / 64.0)
    pwm_raw = tl.floor(pwm_raw_f)
    dpwm_du_int = (25.0 / 64.0) * tl.where((pwm_raw >= -1000.0) & (pwm_raw <= 1000.0), 1.0, 0.0)
    pwm_cmd = tl.minimum(tl.maximum(pwm_raw, -1000.0), 1000.0)

    if ENABLE_COMP:
        abs_u = tl.abs(pwm_cmd)
        sgn_u = tl.where(pwm_cmd > 0.0, 1.0, tl.where(pwm_cmd < 0.0, -1.0, 0.0))
        du = tl.minimum(tl.maximum(abs_u - 14.0, 0.0), 16.0)
        trans_mag = 14.0 + du * 2.875
        comp_mag = tl.where(abs_u > 30.0, abs_u + 30.0, tl.where(abs_u > 14.0, trans_mag, abs_u))
        pwm_unclamped = sgn_u * comp_mag
        pwm_applied = tl.minimum(tl.maximum(pwm_unclamped, -1000.0), 1000.0)
        dcomp_raw = tl.where(abs_u > 30.0, 1.0, tl.where(abs_u > 14.0, 2.875, 1.0))
        dcomp_dcmd = dcomp_raw * tl.where((pwm_unclamped >= -1000.0) & (pwm_unclamped <= 1000.0), 1.0, 0.0)
    else:
        pwm_applied = pwm_cmd
        dcomp_dcmd = 1.0

    pwm_eff = 0.90 * pwm_applied + 0.10 * pwm_prev
    v_motor = tl.div_rn(pwm_eff, 1000.0) * _V_MAX
    v_clamped = tl.minimum(tl.maximum(v_motor, -_V_MAX), _V_MAX)
    v_eff = tl.where(
        v_clamped > vdp, v_clamped - vdp,
        tl.where(v_clamped < -vdn, v_clamped + vdn, 0.0),
    )
    dv_eff_dv_motor = tl.where(
        ((v_clamped > vdp) | (v_clamped < -vdn)) & (v_motor >= -_V_MAX) & (v_motor <= _V_MAX),
        1.0, 0.0
    )

    # Recompute 2 Heun substeps to get exact intermediate states
    dt = 0.0005
    # Substep 0: s0 -> s1
    s0_k1_0, s0_k1_1, s0_k1_2, s0_k1_3 = _furuta_deriv_dev(da0, th0, dth0, v_eff, km, b_emf, b1, tcp, tcn, dist)
    da0_m = da0 + dt * s0_k1_1
    th0_m = th0 + dt * s0_k1_2
    dth0_m = dth0 + dt * s0_k1_3
    s0_k2_0, s0_k2_1, s0_k2_2, s0_k2_3 = _furuta_deriv_dev(da0_m, th0_m, dth0_m, v_eff, km, b_emf, b1, tcp, tcn, dist)
    al1 = al0 + 0.5 * dt * (s0_k1_0 + s0_k2_0)
    da1 = da0 + 0.5 * dt * (s0_k1_1 + s0_k2_1)
    th1 = th0 + 0.5 * dt * (s0_k1_2 + s0_k2_2)
    dth1 = dth0 + 0.5 * dt * (s0_k1_3 + s0_k2_3)

    # Substep 1: s1 -> s2
    s1_k1_0, s1_k1_1, s1_k1_2, s1_k1_3 = _furuta_deriv_dev(da1, th1, dth1, v_eff, km, b_emf, b1, tcp, tcn, dist)
    da1_m = da1 + dt * s1_k1_1
    th1_m = th1 + dt * s1_k1_2
    dth1_m = dth1 + dt * s1_k1_3
    s1_k2_0, s1_k2_1, s1_k2_2, s1_k2_3 = _furuta_deriv_dev(da1_m, th1_m, dth1_m, v_eff, km, b_emf, b1, tcp, tcn, dist)
    al2 = al1 + 0.5 * dt * (s1_k1_0 + s1_k2_0)
    da2 = da1 + 0.5 * dt * (s1_k1_1 + s1_k2_1)
    th2 = th1 + 0.5 * dt * (s1_k1_2 + s1_k2_2)
    dth2 = dth1 + 0.5 * dt * (s1_k1_3 + s1_k2_3)

    _, is_stic = _post_stiction_dev(al2, da2, th2, dth2, v_eff, km, b_emf, b1, tcp, tcn, dist)

    # --- Backward from x_q88 & cached observation outputs ---
    ma0_out = tl.load(ma4_out_ptr + 0 * B + offs, mask=m, other=0.0)
    ma1_out = tl.load(ma4_out_ptr + 1 * B + offs, mask=m, other=0.0)
    ma2_out = tl.load(ma4_out_ptr + 2 * B + offs, mask=m, other=0.0)
    ma3_out = tl.load(ma4_out_ptr + 3 * B + offs, mask=m, other=0.0)
    theta_ma4 = ma_w0 * ma0_out + ma_w1 * ma1_out + ma_w2 * ma2_out + ma_w3 * ma3_out
    dth_iir_out = tl.load(dth_iir_out_ptr + offs, mask=m, other=0.0)
    dalpha_blend = tl.load(dalblend_out_ptr + offs, mask=m, other=0.0)
    alpha_meas_val = (libdevice.rint(al2 * (1.0 / _ENC_STEP_RAD)) * _ENC_STEP_RAD) if QUANTIZE else al2
    theta_dz = tl.where(
        theta_ma4 > _THETA_DZ_RAD, theta_ma4 - _THETA_DZ_RAD,
        tl.where(theta_ma4 < -_THETA_DZ_RAD, theta_ma4 + _THETA_DZ_RAD, 0.0),
    )
    dtheta_soft = tl.where(
        tl.abs(dth_iir_out) <= _DTHETA_THRESH_RAD, 0.5 * dth_iir_out,
        tl.where(dth_iir_out > 0.0, dth_iir_out - _DTHETA_OFFSET_RAD, dth_iir_out + _DTHETA_OFFSET_RAD),
    )

    gx0 = tl.load(g_x_out_ptr + offs * 6 + 0, mask=m, other=0.0)
    gx1 = tl.load(g_x_out_ptr + offs * 6 + 1, mask=m, other=0.0)
    gx2 = tl.load(g_x_out_ptr + offs * 6 + 2, mask=m, other=0.0)
    gx3 = tl.load(g_x_out_ptr + offs * 6 + 3, mask=m, other=0.0)
    gx4 = tl.load(g_x_out_ptr + offs * 6 + 4, mask=m, other=0.0)
    gx5 = tl.load(g_x_out_ptr + offs * 6 + 5, mask=m, other=0.0)

    # Grad through build_nn_inputs_q88
    th_q16_f = (theta_dz * _Q16_SCALE) * (1.0 / 32.0)
    g_thdz = tl.load(g_thdz_ptr + offs, mask=m, other=0.0) + gx0 * 2048.0 * tl.where((th_q16_f >= -32768.0) & (th_q16_f <= 32767.0), 1.0, 0.0)

    dth_q16_f = (dtheta_soft * _Q16_SCALE) * (1.0 / 256.0)
    g_dthsoft = tl.load(g_dthsoft_ptr + offs, mask=m, other=0.0) + gx1 * 256.0 * tl.where((dth_q16_f >= -32768.0) & (dth_q16_f <= 32767.0), 1.0, 0.0)

    da_ctrl_f = (dalpha_blend * _CTRL_Q16_PER_RAD) * (1.0 / 64.0)
    g_dalblend = tl.load(g_dalblend_ptr + offs, mask=m, other=0.0) + gx3 * 266.24 * tl.where((da_ctrl_f >= -32768.0) & (da_ctrl_f <= 32767.0), 1.0, 0.0)

    # Grad through u_prev_q88 out
    g_uprev_out = tl.load(g_uprev_out_ptr + offs, mask=m, other=0.0) + gx5 * tl.where((u_int >= -2560.0) & (u_int <= 2560.0), 1.0, 0.0)

    # Grad through alpha_err_dz
    ea_phys = alpha_meas_val - tgt
    dz_active = deadzone_rad > 0.0
    ea_dz = tl.where(
        dz_active & (ea_phys > deadzone_rad),
        ea_phys - deadzone_rad,
        tl.where(
            dz_active & (ea_phys < -deadzone_rad),
            ea_phys + deadzone_rad,
            ea_phys * tl.where(dz_active, 0.0, 1.0),
        ),
    )
    dea_mask = tl.where((~dz_active) | (ea_phys > deadzone_rad) | (ea_phys < -deadzone_rad), 1.0, 0.0)
    ea_ctrl_q16 = ea_dz * _CTRL_Q16_PER_RAD
    ea_c_clamped = tl.floor(tl.minimum(tl.maximum(ea_ctrl_q16, -8922.0), 8922.0))
    ea_c_shifted = ea_c_clamped * (1.0 / 16.0)
    ea_f_shifted = ea_ctrl_q16 * (1.0 / 4.0)
    g_ea_dz = (
        gx2 * 1064.96 * tl.where((ea_ctrl_q16 >= -8922.0) & (ea_ctrl_q16 <= 8922.0) & (ea_c_shifted >= -32768.0) & (ea_c_shifted <= 32767.0), 1.0, 0.0)
        + gx4 * 4259.84 * tl.where((ea_f_shifted >= -1024.0) & (ea_f_shifted <= 1024.0), 1.0, 0.0)
    )
    g_almeas = tl.load(g_almeas_ptr + offs, mask=m, other=0.0) + g_ea_dz * dea_mask

    # Grad through sensor filters
    # 1. alpha 8-Tap FIR + 0.05 IIR + ±13.46 sat + 0-Lag 0.25 IIR blend
    da_iir_out_val = tl.load(da_iir_out_ptr + offs, mask=m, other=0.0)
    enc_in_range = tl.where((da_iir_out_val >= -_DALPHA_SAT_PHYS) & (da_iir_out_val <= _DALPHA_SAT_PHYS), 1.0, 0.0)
    g_da_iir_out_tot = tl.load(g_da_iir_out_ptr + offs, mask=m, other=0.0) + 0.25 * g_dalblend * enc_in_range
    g_dalblend_in = 0.75 * g_dalblend
    g_da_iir_in = 0.95 * g_da_iir_out_tot
    g_da_raw8 = 0.05 * g_da_iir_out_tot
    g_almeas = g_almeas + 125.0 * g_da_raw8 + tl.load(g_fir16_out_ptr + 0 * B + offs, mask=m, other=0.0)
    for k in tl.static_range(0, 15):
        gf16 = tl.load(g_fir16_out_ptr + (k + 1) * B + offs, mask=m, other=0.0)
        if k == 7:
            gf16 = gf16 - 125.0 * g_da_raw8
        tl.store(g_fir16_in_ptr + k * B + offs, gf16, mask=m)
    tl.store(g_fir16_in_ptr + 15 * B + offs, 0.0, mask=m)
    tl.store(g_da_iir_in_ptr + offs, g_da_iir_in, mask=m)
    tl.store(g_dalblend_in_ptr + offs, g_dalblend_in, mask=m)

    # 2. theta Notch + MA4 + FIR8 + IIR + soft + deadzone
    g_theta_ma4 = g_thdz * tl.where((theta_ma4 > _THETA_DZ_RAD) | (theta_ma4 < -_THETA_DZ_RAD), 1.0, 0.0)
    g_dth_iir_out_tot = tl.load(g_dth_iir_out_ptr + offs, mask=m, other=0.0) + g_dthsoft * tl.where(tl.abs(dth_iir_out) <= _DTHETA_THRESH_RAD, 0.5, 1.0)
    g_dth_iir_in = (1.0 - dth_iir_alpha) * g_dth_iir_out_tot
    g_dtheta_raw = dth_iir_alpha * g_dth_iir_out_tot

    g_theta_flt = (
        ma_w0 * g_theta_ma4
        + 125.0 * g_dtheta_raw
        + tl.load(g_ma4_out_ptr + 0 * B + offs, mask=m, other=0.0)
        + tl.load(g_fir8_out_ptr + 0 * B + offs, mask=m, other=0.0)
    )
    if USE_NN_NOTCH:
        g_y_tot = g_theta_flt + tl.load(g_notch_out_ptr + 2 * B + offs, mask=m, other=0.0)
        g_thmeas = tl.load(g_notch_out_ptr + 0 * B + offs, mask=m, other=0.0) + _NOTCH_B0 * g_y_tot
        tl.store(g_notch_in_ptr + 0 * B + offs, tl.load(g_notch_out_ptr + 1 * B + offs, mask=m, other=0.0) - _NOTCH_NA1 * g_y_tot, mask=m)
        tl.store(g_notch_in_ptr + 1 * B + offs, _NOTCH_B0 * g_y_tot, mask=m)
        tl.store(g_notch_in_ptr + 2 * B + offs, tl.load(g_notch_out_ptr + 3 * B + offs, mask=m, other=0.0) + _NOTCH_NA1 * g_y_tot, mask=m)
        tl.store(g_notch_in_ptr + 3 * B + offs, (1.0 - 2.0 * _NOTCH_B0) * g_y_tot, mask=m)
    else:
        g_thmeas = g_theta_flt
        tl.store(g_notch_in_ptr + 0 * B + offs, 0.0, mask=m)
        tl.store(g_notch_in_ptr + 1 * B + offs, 0.0, mask=m)
        tl.store(g_notch_in_ptr + 2 * B + offs, 0.0, mask=m)
        tl.store(g_notch_in_ptr + 3 * B + offs, 0.0, mask=m)
    tl.store(g_ma4_in_ptr + 0 * B + offs, ma_w1 * g_theta_ma4 + tl.load(g_ma4_out_ptr + 1 * B + offs, mask=m, other=0.0), mask=m)
    tl.store(g_ma4_in_ptr + 1 * B + offs, ma_w2 * g_theta_ma4 + tl.load(g_ma4_out_ptr + 2 * B + offs, mask=m, other=0.0), mask=m)
    tl.store(g_ma4_in_ptr + 2 * B + offs, ma_w3 * g_theta_ma4 + tl.load(g_ma4_out_ptr + 3 * B + offs, mask=m, other=0.0), mask=m)
    tl.store(g_ma4_in_ptr + 3 * B + offs, 0.0, mask=m)

    for k in tl.static_range(0, 7):
        gf8 = tl.load(g_fir8_out_ptr + (k + 1) * B + offs, mask=m, other=0.0)
        tl.store(g_fir8_in_ptr + k * B + offs, gf8, mask=m)
    tl.store(g_fir8_in_ptr + 7 * B + offs, -125.0 * g_dtheta_raw, mask=m)
    tl.store(g_dth_iir_in_ptr + offs, g_dth_iir_in, mask=m)

    # --- Backward from state_out ---
    g_al = tl.load(g_state_out_ptr + offs * 4 + 0, mask=m, other=0.0) + g_almeas
    g_da = tl.load(g_state_out_ptr + offs * 4 + 1, mask=m, other=0.0)
    g_th = tl.load(g_state_out_ptr + offs * 4 + 2, mask=m, other=0.0) + g_thmeas
    g_dth = tl.load(g_state_out_ptr + offs * 4 + 3, mask=m, other=0.0)

    # Karnopp stiction latch VJP
    g_da = tl.where(is_stic, 0.0, g_da)

    # Reverse Heun substep 1: s1 -> s2
    g_k2_0 = 0.5 * dt * g_al
    g_k2_1 = 0.5 * dt * g_da
    g_k2_2 = 0.5 * dt * g_th
    g_k2_3 = 0.5 * dt * g_dth
    g_da1m, g_th1m, g_dth1m, g_v_s1b = _furuta_deriv_vjp_dev(
        da1_m, th1_m, dth1_m, v_eff, km, b_emf, b1, tcp, tcn, dist,
        g_k2_0, g_k2_1, g_k2_2, g_k2_3,
    )
    g_k1_0 = 0.5 * dt * g_al
    g_k1_1 = 0.5 * dt * g_da + dt * g_da1m
    g_k1_2 = 0.5 * dt * g_th + dt * g_th1m
    g_k1_3 = 0.5 * dt * g_dth + dt * g_dth1m
    g_da1a, g_th1a, g_dth1a, g_v_s1a = _furuta_deriv_vjp_dev(
        da1, th1, dth1, v_eff, km, b_emf, b1, tcp, tcn, dist,
        g_k1_0, g_k1_1, g_k1_2, g_k1_3,
    )
    g_da = g_da + g_da1m + g_da1a
    g_th = g_th + g_th1m + g_th1a
    g_dth = g_dth + g_dth1m + g_dth1a

    # Reverse Heun substep 0: s0 -> s1
    g_k2_0 = 0.5 * dt * g_al
    g_k2_1 = 0.5 * dt * g_da
    g_k2_2 = 0.5 * dt * g_th
    g_k2_3 = 0.5 * dt * g_dth
    g_da0m, g_th0m, g_dth0m, g_v_s0b = _furuta_deriv_vjp_dev(
        da0_m, th0_m, dth0_m, v_eff, km, b_emf, b1, tcp, tcn, dist,
        g_k2_0, g_k2_1, g_k2_2, g_k2_3,
    )
    g_k1_0 = 0.5 * dt * g_al
    g_k1_1 = 0.5 * dt * g_da + dt * g_da0m
    g_k1_2 = 0.5 * dt * g_th + dt * g_th0m
    g_k1_3 = 0.5 * dt * g_dth + dt * g_dth0m
    g_da0a, g_th0a, g_dth0a, g_v_s0a = _furuta_deriv_vjp_dev(
        da0, th0, dth0, v_eff, km, b_emf, b1, tcp, tcn, dist,
        g_k1_0, g_k1_1, g_k1_2, g_k1_3,
    )
    g_da = g_da + g_da0m + g_da0a
    g_th = g_th + g_th0m + g_th0a
    g_dth = g_dth + g_dth0m + g_dth0a

    tl.store(g_state_in_ptr + offs * 4 + 0, g_al, mask=m)
    tl.store(g_state_in_ptr + offs * 4 + 1, g_da, mask=m)
    tl.store(g_state_in_ptr + offs * 4 + 2, g_th, mask=m)
    tl.store(g_state_in_ptr + offs * 4 + 3, g_dth, mask=m)

    # Reverse actuator
    g_veff_tot = g_v_s1b + g_v_s1a + g_v_s0b + g_v_s0a
    g_vmotor = g_veff_tot * dv_eff_dv_motor
    g_pwmeff = g_vmotor * (_V_MAX * 0.001)
    g_pwmapplied = 0.90 * g_pwmeff + tl.load(g_pwm_prev_out_ptr + offs, mask=m, other=0.0)
    g_pwmprev_in = 0.10 * g_pwmeff
    g_pwmcmd = tl.load(g_pwm_cmd_ptr + offs, mask=m, other=0.0) + g_pwmapplied * dcomp_dcmd
    g_u_q88 = (g_uprev_out + g_pwmcmd * dpwm_du_int) * du_clamp

    tl.store(g_u_q88_ptr + offs, g_u_q88, mask=m)
    tl.store(g_pwm_prev_in_ptr + offs, g_pwmprev_in, mask=m)


class FurutaStepFunction(torch.autograd.Function):
    """Differentiable 1ms Furuta step (Heun 2-substep + Karnopp + sensor filters + Q8.8 preproc)."""

    @staticmethod
    def forward(
        ctx,
        state_in: torch.Tensor,
        u_q88: torch.Tensor,
        pwm_prev_in: torch.Tensor,
        ma4_in: torch.Tensor,
        fir8_in: torch.Tensor,
        dth_iir_in: torch.Tensor,
        fir16_in: torch.Tensor,
        da_iir_in: torch.Tensor,
        dalblend_in: torch.Tensor,
        notch_in: torch.Tensor,
        tgt: torch.Tensor,
        dist: Optional[torch.Tensor],
        gain: torch.Tensor,
        b1: torch.Tensor,
        tcp: torch.Tensor,
        tcn: torch.Tensor,
        vdp: torch.Tensor,
        vdn: torch.Tensor,
        zbias: torch.Tensor,
        deadzone_rad: float,
        dth_iir_alpha: float,
        ma_weights: Tuple[float, float, float, float],
        enable_comp: bool,
        quantize: bool,
        use_nn_notch: bool,
    ):
        B = state_in.shape[0]
        dev = state_in.device

        state_out = torch.empty_like(state_in)
        u_prev_out = torch.empty_like(u_q88)
        pwm_prev_out = torch.empty_like(pwm_prev_in)
        ma4_out = torch.empty_like(ma4_in)
        fir8_out = torch.empty_like(fir8_in)
        dth_iir_out = torch.empty_like(dth_iir_in)
        fir16_out = torch.empty_like(fir16_in)
        da_iir_out = torch.empty_like(da_iir_in)
        thdz_out = torch.empty(B, device=dev, dtype=torch.float32)
        dthsoft_out = torch.empty(B, device=dev, dtype=torch.float32)
        almeas_out = torch.empty(B, device=dev, dtype=torch.float32)
        dalblend_out = torch.empty(B, device=dev, dtype=torch.float32)
        notch_out = torch.empty_like(notch_in)
        x_out = torch.empty((B, 6), device=dev, dtype=torch.float32)
        pwm_cmd = torch.empty(B, device=dev, dtype=torch.float32)

        has_dist = dist is not None
        dist_t = dist if has_dist else u_q88  # unused when HAS_DISTURB=False

        BLOCK_B = 64
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _furuta_step_bptt_fwd_kernel[grid](
            state_in, u_q88, pwm_prev_in,
            ma4_in, fir8_in, dth_iir_in, fir16_in, da_iir_in, dalblend_in, notch_in,
            tgt, dist_t, gain, b1, tcp, tcn, vdp, vdn, zbias,
            state_out, u_prev_out, pwm_prev_out,
            ma4_out, fir8_out, dth_iir_out, fir16_out, da_iir_out,
            thdz_out, dthsoft_out, almeas_out, dalblend_out, notch_out,
            x_out, pwm_cmd,
            B, float(deadzone_rad), float(dth_iir_alpha),
            float(ma_weights[0]), float(ma_weights[1]), float(ma_weights[2]), float(ma_weights[3]),
            ENABLE_COMP=enable_comp, QUANTIZE=quantize, HAS_DISTURB=has_dist,
            USE_NN_NOTCH=bool(use_nn_notch), BLOCK_B=BLOCK_B,
        )

        ctx.deadzone_rad = float(deadzone_rad)
        ctx.dth_iir_alpha = float(dth_iir_alpha)
        ctx.ma_weights = ma_weights
        ctx.enable_comp = enable_comp
        ctx.quantize = quantize
        ctx.has_dist = has_dist
        ctx.use_nn_notch = bool(use_nn_notch)
        ctx.save_for_backward(
            state_in, u_q88, pwm_prev_in, ma4_out, dth_iir_out, da_iir_out, dalblend_out,
            tgt, dist_t, gain, b1, tcp, tcn, vdp, vdn,
        )
        return (
            state_out, u_prev_out, pwm_prev_out,
            ma4_out, fir8_out, dth_iir_out, fir16_out, da_iir_out,
            thdz_out, dthsoft_out, almeas_out, dalblend_out, notch_out,
            x_out, pwm_cmd,
        )

    @staticmethod
    def backward(
        ctx,
        g_state_out, g_uprev_out, g_pwm_prev_out,
        g_ma4_out, g_fir8_out, g_dth_iir_out, g_fir16_out, g_da_iir_out,
        g_thdz, g_dthsoft, g_almeas, g_dalblend, g_notch_out,
        g_x_out, g_pwm_cmd,
    ):
        (
            state_in, u_q88, pwm_prev_in, ma4_out, dth_iir_out, da_iir_out, dalblend_out,
            tgt, dist_t, gain, b1, tcp, tcn, vdp, vdn,
        ) = ctx.saved_tensors
        B = state_in.shape[0]
        dev = state_in.device

        def z_or(t, like):
            return t.contiguous() if t is not None else torch.zeros_like(like)

        zeros_b = torch.zeros(B, device=dev, dtype=torch.float32)
        g_state_out_c = z_or(g_state_out, state_in)
        g_uprev_c = g_uprev_out.contiguous() if g_uprev_out is not None else zeros_b
        g_pp_c = g_pwm_prev_out.contiguous() if g_pwm_prev_out is not None else zeros_b
        g_ma4_c = z_or(g_ma4_out, ma4_out)
        g_fir8_c = g_fir8_out.contiguous() if g_fir8_out is not None else torch.zeros((8, B), device=dev, dtype=torch.float32)
        g_dthiir_c = g_dth_iir_out.contiguous() if g_dth_iir_out is not None else zeros_b
        g_fir16_c = g_fir16_out.contiguous() if g_fir16_out is not None else torch.zeros((16, B), device=dev, dtype=torch.float32)
        g_daiir_c = g_da_iir_out.contiguous() if g_da_iir_out is not None else zeros_b
        g_thdz_c = g_thdz.contiguous() if g_thdz is not None else zeros_b
        g_dthsoft_c = g_dthsoft.contiguous() if g_dthsoft is not None else zeros_b
        g_almeas_c = g_almeas.contiguous() if g_almeas is not None else zeros_b
        g_dalblend_c = g_dalblend.contiguous() if g_dalblend is not None else zeros_b
        g_notch_c = g_notch_out.contiguous() if g_notch_out is not None else torch.zeros((4, B), device=dev, dtype=torch.float32)
        g_x_c = g_x_out.contiguous() if g_x_out is not None else torch.zeros((B, 6), device=dev, dtype=torch.float32)
        g_pwmcmd_c = g_pwm_cmd.contiguous() if g_pwm_cmd is not None else zeros_b

        g_state_in = torch.empty_like(state_in)
        g_u_q88 = torch.empty_like(u_q88)
        g_pwm_prev_in = torch.empty_like(pwm_prev_in)
        g_ma4_in = torch.empty_like(ma4_out)
        g_fir8_in = torch.empty((8, B), device=dev, dtype=torch.float32)
        g_dth_iir_in = torch.empty_like(dth_iir_out)
        g_fir16_in = torch.empty((16, B), device=dev, dtype=torch.float32)
        g_da_iir_in = torch.empty_like(da_iir_out)
        g_dalblend_in = torch.empty_like(dalblend_out)
        g_notch_in = torch.empty((4, B), device=dev, dtype=torch.float32)

        BLOCK_B = 64
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _furuta_step_bptt_bwd_kernel[grid](
            state_in, u_q88, pwm_prev_in, ma4_out, dth_iir_out, da_iir_out, dalblend_out,
            tgt, dist_t, gain, b1, tcp, tcn, vdp, vdn,
            g_state_out_c, g_uprev_c, g_pp_c,
            g_ma4_c, g_fir8_c, g_dthiir_c, g_fir16_c, g_daiir_c,
            g_thdz_c, g_dthsoft_c, g_almeas_c, g_dalblend_c, g_notch_c, g_x_c, g_pwmcmd_c,
            g_state_in, g_u_q88, g_pwm_prev_in,
            g_ma4_in, g_fir8_in, g_dth_iir_in, g_fir16_in, g_da_iir_in, g_dalblend_in, g_notch_in,
            B, ctx.deadzone_rad, ctx.dth_iir_alpha,
            float(ctx.ma_weights[0]), float(ctx.ma_weights[1]), float(ctx.ma_weights[2]), float(ctx.ma_weights[3]),
            ENABLE_COMP=ctx.enable_comp, QUANTIZE=ctx.quantize, HAS_DISTURB=ctx.has_dist,
            USE_NN_NOTCH=ctx.use_nn_notch, BLOCK_B=BLOCK_B,
        )

        return (
            g_state_in, g_u_q88, g_pwm_prev_in,
            g_ma4_in, g_fir8_in, g_dth_iir_in, g_fir16_in, g_da_iir_in, g_dalblend_in, g_notch_in,
            None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None,
        )


# =============================================================================
# 5. Fused BPTT Step Loss Function (compute_bptt_step_loss)
# =============================================================================

@triton.jit
def _bptt_step_loss_fwd_kernel(
    state_ptr,
    tgt_ptr,
    u_ptr,
    uprev_ptr,
    uexp_ptr,
    loss_vec_ptr,
    B,
    w_dagger,
    lock_w,
    smooth_w,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B

    al = tl.load(state_ptr + offs * 4 + 0, mask=m, other=0.0)
    da = tl.load(state_ptr + offs * 4 + 1, mask=m, other=0.0)
    th = tl.load(state_ptr + offs * 4 + 2, mask=m, other=0.0)
    dth = tl.load(state_ptr + offs * 4 + 3, mask=m, other=0.0)
    tgt = tl.load(tgt_ptr + offs, mask=m, other=0.0)
    u = tl.load(u_ptr + offs, mask=m, other=0.0)
    uprev = tl.load(uprev_ptr + offs, mask=m, other=0.0)
    uexp = tl.load(uexp_ptr + offs, mask=m, other=0.0)

    lam = 0.6871
    ea = al - tgt
    z1 = ea + lam * th
    z2 = da + lam * dth
    v_des_flat = -0.64 * libdevice.tanh(1.8 * z1)

    th_excess = tl.maximum(tl.abs(th) - 0.14, 0.0)
    loss_manifold = (
        6.5 * (th * th)
        + 2.4 * ((z2 - v_des_flat) * (z2 - v_des_flat))
        + 1.5 * (z1 * z1)
        + 220.0 * (th_excess * th_excess)
    )

    u_exp_pwm = uexp * (1000.0 / 2560.0)
    arm_gate = tl.exp(-(ea * (1.0 / 0.14)) * (ea * (1.0 / 0.14)) - (da * (1.0 / 0.14)) * (da * (1.0 / 0.14)))
    pole_gate = tl.exp(-(th * (1.0 / 0.024)) * (th * (1.0 / 0.024)) - (dth * (1.0 / 0.24)) * (dth * (1.0 / 0.24)))
    net_torque_gate = tl.exp(-(u_exp_pwm * (1.0 / 24.0)) * (u_exp_pwm * (1.0 / 24.0)))
    dock_gate_4d = arm_gate * pole_gate * net_torque_gate

    u_pwm = u * (1000.0 / 2560.0)
    abs_u_sm = tl.sqrt(u_pwm * u_pwm + 0.5)
    prob_violate = tl.sigmoid((abs_u_sm - 12.0) * (1.0 / 1.2))
    excess_pwm = tl.maximum(abs_u_sm - 12.0, 0.0) * 0.1
    loss_lock = dock_gate_4d * lock_w * (prob_violate + 0.35 * (excess_pwm * excess_pwm))

    w_dag_eff = w_dagger * (1.0 - 0.72 * dock_gate_4d)
    du_exp = (u - uexp) * (1.0 / 256.0)
    du_sm = (u - uprev) * (1.0 / 256.0)
    loss_dagger = w_dag_eff * (du_exp * du_exp)
    loss_smooth = smooth_w * (du_sm * du_sm)

    tl.store(loss_vec_ptr + offs, loss_manifold + loss_lock + loss_smooth + loss_dagger, mask=m)


@triton.jit
def _bptt_step_loss_bwd_kernel(
    state_ptr,
    tgt_ptr,
    u_ptr,
    uprev_ptr,
    uexp_ptr,
    grad_out_ptr,
    g_state_ptr,
    g_u_ptr,
    g_uprev_ptr,
    B,
    w_dagger,
    lock_w,
    smooth_w,
    inv_B_scale,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B

    g_out = tl.load(grad_out_ptr) * inv_B_scale
    al = tl.load(state_ptr + offs * 4 + 0, mask=m, other=0.0)
    da = tl.load(state_ptr + offs * 4 + 1, mask=m, other=0.0)
    th = tl.load(state_ptr + offs * 4 + 2, mask=m, other=0.0)
    dth = tl.load(state_ptr + offs * 4 + 3, mask=m, other=0.0)
    tgt = tl.load(tgt_ptr + offs, mask=m, other=0.0)
    u = tl.load(u_ptr + offs, mask=m, other=0.0)
    uprev = tl.load(uprev_ptr + offs, mask=m, other=0.0)
    uexp = tl.load(uexp_ptr + offs, mask=m, other=0.0)

    lam = 0.6871
    ea = al - tgt
    z1 = ea + lam * th
    z2 = da + lam * dth
    v_des_flat = -0.64 * libdevice.tanh(1.8 * z1)

    # Note: v_des_flat is detached in compute_bptt_step_loss!
    gz1 = 3.0 * z1
    gz2 = 4.8 * (z2 - v_des_flat)
    abs_th = tl.abs(th)
    sgn_th = tl.where(th > 0.0, 1.0, tl.where(th < 0.0, -1.0, 0.0))
    th_excess = tl.maximum(abs_th - 0.14, 0.0)

    g_al = gz1
    g_da = gz2
    g_th = 13.0 * th + lam * gz1 + 440.0 * th_excess * sgn_th
    g_dth = lam * gz2

    u_exp_pwm = uexp * (1000.0 / 2560.0)
    arm_gate = tl.exp(-(ea * (1.0 / 0.14)) * (ea * (1.0 / 0.14)) - (da * (1.0 / 0.14)) * (da * (1.0 / 0.14)))
    pole_gate = tl.exp(-(th * (1.0 / 0.024)) * (th * (1.0 / 0.024)) - (dth * (1.0 / 0.24)) * (dth * (1.0 / 0.24)))
    net_torque_gate = tl.exp(-(u_exp_pwm * (1.0 / 24.0)) * (u_exp_pwm * (1.0 / 24.0)))
    dock_gate_4d = (arm_gate * pole_gate * net_torque_gate)  # detached

    u_pwm = u * (1000.0 / 2560.0)
    abs_u_sm = tl.sqrt(u_pwm * u_pwm + 0.5)
    sig = tl.sigmoid((abs_u_sm - 12.0) * (1.0 / 1.2))
    excess_pos = tl.maximum(abs_u_sm - 12.0, 0.0)
    dlock_dabs = sig * (1.0 - sig) * (1.0 / 1.2) + 0.007 * excess_pos
    dlock_du = dock_gate_4d * lock_w * dlock_dabs * (u_pwm / abs_u_sm) * (1000.0 / 2560.0)

    inv256_sq = 1.0 / 65536.0
    w_dag_eff = w_dagger * (1.0 - 0.72 * dock_gate_4d)
    g_dag_u = 2.0 * w_dag_eff * (u - uexp) * inv256_sq
    g_sm_u = 2.0 * smooth_w * (u - uprev) * inv256_sq

    g_u = dlock_du + g_dag_u + g_sm_u
    g_uprev = -g_sm_u

    tl.store(g_state_ptr + offs * 4 + 0, g_al * g_out, mask=m)
    tl.store(g_state_ptr + offs * 4 + 1, g_da * g_out, mask=m)
    tl.store(g_state_ptr + offs * 4 + 2, g_th * g_out, mask=m)
    tl.store(g_state_ptr + offs * 4 + 3, g_dth * g_out, mask=m)
    tl.store(g_u_ptr + offs, g_u * g_out, mask=m)
    tl.store(g_uprev_ptr + offs, g_uprev * g_out, mask=m)


class BpttStepLossFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        state: torch.Tensor,
        tgt: torch.Tensor,
        u_q88: torch.Tensor,
        u_prev: torch.Tensor,
        u_exp: torch.Tensor,
        w_dagger: float,
        lock_w: float,
        smooth_w: float,
        step_scale: float = 1.0,
    ) -> torch.Tensor:
        B = state.shape[0]
        loss_vec = torch.empty(B, device=state.device, dtype=torch.float32)
        BLOCK_B = 64
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _bptt_step_loss_fwd_kernel[grid](
            state, tgt, u_q88, u_prev, u_exp, loss_vec,
            B, float(w_dagger), float(lock_w), float(smooth_w), BLOCK_B=BLOCK_B,
        )
        ctx.w_dagger = float(w_dagger)
        ctx.lock_w = float(lock_w)
        ctx.smooth_w = float(smooth_w)
        ctx.step_scale = float(step_scale)
        ctx.save_for_backward(state, tgt, u_q88, u_prev, u_exp)
        return loss_vec.mean() * float(step_scale)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        state, tgt, u_q88, u_prev, u_exp = ctx.saved_tensors
        B = state.shape[0]
        g_state = torch.empty_like(state)
        g_u = torch.empty_like(u_q88)
        g_uprev = torch.empty_like(u_prev)
        BLOCK_B = 64
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _bptt_step_loss_bwd_kernel[grid](
            state, tgt, u_q88, u_prev, u_exp, grad_out,
            g_state, g_u, g_uprev,
            B, ctx.w_dagger, ctx.lock_w, ctx.smooth_w, ctx.step_scale / float(B),
            BLOCK_B=BLOCK_B,
        )
        return g_state, None, g_u, g_uprev, None, None, None, None, None


# =============================================================================
# 6. Single-Launch Multi-Step Closed-Loop Rollout Kernels (MLP & Expert)
# =============================================================================

@triton.jit
def _rollout_mlp_q88_kernel(
    init_state_ptr,
    init_uprev_ptr,
    init_pwmp_ptr,
    init_ma4_ptr,
    init_fir8_ptr,
    init_dth_iir_ptr,
    init_fir16_ptr,
    init_da_iir_ptr,
    init_dal_blend_ptr,
    init_notch_ptr,
    gain_ptr,
    b1p_ptr,
    tcp_ptr,
    tcn_ptr,
    vdp_ptr,
    vdn_ptr,
    zbias_ptr,
    targets_ptr,
    disturbs_ptr,
    th_noise_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    w3_ptr,
    b3_ptr,
    x_scale_ptr,
    out_scale_ptr,
    th_rec_ptr,
    al_rec_ptr,
    pwm_rec_ptr,
    xs_rec_ptr,
    states_rec_ptr,
    final_state_ptr,
    B,
    T,
    deadzone_rad,
    dth_iir_alpha,
    ma_w0, ma_w1, ma_w2, ma_w3,
    ENABLE_COMP: tl.constexpr,
    QUANTIZE: tl.constexpr,
    HAS_TARGETS: tl.constexpr,
    HAS_DISTURB: tl.constexpr,
    HAS_TH_NOISE: tl.constexpr,
    USE_NN_NOTCH: tl.constexpr,
    HAS_X_SCALE: tl.constexpr,
    HAS_OUT_SCALE: tl.constexpr,
    REC_DEG_PWM: tl.constexpr,
    REC_STATES_XS: tl.constexpr,
    IS_RK4: tl.constexpr,
):
    """Runs all T closed-loop 1ms steps for env pid=0..B-1 in ONE Triton kernel launch."""
    pid = tl.program_id(0)
    offs8 = tl.arange(0, 8)
    offs32 = tl.arange(0, 32)

    # Load MLP weights ONCE into CTA registers
    w1 = tl.load(w1_ptr + offs32[:, None] * 8 + offs8[None, :]).to(tl.int64)
    b1_nn = tl.load(b1_ptr + offs32).to(tl.int64)
    w2 = tl.load(w2_ptr + offs32[:, None] * 32 + offs32[None, :]).to(tl.int64)
    b2_nn = tl.load(b2_ptr + offs32).to(tl.int64)
    w3 = tl.load(w3_ptr + offs32).to(tl.int64)
    b3_nn = tl.load(b3_ptr).to(tl.int64)

    xs0 = tl.load(x_scale_ptr + pid * 6 + 0) if HAS_X_SCALE else 1.0
    xs1 = tl.load(x_scale_ptr + pid * 6 + 1) if HAS_X_SCALE else 1.0
    xs2 = tl.load(x_scale_ptr + pid * 6 + 2) if HAS_X_SCALE else 1.0
    xs3 = tl.load(x_scale_ptr + pid * 6 + 3) if HAS_X_SCALE else 1.0
    xs4 = tl.load(x_scale_ptr + pid * 6 + 4) if HAS_X_SCALE else 1.0
    xs5 = tl.load(x_scale_ptr + pid * 6 + 5) if HAS_X_SCALE else 1.0
    g_out = tl.load(out_scale_ptr + pid) if HAS_OUT_SCALE else 1.0

    # Load env state & params into scalar registers
    al = tl.load(init_state_ptr + pid * 4 + 0)
    da = tl.load(init_state_ptr + pid * 4 + 1)
    th = tl.load(init_state_ptr + pid * 4 + 2)
    dth = tl.load(init_state_ptr + pid * 4 + 3)
    u_prev_q88 = tl.load(init_uprev_ptr + pid)
    pwm_prev = tl.load(init_pwmp_ptr + pid)
    dth_iir = tl.load(init_dth_iir_ptr + pid)
    da_iir = tl.load(init_da_iir_ptr + pid)
    dalpha_blend = tl.load(init_dal_blend_ptr + pid)
    nx1 = tl.load(init_notch_ptr + 0 * B + pid)
    nx2 = tl.load(init_notch_ptr + 1 * B + pid)
    ny1 = tl.load(init_notch_ptr + 2 * B + pid)
    ny2 = tl.load(init_notch_ptr + 3 * B + pid)

    gain = tl.load(gain_ptr + pid)
    b1_p = tl.load(b1p_ptr + pid)
    tcp = tl.load(tcp_ptr + pid)
    tcn = tl.load(tcn_ptr + pid)
    vdp = tl.load(vdp_ptr + pid)
    vdn = tl.load(vdn_ptr + pid)
    zbias = tl.load(zbias_ptr + pid)

    km = _KM_BASE * gain
    b_emf = _BEMF_BASE * gain

    # Sensor history registers (0 = newest)
    m0 = tl.load(init_ma4_ptr + 0 * B + pid)
    m1 = tl.load(init_ma4_ptr + 1 * B + pid)
    m2 = tl.load(init_ma4_ptr + 2 * B + pid)
    m3 = tl.load(init_ma4_ptr + 3 * B + pid)

    t0 = tl.load(init_fir8_ptr + 0 * B + pid)
    t1 = tl.load(init_fir8_ptr + 1 * B + pid)
    t2 = tl.load(init_fir8_ptr + 2 * B + pid)
    t3 = tl.load(init_fir8_ptr + 3 * B + pid)
    t4 = tl.load(init_fir8_ptr + 4 * B + pid)
    t5 = tl.load(init_fir8_ptr + 5 * B + pid)
    t6 = tl.load(init_fir8_ptr + 6 * B + pid)
    t7 = tl.load(init_fir8_ptr + 7 * B + pid)

    a0 = tl.load(init_fir16_ptr + 0 * B + pid)
    a1 = tl.load(init_fir16_ptr + 1 * B + pid)
    a2 = tl.load(init_fir16_ptr + 2 * B + pid)
    a3 = tl.load(init_fir16_ptr + 3 * B + pid)
    a4 = tl.load(init_fir16_ptr + 4 * B + pid)
    a5 = tl.load(init_fir16_ptr + 5 * B + pid)
    a6 = tl.load(init_fir16_ptr + 6 * B + pid)
    a7 = tl.load(init_fir16_ptr + 7 * B + pid)
    a8 = tl.load(init_fir16_ptr + 8 * B + pid)
    a9 = tl.load(init_fir16_ptr + 9 * B + pid)
    a10 = tl.load(init_fir16_ptr + 10 * B + pid)
    a11 = tl.load(init_fir16_ptr + 11 * B + pid)
    a12 = tl.load(init_fir16_ptr + 12 * B + pid)
    a13 = tl.load(init_fir16_ptr + 13 * B + pid)
    a14 = tl.load(init_fir16_ptr + 14 * B + pid)
    a15 = tl.load(init_fir16_ptr + 15 * B + pid)

    # Initial cached obs scalars (matching env.reset() -> get_observation())
    theta_ma4_cur = ma_w0 * m0 + ma_w1 * m1 + ma_w2 * m2 + ma_w3 * m3
    theta_dz = tl.where(
        theta_ma4_cur > _THETA_DZ_RAD, theta_ma4_cur - _THETA_DZ_RAD,
        tl.where(theta_ma4_cur < -_THETA_DZ_RAD, theta_ma4_cur + _THETA_DZ_RAD, 0.0),
    )
    dtheta_soft = tl.where(
        tl.abs(dth_iir) <= _DTHETA_THRESH_RAD, 0.5 * dth_iir,
        tl.where(dth_iir > 0.0, dth_iir - _DTHETA_OFFSET_RAD, dth_iir + _DTHETA_OFFSET_RAD),
    )
    alpha_meas = a0
    rad_to_deg = 180.0 / 3.141592653589793

    for step in range(T):
        tgt = tl.load(targets_ptr + step * B + pid) if HAS_TARGETS else 0.0
        x0, x1, x2, x3, x4, x5 = _build_inputs_dev(
            theta_dz, dtheta_soft, alpha_meas, dalpha_blend, tgt, u_prev_q88, deadzone_rad
        )
        if HAS_X_SCALE:
            x0 = libdevice.rint(x0 * xs0)
            x1 = libdevice.rint(x1 * xs1)
            x2 = libdevice.rint(x2 * xs2)
            x3 = libdevice.rint(x3 * xs3)
            x4 = libdevice.rint(x4 * xs4)
            x5 = libdevice.rint(x5 * xs5)

        if REC_STATES_XS:
            s_base = (step * B + pid) * 4
            tl.store(states_rec_ptr + s_base + 0, al)
            tl.store(states_rec_ptr + s_base + 1, da)
            tl.store(states_rec_ptr + s_base + 2, th)
            tl.store(states_rec_ptr + s_base + 3, dth)
            x_base = (step * B + pid) * 6
            tl.store(xs_rec_ptr + x_base + 0, x0)
            tl.store(xs_rec_ptr + x_base + 1, x1)
            tl.store(xs_rec_ptr + x_base + 2, x2)
            tl.store(xs_rec_ptr + x_base + 3, x3)
            tl.store(xs_rec_ptr + x_base + 4, x4)
            tl.store(xs_rec_ptr + x_base + 5, x5)

        # Pack 6 inputs into [8] int64 vector
        x_vec = tl.where(
            offs8 == 0, x0,
            tl.where(offs8 == 1, x1,
            tl.where(offs8 == 2, x2,
            tl.where(offs8 == 3, x3,
            tl.where(offs8 == 4, x4,
            tl.where(offs8 == 5, x5, 0.0)))))
        )
        x_i = libdevice.llrint(x_vec.to(tl.float64)).to(tl.int64)

        acc1 = (b1_nn << 8) + tl.sum(w1 * x_i[None, :], axis=1)
        h1 = tl.minimum(tl.maximum(acc1 >> 8, 0), 32767)
        acc2 = (b2_nn << 8) + tl.sum(w2 * h1[None, :], axis=1)
        h2 = tl.minimum(tl.maximum(acc2 >> 8, 0), 32767)
        acc3 = (b3_nn << 8) + tl.sum(w3 * h2, axis=0)
        u_q88 = tl.minimum(tl.maximum(acc3 >> 8, -2560), 2560).to(tl.float32)

        if HAS_OUT_SCALE:
            u_q88 = tl.minimum(tl.maximum(libdevice.rint(u_q88 * g_out), -2560.0), 2560.0)

        dist = tl.load(disturbs_ptr + step * B + pid) if HAS_DISTURB else 0.0
        u_int, pwm_cmd, pwm_applied, v_eff = _actuator_fwd_dev(
            u_q88, pwm_prev, vdp, vdn, ENABLE_COMP=ENABLE_COMP
        )

        if IS_RK4:
            dt = 0.0002
            for _ in range(5):
                k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1_p, tcp, tcn, dist)
                k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
                    da + 0.5 * dt * k1_1, th + 0.5 * dt * k1_2, dth + 0.5 * dt * k1_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                k3_0, k3_1, k3_2, k3_3 = _furuta_deriv_dev(
                    da + 0.5 * dt * k2_1, th + 0.5 * dt * k2_2, dth + 0.5 * dt * k2_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                k4_0, k4_1, k4_2, k4_3 = _furuta_deriv_dev(
                    da + dt * k3_1, th + dt * k3_2, dth + dt * k3_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                al = al + (dt / 6.0) * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
                da = da + (dt / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
                th = th + (dt / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
                dth = dth + (dt / 6.0) * (k1_3 + 2.0 * k2_3 + 2.0 * k3_3 + k4_3)
        else:
            dt = 0.0005
            for _ in range(2):
                k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1_p, tcp, tcn, dist)
                k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
                    da + dt * k1_1, th + dt * k1_2, dth + dt * k1_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                al = al + 0.5 * dt * (k1_0 + k2_0)
                da = da + 0.5 * dt * (k1_1 + k2_1)
                th = th + 0.5 * dt * (k1_2 + k2_2)
                dth = dth + 0.5 * dt * (k1_3 + k2_3)

        da, _ = _post_stiction_dev(al, da, th, dth, v_eff, km, b_emf, b1_p, tcp, tcn, dist)
        u_prev_q88 = u_int
        pwm_prev = pwm_applied

        # Sensor update
        th_noise_t = tl.load(th_noise_ptr + step * B + pid) if HAS_TH_NOISE else 0.0
        raw_th = th + zbias + th_noise_t
        theta_meas = (libdevice.rint(tl.div_rn(raw_th, _ADC_STEP_RAD)) * _ADC_STEP_RAD) if QUANTIZE else raw_th
        if USE_NN_NOTCH:
            theta_flt = ny2 + _NOTCH_B0 * (theta_meas + nx2 - 2.0 * ny2) + _NOTCH_NA1 * (ny1 - nx1)
            nx2 = nx1; nx1 = theta_meas
            ny2 = ny1; ny1 = theta_flt
        else:
            theta_flt = theta_meas

        m3 = m2; m2 = m1; m1 = m0; m0 = theta_flt
        theta_ma4 = ma_w0 * m0 + ma_w1 * m1 + ma_w2 * m2 + ma_w3 * m3

        theta_old8 = t7
        t7 = t6; t6 = t5; t5 = t4; t4 = t3; t3 = t2; t2 = t1; t1 = t0; t0 = theta_flt
        dtheta_raw = (theta_flt - theta_old8) * 125.0
        dth_iir = dth_iir + dth_iir_alpha * (dtheta_raw - dth_iir)

        theta_dz = tl.where(
            theta_ma4 > _THETA_DZ_RAD, theta_ma4 - _THETA_DZ_RAD,
            tl.where(theta_ma4 < -_THETA_DZ_RAD, theta_ma4 + _THETA_DZ_RAD, 0.0),
        )
        dtheta_soft = tl.where(
            tl.abs(dth_iir) <= _DTHETA_THRESH_RAD, 0.5 * dth_iir,
            tl.where(dth_iir > 0.0, dth_iir - _DTHETA_OFFSET_RAD, dth_iir + _DTHETA_OFFSET_RAD),
        )

        alpha_meas = (libdevice.rint(tl.div_rn(al, _ENC_STEP_RAD)) * _ENC_STEP_RAD) if QUANTIZE else al
        alpha_old8 = a7
        a15 = a14; a14 = a13; a13 = a12; a12 = a11; a11 = a10; a10 = a9; a9 = a8
        a8 = a7; a7 = a6; a6 = a5; a5 = a4; a4 = a3; a3 = a2; a2 = a1; a1 = a0; a0 = alpha_meas
        dalpha_raw8 = (alpha_meas - alpha_old8) * 125.0
        da_iir = da_iir + 0.05 * (dalpha_raw8 - da_iir)
        enc_clamped = tl.minimum(tl.maximum(da_iir, -_DALPHA_SAT_PHYS), _DALPHA_SAT_PHYS)
        dalpha_blend = 0.75 * dalpha_blend + 0.25 * enc_clamped

        if REC_DEG_PWM:
            rec_idx = step * B + pid
            tl.store(th_rec_ptr + rec_idx, th * rad_to_deg)
            tl.store(al_rec_ptr + rec_idx, al * rad_to_deg)
            tl.store(pwm_rec_ptr + rec_idx, pwm_cmd)

    tl.store(final_state_ptr + pid * 4 + 0, al)
    tl.store(final_state_ptr + pid * 4 + 1, da)
    tl.store(final_state_ptr + pid * 4 + 2, th)
    tl.store(final_state_ptr + pid * 4 + 3, dth)


@triton.jit
def _rollout_expert_q88_kernel(
    init_state_ptr,
    init_uprev_ptr,
    init_pwmp_ptr,
    init_ma4_ptr,
    init_fir8_ptr,
    init_dth_iir_ptr,
    init_fir16_ptr,
    init_da_iir_ptr,
    init_dal_blend_ptr,
    init_notch_ptr,
    gain_ptr,
    b1p_ptr,
    tcp_ptr,
    tcn_ptr,
    vdp_ptr,
    vdn_ptr,
    zbias_ptr,
    targets_ptr,
    disturbs_ptr,
    noise_ptr,
    th_noise_ptr,
    th_rec_ptr,
    al_rec_ptr,
    pwm_rec_ptr,
    xs_rec_ptr,
    ys_rec_ptr,
    states_rec_ptr,
    final_state_ptr,
    B,
    T,
    deadzone_rad,
    dth_iir_alpha,
    ma_w0, ma_w1, ma_w2, ma_w3,
    ENABLE_COMP: tl.constexpr,
    QUANTIZE: tl.constexpr,
    HAS_TARGETS: tl.constexpr,
    HAS_DISTURB: tl.constexpr,
    HAS_NOISE: tl.constexpr,
    HAS_TH_NOISE: tl.constexpr,
    USE_NN_NOTCH: tl.constexpr,
    REC_DEG_PWM: tl.constexpr,
    REC_STATES_XS_YS: tl.constexpr,
    IS_RK4: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Runs T steps of closed-loop rollout with nonlinear_expert_policy_q88 in ONE Triton launch."""
    pid_blk = tl.program_id(0)
    offs = pid_blk * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < B

    al = tl.load(init_state_ptr + offs * 4 + 0, mask=m, other=0.0)
    da = tl.load(init_state_ptr + offs * 4 + 1, mask=m, other=0.0)
    th = tl.load(init_state_ptr + offs * 4 + 2, mask=m, other=0.0)
    dth = tl.load(init_state_ptr + offs * 4 + 3, mask=m, other=0.0)
    u_prev_q88 = tl.load(init_uprev_ptr + offs, mask=m, other=0.0)
    pwm_prev = tl.load(init_pwmp_ptr + offs, mask=m, other=0.0)
    dth_iir = tl.load(init_dth_iir_ptr + offs, mask=m, other=0.0)
    da_iir = tl.load(init_da_iir_ptr + offs, mask=m, other=0.0)
    dalpha_blend = tl.load(init_dal_blend_ptr + offs, mask=m, other=0.0)
    nx1 = tl.load(init_notch_ptr + 0 * B + offs, mask=m, other=0.0)
    nx2 = tl.load(init_notch_ptr + 1 * B + offs, mask=m, other=0.0)
    ny1 = tl.load(init_notch_ptr + 2 * B + offs, mask=m, other=0.0)
    ny2 = tl.load(init_notch_ptr + 3 * B + offs, mask=m, other=0.0)

    gain = tl.load(gain_ptr + offs, mask=m, other=1.0)
    b1_p = tl.load(b1p_ptr + offs, mask=m, other=0.0025)
    tcp = tl.load(tcp_ptr + offs, mask=m, other=0.0018)
    tcn = tl.load(tcn_ptr + offs, mask=m, other=0.0018)
    vdp = tl.load(vdp_ptr + offs, mask=m, other=0.36)
    vdn = tl.load(vdn_ptr + offs, mask=m, other=0.36)
    zbias = tl.load(zbias_ptr + offs, mask=m, other=0.0)

    km = _KM_BASE * gain
    b_emf = _BEMF_BASE * gain

    m0 = tl.load(init_ma4_ptr + 0 * B + offs, mask=m, other=0.0)
    m1 = tl.load(init_ma4_ptr + 1 * B + offs, mask=m, other=0.0)
    m2 = tl.load(init_ma4_ptr + 2 * B + offs, mask=m, other=0.0)
    m3 = tl.load(init_ma4_ptr + 3 * B + offs, mask=m, other=0.0)

    t0 = tl.load(init_fir8_ptr + 0 * B + offs, mask=m, other=0.0)
    t1 = tl.load(init_fir8_ptr + 1 * B + offs, mask=m, other=0.0)
    t2 = tl.load(init_fir8_ptr + 2 * B + offs, mask=m, other=0.0)
    t3 = tl.load(init_fir8_ptr + 3 * B + offs, mask=m, other=0.0)
    t4 = tl.load(init_fir8_ptr + 4 * B + offs, mask=m, other=0.0)
    t5 = tl.load(init_fir8_ptr + 5 * B + offs, mask=m, other=0.0)
    t6 = tl.load(init_fir8_ptr + 6 * B + offs, mask=m, other=0.0)
    t7 = tl.load(init_fir8_ptr + 7 * B + offs, mask=m, other=0.0)

    a0 = tl.load(init_fir16_ptr + 0 * B + offs, mask=m, other=0.0)
    a1 = tl.load(init_fir16_ptr + 1 * B + offs, mask=m, other=0.0)
    a2 = tl.load(init_fir16_ptr + 2 * B + offs, mask=m, other=0.0)
    a3 = tl.load(init_fir16_ptr + 3 * B + offs, mask=m, other=0.0)
    a4 = tl.load(init_fir16_ptr + 4 * B + offs, mask=m, other=0.0)
    a5 = tl.load(init_fir16_ptr + 5 * B + offs, mask=m, other=0.0)
    a6 = tl.load(init_fir16_ptr + 6 * B + offs, mask=m, other=0.0)
    a7 = tl.load(init_fir16_ptr + 7 * B + offs, mask=m, other=0.0)
    a8 = tl.load(init_fir16_ptr + 8 * B + offs, mask=m, other=0.0)
    a9 = tl.load(init_fir16_ptr + 9 * B + offs, mask=m, other=0.0)
    a10 = tl.load(init_fir16_ptr + 10 * B + offs, mask=m, other=0.0)
    a11 = tl.load(init_fir16_ptr + 11 * B + offs, mask=m, other=0.0)
    a12 = tl.load(init_fir16_ptr + 12 * B + offs, mask=m, other=0.0)
    a13 = tl.load(init_fir16_ptr + 13 * B + offs, mask=m, other=0.0)
    a14 = tl.load(init_fir16_ptr + 14 * B + offs, mask=m, other=0.0)
    a15 = tl.load(init_fir16_ptr + 15 * B + offs, mask=m, other=0.0)

    theta_ma4_cur = ma_w0 * m0 + ma_w1 * m1 + ma_w2 * m2 + ma_w3 * m3
    theta_dz = tl.where(
        theta_ma4_cur > _THETA_DZ_RAD, theta_ma4_cur - _THETA_DZ_RAD,
        tl.where(theta_ma4_cur < -_THETA_DZ_RAD, theta_ma4_cur + _THETA_DZ_RAD, 0.0),
    )
    dtheta_soft = tl.where(
        tl.abs(dth_iir) <= _DTHETA_THRESH_RAD, 0.5 * dth_iir,
        tl.where(dth_iir > 0.0, dth_iir - _DTHETA_OFFSET_RAD, dth_iir + _DTHETA_OFFSET_RAD),
    )
    alpha_meas = a0
    rad_to_deg = 180.0 / 3.141592653589793

    for step in range(T):
        tgt = tl.load(targets_ptr + step * B + offs, mask=m, other=0.0) if HAS_TARGETS else 0.0
        x0, x1, x2, x3, x4, x5 = _build_inputs_dev(
            theta_dz, dtheta_soft, alpha_meas, dalpha_blend, tgt, u_prev_q88, deadzone_rad
        )
        y_exp = _nonlinear_expert_dev(x0, x1, x2, x3, x4, x5)

        if REC_STATES_XS_YS:
            s_base = (step * B + offs) * 4
            tl.store(states_rec_ptr + s_base + 0, al, mask=m)
            tl.store(states_rec_ptr + s_base + 1, da, mask=m)
            tl.store(states_rec_ptr + s_base + 2, th, mask=m)
            tl.store(states_rec_ptr + s_base + 3, dth, mask=m)
            x_base = (step * B + offs) * 6
            tl.store(xs_rec_ptr + x_base + 0, x0, mask=m)
            tl.store(xs_rec_ptr + x_base + 1, x1, mask=m)
            tl.store(xs_rec_ptr + x_base + 2, x2, mask=m)
            tl.store(xs_rec_ptr + x_base + 3, x3, mask=m)
            tl.store(xs_rec_ptr + x_base + 4, x4, mask=m)
            tl.store(xs_rec_ptr + x_base + 5, x5, mask=m)
            tl.store(ys_rec_ptr + step * B + offs, y_exp, mask=m)

        if HAS_NOISE:
            noise = tl.load(noise_ptr + step * B + offs, mask=m, other=0.0)
            u_cmd = tl.minimum(tl.maximum(y_exp + noise, -2560.0), 2560.0)
        else:
            u_cmd = y_exp

        dist = tl.load(disturbs_ptr + step * B + offs, mask=m, other=0.0) if HAS_DISTURB else 0.0
        u_int, pwm_cmd, pwm_applied, v_eff = _actuator_fwd_dev(
            u_cmd, pwm_prev, vdp, vdn, ENABLE_COMP=ENABLE_COMP
        )

        if IS_RK4:
            dt = 0.0002
            for _ in range(5):
                k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1_p, tcp, tcn, dist)
                k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
                    da + 0.5 * dt * k1_1, th + 0.5 * dt * k1_2, dth + 0.5 * dt * k1_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                k3_0, k3_1, k3_2, k3_3 = _furuta_deriv_dev(
                    da + 0.5 * dt * k2_1, th + 0.5 * dt * k2_2, dth + 0.5 * dt * k2_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                k4_0, k4_1, k4_2, k4_3 = _furuta_deriv_dev(
                    da + dt * k3_1, th + dt * k3_2, dth + dt * k3_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                al = al + (dt / 6.0) * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
                da = da + (dt / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
                th = th + (dt / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
                dth = dth + (dt / 6.0) * (k1_3 + 2.0 * k2_3 + 2.0 * k3_3 + k4_3)
        else:
            dt = 0.0005
            for _ in range(2):
                k1_0, k1_1, k1_2, k1_3 = _furuta_deriv_dev(da, th, dth, v_eff, km, b_emf, b1_p, tcp, tcn, dist)
                k2_0, k2_1, k2_2, k2_3 = _furuta_deriv_dev(
                    da + dt * k1_1, th + dt * k1_2, dth + dt * k1_3,
                    v_eff, km, b_emf, b1_p, tcp, tcn, dist
                )
                al = al + 0.5 * dt * (k1_0 + k2_0)
                da = da + 0.5 * dt * (k1_1 + k2_1)
                th = th + 0.5 * dt * (k1_2 + k2_2)
                dth = dth + 0.5 * dt * (k1_3 + k2_3)

        da, _ = _post_stiction_dev(al, da, th, dth, v_eff, km, b_emf, b1_p, tcp, tcn, dist)
        u_prev_q88 = u_int
        pwm_prev = pwm_applied

        th_noise_t = tl.load(th_noise_ptr + step * B + offs, mask=m, other=0.0) if HAS_TH_NOISE else 0.0
        raw_th = th + zbias + th_noise_t
        theta_meas = (libdevice.rint(tl.div_rn(raw_th, _ADC_STEP_RAD)) * _ADC_STEP_RAD) if QUANTIZE else raw_th
        if USE_NN_NOTCH:
            theta_flt = ny2 + _NOTCH_B0 * (theta_meas + nx2 - 2.0 * ny2) + _NOTCH_NA1 * (ny1 - nx1)
            nx2 = nx1; nx1 = theta_meas
            ny2 = ny1; ny1 = theta_flt
        else:
            theta_flt = theta_meas

        m3 = m2; m2 = m1; m1 = m0; m0 = theta_flt
        theta_ma4 = ma_w0 * m0 + ma_w1 * m1 + ma_w2 * m2 + ma_w3 * m3

        theta_old8 = t7
        t7 = t6; t6 = t5; t5 = t4; t4 = t3; t3 = t2; t2 = t1; t1 = t0; t0 = theta_flt
        dtheta_raw = (theta_flt - theta_old8) * 125.0
        dth_iir = dth_iir + dth_iir_alpha * (dtheta_raw - dth_iir)

        theta_dz = tl.where(
            theta_ma4 > _THETA_DZ_RAD, theta_ma4 - _THETA_DZ_RAD,
            tl.where(theta_ma4 < -_THETA_DZ_RAD, theta_ma4 + _THETA_DZ_RAD, 0.0),
        )
        dtheta_soft = tl.where(
            tl.abs(dth_iir) <= _DTHETA_THRESH_RAD, 0.5 * dth_iir,
            tl.where(dth_iir > 0.0, dth_iir - _DTHETA_OFFSET_RAD, dth_iir + _DTHETA_OFFSET_RAD),
        )

        alpha_meas = (libdevice.rint(tl.div_rn(al, _ENC_STEP_RAD)) * _ENC_STEP_RAD) if QUANTIZE else al
        alpha_old8 = a7
        a15 = a14; a14 = a13; a13 = a12; a12 = a11; a11 = a10; a10 = a9; a9 = a8
        a8 = a7; a7 = a6; a6 = a5; a5 = a4; a4 = a3; a3 = a2; a2 = a1; a1 = a0; a0 = alpha_meas
        dalpha_raw8 = (alpha_meas - alpha_old8) * 125.0
        da_iir = da_iir + 0.05 * (dalpha_raw8 - da_iir)
        enc_clamped = tl.minimum(tl.maximum(da_iir, -_DALPHA_SAT_PHYS), _DALPHA_SAT_PHYS)
        dalpha_blend = 0.75 * dalpha_blend + 0.25 * enc_clamped

        if REC_DEG_PWM:
            rec_idx = step * B + offs
            tl.store(th_rec_ptr + rec_idx, th * rad_to_deg, mask=m)
            tl.store(al_rec_ptr + rec_idx, al * rad_to_deg, mask=m)
            tl.store(pwm_rec_ptr + rec_idx, pwm_cmd, mask=m)

    tl.store(final_state_ptr + offs * 4 + 0, al, mask=m)
    tl.store(final_state_ptr + offs * 4 + 1, da, mask=m)
    tl.store(final_state_ptr + offs * 4 + 2, th, mask=m)
    tl.store(final_state_ptr + offs * 4 + 3, dth, mask=m)


# =============================================================================
# 7. Clean Python Wrapper Helpers
# =============================================================================

def pack_mlp_q88_weights(
    w1_int: torch.Tensor,
    b1_int: torch.Tensor,
    w2_int: torch.Tensor,
    b2_int: torch.Tensor,
    w3_int: torch.Tensor,
    b3_int: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs integer Q8.8 weights for 6-32-32-1 Triton kernels (w1 padded [32, 8] int32)."""
    w1_pad = torch.zeros((32, 8), device=w1_int.device, dtype=torch.int32)
    w1_pad[:, :6] = w1_int.to(torch.int32)
    return (
        w1_pad.contiguous(),
        b1_int.to(torch.int32).contiguous(),
        w2_int.to(torch.int32).contiguous(),
        b2_int.to(torch.int32).contiguous(),
        w3_int.reshape(-1).to(torch.int32).contiguous(),
        b3_int.reshape(-1).to(torch.int32).contiguous(),
    )


def triton_furuta_step_inplace(
    state: torch.Tensor,
    u_q88: torch.Tensor,
    u_prev: torch.Tensor,
    pwm_prev: torch.Tensor,
    ma4_buf: torch.Tensor,
    fir8_buf: torch.Tensor,
    dth_iir: torch.Tensor,
    fir16_buf: torch.Tensor,
    da_iir: torch.Tensor,
    tgt: torch.Tensor,
    dist: Optional[torch.Tensor],
    gain: torch.Tensor,
    b1: torch.Tensor,
    tcp: torch.Tensor,
    tcn: torch.Tensor,
    vdp: torch.Tensor,
    vdn: torch.Tensor,
    zbias: torch.Tensor,
    last_thdz: torch.Tensor,
    last_dth: torch.Tensor,
    last_al: torch.Tensor,
    last_dal: torch.Tensor,
    x_out: torch.Tensor,
    pwm_cmd: torch.Tensor,
    ma4_ptr: int,
    fir8_ptr: int,
    fir16_ptr: int,
    deadzone_rad: float,
    dth_iir_alpha: float,
    ma_weights: Tuple[float, float, float, float],
    enable_comp: bool,
    quantize: bool,
    is_rk4: bool,
    aux_obs: Optional[torch.Tensor] = None,
    notch_buf: Optional[torch.Tensor] = None,
    use_nn_notch: bool = True,
) -> Tuple[int, int, int]:
    """Zero-allocation in-place 1ms step for inference/rollout on GPU. Returns updated ring ptrs."""
    B = state.shape[0]
    ma4_new = (ma4_ptr - 1) & 3
    ma4_0 = ma4_ptr
    ma4_1 = (ma4_ptr + 1) & 3
    ma4_2 = (ma4_ptr + 2) & 3
    fir8_new = (fir8_ptr - 1) & 7
    fir16_new = (fir16_ptr - 1) & 15

    has_dist = dist is not None
    dist_t = dist if has_dist else u_q88
    has_aux = aux_obs is not None
    aux_t = aux_obs if has_aux else u_q88
    notch_t = notch_buf if notch_buf is not None else torch.zeros((4, B), device=state.device, dtype=torch.float32)
    BLOCK_B = 64
    grid = ((B + BLOCK_B - 1) // BLOCK_B,)
    _furuta_step_inplace_kernel[grid](
        state, u_q88, u_prev, pwm_prev,
        ma4_buf, fir8_buf, dth_iir, fir16_buf, da_iir, notch_t,
        tgt, dist_t, gain, b1, tcp, tcn, vdp, vdn, zbias,
        last_thdz, last_dth, last_al, last_dal,
        x_out, pwm_cmd, aux_t,
        B, ma4_new, ma4_0, ma4_1, ma4_2,
        fir8_new, fir16_new,
        float(deadzone_rad), float(dth_iir_alpha),
        float(ma_weights[0]), float(ma_weights[1]), float(ma_weights[2]), float(ma_weights[3]),
        ENABLE_COMP=enable_comp, QUANTIZE=quantize, HAS_DISTURB=has_dist,
        HAS_AUX_OBS=has_aux, IS_RK4=is_rk4, USE_NN_NOTCH=bool(use_nn_notch), BLOCK_B=BLOCK_B,
    )
    return ma4_new, fir8_new, fir16_new


def triton_update_target_obs(
    last_thdz: torch.Tensor,
    last_dth: torch.Tensor,
    last_al: torch.Tensor,
    last_dal: torch.Tensor,
    u_prev: torch.Tensor,
    tgt: torch.Tensor,
    x_out: torch.Tensor,
    th_q16: torch.Tensor,
    dth_q16: torch.Tensor,
    ea_ctrl: torch.Tensor,
    da_ctrl: torch.Tensor,
    ea_phys: torch.Tensor,
    deadzone_rad: float,
) -> None:
    B = tgt.shape[0]
    BLOCK_B = 64
    grid = ((B + BLOCK_B - 1) // BLOCK_B,)
    _update_target_obs_kernel[grid](
        last_thdz, last_dth, last_al, last_dal, u_prev, tgt,
        x_out, th_q16, dth_q16, ea_ctrl, da_ctrl, ea_phys,
        B, float(deadzone_rad), BLOCK_B=BLOCK_B,
    )


def triton_furuta_step_bptt(
    state: torch.Tensor,
    u_q88: torch.Tensor,
    pwm_prev: torch.Tensor,
    ma4_buf: torch.Tensor,
    fir8_buf: torch.Tensor,
    dth_iir: torch.Tensor,
    fir16_buf: torch.Tensor,
    da_iir: torch.Tensor,
    tgt: torch.Tensor,
    dist: Optional[torch.Tensor],
    gain: torch.Tensor,
    b1: torch.Tensor,
    tcp: torch.Tensor,
    tcn: torch.Tensor,
    vdp: torch.Tensor,
    vdn: torch.Tensor,
    zbias: torch.Tensor,
    deadzone_rad: float,
    dth_iir_alpha: float,
    ma_weights: Tuple[float, float, float, float],
    enable_comp: bool,
    quantize: bool,
    dalblend_in: Optional[torch.Tensor] = None,
    notch_in: Optional[torch.Tensor] = None,
    use_nn_notch: bool = True,
):
    if dalblend_in is None:
        sat = 229376.0 / 17039.36
        dalblend_in = torch.clamp(da_iir, -sat, sat)
    if notch_in is None:
        notch_in = torch.zeros((4, state.shape[0]), device=state.device, dtype=torch.float32)
    return FurutaStepFunction.apply(
        state, u_q88, pwm_prev,
        ma4_buf, fir8_buf, dth_iir, fir16_buf, da_iir, dalblend_in, notch_in,
        tgt, dist, gain, b1, tcp, tcn, vdp, vdn, zbias,
        deadzone_rad, dth_iir_alpha, ma_weights, enable_comp, quantize, bool(use_nn_notch),
    )


def triton_bptt_step_loss(
    state: torch.Tensor,
    tgt: torch.Tensor,
    u_q88: torch.Tensor,
    u_prev: torch.Tensor,
    u_exp: torch.Tensor,
    w_dagger: float,
    lock_w: float,
    smooth_w: float,
    step_scale: float = 1.0,
) -> torch.Tensor:
    return BpttStepLossFunction.apply(
        state, tgt, u_q88, u_prev, u_exp,
        w_dagger, lock_w, smooth_w, step_scale,
    )


def _prepare_rollout_init_buffers(env) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns sequential [0=newest] copies of (ma4, fir8, fir16) from FurutaTorchEnv ring buffers."""
    if not hasattr(env, "_theta_ma4_buf"):
        return (
            torch.stack(env.theta_ma4_hist, dim=0).contiguous(),
            torch.stack(env.theta_fir8_hist, dim=0).contiguous(),
            torch.stack(env.alpha_fir16_hist, dim=0).contiguous(),
        )

    def _ordered(buf: torch.Tensor, ptr: int, n: int) -> torch.Tensor:
        if ptr == 0:
            return buf
        idx = (torch.arange(n, device=buf.device) + ptr) % n
        return buf.index_select(0, idx)

    ma4 = _ordered(env._theta_ma4_buf, env._ma4_ptr, 4).contiguous()
    fir8 = _ordered(env._theta_fir8_buf, env._fir8_ptr, 8).contiguous()
    fir16 = _ordered(env._alpha_fir16_buf, env._fir16_ptr, 16).contiguous()
    return ma4, fir8, fir16


def triton_rollout_mlp_q88(
    env,
    w1_pad: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    steps: int,
    targets: Optional[torch.Tensor] = None,
    disturbs: Optional[torch.Tensor] = None,
    x_scale: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    record_deg_pwm: bool = True,
    record_states_xs: bool = False,
    theta_noise: Optional[torch.Tensor] = None,
) -> dict:
    """Single-launch closed-loop rollout using packed Q8.8 MLP weights."""
    B = env.batch_size
    dev = env.device
    T = int(steps)
    ma4_seq, fir8_seq, fir16_seq = _prepare_rollout_init_buffers(env)
    dth_iir_alpha = float(getattr(env, "dth_iir_alpha", 7872.0 / 65536.0))
    ma_w = getattr(env, "theta_ma_weights", (0.25, 0.25, 0.25, 0.25))
    notch_buf = getattr(env, "_notch_buf", None)
    notch_t = notch_buf.contiguous() if notch_buf is not None else torch.zeros((4, B), device=dev, dtype=torch.float32)
    use_nn_notch = bool(getattr(env, "use_nn_notch", True))

    has_tgt = targets is not None
    tgt_t = targets.contiguous() if has_tgt else env.target_alpha
    has_dist = disturbs is not None
    dist_t = disturbs.contiguous() if has_dist else env.target_alpha

    if theta_noise is None and float(getattr(env, "adc_noise_lsb", 0.0)) > 0.0:
        theta_noise = torch.randn((T, B), device=dev, dtype=torch.float32) * env.theta_noise_std.unsqueeze(0)
    has_th_noise = theta_noise is not None
    if has_th_noise:
        thn_t = theta_noise.to(device=dev, dtype=torch.float32)
        if thn_t.ndim == 1:
            thn_t = thn_t.unsqueeze(1).expand(T, B)
        thn_t = thn_t.contiguous()
    else:
        thn_t = env.target_alpha

    has_xs = x_scale is not None
    if has_xs:
        xs_t = x_scale.to(device=dev, dtype=torch.float32)
        if xs_t.ndim == 1:
            xs_t = xs_t.unsqueeze(0).expand(B, 6)
        xs_t = xs_t.contiguous()
    else:
        xs_t = env.target_alpha

    has_os = out_scale is not None
    if has_os:
        os_t = out_scale.to(device=dev, dtype=torch.float32).reshape(-1)
        if os_t.numel() == 1:
            os_t = os_t.expand(B)
        os_t = os_t.contiguous()
    else:
        os_t = env.target_alpha

    if record_deg_pwm:
        th_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
        al_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
        pwm_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
    else:
        th_rec = al_rec = pwm_rec = env.target_alpha

    if record_states_xs:
        xs_rec = torch.empty((T, B, 6), device=dev, dtype=torch.float32)
        states_rec = torch.empty((T, B, 4), device=dev, dtype=torch.float32)
    else:
        xs_rec = states_rec = env.target_alpha

    final_state = torch.empty((B, 4), device=dev, dtype=torch.float32)
    is_rk4 = env.ode_method == "rk4"

    _rollout_mlp_q88_kernel[(B,)](
        env.state.contiguous(), env.u_prev_q88.contiguous(), env.pwm_prev.contiguous(),
        ma4_seq, fir8_seq, env.dtheta_iir.contiguous(), fir16_seq, env.dalpha_iir.contiguous(),
        env._last_dalpha_blend.contiguous(), notch_t,
        env.motor_gain_scale.contiguous(), env.b1.contiguous(), env.tau_c_pos.contiguous(), env.tau_c_neg.contiguous(),
        env.v_dead_pos.contiguous(), env.v_dead_neg.contiguous(), env.theta_zero_bias.contiguous(),
        tgt_t, dist_t, thn_t,
        w1_pad, b1, w2, b2, w3, b3,
        xs_t, os_t,
        th_rec, al_rec, pwm_rec, xs_rec, states_rec, final_state,
        B, T,
        float(env.deadzone_rad), dth_iir_alpha,
        float(ma_w[0]), float(ma_w[1]), float(ma_w[2]), float(ma_w[3]),
        ENABLE_COMP=env.use_hw_fric_comp, QUANTIZE=env.quantize_sensors,
        HAS_TARGETS=has_tgt, HAS_DISTURB=has_dist,
        HAS_TH_NOISE=has_th_noise, USE_NN_NOTCH=use_nn_notch,
        HAS_X_SCALE=has_xs, HAS_OUT_SCALE=has_os,
        REC_DEG_PWM=record_deg_pwm, REC_STATES_XS=record_states_xs, IS_RK4=is_rk4,
        num_warps=4,
    )
    out = {"final_state": final_state}
    if record_deg_pwm:
        out["th_deg"] = th_rec
        out["al_deg"] = al_rec
        out["pwm"] = pwm_rec
    if record_states_xs:
        out["xs"] = xs_rec
        out["states"] = states_rec
    return out


def triton_rollout_expert_q88(
    env,
    steps: int,
    targets: Optional[torch.Tensor] = None,
    disturbs: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    record_deg_pwm: bool = True,
    record_states_xs_ys: bool = False,
    theta_noise: Optional[torch.Tensor] = None,
) -> dict:
    """Single-launch closed-loop rollout using fused nonlinear_expert_policy_q88."""
    B = env.batch_size
    dev = env.device
    T = int(steps)
    ma4_seq, fir8_seq, fir16_seq = _prepare_rollout_init_buffers(env)
    dth_iir_alpha = float(getattr(env, "dth_iir_alpha", 7872.0 / 65536.0))
    ma_w = getattr(env, "theta_ma_weights", (0.25, 0.25, 0.25, 0.25))
    notch_buf = getattr(env, "_notch_buf", None)
    notch_t = notch_buf.contiguous() if notch_buf is not None else torch.zeros((4, B), device=dev, dtype=torch.float32)
    use_nn_notch = bool(getattr(env, "use_nn_notch", True))

    has_tgt = targets is not None
    tgt_t = targets.contiguous() if has_tgt else env.target_alpha
    has_dist = disturbs is not None
    dist_t = disturbs.contiguous() if has_dist else env.target_alpha
    has_noise = noise is not None
    noise_t = noise.contiguous() if has_noise else env.target_alpha

    if theta_noise is None and float(getattr(env, "adc_noise_lsb", 0.0)) > 0.0:
        theta_noise = torch.randn((T, B), device=dev, dtype=torch.float32) * env.theta_noise_std.unsqueeze(0)
    has_th_noise = theta_noise is not None
    if has_th_noise:
        thn_t = theta_noise.to(device=dev, dtype=torch.float32)
        if thn_t.ndim == 1:
            thn_t = thn_t.unsqueeze(1).expand(T, B)
        thn_t = thn_t.contiguous()
    else:
        thn_t = env.target_alpha

    if record_deg_pwm:
        th_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
        al_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
        pwm_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
    else:
        th_rec = al_rec = pwm_rec = env.target_alpha

    if record_states_xs_ys:
        xs_rec = torch.empty((T, B, 6), device=dev, dtype=torch.float32)
        ys_rec = torch.empty((T, B), device=dev, dtype=torch.float32)
        states_rec = torch.empty((T, B, 4), device=dev, dtype=torch.float32)
    else:
        xs_rec = ys_rec = states_rec = env.target_alpha

    final_state = torch.empty((B, 4), device=dev, dtype=torch.float32)
    is_rk4 = env.ode_method == "rk4"

    BLOCK_B = 32
    grid = ((B + BLOCK_B - 1) // BLOCK_B,)
    _rollout_expert_q88_kernel[grid](
        env.state.contiguous(), env.u_prev_q88.contiguous(), env.pwm_prev.contiguous(),
        ma4_seq, fir8_seq, env.dtheta_iir.contiguous(), fir16_seq, env.dalpha_iir.contiguous(),
        env._last_dalpha_blend.contiguous(), notch_t,
        env.motor_gain_scale.contiguous(), env.b1.contiguous(), env.tau_c_pos.contiguous(), env.tau_c_neg.contiguous(),
        env.v_dead_pos.contiguous(), env.v_dead_neg.contiguous(), env.theta_zero_bias.contiguous(),
        tgt_t, dist_t, noise_t, thn_t,
        th_rec, al_rec, pwm_rec, xs_rec, ys_rec, states_rec, final_state,
        B, T,
        float(env.deadzone_rad), dth_iir_alpha,
        float(ma_w[0]), float(ma_w[1]), float(ma_w[2]), float(ma_w[3]),
        ENABLE_COMP=env.use_hw_fric_comp, QUANTIZE=env.quantize_sensors,
        HAS_TARGETS=has_tgt, HAS_DISTURB=has_dist, HAS_NOISE=has_noise,
        HAS_TH_NOISE=has_th_noise, USE_NN_NOTCH=use_nn_notch,
        REC_DEG_PWM=record_deg_pwm, REC_STATES_XS_YS=record_states_xs_ys, IS_RK4=is_rk4,
        BLOCK_B=BLOCK_B,
    )
    out = {"final_state": final_state}
    if record_deg_pwm:
        out["th_deg"] = th_rec
        out["al_deg"] = al_rec
        out["pwm"] = pwm_rec
    if record_states_xs_ys:
        out["xs"] = xs_rec
        out["ys"] = ys_rec
        out["states"] = states_rec
    return out

