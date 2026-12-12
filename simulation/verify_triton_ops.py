# -*- coding: utf-8 -*-
"""
Unit parity & numerical equivalence checks for simulation/triton_ops.py
against baseline PyTorch reference implementations in nn_env.py and train_nn_ctrl.py.
"""

from __future__ import annotations

import os
import sys
import math
import time

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SIM_DIR)
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

import numpy as np
import torch
import torch.nn.functional as F

import nn_env as nne
import train_nn_ctrl as tnc
import triton_ops as tops


def _load_ckpt_state(ckpt_path: str, dev: torch.device) -> dict:
    obj = torch.load(ckpt_path, map_location=dev, weights_only=True)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    return obj


def _s16(h: str) -> int:
    v = int(h, 16)
    return v - 0x10000 if (v & 0x8000) else v


def _load_test_vectors(path: str):
    rows_x = []
    rows_u = []
    rows_pwm = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            rows_x.append([_s16(parts[i]) for i in range(5, 11)])
            rows_u.append(_s16(parts[11]))
            rows_pwm.append(_s16(parts[12]))
    return (
        np.array(rows_x, dtype=np.float32),
        np.array(rows_u, dtype=np.int32),
        np.array(rows_pwm, dtype=np.int32),
    )


def test_mlp_bit_exact_and_bwd(dev: torch.device) -> None:
    print("=== [1] MLP Bit-Exact Eval & Training Fwd/Bwd Parity ===")
    ckpt_path = os.path.join(SIM_DIR, "mlp_ctrl_q88.pt")
    vec_path = os.path.join(ROOT_DIR, "furuta_lqr_ctrl", "src", "nn_test_vectors.txt")
    model = tnc.MLPControllerQ88().to(dev)
    model.load_state_dict(_load_ckpt_state(ckpt_path, dev))
    model.eval()

    x_np, u_ref_np, pwm_ref_np = _load_test_vectors(vec_path)
    x_vec = torch.tensor(x_np, device=dev, dtype=torch.float32)

    w1_i, b1_i = model.fc1.get_integer_params()
    w2_i, b2_i = model.fc2.get_integer_params()
    w3_i, b3_i = model.fc3.get_integer_params()
    packed = tops.pack_mlp_q88_weights(
        torch.tensor(w1_i, device=dev),
        torch.tensor(b1_i, device=dev),
        torch.tensor(w2_i, device=dev),
        torch.tensor(b2_i, device=dev),
        torch.tensor(w3_i, device=dev),
        torch.tensor(b3_i, device=dev),
    )
    w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t = packed

    u_triton = tops.triton_mlp_q88_eval(x_vec, w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t)
    pwm_triton = nne.u_q88_to_pwm(u_triton).cpu().numpy().astype(np.int32)
    u_triton_np = u_triton.cpu().numpy().astype(np.int32)
    diff_u_vec = int(np.max(np.abs(u_triton_np - u_ref_np)))
    diff_pwm_vec = int(np.max(np.abs(pwm_triton - pwm_ref_np)))
    print(f"  64 Test Vectors: max |u_diff|={diff_u_vec}, max |pwm_diff|={diff_pwm_vec}")
    assert diff_u_vec == 0 and diff_pwm_vec == 0, "Bit-exact mismatch vs nn_test_vectors.txt!"

    # Random edge-rich inputs fwd + bwd parity
    torch.manual_seed(42)
    x_rand = (torch.randn(128, 6, device=dev) * 2000.0).round()
    x_rand_ref = x_rand.clone().detach().requires_grad_(True)
    x_rand_tri = x_rand.clone().detach().requires_grad_(True)

    # Baseline PyTorch (explicitly disable Triton so ref runs pure PyTorch)
    tnc._USE_TRITON = False
    model.zero_grad()
    u_ref, h2_ref = model.forward_with_features(x_rand_ref)
    g_u = torch.randn_like(u_ref)
    g_h2 = torch.randn_like(h2_ref) * 0.1
    loss_ref = (u_ref * g_u).sum() + (h2_ref * g_h2).sum()
    loss_ref.backward()
    tnc._USE_TRITON = True
    grads_ref = {
        "x": x_rand_ref.grad.clone(),
        "w1": model.fc1.weight.grad.clone(),
        "b1": model.fc1.bias.grad.clone(),
        "w2": model.fc2.weight.grad.clone(),
        "b2": model.fc2.bias.grad.clone(),
        "w3": model.fc3.weight.grad.clone(),
        "b3": model.fc3.bias.grad.clone(),
    }

    # Triton autograd Fn
    model.zero_grad()
    w1_q = torch.round(torch.clamp(model.fc1.weight, -16383/256, 16383/256) * 256.0) / 256.0
    w2_q = torch.round(torch.clamp(model.fc2.weight, -16383/256, 16383/256) * 256.0) / 256.0
    w3_q = torch.round(torch.clamp(model.fc3.weight, -16383/256, 16383/256) * 256.0) / 256.0
    u_tri, h2_tri = tops.FusedMLPControllerQ88Fn.apply(
        x_rand_tri,
        model.fc1.weight, model.fc1.bias,
        model.fc2.weight, model.fc2.bias,
        model.fc3.weight, model.fc3.bias,
        w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t,
        w1_q.detach(), w2_q.detach(), w3_q.detach(),
        16383.0 / 256.0,
    )
    fwd_u_diff = float((u_tri - u_ref).abs().max().item())
    fwd_h2_diff = float((h2_tri - h2_ref).abs().max().item())
    loss_tri = (u_tri * g_u).sum() + (h2_tri * g_h2).sum()
    loss_tri.backward()
    grads_tri = {
        "x": x_rand_tri.grad,
        "w1": model.fc1.weight.grad,
        "b1": model.fc1.bias.grad,
        "w2": model.fc2.weight.grad,
        "b2": model.fc2.bias.grad,
        "w3": model.fc3.weight.grad,
        "b3": model.fc3.bias.grad,
    }
    print(f"  Train Fwd diff: u={fwd_u_diff}, h2={fwd_h2_diff}")
    for k in grads_ref:
        abs_d = float((grads_tri[k] - grads_ref[k]).abs().max().item())
        rel_d = abs_d / (float(grads_ref[k].abs().max().item()) + 1e-8)
        print(f"    grad[{k}]: max_abs={abs_d:.3e}, rel={rel_d:.3e}")
        assert rel_d < 1e-5, f"MLP grad mismatch on {k}: {rel_d}"
    assert fwd_u_diff == 0.0 and fwd_h2_diff == 0.0


def test_fakequant_linear(dev: torch.device) -> None:
    print("=== [2] FakeQuantLinearQ88Fn Parity ===")
    for in_f, out_f, npb, zb in [(7, 32, False, False), (32, 32, True, False), (32, 1, False, True)]:
        torch.manual_seed(in_f + out_f)
        layer = tnc.FakeQuantLinearQ88(in_f, out_f, non_positive_bias=npb, zero_bias=zb).to(dev)
        x = (torch.randn(64, in_f, device=dev) * 500.0).round()
        xr = x.clone().detach().requires_grad_(True)
        xt = x.clone().detach().requires_grad_(True)

        layer.zero_grad()
        tnc._USE_TRITON = False
        yr = layer(xr)
        gy = torch.randn_like(yr)
        (yr * gy).sum().backward()
        ref = (xr.grad.clone(), layer.weight.grad.clone(), None if zb else layer.bias.grad.clone())
        tnc._USE_TRITON = True

        layer.zero_grad()
        lim_f = float(layer.weight_limit_q88) / 256.0
        lim_i = float(layer.weight_limit_q88)
        b_eff = layer._effective_bias()
        w_int = torch.round(torch.clamp(layer.weight.detach() * 256.0, -lim_i, lim_i)).to(torch.int32)
        b_int = torch.round(torch.clamp(b_eff.detach() * 256.0, -lim_i, lim_i)).to(torch.int32)
        w_q = torch.round(torch.clamp(layer.weight.detach(), -lim_f, lim_f) * 256.0) / 256.0
        yt = tops.FakeQuantLinearQ88Fn.apply(
            xt, layer.weight, layer.bias, w_int, b_int, w_q, lim_f, npb, zb
        )
        (yt * gy).sum().backward()
        fwd_diff = float((yt - yr).abs().max().item())
        gx_d = float((xt.grad - ref[0]).abs().max().item())
        gw_d = float((layer.weight.grad - ref[1]).abs().max().item())
        gb_d = 0.0 if zb else float((layer.bias.grad - ref[2]).abs().max().item())
        print(f"  ({in_f}->{out_f}, npb={npb}, zb={zb}): fwd={fwd_diff}, gx={gx_d:.3e}, gw={gw_d:.3e}, gb={gb_d:.3e}")
        assert fwd_diff == 0.0


def test_expert_parity(dev: torch.device) -> None:
    print("=== [3] Expert Policy Kernel Parity ===")
    torch.manual_seed(7)
    x = (torch.randn(512, 6, device=dev) * 1500.0).round()
    tnc._USE_TRITON = False
    y_ref = tnc.nonlinear_expert_policy_q88(x)
    tnc._USE_TRITON = True
    y_tri = tops.triton_nonlinear_expert_policy_q88(x)
    diff = float((y_ref - y_tri).abs().max().item())
    print(f"  Expert max_abs_diff = {diff:.3e}")
    assert diff < 1e-3


def test_step_inplace_and_bptt(dev: torch.device) -> None:
    print("=== [4] Furuta Step Inplace & Autograd BPTT (Fwd + Bwd) Parity ===")
    B = 16
    env_ref = nne.FurutaTorchEnv(batch_size=B, device=str(dev), domain_rand=True, quantize_sensors=True, use_hw_fric_comp=True, ode_method="heun")
    env_ref._use_triton_fast = False
    torch.manual_seed(123)
    env_ref.reset(init_state=torch.tensor([[0.1, 0.4, 0.05, -0.2]], device=dev).expand(B, 4).contiguous())

    ma4_buf = torch.stack(env_ref.theta_ma4_hist, dim=0).contiguous()
    fir8_buf = torch.stack(env_ref.theta_fir8_hist, dim=0).contiguous()
    fir16_buf = torch.stack(env_ref.alpha_fir16_hist, dim=0).contiguous()
    notch_buf = env_ref._notch_buf.clone()
    state_t = env_ref.state.clone()
    uprev_t = env_ref.u_prev_q88.clone()
    pwmp_t = env_ref.pwm_prev.clone()
    dthiir_t = env_ref.dtheta_iir.clone()
    daiir_t = env_ref.dalpha_iir.clone()
    last_thdz = env_ref._last_theta_deadzone.clone()
    last_dth = env_ref._last_dtheta_soft.clone()
    last_al = env_ref._last_alpha_meas.clone()
    last_dal = env_ref._last_dalpha_blend.clone()
    x_tri = torch.empty((B, 6), device=dev, dtype=torch.float32)
    pwm_tri = torch.empty(B, device=dev, dtype=torch.float32)
    ma4_ptr, fir8_ptr, fir16_ptr = 0, 0, 0

    max_x_diff = 0.0
    max_st_diff = 0.0
    for s in range(100):
        u_step = torch.sin(torch.arange(B, device=dev, dtype=torch.float32) + s * 0.1) * 400.0
        dist = torch.cos(torch.arange(B, device=dev, dtype=torch.float32) * 0.3 + s) * 0.01
        obs_r, _ = env_ref.step(u_step, disturb_pend_torque=dist)
        ma4_ptr, fir8_ptr, fir16_ptr = tops.triton_furuta_step_inplace(
            state_t, u_step, uprev_t, pwmp_t,
            ma4_buf, fir8_buf, dthiir_t, fir16_buf, daiir_t,
            env_ref.target_alpha, dist,
            env_ref.motor_gain_scale, env_ref.b1, env_ref.tau_c_pos, env_ref.tau_c_neg,
            env_ref.v_dead_pos, env_ref.v_dead_neg, env_ref.theta_zero_bias,
            last_thdz, last_dth, last_al, last_dal, x_tri, pwm_tri,
            ma4_ptr, fir8_ptr, fir16_ptr,
            env_ref.deadzone_rad, env_ref.dth_iir_alpha, env_ref.theta_ma_weights,
            True, True, False,
            notch_buf=notch_buf, use_nn_notch=env_ref.use_nn_notch,
        )
        max_x_diff = max(max_x_diff, float((x_tri - obs_r["x_q88"]).abs().max().item()))
        max_st_diff = max(max_st_diff, float((state_t - env_ref.state).abs().max().item()))
    print(f"  Inplace 100 steps (Notch+0Lag): max |x_diff|={max_x_diff:.3e}, max |state_diff|={max_st_diff:.3e}")
    assert max_x_diff <= 1.0 and max_st_diff < 1e-4

    # BPTT Autograd parity over 20-step unroll with real MLPControllerQ88!
    model_r = tnc.MLPControllerQ88().to(dev)
    ckpt = _load_ckpt_state(os.path.join(SIM_DIR, "mlp_ctrl_q88.pt"), dev)
    model_r.load_state_dict(ckpt)
    model_t = tnc.MLPControllerQ88().to(dev)
    model_t.load_state_dict(ckpt)

    env_b1 = nne.FurutaTorchEnv(batch_size=B, device=str(dev), domain_rand=True, quantize_sensors=True, use_hw_fric_comp=True, ode_method="heun")
    env_b1._use_triton_fast = False
    torch.manual_seed(99)
    obs_cur = env_b1.reset()

    # Save exact init state AFTER reset() (note get_observation() is stateful!)
    st0 = env_b1.state.clone()
    up0 = env_b1.u_prev_q88.clone()
    pp0 = env_b1.pwm_prev.clone()
    ma4_0 = torch.stack(env_b1.theta_ma4_hist, dim=0).contiguous()
    fir8_0 = torch.stack(env_b1.theta_fir8_hist, dim=0).contiguous()
    dthiir_0 = env_b1.dtheta_iir.clone()
    fir16_0 = torch.stack(env_b1.alpha_fir16_hist, dim=0).contiguous()
    daiir_0 = env_b1.dalpha_iir.clone()
    dalblend_0 = env_b1._last_dalpha_blend.clone()
    notch_0 = env_b1._notch_buf.clone()
    x0_init = obs_cur["x_q88"].clone()
    dist_seq = torch.randn(20, B, device=dev) * 0.005

    # Baseline PyTorch BPTT (pure PyTorch reference)
    tnc._USE_TRITON = False
    model_r.zero_grad()
    loss_r = torch.zeros((), device=dev)
    for t in range(20):
        u_q, _ = model_r.forward_with_features(obs_cur["x_q88"])
        with torch.no_grad():
            u_exp = tnc.nonlinear_expert_policy_q88(obs_cur["x_q88"])
        u_p = env_b1.u_prev_q88
        obs_cur, _ = env_b1.step(u_q, disturb_pend_torque=dist_seq[t])
        loss_r = loss_r + tnc.compute_bptt_step_loss(
            env_b1, u_q, u_p, u_exp,
            w_dagger=0.1, lock_w=0.45, smooth_w=0.05,
        ) / 20.0
    loss_r.backward()
    tnc._USE_TRITON = True

    # Triton BPTT
    model_t.zero_grad()
    w1_i, b1_i = model_t.fc1.get_integer_params()
    w2_i, b2_i = model_t.fc2.get_integer_params()
    w3_i, b3_i = model_t.fc3.get_integer_params()
    w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t = tops.pack_mlp_q88_weights(
        torch.tensor(w1_i, device=dev), torch.tensor(b1_i, device=dev),
        torch.tensor(w2_i, device=dev), torch.tensor(b2_i, device=dev),
        torch.tensor(w3_i, device=dev), torch.tensor(b3_i, device=dev),
    )
    w1_q = torch.round(torch.clamp(model_t.fc1.weight.detach(), -16383/256, 16383/256) * 256.0) / 256.0
    w2_q = torch.round(torch.clamp(model_t.fc2.weight.detach(), -16383/256, 16383/256) * 256.0) / 256.0
    w3_q = torch.round(torch.clamp(model_t.fc3.weight.detach(), -16383/256, 16383/256) * 256.0) / 256.0

    st_c, up_c, pp_c = st0.clone(), up0.clone(), pp0.clone()
    ma4_c, fir8_c, dthiir_c, fir16_c, daiir_c, dalblend_c = ma4_0.clone(), fir8_0.clone(), dthiir_0.clone(), fir16_0.clone(), daiir_0.clone(), dalblend_0.clone()
    notch_c = notch_0.clone()
    x_c = x0_init.clone()
    loss_t = torch.zeros((), device=dev)
    for t in range(20):
        u_q, _ = tops.FusedMLPControllerQ88Fn.apply(
            x_c,
            model_t.fc1.weight, model_t.fc1.bias,
            model_t.fc2.weight, model_t.fc2.bias,
            model_t.fc3.weight, model_t.fc3.bias,
            w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t,
            w1_q, w2_q, w3_q, 16383.0 / 256.0,
        )
        u_exp = tops.triton_nonlinear_expert_policy_q88(x_c.detach())
        up_prev_step = up_c
        (st_c, up_c, pp_c, ma4_c, fir8_c, dthiir_c, fir16_c, daiir_c, _, _, _, dalblend_c, notch_c, x_c, _) = tops.triton_furuta_step_bptt(
            st_c, u_q, pp_c, ma4_c, fir8_c, dthiir_c, fir16_c, daiir_c,
            env_b1.target_alpha, dist_seq[t],
            env_b1.motor_gain_scale, env_b1.b1, env_b1.tau_c_pos, env_b1.tau_c_neg,
            env_b1.v_dead_pos, env_b1.v_dead_neg, env_b1.theta_zero_bias,
            env_b1.deadzone_rad, env_b1.dth_iir_alpha, env_b1.theta_ma_weights, True, True,
            dalblend_in=dalblend_c, notch_in=notch_c, use_nn_notch=env_b1.use_nn_notch,
        )
        loss_t = loss_t + tops.triton_bptt_step_loss(
            st_c, env_b1.target_alpha, u_q, up_prev_step, u_exp,
            0.1, 0.45, 0.05, 1.0 / 20.0,
        )
    loss_t.backward()
    loss_diff = abs(float(loss_t.item()) - float(loss_r.item()))
    print(f"  20-step BPTT loss diff = {loss_diff:.3e} (ref={loss_r.item():.6f}, tri={loss_t.item():.6f})")
    for name, pr, pt in [
        ("fc1.w", model_r.fc1.weight.grad, model_t.fc1.weight.grad),
        ("fc1.b", model_r.fc1.bias.grad, model_t.fc1.bias.grad),
        ("fc2.w", model_r.fc2.weight.grad, model_t.fc2.weight.grad),
        ("fc2.b", model_r.fc2.bias.grad, model_t.fc2.bias.grad),
        ("fc3.w", model_r.fc3.weight.grad, model_t.fc3.weight.grad),
        ("fc3.b", model_r.fc3.bias.grad, model_t.fc3.bias.grad),
    ]:
        abs_d = float((pt - pr).abs().max().item())
        rel_d = abs_d / (float(pr.abs().max().item()) + 1e-8)
        print(f"    BPTT grad[{name}]: max_abs={abs_d:.3e}, rel={rel_d:.3e}")
        assert rel_d < 1e-4, f"BPTT grad mismatch on {name}: {rel_d}"


def test_single_launch_rollout(dev: torch.device) -> None:
    print("=== [5] Single-Launch Multi-Step Rollout Parity ===")
    B, T = 8, 500
    ckpt = _load_ckpt_state(os.path.join(SIM_DIR, "mlp_ctrl_q88.pt"), dev)
    model = tnc.MLPControllerQ88().to(dev)
    model.load_state_dict(ckpt)
    model.eval()

    env = nne.FurutaTorchEnv(batch_size=B, device=str(dev), domain_rand=False, quantize_sensors=True, use_hw_fric_comp=True, ode_method="rk4")
    obs_r = env.reset(init_state=torch.tensor([[0.1, 0.35, 0.04, -0.2]], device=dev).expand(B, 4).contiguous())

    targets = torch.zeros((T, B), device=dev)
    targets[200:] = 0.5
    disturbs = torch.zeros((T, B), device=dev)
    disturbs[300:310] = 0.04

    w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t = model.get_packed_q88_params(dev)
    out_mlp = tops.triton_rollout_mlp_q88(env, w1_pad, b1_t, w2_t, b2_t, w3_t, b3_t, T, targets=targets, disturbs=disturbs)

    # Pure PyTorch reference rollout (disable Triton)
    env._use_triton_fast = False
    tnc._USE_TRITON = False
    rad_to_deg = 180.0 / math.pi
    th_ref, al_ref, pwm_ref = [], [], []
    with torch.no_grad():
        for t in range(T):
            obs_r = env.update_target(targets[t])
            u = model.forward_bit_exact_gpu(obs_r["x_q88"])
            obs_r, pwm_c = env.step(u, disturb_pend_torque=disturbs[t])
            th_ref.append(env.state[:, 2] * rad_to_deg)
            al_ref.append(env.state[:, 0] * rad_to_deg)
            pwm_ref.append(pwm_c)
    th_ref = torch.stack(th_ref, dim=0)
    al_ref = torch.stack(al_ref, dim=0)
    pwm_ref = torch.stack(pwm_ref, dim=0)
    tnc._USE_TRITON = True
    env._use_triton_fast = True

    max_th_m = float((out_mlp["th_deg"] - th_ref).abs().max())
    max_al_m = float((out_mlp["al_deg"] - al_ref).abs().max())
    max_pwm_m = float((out_mlp["pwm"] - pwm_ref).abs().max())
    print(
        f"  MLP Rollout (T={T}, RK4): max |th_deg|={max_th_m:.3e}, "
        f"max |al_deg|={max_al_m:.3e}, max |pwm|={max_pwm_m:.3e}"
    )
    assert max_th_m < 1e-3 and max_al_m < 1e-3 and max_pwm_m == 0.0

    # Also test Expert rollout parity
    obs_e = env.reset(init_state=torch.tensor([[0.0, 0.0, 0.06, 0.0]], device=dev).expand(B, 4).contiguous())
    out_exp = tops.triton_rollout_expert_q88(env, T, targets=targets, disturbs=disturbs)
    env._use_triton_fast = False
    tnc._USE_TRITON = False
    th_ref_e, al_ref_e, pwm_ref_e = [], [], []
    with torch.no_grad():
        for t in range(T):
            obs_e = env.update_target(targets[t])
            u = tnc.nonlinear_expert_policy_q88(obs_e["x_q88"])
            obs_e, pwm_c = env.step(u, disturb_pend_torque=disturbs[t])
            th_ref_e.append(env.state[:, 2] * rad_to_deg)
            al_ref_e.append(env.state[:, 0] * rad_to_deg)
            pwm_ref_e.append(pwm_c)
    tnc._USE_TRITON = True
    env._use_triton_fast = True
    pwm_err_e = (out_exp["pwm"] - torch.stack(pwm_ref_e)).abs()
    max_th_e = float((out_exp["th_deg"] - torch.stack(th_ref_e)).abs().max())
    max_al_e = float((out_exp["al_deg"] - torch.stack(al_ref_e)).abs().max())
    max_pwm_e = float(pwm_err_e.max())
    mean_pwm_e = float(pwm_err_e.mean())
    q98_pwm_e = float(torch.quantile(pwm_err_e.reshape(-1), 0.98))
    print(
        f"  Expert Rollout (T={T}, RK4): max |th_deg|={max_th_e:.3e}, "
        f"max |al_deg|={max_al_e:.3e}, max |pwm|={max_pwm_e:.3e}, "
        f"mean |pwm|={mean_pwm_e:.3e}, q98 |pwm|={q98_pwm_e:.3e}"
    )
    assert (
        max_th_e < 1e-2
        and max_al_e < 1e-2
        and mean_pwm_e < 0.25
        and q98_pwm_e <= 1.0
        and max_pwm_e <= 30.0
    )

    # Also test dynamic ADC sensor noise rollout parity (fixes adc_noise_lsb bug)
    env_n = nne.FurutaTorchEnv(batch_size=B, device=str(dev), domain_rand=False, quantize_sensors=True, use_hw_fric_comp=True, adc_noise_lsb=1.2, ode_method="heun")
    torch.manual_seed(77)
    env_n.reset(init_state=torch.tensor([[0.0, 0.0, 0.03, 0.0]], device=dev).expand(B, 4).contiguous())
    th_noise = torch.randn((T, B), device=dev) * env_n.theta_noise_std.unsqueeze(0)
    out_n_tri = env_n.rollout_mlp(model, T, targets=targets, disturbs=disturbs, theta_noise=th_noise)

    env_n._use_triton_fast = False
    tnc._USE_TRITON = False
    th_n_ref = env_n.rollout_mlp(model, T, targets=targets, disturbs=disturbs, theta_noise=th_noise)
    tnc._USE_TRITON = True
    env_n._use_triton_fast = True
    max_th_n = float((out_n_tri["th_deg"] - th_n_ref["th_deg"]).abs().max())
    max_pwm_n = float((out_n_tri["pwm"] - th_n_ref["pwm"]).abs().max())
    print(f"  MLP Dynamic-Noise Rollout (T={T}, 1.2 LSB): max |th_deg|={max_th_n:.3e}, max |pwm|={max_pwm_n:.3e}")
    assert max_th_n < 1e-3 and max_pwm_n == 0.0

    # Confirm auto-sampling (theta_noise=None) actually injects noise vs zero-noise
    env_n.reset(init_state=torch.tensor([[0.0, 0.0, 0.03, 0.0]], device=dev).expand(B, 4).contiguous())
    out_auto = env_n.rollout_mlp(model, T, targets=targets, disturbs=disturbs)
    env_z = nne.FurutaTorchEnv(batch_size=B, device=str(dev), domain_rand=False, quantize_sensors=True, use_hw_fric_comp=True, adc_noise_lsb=0.0, ode_method="heun")
    env_z.reset(init_state=torch.tensor([[0.0, 0.0, 0.03, 0.0]], device=dev).expand(B, 4).contiguous())
    out_z = env_z.rollout_mlp(model, T, targets=targets, disturbs=disturbs)
    assert float((out_auto["pwm"] - out_z["pwm"]).abs().max()) > 1.0, "Triton auto adc_noise_lsb failed to inject noise!"


def test_eval_benchmarks_parity(dev: torch.device) -> None:
    print("=== [6] 6000-Step + COM8 Flex Benchmark Suite Parity (Triton vs PyTorch Reference) ===")
    ckpt = _load_ckpt_state(os.path.join(SIM_DIR, "mlp_ctrl_q88.pt"), dev)
    model = tnc.MLPControllerQ88().to(dev)
    model.load_state_dict(ckpt)
    model.eval()

    tnc._USE_TRITON = True
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m_nn = tnc.evaluate_closed_loop_benchmarks(model, dev, label="Triton NN Q8.8")
    torch.cuda.synchronize()
    dt_nn = time.perf_counter() - t0

    tnc._USE_TRITON = False
    m_nn_ref = tnc.evaluate_closed_loop_benchmarks(model, dev, label="PyTorch Ref NN Q8.8")
    tnc._USE_TRITON = True

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m_exp = tnc.evaluate_policy_benchmarks(tnc.nonlinear_expert_policy_q88, dev, label="Triton Expert")
    torch.cuda.synchronize()
    dt_exp = time.perf_counter() - t0
    print(f"  Eval Wall-Clock: MLP 6000x8 = {dt_nn*1000:.2f} ms (score={m_nn['composite_score']:.3f}), Expert 6000x8 = {dt_exp*1000:.2f} ms (score={m_exp['composite_score']:.3f})")
    max_metric_diff = max(abs(float(m_nn[k]) - float(m_nn_ref[k])) for k in m_nn)
    print(f"  Triton vs PyTorch 5-Bench max metric diff = {max_metric_diff:.3e}")
    assert max_metric_diff < 1e-2, f"Benchmark Triton parity mismatch: {max_metric_diff}"
    # Phase 2 Notch adds low-frequency phase lag on uncalibrated low-damping b1=0.0025 (calibrated ceiling 3.2)
    assert m_exp["composite_score"] < 3.2 and dt_exp < 2.5, f"Expert benchmark regression: score={m_exp['composite_score']}, dt={dt_exp}"

    # Verify COM8 8-corner Flex Twin Triton vs PyTorch parity
    tnc._USE_TRITON = True
    m_c8 = tnc.evaluate_com8_twin_benchmark(lambda x: model.forward_bit_exact_gpu(x), dev, label="Triton NN Q8.8")
    tnc._USE_TRITON = False
    m_c8_ref = tnc.evaluate_com8_twin_benchmark(lambda x: model.forward_bit_exact_gpu(x), dev, label="PyTorch Ref NN Q8.8")
    tnc._USE_TRITON = True
    max_c8_diff = max(abs(float(m_c8[k]) - float(m_c8_ref[k])) for k in m_c8)
    print(f"  Triton vs PyTorch COM8 Flex max metric diff = {max_c8_diff:.3e}")
    assert max_c8_diff < 1e-2, f"COM8 Flex Triton parity mismatch: {max_c8_diff}"
    assert dt_nn < 2.5, f"NN benchmark wall-clock regression: dt={dt_nn}"
    assert m_nn["composite_score"] < 3.2, f"Phase 2 5-Bench NN regression: score={m_nn['composite_score']}"
    assert m_c8["com8_fell"] == 0.0 and m_c8["com8_hi_amp"] < 35.0, (
        f"Phase 2 COM8 Flex regression: fell={m_c8['com8_fell']}, hi_amp={m_c8['com8_hi_amp']}"
    )


def test_sweep_mlp_configs_parity(dev: torch.device) -> None:
    print("=== [7] Multi-Config sweep_mlp_configs Parity (RTL Filter Preset) ===")
    ckpt = _load_ckpt_state(os.path.join(SIM_DIR, "mlp_ctrl_q88.pt"), dev)
    model = tnc.MLPControllerQ88().to(dev)
    model.load_state_dict(ckpt)
    model.eval()

    steps, n_cfg, b_cfg = 200, 3, 2
    x_scales = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.95, 1.0, 1.05, 1.0, 1.0, 1.0], [1.05, 0.95, 1.0, 1.05, 0.95, 1.0]]
    out_scales = [1.0, 1.10, 0.90]
    init_proto = torch.tensor([[0.0, 0.0, 0.05, 0.0], [0.1, -0.2, -0.04, 0.15]], device=dev)
    targets_proto = torch.zeros((steps,), device=dev)
    targets_proto[100:] = 0.4
    disturbs_proto = torch.zeros((steps,), device=dev)
    disturbs_proto[60:70] = 0.03

    out = nne.sweep_mlp_configs(
        model, x_scales, out_scales,
        steps=steps, batch_per_cfg=b_cfg, device=str(dev), ode_method="rk4",
        domain_rand=False, quantize_sensors=True, use_hw_fric_comp=True,
        deadzone_rad=0.006, dth_iir_alpha=0.12, theta_ma_weights=(0.25, 0.25, 0.25, 0.25),
        init_state_proto=init_proto, targets_proto=targets_proto, disturbs_proto=disturbs_proto,
    )
    assert out["th_deg"].shape == (steps, n_cfg, b_cfg)

    env_ref = nne.FurutaTorchEnv(
        batch_size=n_cfg * b_cfg, device=str(dev), domain_rand=False,
        quantize_sensors=True, use_hw_fric_comp=True, deadzone_rad=0.006,
        ode_method="rk4", dth_iir_alpha=0.12, theta_ma_weights=(0.25, 0.25, 0.25, 0.25),
    )
    env_ref._use_triton_fast = False
    tnc._USE_TRITON = False
    env_ref.reset(init_state=init_proto.unsqueeze(0).expand(n_cfg, b_cfg, 4).reshape(n_cfg * b_cfg, 4).contiguous())
    xs_t = torch.tensor(x_scales, device=dev).unsqueeze(1).expand(n_cfg, b_cfg, 6).reshape(n_cfg * b_cfg, 6)
    os_t = torch.tensor(out_scales, device=dev).unsqueeze(1).expand(n_cfg, b_cfg).reshape(n_cfg * b_cfg)
    rad_to_deg = 180.0 / math.pi
    th_ref, al_ref, pwm_ref = [], [], []
    with torch.no_grad():
        for t in range(steps):
            obs = env_ref.update_target(targets_proto[t].expand(n_cfg * b_cfg))
            xq = torch.round(obs["x_q88"] * xs_t)
            u = torch.clamp(torch.round(model.forward_bit_exact_gpu(xq) * os_t), -2560.0, 2560.0)
            obs, pwm_c = env_ref.step(u, disturb_pend_torque=disturbs_proto[t].expand(n_cfg * b_cfg))
            th_ref.append(env_ref.state[:, 2] * rad_to_deg)
            al_ref.append(env_ref.state[:, 0] * rad_to_deg)
            pwm_ref.append(pwm_c)
    tnc._USE_TRITON = True
    th_ref_t = torch.stack(th_ref, dim=0).reshape(steps, n_cfg, b_cfg)
    al_ref_t = torch.stack(al_ref, dim=0).reshape(steps, n_cfg, b_cfg)
    pwm_ref_t = torch.stack(pwm_ref, dim=0).reshape(steps, n_cfg, b_cfg)

    max_th = float((out["th_deg"] - th_ref_t).abs().max())
    max_al = float((out["al_deg"] - al_ref_t).abs().max())
    max_pwm = float((out["pwm"] - pwm_ref_t).abs().max())
    print(f"  Sweep (N={n_cfg}x{b_cfg}, T={steps}, dth_iir=0.12, MA=0.25x4): max |th_deg|={max_th:.3e}, |al_deg|={max_al:.3e}, |pwm|={max_pwm:.3e}")
    assert max_th < 1e-3 and max_al < 1e-3 and max_pwm <= 1.0


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for Triton parity tests"
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    test_mlp_bit_exact_and_bwd(dev)
    test_fakequant_linear(dev)
    test_expert_parity(dev)
    test_step_inplace_and_bptt(dev)
    test_single_launch_rollout(dev)
    test_eval_benchmarks_parity(dev)
    test_sweep_mlp_configs_parity(dev)
    print(f"ALL UNIT PARITY TESTS PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
