# -*- coding: utf-8 -*-
"""
[阶段二扩展] J280 旋转倒立摆全圆周统一神经网络控制器 (7-32-32-1, Q8.8) 训练脚本
================================================================================
功能描述:
  在阶段一平衡与定点自锁神经网络 (6-32-32-1) 验证通过的基础上，提供阶段二
  从下垂态 (theta = pi) 自主起摆并无缝切入天顶直立平衡的全圆周统一神经网络训练。

输入特征 (7 维有符号 16-bit Q8.8):
  x0: sin(theta)           (64 点象限 LUT 量化, [-256, +256])
  x1: cos(theta) - 1       (64 点象限 LUT 量化, 天顶为 0, 下垂为 -512)
  x2: dtheta_q16 >>> 8     (摆杆角速度, 1 rad/s = 256 LSB)
  x3: alpha_err_coarse     (转臂位置粗误差, 钳位 ±30°)
  x4: dalpha               (转臂角速度)
  x5: alpha_err_fine       (转臂靶心精细误差)
  x6: u_prev_q88           (上一拍控制量记忆)
"""

from __future__ import annotations
import os
import math
import time
import argparse
from typing import Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_env import FurutaTorchEnv, sat_signed, rshift_signed_ste
from train_nn_ctrl import FakeQuantLinearQ88


def build_fullcircle_inputs_q88(
    theta_rad: torch.Tensor,
    dtheta_rad_s: torch.Tensor,
    alpha_err_phys: torch.Tensor,
    dalpha_phys_s: torch.Tensor,
    u_prev_q88: torch.Tensor,
) -> torch.Tensor:
    """
    构造 7 维全圆周连续无奇异点 Q8.8 输入特征 (模拟 64 点 LUT 角度量化)
    """
    # 模拟 10-bit (1024 点全圆周 / 256 点单象限) 高精度角度量化
    lut_step = (2.0 * math.pi) / 1024.0
    theta_q = theta_rad + (torch.round(theta_rad / lut_step) * lut_step - theta_rad).detach()

    # 将 sin(theta) 缩放比例从 * 256.0 提升至 * 2048.0 (Q4.11 定点标度，天顶附近与 Stage 1 对齐，分辨率 0.028°/LSB)
    sin_th_q88 = sat_signed(torch.sin(theta_q) * 2048.0, -32768, 32767)
    cos_m1_q88 = sat_signed((torch.cos(theta_q) - 1.0) * 2048.0, -4096, 0)
    dtheta_q88 = sat_signed(dtheta_rad_s * 256.0, -32768, 32767)

    alpha_err_ctrl_q16 = alpha_err_phys * 17039.36
    dalpha_ctrl_q16 = dalpha_phys_s * 17039.36

    alpha_clamped = torch.clamp(alpha_err_ctrl_q16, -8922.0, 8922.0)
    x3 = sat_signed(rshift_signed_ste(alpha_clamped, 4), -32768, 32767)
    x4 = sat_signed(rshift_signed_ste(dalpha_ctrl_q16, 6), -32768, 32767)
    x5 = sat_signed(rshift_signed_ste(alpha_err_ctrl_q16, 2), -1024, 1024)
    x6 = sat_signed(u_prev_q88, -2560, 2560)

    return torch.stack([sin_th_q88, cos_m1_q88, dtheta_q88, x3, x4, x5, x6], dim=-1)


class FullCircleMLPControllerQ88(nn.Module):
    """7 -> 32 -> 32 -> 1 全圆周起摆+平衡定点 Q8.8 神经网络"""

    def __init__(self):
        super().__init__()
        self.fc1 = FakeQuantLinearQ88(7, 32)
        self.fc2 = FakeQuantLinearQ88(32, 32)
        self.fc3 = FakeQuantLinearQ88(32, 1)

    def forward(self, x_q88: torch.Tensor) -> torch.Tensor:
        h1 = sat_signed(F.relu(self.fc1(x_q88)), 0, 32767)
        h2 = sat_signed(F.relu(self.fc2(h1)), 0, 32767)
        u_out = sat_signed(self.fc3(h2).squeeze(-1), -2560, 2560)
        return u_out


def hybrid_swingup_balance_expert_q88(
    theta_rad: torch.Tensor,
    dtheta_rad_s: torch.Tensor,
    alpha_err_phys: torch.Tensor,
    dalpha_phys_s: torch.Tensor,
    u_prev_q88: torch.Tensor,
) -> torch.Tensor:
    """
    结合能量泵起摆 (swing_up_ctrl.v) 与天顶软捕获平衡的统一连续专家策略:
    - 解决静止下垂态 (theta=pi, dtheta=0) 起摆死锁: 增加起振 kick 初始力矩
    - 解决捕获区 (12° ~ 22°) 正负相消: 能量达到天顶时及时关断泵能，避免泵能与阻尼刹车直接线性对抗抵消
    """
    # 将角度折算至 [-pi, pi]
    th_wrap = torch.atan2(torch.sin(theta_rad), torch.cos(theta_rad))

    # 1. 天顶平衡控制律 (|theta| < 22° 内主导)
    v_bal = (
        24.5 * th_wrap
        + 2.35 * dtheta_rad_s
        + 1.10 * torch.clamp(alpha_err_phys, -0.52, 0.52)
        + 1.45 * dalpha_phys_s
    )

    # 2. 能量泵起摆控制律 + 转臂居中回拉约束
    # E_norm = 0.5 * (dtheta / w0)^2 + (cos(theta) - 1), w0 ≈ 8.06 rad/s
    w0 = 8.06
    e_norm = 0.5 * ((dtheta_rad_s / w0) ** 2) + (torch.cos(th_wrap) - 1.0)

    # 机械能门控: 机械能接近或达到天顶 (e_norm >= 0) 时关断能量泵，杜绝过冲与阻尼对抗
    pump_energy_gate = torch.clamp(-e_norm / 0.10, min=0.0, max=1.0)

    # 动态方向因子
    phase = torch.tanh(4.0 * dtheta_rad_s * torch.cos(th_wrap))
    v_pump_raw = -5.5 * pump_energy_gate * phase

    # 静止下垂态 (theta ≈ pi, dtheta ≈ 0) 起摆死锁消除:
    # 采用总机械能门控 (仅当 e_norm < -1.98 即极接近下垂静止最低能量时才触发 kick，回摆反转顶点绝不误刹车)
    is_dead_center = torch.sigmoid((-1.98 - e_norm) * 50.0)
    v_kick = 3.8 * torch.where(torch.sin(th_wrap) < -0.02, -torch.ones_like(th_wrap), torch.ones_like(th_wrap))
    v_pump_acc = (1.0 - is_dead_center) * v_pump_raw + is_dead_center * v_kick

    # 转臂居中回拉约束
    v_pump = v_pump_acc - 1.8 * alpha_err_phys - 0.9 * dalpha_phys_s

    # 3. 捕获区平滑融合 (避免正负相消):
    # 当接近天顶 (|th| < 22° = 0.38 rad) 且角速度已衰减进入可捕获范围时，平滑切入平衡控制律
    gate_upright = torch.sigmoid((0.38 - torch.abs(th_wrap)) * 12.0) * torch.sigmoid((4.0 - torch.abs(dtheta_rad_s)) * 2.5)
    v_cmd = gate_upright * v_bal + (1.0 - gate_upright) * v_pump
    v_smooth = 0.85 * v_cmd + 0.15 * (u_prev_q88 / 213.333)
    return torch.clamp(v_smooth * (2560.0 / 12.0), -2560.0, 2560.0)


def evaluate_fullcircle_swingup(
    model: FullCircleMLPControllerQ88,
    device: torch.device,
    steps: int = 3500,
    ode_method: str = "rk4",
) -> Tuple[float, float]:
    """闭环 3.5s 时域起摆+平衡捕获仿真验证 (16-step CUDAGraph 复用环形缓冲区，零同步/零差分)"""
    env = FurutaTorchEnv(
        batch_size=1,
        device=str(device),
        domain_rand=False,
        quantize_sensors=True,
        use_hw_fric_comp=True,
        ode_method=ode_method,
    )
    init_s = torch.tensor([[0.0, 0.0, math.pi, 0.0]], device=device)
    env.reset(init_state=init_s, target_alpha=torch.tensor([0.0], device=device))
    u_prev = torch.zeros(1, device=device)
    th_rec = torch.empty(steps, device=device, dtype=torch.float32)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if device.type == "cuda" and steps >= 16:
                # 16 为 LCM(4, 8, 16): 捕获 16 步后所有环形缓冲区指针准确回归初始相位
                snap = {k: v.clone() for k, v in env.__dict__.items() if torch.is_tensor(v)}
                th_blk = torch.empty(16, device=device, dtype=torch.float32)

                def _step_blk16() -> None:
                    for k in range(16):
                        st = env.state
                        x_fc = build_fullcircle_inputs_q88(
                            st[:, 2], st[:, 3], st[:, 0] - env.applied_target_alpha, st[:, 1], u_prev
                        )
                        u_pred = model(x_fc)
                        env.step(u_pred)
                        u_prev.copy_(u_pred)
                        th_blk[k] = env.state[0, 2]

                def _restore_snap() -> None:
                    for k, v in snap.items():
                        getattr(env, k).copy_(v)
                    u_prev.zero_()
                    env._ma4_ptr = 0
                    env._fir8_ptr = 0
                    env._fir16_ptr = 0

                cap_stream = torch.cuda.Stream(device=device)
                with torch.cuda.stream(cap_stream):
                    _step_blk16()
                torch.cuda.synchronize()
                _restore_snap()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=cap_stream):
                    _step_blk16()
                _restore_snap()

                n_blk = steps // 16
                for b in range(n_blk):
                    graph.replay()
                    base = b * 16
                    th_rec[base : base + 16].copy_(th_blk)

                for step in range(n_blk * 16, steps):
                    st = env.state
                    x_fc = build_fullcircle_inputs_q88(
                        st[:, 2], st[:, 3], st[:, 0] - env.applied_target_alpha, st[:, 1], u_prev
                    )
                    u_pred = model(x_fc)
                    env.step(u_pred)
                    u_prev.copy_(u_pred)
                    th_rec[step] = env.state[0, 2]
            else:
                for step in range(steps):
                    st = env.state
                    x_fc = build_fullcircle_inputs_q88(
                        st[:, 2], st[:, 3], st[:, 0] - env.applied_target_alpha, st[:, 1], u_prev
                    )
                    u_pred = model(x_fc)
                    env.step(u_pred)
                    u_prev.copy_(u_pred)
                    th_rec[step] = env.state[0, 2]
    finally:
        if was_training:
            model.train()

    th_np = th_rec.cpu().numpy()
    th_deg = ((th_np + math.pi) % (2.0 * math.pi) - math.pi) * (180.0 / math.pi)
    abs_th = np.abs(th_deg)
    min_th = float(np.min(abs_th))
    final_th = float(np.mean(abs_th[-500:]))
    return min_th, final_th


def train_fullcircle_swingup(
    epochs: int = 600,
    batch_half: int = 2048,
    ckpt_out: Optional[str] = None,
    skip_save: bool = False,
) -> FullCircleMLPControllerQ88:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    model = FullCircleMLPControllerQ88().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)

    n_half = int(batch_half)
    n_total = 2 * n_half
    zeros_u = torch.zeros(n_total, device=device)
    ones_w = torch.ones(n_total, device=device)

    print(f"=== [Stage 2 Extension] 训练 7-32-32-1 全圆周自主起摆+平衡统一神经网络 (B={n_total}, epochs={epochs}) ===")
    for ep in range(1, epochs + 1):
        # 50% 采样全圆周起摆区 [-pi, pi], 50% 采样天顶捕获与平衡区 [-0.45, +0.45]
        th_swing = torch.empty(n_half, device=device).uniform_(-math.pi, math.pi)
        th_bal = torch.empty(n_half, device=device).uniform_(-0.45, 0.45)
        th = torch.cat([th_swing, th_bal])

        dth_swing = torch.empty(n_half, device=device).uniform_(-10.0, 10.0)
        dth_bal = torch.empty(n_half, device=device).uniform_(-2.5, 2.5)
        dth = torch.cat([dth_swing, dth_bal])

        ea = torch.empty(n_total, device=device).uniform_(-1.5, 1.5)
        da = torch.empty(n_total, device=device).uniform_(-3.5, 3.5)

        # 两步自回归采样生成 up (先以 up=0 计算专家输出 u_base，再叠加 uniform_(-150, 150))
        with torch.no_grad():
            u_base = hybrid_swingup_balance_expert_q88(th, dth, ea, da, zeros_u)
            up = torch.clamp(
                u_base + torch.empty_like(u_base).uniform_(-150.0, 150.0),
                -2560.0,
                2560.0,
            )
            x_q88 = build_fullcircle_inputs_q88(th, dth, ea, da, up)
            y_q88 = hybrid_swingup_balance_expert_q88(th, dth, ea, da, up)

        pred_q88 = model(x_q88)
        loss = torch.mean(((pred_q88 - y_q88) / 256.0) ** 2)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if ep % 150 == 0 or ep == 1:
            mae_pwm = torch.mean(torch.abs(pred_q88 - y_q88)).item() * (1000.0 / 2560.0)
            print(f"  Epoch {ep:4d}/{epochs} | Loss: {loss.item():.4f} | MAE: {mae_pwm:.2f} PWM", flush=True)

    if not skip_save:
        ckpt_path = ckpt_out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlp_swingup_q88.pt")
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
        print(f"Saved full-circle swing-up NN checkpoint to {ckpt_path}")

    # 闭环 3.5s 时域起摆+平衡捕获仿真验证 (从下垂静止态 theta=pi, dtheta=0 出发)
    print("\n--- [Validation] 闭环 3.5s 全圆周自主起摆仿真测试 ---")
    t_eval0 = time.perf_counter()
    min_th, final_th = evaluate_fullcircle_swingup(model, device, steps=3500)
    t_eval = time.perf_counter() - t_eval0
    print(f"  起摆最高点接近天顶距离: {min_th:.2f}°, 最终稳态|theta|: {final_th:.2f}° (eval={t_eval:.3f}s, total={time.time()-t0:.2f}s)")
    return model


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="7-32-32-1 Full-Circle Swingup + Balance Q8.8 NN")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-half", type=int, default=2048)
    parser.add_argument("--ckpt-out", type=str, default=None)
    parser.add_argument("--skip-save", action="store_true")
    args = parser.parse_args(argv)
    train_fullcircle_swingup(
        epochs=args.epochs,
        batch_half=args.batch_half,
        ckpt_out=args.ckpt_out,
        skip_save=args.skip_save,
    )


if __name__ == "__main__":
    main()
