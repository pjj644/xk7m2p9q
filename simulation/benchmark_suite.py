# -*- coding: utf-8 -*-
"""
PyTorch + Triton Benchmark Suite for Furuta Pendulum Simulation & Training.

Measures GPU wall-clock time, throughput (env-steps/s), and peak VRAM (MB)
across environment rollouts, 6000x8 closed-loop evaluation, multi-config sweep,
Stage 1/2/3 training steps, and 3500-step swing-up CUDAGraph evaluation.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Callable, Dict, Tuple

import torch

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

import nn_env as nne
import train_nn_ctrl as tnc
import train_nn_swingup as tns


def _measure_cuda(fn: Callable[[], object], dev: torch.device) -> Tuple[float, float, object]:
    """Synchronizes CUDA, resets peak VRAM stats, executes fn, and returns (sec, peak_mb, result)."""
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    res = fn()
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
    return dt, vram_mb, res


def _load_mlp(dev: torch.device) -> tnc.MLPControllerQ88:
    ck = torch.load(os.path.join(SIM_DIR, "mlp_ctrl_q88.pt"), map_location=dev, weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    model = tnc.MLPControllerQ88().to(dev)
    model.load_state_dict(sd)
    model.eval()
    return model


def bench_pure_step(dev: torch.device, batch_sizes: Tuple[int, ...] = (8, 256, 1024, 2048), steps: int = 500) -> Dict[int, Tuple[float, float]]:
    """Benchmarks FurutaTorchEnv.step() (no_grad, heun, dummy control)."""
    results = {}
    for B in batch_sizes:
        env = nne.FurutaTorchEnv(batch_size=B, device=str(dev), ode_method="heun")
        u_dummy = torch.zeros(B, device=dev, dtype=torch.float32)
        env.reset()
        with torch.no_grad():
            for _ in range(10):
                env.step(u_dummy)
            env.reset()

            def _run():
                for _ in range(steps):
                    env.step(u_dummy)

            dt, vram, _ = _measure_cuda(_run, dev)
        results[B] = (dt, vram)
        print(f"[Pure Step  heun T={steps}] B={B:4d} | {dt*1000:7.2f} ms | {(B*steps)/dt:11,.1f} env-steps/s | VRAM={vram:.2f} MB")
    return results


def bench_rollout_mlp(
    model: tnc.MLPControllerQ88,
    dev: torch.device,
    batch_sizes: Tuple[int, ...] = (8, 256, 512, 1024, 2048),
    steps: int = 500,
) -> Dict[int, Tuple[float, float]]:
    """Benchmarks fused single-launch FurutaTorchEnv.rollout_mlp() across batch sizes."""
    results = {}
    for B in batch_sizes:
        env = nne.FurutaTorchEnv(batch_size=B, device=str(dev), ode_method="heun")
        env.reset()
        env.rollout_mlp(model, steps=16)
        env.reset()
        dt, vram, _ = _measure_cuda(lambda: env.rollout_mlp(model, steps=steps), dev)
        results[B] = (dt, vram)
        print(f"[Triton Rollout T={steps}] B={B:4d} | {dt*1000:7.2f} ms | {(B*steps)/dt:11,.1f} env-steps/s | VRAM={vram:.2f} MB")
    return results


def bench_non_triton_rollout(model: tnc.MLPControllerQ88, dev: torch.device, B: int = 256, steps: int = 500) -> Tuple[float, float]:
    """Benchmarks PyTorch-only GPU rollout (cached params + preallocated ring buffers, Triton disabled)."""
    env = nne.FurutaTorchEnv(batch_size=B, device=str(dev), ode_method="heun")
    env._use_triton_fast = False
    prev_flag = tnc._USE_TRITON
    tnc._USE_TRITON = False
    try:
        env.reset()
        env.rollout_mlp(model, steps=10)
        env.reset()
        dt, vram, _ = _measure_cuda(lambda: env.rollout_mlp(model, steps=steps), dev)
    finally:
        tnc._USE_TRITON = prev_flag
    print(f"[PyTorch RingBuf T={steps}] B={B:4d} | {dt*1000:7.2f} ms | {(B*steps)/dt:11,.1f} env-steps/s | VRAM={vram:.2f} MB")
    return dt, vram


def bench_6000x8_eval(model: tnc.MLPControllerQ88, dev: torch.device) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Benchmarks full 6000-step x 8-scenario closed-loop Expert & MLP evaluation."""
    tnc.evaluate_closed_loop_benchmarks(model, dev, label="Warmup NN")
    dt_nn, vram_nn, m_nn = _measure_cuda(
        lambda: tnc.evaluate_closed_loop_benchmarks(model, dev, label="Bench NN 6000x8"), dev
    )
    tnc.evaluate_policy_benchmarks(tnc.nonlinear_expert_policy_q88, dev, label="Warmup Exp")
    dt_exp, vram_exp, m_exp = _measure_cuda(
        lambda: tnc.evaluate_policy_benchmarks(tnc.nonlinear_expert_policy_q88, dev, label="Bench Exp 6000x8"), dev
    )
    print(f"[Eval 6000x8 NN ] {dt_nn*1000:6.2f} ms | score={m_nn['composite_score']:.3f} | VRAM={vram_nn:.2f} MB")
    print(f"[Eval 6000x8 Exp] {dt_exp*1000:6.2f} ms | score={m_exp['composite_score']:.3f} | VRAM={vram_exp:.2f} MB")
    return (dt_nn, vram_nn, m_nn["composite_score"]), (dt_exp, vram_exp, m_exp["composite_score"])


def bench_sweep_configs(model: tnc.MLPControllerQ88, dev: torch.device) -> Tuple[float, float]:
    """Benchmarks N=6 config x B=32 x 2500-step RTL-filter sweep (modeled on sweep_sim_c3_c24.py)."""
    x_scales = [
        [1.0, 1.0, 0.30, 1.0, 0.30, 1.0],
        [1.0, 1.0, 0.60, 0.40, 0.60, 1.0],
        [1.0, 1.0, 0.60, 0.15, 0.60, 1.0],
        [1.0, 1.0, 0.60, 0.00, 0.60, 1.0],
        [1.1, 0.85, 0.65, 0.20, 0.65, 1.0],
        [1.15, 0.80, 0.70, 0.15, 0.70, 1.0],
    ]
    out_scales = [0.45, 0.45, 0.45, 0.45, 0.40, 0.38]
    kwargs = dict(
        steps=2500, batch_per_cfg=32, device=str(dev), ode_method="heun",
        domain_rand=True, quantize_sensors=True, use_hw_fric_comp=True,
        deadzone_rad=0.006, dth_iir_alpha=0.12, theta_ma_weights=(0.25, 0.25, 0.25, 0.25),
    )
    nne.sweep_mlp_configs(model, x_scales[:2], out_scales[:2], steps=20, batch_per_cfg=4, device=str(dev), ode_method="heun")
    dt, vram, out = _measure_cuda(lambda: nne.sweep_mlp_configs(model, x_scales, out_scales, **kwargs), dev)
    total_steps = 6 * 32 * 2500
    print(f"[Sweep 6x32x2500] {dt*1000:6.2f} ms | {total_steps/dt:,.0f} env-steps/s | VRAM={vram:.2f} MB | shape={tuple(out['th_deg'].shape)}")
    return dt, vram


def bench_training_stages(dev: torch.device) -> Dict[str, Tuple[float, float]]:
    """Benchmarks Stage 1 (collect + 150 epochs) and Stage 2/3 (5 iters) across batch sizes."""
    out = {}
    tnc.collect_closed_loop_rollout_buffer(dev)
    dt_col, vram_col, col_res = _measure_cuda(lambda: tnc.collect_closed_loop_rollout_buffer(dev), dev)
    n_samples = int(col_res[0].shape[0])
    print(f"[Stage 1 Collect] {n_samples} samples in {dt_col:.4f}s | VRAM={vram_col:.2f} MB")
    out["s1_collect"] = (dt_col, vram_col)

    m1 = _load_mlp(dev)
    m1.train()
    dt_s1, vram_s1, _ = _measure_cuda(lambda: tnc.train_stage1_bc(m1, dev, epochs=150), dev)
    print(f"[Stage 1 150ep  ] {dt_s1:.4f}s | VRAM={vram_s1:.2f} MB")
    out["s1_150ep"] = (dt_s1, vram_s1)

    base_sd = _load_mlp(dev).state_dict()
    for idx, B in enumerate((256, 512, 1024)):
        m2 = tnc.MLPControllerQ88().to(dev)
        m2.load_state_dict(base_sd)
        if idx == 0:
            tnc.train_stage2_bptt(m2, dev, iterations=1, eval_interval=999, batch_size=B, lr=2.0e-4)
            m2.load_state_dict(base_sd)
        dt2, vram2, _ = _measure_cuda(
            lambda b=B: tnc.train_stage2_bptt(m2, dev, iterations=5, eval_interval=999, batch_size=b, lr=2.0e-4), dev
        )
        out[f"s2_B{B}"] = (dt2, vram2)
        print(f"[Stage 2 5it    ] B={B:4d} | {dt2:.4f}s ({dt2/5:.4f}s/it, {5*5*120*B/dt2:,.0f} env-steps/s) | VRAM={vram2:.2f} MB")

        if idx == 0:
            tnc.train_stage3_robustness(m2, dev, iterations=1, eval_interval=999, batch_size=B, lr=6.0e-5)
        dt3, vram3, _ = _measure_cuda(
            lambda b=B: tnc.train_stage3_robustness(m2, dev, iterations=5, eval_interval=999, batch_size=b, lr=6.0e-5), dev
        )
        out[f"s3_B{B}"] = (dt3, vram3)
        print(f"[Stage 3 5it    ] B={B:4d} | {dt3:.4f}s ({dt3/5:.4f}s/it, {5*3*120*B/dt3:,.0f} env-steps/s) | VRAM={vram3:.2f} MB")
    return out


def bench_swingup_eval(dev: torch.device) -> Tuple[float, float]:
    """Benchmarks 3500-step RK4 swing-up evaluation with 16-step CUDAGraph."""
    m_sw = tns.FullCircleMLPControllerQ88().to(dev).eval()
    tns.evaluate_fullcircle_swingup(m_sw, dev, steps=64, ode_method="rk4")
    dt, vram, (min_th, fin_th) = _measure_cuda(
        lambda: tns.evaluate_fullcircle_swingup(m_sw, dev, steps=3500, ode_method="rk4"), dev
    )
    print(f"[Swingup 3500rk4] {dt*1000:6.2f} ms | min_th={min_th:.2f} deg, final_th={fin_th:.2f} deg | VRAM={vram:.2f} MB")
    return dt, vram


def _warmup_gpu(model: tnc.MLPControllerQ88, dev: torch.device) -> None:
    """Warms up GPU boost clocks and Triton kernel caches before timing."""
    e = nne.FurutaTorchEnv(batch_size=512, device=str(dev), ode_method="heun")
    u0 = torch.zeros(512, device=dev, dtype=torch.float32)
    e.reset()
    with torch.no_grad():
        for _ in range(50):
            e.step(u0)
        e.reset()
        for _ in range(3):
            e.rollout_mlp(model, steps=200)
    torch.cuda.synchronize(dev)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for benchmark_suite.py"
    dev = torch.device("cuda")
    print(f"=== PyTorch + Triton Benchmark Suite on {torch.cuda.get_device_name(0)} ===")
    model = _load_mlp(dev)
    _warmup_gpu(model, dev)

    pure = bench_pure_step(dev)
    roll = bench_rollout_mlp(model, dev)
    py_256 = bench_non_triton_rollout(model, dev, B=256, steps=500)
    (dt_nn, vram_nn, sc_nn), (dt_exp, vram_exp, sc_exp) = bench_6000x8_eval(model, dev)
    dt_swp, vram_swp = bench_sweep_configs(model, dev)
    st = bench_training_stages(dev)
    dt_sw, vram_sw = bench_swingup_eval(dev)

    print("\n=== Summary vs Main Baseline (9659bf8) ===")
    print(f"  500-step Rollout B=8    : baseline 2.8205s (8.19 MB) -> Triton {roll[8][0]*1000:.2f} ms ({2.8205/roll[8][0]:.1f}x, {roll[8][1]:.2f} MB)")
    print(f"  500-step Rollout B=256  : baseline 2.8679s (8.37 MB) -> Triton {roll[256][0]*1000:.2f} ms ({2.8679/roll[256][0]:.1f}x, {roll[256][1]:.2f} MB) | PyTorch RingBuf {py_256[0]:.4f}s")
    print(f"  500-step Rollout B=2048 : baseline 2.8608s (9.87 MB) -> Triton {roll[2048][0]*1000:.2f} ms ({2.8608/roll[2048][0]:.1f}x, {roll[2048][1]:.2f} MB)")
    print(f"  500-step PureStep B=256 : baseline 2.4187s           -> Triton {pure[256][0]*1000:.2f} ms ({2.4187/pure[256][0]:.1f}x)")
    print(f"  500-step PureStep B=2048: baseline 2.4202s           -> Triton {pure[2048][0]*1000:.2f} ms ({2.4202/pure[2048][0]:.1f}x)")
    print(f"  Eval 6000x8 MLP         : baseline 39.2407s (9.45 MB)-> {dt_nn*1000:.2f} ms ({39.2407/dt_nn:.1f}x, {vram_nn:.2f} MB, score={sc_nn:.3f})")
    print(f"  Eval 6000x8 Expert      : baseline 37.5525s (9.45 MB)-> {dt_exp*1000:.2f} ms ({37.5525/dt_exp:.1f}x, {vram_exp:.2f} MB, score={sc_exp:.3f})")
    print(f"  Stage 1 Collect 122880  : baseline 7.1919s (13.39 MB)-> {st['s1_collect'][0]:.4f}s ({7.1919/st['s1_collect'][0]:.1f}x, {st['s1_collect'][1]:.2f} MB)")
    print(f"  Stage 1 Collect+150ep   : baseline 11.6501s(37.64 MB)-> {st['s1_150ep'][0]:.4f}s ({11.6501/st['s1_150ep'][0]:.1f}x, {st['s1_150ep'][1]:.2f} MB)")
    print(f"  Stage 2 5it B=256 / B=512: baseline 58.4260s(76.96 MB)-> {st['s2_B256'][0]:.4f}s ({58.4260/st['s2_B256'][0]:.1f}x) / B=512 {st['s2_B512'][0]:.4f}s ({st['s2_B512'][1]:.2f} MB)")
    print(f"  Stage 3 5it B=256 / B=512: baseline 30.5767s(65.34 MB)-> {st['s3_B256'][0]:.4f}s ({30.5767/st['s3_B256'][0]:.1f}x) / B=512 {st['s3_B512'][0]:.4f}s ({st['s3_B512'][1]:.2f} MB)")
    print(f"  Sweep 6x32x2500 (RTL)   : {dt_swp*1000:.2f} ms ({vram_swp:.2f} MB)")
    print(f"  Swingup 3500-step Eval  : baseline 22.4155s          -> {dt_sw*1000:.2f} ms ({22.4155/dt_sw:.1f}x, {vram_sw:.2f} MB)")


if __name__ == "__main__":
    main()
