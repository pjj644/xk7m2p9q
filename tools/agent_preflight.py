# -*- coding: utf-8 -*-
r"""
tools/agent_preflight.py - Single-Command Agent Handoff Preflight & Hardware Probe Harness

Runs a fast, non-destructive verification suite so any taking-over developer or AI Agent
can confirm exact software/weights/hardware state in one command:
  1. Unit tests: tools/test_binary_gui.py (40B protocol, GUI SSE/UI, HIL mock loopback)
  2. Weight parity: 6,041-word hex consistency (nn_v2_weights.hex & nn_v2_weights_bank1.hex == .pt)
  3. Pure-int64 NN diag probe & (--full) Lag(0..3ms, 0..8ms) anti-17Hz stress check
  4. Non-destructive COM probe @ 3,000,000 bps (never enables motor) + exact resume command

Usage:
  .\.venv\Scripts\python.exe tools\agent_preflight.py           # fast ~4s check
  .\.venv\Scripts\python.exe tools\agent_preflight.py --full    # adds int64 lag stress gate (~9s)
  .\.venv\Scripts\python.exe tools\agent_preflight.py --require-hw  # exits non-zero if COM disconnected
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.board_state_protocol import BinaryFrameStreamParser


def load_hex_words(path: Path) -> List[int]:
    words: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("//"):
                words.append(int(s, 16) & 0xFFFF)
    return words


def check_unit_suite() -> Dict[str, Any]:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tools"), pattern="test_binary_gui.py")
    res = unittest.TextTestRunner(stream=open(os.devnull, "w"), verbosity=0).run(suite)
    return {
        "ok": res.wasSuccessful(),
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
    }


def check_weight_parity() -> Dict[str, Any]:
    from simulation.nn_v2_ctrl import StatefulMultiHorizonNNQ88

    b0_path = ROOT / "furuta_lqr_ctrl/src/nn_v2_weights.hex"
    b1_path = ROOT / "furuta_lqr_ctrl/src/nn_v2_weights_bank1.hex"
    pt_path = ROOT / "simulation/mlp_ctrl_v2_step4_bank1.pt"

    b0_words = load_hex_words(b0_path) if b0_path.is_file() else []
    b1_words = load_hex_words(b1_path) if b1_path.is_file() else []
    parity_ok = False
    if b1_words and pt_path.is_file():
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck.get("model_state_dict", ck))
        m = StatefulMultiHorizonNNQ88()
        m.load_state_dict(sd, strict=True)
        d = m.export_deployed_integer_dict()
        order = [
            d["gru_z_w"], d["gru_z_b"], d["gru_r_w"], d["gru_r_b"], d["gru_n_w"], d["gru_n_b"],
            d["fc1_w"], d["fc1_b"], d["fc2_w"], d["fc2_b"], d["fc_out0_w"], d["fc_out0_b"],
        ]
        flat = [int(x) & 0xFFFF for arr in order for x in arr.flatten().astype(np.int32).tolist()]
        parity_ok = (len(flat) == 6041 and flat == b1_words)

    ok = (len(b0_words) == 6041) and (len(b1_words) == 6041) and parity_ok
    return {
        "ok": ok,
        "bank0_words": len(b0_words),
        "bank1_words": len(b1_words),
        "bank1_pt_parity": parity_ok,
    }


@torch.no_grad()
def check_diag_and_lag(full: bool = False) -> Dict[str, Any]:
    from simulation.nn_env import FurutaTorchEnv, compute_sustain_lock_metrics, u_q88_to_pwm
    from simulation.nn_v2_ctrl import MultiScalePreprocQ88, StatefulMultiHorizonNNQ88
    from simulation.train_nn_step4_hil import (
        HardwareLagWrapper,
        apply_hw_domain_rand_rig_span,
        evaluate_16hz_df_int64,
        extract_exact_hw_obs_from_env,
    )

    pt_path = ROOT / "simulation/mlp_ctrl_v2_step4_bank1.pt"
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    m = StatefulMultiHorizonNNQ88()
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    pre = MultiScalePreprocQ88(enc_scale_shift=0)

    diag: Dict[str, Dict[str, int]] = {}
    cases = [
        ("zero_lock", 0.0, 0.0, 0.0, 0.0),
        ("med_th_2p11", 2.11, 0.0, 0.0, 0.0),
        ("deriv_1p0", 0.0, 1.0, 0.0, 0.0),
        ("nn1_entry", -1.06, -0.60, 8.65, 0.19),
    ]
    for name, th_d, dth_r, al_d, dal_r in cases:
        pre.reset(1, torch.device("cpu"))
        h = torch.zeros((1, m.gru_hidden), dtype=torch.int64)
        up = torch.zeros(1, dtype=torch.int64)
        p0, p_st = 0, 0
        for k in range(120):
            x = pre.step_int_exact(
                torch.tensor([int(round(math.radians(th_d) * 65536.0))], dtype=torch.int64),
                torch.tensor([int(round(dth_r * 65536.0))], dtype=torch.int64),
                torch.tensor([int(round(math.radians(al_d) * 17039.36))], dtype=torch.int64),
                torch.tensor([int(round(dal_r * 17039.36))], dtype=torch.int64),
                up,
            )
            u0_i, _, h = m.forward_step_int_exact(x, h)
            pwm_i = int(max(-1000, min(1000, (int(u0_i.item()) * 25) >> 6)))
            if k == 0:
                p0 = pwm_i
            p_st = pwm_i
            up = u0_i
        diag[name] = {"t0": p0, "steady": p_st}

    diag_ok = (abs(diag["zero_lock"]["steady"]) <= 14) and (abs(diag["deriv_1p0"]["steady"]) <= 260)
    df16 = evaluate_16hz_df_int64(m, device="cpu")
    df16_ok = (df16["df_active_max"] <= 11500.0) and (df16["df_0p5"] <= 1500.0) and (df16.get("df_3p5", 0.0) <= 17500.0)
    stress: Dict[str, Any] = {}
    stress_ok = True

    if full:
        for dly, tm in [(0, 0.0), (2, 0.006), (3, 0.008)]:
            B = 12
            torch.manual_seed(90125)
            env = FurutaTorchEnv(batch_size=B, device="cpu", domain_rand=True, profile="real_hw_2026", fric_comp_mode="mute_only", ode_method="heun")
            init_s = torch.tensor([[math.radians(8.65), 0.19, math.radians(-1.06), -0.60]]).repeat(B, 1)
            env.reset(init_state=init_s, target_alpha=torch.zeros(B))
            apply_hw_domain_rand_rig_span(env)
            env.motor_gain_scale = torch.linspace(1.6, 2.5, B)
            env.J1_eff = torch.linspace(0.0026, 0.0040, B)
            env.applied_target_alpha = torch.zeros(B)
            lag = HardwareLagWrapper(B, "cpu")
            lag.reset(delay_ms=dly, tau_m_s=tm)
            pre.reset(B, torch.device("cpu"))
            h = torch.zeros((B, m.gru_hidden), dtype=torch.int64)
            pwms, tms = np.zeros((1800, B)), np.zeros((1800, B))
            for t in range(1800):
                obs = extract_exact_hw_obs_from_env(env, eval_mode=True)
                x = pre.step_int_exact(
                    torch.floor(obs["theta_q16"]).to(torch.int64),
                    torch.floor(obs["dtheta_q16"]).to(torch.int64),
                    torch.floor(obs["alpha_err_ctrl_q16"]).to(torch.int64),
                    torch.floor(obs["dalpha_ctrl_q16"]).to(torch.int64),
                    torch.round(env.u_prev_q88).to(torch.int64),
                )
                u0_i, _, h = m.forward_step_int_exact(x, h)
                u0_f = u0_i.to(torch.float32)
                pwm_raw = u_q88_to_pwm(u0_f)
                u_m = torch.where(pwm_raw.abs() <= 14.0, torch.zeros_like(u0_f), u0_f)
                p_m = torch.where(pwm_raw.abs() <= 14.0, torch.zeros_like(pwm_raw), pwm_raw)
                u_eff = lag.step_motor(u_m) if (dly > 0 or tm > 0.0) else u_m
                if dly > 0 or tm > 0.0:
                    env.pwm_prev.copy_(u_q88_to_pwm(u_eff))
                env.step(u_eff)
                env.u_prev_q88 = u0_f
                pwms[t] = p_m.numpy()
                tms[t] = np.degrees(obs["theta_q16"].numpy() / 65536.0)
            over65 = np.abs(tms) > 6.5
            hw_tr = int(np.sum(np.any(np.abs(tms) > 8.5, axis=0) | np.any(over65[1:] & over65[:-1], axis=0)))
            fft = np.abs(np.fft.rfft(pwms[:, 0] - pwms[:, 0].mean()))
            dom_f = float(np.fft.rfftfreq(1800, 0.001)[int(np.argmax(fft))])
            key = f"dly{dly}_tm{int(tm*1000)}"
            stress[key] = {
                "hw_trips": hw_tr,
                "B": B,
                "pwm_std": round(float(np.std(pwms)), 1),
                "dom_f_hz": round(dom_f, 1),
            }
            if hw_tr > 0 or dom_f > 5.0:
                stress_ok = False

    return {"ok": diag_ok and df16_ok and stress_ok, "diag": diag, "df16": df16, "stress": stress}


def probe_hardware_non_destructive(baud: int = 3_000_000) -> Dict[str, Any]:
    try:
        import serial
        import serial.tools.list_ports as lp
    except Exception as exc:
        return {"connected": False, "ports": [], "error": str(exc)}

    ports = [p.device for p in lp.comports()]
    if not ports:
        return {"connected": False, "ports": [], "note": "No serial COM ports detected."}

    order = [p for p in ("COM4", "COM8") if p in ports] + [p for p in ports if p not in ("COM4", "COM8")]
    for port in order:
        ser = None
        try:
            ser = serial.Serial(port, baudrate=baud, timeout=0.05)
            ser.reset_input_buffer()
            parser = BinaryFrameStreamParser()
            frames = []
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.8:
                raw = ser.read(max(40, ser.in_waiting or 40))
                if raw:
                    frames.extend(parser.feed(raw))
            if frames:
                last = frames[-1]
                return {
                    "connected": True,
                    "ports": ports,
                    "active_port": port,
                    "rate_hz": round(len(frames) / 0.8, 1),
                    "crc_errors": parser.crc_errors,
                    "seq_gaps": parser.seq_gaps,
                    "fsm": last["fsm_name"],
                    "motor_en": bool(last["motor_en"]),
                    "nn_en": bool(last["nn_ctrl_enable"]),
                    "bank": int(last["nn_active_bank"]),
                    "trip": bool(last["nn_safety_trip"]),
                    "adc": int(last["raw_adc"]),
                    "zero_eff": int(last["zero_eff"]),
                    "th_deg": round(float(last["theta_deg"]), 2),
                }
        except Exception:
            continue
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
    return {"connected": False, "ports": ports, "note": "COM ports found but no 3Mbps 40B binary frames."}


def main() -> None:
    p = argparse.ArgumentParser(description="J280 NN Agent Handoff Preflight Harness")
    p.add_argument("--full", action="store_true", help="Include pure-int64 lagged closed-loop stress test")
    p.add_argument("--require-hw", action="store_true", help="Exit 1 if live hardware telemetry is unavailable")
    p.add_argument("--json", type=str, default="", help="Optional path to save preflight report JSON")
    args = p.parse_args()

    t0 = time.perf_counter()
    u_res = check_unit_suite()
    w_res = check_weight_parity()
    m_res = check_diag_and_lag(full=args.full)
    hw_res = probe_hardware_non_destructive()

    sw_ok = u_res["ok"] and w_res["ok"] and m_res["ok"]
    hw_ok = (not args.require_hw) or hw_res["connected"]
    all_ok = sw_ok and hw_ok

    print("=== J280 Agent Preflight Report ===")
    print(f"[1/4] GUI/Protocol/HIL Tests : {'PASS' if u_res['ok'] else 'FAIL'} ({u_res['tests_run']} tests)")
    print(
        f"[2/4] Weight & HEX Parity    : {'PASS' if w_res['ok'] else 'FAIL'} "
        f"(bank0={w_res['bank0_words']}w, bank1={w_res['bank1_words']}w, pt_match={w_res['bank1_pt_parity']})"
    )
    print(
        f"[3/4] Diag Sensitivity Probe : {'PASS' if m_res['ok'] else 'FAIL'} "
        f"(zero={m_res['diag']['zero_lock']['steady']:+d}, med2.11={m_res['diag']['med_th_2p11']['steady']:+d}, "
        f"dth1={m_res['diag']['deriv_1p0']['steady']:+d}, nn1={m_res['diag']['nn1_entry']['steady']:+d})"
    )
    df16 = m_res["df16"]
    print(
        f"      16.2Hz DF Gain Margin  : 0.5d={df16['df_0p5']:.0f}, mid={df16['df_active_max']:.0f} (3.5d={df16.get('df_3p5', 0.0):.0f}) PWM/rad "
        f"(GM={df16['gm_16hz_db']:+4.1f}dB)"
    )
    if m_res["stress"]:
        s_txt = ", ".join(f"{k}:tr={v['hw_trips']}/{v['B']}@{v['dom_f_hz']}Hz" for k, v in m_res["stress"].items())
        print(f"      Lag Stress Gate        : {s_txt}")

    if hw_res["connected"]:
        print(
            f"[4/4] Live Hardware Probe    : ONLINE on {hw_res['active_port']} @ {hw_res['rate_hz']}Hz "
            f"(crc={hw_res['crc_errors']}, FSM={hw_res['fsm']}, NN={int(hw_res['nn_en'])}, "
            f"Bank={hw_res['bank']}, Zero={hw_res['zero_eff']}, ADC={hw_res['adc']}, TH={hw_res['th_deg']:+.2f}deg)"
        )
        port_hint = hw_res["active_port"]
    else:
        print(f"[4/4] Live Hardware Probe    : OFFLINE ({hw_res.get('note', 'disconnected')}, ports={hw_res['ports']})")
        port_hint = "AUTO"

    print("\n--- Quick Resume Runbook ---")
    if not hw_res["connected"]:
        print("  1. Reconnect FPGA USB + motor power, then reload volatile SRAM:")
        print("     powershell -ExecutionPolicy Bypass -File .\\furuta_lqr_ctrl\\eda.ps1 program")
    print(f"  2. Check 3Mbps telemetry & upright zero (~3196..3207): .\\.venv\\Scripts\\python.exe tools\\hil_closed_loop_trainer.py --port {port_hint} --status")
    print(f"  3. Hot-load Bank 1 & run 0/+45 suite:                .\\.venv\\Scripts\\python.exe tools\\hil_closed_loop_trainer.py --port {port_hint} --mode full_suite --duration 15 --hot-load-bank 1 --weights furuta_lqr_ctrl\\src\\nn_v2_weights_bank1.hex --out-dir log\\hil_bank1_v2")
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")

    report = {"ok": all_ok, "units": u_res, "weights": w_res, "diag_stress": m_res, "hardware": hw_res}
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
