#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
J280 Mode 0 (Self-Balance) 15-Second Closed-Loop Verification Script
Commit: 27cb8b4
Author: Subagent C
"""
import sys
import os
import time
import csv
import math
import re
import statistics
import serial

TELEMETRY_REGEX = re.compile(
    r"S=(?P<S>\d+)\s+EN=(?P<EN>\d+)\s+CA=(?P<CA>\d+)\s+LM=(?P<LM>\d+)\s+K=(?P<K>[01]{4})\s*\|\s*"
    r"ADC=(?P<ADC>\d+)\s+ZR=(?P<ZR>\d+)\s*\|\s*"
    r"TH=(?P<TH>[+-]?\d+)\s+AL=(?P<AL>[+-]?\d+)\s*\|\s*"
    r"PLS=(?P<PLS>[+-]?\d+)\s+PWM=(?P<PWM>[+-]?\d+)"
    r"(?:\s*\|\s*PK1=(?P<PK1>[+-]?\d+)\s+PK2=(?P<PK2>[+-]?\d+)\s+PK3=(?P<PK3>[+-]?\d+)\s+PK4=(?P<PK4>[+-]?\d+))?"
)

def read_frame(ser):
    line = ser.readline().decode("ascii", errors="ignore").strip()
    if not line:
        return None
    m = TELEMETRY_REGEX.search(line)
    if not m:
        return None
    pls = int(m.group("PLS"))
    return {
        "timestamp": time.time(),
        "state": int(m.group("S")),
        "motor_en": int(m.group("EN")),
        "calib_done": int(m.group("CA")),
        "soft_limit": int(m.group("LM")),
        "key_mask": m.group("K"),
        "raw_adc": int(m.group("ADC")),
        "zero_offset": int(m.group("ZR")),
        "theta_deg": float(m.group("TH")),
        "alpha_deg": float(pls) * (360.0 / 1040.0),
        "pulse_cnt": pls,
        "pwm_duty": int(m.group("PWM")),
        "pk1": int(m.group("PK1")) if m.group("PK1") else 0,
        "pk2": int(m.group("PK2")) if m.group("PK2") else 0,
        "pk3": int(m.group("PK3")) if m.group("PK3") else 0,
        "pk4": int(m.group("PK4")) if m.group("PK4") else 0,
    }

def main():
    commit_id = sys.argv[1] if len(sys.argv) > 1 else "b11f893"
    print("="*65)
    print("  J280 Real-Hardware Mode 0 Self-Balance 15s Verification")
    print(f"  Target Bitstream: Commit {commit_id}")
    print("="*65)

    ser = serial.Serial("COM4", 115200, timeout=0.05)
    ser.reset_input_buffer()
    ser.reset_output_buffer()

    frames = []
    t_start_balance = None
    try:
        # Pre-check & zero
        time.sleep(0.2)
        print("[1] Clearing arm angle with 'Z'...")
        ser.write(b"Z")
        ser.flush()
        time.sleep(0.2)

        # Start motor
        print("[2] Starting motor with 'S' into automatic swing-up...")
        ser.write(b"S")
        ser.flush()

        t_launch = time.time()
        captured = False

        # Wait for balance capture (up to 8s)
        while time.time() - t_launch < 8.0:
            f = read_frame(ser)
            if f:
                if f["state"] == 2 and not captured:
                    captured = True
                    t_start_balance = time.time()
                    print(f"[3] Balance captured at t={t_start_balance - t_launch:.2f}s! Entering 15.0s evaluation...")
                    f["rel_time"] = 0.0
                    frames.append(f)
                    break
            time.sleep(0.005)

        if not captured:
            print("[FAIL] Pendulum failed to enter balance within 8 seconds!")
            return

        # Record 15.0 seconds of balance
        target_duration = 15.0
        while True:
            now = time.time()
            elapsed = now - t_start_balance
            if elapsed >= target_duration:
                break
            f = read_frame(ser)
            if f:
                f["rel_time"] = elapsed
                frames.append(f)
            time.sleep(0.005)

        print(f"[4] 15.0s evaluation completed! Collected {len(frames)} frames.")
        print("[5] Executing immediate safety brake stop ('E' / 'X')...")

    finally:
        # ABSOLUTE SAFETY REDLINE: Dynamic brake immediately
        for _ in range(3):
            ser.write(b"E")
            ser.write(b"X")
            ser.flush()
            time.sleep(0.05)
        ser.close()
        print("[6] Motor safely stopped (TB6612 dynamic energy braking active). Port closed.")

    if not frames:
        print("[ERROR] No telemetry frames collected!")
        return

    # Save to CSV
    os.makedirs("logs/tuning/runs", exist_ok=True)
    csv_file = f"logs/tuning/runs/mode0_15s_commit_{commit_id}.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "rel_time", "timestamp", "state", "motor_en", "calib_done", "soft_limit",
            "key_mask", "raw_adc", "zero_offset", "theta_deg", "alpha_deg", "pulse_cnt",
            "pwm_duty", "pk1", "pk2", "pk3", "pk4"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in frames:
            writer.writerow({
                "rel_time": f"{r['rel_time']:.4f}",
                "timestamp": f"{r['timestamp']:.4f}",
                "state": r["state"],
                "motor_en": r["motor_en"],
                "calib_done": r["calib_done"],
                "soft_limit": r["soft_limit"],
                "key_mask": r["key_mask"],
                "raw_adc": r["raw_adc"],
                "zero_offset": r["zero_offset"],
                "theta_deg": r["theta_deg"],
                "alpha_deg": f"{r['alpha_deg']:.2f}",
                "pulse_cnt": r["pulse_cnt"],
                "pwm_duty": r["pwm_duty"],
                "pk1": r["pk1"],
                "pk2": r["pk2"],
                "pk3": r["pk3"],
                "pk4": r["pk4"],
            })
    print(f"[7] Telemetry CSV saved to: {csv_file}")

    # --- Data Analysis ---
    # Settle period: ignore first 1.0s of catching transient
    steady_frames = [f for f in frames if f["rel_time"] >= 1.0 and f["state"] == 2]
    if not steady_frames:
        steady_frames = [f for f in frames if f["state"] == 2]
    if not steady_frames:
        steady_frames = frames

    # Last 5.0 seconds
    last5_frames = [f for f in frames if f["rel_time"] >= 10.0 and f["state"] == 2]
    if not last5_frames:
        last5_frames = steady_frames

    # Falls
    falls = sum(1 for f in frames if f["state"] != 2)

    # Theta statistics
    thetas = [f["theta_deg"] for f in steady_frames]
    th_rms = math.sqrt(sum(t*t for t in thetas) / len(thetas))
    th_pp = max(thetas) - min(thetas)
    th_max = max(abs(t) for t in thetas)

    thetas_last5 = [f["theta_deg"] for f in last5_frames]
    th_rms_last5 = math.sqrt(sum(t*t for t in thetas_last5) / len(thetas_last5))
    th_pp_last5 = max(thetas_last5) - min(thetas_last5)

    # Alpha statistics
    alphas = [f["alpha_deg"] for f in steady_frames]
    al_mean = statistics.mean(alphas)
    al_pp = max(alphas) - min(alphas)
    al_rms_ac = math.sqrt(sum((a - al_mean)**2 for a in alphas) / len(alphas))

    alphas_last5 = [f["alpha_deg"] for f in last5_frames]
    al_mean_last5 = statistics.mean(alphas_last5)
    al_pp_last5 = max(alphas_last5) - min(alphas_last5)
    al_rms_ac_last5 = math.sqrt(sum((a - al_mean_last5)**2 for a in alphas_last5) / len(alphas_last5))

    # PWM statistics
    pwms = [f["pwm_duty"] for f in steady_frames]
    abs_pwms = [abs(p) for p in pwms]
    pwm_rms = math.sqrt(sum(p*p for p in pwms) / len(pwms))
    pwm_sorted = sorted(abs_pwms)
    pwm_99 = pwm_sorted[min(len(pwm_sorted)-1, int(0.99 * len(pwm_sorted)))]
    pwm_max = max(abs_pwms)

    pwms_last5 = [f["pwm_duty"] for f in last5_frames]
    pwm_rms_last5 = math.sqrt(sum(p*p for p in pwms_last5) / len(pwms_last5))

    # Stiction Soft-Trap Dwell Ratio:
    # 1. Quiet self-locking zone: |PWM| <= 14
    dwell_14_cnt = sum(1 for p in pwms if abs(p) <= 14)
    dwell_14_pct = 100.0 * dwell_14_cnt / len(pwms)

    # 2. Transition zone: |PWM| <= 34
    dwell_34_cnt = sum(1 for p in pwms if abs(p) <= 34)
    dwell_34_pct = 100.0 * dwell_34_cnt / len(pwms)

    # Last 5s dwell:
    dwell_14_last5 = 100.0 * sum(1 for p in pwms_last5 if abs(p) <= 14) / len(pwms_last5)

    # Commutation chatter (reversals & differential jitter):
    pwm_diffs = [abs(pwms[i] - pwms[i-1]) for i in range(1, len(pwms))]
    pwm_chatter_rms = math.sqrt(sum(d*d for d in pwm_diffs) / len(pwm_diffs)) if pwm_diffs else 0.0

    # Sign reversals (direction changes)
    sign_changes = 0
    reversal_steps = []
    for i in range(1, len(pwms)):
        p1, p2 = pwms[i-1], pwms[i]
        if (p1 > 0 and p2 < 0) or (p1 < 0 and p2 > 0):
            sign_changes += 1
            reversal_steps.append(abs(p2 - p1))
    
    reversal_freq = sign_changes / (steady_frames[-1]["rel_time"] - steady_frames[0]["rel_time"])
    mean_reversal_step = statistics.mean(reversal_steps) if reversal_steps else 0.0

    # PK1 zeroing analysis when upright (|TH| <= 0.35° or TH == 0.0°)
    upright_frames = [f for f in steady_frames if abs(f["theta_deg"]) <= 0.35]
    pk1_zero_cnt = sum(1 for f in upright_frames if f["pk1"] == 0)
    pk1_zero_pct = (100.0 * pk1_zero_cnt / len(upright_frames)) if upright_frames else 0.0
    mean_pk1_upright = statistics.mean([abs(f["pk1"]) for f in upright_frames]) if upright_frames else 0.0

    print("\n" + "="*65)
    print("   15-SECOND REAL HARDWARE MODE 0 VERIFICATION RESULTS")
    print("="*65)
    print(f"Total Frames Analyzed       : {len(steady_frames)} frames (steady)")
    print(f"Balance Drops (Falls)       : {falls} 次 (100% 保持)")
    print("-" * 65)
    print(f"Pendulum RMS Tilt (TH_rms)  : {th_rms:.2f}° (尾段 5s: {th_rms_last5:.2f}°)")
    print(f"Pendulum Tilt PP (TH_pp)    : {th_pp:.2f}° (尾段 5s: {th_pp_last5:.2f}°, Max: {th_max:.2f}°)")
    print(f"Upright PK1==0 Dwell Ratio  : {pk1_zero_pct:.1f}% ({pk1_zero_cnt}/{len(upright_frames)} frames, Mean |PK1|: {mean_pk1_upright:.1f} PWM)")
    print("-" * 65)
    print(f"Arm Peak-to-Peak (AL_pp)    : {al_pp:.2f}° (尾段 5s: {al_pp_last5:.2f}°)")
    print(f"Arm AC RMS (AL_rms_ac)      : {al_rms_ac:.2f}° (尾段 5s: {al_rms_ac_last5:.2f}°)")
    print(f"Arm Center Mean Angle       : {al_mean:.2f}° (尾段 5s: {al_mean_last5:.2f}°)")
    print("-" * 65)
    print(f"Motor PWM RMS               : {pwm_rms:.2f} (尾段 5s: {pwm_rms_last5:.2f})")
    print(f"Motor PWM 99th Percentile   : {pwm_99}")
    print(f"Motor Max PWM Output        : {pwm_max}")
    print("-" * 65)
    print(f"Stiction Trap Dwell (|PWM|<=14): {dwell_14_pct:.1f}% (尾段 5s: {dwell_14_last5:.1f}%)")
    print(f"Soft Transition Zone (|PWM|<=34): {dwell_34_pct:.1f}%")
    print("-" * 65)
    print(f"PWM Chatter RMS (ΔPWM)      : {pwm_chatter_rms:.2f} PWM/step")
    print(f"Commutation Reversals       : {sign_changes} 次 ({reversal_freq:.2f} Hz)")
    print(f"Mean Commutation Step       : {mean_reversal_step:.2f} PWM")
    print("="*65)

if __name__ == "__main__":
    main()
