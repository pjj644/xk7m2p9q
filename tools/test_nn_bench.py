# -*- coding: utf-8 -*-
"""
J280 旋转倒立摆 神经网络 (NN) 硬件在线基准评测脚本 (40B 二进制遥测版)
==================================================================
流程:
  1. 打开 COM8 @ 3000000 bps，使用 40-byte 二进制协议检测初始状态与 ADC 零位
  2. 发送 '1' 启动电机使能 (开始自动起摆或接入平衡)
  3. 连续采集高帧率状态数据 (最高 1000Hz):
     - 摆杆倾角 TH (deg), 转臂角度 AL (deg), 目标角 TGT (deg)
     - 电机输出 PWM (±1000) 与静摩擦自锁占比 (|PWM| <= 14)
     - 控制状态机 FSM (0:Hanging, 1:Swingup, 2:Balance, 3:Protect)
  4. 评测完成后自动发送 '0'/'E' 停机，并计算真实时间轴与精度/静摩擦锁定指标
"""

import argparse
import sys
import time
import numpy as np
import serial

try:
    from tools.board_state_protocol import (
        BinaryFrameStreamParser,
        STICTION_PWM_THRESHOLD,
        encode_target_0x09,
    )
except ImportError:
    from board_state_protocol import (
        BinaryFrameStreamParser,
        STICTION_PWM_THRESHOLD,
        encode_target_0x09,
    )

DEFAULT_PORT = "COM8"
DEFAULT_BAUD = 3_000_000
DEFAULT_DURATION_SEC = 12.0

FSM_DISPLAY = {
    0: "HANGING(下垂)",
    1: "SWINGUP(起摆)",
    2: "BALANCE(平衡)",
    3: "PROTECT(自锁)",
}


def compute_benchmark_metrics(records: list[dict], duration_sec: float) -> dict:
    """Compute exact time-weighted balance & stiction-lock metrics from binary frames."""
    if not records:
        return {"count": 0}

    bal = [r for r in records if r["fsm_state"] == 2]
    t_span = max(1e-6, records[-1]["time"] - records[0]["time"])
    sample_hz = len(records) / t_span if len(records) > 1 else 0.0

    # Accumulate actual dt spent in FSM=2 rather than assuming a fixed rate.
    bal_dur = 0.0
    for i in range(1, len(records)):
        if records[i]["fsm_state"] == 2 and records[i - 1]["fsm_state"] == 2:
            dt_i = records[i]["time"] - records[i - 1]["time"]
            if 0.0 <= dt_i <= 0.2:
                bal_dur += dt_i

    res = {
        "count": len(records),
        "sample_hz": sample_hz,
        "duration_actual": t_span,
        "bal_count": len(bal),
        "bal_duration": bal_dur,
        "bal_ratio_pct": (bal_dur / max(1e-6, duration_sec)) * 100.0,
    }
    if bal:
        th = np.array([r["theta_deg"] for r in bal], dtype=float)
        al = np.array([r["alpha_deg"] for r in bal], dtype=float)
        tgt = np.array([r["target_deg"] for r in bal], dtype=float)
        pwm = np.array([r["pwm_duty"] for r in bal], dtype=float)
        err = al - tgt
        quiet = np.abs(pwm) <= STICTION_PWM_THRESHOLD
        res.update({
            "first_bal_time": bal[0]["time"],
            "th_max_abs": float(np.max(np.abs(th))),
            "th_mean_abs": float(np.mean(np.abs(th))),
            "th_std": float(np.std(th)),
            "th_rms": float(np.sqrt(np.mean(th ** 2))),
            "al_mean_abs": float(np.mean(np.abs(al))),
            "al_std": float(np.std(al)),
            "err_mean_abs": float(np.mean(np.abs(err))),
            "err_rms": float(np.sqrt(np.mean(err ** 2))),
            "pwm_mean": float(np.mean(pwm)),
            "pwm_std": float(np.std(pwm)),
            "stiction_lock_pct": float(np.mean(quiet) * 100.0),
        })
    return res


def run_benchmark(
    port: str = DEFAULT_PORT,
    baud: int = DEFAULT_BAUD,
    duration_sec: float = DEFAULT_DURATION_SEC,
    target_deg: float | None = None,
) -> dict | None:
    print("=" * 78)
    print("  J280 旋转倒立摆 神经网络 (NN) 硬件在线自动评测 (40B Binary Telemetry)")
    print("=" * 78)
    print(f"打开串口 {port} @ {baud} bps ...")

    try:
        ser = serial.Serial(port, baud, timeout=0.05)
    except Exception as exc:
        print(f"[错误] 无法打开串口 {port}: {exc}")
        return None

    ser.reset_input_buffer()
    parser = BinaryFrameStreamParser()
    time.sleep(0.1)

    print("等待初始二进制遥测帧确认硬件状态...")
    t_wait = time.monotonic()
    init_pkt = None
    while time.monotonic() - t_wait < 2.0:
        chunk = ser.read(max(40, ser.in_waiting or 40))
        pkts = parser.feed(chunk)
        if pkts:
            init_pkt = pkts[-1]
            break

    if not init_pkt:
        print("[警告] 未在 2 秒内收到 40B 二进制遥测帧，请检查板卡固件或波特率设置。")
        ser.close()
        return None

    print(
        f"初始状态: FSM={init_pkt['fsm_name']} EN={int(init_pkt['motor_en'])} "
        f"NN={int(init_pkt['nn_ctrl_enable'])} ADC={init_pkt['raw_adc']} "
        f"ZR={init_pkt['zero_eff']} TH={init_pkt['theta_deg']:+.2f}° AL={init_pkt['alpha_deg']:+.2f}°"
    )

    if target_deg is not None:
        print(f"[PRE] 设置目标角度: {target_deg:+.2f}°")
        ser.write(encode_target_0x09(target_deg))
        ser.flush()
        time.sleep(0.02)

    print("\n[STEP 1] 发送 '1' 启动电机使能...")
    ser.write(b"11")
    ser.flush()

    print(f"[STEP 2] 采集 {duration_sec:.1f}s 高速遥测...")
    print("-" * 78)
    print(f"{'时间(s)':<8} | {'FSM状态':<14} | {'TH(°)':<8} | {'AL(°)':<8} | {'TGT(°)':<8} | {'PWM':<6} | {'自锁':<4}")
    print("-" * 78)

    t0 = time.monotonic()
    last_print = 0.0
    records: list[dict] = []

    try:
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= duration_sec:
                break

            chunk = ser.read(max(40, ser.in_waiting or 40))
            if not chunk:
                continue
            pkts = parser.feed(chunk)
            if not pkts:
                continue

            now_wall = time.monotonic() - t0
            base_up = pkts[-1]["uptime_ms"]
            for pkt in pkts:
                # Reconstruct per-packet timestamp using 1ms hardware uptime_ms relative to batch tail.
                dt_tail = (pkt["uptime_ms"] - base_up) / 1000.0
                rec = dict(pkt)
                rec["time"] = now_wall + (dt_tail if -1.0 < dt_tail <= 0.0 else 0.0)
                records.append(rec)

            latest = pkts[-1]
            if now_wall - last_print >= 0.20:
                last_print = now_wall
                s_str = FSM_DISPLAY.get(latest["fsm_state"], latest["fsm_name"])
                lock_str = "LOCK" if latest["stiction_locked"] else "RUN "
                print(
                    f"{now_wall:6.2f}s  | {s_str:<14} | {latest['theta_deg']:+7.2f} | "
                    f"{latest['alpha_deg']:+7.2f} | {latest['target_deg']:+7.2f} | "
                    f"{latest['pwm_duty']:+5d} | {lock_str}"
                )
    except KeyboardInterrupt:
        print("\n[用户中断] 立即停机...")
    finally:
        print("\n[STEP 3] 发送 'E'/'0' 紧急停机刹车...")
        ser.write(b"E0E0")
        ser.flush()
        time.sleep(0.05)
        ser.close()
        print("串口已安全关闭。")

    stats = compute_benchmark_metrics(records, duration_sec)
    if stats.get("count", 0) == 0:
        print("未采集到有效遥测帧。")
        return stats

    print("\n" + "=" * 78)
    print("  评测统计结果报告 (Benchmark Summary)")
    print("=" * 78)
    print(
        f"链路统计: frames={parser.frames_ok} (~{stats['sample_hz']:.1f} Hz), "
        f"crc_err={parser.crc_errors}, dropped={parser.dropped_packets}"
    )
    if stats["bal_count"] > 0:
        print(f"1. 闭环平衡切入 : t = {stats['first_bal_time']:.2f}s (samples={stats['bal_count']})")
        print(f"2. 平衡保持总时长 : {stats['bal_duration']:.2f}s ({stats['bal_ratio_pct']:.1f}%)")
        print(
            f"3. 摆杆倾角指标 : max|TH|={stats['th_max_abs']:.2f}°, "
            f"mean|TH|={stats['th_mean_abs']:.2f}°, std={stats['th_std']:.2f}° (RMS={stats['th_rms']:.2f}°)"
        )
        print(
            f"4. 转臂定位指标 : mean|err|={stats['err_mean_abs']:.2f}°, "
            f"RMS(err)={stats['err_rms']:.2f}°, std(AL)={stats['al_std']:.2f}°"
        )
        print(
            f"5. 静摩擦自锁 : |PWM|<=14 占比 = {stats['stiction_lock_pct']:.1f}%, "
            f"mean(PWM)={stats['pwm_mean']:+.1f}, std(PWM)={stats['pwm_std']:.1f}"
        )
    else:
        print("未检测到系统切入平衡区 (FSM=2)。")
    print("=" * 78)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="J280 NN Hardware Benchmark (Binary 40B)")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial COM port (default COM8)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate (default 3000000)")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SEC, help="Benchmark seconds")
    parser.add_argument("--target", type=float, default=None, help="Optional initial target arm angle (deg)")
    args = parser.parse_args()
    run_benchmark(port=args.port, baud=args.baud, duration_sec=args.duration, target_deg=args.target)


if __name__ == "__main__":
    main()
