#!/usr/bin/env python3
"""
J280 真机开环辨识激励工具 (CMD=0x05)

用途:
  在摆杆由内环 (K1/K2) 立稳的前提下, 旁路转臂位置/速度反馈 (K3=K4=0),
  向转臂叠加一段开环 PWM 阶梯, 同步记录遥测, 用于辨识:
    - 转臂输入增益 k_u (B3)
    - 静/动摩擦阈值与齿隙
    - 摆杆-转臂耦合

安全:
  - 偏置只在 BALANCE 态生效, 摆杆跌落/起摆时硬件自动撤销;
  - 每段结束自动回 0, 脚本退出时强制关闭测试模式;
  - 转臂仍有软限位保护 (±4 圈)。

用法:
  python tools/ident_bias.py --port COM8 --csv-out logs/ident_bias_run1.csv
"""
import argparse
import csv
import os
import struct
import sys
import time

import serial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_extension import TelemetryParser, ExtensionProtocol  # noqa: E402

SYNC_1, SYNC_2 = 0xAA, 0x55
CMD_TEST_BIAS = 0x05


def pack_test_bias(bias: int, enable: bool) -> bytes:
    """CMD=0x05: [bias_hi, bias_lo, flags] 3 字节载荷 + 校验"""
    payload = struct.pack(">hB", int(max(-1000, min(1000, bias))), 1 if enable else 0)
    chk = (CMD_TEST_BIAS + sum(payload)) & 0xFF
    return bytes([SYNC_1, SYNC_2, CMD_TEST_BIAS]) + payload + bytes([chk])


# 开环 PWM 阶梯: (偏置, 持续时间 s)
STAIRCASE = [
    (0, 0.5),
    (40, 0.6), (80, 0.6), (120, 0.6), (160, 0.6), (200, 0.6),
    (120, 0.4), (40, 0.4), (0, 0.6),
    (-40, 0.6), (-80, 0.6), (-120, 0.6), (-160, 0.6), (-200, 0.6),
    (-120, 0.4), (-40, 0.4), (0, 0.6),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv-out", default="logs/ident_bias_run1.csv")
    ap.add_argument("--target-deg", type=float, default=0.0,
                    help="模式 1 的目标角 (测试模式下 K3=0, 该值不影响转臂)")
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    print(f"[OK] 串口 {args.port} 已打开")

    # 1. 检查是否已处于 BALANCE 态；未立稳则自动执行起摆流程
    holder = {"frame": None}

    def read_state(sec: float) -> int:
        end = time.time() + sec
        st = -1
        while time.time() < end:
            line = ser.readline().decode("ascii", errors="ignore").strip()
            f = TelemetryParser.parse_line(line) if line else None
            if f:
                holder["frame"] = f
                st = f.state
                if st == 2:
                    return 2
        return st

    state = read_state(1.0)
    if state != 2:
        print(f"[WAIT] 当前 S={state}，自动起摆中...")
        ser.write(b"R"); time.sleep(0.3)
        ser.write(b"Z"); time.sleep(0.2)
        ser.write(b"1")
        state = read_state(12.0)
        if state != 2:
            print(f"[ABORT] 起摆失败 (S={state})，请手动扶稳后重试")
            ser.close()
            return 1
        time.sleep(1.5)   # 等待捕获瞬态收敛
    print("[OK] 已处于倒立自平衡状态")

    # 2. 切到 Mode 1（启用正常闭环），目标角取当前转臂角（位置误差为 0，避免轨迹抢激励）
    tgt = holder["frame"].alpha_deg_precise if holder["frame"] else args.target_deg
    print(f"[INFO] 模式 1 目标角 = 当前转臂角 {tgt:+.2f}°")
    pkt = ExtensionProtocol.pack_traj_target(
        target_deg=tgt, duration_ms=2048,
        mode_sel=1, feedforward=False)
    ser.write(pkt)
    time.sleep(0.3)

    # 3. 打开测试模式（偏置 0）
    ser.write(pack_test_bias(0, True))
    time.sleep(0.3)

    rows = []
    t0 = time.time()
    print(f"{'t(s)':>6} {'bias':>5} {'S':>2} {'AL(deg)':>9} {'TH(deg)':>8} {'PWM':>6}")
    print("-" * 48)

    try:
        for bias, dur in STAIRCASE:
            ser.write(pack_test_bias(bias, True))
            step_end = time.time() + dur
            while time.time() < step_end:
                line = ser.readline().decode("ascii", errors="ignore").strip()
                f = TelemetryParser.parse_line(line) if line else None
                if not f:
                    continue
                rec = f.to_dict()
                rec["t"] = time.time() - t0
                rec["bias"] = bias
                rows.append(rec)
                if len(rows) % 8 == 0:
                    print(f"{rec['t']:6.2f} {bias:5d} {f.state:2d} "
                          f"{f.alpha_deg_precise:9.2f} {f.theta_deg:8.1f} {f.pwm_duty:6d}")
    finally:
        # 4. 强制关闭测试模式
        try:
            ser.write(pack_test_bias(0, False))
            ser.write(pack_test_bias(0, False))
        except Exception:
            pass
        ser.close()
        print("[OK] 测试模式已关闭，串口已释放")

    fields = ["t", "bias", "state", "motor_en", "calib_done", "soft_limit", "key_mask",
              "raw_adc", "zero_offset", "theta_deg", "alpha_deg", "alpha_deg_precise",
              "pulse_cnt", "pwm_duty", "pk1", "pk2", "pk3", "pk4"]
    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
    with open(args.csv_out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[OK] 已保存 {len(rows)} 帧 -> {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
