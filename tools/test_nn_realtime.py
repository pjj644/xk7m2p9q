# -*- coding: utf-8 -*-
"""
J280 旋转倒立摆 神经网络 (NN) 实机控制与高速二进制遥测终端
============================================================
功能:
  1. 连接串口 (默认 COM8 @ 2000000 bps)，解析 40-byte 二进制遥测帧
  2. 实时打印 FSM 状态、摆杆倾角 TH、转臂角度 AL、目标 TGT、PWM 与静摩擦自锁状态
  3. 支持终端交互指令:
     - 1       : 启动电机使能
     - 0 / e   : 紧急停机刹车
     - n       : 切换 NN / 对比基准核 (仅命令行工具可用)
     - z       : 转臂编码器归零
     - c       : 摆杆垂直零位标定
     - t <deg> : 下发目标角度 (-360..+360°)
     - q       : 停机并退出
"""

import argparse
import sys
import threading
import time
import serial

try:
    from tools.board_state_protocol import (
        BinaryFrameStreamParser,
        encode_target_0x09,
    )
except ImportError:
    from board_state_protocol import (
        BinaryFrameStreamParser,
        encode_target_0x09,
    )

DEFAULT_PORT = "COM8"
DEFAULT_BAUD = 2_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description="J280 NN Real-Time Telemetry Console (Binary 40B)")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial COM port (default COM8)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate (default 2000000)")
    args = parser.parse_args()

    print("=" * 74)
    print("  J280 旋转倒立摆 实机在线测试终端 (40B Compact Binary)")
    print("=" * 74)
    print(f"尝试打开串口 {args.port} @ {args.baud} bps ...")

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
    except Exception as exc:
        print(f"[错误] 无法打开串口 {args.port}: {exc}")
        return

    ser.reset_input_buffer()
    tx_lock = threading.Lock()
    running = True

    def write_bytes(payload: bytes) -> None:
        with tx_lock:
            ser.write(payload)
            ser.flush()

    print(f"串口 {args.port} 打开成功! 输入指令后回车:")
    print("  1       : 启动使能")
    print("  0 / e   : 紧急停机")
    print("  z       : 转臂归零")
    print("  c       : 垂直零位标定")
    print("  t <deg> : 下发目标角度 (例如 t 90 或 t -45)")
    print("  n       : 在线切换 NN / 对比核")
    print("  q       : 停机并退出")
    print("-" * 74)

    def input_worker() -> None:
        nonlocal running
        while running:
            try:
                raw = sys.stdin.readline()
                if not raw:
                    break
                cmd = raw.strip()
                if not cmd:
                    continue
                low = cmd.lower()
                if low == "q":
                    print("\n--> 正在停机并退出...")
                    write_bytes(b"E0")
                    time.sleep(0.05)
                    running = False
                    break
                if low in ("t", "target") or low.startswith("t "):
                    parts = low.split()
                    if len(parts) == 2:
                        deg = max(-360.0, min(360.0, float(parts[1])))
                        write_bytes(encode_target_0x09(deg))
                        print(f"\n--> 下发目标角: {deg:+.2f}° (0x09)")
                    else:
                        print("\n[提示] 用法: t <角度>")
                elif low == "1":
                    write_bytes(b"1")
                    print("\n--> 发送: [1] 启动使能")
                elif low in ("0", "e"):
                    write_bytes(b"E0")
                    print("\n--> 发送: [E] 紧急停机")
                elif low == "n":
                    write_bytes(b"N")
                    print("\n--> 发送: [N] 切换控制核")
                elif low == "z":
                    write_bytes(b"Z")
                    print("\n--> 发送: [Z] 转臂归零")
                elif low == "c":
                    write_bytes(b"C")
                    print("\n--> 发送: [C] 垂直零位标定")
                else:
                    write_bytes(cmd.encode("ascii", errors="ignore"))
            except Exception:
                break

    threading.Thread(target=input_worker, daemon=True).start()

    stream = BinaryFrameStreamParser()
    last_print = 0.0
    rate_t0 = time.monotonic()
    rate_cnt = 0
    hz = 0.0

    try:
        while running:
            chunk = ser.read(max(40, ser.in_waiting or 40))
            if not chunk:
                continue
            pkts = stream.feed(chunk)
            if not pkts:
                continue
            rate_cnt += len(pkts)
            now = time.monotonic()
            if now - rate_t0 >= 0.5:
                hz = rate_cnt / (now - rate_t0)
                rate_t0 = now
                rate_cnt = 0

            if now - last_print >= 0.12:
                last_print = now
                p = pkts[-1]
                lock_flag = "LOCK" if p["stiction_locked"] else "RUN "
                core_flag = f"NN(B{p['nn_active_bank']})" if p["nn_ctrl_enable"] else "BASE"
                sys.stdout.write(
                    f"\r[{p['fsm_name']:7s} EN={int(p['motor_en'])} {core_flag}] "
                    f"TH={p['theta_deg']:+6.2f}° AL={p['alpha_deg']:+7.2f}° "
                    f"TGT={p['target_deg']:+7.2f}° PWM={p['pwm_duty']:+5d}({lock_flag}) "
                    f"ADC={p['raw_adc']:4d} ZR={p['zero_eff']:4d} | {hz:5.0f}Hz err={stream.crc_errors}  "
                )
                sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n捕获中断，紧急停机...")
        write_bytes(b"E0")
        time.sleep(0.05)
    finally:
        ser.close()
        print("\n串口已关闭，测试结束。")


if __name__ == "__main__":
    main()
