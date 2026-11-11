# -*- coding: utf-8 -*-
"""
J280 旋转倒立摆 神经网络 (NN) 硬件在线基准评测脚本
==================================================
流程:
  1. 打开 COM11，检测当前状态与 ADC 零位
  2. 发送 '1' 启动电机使能 (开始自动起摆或接收入平衡)
  3. 连续采集 12 秒的高频状态数据，实时监测:
     - 摆杆倾角 TH (deg)
     - 转臂角度 AL (deg)
     - 电机输出 PWM (±1000)
     - 控制状态机 FSM (0:Hanging, 1:Swingup, 2:Balance, 3:Protect)
  4. 评测完成后自动发送 '0' 停机，并计算关键指标:
     - 起摆捕获时间 (Time-to-Balance)
     - 平衡持续时间 (Balance Hold Duration)
     - 摆杆残余抖动 (RMS / Std of Theta)
     - 转臂位置稳态误差与漂移速度
"""

import sys
import time
import math
import numpy as np
import serial

PORT = "COM11"
BAUD = 115200
TEST_DURATION_SEC = 12.0


def run_benchmark():
    print("=" * 70)
    print("  J280 旋转倒立摆 神经网络 (NN) 硬件在线自动评测")
    print("=" * 70)
    print(f"打开串口 {PORT} @ {BAUD} ...")

    try:
        ser = serial.Serial(PORT, BAUD, timeout=0.1)
    except Exception as e:
        print(f"[错误] 无法打开串口 {PORT}: {e}")
        return

    # 先清空缓冲区
    ser.reset_input_buffer()
    time.sleep(0.2)

    # 1. 确认初始状态
    print("等待初始遥测帧确认硬件状态...")
    t_start = time.time()
    init_line = ""
    while time.time() - t_start < 2.0:
        line = ser.readline().decode("ascii", errors="replace").strip()
        if line.startswith("S="):
            init_line = line
            break

    if not init_line:
        print("[警告] 未在 2 秒内收到遥测帧，请检查板卡供电或引脚连接。")
        ser.close()
        return

    print(f"当前板卡状态: {init_line}")

    # 2. 发送 '1' 启动电机
    print("\n[STEP 1] 发送 '1' 启动电机使能 (合闸起摆 / 扶起切入自平衡)...")
    ser.write(b"1")
    time.sleep(0.05)
    ser.write(b"1")  # 双发确保接收

    print(f"[STEP 2] 开始为期 {TEST_DURATION_SEC:.1f} 秒的实时数据采集与闭环表现监控...")
    print("-" * 70)
    print(f"{'时间(s)':<8} | {'FSM状态':<15} | {'摆角TH(°)':<10} | {'转臂AL(°)':<10} | {'PWM输出':<8} | {'脉冲数':<8}")
    print("-" * 70)

    t0 = time.time()
    last_print = 0
    records = []
    fsm_names = {0: "HANGING(下垂)", 1: "SWINGUP(起摆)", 2: "BALANCE(平衡)", 3: "PROTECT(自锁)"}

    try:
        while True:
            elapsed = time.time() - t0
            if elapsed >= TEST_DURATION_SEC:
                break

            line = ser.readline().decode("ascii", errors="replace").strip()
            if not line.startswith("S="):
                continue

            parts = line.split("|")
            if len(parts) < 4:
                continue

            try:
                s_part = parts[0].strip()
                ang_part = parts[2].strip()
                act_part = parts[3].strip()

                # S=0 EN=0 CA=1 ...
                s_val = int(s_part.split()[0].split("=")[1])
                # TH=+160 AL=+124
                ang_tokens = ang_part.split()
                th_deg = float(ang_tokens[0].split("=")[1])
                al_deg = float(ang_tokens[1].split("=")[1])
                # PLS=+1387 PWM=+0000
                act_tokens = act_part.split()
                pls_val = int(act_tokens[0].split("=")[1])
                pwm_val = int(act_tokens[1].split("=")[1])

                records.append({
                    "time": elapsed,
                    "fsm": s_val,
                    "th": th_deg,
                    "al": al_deg,
                    "pls": pls_val,
                    "pwm": pwm_val,
                })

                now = time.time()
                if now - last_print >= 0.20:
                    last_print = now
                    s_str = fsm_names.get(s_val, f"S={s_val}")
                    print(f"{elapsed:6.2f}s  | {s_str:<15} | {th_deg:+8.2f}° | {al_deg:+8.2f}° | {pwm_val:+6d}   | {pls_val:+6d}")

            except Exception:
                continue

    except KeyboardInterrupt:
        print("\n[用户中断] 立即发送停机指令...")
    finally:
        # 安全退出: 无论如何发送 '0' 紧急停机
        print("\n[STEP 3] 发送 '0' 停机刹车，保护电机...")
        ser.write(b"0")
        time.sleep(0.05)
        ser.write(b"0")
        ser.close()
        print("串口已安全关闭。")

    # 3. 统计评测结果
    if not records:
        print("未采集到有效数据点。")
        return

    print("\n" + "=" * 70)
    print("  评测统计结果报告 (Benchmark Summary)")
    print("=" * 70)

    fsm_seq = [r["fsm"] for r in records]
    bal_records = [r for r in records if r["fsm"] == 2]

    # 是否成功进入平衡
    if bal_records:
        t_first_bal = bal_records[0]["time"]
        t_bal_duration = len(bal_records) * 0.05  # 遥测约为 20Hz (50ms)
        th_bal = np.array([r["th"] for r in bal_records])
        al_bal = np.array([r["al"] for r in bal_records])
        pwm_bal = np.array([r["pwm"] for r in bal_records])

        print(f"1. 闭环平衡切入状态 : 成功切入 (First Balance at t = {t_first_bal:.2f}s)")
        print(f"2. 平衡保持总时长   : {t_bal_duration:.2f}s (占测试时间 {t_bal_duration/TEST_DURATION_SEC*100:.1f}%)")
        print(f"3. 摆杆直立精度指标 :")
        print(f"   - 最大倾角偏离   : {np.max(np.abs(th_bal)):.2f}°")
        print(f"   - 平均稳态倾角   : {np.mean(np.abs(th_bal)):.2f}°")
        print(f"   - 摆角残余抖动(Std): {np.std(th_bal):.2f}° (RMS: {np.sqrt(np.mean(th_bal**2)):.2f}°)")
        print(f"4. 转臂位置保持指标 :")
        print(f"   - 转臂位置平均偏离: {np.mean(np.abs(al_bal)):.2f}°")
        print(f"   - 转臂位置标准差 : {np.std(al_bal):.2f}°")
        print(f"5. 电机控制能耗指标 :")
        print(f"   - 稳态平均 PWM   : {np.mean(pwm_bal):.1f}")
        print(f"   - PWM 抖振度(Std): {np.std(pwm_bal):.1f}")
    else:
        print("未检测到系统切入平衡区 (FSM=2)。")
        print("可能原因:")
        print("  1. 机械摆臂阻力较大或起摆能量泵振幅不足;")
        print("  2. 用户尚未将摆杆手动扶起进入 12° 吸合区;")
        print("  3. 垂直零位标定偏移，当前吊装位置非垂直平衡态。")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
