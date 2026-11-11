# -*- coding: utf-8 -*-
"""
J280 旋转倒立摆 神经网络 (NN) 实机控制测试与实时遥测工具
======================================================
功能:
  1. 自动连接 COM11 串口 (115200 8-N-1)
  2. 实时解析并格式化打印当前倒立摆状态:
     - FSM 状态 (0:下垂, 1:起摆泵能, 2:自平衡, 3:急停保护)
     - 摆杆倾角 TH (度), 转臂物理角 AL (度)
     - 电机输出 PWM (±1000)
  3. 提供便捷的交互控制:
     - 发送 '1': 启动电机使能 (开始起摆或立起自平衡)
     - 发送 '0': 紧急停机断电 (能耗制动刹车)
     - 发送 'N': 切换 神经网络 (NN) / 传统 LQR 控制核
     - 发送 'Z': 转臂位置归零
     - 发送 'C': 摆杆垂直零位标定
"""

import sys
import time
import threading
import serial

PORT = "COM11"
BAUD = 115200


def main():
    print("=" * 70)
    print("  J280 旋转倒立摆 神经网络 (NN) 实机在线测试终端")
    print("=" * 70)
    print(f"尝试打开串口 {PORT} @ {BAUD} ...")

    try:
        ser = serial.Serial(PORT, BAUD, timeout=0.1)
    except Exception as e:
        print(f"[错误] 无法打开串口 {PORT}: {e}")
        return

    print(f"串口 {PORT} 打开成功!")
    print("-" * 70)
    print("控制指令提示 (可在终端输入并回车):")
    print("  1 : 启动电机使能 (合闸起摆 / 扶起自平衡)")
    print("  0 : 紧急停机 (断电刹车)")
    print("  n : 在线热切换 神经网络 (NN) / LQR 控制器")
    print("  z : 转臂脉冲计数归零")
    print("  c : 标定垂直零位 (当前角度作为零点)")
    print("  q : 退出测试终端并自动发送停机指令")
    print("-" * 70)

    running = True

    # 后台输入监听线程
    def input_worker():
        nonlocal running
        while running:
            try:
                cmd = sys.stdin.readline().strip().lower()
                if not cmd:
                    continue
                if cmd == "q":
                    print("\n正在停止电机并退出...")
                    ser.write(b"0")
                    time.sleep(0.1)
                    running = False
                    break
                elif cmd == "1":
                    print("--> 发送: [1] 启动使能")
                    ser.write(b"1")
                elif cmd == "0":
                    print("--> 发送: [0] 紧急停机")
                    ser.write(b"0")
                elif cmd == "n":
                    print("--> 发送: [N] 切换 NN / LQR 控制核")
                    ser.write(b"N")
                elif cmd == "z":
                    print("--> 发送: [Z] 转臂归零")
                    ser.write(b"Z")
                elif cmd == "c":
                    print("--> 发送: [C] 垂直零位标定")
                    ser.write(b"C")
                else:
                    ser.write(cmd.encode("ascii"))
            except Exception:
                break

    in_thread = threading.Thread(target=input_worker, daemon=True)
    in_thread.start()

    last_print = 0
    fsm_names = {0: "HANGING(下垂)", 1: "SWINGUP(起摆)", 2: "BALANCE(平衡)", 3: "PROTECT(自锁)"}

    try:
        while running:
            line = ser.readline().decode("ascii", errors="replace").strip()
            if not line:
                continue

            # 解析标准文本遥测行: S=0 EN=0 CA=1 LM=0 K=1111 | ADC=0932 ZR=3196 | TH=+161 AL=+124 | PLS=+1387 PWM=+0000 | ...
            if line.startswith("S="):
                now = time.time()
                # 5Hz 刷新终端显示，避免刷屏太快
                if now - last_print >= 0.15:
                    last_print = now
                    parts = line.split("|")
                    if len(parts) >= 4:
                        s_part = parts[0].strip()
                        adc_part = parts[1].strip()
                        ang_part = parts[2].strip()
                        act_part = parts[3].strip()

                        # 提取状态号
                        try:
                            s_val = int(s_part.split()[0].split("=")[1])
                            s_desc = fsm_names.get(s_val, f"S={s_val}")
                        except Exception:
                            s_desc = s_part

                        sys.stdout.write(f"\r[{s_desc:<13}] {ang_part} | {act_part} | {adc_part}   ")
                        sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n捕获中断，紧急停止电机...")
        ser.write(b"0")
        time.sleep(0.1)
    finally:
        ser.close()
        print("\n串口已关闭，测试结束。")


if __name__ == "__main__":
    main()
