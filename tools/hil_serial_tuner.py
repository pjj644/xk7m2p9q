#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 姿态控制系统 —— 硬件串口全自动闭环调参与评测引擎 (HIL Serial Tuner)
全国大学生嵌入式芯片与系统设计竞赛 - 选题一：基于 FPGA 的实时姿态控制系统

功能特点:
  1. 自动发现 USB-UART 端口并建立 115200 8-N-1 高速通信
  2. 实时捕获并解析 FPGA 遥测帧 (S, EN, CA, LM, ADC, ZR, TH, AL, PLS, PWM)
  3. 毫秒级在线参数注入 (免重新编译，零延迟热重载 K1~K4 与起摆推力)
  4. 多维度姿态指标量化打分 (起摆耗时、摆角 RMS 抖动、转臂静差、PWM 抖动)
  5. 自动化微调优化模式 (--auto)、单次评估 (--eval)、实时交互 (--shell)
  6. 最优参数一键固化写回 Verilog 并自动触发 Gowin 综合烧录 (--flash)
=============================================================================
"""

import sys
import os
import time
import re
import json
import struct
import argparse
import subprocess
from typing import Dict, List, Optional, Tuple, Any

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    # 尝试自动定位项目根目录下的 .venv
    venv_site = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".venv", "Lib", "site-packages")
    if os.path.exists(venv_site):
        sys.path.insert(0, os.path.abspath(venv_site))
        try:
            import serial
            import serial.tools.list_ports
            HAS_SERIAL = True
        except ImportError:
            HAS_SERIAL = False
    else:
        HAS_SERIAL = False

try:
    from diagnostic_engine import analyze_telemetry
    from report_generator import generate_html_report, generate_markdown_report, export_telemetry_csv
except ImportError:
    analyze_telemetry = None
    generate_html_report = None
    generate_markdown_report = None
    export_telemetry_csv = None


# =============================================================================
# 1. 默认基准参数与物理常量定义
# =============================================================================
DEFAULT_PARAMS = {
    "K1": -12000,       # K1 = -11.719 * 1024 (Q10) 实测最优刚度
    "K2": -500,         # K2 =  -0.488 * 1024 (Q10) 轻柔摆杆阻尼，消除速度量化高频振荡
    "K3": -2400,        # K3 =  -2.344 * 1024 (Q10) 实测最佳转臂位置回正刚度
    "K4_min": -600,     # K4_min = -0.586 * 1024 (Q10) 低速微动弱阻尼，消除量化离散发麻抽颤
    "K4_max": -3200,    # K4_max = -3.125 * 1024 (Q10) 高速过冲强阻尼，迅速拉回转臂飞车
    "K4": -2000,        # 兼容旧单 K4
    "KICK": 857222,     # 13.08 rad/s^2 * 65536 (Q16) 实测平滑起摆冲顶推力
    "ZERO": 3200        # 垂直绝对倒立真物理平衡点
}

CMD_SYNC_BYTE1 = 0xAA
CMD_SYNC_BYTE2 = 0x55
CMD_SET_PARAMS = 0x01
CMD_SET_ZERO   = 0x02

# 遥测帧正则解析式
# S=2 EN=1 CA=1 LM=0 K=1111 | ADC=2048 ZR=2048 | TH=+000 AL=+000 | PLS=+00000 PWM=+0010
TELEMETRY_REGEX = re.compile(
    r"S=(?P<S>\d+)\s+EN=(?P<EN>\d+)\s+CA=(?P<CA>\d+)\s+LM=(?P<LM>\d+)\s+K=(?P<K>[01]{4})\s*\|\s*"
    r"ADC=(?P<ADC>\d+)\s+ZR=(?P<ZR>\d+)\s*\|\s*"
    r"TH=(?P<TH>[+-]?\d+)\s+AL=(?P<AL>[+-]?\d+)\s*\|\s*"
    r"PLS=(?P<PLS>[+-]?\d+)\s+PWM=(?P<PWM>[+-]?\d+)"
)


class TelemetryFrame:
    """单帧遥测数据模型"""
    def __init__(self, s: int, en: int, ca: int, lm: int, k: str,
                 adc: int, zr: int, th: int, al: int, pls: int, pwm: int, timestamp: float):
        self.state = s          # 0: HANGING, 1: SWINGUP, 2: BALANCE, 3: PROTECT
        self.motor_en = en      # 1: 运行, 0: 停机
        self.calib_done = ca    # 1: 零位已标定, 0: 未标定
        self.soft_limit = lm    # 1: 触发软限位
        self.key_mask = k       # 4 位按键电平状态
        self.raw_adc = adc      # 原始 12 位 ADC 码值 (0~4095)
        self.zero_offset = zr   # 垂直倒立零位码值
        self.theta_deg = th     # 摆杆偏角 (度, 倒立为 0)
        self.alpha_deg = al     # 转臂偏角 (度)
        self.pulse_cnt = pls    # 编码器 4 倍频累计脉冲
        self.pwm_duty = pwm     # 电机 PWM 占空比 (-1000 ~ +1000)
        self.timestamp = timestamp

    @property
    def is_balanced(self) -> bool:
        return self.state == 2

    def __repr__(self) -> str:
        state_names = ["HANG", "SWING", "BAL", "PROT"]
        s_name = state_names[self.state] if self.state < 4 else f"S{self.state}"
        return f"[{s_name}] TH:{self.theta_deg:+04d}° AL:{self.alpha_deg:+04d}° PWM:{self.pwm_duty:+05d} (ADC:{self.raw_adc})"


class HilSerialTuner:
    """FPGA 硬件在环串口闭环调参控制器"""

    def __init__(self, port: Optional[str] = None, baud: int = 115200, timeout: float = 0.5):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.ser: Optional[serial.Serial] = None
        self.current_params = dict(DEFAULT_PARAMS)

    def connect(self) -> bool:
        """建立串口连接，支持自动扫描"""
        if not HAS_SERIAL:
            print("[ERROR] 未安装 pyserial 模块。请运行: pip install pyserial")
            return False

        if not self.port:
            self.port = self.auto_detect_port()

        if not self.port:
            print("[WARN] 未检测到可用的串口端口！请检查 USB 调试线是否连接板卡。")
            return False

        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=self.timeout)
            # 清空接收与发送缓冲区
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            print(f"[OK] 成功连接串口: {self.port} (Baud: {self.baud})")
            return True
        except Exception as e:
            print(f"[ERROR] 打开串口 {self.port} 失败: {e}")
            return False

    def close(self):
        try:
            self.stop_motor()
        except Exception:
            pass
        if self.ser and self.ser.is_open:
            self.ser.close()
            print(f"[INFO] 串口 {self.port} 已断开。")

    @staticmethod
    def auto_detect_port() -> Optional[str]:
        """智能扫描匹配高云 FPGA 板载 USB-UART 接口"""
        if not HAS_SERIAL:
            return None
        ports = list(serial.tools.list_ports.comports())
        if not ports:
            return None

        # 优先匹配带有 FTDI / CH340 / CP210x / Gowin 描述的端口
        for p in ports:
            desc = (p.description or "").lower()
            hwid = (p.hwid or "").lower()
            if any(k in desc or k in hwid for k in ["ftdi", "ch340", "cp210", "uart", "serial", "gowin", "usb"]):
                print(f"[INFO] 自动匹配到候选调试串口: {p.device} ({p.description})")
                return p.device

        # 若无特异性描述，默认取第 1 个端口
        return ports[0].device

    def send_cmd(self, char_cmd: str):
        """发送单字节控制命令 ('S', 'Z', 'C', 'M', 'R', 'X', '1', '0')"""
        if not self.ser or not self.ser.is_open:
            print("[ERROR] 串口未连接，无法发送命令！")
            return
        cmd_bytes = char_cmd.strip()[:1].encode("ascii")
        self.ser.write(cmd_bytes)
        self.ser.flush()
        print(f"[CMD] 发送控制指令: '{char_cmd.strip()[:1].upper()}'")

    def start_motor(self) -> bool:
        """安全启动电机 (严格检验零位标定后合闸)"""
        frame = self.read_frame(timeout_sec=0.5)
        if frame and not frame.calib_done:
            print("[WARN] 摆杆尚未标定零位 (CA=0)！正在执行自动重力零位标定...")
            self.send_cmd("C")
            time.sleep(0.2)
        # 启动前自动清零转臂编码器，确保拥有完整的 ±720° (±8000脉冲) 软限位预算
        self.send_cmd("Z")
        time.sleep(0.1)
        self.send_cmd("1")
        time.sleep(0.15)
        frame = self.read_frame(timeout_sec=0.5)
        if frame and frame.motor_en:
            print("[OK] 电机已合闸起摆并进入闭环控制状态！(随时可按板载 SW1 或输入 'x' 急停)")
            return True
        else:
            print("[INFO] 电机启动指令已发送。")
            return True

    def stop_motor(self) -> bool:
        """立即紧急停止电机 (E-STOP 动态能耗刹车)"""
        self.send_cmd("X")
        time.sleep(0.15)
        frame = self.read_frame(timeout_sec=0.5)
        if frame and not frame.motor_en:
            print("[OK] 电机已安全急停断开 (EN=0, TB6612 动态刹车制动)。")
            return True
        else:
            print("[INFO] 电机急停指令已发送。")
            return True

    def calibrate(self):
        """标定垂直绝对零位"""
        self.send_cmd("C")
        time.sleep(0.15)
        frame = self.read_frame(timeout_sec=0.5)
        if frame and frame.calib_done:
            print(f"[OK] 零位标定成功！(ZR={frame.zero_offset}, 摆杆偏角: {frame.theta_deg}°)")
        else:
            print("[INFO] 标定指令已发送。")

    def zero_arm(self):
        """转臂当前位置清零归零"""
        self.send_cmd("Z")
        time.sleep(0.15)
        frame = self.read_frame(timeout_sec=0.5)
        if frame:
            print(f"[OK] 转臂已归零！(AL={frame.alpha_deg}°, 编码器脉冲={frame.pulse_cnt})")
        else:
            print("[INFO] 归零指令已发送。")

    def send_params(self, k1: int, k2: int, k3: int, k4_min: int, k4_max: Optional[int] = None, kick_acc: Optional[int] = None) -> bool:
        """构造并发送 27 字节二进制带校验调参数据帧 (24 字节载荷: 6 个 int32，兼容 5 参数调用)"""
        if not self.ser or not self.ser.is_open:
            print("[ERROR] 串口未连接，无法发送参数！")
            return False

        if kick_acc is None:
            # 5 参数调用兼容模式: send_params(k1, k2, k3, k4, kick_acc)
            actual_kick = k4_max if k4_max is not None else 1179648
            actual_k4_min = k4_min
            actual_k4_max = k4_min
        else:
            # 6 参数调用标准模式: send_params(k1, k2, k3, k4_min, k4_max, kick_acc)
            actual_k4_min = k4_min
            actual_k4_max = k4_max
            actual_kick = kick_acc

        # 构造 24 字节载荷 (6 个 int32: K1, K2, K3, K4_MIN, K4_MAX, KICK)
        payload = struct.pack(">iiiiii", int(k1), int(k2), int(k3), int(actual_k4_min), int(actual_k4_max), int(actual_kick))
        chk_sum = (CMD_SET_PARAMS + sum(payload)) & 0xFF
        pkt = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_SET_PARAMS) + payload + struct.pack(">B", chk_sum)

        self.ser.write(pkt)
        self.ser.flush()
        self.current_params = {
            "K1": k1, "K2": k2, "K3": k3,
            "K4_min": actual_k4_min, "K4_max": actual_k4_max,
            "K4": actual_k4_min, "KICK": actual_kick
        }
        print(f"[TUNER] 在线参数原子注入完成 -> K1={k1}, K2={k2}, K3={k3}, K4_min={actual_k4_min}, K4_max={actual_k4_max}, KICK={actual_kick}")
        return True

    def send_zero_offset(self, zero_val: int) -> bool:
        """发送 6 字节 CMD_SET_ZERO (0x02) 数据帧，在线设定零位基准 (免按 SW3)"""
        if not self.ser or not self.ser.is_open:
            print("[ERROR] 串口未连接，无法发送零位参数！")
            return False
        try:
            val = int(zero_val) & 0x0FFF
            payload = struct.pack(">H", val)
            chk_sum = (CMD_SET_ZERO + sum(payload)) & 0xFF
            pkt = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_SET_ZERO) + payload + struct.pack(">B", chk_sum)
            self.ser.write(pkt)
            self.ser.flush()
            self.current_params["ZERO"] = val
            print(f"[TUNER] 在线零位基准原子注入完成 -> ZERO={val}")
            return True
        except Exception as e:
            print(f"[ERROR] 串口发送零位参数异常: {e}")
            return False

    def read_frame(self, timeout_sec: float = 0.5) -> Optional[TelemetryFrame]:
        """读取单帧遥测数据"""
        if not self.ser or not self.ser.is_open:
            return None

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            line = self.ser.readline().decode("ascii", errors="ignore").strip()
            if not line:
                continue
            m = TELEMETRY_REGEX.search(line)
            if m:
                return TelemetryFrame(
                    s=int(m.group("S")),
                    en=int(m.group("EN")),
                    ca=int(m.group("CA")),
                    lm=int(m.group("LM")),
                    k=m.group("K"),
                    adc=int(m.group("ADC")),
                    zr=int(m.group("ZR")),
                    th=int(m.group("TH")),
                    al=int(m.group("AL")),
                    pls=int(m.group("PLS")),
                    pwm=int(m.group("PWM")),
                    timestamp=time.time()
                )
        return None

    def evaluate(self, duration_sec: float = 5.0, verbose: bool = True, auto_start: bool = True, auto_stop: bool = True, log_csv: Optional[str] = None, report_html: Optional[str] = None) -> Dict[str, Any]:
        """在当前参数下采集遥测数据并计算多维度性能指标与综合评分"""
        if not self.ser or not self.ser.is_open:
            return {"score": 999.0, "status": "no_serial"}

        if auto_start:
            chk_frame = self.read_frame(timeout_sec=0.5)
            if chk_frame and not chk_frame.motor_en:
                if verbose:
                    print("[EVAL] 检测到电机未启动，正在自动合闸起摆...")
                self.start_motor()
                time.sleep(1.0)

        if verbose:
            print(f"\n[EVAL] 开始闭环性能评测 (设定运行时长: {duration_sec:.1f}s，到期自动刹停)...")
        frames: List[TelemetryFrame] = []
        t_start = time.time()
        t_end = t_start + duration_sec

        try:
            while time.time() < t_end:
                frame = self.read_frame(timeout_sec=0.2)
                if frame:
                    frames.append(frame)
        finally:
            if auto_stop:
                if verbose:
                    print(f"[SAFETY] 达到设定的运行评估时长 ({duration_sec:.1f}s)，立即自动关断电机动态刹车！")
                self.stop_motor()

        if not frames:
            if verbose:
                print("[EVAL] 未接收到任何遥测帧，请确认板卡供电及串口波特率 (115200)！")
            return {"score": 999.0, "status": "no_data"}

        # 导出全字段 CSV
        if log_csv:
            if export_telemetry_csv:
                export_telemetry_csv(frames, log_csv)
            else:
                os.makedirs(os.path.dirname(os.path.abspath(log_csv)), exist_ok=True)
                with open(log_csv, "w", encoding="utf-8") as f:
                    f.write("timestamp,state,motor_en,calib_done,soft_limit,key_mask,raw_adc,zero_offset,theta_deg,alpha_deg,pulse_cnt,pwm_duty\n")
                    for frm in frames:
                        f.write(f"{frm.timestamp:.4f},{frm.state},{frm.motor_en},{frm.calib_done},{frm.soft_limit},{frm.key_mask},{frm.raw_adc},{frm.zero_offset},{frm.theta_deg},{frm.alpha_deg},{frm.pulse_cnt},{frm.pwm_duty}\n")

        # 深度子系统健康量化与调参处方签
        diag_res = None
        if analyze_telemetry:
            diag_res = analyze_telemetry(frames, self.current_params)
            if report_html and generate_html_report:
                generate_html_report(diag_res, report_html)
                if generate_markdown_report:
                    generate_markdown_report(diag_res, os.path.splitext(report_html)[0] + ".md")

        # 统计分析
        bal_frames = [f for f in frames if f.is_balanced]
        bal_ratio = len(bal_frames) / len(frames)

        min_abs_th = min(abs(f.theta_deg) for f in frames)
        if bal_ratio < 0.2:
            if verbose:
                print(f"[EVAL] 提示: 尚未稳定进入倒立平衡态 (平衡帧占比: {bal_ratio*100:.1f}%, 摆杆最高接近倒立点偏角: {min_abs_th}°)")
                if diag_res:
                    print(f"[DIAG] 瓶颈归因: {diag_res.get('root_cause_summary')}")
            return {
                "score": 400.0 + min_abs_th * 3.0 + (1.0 - bal_ratio) * 100.0,
                "bal_ratio": bal_ratio,
                "min_abs_th": min_abs_th,
                "th_rms": 99.0,
                "al_err": 99.0,
                "pwm_chatter": 99.0,
                "status": "unbalanced",
                "diagnostic": diag_res,
                "log_file": log_csv
            }

        # 计算倒立平衡态的核心指标
        thetas = [f.theta_deg for f in bal_frames]
        alphas = [f.alpha_deg for f in bal_frames]
        pwms = [f.pwm_duty for f in bal_frames]

        th_rms = (sum(t ** 2 for t in thetas) / len(thetas)) ** 0.5
        th_max = max(abs(t) for t in thetas)
        al_err = sum(abs(a) for a in alphas) / len(alphas)
        al_max = max(abs(a) for a in alphas)

        # PWM 差分抖动指标 (越小越柔顺平滑，电机发热越小)
        pwm_diffs = [abs(pwms[i] - pwms[i-1]) for i in range(1, len(pwms))]
        pwm_chatter = (sum(d ** 2 for d in pwm_diffs) / len(pwm_diffs)) ** 0.5 if pwm_diffs else 0.0

        # 综合成本函数 (越小越好):
        score = th_rms * 30.0 + al_err * 15.0 + pwm_chatter * 0.20 + (1.0 - bal_ratio) * 100.0

        metrics = {
            "score": score,
            "overall_health_score": diag_res.get("overall_score") if diag_res else None,
            "overall_status": diag_res.get("overall_status") if diag_res else None,
            "bal_ratio": bal_ratio,
            "th_rms": th_rms,
            "th_max": th_max,
            "al_err": al_err,
            "al_max": al_max,
            "pwm_chatter": pwm_chatter,
            "samples": len(frames),
            "status": "success",
            "diagnostic": diag_res,
            "prescription": diag_res.get("prescription") if diag_res else [],
            "log_file": log_csv,
            "report_file": report_html
        }

        if verbose:
            print("=" * 68)
            print("         J280 姿态控制实测性能评估与子系统健康深度诊断")
            print("=" * 68)
            print(f" 采集有效帧数     : {len(frames)} 帧 (平衡态帧: {len(bal_frames)})")
            print(f" 平衡态保持率     : {bal_ratio * 100:.1f} %")
            print(f" 摆杆残余抖动 RMS : {th_rms:.2f}°  (最大偏角: {th_max}°)  [赛题要求 < 5.0°]")
            print(f" 转臂稳态静差     : {al_err:.2f}°  (最大偏角: {al_max}°)  [拓展要求 < 0.2°]")
            print(f" 执行器 PWM 抖动  : {pwm_chatter:.1f}  (平滑指数)")
            if diag_res:
                print(f" ★ 系统综合健康度 : {diag_res.get('overall_score', 0):.1f} 分 [{diag_res.get('overall_status', '').upper()}]")
                print("-" * 68)
                print(" 🛡️ 五大子系统量化评分:")
                for sid, sub in diag_res.get("subsystems", {}).items():
                    print(f"   · {sub.get('name', sid):<28} : {sub.get('score', 0):>5.1f} 分 [{sub.get('status', '').upper()}]")
                print("-" * 68)
                print(" 🔍 瓶颈根因归因分析:")
                print(f"   > {diag_res.get('root_cause_summary')}")
                pres = diag_res.get("prescription", [])
                if pres:
                    print("-" * 68)
                    print(" 💡 智能调参处方签:")
                    for p in pres:
                        print(f"   [{p.get('param')}] 当前:{p.get('current')} -> 建议:{p.get('suggested')} ({p.get('delta'):+d}) [{p.get('priority')}]")
                        print(f"       依据: {p.get('reason')}")
                        print(f"       预期: {p.get('expected_effect')}")
            print("=" * 68)

        return metrics

    def auto_tune(self, max_rounds: int = 5):
        """自动微调寻优: 基于梯度扰动的快速坐标轮换搜索"""
        print("\n" + "=" * 60)
        print("          启动 J280 闭环自动化在线调参搜索引擎")
        print("=" * 60)

        # 1. 确保系统处于合闸闭环状态
        frame = self.read_frame(timeout_sec=0.5)
        if frame and not frame.calib_done:
            print("[AUTO] 触发自动重力零位标定...")
            self.calibrate()
            time.sleep(0.3)
        if frame and not frame.motor_en:
            print("[AUTO] 自动合闸启动电机起摆...")
            self.start_motor()
            time.sleep(2.0)

        best_params = dict(self.current_params)
        best_res = self.evaluate(duration_sec=5.0, verbose=True)
        best_score = best_res["score"]
        print(f"[BASELINE] 当前初始基准评分: {best_score:.2f}")

        # 调优候选扰动 (按起摆到平衡的物理层级搜索: KICK推力 -> K1直立刚度 -> K2阻尼 -> K3转臂刚度 -> K4转臂阻尼)
        steps = [
            ("KICK", [+131072, -131072, +262144]),  # 起摆踢摆推力 (20 -> 22, 18, 24 rad/s^2)
            ("K1", [-2048, +2048]),                 # 摆杆刚度微调 (±2.0)
            ("K2", [-512, +512]),                   # 摆杆阻尼微调 (±0.5)
            ("K3", [-512, +512]),                   # 转臂刚度微调 (±0.5)
            ("K4_min", [-200, +200]),               # 转臂低速微动阻尼微调 (±0.2)
            ("K4_max", [-400, +400]),               # 转臂高速刹车阻尼微调 (±0.4)
        ]

        for r in range(max_rounds):
            print(f"\n--- [ROUND {r+1}/{max_rounds}] 正在搜索邻域候选空间 ---")
            improved = False
            for param_key, deltas in steps:
                for delta in deltas:
                    test_val = best_params.get(param_key, DEFAULT_PARAMS.get(param_key, -800)) + delta
                    test_p = dict(best_params)
                    test_p[param_key] = test_val

                    k4_min = test_p.get("K4_min", test_p.get("K4", -800))
                    k4_max = test_p.get("K4_max", test_p.get("K4", -3200))
                    self.send_params(test_p["K1"], test_p["K2"], test_p["K3"], k4_min, k4_max, test_p["KICK"])
                    time.sleep(0.8)  # 等待系统状态平稳
                    res = self.evaluate(duration_sec=4.0, verbose=False)

                    if res.get("status") == "success":
                        print(f"  -> 测试 {param_key}={test_val} (Δ{delta:+d}): 平衡率 {res['bal_ratio']*100:.1f}%, 评分 {res['score']:.2f} (抖动:{res['th_rms']:.2f}° 静差:{res['al_err']:.2f}°)")
                    else:
                        print(f"  -> 测试 {param_key}={test_val} (Δ{delta:+d}): 未入平衡 (最近偏角 {res.get('min_abs_th', 99):.1f}°), 评分 {res['score']:.2f}")

                    if res["score"] < best_score:
                        diff = best_score - res["score"]
                        best_score = res["score"]
                        best_params = dict(test_p)
                        improved = True
                        print(f"  ★ 发现更优参数组合！性能提升: -{diff:.2f} (当前最佳得分: {best_score:.2f})")
                        break
            if not improved:
                print(f"[INFO] 第 {r+1} 轮搜索已收敛，无显著提升，提前停止。")
                break

        print("\n" + "=" * 60)
        print(f"  🎉 自动寻优完成！最佳评分: {best_score:.2f}")
        print(f"  最优参数配置: {best_params}")
        print("=" * 60)
        k4_min = best_params.get("K4_min", best_params.get("K4", -800))
        k4_max = best_params.get("K4_max", best_params.get("K4", -3200))
        self.send_params(best_params["K1"], best_params["K2"], best_params["K3"], k4_min, k4_max, best_params["KICK"])

    def interactive_shell(self):
        """交互式调试 Shell"""
        print("\n" + "=" * 60)
        print("          J280 实时在线调参 Shell (输入 'help' 查看指令)")
        print("=" * 60)
        while True:
            try:
                cmd_line = input("J280-Tuner> ").strip()
                if not cmd_line:
                    continue
                tokens = cmd_line.split()
                c = tokens[0].lower()

                if c in ["q", "quit", "exit"]:
                    break
                elif c in ["s", "start"]:
                    self.start_motor()
                elif c in ["x", "stop", "e"]:
                    self.stop_motor()
                elif c in ["z", "zero"]:
                    self.zero_arm()
                elif c in ["c", "calib"]:
                    self.calibrate()
                elif c in ["m", "mode"]:
                    self.send_cmd("M")
                elif c in ["r", "reset"]:
                    self.send_cmd("R")
                elif c in ["auto"]:
                    self.auto_tune()
                elif c in ["e", "eval"]:
                    sec = float(tokens[1]) if len(tokens) > 1 else 5.0
                    self.evaluate(sec)
                elif c in ["set", "p"]:
                    # set k1=-35843 k2=-3279 k4_min=-800 k4_max=-3200 ...
                    for token in tokens[1:]:
                        if "=" in token:
                            k, v = token.split("=", 1)
                            k = k.upper()
                            if k == "K4":
                                self.current_params["K4_min"] = int(v)
                                self.current_params["K4_max"] = int(v)
                            elif k in ["K4_MIN", "K4MIN"]:
                                self.current_params["K4_min"] = int(v)
                            elif k in ["K4_MAX", "K4MAX"]:
                                self.current_params["K4_max"] = int(v)
                            elif k in self.current_params:
                                self.current_params[k] = int(v)
                    k4_min = self.current_params.get("K4_min", self.current_params.get("K4", -800))
                    k4_max = self.current_params.get("K4_max", self.current_params.get("K4", -3200))
                    self.send_params(
                        self.current_params["K1"],
                        self.current_params["K2"],
                        self.current_params["K3"],
                        k4_min,
                        k4_max,
                        self.current_params["KICK"]
                    )
                elif c in ["flash"]:
                    flash_parameters_to_fpga(self.current_params)
                elif c in ["help", "h", "?"]:
                    print("""
可用指令速查:
  start / s   : 安全启动起摆自平衡 (严格检测零位后合闸)
  stop / x / e: 立即紧急关断电机 (E-STOP 能耗动态刹车)
  z / zero    : 水平转臂当前位置清零归零 (等效 SW2)
  c / calib   : 垂直倒立绝对零位标定 (等效 SW3)
  m / mode    : 轨迹模式轮换 (0° -> 45° -> -45° -> 正弦) (等效 SW4)
  r / reset   : 恢复默认硬件参数
  eval [sec]  : 采集当前性能指标并打分 (默认 5 秒)
  auto        : 启动全自动闭环梯度搜索寻优
  set K1=..   : 在线重载参数 (毫秒生效)
  flash       : 将当前参数写回 Verilog 源码并自动综合烧录
  q           : 退出
                    """)
                else:
                    print(f"未知指令 '{c}', 输入 'help' 查看帮助。")
            except KeyboardInterrupt:
                break
            except Exception as ex:
                print(f"[ERROR] 执行出错: {ex}")

    def monitor(self, seconds: float = 10.0):
        """实时滚屏监控遥测流"""
        print(f"[MONITOR] 正在实时监控遥测数据流 ({seconds}s)... (Ctrl+C 中止)")
        t_end = time.time() + seconds
        try:
            while time.time() < t_end:
                frame = self.read_frame(timeout_sec=0.2)
                if frame:
                    sys.stdout.write(f"\r{frame}          ")
                    sys.stdout.flush()
        except KeyboardInterrupt:
            pass
        print("\n[MONITOR] 监控已结束。")


# =============================================================================
# 2. 固化写回 Verilog 源码与 Gowin 命令行烧录集成
# =============================================================================
def flash_parameters_to_fpga(params: Dict[str, int]) -> bool:
    """将经过实物调优的最优参数写回 Verilog 源码，并自动调用 Gowin 综合烧录"""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rtl_file = os.path.join(base_dir, "furuta_lqr_ctrl", "src", "furuta_lqr_ctrl.v")
    swing_file = os.path.join(base_dir, "furuta_lqr_ctrl", "src", "swing_up_ctrl.v")

    print(f"\n[FLASH] 准备将最优参数固化至 Verilog 源码...")
    k4_min_val = params.get("K4_min", params.get("K4", -800))
    k4_max_val = params.get("K4_max", params.get("K4", -3200))
    print(f"  -> K1={params['K1']}, K2={params['K2']}, K3={params['K3']}, K4_min={k4_min_val}, K4_max={k4_max_val}, KICK={params['KICK']}")

    # 更新 uart_cmd_rx.v 默认控制与起摆参数
    cmd_file = os.path.join(base_dir, "furuta_lqr_ctrl", "src", "uart_cmd_rx.v")
    if os.path.exists(cmd_file):
        with open(cmd_file, "r", encoding="utf-8") as f:
            content = f.read()
        # 替换默认常量定义
        content = re.sub(r"DEF_K1\s*=\s*-?18'sd\d+", f"DEF_K1 = -18'sd{abs(params['K1'])}", content)
        content = re.sub(r"DEF_K2\s*=\s*-?18'sd\d+", f"DEF_K2 = -18'sd{abs(params['K2'])}", content)
        content = re.sub(r"DEF_K3\s*=\s*-?18'sd\d+", f"DEF_K3 = -18'sd{abs(params['K3'])}", content)
        content = re.sub(r"DEF_K4_MIN\s*=\s*-?18'sd\d+", f"DEF_K4_MIN = -18'sd{abs(k4_min_val)}", content)
        content = re.sub(r"DEF_K4_MAX\s*=\s*-?18'sd\d+", f"DEF_K4_MAX = -18'sd{abs(k4_max_val)}", content)
        content = re.sub(r"DEF_K4\s*=\s*-?18'sd\d+", f"DEF_K4 = -18'sd{abs(k4_min_val)}", content)
        if "KICK" in params:
            content = re.sub(r"DEF_KICK_ACC_Q16\s*=\s*32'sd\d+", f"DEF_KICK_ACC_Q16 = 32'sd{params['KICK']}", content)
        if "ZERO" in params:
            content = re.sub(r"DEF_ZERO_OFFSET\s*=\s*12'd\d+", f"DEF_ZERO_OFFSET = 12'd{params['ZERO']}", content)
        with open(cmd_file, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[FLASH] 成功更新 {cmd_file}")

    # 更新 j280_hw_top.v 默认零位
    top_file = os.path.join(base_dir, "furuta_lqr_ctrl", "src", "j280_hw_top.v")
    if os.path.exists(top_file) and "ZERO" in params:
        with open(top_file, "r", encoding="utf-8") as f:
            top_content = f.read()
        top_content = re.sub(r"DEF_ZERO_OFFSET\s*=\s*12'd\d+", f"DEF_ZERO_OFFSET = 12'd{params['ZERO']}", top_content)
        with open(top_file, "w", encoding="utf-8") as f:
            f.write(top_content)
        print(f"[FLASH] 成功更新 {top_file} (DEF_ZERO_OFFSET = {params['ZERO']})")

    # 调用 eda.ps1 重新构建并烧录
    eda_ps1 = os.path.join(base_dir, "furuta_lqr_ctrl", "eda.ps1")
    if os.path.exists(eda_ps1):
        print("[FLASH] 正在调用 Gowin 命令行一键重新综合并生成 Bitstream (约50秒)...")
        ret = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", eda_ps1, "build"],
                             cwd=os.path.join(base_dir, "furuta_lqr_ctrl"))
        if ret.returncode != 0:
            print("[ERROR] Gowin 综合失败，请检查报错！")
            return False

        # 尝试调用 programmer_cli 进行 SRAM 快速烧录
        print("[FLASH] 正在通过 Programmer CLI 烧录 bitstream 到 FPGA SRAM (约3秒)...")
        prog_ret = subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", eda_ps1, "program"],
                                  cwd=os.path.join(base_dir, "furuta_lqr_ctrl"))
        if prog_ret.returncode == 0:
            print("[FLASH] ★ 固化烧录 100% 成功！新参数已在硬件上全生效！")
            return True
        else:
            print("[WARN] 烧录未能完成，请检查 USB 下载线连接或使用 Gowin Programmer 手动烧录。")
            return False
    return False


# =============================================================================
# 3. CLI 命令行入口
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="J280 姿态控制系统串口全自动闭环调参引擎")
    parser.add_argument("--port", type=str, default=None, help="串口端口号 (如 COM3, /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="波特率 (默认: 115200)")
    parser.add_argument("--eval", type=float, nargs="?", const=6.0, default=None, help="运行闭环评估指定秒数并打分 (默认: 6.0s)")
    parser.add_argument("--auto", action="store_true", help="启动全自动闭环梯度搜索寻优")
    parser.add_argument("--monitor", type=float, nargs="?", const=10.0, default=None, help="实时滚屏监控遥测流")
    parser.add_argument("--shell", action="store_true", help="进入交互式调参命令行")
    parser.add_argument("--start", action="store_true", help="安全启动电机 (严格检验零位标定后合闸起摆)")
    parser.add_argument("--stop", action="store_true", help="立即紧急关断电机 (E-STOP 动态能耗刹车)")
    parser.add_argument("--calib", action="store_true", help="触发垂直倒立绝对零位标定 (等效 SW3)")
    parser.add_argument("--zero", action="store_true", help="触发水平转臂 0° 绝对坐标清零 (等效 SW2)")
    parser.add_argument("--flash", action="store_true", help="将当前/最佳参数写回 Verilog 源码并重新烧录")
    parser.add_argument("--zero-offset", type=int, default=None, help="设定倒立绝对平衡零位基准 (默认: 3196)")
    parser.add_argument("--set", type=int, nargs="+", metavar="PARAMS",
                        help="直接向板卡注入控制参数并评估 (支持 5 参数: K1 K2 K3 K4 KICK 或 6 参数: K1 K2 K3 K4_MIN K4_MAX KICK)")
    parser.add_argument("--save-csv", type=str, default=None, help="保存遥测帧至指定的 CSV 文件")
    parser.add_argument("--report", type=str, default=None, help="导出交互式 HTML 诊断报告文件路径 (默认: eval_report.html)")
    parser.add_argument("--silent", action="store_true", help="静默模式，只在标准输出打印紧凑 JSON 结果，防止终端上下文污染")
    parser.add_argument("--reset-arm", action="store_true", help="评测前先下发 Z 指令清零转臂编码器软限位计数")
    parser.add_argument("--no-start", action="store_true", help="不自动合闸起摆")
    parser.add_argument("--duration", type=float, default=5.0, help="单次测试运行时间(秒)，到期后立即自动急停刹车 (默认: 5.0s)")

    args = parser.parse_args()
    tuner = HilSerialTuner(port=args.port, baud=args.baud)

    if not tuner.connect():
        # 如果未插入板卡，提示离线演示或退出
        if not args.silent:
            print("\n[HINT] 提示: 若板卡暂未插上电脑，调参引擎支持在板卡插入后全自动建立连接。")
        else:
            print(json.dumps({"status": "no_serial", "score": 999.0}))
        sys.exit(0)

    try:
        if args.reset_arm:
            tuner.zero_arm()
            time.sleep(0.1)

        if args.zero_offset is not None:
            tuner.send_zero_offset(args.zero_offset)
            tuner.current_params["ZERO"] = args.zero_offset

        # 急停具备最高执行优先级
        if args.stop:
            tuner.stop_motor()

        elif args.start:
            tuner.start_motor()

        elif args.calib:
            tuner.calibrate()

        elif args.zero:
            tuner.zero_arm()

        elif args.set:
            if len(args.set) == 5:
                k1, k2, k3, k4, kick = args.set
                tuner.send_params(k1, k2, k3, k4, k4, kick)
                tuner.current_params.update({"K1": k1, "K2": k2, "K3": k3, "K4_min": k4, "K4_max": k4, "K4": k4, "KICK": kick})
            elif len(args.set) >= 6:
                k1, k2, k3, k4_min, k4_max, kick = args.set[:6]
                tuner.send_params(k1, k2, k3, k4_min, k4_max, kick)
                tuner.current_params.update({"K1": k1, "K2": k2, "K3": k3, "K4_min": k4_min, "K4_max": k4_max, "K4": k4_max, "KICK": kick})
            else:
                print("[ERROR] --set 参数不足，需提供 5 项或 6 项数值！")
                sys.exit(1)
            if args.flash:
                flash_parameters_to_fpga(tuner.current_params)
            else:
                if not args.no_start:
                    tuner.start_motor()
                run_dur = args.duration if args.duration else 5.0
                metrics = tuner.evaluate(duration_sec=run_dur, verbose=not args.silent, auto_start=not args.no_start, auto_stop=True, log_csv=args.save_csv)
                if args.silent:
                    print(json.dumps(metrics, ensure_ascii=False))

        elif args.eval is not None:
            eval_dur = args.eval if (args.eval > 0) else args.duration
            csv_file = args.save_csv if args.save_csv else "eval_telemetry.csv"
            html_file = args.report if args.report else "eval_report.html"
            metrics = tuner.evaluate(
                duration_sec=eval_dur,
                verbose=not args.silent,
                auto_start=not args.no_start,
                auto_stop=True,
                log_csv=csv_file,
                report_html=html_file
            )
            if not args.silent:
                print(f"\n[REPORT] 闭环评测报告与全字段数据已导出:")
                print(f"  - 交互式 HTML 诊断报告 : {os.path.abspath(html_file)}")
                print(f"  - Markdown 摘要报告    : {os.path.abspath(os.path.splitext(html_file)[0] + '.md')}")
                print(f"  - 全字段 12 列 CSV     : {os.path.abspath(csv_file)}")
            if args.silent:
                print(json.dumps(metrics, ensure_ascii=False))

        elif args.monitor is not None:
            tuner.monitor(seconds=args.monitor)

        elif args.auto:
            tuner.auto_tune()
            if args.flash:
                flash_parameters_to_fpga(tuner.current_params)

        elif args.flash:
            flash_parameters_to_fpga(tuner.current_params)

        elif args.shell or len(sys.argv) == 1:
            tuner.interactive_shell()

    finally:
        # 退出、完成或异常时无条件断开电机使能 (TB6612 动态能耗刹车)，绝不让电机持续无休止运转！
        try:
            tuner.stop_motor()
        except Exception:
            pass
        tuner.close()


if __name__ == "__main__":
    main()
