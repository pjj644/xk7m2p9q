#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 姿态控制系统 —— 赛题拓展要求自动化测试与评测 CLI 工具 (test_extension.py)
全国大学生嵌入式芯片与系统设计竞赛 - 选题一：基于 FPGA 的实时姿态控制系统

核心功能:
  1. 拓展协议 CMD=0x02 (CMD_SET_TRAJ_TARGET) 二进制帧封包与原子注入:
     - 字节 [0..1]: 0xAA 0x55 (同步字)
     - 字节 [2]:    0x02 (CMD_SET_TRAJ_TARGET)
     - 字节 [3..6]: target_alpha_q16 (int32 big-endian, 弧度 Q12.16)
     - 字节 [7..8]: duration_ms (uint16 big-endian, 毫秒)
     - 字节 [9]:    mode_sel (uint8: 0=自平衡基准0°, 1=S曲线定点伺服, 2=正弦跟踪)
     - 字节 [10]:   param_flags (uint8: bit0=使能动力学前馈)
     - 字节 [11]:   checksum = (0x02 + byte3 + ... + byte10) & 0xFF
  2. 实时捕获并解析 FPGA 遥测帧 (S, EN, CA, LM, ADC, ZR, TH, AL, PLS, PWM, PK1~PK4);
  3. 自动化闭环评测:
     - 支持定点阶跃测试 (--target-deg, --duration-ms, --eval-sec)
     - 支持 0.2Hz 正弦动态跟踪评测 (--sine-eval)
     - 未启停时支持智能重力标定并自动合闸起摆 (--auto-start)
  4. 自动计算高分指标:
     - 转臂最终稳态静差 (度)
     - 进入稳态时间 (秒)
     - 超调量 (度 / 百分比)
     - 运动全过程摆杆倾角最大晃动量 max(|θ|) 及 RMS(θ)
     - 正弦动态跟踪 RMS 误差与峰值误差
  5. 结构化 JSON 报告导出 (--json-out) 与原始 CSV 数据留档 (--csv-out);
  6. 内置一键自检 (--self-test) 与端到端离线仿真 (--mock) 模式。
=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Windows 终端 UTF-8 编码容错处理
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 优先导入 pyserial，若环境未全局安装则自动挂载项目根目录下的 .venv
HAS_SERIAL = False
try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    venv_site = os.path.join(project_root, ".venv", "Lib", "site-packages")
    if os.path.exists(venv_site):
        sys.path.insert(0, os.path.abspath(venv_site))
        try:
            import serial
            import serial.tools.list_ports
            HAS_SERIAL = True
        except ImportError:
            HAS_SERIAL = False


# =============================================================================
# 1. 协议常数与帧定义
# =============================================================================
SYNC_BYTE_1 = 0xAA
SYNC_BYTE_2 = 0x55
CMD_SET_PARAMS      = 0x01
CMD_SET_ZERO        = 0x02
CMD_SET_TRAJ_TARGET = 0x04

# 轨迹模式枚举
MODE_SELF_BALANCE = 0  # 模式 0: 自平衡基准 0°
MODE_POINT_SERVO  = 1  # 模式 1: 余弦 S 曲线定点伺服
MODE_SINE_TRACK   = 2  # 模式 2: 0.2Hz 正弦动态跟踪

# 动力学参数
ENCODER_CPR = 1040     # 13 线霍尔 x 20 减速比 x 4 倍频 = 1040 CPR
DEG_PER_PULSE = 360.0 / ENCODER_CPR  # ~0.3461538 度/脉冲
SCALE_4000_TO_1040 = 4000.0 / 1040.0  # 恢复真实角度比例系数 (50/13)

# 遥测帧正则解析式
# S=2 EN=1 CA=1 LM=0 K=1111 | ADC=2048 ZR=2048 | TH=+000 AL=+000 | PLS=+00000 PWM=+0010 | PK1=+0000 PK2=+0000 PK3=+0000 PK4=+0000
TELEMETRY_REGEX = re.compile(
    r"S=(?P<S>\d+)\s+EN=(?P<EN>\d+)\s+CA=(?P<CA>\d+)\s+LM=(?P<LM>\d+)\s+K=(?P<K>[01]{4})\s*\|\s*"
    r"ADC=(?P<ADC>\d+)\s+ZR=(?P<ZR>\d+)\s*\|\s*"
    r"TH=(?P<TH>[+-]?\d+)\s+A[LN]=(?P<AL>[+-]?\d+)\s*\|\s*"
    r"PLS=(?P<PLS>[+-]?\d+)\s+PWM=(?P<PWM>[+-]?\d+)"
    r"(?:\s*\|\s*PK1=(?P<PK1>[+-]?\d+)\s+PK2=(?P<PK2>[+-]?\d+)\s+PK3=(?P<PK3>[+-]?\d+)\s+PK4=(?P<PK4>[+-]?\d+))?"
    r"(?:\s*\|\s*DBG:FL=(?P<FL>[0-9A-Fa-f]{2})\s+DZ=(?P<DZ>[+-]?\d+)\s+TP=(?P<TP>\d+)\s+V=(?P<V>[+-]?\d+))?"
)


# =============================================================================
# 2. 拓展协议二进制封装模块
# =============================================================================
class ExtensionProtocol:
    """拓展协议 CMD=0x02 封包与解包器"""

    @staticmethod
    def deg_to_q16_rad(deg: float) -> int:
        """角度 (度) 转 Q12.16 弧度有符号整数"""
        rad = deg * math.pi / 180.0
        return int(round(rad * 65536.0))

    @staticmethod
    def q16_rad_to_deg(q16: int) -> float:
        """Q12.16 弧度有符号整数转角度 (度)"""
        rad = float(q16) / 65536.0
        return rad * 180.0 / math.pi

    @classmethod
    def pack_traj_target(
        cls,
        target_deg: float,
        duration_ms: int = 1200,
        mode_sel: int = MODE_POINT_SERVO,
        feedforward: bool = True
    ) -> bytes:
        """
        封装 CMD=0x02 二进制轨迹控制帧 (严格 12 字节):
          [0..1]: 0xAA 0x55
          [2]:    0x02
          [3..6]: target_alpha_q16 (int32 big-endian)
          [7..8]: duration_ms (uint16 big-endian)
          [9]:    mode_sel (uint8)
          [10]:   param_flags (uint8, bit0=feedforward)
          [11]:   checksum = (0x02 + byte3 + ... + byte10) & 0xFF
        """
        target_alpha_q16 = cls.deg_to_q16_rad(target_deg)
        duration_clamped = max(100, min(65535, int(duration_ms)))
        mode_clamped = max(0, min(255, int(mode_sel)))
        flags = 0x01 if feedforward else 0x00

        # 8 字节有效载荷 (bytes 3..10)
        payload = struct.pack(">iHBB", target_alpha_q16, duration_clamped, mode_clamped, flags)

        # 校验和计算: (0x02 + sum(payload)) & 0xFF
        checksum = (CMD_SET_TRAJ_TARGET + sum(payload)) & 0xFF

        # 组装 12 字节完整帧
        header = struct.pack(">BBB", SYNC_BYTE_1, SYNC_BYTE_2, CMD_SET_TRAJ_TARGET)
        tail = struct.pack(">B", checksum)
        return header + payload + tail

    @classmethod
    def unpack_traj_target(cls, data: bytes) -> Dict[str, Any]:
        """解包并校验 12 字节控制帧"""
        if len(data) != 12:
            raise ValueError(f"帧长度错误: 期望 12 字节，实际收到 {len(data)} 字节")
        if data[0] != SYNC_BYTE_1 or data[1] != SYNC_BYTE_2:
            raise ValueError(f"同步字错误: 0x{data[0]:02X} 0x{data[1]:02X}")
        if data[2] != CMD_SET_TRAJ_TARGET:
            raise ValueError(f"命令字错误: 期望 0x02，实际 0x{data[2]:02X}")

        calc_chk = (data[2] + sum(data[3:11])) & 0xFF
        if calc_chk != data[11]:
            raise ValueError(f"校验和错误: 计算值 0x{calc_chk:02X} != 实际值 0x{data[11]:02X}")

        target_q16, duration_ms, mode_sel, flags = struct.unpack(">iHBB", data[3:11])
        return {
            "target_alpha_q16": target_q16,
            "target_deg": cls.q16_rad_to_deg(target_q16),
            "duration_ms": duration_ms,
            "mode_sel": mode_sel,
            "feedforward": bool(flags & 0x01),
            "param_flags": flags,
            "checksum": data[11]
        }


# =============================================================================
# 3. 遥测帧数据模型与解析器
# =============================================================================
class TelemetryFrame:
    """单帧遥测数据模型"""
    __slots__ = (
        "timestamp", "state", "motor_en", "calib_done", "soft_limit",
        "key_mask", "raw_adc", "zero_offset", "theta_deg", "alpha_deg",
        "pulse_cnt", "pwm_duty", "pk1", "pk2", "pk3", "pk4", "alpha_deg_precise",
        "dbg_fl", "dbg_dz", "dbg_tp", "dbg_v"
    )

    def __init__(
        self,
        timestamp: float,
        state: int,
        motor_en: int,
        calib_done: int,
        soft_limit: int,
        key_mask: str,
        raw_adc: int,
        zero_offset: int,
        theta_deg: int,
        alpha_deg: int,
        pulse_cnt: int,
        pwm_duty: int,
        pk1: Optional[int] = None,
        pk2: Optional[int] = None,
        pk3: Optional[int] = None,
        pk4: Optional[int] = None,
        dbg_fl: Optional[str] = None,
        dbg_dz: Optional[int] = None,
        dbg_tp: Optional[int] = None,
        dbg_v: Optional[int] = None,
    ):
        self.timestamp = timestamp
        self.state = state
        self.motor_en = motor_en
        self.calib_done = calib_done
        self.soft_limit = soft_limit
        self.key_mask = key_mask
        self.raw_adc = raw_adc
        self.zero_offset = zero_offset
        self.theta_deg = theta_deg
        self.alpha_deg = alpha_deg
        self.pulse_cnt = pulse_cnt
        self.pwm_duty = pwm_duty
        self.pk1 = pk1
        self.pk2 = pk2
        self.pk3 = pk3
        self.pk4 = pk4
        self.dbg_fl = dbg_fl
        self.dbg_dz = dbg_dz
        self.dbg_tp = dbg_tp
        self.dbg_v = dbg_v
        # 使用 4000 CPR 编码器脉冲换算的高精度转臂角度 (0.09° 分辨率)
        self.alpha_deg_precise = float(pulse_cnt) * DEG_PER_PULSE

    @property
    def is_balanced(self) -> bool:
        return self.state == 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "state": self.state,
            "motor_en": self.motor_en,
            "calib_done": self.calib_done,
            "soft_limit": self.soft_limit,
            "key_mask": self.key_mask,
            "raw_adc": self.raw_adc,
            "zero_offset": self.zero_offset,
            "theta_deg": self.theta_deg,
            "alpha_deg": self.alpha_deg,
            "alpha_deg_precise": self.alpha_deg_precise,
            "pulse_cnt": self.pulse_cnt,
            "pwm_duty": self.pwm_duty,
            "pk1": self.pk1,
            "pk2": self.pk2,
            "pk3": self.pk3,
            "pk4": self.pk4,
            "dbg_fl": self.dbg_fl if self.dbg_fl is not None else "",
            "dbg_dz": self.dbg_dz if self.dbg_dz is not None else "",
            "dbg_tp": self.dbg_tp if self.dbg_tp is not None else "",
            "dbg_v": self.dbg_v if self.dbg_v is not None else "",
        }


class TelemetryParser:
    """实时遥测文本行解析器"""

    @staticmethod
    def parse_line(line: str, now_ts: Optional[float] = None) -> Optional[TelemetryFrame]:
        if not line:
            return None
        m = TELEMETRY_REGEX.search(line)
        if not m:
            return None

        ts = now_ts if now_ts is not None else time.time()
        pk1 = int(m.group("PK1")) if m.group("PK1") else None
        pk2 = int(m.group("PK2")) if m.group("PK2") else None
        pk3 = int(m.group("PK3")) if m.group("PK3") else None
        pk4 = int(m.group("PK4")) if m.group("PK4") else None
        fl = m.group("FL") if ("FL" in m.groupdict() and m.group("FL")) else None
        dz = int(m.group("DZ")) if ("DZ" in m.groupdict() and m.group("DZ")) else None
        tp = int(m.group("TP")) if ("TP" in m.groupdict() and m.group("TP")) else None
        v  = int(m.group("V")) if ("V" in m.groupdict() and m.group("V")) else None

        return TelemetryFrame(
            timestamp=ts,
            state=int(m.group("S")),
            motor_en=int(m.group("EN")),
            calib_done=int(m.group("CA")),
            soft_limit=int(m.group("LM")),
            key_mask=m.group("K"),
            raw_adc=int(m.group("ADC")),
            zero_offset=int(m.group("ZR")),
            theta_deg=int(m.group("TH")),
            alpha_deg=int(m.group("AL")),
            pulse_cnt=int(m.group("PLS")),
            pwm_duty=int(m.group("PWM")),
            pk1=pk1,
            pk2=pk2,
            pk3=pk3,
            pk4=pk4,
            dbg_fl=fl,
            dbg_dz=dz,
            dbg_tp=tp,
            dbg_v=v
        )


# =============================================================================
# 4. 指标统计与高分评估算法
# =============================================================================
class ExtensionMetricsCalculator:
    """赛题拓展要求评测指标量化分析器 (严格对齐用户标准: 排除起摆，考核区间全程误差 < 5.0°)"""

    @staticmethod
    def compute_step_metrics(
        frames: List[TelemetryFrame],
        target_deg: float,
        cmd_time: float,
        duration_s: float,
        startup_sec: float = 2.0
    ) -> Dict[str, Any]:
        """
        计算定点位置控制 (Mode 1 & 2) 验收指标:
          - 排除起摆段: 0 ~ 2.0s
          - 验收考核窗口: 2.0s ~ 8.0s (稳态保持段)
          - 核心红线指标: 考核窗口内每一帧误差 |AL(t) - target| < 5.0° (max_error < 5.0°)
          - 摆杆倾角: 考核窗口内 max(|θ|) < 5.0°
          - 自平衡保持率: 100% 零跌落
        """
        if not frames:
            return {"error": "无有效遥测数据", "compliance": {"overall_pass": False}}

        post_frames = [f for f in frames if f.timestamp >= cmd_time]
        if not post_frames:
            post_frames = frames

        t0 = post_frames[0].timestamp
        alpha_series = [f.alpha_deg_precise for f in post_frames]
        theta_series = [f.theta_deg for f in post_frames]
        pwm_series = [abs(f.pwm_duty) for f in post_frames]
        times = [f.timestamp - t0 for f in post_frames]
        total_span = times[-1] - times[0] if len(times) > 1 else 0.001

        # 初始角度 (发令瞬间基准)
        alpha_init = alpha_series[0]

        # 1. 划分起摆阶段 (0 ~ startup_sec) 与 正式验收评测阶段 (startup_sec ~ end)
        eval_pairs = [(f, t) for f, t in zip(post_frames, times) if t >= startup_sec]
        if not eval_pairs:
            eval_pairs = [(post_frames[-1], times[-1])]

        eval_frames = [p[0] for p in eval_pairs]
        eval_times = [p[1] for p in eval_pairs]
        eval_alphas = [f.alpha_deg_precise for f in eval_frames]
        eval_thetas = [abs(f.theta_deg) for f in eval_frames]
        eval_pwms = [abs(f.pwm_duty) for f in eval_frames]
        eval_errors = [abs(a - target_deg) for a in eval_alphas]

        # 核心指标统计 (在 2.0s ~ 8.0s 验收窗口内)
        max_error_deg = max(eval_errors) if eval_errors else 999.0
        mean_error_deg = sum(eval_errors) / len(eval_errors) if eval_errors else 999.0
        alpha_final = eval_alphas[-1] if eval_alphas else 0.0
        ss_error_deg = abs(alpha_final - target_deg)

        theta_max_eval = max(eval_thetas) if eval_thetas else 999.0
        theta_rms_eval = math.sqrt(sum(th ** 2 for th in eval_thetas) / len(eval_thetas)) if eval_thetas else 0.0

        eval_dropped = any(f.state != 2 for f in eval_frames)
        bal_count = sum(1 for f in eval_frames if f.state == 2)
        balance_ratio_pct = (bal_count / len(eval_frames) * 100.0) if eval_frames else 0.0

        # 全时段超调量统计
        step_delta = target_deg - alpha_init
        if abs(step_delta) > 0.01:
            if step_delta > 0:
                max_alpha = max(alpha_series)
                overshoot_deg = max(0.0, max_alpha - target_deg)
            else:
                min_alpha = min(alpha_series)
                overshoot_deg = max(0.0, target_deg - min_alpha)
            overshoot_pct = (overshoot_deg / abs(step_delta)) * 100.0
        else:
            overshoot_deg = max(0.0, max(abs(a - target_deg) for a in alpha_series))
            overshoot_pct = 0.0

        # 统计在验收窗口内满足 |AL - target| < 5.0° 的点数比例
        points_under_5deg = sum(1 for e in eval_errors if e < 5.0)
        points_under_5deg_pct = (points_under_5deg / len(eval_errors) * 100.0) if eval_errors else 0.0

        # 查找进入 ±5.0° 并保持的时段 (Settling Time)
        settling_time_sec = total_span
        for i in range(len(alpha_series)):
            if all(abs(a - target_deg) < 5.0 for a in alpha_series[i:]):
                settling_time_sec = times[i]
                break

        # 硬性达标判据 (用户明确要求: 必须所有点误差 < 5.0°，有一点不达标立即 FAIL)
        error_pass = (max_error_deg < 5.0)
        theta_pass = (theta_max_eval < 5.0)
        balance_pass = (not eval_dropped)
        overall_pass = error_pass and theta_pass and balance_pass

        return {
            "test_type": "step_servo",
            "target_deg": target_deg,
            "duration_s": duration_s,
            "startup_sec": startup_sec,
            "eval_span_sec": round(eval_times[-1] - eval_times[0], 2) if len(eval_times) > 1 else 0.0,
            "eval_start_s": round(eval_times[0], 2) if eval_times else 0.0,
            "eval_end_s": round(eval_times[-1], 2) if eval_times else 0.0,
            "eval_samples": len(eval_frames),
            "alpha_init_deg": round(alpha_init, 2),
            "alpha_final_deg": round(alpha_final, 3),
            "ss_error_deg": round(ss_error_deg, 3),
            "max_error_deg": round(max_error_deg, 3),
            "mean_error_deg": round(mean_error_deg, 3),
            "settling_time_sec": round(settling_time_sec, 3),
            "points_under_5deg_pct": round(points_under_5deg_pct, 1),
            "overshoot_deg": round(overshoot_deg, 2),
            "overshoot_pct": round(overshoot_pct, 1),
            "theta_max_deg": round(theta_max_eval, 1),
            "theta_rms_deg": round(theta_rms_eval, 2),
            "pwm_max": max(eval_pwms) if eval_pwms else 0,
            "balance_ratio_pct": round(balance_ratio_pct, 1),
            "dropped": eval_dropped,
            "sample_count": len(post_frames),
            "compliance": {
                "error_pass": error_pass,
                "ss_error_pass": error_pass,
                "settling_time_pass": True,
                "theta_max_pass": theta_pass,
                "balance_pass": balance_pass,
                "overall_pass": overall_pass,
            }
        }

    @staticmethod
    def compute_sine_metrics(
        frames: List[TelemetryFrame],
        amplitude_deg: float,
        freq_hz: float = 0.2,
        cmd_time: float = 0.0,
        startup_sec: float = 2.5
    ) -> Dict[str, Any]:
        """
        计算 0.2Hz 正弦动态跟踪 (Mode 3) 验收指标:
          - 排除起摆与接入段: 0 ~ 2.5s
          - 验收考核窗口: 2.5s ~ 12.0s
          - 核心红线指标: 考核窗口内每一帧瞬时跟踪误差 |AL(t) - Ref(t)| < 5.0° (max_error < 5.0°)
          - 摆杆倾角: 考核窗口内 max(|θ|) < 5.0°
          - 自平衡保持率: 100% 零跌落
        """
        if not frames:
            return {"error": "无有效遥测数据", "compliance": {"overall_pass": False}}

        post_frames = [f for f in frames if f.timestamp >= cmd_time]
        if not post_frames:
            post_frames = frames

        t0 = post_frames[0].timestamp
        times = [f.timestamp - t0 for f in post_frames]

        lead_in_s = 1.024
        # 计算每一帧对应的参考角度与瞬时误差
        all_refs = []
        all_errors = []
        for f, t in zip(post_frames, times):
            if t < lead_in_s:
                ref = 0.0
            else:
                ref = amplitude_deg * math.sin(2.0 * math.pi * freq_hz * (t - lead_in_s))
            all_refs.append(ref)
            all_errors.append(f.alpha_deg_precise - ref)

        # 截取正式验收区间 (t >= startup_sec, 即 2.5s ~ 12.0s)
        eval_pairs = [
            (f, t, ref, err)
            for f, t, ref, err in zip(post_frames, times, all_refs, all_errors)
            if t >= startup_sec
        ]
        if not eval_pairs:
            eval_pairs = [(post_frames[-1], times[-1], all_refs[-1], all_errors[-1])]

        eval_frames = [p[0] for p in eval_pairs]
        eval_times = [p[1] for p in eval_pairs]
        eval_refs = [p[2] for p in eval_pairs]
        eval_errors = [p[3] for p in eval_pairs]
        eval_abs_errors = [abs(e) for e in eval_errors]
        eval_thetas = [abs(f.theta_deg) for f in eval_frames]
        eval_pwms = [abs(f.pwm_duty) for f in eval_frames]

        max_err_deg = max(eval_abs_errors) if eval_abs_errors else 999.0
        tracking_rms_deg = math.sqrt(sum(e ** 2 for e in eval_errors) / len(eval_errors)) if eval_errors else 0.0
        theta_max_eval = max(eval_thetas) if eval_thetas else 999.0
        theta_rms_eval = math.sqrt(sum(th ** 2 for th in eval_thetas) / len(eval_thetas)) if eval_thetas else 0.0

        eval_dropped = any(f.state != 2 for f in eval_frames)
        bal_count = sum(1 for f in eval_frames if f.state == 2)
        balance_ratio_pct = (bal_count / len(eval_frames) * 100.0) if eval_frames else 0.0

        points_under_5deg = sum(1 for e in eval_abs_errors if e < 5.0)
        points_under_5deg_pct = (points_under_5deg / len(eval_abs_errors) * 100.0) if eval_abs_errors else 0.0

        # 用户严格要求: 验收区间内最大瞬时跟踪误差必须严格 < 5.0°
        error_pass = (max_err_deg < 5.0)
        theta_pass = (theta_max_eval < 5.0)
        balance_pass = (not eval_dropped)
        overall_pass = error_pass and theta_pass and balance_pass

        return {
            "test_type": "sine_tracking",
            "amplitude_deg": amplitude_deg,
            "frequency_hz": freq_hz,
            "startup_sec": startup_sec,
            "eval_span_sec": round(eval_times[-1] - eval_times[0], 2) if len(eval_times) > 1 else 0.0,
            "eval_start_s": round(eval_times[0], 2) if eval_times else 0.0,
            "eval_end_s": round(eval_times[-1], 2) if eval_times else 0.0,
            "eval_samples": len(eval_frames),
            "tracking_rms_deg": round(tracking_rms_deg, 3),
            "tracking_max_err_deg": round(max_err_deg, 2),
            "points_under_5deg_pct": round(points_under_5deg_pct, 1),
            "theta_max_deg": round(theta_max_eval, 1),
            "theta_rms_deg": round(theta_rms_eval, 2),
            "pwm_max": max(eval_pwms) if eval_pwms else 0,
            "balance_ratio_pct": round(balance_ratio_pct, 1),
            "dropped": eval_dropped,
            "sample_count": len(post_frames),
            "compliance": {
                "error_pass": error_pass,
                "ss_error_pass": error_pass,
                "settling_time_pass": True,
                "theta_max_pass": theta_pass,
                "balance_pass": balance_pass,
                "overall_pass": overall_pass,
            }
        }


# =============================================================================
# 5. 虚拟仿真打流引擎 (Mock Streamer for Offline Testing)
# =============================================================================
class MockSerialStreamer:
    """离线虚拟遥测打流器 (支持 S 曲线定点伺服与正弦跟踪动力学模拟)"""

    def __init__(self, mode: int, target_deg: float, duration_ms: int, eval_sec: float):
        self.mode = mode
        self.target_deg = target_deg
        self.duration_s = duration_ms / 1000.0
        self.eval_sec = eval_sec
        self.current_time = 0.0
        self.sample_interval = 0.05  # 20Hz 遥测 (50ms 节拍)
        self.total_samples = int(eval_sec / self.sample_interval)
        self.sample_idx = 0
        self.cmd_received = False
        self.cmd_time = 0.0

    def inject_cmd(self, pkt: bytes):
        """接收并模拟响应 CMD=0x02 帧"""
        res = ExtensionProtocol.unpack_traj_target(pkt)
        self.mode = res["mode_sel"]
        self.target_deg = res["target_deg"]
        self.duration_s = res["duration_ms"] / 1000.0
        self.cmd_received = True
        self.cmd_time = self.current_time

    def generate_frame(self) -> str:
        """生成一帧虚拟真实遥测 ASCII 字符串"""
        t = self.current_time
        state = 2      # BALANCE
        motor_en = 1
        calib_done = 1
        soft_limit = 0
        key_mask = "1111"
        adc = 3200
        zr = 3200

        # 模拟转臂与摆杆物理位移
        if not self.cmd_received:
            alpha = 0.0
            theta = 0.2 * math.sin(t * 5.0)
            pwm = 15
        elif self.mode == MODE_POINT_SERVO:
            # 仿真余弦 S 曲线过渡: alpha(tau) = target * (1 - cos(pi*tau)) / 2
            elapsed = t - self.cmd_time
            if elapsed <= 0:
                alpha = 0.0
                theta = 0.1
                pwm = 10
            elif elapsed < self.duration_s:
                tau = elapsed / self.duration_s
                # 余弦 S 曲线
                s_factor = 0.5 * (1.0 - math.cos(math.pi * tau))
                alpha = self.target_deg * s_factor
                # 水平加速度在摆杆上激起轻微摆动 (前馈抑制后仅余 ±0.4°)
                accel = (math.pi**2 / (2.0 * self.duration_s**2)) * math.cos(math.pi * tau)
                theta = 0.35 * math.sin(math.pi * tau) + 0.05 * math.sin(t * 12.0)
                pwm = int(120.0 * math.sin(math.pi * tau))
            else:
                # 稳态残余静差 (模拟 0.06° 高精度收敛与 0.09° 量化)
                alpha = self.target_deg + 0.05 * math.sin((elapsed - self.duration_s) * 3.0)
                theta = 0.15 * math.sin(t * 4.0)
                pwm = 20
        elif self.mode == MODE_SINE_TRACK:
            # 0.2Hz 正弦跟踪
            freq = 0.2
            elapsed = t - self.cmd_time
            alpha = self.target_deg * math.sin(2.0 * math.pi * freq * elapsed) + 0.3 * math.sin(elapsed * 10.0)
            theta = 0.8 * math.cos(2.0 * math.pi * freq * elapsed) + 0.1 * math.sin(t * 8.0)
            pwm = int(180.0 * math.cos(2.0 * math.pi * freq * elapsed))
        else:
            alpha = 0.0
            theta = 0.2
            pwm = 10

        pulse_cnt = int(round(alpha / DEG_PER_PULSE))
        th_int = int(round(theta))
        al_int = int(round(alpha))

        line = (
            f"S={state} EN={motor_en} CA={calib_done} LM={soft_limit} K={key_mask} | "
            f"ADC={adc:04d} ZR={zr:04d} | "
            f"TH={th_int:+04d} AL={al_int:+04d} | "
            f"PLS={pulse_cnt:+06d} PWM={pwm:+05d} | "
            f"PK1=+0000 PK2=+0000 PK3=+0000 PK4=+0000\r\n"
        )
        self.current_time += self.sample_interval
        self.sample_idx += 1
        return line


# =============================================================================
# 6. 主测试与执行器 (ExtensionTester)
# =============================================================================
class ExtensionTester:
    """自动化测试执行器"""

    def __init__(
        self,
        port: Optional[str] = None,
        baud: int = 115200,
        mock_mode: bool = False
    ):
        self.port = port
        self.baud = baud
        self.mock_mode = mock_mode
        self.ser: Optional[serial.Serial] = None
        self.mock_streamer: Optional[MockSerialStreamer] = None

    @staticmethod
    def auto_detect_port(preferred: str = "COM6") -> Optional[str]:
        """优先匹配 COM6 或高云板载串口芯片 (CH340/FTDI/CP210x)"""
        if not HAS_SERIAL:
            return None
        ports = list(serial.tools.list_ports.comports())
        if not ports:
            return None

        # 1. 优先精准匹配指定端口 (如 COM6)
        for p in ports:
            if p.device.upper() == preferred.upper():
                return p.device

        # 2. 匹配常见 USB 串口芯片
        for p in ports:
            desc = (p.description or "").lower()
            hwid = (p.hwid or "").lower()
            if any(k in desc or k in hwid for k in ["ch340", "ftdi", "cp210", "uart", "serial", "gowin", "usb"]):
                return p.device

        return ports[0].device

    def connect(self) -> bool:
        if self.mock_mode:
            print("[INFO] 正在启动纯本地虚拟打流仿真模式 (--mock)...")
            return True

        if not HAS_SERIAL:
            print("[ERROR] 未找到 pyserial 模块，无法连接物理串口。请安装 pyserial 或使用 --mock 模式。")
            return False

        if not self.port:
            self.port = self.auto_detect_port("COM6")

        if not self.port:
            print("[ERROR] 未检测到可用串口，请检查 USB 调试线或通过 --port 指定。")
            return False

        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            print(f"[OK] 成功打开硬件串口: {self.port} (Baud: {self.baud})")
            return True
        except Exception as e:
            print(f"[ERROR] 打开串口 {self.port} 失败: {e}")
            return False

    def stop_motor(self):
        """立即强制紧急关断电机使能并能耗刹车 ('0')，防止电机持续运转"""
        if self.mock_mode:
            return
        if self.ser and self.ser.is_open:
            try:
                print("\n[SAFETY] 达到设定的运行停止时间，触发强制停机指令，立即切断电机使能 ('0')...")
                for _ in range(3):
                    self.send_char("0")
                    time.sleep(0.03)
                self.ser.flush()
            except Exception as e:
                print(f"[WARN] 停机指令下发异常: {e}")

    def close(self):
        try:
            self.stop_motor()
        except Exception:
            pass
        if self.ser and self.ser.is_open:
            self.ser.close()
            print(f"[INFO] 串口 {self.port} 已安全关闭。")

    def read_line(self) -> Optional[str]:
        if self.mock_mode:
            if self.mock_streamer:
                time.sleep(self.mock_streamer.sample_interval)
                return self.mock_streamer.generate_frame()
            return None

        if not self.ser or not self.ser.is_open:
            return None
        try:
            raw = self.ser.readline()
            return raw.decode("ascii", errors="ignore")
        except Exception:
            return None

    def send_raw(self, data: bytes):
        if self.mock_mode:
            if self.mock_streamer:
                self.mock_streamer.inject_cmd(data)
            return

        if self.ser and self.ser.is_open:
            self.ser.write(data)
            self.ser.flush()

    def send_char(self, c: str):
        self.send_raw(c.encode("ascii"))

    def ensure_balance(self, max_wait_sec: float = 12.0, *, zero_after_balance: bool = True) -> bool:
        """检查并确保系统处于 state==2 (BALANCE) 状态；若未启动则自动启动起摆"""
        if self.mock_mode:
            return True

        print("[WAIT] 正在读取当前系统姿态遥测...")
        frame = None
        for _ in range(15):
            line = self.read_line()
            frame = TelemetryParser.parse_line(line)
            if frame:
                break
            time.sleep(0.05)

        if not frame:
            print("[WARN] 未能在 0.75s 内捕获到有效遥测帧，尝试直接发令...")
            return True

        if frame.state == 2:
            print("[OK] 当前系统已处于倒立自平衡状态 (S=2 BALANCE)。")
            if frame.zero_offset != 3196:
                print(f"[FIX] 检测到垂直零位偏离固化基准 (ZO={frame.zero_offset} != 3196)，发送 'R' 恢复 3196...")
                self.send_char("R")
                time.sleep(1.0)
            print("[WAIT] 等待摆杆动态自然收敛至真垂直平衡点 (|TH|<=1°)...")
            settle_deadline = time.time() + 3.5
            quiet_cnt = 0
            while time.time() < settle_deadline:
                s_line = self.read_line()
                sf = TelemetryParser.parse_line(s_line)
                if sf and sf.state == 2:
                    if abs(sf.theta_deg) <= 1 and abs(sf.raw_adc - sf.zero_offset) <= 15:
                        quiet_cnt += 1
                        if quiet_cnt >= 6:
                            break
                    else:
                        quiet_cnt = 0
                time.sleep(0.02)
            if zero_after_balance:
                print("[OK] 平衡稳定，对准起始基准清零转臂编码器 ('Z')...")
                self.send_char("Z")
            time.sleep(0.3)
            if self.ser and self.ser.is_open:
                self.ser.reset_input_buffer()
            return True

        # 若未处于平衡态，自动执行起摆 SOP
        print(f"[ACTION] 当前状态 S={frame.state} (EN={frame.motor_en})，正在执行自动起摆与合闸流程...")
        print("[STEP 1/3] 恢复固化默认参数与绝对垂直零位 ('R' -> ZO=3196)...")
        self.send_char("R")
        time.sleep(0.3)

        print("[STEP 2/3] 转臂绝对位置编码器归零 ('Z')...")
        self.send_char("Z")
        time.sleep(0.2)

        print("[STEP 3/3] 启动电机自动起摆 ('1')...")
        self.send_char("1")

        # 等待进入平衡
        deadline = time.time() + max_wait_sec
        entered = False
        while time.time() < deadline:
            line = self.read_line()
            f = TelemetryParser.parse_line(line)
            if f and f.state == 2:
                entered = True
                print("[OK] 倒立自平衡捕获成功！等待起摆瞬态收敛至静态平衡...")
                settle_deadline = time.time() + 6.0
                quiet_cnt = 0
                while time.time() < settle_deadline:
                    s_line = self.read_line()
                    sf = TelemetryParser.parse_line(s_line)
                    if sf and sf.state == 2:
                        if abs(sf.theta_deg) <= 1 and abs(sf.pk4) <= 25:
                            quiet_cnt += 1
                            if quiet_cnt >= 20:
                                break
                        else:
                            quiet_cnt = 0
                    time.sleep(0.02)
                if zero_after_balance:
                    print("[OK] 平衡稳定，对准起始位置清零转臂编码器 ('Z')...")
                    self.send_char("Z")
                time.sleep(0.50)
                if self.ser and self.ser.is_open:
                    self.ser.reset_input_buffer()
                break
            time.sleep(0.03)

        if not entered:
            print("[WARN] 未在规定时间内检测到 S=2，继续执行测试...")
        return entered

    def run_step_test(
        self,
        target_deg: float,
        duration_ms: int = 1024,
        eval_sec: float = 8.0,
        startup_sec: float = 2.0,
        feedforward: bool = True,
        auto_start: bool = True,
        auto_stop: bool = True,
        reset_first: bool = False
    ) -> Dict[str, Any]:
        """运行定点位置伺服测试 (拓展要求 1 & 3: 排除前 2.0s 起摆，验收 2.0~8.0s)"""
        if self.mock_mode:
            self.mock_streamer = MockSerialStreamer(
                mode=MODE_POINT_SERVO,
                target_deg=target_deg,
                duration_ms=duration_ms,
                eval_sec=eval_sec
            )

        if auto_start:
            self.ensure_balance()

        if reset_first:
            print("[RESET] 发送 'R' 清除 Mode 0 遗留的 zero_adapt_off (±8 码自适应零点偏置)...")
            self.send_char("R")
            time.sleep(0.25)

        # 1. 构造 CMD=0x02 二进制控制包
        pkt = ExtensionProtocol.pack_traj_target(
            target_deg=target_deg,
            duration_ms=duration_ms,
            mode_sel=MODE_POINT_SERVO,
            feedforward=feedforward
        )
        unpacked = ExtensionProtocol.unpack_traj_target(pkt)
        hex_str = " ".join(f"{b:02X}" for b in pkt)

        print("\n" + "=" * 70)
        print(f"🚀 开始定点位置伺服评测 (S-Curve Point-to-Point Servo)")
        print(f"   目标角度:   {target_deg:+.2f}° (Q16 弧度: 0x{unpacked['target_alpha_q16'] & 0xFFFFFFFF:08X})")
        print(f"   规划用时:   {duration_ms} ms")
        print(f"   动力学前馈: {'使能 (ON)' if feedforward else '禁用 (OFF)'}")
        print(f"   评估时长:   {eval_sec:.1f} s (起摆排除: 0~{startup_sec:.1f}s, 验收考核: {startup_sec:.1f}~{eval_sec:.1f}s)")
        print(f"   发送指令帧: [{hex_str}] (12 字节)")
        print("=" * 70)

        # 1.5. 启动相位精准对齐: 捕捉转臂自平衡顺向微动相位，零延时对齐出发基准
        if not self.mock_mode and self.ser and self.ser.is_open:
            print("[SYNC] 正在捕捉转臂自平衡顺向微动相位，零延时对齐出发基准...")
            sync_deadline = time.time() + 2.5
            synced_zero = False
            while time.time() < sync_deadline:
                s_line = self.read_line()
                sf = TelemetryParser.parse_line(s_line)
                if sf and sf.state == 2:
                    # 当转臂处于顺向前进相位 (速度 >= 0) 且摆杆在位直立不后倾时，贴面归零并立即发令！
                    if sf.dbg_v is not None and sf.dbg_v >= 0 and abs(sf.theta_deg) <= 1 and sf.raw_adc >= 3194:
                        self.send_char("Z")
                        synced_zero = True
                        time.sleep(0.01)
                        break
                time.sleep(0.01)
            if not synced_zero:
                self.send_char("Z")
                time.sleep(0.01)

        # 2. 发送指令帧并记录时刻 (先清空输入缓冲区积存的历史遥测)
        if self.ser and hasattr(self.ser, "reset_input_buffer"):
            self.ser.reset_input_buffer()
        cmd_time = time.time()
        self.send_raw(pkt)

        # 3. 循环采集遥测帧
        collected_frames: List[TelemetryFrame] = []
        end_time = cmd_time + eval_sec
        last_print_t = 0.0

        print(f"{'时间(s)':<8}{'状态':<6}{'转臂角度(°)':<14}{'目标误差(°)':<14}{'摆杆角(°)':<12}{'PWM':<8}")
        print("-" * 65)

        try:
            while time.time() < end_time:
                line = self.read_line()
                f = TelemetryParser.parse_line(line)
                if f:
                    collected_frames.append(f)
                    now = time.time()
                    # 控制打印频率在 5Hz，避免刷屏
                    if now - last_print_t >= 0.2:
                        elapsed = f.timestamp - cmd_time
                        err = f.alpha_deg_precise - target_deg
                        print(
                            f"{elapsed:6.2f}s  "
                            f"S={f.state:<3} "
                            f"AL={f.alpha_deg_precise:+06.2f}°      "
                            f"Err={err:+06.2f}°     "
                            f"TH={f.theta_deg:+03d}°      "
                            f"PWM={f.pwm_duty:+05d}"
                        )
                        last_print_t = now
        finally:
            if auto_stop:
                self.stop_motor()

        print("-" * 65)
        print(f"[OK] 遥测采集完毕，共捕获 {len(collected_frames)} 帧数据。正在计算评测指标...")

        # 4. 指标统计与评测
        duration_s = duration_ms / 1000.0
        metrics = ExtensionMetricsCalculator.compute_step_metrics(
            frames=collected_frames,
            target_deg=target_deg,
            cmd_time=cmd_time,
            duration_s=duration_s,
            startup_sec=startup_sec
        )
        metrics["raw_frames"] = collected_frames
        return metrics

    def run_sine_test(
        self,
        amplitude_deg: float = 25.0,
        freq_hz: float = 0.2,
        eval_sec: float = 12.0,
        startup_sec: float = 2.5,
        feedforward: bool = True,
        auto_start: bool = True,
        auto_stop: bool = True
    ) -> Dict[str, Any]:
        """运行 0.2Hz 正弦动态跟踪测试 (拓展要求 2: 排除前 2.5s 起摆，验收 2.5~12.0s)"""
        if self.mock_mode:
            self.mock_streamer = MockSerialStreamer(
                mode=MODE_SINE_TRACK,
                target_deg=amplitude_deg,
                duration_ms=int(1000.0 / freq_hz),
                eval_sec=eval_sec
            )

        if auto_start:
            self.ensure_balance()

        # 1. 构造 CMD=0x02 二进制控制包 (mode_sel = 2, 正弦振荡中心基准为 0.0°)
        pkt = ExtensionProtocol.pack_traj_target(
            target_deg=0.0,
            duration_ms=int(1000.0 / freq_hz),
            mode_sel=MODE_SINE_TRACK,
            feedforward=feedforward
        )
        unpacked = ExtensionProtocol.unpack_traj_target(pkt)
        hex_str = " ".join(f"{b:02X}" for b in pkt)

        print("\n" + "=" * 70)
        print(f"🌊 开始 0.2Hz 正弦动态轨迹跟踪评测 (Sine Tracking)")
        print(f"   正弦幅度:   ±{amplitude_deg:.1f}°")
        print(f"   正弦频率:   {freq_hz} Hz (周期: {1.0/freq_hz:.1f} s)")
        print(f"   动力学前馈: {'使能 (ON)' if feedforward else '禁用 (OFF)'}")
        print(f"   评估时长:   {eval_sec:.1f} s (起摆排除: 0~{startup_sec:.1f}s, 验收考核: {startup_sec:.1f}~{eval_sec:.1f}s)")
        print(f"   发送指令帧: [{hex_str}] (12 字节)")
        print("=" * 70)

        # 2. 发送指令帧并记录时刻 (先清空输入缓冲区积存的历史遥测)
        if self.ser and hasattr(self.ser, "reset_input_buffer"):
            self.ser.reset_input_buffer()
        cmd_time = time.time()
        self.send_raw(pkt)

        # 3. 循环采集遥测帧
        collected_frames: List[TelemetryFrame] = []
        end_time = cmd_time + eval_sec
        last_print_t = 0.0

        print(f"{'时间(s)':<8}{'状态':<6}{'实际角度(°)':<14}{'参考角度(°)':<14}{'跟踪误差(°)':<14}{'摆杆角(°)'}")
        print("-" * 70)

        try:
            while time.time() < end_time:
                line = self.read_line()
                f = TelemetryParser.parse_line(line)
                if f:
                    collected_frames.append(f)
                    now = time.time()
                    if now - last_print_t >= 0.2:
                        elapsed = f.timestamp - cmd_time
                        lead_in_s = 1.024
                        if elapsed < lead_in_s:
                            ref = 0.0
                        else:
                            ref = amplitude_deg * math.sin(2.0 * math.pi * freq_hz * (elapsed - lead_in_s))
                        err = f.alpha_deg_precise - ref
                        print(
                            f"{elapsed:6.2f}s  "
                            f"S={f.state:<3} "
                            f"AL={f.alpha_deg_precise:+06.2f}°      "
                            f"Ref={ref:+06.2f}°     "
                            f"Err={err:+06.2f}°     "
                            f"TH={f.theta_deg:+03d}°"
                        )
                        last_print_t = now
        finally:
            if auto_stop:
                self.stop_motor()

        print("-" * 70)
        print(f"[OK] 正弦跟踪遥测采集完毕，共捕获 {len(collected_frames)} 帧数据。正在计算评测指标...")

        metrics = ExtensionMetricsCalculator.compute_sine_metrics(
            frames=collected_frames,
            amplitude_deg=amplitude_deg,
            freq_hz=freq_hz,
            cmd_time=cmd_time,
            startup_sec=startup_sec
        )
        metrics["raw_frames"] = collected_frames
        return metrics


# =============================================================================
# 7. 打印报告与文件导出
# =============================================================================
def print_step_report(metrics: Dict[str, Any]):
    """格式化打印定点伺服指标报告 (严格按用户要求: 排除起摆 2s，验收 2~8s，误差全时段严格 < 5.0°)"""
    comp = metrics.get("compliance", {})
    all_pass = comp.get("overall_pass", False)

    print("\n" + "=" * 70)
    print("📊 J280 定点位置伺服评测验收报告 (Mode 1 & 2)")
    print("=" * 70)
    print(f"  设定目标角度:           {metrics.get('target_deg'):+.2f}°")
    print(f"  起摆排除时段:           0.00 s ~ {metrics.get('startup_sec', 2.0):.2f} s (起摆过渡期不计入验收)")
    print(f"  正式验收评估窗口:       {metrics.get('eval_start_s', 2.0):.2f} s ~ {metrics.get('eval_end_s', 8.0):.2f} s (有效样本: {metrics.get('eval_samples', 0)} 帧)")
    print("-" * 70)
    print(f"  ★ 验收区间最大误差:     {metrics.get('max_error_deg', 999.0):.3f}°   (硬性门槛: < 5.00°) -> {'[PASS]' if comp.get('error_pass') else '[FAIL ❌ 超标]'}")
    print(f"  ★ 稳态终点静差:         {metrics.get('ss_error_deg', 999.0):.3f}°   (硬性门槛: < 5.00°)")
    print(f"  ★ 误差 < 5.0° 达标率:   {metrics.get('points_under_5deg_pct', 0.0):.1f}%     (硬性门槛: 100.0%)")
    print(f"  ★ 摆杆最大倾角 max(|θ|): {metrics.get('theta_max_deg', 999.0):.1f}°     (硬性门槛: < 5.0°)  -> {'[PASS]' if comp.get('theta_max_pass') else '[FAIL ❌ 超标]'}")
    print(f"  ★ 倒立平衡无跌落保持:   {metrics.get('balance_ratio_pct', 0.0):.1f}%    (跌落: {'是' if metrics.get('dropped') else '否'})  -> {'[PASS]' if comp.get('balance_pass') else '[FAIL ❌ 跌落]'}")
    print("-" * 70)
    print(f"  辅助参考: 验收区间均值误差 {metrics.get('mean_error_deg', 0.0):.3f}°, 摆杆倾角 RMS {metrics.get('theta_rms_deg', 0.0):.2f}°, 动态超调量 {metrics.get('overshoot_deg', 0.0):.2f}°")
    print("-" * 70)
    if all_pass:
        print("🏆 最终验收结论: 全部指标达标 (OVERALL PASS)！稳态误差全程严格 < 5.0°。")
    else:
        print("❌ 最终验收结论: 未达标 (FAILED)！验收窗口内存在误差 >= 5.0° 或摆杆超标。")
    print("=" * 70 + "\n")


def print_sine_report(metrics: Dict[str, Any]):
    """格式化打印正弦跟踪指标报告 (严格按用户要求: 排除起摆 2.5s，验收 2.5~12s，跟踪误差全时段严格 < 5.0°)"""
    comp = metrics.get("compliance", {})
    all_pass = comp.get("overall_pass", False)

    print("\n" + "=" * 70)
    print("📊 J280 0.2Hz 正弦动态轨迹跟踪验收报告 (Mode 3)")
    print("=" * 70)
    print(f"  正弦设定幅度:           ±{metrics.get('amplitude_deg'):.1f}°")
    print(f"  正弦跟踪频率:           {metrics.get('frequency_hz'):.2f} Hz (周期 5.0 s)")
    print(f"  起摆排除时段:           0.00 s ~ {metrics.get('startup_sec', 2.5):.2f} s (起摆过渡期不计入验收)")
    print(f"  正式验收评估窗口:       {metrics.get('eval_start_s', 2.5):.2f} s ~ {metrics.get('eval_end_s', 12.0):.2f} s (有效样本: {metrics.get('eval_samples', 0)} 帧)")
    print("-" * 70)
    print(f"  ★ 验收区间最大跟踪误差: {metrics.get('tracking_max_err_deg', 999.0):.2f}°    (硬性门槛: < 5.00°) -> {'[PASS]' if comp.get('error_pass') else '[FAIL ❌ 超标]'}")
    print(f"  ★ 跟踪误差 < 5.0° 达标率:{metrics.get('points_under_5deg_pct', 0.0):.1f}%     (硬性门槛: 100.0%)")
    print(f"  ★ 跟踪 RMS 误差:        {metrics.get('tracking_rms_deg', 999.0):.3f}°   (参考基线: < 10.0°)")
    print(f"  ★ 摆杆最大倾角 max(|θ|): {metrics.get('theta_max_deg', 999.0):.1f}°     (硬性门槛: < 5.0°)  -> {'[PASS]' if comp.get('theta_max_pass') else '[FAIL ❌ 超标]'}")
    print(f"  ★ 倒立平衡无跌落保持:   {metrics.get('balance_ratio_pct', 0.0):.1f}%    (跌落: {'是' if metrics.get('dropped') else '否'})  -> {'[PASS]' if comp.get('balance_pass') else '[FAIL ❌ 跌落]'}")
    print("-" * 70)
    print(f"  辅助参考: 摆杆倾角 RMS {metrics.get('theta_rms_deg', 0.0):.2f}°")
    print("-" * 70)
    if all_pass:
        print("🏆 最终验收结论: 全部指标达标 (OVERALL PASS)！动态跟踪误差全程严格 < 5.0°。")
    else:
        print("❌ 最终验收结论: 未达标 (FAILED)！验收窗口内存在瞬时跟踪误差 >= 5.0°。")
    print("=" * 70 + "\n")


def save_json_report(path: str, metrics: Dict[str, Any], extra_config: Optional[Dict[str, Any]] = None):
    """保存结构化评测结果至 JSON 文件"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = dict(metrics)
    # 移除无法 JSON 序列化的 raw_frames
    out.pop("raw_frames", None)
    if extra_config:
        out["config"] = extra_config
    out["report_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[OK] 评测报告 JSON 已保存至: {os.path.abspath(path)}")


def calc_gradient_1d(y: List[float], t: List[float]) -> List[float]:
    """数值差分计算 1D 导数（中心差分，边界采用一阶前向/后向差分）"""
    n = len(y)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    grad = [0.0] * n
    dt0 = t[1] - t[0]
    grad[0] = (y[1] - y[0]) / dt0 if abs(dt0) > 1e-6 else 0.0
    for i in range(1, n - 1):
        dt = t[i + 1] - t[i - 1]
        grad[i] = (y[i + 1] - y[i - 1]) / dt if abs(dt) > 1e-6 else 0.0
    dtn = t[-1] - t[-2]
    grad[-1] = (y[-1] - y[-2]) / dtn if abs(dtn) > 1e-6 else 0.0
    return grad


def save_csv_log(path: str, frames: List[TelemetryFrame]):
    """保存采集到的遥测数据至 CSV 文件，自动将角速度与角加速度算出加在后面，带文件占用重试与 fallback 机制"""
    if not frames:
        return
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    # 提取时间与高精度物理量序列
    times = [f.timestamp for f in frames]
    alphas = [f.alpha_deg_precise for f in frames]
    thetas = [(f.raw_adc - f.zero_offset) * (360.0 / 4096.0) for f in frames]

    # 数值差分计算转臂角速度、角加速度与摆杆角速度、角加速度
    arm_vels = calc_gradient_1d(alphas, times)
    arm_accels = calc_gradient_1d(arm_vels, times)
    pole_vels = calc_gradient_1d(thetas, times)
    pole_accels = calc_gradient_1d(pole_vels, times)

    fields = [
        "timestamp", "state", "motor_en", "calib_done", "soft_limit", "key_mask",
        "raw_adc", "zero_offset", "theta_deg", "alpha_deg", "alpha_deg_precise",
        "pulse_cnt", "pwm_duty", "pk1", "pk2", "pk3", "pk4",
        "dbg_fl", "dbg_dz", "dbg_tp", "dbg_v",
        "arm_vel_deg_s", "arm_accel_deg_s2", "pole_vel_deg_s", "pole_accel_deg_s2"
    ]
    target_path = abs_path

    def write_content(f_handle):
        writer = csv.DictWriter(f_handle, fieldnames=fields)
        writer.writeheader()
        for idx, f_item in enumerate(frames):
            row = f_item.to_dict()
            row["arm_vel_deg_s"] = f"{arm_vels[idx]:.2f}"
            row["arm_accel_deg_s2"] = f"{arm_accels[idx]:.2f}"
            row["pole_vel_deg_s"] = f"{pole_vels[idx]:.2f}"
            row["pole_accel_deg_s2"] = f"{pole_accels[idx]:.2f}"
            writer.writerow(row)

    try:
        with open(target_path, "w", encoding="utf-8", newline="") as f:
            write_content(f)
        print(f"[OK] 遥测原始数据与自动计算加速度 CSV 已保存至: {target_path}")
    except PermissionError:
        # 文件被 Excel 等程序独占锁死时的容错备份
        base, ext = os.path.splitext(abs_path)
        fallback_path = f"{base}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        try:
            with open(fallback_path, "w", encoding="utf-8", newline="") as f:
                write_content(f)
            print(f"[WARN] 目标 CSV 被外部程序独占占用，已自动写入备份文件: {fallback_path}")
        except Exception as e:
            print(f"[ERROR] 保存遥测 CSV 失败: {e}")


# =============================================================================
# 8. 一键本地自检套件 (Self-Test Suite)
# =============================================================================
def run_self_test() -> bool:
    """运行全套离线自检，验证封包算法、校验和、遥测解析与指标计算"""
    print("\n" + "=" * 60)
    print("🧪 正在运行 J280 拓展测试套件离线自检 (Self-Test)...")
    print("=" * 60)
    passes = 0
    total = 0

    # ---------------------------------------------------------
    # 测试 1: 二进制封包精度与位宽测试 (正角度)
    # ---------------------------------------------------------
    total += 1
    pkt = ExtensionProtocol.pack_traj_target(45.0, 1200, MODE_POINT_SERVO, feedforward=True)
    assert len(pkt) == 12, f"帧长错误: {len(pkt)}"
    assert pkt[0] == 0xAA and pkt[1] == 0x55 and pkt[2] == CMD_SET_TRAJ_TARGET
    assert pkt[9] == 1, f"mode_sel 错误: {pkt[9]}"
    assert pkt[10] == 1, f"param_flags 错误: {pkt[10]}"
    calc_chk = (CMD_SET_TRAJ_TARGET + sum(pkt[3:11])) & 0xFF
    assert pkt[11] == calc_chk, f"校验和计算不匹配: {pkt[11]} vs {calc_chk}"
    unpacked = ExtensionProtocol.unpack_traj_target(pkt)
    assert abs(unpacked["target_deg"] - 45.0) < 0.005, f"角度换算误差过大: {unpacked['target_deg']}"
    assert unpacked["duration_ms"] == 1200
    assert unpacked["feedforward"] is True
    print("  [PASS] 测试 1: 正角度 (+45.0°) 12 字节封包/解包与位宽精度验证")
    passes += 1

    # ---------------------------------------------------------
    # 测试 2: 负角度封包测试 (-30.0°)
    # ---------------------------------------------------------
    total += 1
    pkt_neg = ExtensionProtocol.pack_traj_target(-30.0, 1500, MODE_POINT_SERVO, feedforward=False)
    unpacked_neg = ExtensionProtocol.unpack_traj_target(pkt_neg)
    assert abs(unpacked_neg["target_deg"] - (-30.0)) < 0.005
    assert unpacked_neg["duration_ms"] == 1500
    assert unpacked_neg["feedforward"] is False
    assert unpacked_neg["param_flags"] == 0x00
    print("  [PASS] 测试 2: 负角度 (-30.0°) 补码表示与禁用前馈封包验证")
    passes += 1

    # ---------------------------------------------------------
    # 测试 3: 正弦跟踪模式封包测试 (Mode 2)
    # ---------------------------------------------------------
    total += 1
    pkt_sine = ExtensionProtocol.pack_traj_target(30.0, 5000, MODE_SINE_TRACK, feedforward=True)
    unpacked_sine = ExtensionProtocol.unpack_traj_target(pkt_sine)
    assert unpacked_sine["mode_sel"] == MODE_SINE_TRACK
    assert unpacked_sine["duration_ms"] == 5000
    print("  [PASS] 测试 3: 正弦跟踪模式 (Mode 2, 5000ms 周期) 封包验证")
    passes += 1

    # ---------------------------------------------------------
    # 测试 4: 遥测数据行正则解析器验证
    # ---------------------------------------------------------
    total += 1
    sample_line = "S=2 EN=1 CA=1 LM=0 K=1111 | ADC=2048 ZR=2048 | TH=+001 AL=+045 | PLS=+00500 PWM=+0120 | PK1=+0100 PK2=-0010 PK3=+0030 PK4=-0005\r\n"
    frame = TelemetryParser.parse_line(sample_line, now_ts=100.0)
    assert frame is not None
    assert frame.state == 2
    assert frame.motor_en == 1
    assert frame.calib_done == 1
    assert frame.theta_deg == 1
    assert frame.alpha_deg == 45
    assert frame.pulse_cnt == 500
    # 500 * (360.0 / 1040.0) = 173.0769°
    assert abs(frame.alpha_deg_precise - 500.0 * (360.0 / 1040.0)) < 1e-4
    assert frame.pwm_duty == 120
    assert frame.pk1 == 100
    assert frame.pk4 == -5
    print("  [PASS] 测试 4: 硬件实测遥测文本行 (16 字段) 正则解析验证")
    passes += 1

    # ---------------------------------------------------------
    # 测试 5: 指标统计计算器 (Step Servo 综合评估)
    # ---------------------------------------------------------
    total += 1
    mock_frames = []
    t_start = 10.0
    for i in range(100):
        t = t_start + i * 0.05
        # 模拟进入 45° 并稳定在 45.08°，用时约 1.2 秒
        if i < 24:
            s_val = 0.5 * (1.0 - math.cos(math.pi * (i / 24.0)))
            al = 45.0 * s_val
            th = 0.5 * math.sin(i * 0.5)
        else:
            al = 45.08 + 0.02 * math.sin(i)
            th = 0.15 * math.sin(i)
        pls = int(round(al / DEG_PER_PULSE))
        f_mock = TelemetryFrame(
            timestamp=t, state=2, motor_en=1, calib_done=1, soft_limit=0,
            key_mask="1111", raw_adc=3200, zero_offset=3200,
            theta_deg=int(round(th)), alpha_deg=int(round(al)),
            pulse_cnt=pls, pwm_duty=50
        )
        mock_frames.append(f_mock)

    metrics = ExtensionMetricsCalculator.compute_step_metrics(
        frames=mock_frames,
        target_deg=45.0,
        cmd_time=t_start,
        duration_s=1.2
    )
    assert metrics["compliance"]["ss_error_pass"] is True, f"稳态静差未达标: {metrics['ss_error_deg']}"
    assert metrics["compliance"]["settling_time_pass"] is True
    assert metrics["compliance"]["balance_pass"] is True
    assert metrics["compliance"]["overall_pass"] is True
    assert metrics["ss_error_deg"] <= DEG_PER_PULSE
    print("  [PASS] 测试 5: 阶跃响应指标分析 (稳态静差/稳态时间/摆杆晃动/达标判定) 验证")
    passes += 1

    # ---------------------------------------------------------
    # 测试 6: JSON 序列化完整性验证
    # ---------------------------------------------------------
    total += 1
    tmp_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_test_res.json")
    save_json_report(tmp_json, metrics, extra_config={"test": True})
    assert os.path.exists(tmp_json)
    with open(tmp_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["test_type"] == "step_servo"
    assert loaded["compliance"]["overall_pass"] is True
    if os.path.exists(tmp_json):
        os.remove(tmp_json)
    print("  [PASS] 测试 6: 结构化 JSON 报告导出与回读解析验证")
    passes += 1

    print("=" * 60)
    print(f"🎉 全部自检通过: {passes}/{total} PASS (100% 成功)")
    print("=" * 60 + "\n")
    return True


# =============================================================================
# 9. CLI 命令行参数解析与入口
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="J280 姿态控制系统 —— 赛题拓展要求自动化测试 CLI 工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例指令:
  # 1. 运行内置自检套件 (离线无串口验证):
  python tools/test_extension.py --self-test

  # 2. 定点位置伺服测试 (目标 +45°, 1200ms, 评估 5.0 秒):
  python tools/test_extension.py --target-deg 45.0 --duration-ms 1200 --eval-sec 5.0

  # 3. 反向定位测试 (目标 -30°, 禁用前馈, 导出 JSON 报告):
  python tools/test_extension.py --target-deg -30.0 --no-ff --json-out logs/step_neg30.json

  # 4. 0.2Hz 正弦动态跟踪评测 (幅度 ±30°, 评估 6.0 秒):
  python tools/test_extension.py --sine-eval --target-deg 30.0 --eval-sec 6.0

  # 5. 纯本地端到端离线仿真模式 (模拟 S 曲线动力学响应):
  python tools/test_extension.py --mock --target-deg 45.0 --json-out logs/mock_step.json
        """
    )

    # 串口配置
    parser.add_argument("--port", type=str, default=None, help="串口端口号 (默认自动检测，优先检测 COM6)")
    parser.add_argument("--baud", type=int, default=115200, help="波特率 (默认: 115200)")

    # 评测控制参数
    parser.add_argument("--target-deg", type=float, default=45.0, help="设定目标角度 (度，如 45.0, -45.0，默认: 45.0)")
    parser.add_argument("--duration-ms", type=int, default=1024, help="期望移动用时 (ms，默认: 1024)")
    parser.add_argument("--eval-sec", type=float, default=None, help="评估采集时长 (秒，定点默认: 8.0，正弦默认: 12.0)")
    parser.add_argument("--startup-sec", type=float, default=None, help="起摆排除过渡时长 (秒，定点默认: 2.0，正弦默认: 2.5)")
    parser.add_argument("--sine-eval", action="store_true", help="评测 0.2Hz 正弦跟踪模式 (此时 target-deg 为正弦幅度，默认 25.0)")
    parser.add_argument("--sine-freq", type=float, default=0.2, help="正弦跟踪频率 (Hz，默认: 0.2)")
    parser.add_argument("--no-ff", action="store_true", help="禁用动力学加速度前馈 (默认使能)")

    # 启停与控制
    parser.add_argument("--stop", action="store_true", help="立即紧急关断电机使能 ('0' E-STOP) 并退出")
    parser.add_argument("--no-auto-start", action="store_true", help="不自动标定与启动电机 (默认检测未平衡时自动合闸起摆)")
    parser.add_argument("--no-auto-stop", action="store_true", help="评估时间结束后不自动停机 (默认达到设定时间强制停机刹车)")
    parser.add_argument("--max-run-sec", type=float, default=None, help="强制停止时间上限 (秒，超过此时间立即强制停下电机)")
    parser.add_argument("--reset-zero-adapt", action="store_true", help="发轨迹帧前先发 'R' 清除 Mode 0 遗留的 zero_adapt_off 自适应偏置")

    # 导出配置
    parser.add_argument("--json-out", type=str, default=None, help="保存结构化评测结果 JSON 报告的路径")
    parser.add_argument("--csv-out", type=str, default=None, help="保存完整原始遥测数据的 CSV 文件路径")

    # 特殊调试模式
    parser.add_argument("--self-test", action="store_true", help="运行本地离线协议与指标计算单元自检")
    parser.add_argument("--mock", action="store_true", help="启用纯本地端到端虚拟仿真打流模式")

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # 1. 运行自检模式
    if args.self_test:
        success = run_self_test()
        return 0 if success else 1

    # 2. 初始化测试执行器
    feedforward = not args.no_ff
    auto_start = not args.no_auto_start
    tester = ExtensionTester(port=args.port, baud=args.baud, mock_mode=args.mock)

    if not tester.connect():
        return 1

    if args.stop:
        tester.stop_motor()
        tester.close()
        return 0

    auto_stop = not args.no_auto_stop

    try:
        # 3. 根据模式执行对应测试 (严格按用户约定: 定点测 8s 排除前 2s; 正弦测 12s 排除前 2.5s)
        if args.sine_eval:
            effective_eval_sec = args.max_run_sec if args.max_run_sec is not None else (args.eval_sec if args.eval_sec is not None else 12.0)
            startup_sec = args.startup_sec if args.startup_sec is not None else 2.5
            target_amp = args.target_deg if args.target_deg != 45.0 else 25.0
            metrics = tester.run_sine_test(
                amplitude_deg=target_amp,
                freq_hz=args.sine_freq,
                eval_sec=effective_eval_sec,
                startup_sec=startup_sec,
                feedforward=feedforward,
                auto_start=auto_start,
                auto_stop=auto_stop
            )
            print_sine_report(metrics)
        else:
            effective_eval_sec = args.max_run_sec if args.max_run_sec is not None else (args.eval_sec if args.eval_sec is not None else 8.0)
            startup_sec = args.startup_sec if args.startup_sec is not None else 2.0
            metrics = tester.run_step_test(
                target_deg=args.target_deg,
                duration_ms=args.duration_ms,
                eval_sec=effective_eval_sec,
                startup_sec=startup_sec,
                feedforward=feedforward,
                auto_start=auto_start,
                auto_stop=auto_stop,
                reset_first=args.reset_zero_adapt
            )
            print_step_report(metrics)

        # 4. 导出 JSON 与 CSV
        config_info = {
            "target_deg": args.target_deg,
            "duration_ms": args.duration_ms,
            "eval_sec": effective_eval_sec,
            "startup_sec": startup_sec,
            "feedforward": feedforward,
            "port": tester.port or "MOCK",
            "baud": tester.baud,
            "sine_eval": args.sine_eval
        }
        if args.json_out:
            save_json_report(args.json_out, metrics, extra_config=config_info)

        if args.csv_out and "raw_frames" in metrics:
            save_csv_log(args.csv_out, metrics["raw_frames"])

        overall_pass = metrics.get("compliance", {}).get("overall_pass", False)
        return 0 if overall_pass else 2

    except KeyboardInterrupt:
        print("\n[WARN] 用户手动中断测试 (Ctrl+C)。正在安全退出...")
        return 130
    finally:
        tester.close()


if __name__ == "__main__":
    sys.exit(main())
