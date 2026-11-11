#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 姿态控制系统 —— HTML5 实时波形与在线调参工作台后台服务 (gui_tuner.py)
全国大学生嵌入式芯片与系统设计竞赛 · FPGA 创新设计赛道 · 选题一
目标器件: 高云 GW2A-LV55PG484C8/I7 (GW2A-55C)

核心职责:
  1. 完整对齐最新 FPGA 串口协议 (uart_cmd_rx.v & uart_telemetry.v, 115200 8-N-1):
     - 解析 20Hz 全状态遥测帧 (含 PLS*0.09° 高精度转臂角、PK1~PK4 分量及 DBG:FL/DZ/TP/V 白盒字段)
     - [STATE] v1/v2: 5Hz atomic 49/53-word state, CRC16; V/v queries after each command.
     - Board snapshots own mode, target, configured/active gains and zero/trim/switches.
     - Legacy [PARAMS] / [M1TRIM] echoes remain supported.
     - 发送单字符即时控制指令 ('1','X','S','Z','C','M','R','P','U','+','-','[',']','<','>','{','}','T','F','G','H')
     - 封装并发送二进制控制帧:
       * CMD=0x01: 28 字节原子调参帧 (K1, K2, K3, K4_min, K4_max, KICK)
       * CMD=0x02: 6 字节垂直零位设定帧 (zero_offset_12)
       * CMD=0x04: 12 字节轨迹控制帧 (target_alpha_q16, duration_ms, mode_sel, param_flags)
       * CMD=0x05: 6 字节开环零点偏置标定帧 (param_cal_en, param_cal_bias_8)
       * CMD=0x06: 6 字节 Mode 1 靶心微调帧 (param_mode1_trim_pulses [-50, +50])
       * CMD=0x07/0x08: 8 字节 Mode 3 真实角度目标/补偿帧 (signed rad Q16)
  2. 提供轻量级多线程 HTTP + SSE (Server-Sent Events) 实时流服务，零外部 Web 框架依赖；
  3. 自动以 Edge/Chrome 独立桌面应用窗口 (--app 模式) 拉起 tools/gui_tuner.html。
=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import queue
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import webbrowser

from board_state_protocol import decode_state
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

# Windows 终端 UTF-8 输出容错
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(TOOLS_DIR, "gui_tuner.html")
CONFIG_FILE = os.path.join(TOOLS_DIR, "tuner_config.json")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

VENV_SITE = os.path.join(BASE_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(VENV_SITE) and VENV_SITE not in sys.path:
    sys.path.insert(0, os.path.abspath(VENV_SITE))

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

# =============================================================================
# 1. 协议常量与正则表达式定义 (严格对齐 uart_cmd_rx.v / uart_telemetry.v)
# =============================================================================
CMD_SYNC_BYTE1 = 0xAA
CMD_SYNC_BYTE2 = 0x55
CMD_SET_PARAMS = 0x01  # 24字节载荷 (6 x int32: K1, K2, K3, K4_min, K4_max, KICK)
CMD_SET_ZERO   = 0x02  # 2字节载荷 (uint16: zero_offset_12)
CMD_TRAJ_CTRL  = 0x04  # 8字节载荷 (int32 target_q16, uint16 duration_ms, uint8 mode_sel, uint8 flags)
CMD_CAL_BIAS   = 0x05  # 2字节载荷 (uint8 enable, int8 bias)
CMD_M1_TRIM    = 0x06  # 2字节载荷 (int16 trim_pulses [-50, +50])

ENCODER_CPR = 1040  # 13线霍尔编码器 x 20减速比 x 4倍频 = 1040 CPR
DEG_PER_PULSE = 360.0 / ENCODER_CPR  # ~0.3461538° / pulse (真实物理分辨率)
SCALE_4000_1040 = 4000.0 / 1040.0  # FPGA标称值恢复至真实角度比例系数 (50/13)
MODE1_TARGET_DEG = 120.0
MODE1_BASE_PULSES = 347  # nearest encoder count to physical +120 degrees

# 固化基准参数 (对齐 uart_cmd_rx.v 与 AGENTS.md)
SOLIDIFIED_DEFAULT_PARAMS: Dict[str, int] = {
    "K1": -16500,
    "K2": -1020,
    "K3": -600,
    "K4_min": -4800,
    "K4_max": -3200,
    "KICK": 857222,
    "ZERO": 3196,
}

# 1. 周期遥测帧正则 (兼容 DBG 扩展字段)
TELEMETRY_REGEX = re.compile(
    r"S=(?P<S>\d+)\s+EN=(?P<EN>\d+)\s+CA=(?P<CA>\d+)\s+LM=(?P<LM>\d+)\s+K=(?P<K>[01]{4})\s*\|\s*"
    r"ADC=(?P<ADC>\d+)\s+ZR=(?P<ZR>\d+)\s*\|\s*"
    r"TH=(?P<TH>[+-]?\d+)\s+A[LN]=(?P<AL>[+-]?\d+)\s*\|\s*"
    r"PLS=(?P<PLS>[+-]?\d+)\s+PWM=(?P<PWM>[+-]?\d+)"
    r"(?:\s*\|\s*PK1=(?P<PK1>[+-]?\d+)\s+PK2=(?P<PK2>[+-]?\d+)\s+PK3=(?P<PK3>[+-]?\d+)\s+PK4=(?P<PK4>[+-]?\d+))?"
    r"(?:\s*\|\s*DBG:FL=(?P<FL>[0-9A-Fa-f]{2})\s+DZ=(?P<DZ>[+-]?\d+)\s+TP=(?P<TP>\d+)\s+V=(?P<V>[+-]?\d+))?"
)

# 2. 参数查询回显帧正则: [PARAMS] K1=-16500 K2=-1020 K3=-600 K4_MIN=-4800 K4_MAX=-3200 KICK=857222 ZERO=3196
PARAMS_ECHO_REGEX = re.compile(
    r"\[PARAMS\]\s*"
    r"K1=(?P<K1>[+-]?\d+)\s+"
    r"K2=(?P<K2>[+-]?\d+)\s+"
    r"K3=(?P<K3>[+-]?\d+)\s+"
    r"K4_MIN=(?P<K4_MIN>[+-]?\d+)\s+"
    r"K4_MAX=(?P<K4_MAX>[+-]?\d+)\s+"
    r"KICK=(?P<KICK>[+-]?\d+)\s+"
    r"ZERO=(?P<ZERO>[+-]?\d+)"
)

# 3. Mode 1 靶心微调回显帧正则: [M1TRIM] SET=+00 AP=+00 TGT=0347
M1TRIM_ECHO_REGEX = re.compile(
    r"\[M1TRIM\]\s*SET=(?P<SET>[+-]?\d+)\s+AP=(?P<AP>[+-]?\d+)\s+TGT=(?P<TGT>\d+)"
)


# =============================================================================
# 2. 串口通信与 SSE 广播管理引擎
# =============================================================================
def mode3_phase(state):
    if state['fsm'] == 3:
        return 'protected'
    if not state['flags'] & 1 or state['fsm'] == 0:
        return 'stopped'
    if state['fsm'] == 1:
        return 'balancing'
    if state.get('mode3_control_flags', 0) & 2:
        return 'returning'
    if state.get('mode3_control_flags', 0) & 1:
        return 'manual'
    if not state['flags'] & (1 << 11):
        return 'returning'
    return 'tracking' if state['flags'] & (1 << 12) else 'ramping'


def mode3_reference(state):
    """Separate nominal physical sine from the compensated control reference.

    v1 bit 14 advertises count-scaled trim. Older firmware used 399 legacy
    Q16 per trim step. Preserve that distinction when displaying execution.
    Nominal phase removes the firmware's four-LUT-step command lead.
    """
    degrees = 180.0 / (math.pi * 65536.0)
    legacy_degrees = degrees * SCALE_4000_1040
    if state.get('version', 1) >= 2:
        manual = bool(state['mode3_control_flags'] & 1)
        if manual:
            return dict(position_deg=state['mode3_live_target_q16'] * degrees,
                        velocity_deg_s=0.0, center_deg=0.0, steady=True,
                        control_position_deg=state['mode3_applied_reference_q16'] * legacy_degrees)
    trim = state['trim_applied']
    trim_scale = 103 if state['flags'] & (1 << 14) else 399
    center = 0.0 if state.get('version', 1) >= 2 else trim * DEG_PER_PULSE
    control = (state['alpha_ref_q16'] + trim * trim_scale) * legacy_degrees
    if state.get('version', 1) >= 2:
        control = state['mode3_applied_reference_q16'] * legacy_degrees
    ready = bool(state['flags'] & (1 << 11) and state['flags'] & (1 << 12))
    result = dict(position_deg=None, velocity_deg_s=None, center_deg=center,
                  control_position_deg=control, steady=ready)
    if not ready:
        return result
    drive = state['effective_target_q16']
    if drive == 0:
        if state['target_q16'] == 0:
            result.update(position_deg=center, velocity_deg_s=0.0)
        return result
    gain = state['target_q16'] / drive * degrees
    position = state['alpha_ref_q16'] * gain
    velocity = state['dalpha_ref_q16'] * gain
    omega = 2 * math.pi * .2
    lead = 2 * math.pi * 4 / 128
    result.update(position_deg=center + position*math.cos(lead) - velocity/omega*math.sin(lead),
                  velocity_deg_s=velocity*math.cos(lead) + position*omega*math.sin(lead))
    return result


class SerialWorkbenchHub:
    def __init__(self):
        self.ser: Optional[serial.Serial] = None
        self.port: str = ""
        self.baud: int = 115200
        self.running: bool = False
        self.lock = threading.Lock()
        self.rx_thread: Optional[threading.Thread] = None

        self.history: deque = deque(maxlen=8000)
        self.current_params: Dict[str, int] = self._load_config()
        self.m1_trim: Dict[str, int] = {"set": 0, "ap": 0, "tgt": MODE1_BASE_PULSES}
        # Mode 2 理想目标与独立角度补偿
        self.mode2_target_deg: float = 0.0
        self.mode2_offset_deg: float = 0.0
        # RX-owned board truth. A successful write never changes confirmed state.
        self.traj_state: Optional[Dict[str, Any]] = None
        self.command_lock = threading.RLock()
        self.board_state = None
        self.synthetic_board_state = False
        self._synth_seq = 0
        self._connect_time = 0.0
        self._last_synth_broadcast = 0.0
        self._prev_key_mask = "1111"
        self.board_received_at = 0.0
        self.pending_query_seq = None
        self.query_target = None
        self.command_sent_at = 0.0
        self.state_errors = 0

        # SSE 客户端订阅队列集合
        self.clients_lock = threading.Lock()
        self.clients: List[queue.Queue] = []

    def _load_config(self) -> Dict[str, int]:
        params = dict(SOLIDIFIED_DEFAULT_PARAMS)
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    saved = data.get("params", {})
                    for k in SOLIDIFIED_DEFAULT_PARAMS:
                        if k in saved:
                            params[k] = int(saved[k])
            except Exception:
                pass
        return params

    def save_config(self, new_params: Optional[Dict[str, Any]] = None) -> bool:
        params_to_save = dict(self.current_params)
        if new_params:
            for k in SOLIDIFIED_DEFAULT_PARAMS:
                if k in new_params:
                    params_to_save[k] = int(new_params[k])
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump({"params": params_to_save}, f, indent=2, ensure_ascii=False)
            return True
        except Exception:
            return False

    def register_client(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=300)
        with self.clients_lock:
            self.clients.append(q)
        return q

    def unregister_client(self, q: queue.Queue):
        with self.clients_lock:
            if q in self.clients:
                self.clients.remove(q)

    def broadcast(self, payload: Dict[str, Any]):
        msg = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        with self.clients_lock:
            stale = []
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    stale.append(q)
            for q in stale:
                try:
                    self.clients.remove(q)
                except ValueError:
                    pass

    @staticmethod
    def list_ports() -> List[Dict[str, str]]:
        if not HAS_SERIAL:
            return []
        result = []
        for p in serial.tools.list_ports.comports():
            result.append({
                "device": p.device,
                "label": f"{p.device} ({p.description})" if p.description else p.device,
                "description": p.description or ""
            })
        return result

    def auto_connect(self) -> Tuple[bool, str]:
        if not HAS_SERIAL:
            return False, "未安装 pyserial 库"
        ports = serial.tools.list_ports.comports()
        candidates = []
        for p in ports:
            desc = (p.description or "").lower()
            if any(k in desc for k in ["ch340", "ftdi", "cp210", "uart", "serial", "gowin", "usb"]):
                candidates.append(p.device)
        if not candidates and ports:
            candidates.append(ports[0].device)
        if not candidates:
            return False, "未检测到可用串口，请插入开发板 USB 线后点击刷新"
        return self.connect(candidates[0], self.baud)

    def connect(self, port: str, baud: int = 115200) -> Tuple[bool, str]:
        if baud != 115200:
            return False, "当前 FPGA 固件串口波特率固定为 115200"
        if not HAS_SERIAL:
            return False, "系统未安装 pyserial 库"
        self.disconnect()
        try:
            with self.lock:
                self.ser = serial.Serial(port, baud, timeout=0.05)
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()
                self.port = port
                self.baud = baud
                self.running = True
            self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
            self.rx_thread.start()
            msg = f"已连接串口 {port} @ {baud} bps"
            self.broadcast({"type": "conn_state", "connected": True, "port": port, "msg": msg})
            self._connect_time = time.time()
            self.synthetic_board_state = False
            self._prev_key_mask = "1111"
            # 最小通信协议自启动查询：拉取生效参数、微调回显，并尝试状态快照
            threading.Timer(0.08, lambda: self.send_char_cmd("P")).start()
            threading.Timer(0.18, lambda: self.send_char_cmd("U")).start()
            threading.Timer(0.28, lambda: self.send_char_cmd("V")).start()
            return True, msg
        except Exception as e:
            return False, f"连接 {port} 失败: {e}"

    def disconnect(self):
        self.running = False
        if self.rx_thread and self.rx_thread.is_alive():
            self.rx_thread.join(timeout=0.25)
        with self.lock:
            if self.ser and self.ser.is_open:
                try:
                    self.ser.close()
                except Exception:
                    pass
            self.ser = None
        self.traj_state = None
        self.board_state = None
        self.synthetic_board_state = False
        self.board_received_at = 0.0
        self.query_target = None
        self.pending_query_seq = None
        self.command_sent_at = 0.0
        self.broadcast({"type": "traj_state", "trajectory": None})
        self.broadcast({"type": "conn_state", "connected": False, "port": "", "msg": "串口已断开"})

    def _build_default_traj_state(self, slot: int, target_deg: Optional[float] = None, duration_ms: Optional[int] = None) -> Dict[str, Any]:
        slot_clean = slot % 4
        mode_sel = [0, 1, 3, 2][slot_clean]
        if target_deg is None:
            if slot_clean == 1:
                target_deg = MODE1_TARGET_DEG
            elif slot_clean == 2:
                target_deg = getattr(self, "mode2_target_deg", 0.0)
            elif slot_clean == 3:
                amp = self.traj_state.get("amplitude_deg") if self.traj_state else None
                target_deg = float(amp) if amp is not None else 25.0
            else:
                target_deg = 0.0
        elif slot_clean == 2:
            self.mode2_target_deg = float(target_deg)

        if duration_ms is None:
            duration_ms = 1000 if slot_clean == 0 else (5000 if slot_clean == 3 else 1024)
        target_q16 = int(round(math.radians(target_deg) * 65536.0))
        now = time.time()
        fsm_num = self.board_state.get("fsm", 0) if self.board_state else 0
        m2_offset = getattr(self, "mode2_offset_deg", 0.0)
        eff_deg = (target_deg + m2_offset) if slot_clean == 2 else target_deg

        return {
            "slot": slot_clean,
            "mode_sel": mode_sel,
            "target_q16": target_q16,
            "target_deg": target_deg,
            "effective_target_deg": eff_deg,
            "mode2_target_deg": target_deg if slot_clean == 2 else 0.0,
            "mode2_offset_deg": m2_offset if slot_clean == 2 else 0.0,
            "amplitude_deg": abs(target_deg) if slot_clean == 3 else None,
            "source_mode": "sine" if slot_clean == 3 else "manual",
            "live_target_deg": target_deg if slot_clean == 3 else 0.0,
            "offset_deg": self.traj_state.get("offset_deg", 0.0) if self.traj_state else 0.0,
            "live_supported": True,
            "return_pending": False,
            "drive_amplitude_deg": target_deg if slot_clean == 3 else None,
            "reference": None,
            "phase": "tracking" if fsm_num == 2 else ("stopped" if fsm_num == 0 else "balancing"),
            "duration_ms": duration_ms,
            "start_time": now,
            "source": "host"
        }

    def _update_traj_slot(self, new_slot: int, target_deg: Optional[float] = None, duration_ms: Optional[int] = None):
        slot_clean = new_slot % 4
        self.traj_state = self._build_default_traj_state(slot_clean, target_deg, duration_ms)
        if self.board_state is not None:
            self.board_state["mode"] = slot_clean
            self.board_state["uart_mode"] = [0, 1, 3, 2][slot_clean]
        self.broadcast({"type": "traj_state", "trajectory": self.traj_state})
        if self.board_state is not None:
            self.broadcast({
                "type": "board_state",
                "board": self.board_state,
                "trajectory": self.traj_state,
                "params": self.current_params,
                "trim": self.m1_trim,
                "pending": self.command_sent_at > 0,
                "pending_since": self.command_sent_at
            })

    def is_connected(self) -> bool:
        return self.ser is not None and self.ser.is_open and self.running

    def _write_bytes(self, data: bytes, log_desc: str = "") -> Tuple[bool, str]:
        with self.lock:
            if not self.is_connected() or not self.ser:
                return False, "串口未连接，请先连接板卡！"
            try:
                self.ser.write(data)
                # V follows the complete command, never interleaves packet bytes.
                if data not in (b"V", b"v"):
                    self.ser.write(b"V")
                self.ser.flush()
                self.command_sent_at = time.time()
                if self.query_target is not None:
                    self.query_target = (self.query_target + 1) & 0xFFFFFFFF
                    self.pending_query_seq = self.query_target
            except Exception as e:
                return False, f"串口写入异常: {e}"
        if log_desc:
            self.broadcast({"type": "raw_line", "raw": f"[TX] {log_desc}"})
        return True, log_desc

    # -------------------------------------------------------------------------
    # 发送协议封装实现 (严格对齐 uart_cmd_rx.v)
    # -------------------------------------------------------------------------
    def send_char_cmd(self, ch: str) -> Tuple[bool, str]:
        with self.command_lock:
            ok, msg = self._send_char_cmd(ch)
            return ok, (msg + " · 等待板卡状态回读") if ok else msg

    def _send_char_cmd(self, ch: str) -> Tuple[bool, str]:
        if not ch:
            return False, "空指令"
        c = ch[0]
        if c in ("E", "e", "X", "x", "Q", "q", "0"):
            # 急停双发确保最高可靠性
            self._write_bytes(c.encode("ascii"))
            time.sleep(0.01)
            return self._write_bytes(c.encode("ascii"), f"CMD '{c}' (紧急急停)")
        if c in ("M", "m"):
            ok, msg = self._write_bytes(c.encode("ascii"), f"CMD '{c}' (模式步进)")
            if ok and self.synthetic_board_state:
                curr_slot = self.traj_state["slot"] if self.traj_state else 0
                new_slot = (curr_slot + 1) % 4
                self._update_traj_slot(new_slot)
                msg = f"CMD 'M' (模式步进 -> Mode {new_slot})"
            return ok, msg
        if c in ("Z", "z"):
            ok, msg = self._write_bytes(c.encode("ascii"), f"CMD '{c}' (微调/归零)")
            if ok and self.synthetic_board_state and self.traj_state:
                curr_slot = self.traj_state.get("slot", 0)
                if curr_slot == 2:
                    new_tgt = round(getattr(self, "mode2_target_deg", self.traj_state.get("target_deg", 0.0)) + 5.0, 2)
                    self.mode2_target_deg = new_tgt
                    self._update_traj_slot(2, target_deg=new_tgt)
                    msg = f"CMD 'Z' (Mode 2 目标 +5° -> {new_tgt:+.1f}°)"
                elif curr_slot == 3:
                    new_amp = round((self.traj_state.get("amplitude_deg") or 25.0) + 5.0, 2)
                    self._update_traj_slot(3, target_deg=new_amp)
                    msg = f"CMD 'Z' (Mode 3 振幅 +5° -> {new_amp:.1f}°)"
                elif curr_slot in (0, 1) and self.board_state:
                    self.board_state["pulse_count"] = 0
            return ok, msg
        if c in ("R", "r"):
            ok, msg = self._write_bytes(c.encode("ascii"), f"CMD '{c}' (复位参数与模式)")
            if ok and self.synthetic_board_state:
                self._update_traj_slot(0)
            return ok, msg
        return self._write_bytes(c.encode("ascii"), f"CMD '{c}'")

    def send_params_0x01(self, params: Dict[str, Any]) -> Tuple[bool, str]:
        requested_params = dict(self.current_params)
        for k in ["K1", "K2", "K3", "K4_min", "K4_max", "KICK", "ZERO"]:
            if k in params:
                requested_params[k] = int(params[k])
        k1 = int(requested_params["K1"])
        k2 = int(requested_params["K2"])
        k3 = int(requested_params["K3"])
        k4_min = int(requested_params["K4_min"])
        k4_max = int(requested_params["K4_max"])
        kick = int(requested_params["KICK"])
        zero = int(requested_params["ZERO"]) & 0x0FFF

        # 1. 发送 28 字节 CMD=0x01 调参帧
        payload_01 = struct.pack(">iiiiii", k1, k2, k3, k4_min, k4_max, kick)
        chk_01 = (CMD_SET_PARAMS + sum(payload_01)) & 0xFF
        pkt_01 = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_SET_PARAMS) + payload_01 + struct.pack(">B", chk_01)
        ok1, msg1 = self._write_bytes(
            pkt_01,
            f"CMD=0x01 K1={k1} K2={k2} K3={k3} K4_MIN={k4_min} K4_MAX={k4_max} KICK={kick}"
        )
        if not ok1:
            return False, msg1

        # 2. 发送 6 字节 CMD=0x02 零位帧
        time.sleep(0.005)
        ok2, _ = self.send_zero_0x02(zero)
        return ok2, f"📤 已发送参数，等待板卡回读: K1={k1}, K2={k2}, K3={k3}, K4={k4_min}/{k4_max}, KICK={kick}, ZERO={zero}"

    def send_zero_0x02(self, zero_val: int) -> Tuple[bool, str]:
        z = max(0, min(4095, int(zero_val)))
        payload = struct.pack(">H", z & 0x0FFF)
        chk = (CMD_SET_ZERO + sum(payload)) & 0xFF
        pkt = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_SET_ZERO) + payload + struct.pack(">B", chk)
        return self._write_bytes(pkt, f"CMD=0x02 ZERO={z}")

    def send_traj_0x04(self, target_deg: float, duration_ms: int, mode_sel: int, ff: bool = True) -> Tuple[bool, str]:
        with self.command_lock:
            return self._send_traj_0x04(target_deg, duration_ms, mode_sel, ff)

    def _send_traj_0x04(self, target_deg: float, duration_ms: int, mode_sel: int, ff: bool) -> Tuple[bool, str]:
        if not math.isfinite(target_deg) or not -360.0 <= target_deg <= 360.0:
            return False, "目标角度须为 -360°～360° 之间的有限数值"
        if mode_sel not in (0, 1, 2, 3):
            return False, "无效的模式选择"
        if mode_sel == 0:
            target_q16 = 0
            log_target_deg = 0.0
        elif mode_sel == 1:
            # Explicit mode_sel=1 selects the fixed physical +120-degree servo.
            # The FPGA chooses 347 encoder counts; target value does not select modes.
            target_q16 = int(round(math.radians(MODE1_TARGET_DEG) * 65536.0))
            log_target_deg = MODE1_TARGET_DEG
        elif mode_sel == 2:
            # Mode 3 (mode_sel=2): 0.2Hz 正弦动态跟踪 (接收真实物理振幅 Q16)
            target_q16 = int(round(abs(float(target_deg)) * math.pi / 180.0 * 65536.0))
            log_target_deg = abs(float(target_deg))
        else:
            # Mode 2 wire protocol retains the historical 4000-CPR control
            # scale; the UI input and board readback are physical degrees.
            target_q16 = int(round(math.radians(float(target_deg)) * 65536.0 / SCALE_4000_1040))
            log_target_deg = float(target_deg)
        dur = max(100, min(65535, int(duration_ms)))
        mode = max(0, min(3, int(mode_sel)))
        flags = 0x01 if ff else 0x00
        payload = struct.pack(">iHBB", target_q16, dur, mode, flags)
        chk = (CMD_TRAJ_CTRL + sum(payload)) & 0xFF
        pkt = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_TRAJ_CTRL) + payload + struct.pack(">B", chk)
        ok, msg = self._write_bytes(
            pkt,
            f"CMD=0x04 TRAJ mode={mode} target={log_target_deg:+.1f}° (Q16={target_q16}) dur={dur}ms ff={int(ff)}"
        )
        if ok and self.synthetic_board_state:
            slot = {0: 0, 1: 1, 3: 2, 2: 3}.get(mode, 0)
            nominal_deg = getattr(self, "mode2_target_deg", log_target_deg) if slot == 2 else log_target_deg
            self._update_traj_slot(slot, target_deg=nominal_deg, duration_ms=dur)
        return ok, ("轨迹指令已发送，等待板卡回读") if ok else msg

    def send_cal_bias_0x05(self, enable: bool, bias: int) -> Tuple[bool, str]:
        en_byte = 0x01 if enable else 0x00
        bias_clamped = max(-128, min(127, int(bias)))
        payload = struct.pack(">Bb", en_byte, bias_clamped)
        chk = (CMD_CAL_BIAS + sum(payload)) & 0xFF
        pkt = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_CAL_BIAS) + payload + struct.pack(">B", chk)
        return self._write_bytes(pkt, f"CMD=0x05 CAL_BIAS en={en_byte} bias={bias_clamped:+d}")

    def send_m1_trim_0x06(self, trim_pulses: int) -> Tuple[bool, str]:
        t = max(-50, min(50, int(trim_pulses)))
        payload = struct.pack(">h", t)
        chk = (CMD_M1_TRIM + sum(payload)) & 0xFF
        pkt = struct.pack(">BBB", CMD_SYNC_BYTE1, CMD_SYNC_BYTE2, CMD_M1_TRIM) + payload + struct.pack(">B", chk)
        return self._write_bytes(pkt, f"CMD=0x06 M1_TRIM={t:+d} pulses (target={MODE1_BASE_PULSES + t})")

    def send_mode2_target(self, target_deg: float) -> Tuple[bool, str]:
        with self.command_lock:
            if not math.isfinite(target_deg) or not -360.0 <= target_deg <= 360.0:
                return False, "Mode 2 目标角度须为 -360°～360° 之间的有限数值"
            self.mode2_target_deg = float(target_deg)
            applied = self.mode2_target_deg + self.mode2_offset_deg
            ok, msg = self.send_traj_0x04(applied, 1024, 3, False)
            if ok and self.traj_state:
                self.traj_state["target_deg"] = self.mode2_target_deg
                self.traj_state["mode2_target_deg"] = self.mode2_target_deg
                self.traj_state["mode2_offset_deg"] = self.mode2_offset_deg
                self.traj_state["effective_target_deg"] = applied
                if getattr(self, "synthetic_board_state", False):
                    self.broadcast({"type": "traj_state", "trajectory": self.traj_state})
            return ok, f"Mode 2 目标已设为 {self.mode2_target_deg:+.2f}° (独立补偿 {self.mode2_offset_deg:+.2f}°, 执行参考 {applied:+.2f}°)"

    def send_mode2_offset(self, offset_deg: float) -> Tuple[bool, str]:
        with self.command_lock:
            if not math.isfinite(offset_deg) or not -30.0 <= offset_deg <= 30.0:
                return False, "Mode 2 独立补偿须在 ±30.0° 范围内"
            self.mode2_offset_deg = float(offset_deg)
            applied = self.mode2_target_deg + self.mode2_offset_deg
            ok, msg = self.send_traj_0x04(applied, 1024, 3, False)
            if ok and self.traj_state:
                self.traj_state["target_deg"] = self.mode2_target_deg
                self.traj_state["mode2_target_deg"] = self.mode2_target_deg
                self.traj_state["mode2_offset_deg"] = self.mode2_offset_deg
                self.traj_state["effective_target_deg"] = applied
                if getattr(self, "synthetic_board_state", False):
                    self.broadcast({"type": "traj_state", "trajectory": self.traj_state})
            return ok, f"Mode 2 独立补偿已设为 {self.mode2_offset_deg:+.2f}° (目标 {self.mode2_target_deg:+.2f}°, 执行参考 {applied:+.2f}°)"

    def send_mode3_value(self, command: int, value_deg: float) -> Tuple[bool, str]:
        """Independent physical reference/offset; board readback owns confirmation."""
        with self.command_lock:
            limit = 360.0 if command == 0x07 else 30.0
            if command not in (0x07, 0x08) or not math.isfinite(value_deg) or abs(value_deg) > limit:
                return False, f"角度须为 ±{limit:g}° 范围内的有限数值"
            state = self.board_state
            if not self.is_connected() or not state or time.time() - self.board_received_at > 1.5:
                return False, "请连接板卡并等待新鲜状态回读"
            if not getattr(self, "synthetic_board_state", False) and state.get('version', 1) < 2:
                return False, "当前固件不支持 Mode 3 独立目标与角度补偿"
            if state['mode'] != 3:
                return False, "请先切入 Mode 3"
            payload = struct.pack(">i", round(math.radians(value_deg) * 65536))
            packet = bytes((0xAA, 0x55, command)) + payload + bytes(((command + sum(payload)) & 255,))
            ok, msg = self._write_bytes(packet, f"Mode 3 {'目标' if command == 7 else '角度补偿'} {value_deg:+.2f}° · 等待板卡回读")
            if ok and getattr(self, "synthetic_board_state", False) and self.traj_state:
                if command == 0x08:
                    self.traj_state["offset_deg"] = value_deg
                elif command == 0x07:
                    self.traj_state["live_target_deg"] = value_deg
                self.broadcast({"type": "traj_state", "trajectory": self.traj_state})
            return ok, msg

    # -------------------------------------------------------------------------
    # 后台串口接收与协议解析主循环
    # -------------------------------------------------------------------------
    def _rx_loop(self):
        buf = bytearray()
        while self.running:
            if not self.ser or not self.ser.is_open:
                time.sleep(0.05)
                continue
            try:
                waiting = self.ser.in_waiting
                chunk = self.ser.read(max(1, waiting))
                if not chunk:
                    continue
                buf.extend(chunk)
                while b"\n" in buf:
                    idx = buf.index(b"\n")
                    raw_line = buf[:idx].decode("ascii", errors="replace").strip()
                    del buf[:idx + 1]
                    if not raw_line:
                        continue
                    self._parse_and_dispatch(raw_line)
            except Exception as e:
                if self.running:
                    print(f"[WARN] 串口读取异常: {e}")
                time.sleep(0.05)

    def _parse_and_dispatch(self, line: str):
        now = time.time()

        if line.startswith("[STATE]"):
            # 兼容处理：检查是否为硬件全零占位帧（板端 STATE 未启用或无效）
            parts = line.strip().split()
            hex_part = parts[1].split("*")[0] if len(parts) > 1 else ""
            if hex_part and all(ch == "0" for ch in hex_part):
                return

            try:
                state = decode_state(line)
            except ValueError:
                self.state_errors += 1
                if self.board_state and not getattr(self, "synthetic_board_state", False):
                    self.broadcast({"type": "sync_error", "msg": "状态帧校验失败，等待下一帧", "errors": self.state_errors})
                return
            self.synthetic_board_state = False
            old = self.board_state
            reboot = bool(old and state["sequence"] <= 2 and state["uptime_ms"] < 1000 and
                          old["uptime_ms"] > state["uptime_ms"] + 100)
            if old and not reboot:
                delta = (state["sequence"] - old["sequence"]) & 0xFFFFFFFF
                if delta == 0 or delta >= 0x80000000:
                    return
            state["received_at"] = now
            state["reboot_detected"] = reboot
            with self.lock:
                self.board_state = state
                self.board_received_at = now
                if reboot:
                    self.query_target = None
                    self.pending_query_seq = None
                    self.command_sent_at = 0.0
                if self.pending_query_seq is not None:
                    delta = (state["query_seq"] - self.pending_query_seq) & 0xFFFFFFFF
                    if delta < 0x80000000:
                        self.pending_query_seq = None
                        self.command_sent_at = 0.0
                else:
                    self.command_sent_at = 0.0
                if self.pending_query_seq is None:
                    self.query_target = state["query_seq"]
                self.current_params = {"K1": state["k1"], "K2": state["k2"], "K3": state["k3"],
                                       "K4_min": state["k4_min"], "K4_max": state["k4_max"],
                                       "KICK": state["kick"], "ZERO": state["zero_config"]}
                self.m1_trim = {"set": state["trim_set"], "ap": state["trim_applied"], "tgt": MODE1_BASE_PULSES + state["trim_applied"]}
                target = state["mode2_target_q16"] if state["mode"] == 2 else state["target_q16"]
                if state["mode"] == 3:
                    target_deg = target * 180.0 / (math.pi * 65536.0)
                    drive_amp_deg = state["effective_target_q16"] * 180.0 / (math.pi * 65536.0) * SCALE_4000_1040
                    eff_deg = target_deg if state["flags"] & (1 << 13) else drive_amp_deg
                elif state["mode"] == 1:
                    target_deg = MODE1_TARGET_DEG
                    eff_deg = (MODE1_BASE_PULSES + state["trim_applied"]) * DEG_PER_PULSE
                elif state["mode"] == 0:
                    target_deg = 0.0
                    eff_deg = 0.0
                else:
                    # Mode 2: 独立角度补偿不计入目标角度
                    # 板卡 mode2_target_q16 返回的是下发的执行参考 (applied = nominal_target + offset)
                    board_applied_deg = (target * 180.0 / (math.pi * 65536.0)) * SCALE_4000_1040
                    eff_deg = (state["effective_target_q16"] * 180.0 / (math.pi * 65536.0)) * SCALE_4000_1040
                    m2_offset = getattr(self, "mode2_offset_deg", 0.0)
                    nominal_target_deg = board_applied_deg - m2_offset
                    if abs(nominal_target_deg - getattr(self, "mode2_target_deg", 0.0)) > 0.08:
                        self.mode2_target_deg = round(nominal_target_deg, 2)
                    target_deg = self.mode2_target_deg
                amplitude_deg = target * 180.0 / (math.pi * 65536.0) if state['mode'] == 3 else None
                manual = state['mode'] == 3 and bool(state.get('mode3_control_flags', 0) & 1)
                live_deg = state.get('mode3_live_target_q16', 0) * 180.0 / (math.pi * 65536.0)
                offset_deg = state.get('mode3_offset_q16', 0) * 180.0 / (math.pi * 65536.0)
                if manual:
                    target_deg = eff_deg = live_deg
                self.traj_state = {"slot": state["mode"], "mode_sel": [0, 1, 3, 2][state["mode"]],
                                   "target_q16": int(round(math.radians(target_deg) * 65536.0 / SCALE_4000_1040)) if state["mode"] == 2 else target,
                                   "target_deg": target_deg,
                                   "effective_target_deg": eff_deg,
                                   "mode2_target_deg": target_deg if state["mode"] == 2 else 0.0,
                                   "mode2_offset_deg": getattr(self, "mode2_offset_deg", 0.0) if state["mode"] == 2 else 0.0,
                                   "amplitude_deg": amplitude_deg, "source_mode": "manual" if manual else "sine",
                                   "live_target_deg": live_deg, "offset_deg": offset_deg,
                                   "live_supported": state.get('version', 1) >= 2,
                                   "return_pending": bool(state.get('mode3_control_flags', 0) & 2),
                                   "drive_amplitude_deg": drive_amp_deg if state["mode"] == 3 else None,
                                   "reference": mode3_reference(state) if state["mode"] == 3 else None,
                                   "phase": mode3_phase(state) if state["mode"] == 3 else None,
                                   "duration_ms": state["duration_ms"], "start_time": now, "source": "board"}
            self.broadcast({"type": "board_state", "board": state, "trajectory": self.traj_state,
                            "params": self.current_params, "trim": self.m1_trim,
                            "pending": self.command_sent_at > 0, "pending_since": self.command_sent_at})
            return

        # 1. 优先匹配周期遥测帧
        m_tel = TELEMETRY_REGEX.search(line)
        if m_tel:
            pls = int(m_tel.group("PLS"))
            frame = {
                "timestamp": now,
                "state": int(m_tel.group("S")),
                "motor_en": int(m_tel.group("EN")),
                "calib_done": int(m_tel.group("CA")),
                "soft_limit": int(m_tel.group("LM")),
                "key_mask": m_tel.group("K"),
                "raw_adc": int(m_tel.group("ADC")),
                "zero_offset": int(m_tel.group("ZR")),
                "theta_deg": int(m_tel.group("TH")),
                "alpha_deg": int(m_tel.group("AL")),
                "alpha_deg_precise": round(pls * DEG_PER_PULSE, 3),
                "pulse_cnt": pls,
                "pwm_duty": int(m_tel.group("PWM")),
                "pk1": int(m_tel.group("PK1")) if m_tel.group("PK1") else 0,
                "pk2": int(m_tel.group("PK2")) if m_tel.group("PK2") else 0,
                "pk3": int(m_tel.group("PK3")) if m_tel.group("PK3") else 0,
                "pk4": int(m_tel.group("PK4")) if m_tel.group("PK4") else 0,
                "dbg_fl": m_tel.group("FL") if m_tel.group("FL") else "00",
                "dbg_dz": int(m_tel.group("DZ")) if m_tel.group("DZ") else 0,
                "dbg_tp": int(m_tel.group("TP")) if m_tel.group("TP") else 0,
                "dbg_v": int(m_tel.group("V")) if m_tel.group("V") else 0,
            }
            with self.lock:
                self.history.append(frame)
            self.broadcast({"type": "telemetry", "frame": frame, "raw": line})

            # 监听硬件按键物理动作（低电平有效）
            curr_k = frame.get("key_mask", "1111")
            prev_k = getattr(self, "_prev_key_mask", "1111")
            self._prev_key_mask = curr_k

            if len(prev_k) == 4 and len(curr_k) == 4:
                # SW4 按键（bit 3）：模式步进下降沿 1 -> 0
                if prev_k[3] == "1" and curr_k[3] == "0":
                    curr_slot = self.traj_state["slot"] if self.traj_state else 0
                    new_slot = (curr_slot + 1) % 4
                    self._update_traj_slot(new_slot)
                    self.broadcast({
                        "type": "raw_line",
                        "raw": f"[INFO] 检测到硬件按键 SW4 按下，板卡模式步进至 Mode {new_slot}"
                    })

                # SW2 按键（bit 1）：目标/振幅 +5° 下降沿 1 -> 0
                if prev_k[1] == "1" and curr_k[1] == "0" and self.traj_state:
                    curr_slot = self.traj_state.get("slot", 0)
                    if curr_slot == 2:
                        new_tgt = round(self.traj_state.get("target_deg", 0.0) + 5.0, 2)
                        self.mode2_target_deg = new_tgt
                        self._update_traj_slot(2, target_deg=new_tgt)
                        self.broadcast({
                            "type": "raw_line",
                            "raw": f"[INFO] 检测到硬件按键 SW2 按下，Mode 2 目标增加至 {new_tgt:+.1f}°"
                        })
                    elif curr_slot == 3:
                        new_amp = round((self.traj_state.get("amplitude_deg") or 25.0) + 5.0, 2)
                        self._update_traj_slot(3, target_deg=new_amp)
                        self.broadcast({
                            "type": "raw_line",
                            "raw": f"[INFO] 检测到硬件按键 SW2 按下，Mode 3 振幅增加至 {new_amp:.1f}°"
                        })

            # 最小通信协议自适应：当板端未输出有效 [STATE] 时，从遥测与参数自动合成状态
            if self.board_state is None or getattr(self, "synthetic_board_state", False):
                if now - getattr(self, "_last_synth_broadcast", 0.0) >= 0.20:
                    self._last_synth_broadcast = now
                    self.synthetic_board_state = True
                    # 模式号始终与当前确认槽位同步，绝不误用 TP 梯度
                    mode_num = self.traj_state["slot"] if self.traj_state else 0
                    fsm_num = frame["state"]
                    flags_val = int(frame["dbg_fl"], 16) | (frame["motor_en"] & 1)
                    zr = frame["zero_offset"]

                    synth = {
                        "version": 1,
                        "sequence": getattr(self, "_synth_seq", 0) + 1,
                        "uptime_ms": int((now - getattr(self, "_connect_time", now)) * 1000),
                        "mode": mode_num,
                        "fsm": fsm_num,
                        "flags": flags_val,
                        "keys": int(frame["key_mask"], 2),
                        "target_q16": 0,
                        "effective_target_q16": 0,
                        "alpha_ref_q16": 0,
                        "dalpha_ref_q16": 0,
                        "theta_ref_q16": 0,
                        "mode2_target_q16": 0,
                        "pulse_count": pls,
                        "alpha_q16": int(round(frame["alpha_deg"] * 65536.0)),
                        "dalpha_q16": frame["dbg_v"],
                        "theta_q16": int(round(frame["theta_deg"] * 65536.0)),
                        "dtheta_q16": 0,
                        "adc": frame["raw_adc"],
                        "zero_config": zr,
                        "zero_effective": zr,
                        "zero_adapt": 0,
                        "servo_bias": 0,
                        "k1": self.current_params.get("K1", -16500),
                        "k2": self.current_params.get("K2", -1020),
                        "k3": self.current_params.get("K3", -600),
                        "k4_min": self.current_params.get("K4_min", -4800),
                        "k4_max": self.current_params.get("K4_max", -3200),
                        "kick": self.current_params.get("KICK", 857222),
                        "active_k1": frame["pk1"] or self.current_params.get("K1", -16500),
                        "active_k2": frame["pk2"] or self.current_params.get("K2", -1020),
                        "active_k3": frame["pk3"] or self.current_params.get("K3", -600),
                        "active_k4": frame["pk4"] or self.current_params.get("K4_min", -4800),
                        "trim_set": self.m1_trim.get("set", 0),
                        "trim_applied": self.m1_trim.get("ap", 0),
                        "cal_bias": 0,
                        "pwm": frame["pwm_duty"],
                        "pk1": frame["pk1"],
                        "pk2": frame["pk2"],
                        "pk3": frame["pk3"],
                        "pk4": frame["pk4"],
                        "dbg_flags": int(frame["dbg_fl"], 16),
                        "dbg_dz": frame["dbg_dz"],
                        "dbg_tp": frame["dbg_tp"],
                        "uart_target_q16": 0,
                        "uart_mode": [0, 1, 3, 2][mode_num],
                        "duration_ms": 1024,
                        "query_seq": 0,
                        "zero_epoch": 0,
                        "received_at": now,
                        "reboot_detected": False,
                    }
                    self._synth_seq = synth["sequence"]
                    self.board_state = synth
                    self.board_received_at = now

                    if self.command_sent_at > 0 and now - self.command_sent_at > 0.35:
                        self.command_sent_at = 0.0
                        self.pending_query_seq = None

                    if self.traj_state is None:
                        self.traj_state = self._build_default_traj_state(mode_num)
                    else:
                        # 仅更新动态运行阶段，不冲刷模式槽位与目标设定
                        self.traj_state["phase"] = "tracking" if fsm_num == 2 else ("stopped" if fsm_num == 0 else "balancing")

                    self.broadcast({
                        "type": "board_state",
                        "board": synth,
                        "trajectory": self.traj_state,
                        "params": self.current_params,
                        "trim": self.m1_trim,
                        "pending": self.command_sent_at > 0,
                        "pending_since": self.command_sent_at
                    })
            return

        # 2. 匹配参数查询回显帧 [PARAMS]
        m_par = PARAMS_ECHO_REGEX.search(line)
        if m_par:
            echo_params = {
                "K1": int(m_par.group("K1")),
                "K2": int(m_par.group("K2")),
                "K3": int(m_par.group("K3")),
                "K4_min": int(m_par.group("K4_MIN")),
                "K4_max": int(m_par.group("K4_MAX")),
                "KICK": int(m_par.group("KICK")),
                "ZERO": int(m_par.group("ZERO")),
            }
            if self.board_state is None:
                self.current_params.update(echo_params)
            self.broadcast({"type": "params_echo", "params": echo_params, "raw": line})
            return

        # 3. 匹配 Mode 1 靶心微调回显帧 [M1TRIM]
        m_trim = M1TRIM_ECHO_REGEX.search(line)
        if m_trim:
            trim_info = {
                "set": int(m_trim.group("SET")),
                "ap": int(m_trim.group("AP")),
                "tgt": int(m_trim.group("TGT")),
            }
            if self.board_state is None:
                self.m1_trim = trim_info
            self.broadcast({"type": "m1trim_echo", "trim": trim_info, "raw": line})
            return

        # 4. 其他未分类串口文本行
        self.broadcast({"type": "raw_line", "raw": line})

    def export_csv_bytes(self) -> Tuple[bytes, str]:
        with self.lock:
            rows = list(self.history)
        os.makedirs(LOGS_DIR, exist_ok=True)
        fname = f"telemetry_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        fpath = os.path.join(LOGS_DIR, fname)

        fieldnames = [
            "timestamp", "state", "motor_en", "calib_done", "soft_limit", "key_mask",
            "raw_adc", "zero_offset", "theta_deg", "alpha_deg", "alpha_deg_precise",
            "pulse_cnt", "pwm_duty", "pk1", "pk2", "pk3", "pk4",
            "dbg_fl", "dbg_dz", "dbg_tp", "dbg_v"
        ]
        sio = io.StringIO()
        writer = csv.DictWriter(sio, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        csv_text = sio.getvalue()
        try:
            with open(fpath, "w", encoding="utf-8", newline="") as f:
                f.write(csv_text)
        except Exception:
            pass
        return csv_text.encode("utf-8"), fname


# =============================================================================
# 3. HTTP 与 SSE 请求处理器
# =============================================================================
HUB = SerialWorkbenchHub()


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any):
        # 静默常规 HTTP 访问日志，保持控制台清爽
        pass

    def _send_json(self, data: Dict[str, Any], status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html", "/gui_tuner.html"):
            if not os.path.exists(HTML_PATH):
                self.send_error(404, "gui_tuner.html not found")
                return
            with open(HTML_PATH, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/api/status":
            self._send_json({
                "connected": HUB.is_connected(),
                "port": HUB.port,
                "baud": HUB.baud,
                "ports": HUB.list_ports(),
                "params": HUB.current_params,
                "m1_trim": HUB.m1_trim,
                "trajectory": HUB.traj_state,
                "board_state": HUB.board_state,
                "board_received_at": HUB.board_received_at,
                "pending": HUB.command_sent_at > 0,
                "pending_since": HUB.command_sent_at,
                "state_errors": HUB.state_errors,
            })
            return

        if path == "/api/export_csv":
            csv_bytes, fname = HUB.export_csv_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(csv_bytes)))
            self.end_headers()
            self.wfile.write(csv_bytes)
            return

        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            client_q = HUB.register_client()
            try:
                while True:
                    try:
                        msg = client_q.get(timeout=10.0)
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                    except queue.Empty:
                        # 发送心跳注释保持连接
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception:
                pass
            finally:
                HUB.unregister_client(client_q)
            return

        self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json()

        if path == "/api/connect":
            action = body.get("action", "connect")
            if action == "disconnect":
                HUB.disconnect()
                self._send_json({"connected": False, "port": "", "msg": "已断开串口连接"})
            else:
                port = str(body.get("port", "")).strip()
                baud = int(body.get("baud", 115200))
                if not port:
                    ok, msg = HUB.auto_connect()
                else:
                    ok, msg = HUB.connect(port, baud)
                self._send_json({"ok": ok, "connected": HUB.is_connected(), "port": HUB.port if HUB.is_connected() else "", "msg": msg})
            return

        if path == "/api/cmd":
            cmd_ch = str(body.get("cmd", ""))
            ok, msg = HUB.send_char_cmd(cmd_ch)
            self._send_json({"ok": ok, "msg": msg, "trajectory": HUB.traj_state})
            return

        if path == "/api/params":
            ok, msg = HUB.send_params_0x01(body)
            self._send_json({"ok": ok, "msg": msg, "params": HUB.current_params})
            return

        if path == "/api/zero":
            z = int(body.get("zero", 3196))
            ok, msg = HUB.send_zero_0x02(z)
            self._send_json({"ok": ok, "msg": msg})
            return

        if path == "/api/traj":
            try:
                target_deg = float(body.get("target_deg", 0.0))
                duration_ms = int(body.get("duration_ms", 1024))
                mode_sel = int(body.get("mode_sel", 0))
                ff = bool(body.get("ff", True))
                ok, msg = HUB.send_traj_0x04(target_deg, duration_ms, mode_sel, ff)
            except (ValueError, TypeError, OverflowError):
                ok, msg = False, "目标角度、时长或模式格式无效"
            self._send_json({"ok": ok, "msg": msg, "trajectory": HUB.traj_state})
            return

        if path == "/api/mode2/target":
            try:
                target_deg = float(body.get("target_deg", 0.0))
                ok, msg = HUB.send_mode2_target(target_deg)
            except (ValueError, TypeError, OverflowError):
                ok, msg = False, "目标角度数值无效"
            self._send_json({"ok": ok, "msg": msg, "trajectory": HUB.traj_state})
            return

        if path == "/api/mode2/offset":
            try:
                offset_deg = float(body.get("offset_deg", 0.0))
                ok, msg = HUB.send_mode2_offset(offset_deg)
            except (ValueError, TypeError, OverflowError):
                ok, msg = False, "补偿角度数值无效"
            self._send_json({"ok": ok, "msg": msg, "trajectory": HUB.traj_state})
            return

        if path in ("/api/mode3/live", "/api/mode3/offset"):
            key = "target_deg" if path.endswith("/live") else "offset_deg"
            try:
                value = float(body[key])
                ok, msg = HUB.send_mode3_value(0x07 if key == "target_deg" else 0x08, value)
            except (KeyError, TypeError, ValueError, OverflowError):
                ok, msg = False, "请填写有效的角度数值"
            self._send_json({"ok": ok, "msg": msg})
            return

        if path == "/api/cal_bias":
            en = bool(body.get("enable", False))
            bias = int(body.get("bias", 0))
            ok, msg = HUB.send_cal_bias_0x05(en, bias)
            self._send_json({"ok": ok, "msg": msg})
            return

        if path == "/api/m1_trim":
            trim = int(body.get("trim_pulses", 11))
            ok, msg = HUB.send_m1_trim_0x06(trim)
            self._send_json({"ok": ok, "msg": msg})
            return

        if path == "/api/save_config":
            ok = HUB.save_config(body)
            self._send_json({"ok": ok, "msg": "💾 本地配置已保存至 tools/tuner_config.json" if ok else "❌ 保存配置失败"})
            return

        self.send_error(404, "Not Found")


# =============================================================================
# 4. 浏览器独立窗口 (--app) 启动器与主入口
# =============================================================================
def find_free_port(preferred: int = 8765) -> int:
    for p in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return preferred


def open_app_window(url: str):
    """优先使用 Edge 或 Chrome 的 --app 模式以独立桌面窗口打开 HTML 界面，回退系统默认浏览器"""
    if sys.platform == "win32":
        candidates = [
            shutil.which("msedge"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            shutil.which("chrome"),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ]
        for exe in candidates:
            if exe and os.path.exists(exe):
                try:
                    subprocess.Popen([exe, f"--app={url}", "--window-size=1360,840"])
                    return
                except Exception:
                    pass
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description="J280 姿态控制系统 HTML5 实时波形与调参服务")
    parser.add_argument("--port", type=int, default=8765, help="本地 HTTP 服务端口 (默认 8765)")
    parser.add_argument("--serial-port", type=str, default="", help="指定连接的串口 (如 COM8)")
    parser.add_argument("--no-browser", action="store_true", help="仅启动后台服务，不自动弹出浏览器")
    args = parser.parse_args()

    # 启动时自动尝试连接串口
    if args.serial_port:
        ok, msg = HUB.connect(args.serial_port, 115200)
    else:
        ok, msg = HUB.auto_connect()
    print(f"[INFO] 串口初始化状态: {msg}")

    http_port = find_free_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", http_port), WorkbenchRequestHandler)
    url = f"http://127.0.0.1:{http_port}/"

    print("=" * 72)
    print(f"  J280 实时波形与在线调参 HTML5 工作台已启动")
    print(f"  访问地址: {url}")
    print(f"  HTML文件路径: {HTML_PATH}")
    print(f"  按 Ctrl+C 可随时停止服务并安全释放串口")
    print("=" * 72)

    if not args.no_browser:
        threading.Timer(0.3, lambda: open_app_window(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] 正在关闭服务并释放串口...")
    finally:
        HUB.disconnect()
        server.server_close()


if __name__ == "__main__":
    main()
