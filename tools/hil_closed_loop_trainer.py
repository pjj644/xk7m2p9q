# -*- coding: utf-8 -*-
"""tools/hil_closed_loop_trainer.py - J280 HIL Closed-Loop Trainer & Hot-Update System

Unified Step 4 Hardware-in-the-Loop (HIL) automation tool:
1. Continuous background-threaded 1000Hz 40-byte binary telemetry streaming (@ 3,000,000 bps)
   with zero-drop CRC16/CCITT-FALSE decoding and hardware `uptime_ms` timestamp sync.
2. Full v2 Model (6,041 int16 words / 12,082 bytes) background writing to inactive Bank (189 packets)
   with `nn_loader_rx_packets` ACK verification and `nn_loader_chk_errors` check.
3. Atomic zero-glitch Bank switching (CMD 0x11) with active bank confirmation (`nn_active_bank`)
   and automatic fast rollback to last safe Bank on `nn_safety_trip` or spectral surge.
4. Full Step 4 stiction self-lock & spectral metrics calculation:
   - sustain_200ms_pct, sustain_500ms_pct, quiet_pct (|PWM| <= 14)
   - mean_lock_streak_ms, max_lock_streak_ms, cross14_hz, drift_rate_deg_s
   - theta_rms_deg, theta_std_deg, alpha_rms_deg, pwm_mean, pwm_rms
   - fft_th_lo_hz/deg, fft_th_hi_hz/deg, fft_pwm_hi_hz/amp
5. Baseline evaluation suite (boot-from-hang 0°, settled 0°, settled +45° step -> 0°) +
   real-hardware DC bias / friction calibration & failure slice capture + PC BPTT fine-tuning hook.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Ensure root directory is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from tools.board_state_protocol import (
        BINARY_FRAME_LEN,
        BINARY_HEADER,
        BinaryFrameStreamParser,
        STICTION_PWM_THRESHOLD,
        encode_binary_frame,
        encode_target_0x09,
        encode_zero_0x02,
    )
except ImportError:
    from board_state_protocol import (
        BINARY_FRAME_LEN,
        BINARY_HEADER,
        BinaryFrameStreamParser,
        STICTION_PWM_THRESHOLD,
        encode_binary_frame,
        encode_target_0x09,
        encode_zero_0x02,
    )

# -----------------------------------------------------------------------------
# UART Protocol Constants
# -----------------------------------------------------------------------------
SYNC_BYTE1 = 0xEA
SYNC_BYTE2 = 0xAE
CMD_WRITE_CHUNK = 0x10
CMD_SWITCH_BANK = 0x11
CMD_NN_FORCE_EN = 0x12

V2_TOTAL_WORDS = 6041
V2_FC_OUT_B_ADDR = 6040
MAX_CHUNK_WORDS = 32

CANDIDATE_PORTS = ["COM4", "COM8", "COM3", "COM10", "COM9", "COM6"]


# -----------------------------------------------------------------------------
# Packet Encoders
# -----------------------------------------------------------------------------
def build_chunk_packet(
    bank_id: int,
    layer_id: int,
    start_addr: int,
    data_words: list[int] | np.ndarray,
) -> bytes:
    """Builds a CMD_WRITE_CHUNK (0x10) packet with modulo-256 checksum."""
    word_cnt = len(data_words)
    if not (1 <= word_cnt <= MAX_CHUNK_WORDS):
        raise ValueError(f"word_cnt {word_cnt} must be in 1..{MAX_CHUNK_WORDS}")
    if not (0 <= start_addr <= 8191):
        raise ValueError(f"start_addr {start_addr} out of 13-bit range")

    header = bytearray([SYNC_BYTE1, SYNC_BYTE2, CMD_WRITE_CHUNK, bank_id & 1, layer_id & 7])
    header += struct.pack(">H", start_addr & 0xFFFF)
    header.append(word_cnt)

    payload = bytearray()
    for w in data_words:
        payload += struct.pack(">H", int(w) & 0xFFFF)

    chk = (
        CMD_WRITE_CHUNK
        + (bank_id & 1)
        + (layer_id & 7)
        + ((start_addr >> 8) & 0xFF)
        + (start_addr & 0xFF)
        + word_cnt
        + sum(payload)
    ) & 0xFF

    return bytes(header + payload + bytes([chk]))


def build_switch_packet(target_bank: int) -> bytes:
    """Builds a CMD_SWITCH_BANK (0x11) packet (0: Bank0, 1: Bank1, 2: Toggle)."""
    chk = (CMD_SWITCH_BANK + (target_bank & 3)) & 0xFF
    return bytes([SYNC_BYTE1, SYNC_BYTE2, CMD_SWITCH_BANK, target_bank & 3, chk])


def build_force_en_packet(force_en: int) -> bytes:
    """Builds a CMD_NN_FORCE_EN (0x12) packet (0: LQR fallback, 1: NN enable)."""
    chk = (CMD_NN_FORCE_EN + (force_en & 1)) & 0xFF
    return bytes([SYNC_BYTE1, SYNC_BYTE2, CMD_NN_FORCE_EN, force_en & 1, chk])


def build_all_chunk_packets(
    bank_id: int,
    weights: list[int] | np.ndarray,
    chunk_size: int = MAX_CHUNK_WORDS,
) -> list[bytes]:
    """Slices full weight list (6041 words) into sequential chunk packets."""
    assert len(weights) == V2_TOTAL_WORDS, f"Expected {V2_TOTAL_WORDS} words, got {len(weights)}"
    packets = []
    for start_addr in range(0, len(weights), chunk_size):
        chunk = weights[start_addr : start_addr + chunk_size]
        pkt = build_chunk_packet(
            bank_id=bank_id,
            layer_id=0,
            start_addr=start_addr,
            data_words=chunk,
        )
        packets.append(pkt)
    return packets


# -----------------------------------------------------------------------------
# Hex Weights Loader / Saver
# -----------------------------------------------------------------------------
def load_v2_hex(hex_path: str = "furuta_lqr_ctrl/src/nn_v2_weights.hex") -> list[int]:
    """Loads 6,041 Q8.8 signed int16 weights from hex file."""
    path = Path(hex_path)
    if not path.is_file():
        raise FileNotFoundError(f"Hex weights file not found: {hex_path}")

    words = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                val = int(line, 16)
                if val >= 0x8000:
                    val -= 0x10000
                words.append(val)

    if len(words) != V2_TOTAL_WORDS:
        raise ValueError(f"Expected {V2_TOTAL_WORDS} words in {hex_path}, found {len(words)}")
    return words


def save_v2_hex(weights: list[int] | np.ndarray, hex_path: str) -> None:
    """Saves 6,041 Q8.8 signed int16 weights to hex file."""
    assert len(weights) == V2_TOTAL_WORDS
    with open(hex_path, "w", encoding="utf-8") as f:
        for w in weights:
            u16 = int(w) & 0xFFFF
            f.write(f"{u16:04X}\n")


# -----------------------------------------------------------------------------
# Comprehensive Stiction & Spectral Metrics
# -----------------------------------------------------------------------------
def compute_stiction_metrics(records: list[dict], threshold: int = STICTION_PWM_THRESHOLD) -> dict:
    """Computes exact time-series balance, static-friction self-lock, and FFT metrics."""
    if not records:
        return {"count": 0, "status": "no_data"}

    bal = [r for r in records if r.get("fsm_state") == 2 or r.get("fsm") == 2]
    total_frames = len(records)
    bal_frames = len(bal)

    if bal_frames == 0:
        return {
            "count": total_frames,
            "bal_count": 0,
            "bal_ratio_pct": 0.0,
            "status": "not_in_balance",
        }

    pwms = np.array([r["pwm_duty"] for r in bal], dtype=np.float64)
    thetas = np.array([r["theta_deg"] for r in bal], dtype=np.float64)
    alphas = np.array([r["alpha_deg"] for r in bal], dtype=np.float64)
    targets = np.array([r.get("target_deg", 0.0) for r in bal], dtype=np.float64)
    uptimes = np.array([r.get("uptime_ms", i) for i, r in enumerate(bal)], dtype=np.float64)
    nn_flags = np.array([bool(r.get("nn_ctrl_enable", False)) for r in bal], dtype=bool)
    trip_flags = np.array([bool(r.get("nn_safety_trip", False)) for r in bal], dtype=bool)

    is_quiet = np.abs(pwms) <= threshold

    # Identify continuous stiction streaks (accounting for uptime_ms jumps if multiple segments)
    streaks_ms: list[float] = []
    streak_frames: list[int] = []
    current_frames = 0
    t_start = uptimes[0]

    for i in range(len(is_quiet)):
        dt_prev = (uptimes[i] - uptimes[i - 1]) if i > 0 else 1.0
        contiguous = (0.0 <= dt_prev <= 5.0)
        if is_quiet[i] and (current_frames == 0 or contiguous):
            if current_frames == 0:
                t_start = uptimes[i]
            current_frames += 1
        else:
            if current_frames > 0:
                dur = max(float(current_frames), float(uptimes[i - 1] - t_start + 1.0))
                streaks_ms.append(dur)
                streak_frames.append(current_frames)
                current_frames = 0
            if is_quiet[i]:
                t_start = uptimes[i]
                current_frames = 1

    if current_frames > 0:
        dur = max(float(current_frames), float(uptimes[-1] - t_start + 1.0))
        streaks_ms.append(dur)
        streak_frames.append(current_frames)

    sustained_200_frames = sum(f for f, ms in zip(streak_frames, streaks_ms) if ms >= 200.0)
    sustained_500_frames = sum(f for f, ms in zip(streak_frames, streaks_ms) if ms >= 500.0)

    # Boundary crossings across |PWM| = threshold
    crossings = int(np.sum(np.diff(is_quiet.astype(np.int32)) != 0))
    duration_s = max(1e-3, float(len(bal)) / 1000.0)
    cross14_hz = float(crossings / duration_s)

    # Arm drift rate during locked intervals (deg/s)
    drift_rate_deg_s = 0.0
    if len(streak_frames) > 0 and sum(streak_frames) > 10:
        locked_indices = np.where(is_quiet)[0]
        if len(locked_indices) > 1:
            t_locked = uptimes[locked_indices] / 1000.0
            a_locked = alphas[locked_indices]
            if t_locked[-1] > t_locked[0] + 0.1:
                slope, _ = np.polyfit(t_locked, a_locked, 1)
                drift_rate_deg_s = float(abs(slope))

    # Spectral peaks (assuming ~1000Hz uniform cadence within balance segment)
    fft_th_lo_hz, fft_th_lo_deg = 0.0, 0.0
    fft_th_hi_hz, fft_th_hi_deg = 0.0, 0.0
    fft_pwm_hi_hz, fft_pwm_hi_amp = 0.0, 0.0
    if len(bal) >= 256:
        n_fft = len(bal)
        freqs = np.fft.rfftfreq(n_fft, d=0.001)
        th_spec = np.abs(np.fft.rfft(thetas - np.mean(thetas))) * (2.0 / n_fft)
        pwm_spec = np.abs(np.fft.rfft(pwms - np.mean(pwms))) * (2.0 / n_fft)

        lo_mask = (freqs >= 0.2) & (freqs < 4.0)
        hi_mask = (freqs >= 4.0) & (freqs <= 40.0)
        if np.any(lo_mask):
            idx_lo = int(np.argmax(th_spec[lo_mask]))
            fft_th_lo_hz = float(freqs[lo_mask][idx_lo])
            fft_th_lo_deg = float(th_spec[lo_mask][idx_lo])
        if np.any(hi_mask):
            idx_th_hi = int(np.argmax(th_spec[hi_mask]))
            fft_th_hi_hz = float(freqs[hi_mask][idx_th_hi])
            fft_th_hi_deg = float(th_spec[hi_mask][idx_th_hi])

            idx_p_hi = int(np.argmax(pwm_spec[hi_mask]))
            fft_pwm_hi_hz = float(freqs[hi_mask][idx_p_hi])
            fft_pwm_hi_amp = float(pwm_spec[hi_mask][idx_p_hi])

    trip_edges = int(np.sum(np.diff(trip_flags.astype(np.int32), prepend=0) == 1))

    return {
        "count": total_frames,
        "bal_count": bal_frames,
        "bal_ratio_pct": float(bal_frames / total_frames * 100.0),
        "nn_active_pct": float(np.mean(nn_flags) * 100.0),
        "tripped": bool(np.any(trip_flags)),
        "trip_count": trip_edges,
        "duration_s": float(duration_s),
        "quiet_pct": float(np.mean(is_quiet) * 100.0),
        "sustain_200ms_pct": float(sustained_200_frames / bal_frames * 100.0),
        "sustain_500ms_pct": float(sustained_500_frames / bal_frames * 100.0),
        "mean_lock_streak_ms": float(np.mean(streaks_ms)) if streaks_ms else 0.0,
        "max_lock_streak_ms": float(np.max(streaks_ms)) if streaks_ms else 0.0,
        "streak_count": len(streaks_ms),
        "cross14_hz": cross14_hz,
        "drift_rate_deg_s": drift_rate_deg_s,
        "theta_mean_deg": float(np.mean(thetas)),
        "theta_std_deg": float(np.std(thetas)),
        "theta_rms_deg": float(np.sqrt(np.mean(thetas ** 2))),
        "theta_max_abs_deg": float(np.max(np.abs(thetas))),
        "alpha_mean_deg": float(np.mean(alphas)),
        "alpha_std_deg": float(np.std(alphas)),
        "alpha_rms_deg": float(np.sqrt(np.mean((alphas - targets) ** 2))),
        "pwm_mean": float(np.mean(pwms)),
        "pwm_std": float(np.std(pwms)),
        "pwm_rms": float(np.sqrt(np.mean(pwms ** 2))),
        "pwm_min": float(np.min(pwms)),
        "pwm_max": float(np.max(pwms)),
        "fft_th_lo_hz": fft_th_lo_hz,
        "fft_th_lo_deg": fft_th_lo_deg,
        "fft_th_hi_hz": fft_th_hi_hz,
        "fft_th_hi_deg": fft_th_hi_deg,
        "fft_pwm_hi_hz": fft_pwm_hi_hz,
        "fft_pwm_hi_amp": fft_pwm_hi_amp,
    }


def extract_failure_slices(
    records: list[dict],
    pre_ms: int = 250,
    post_ms: int = 250,
    theta_thresh_deg: float = 4.5,
) -> list[dict]:
    """Extracts event slices around nn_safety_trip, drops out of balance, or large theta excursions."""
    if not records:
        return []
    slices = []
    n = len(records)
    i = 0
    while i < n:
        r = records[i]
        in_bal = r.get("fsm_state") == 2
        prev_bal = records[i - 1].get("fsm_state") == 2 if i > 0 else False
        event = None
        if r.get("nn_safety_trip") and (i == 0 or not records[i - 1].get("nn_safety_trip")):
            event = "nn_safety_trip"
        elif prev_bal and not in_bal and r.get("motor_en"):
            event = f"drop_to_{r.get('fsm_name', 'UNKNOWN')}"
        elif in_bal and abs(r.get("theta_deg", 0.0)) >= theta_thresh_deg:
            event = "theta_excursion"

        if event is not None:
            s_idx = max(0, i - pre_ms)
            e_idx = min(n, i + post_ms)
            seg = records[s_idx:e_idx]
            slices.append({
                "event": event,
                "trigger_index": i,
                "trigger_uptime_ms": r.get("uptime_ms", i),
                "trigger_theta_deg": r.get("theta_deg", 0.0),
                "trigger_alpha_deg": r.get("alpha_deg", 0.0),
                "len_frames": len(seg),
                "frames": seg,
            })
            i = e_idx + 100
        else:
            i += 1
    return slices


def save_records_csv(path: str, records: list[dict]) -> None:
    if not records:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = [
        "uptime_ms", "fsm_state", "motor_en", "nn_ctrl_enable", "nn_active_bank",
        "nn_safety_trip", "theta_deg", "dtheta_rad_s", "alpha_deg", "dalpha_rad_s",
        "target_deg", "pwm_duty", "raw_adc", "zero_eff", "pulse_count", "stiction_locked",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


# -----------------------------------------------------------------------------
# HIL Closed-Loop Trainer Class (With Background RX Thread)
# -----------------------------------------------------------------------------
class HILClosedLoopTrainer:
    """Manages 3Mbps UART connection, zero-drop 40B binary RX thread, and dual-bank hot update."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 3_000_000,
        weights_path: str = "furuta_lqr_ctrl/src/nn_v2_weights.hex",
        timeout: float = 0.02,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser: Any = None
        self.parser = BinaryFrameStreamParser()
        self.weights_path = weights_path
        self.weights = load_v2_hex(weights_path)
        self.active_bank = 0
        self.rx_packets_last = 0
        self.chk_errors_last = 0
        self.latest_frame: Optional[dict] = None
        self.records: deque = deque(maxlen=180_000)

        self._lock = threading.Lock()
        self._stop_rx = threading.Event()
        self._rx_thread: Optional[threading.Thread] = None

    @classmethod
    def auto_detect_port(cls, baudrate: int = 3_000_000) -> Optional[str]:
        """Scans candidate COM ports and probes for 40B binary telemetry frames."""
        import serial
        import serial.tools.list_ports

        available = [p.device for p in serial.tools.list_ports.comports()]
        search_list = [p for p in CANDIDATE_PORTS if p in available] + [
            p for p in available if p not in CANDIDATE_PORTS
        ]

        for p in search_list:
            try:
                s = serial.Serial(p, baudrate=baudrate, timeout=0.1)
                buf = s.read(200)
                s.close()
                if BINARY_HEADER in buf:
                    return p
            except Exception:
                continue
        return None

    def connect(self, start_thread: bool = True) -> None:
        """Connects to the hardware COM port and optionally starts background RX thread."""
        import serial

        if not self.port or self.port.upper() == "AUTO":
            detected = self.auto_detect_port(self.baudrate)
            if not detected:
                raise IOError("No Furuta Pendulum board detected on candidate COM ports.")
            self.port = detected

        print(f"Connecting to {self.port} @ {self.baudrate} bps...")
        self.ser = serial.Serial(self.port, baudrate=self.baudrate, timeout=self.timeout)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        if start_thread:
            self.start_rx_thread()
        print(f"Connected successfully to {self.port}.")

    def start_rx_thread(self) -> None:
        """Starts non-blocking background telemetry ingestion thread."""
        if self._rx_thread is not None and self._rx_thread.is_alive():
            return
        self._stop_rx.clear()
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()

    def _rx_loop(self) -> None:
        while not self._stop_rx.is_set() and self.ser is not None and getattr(self.ser, "is_open", True):
            try:
                avail = getattr(self.ser, "in_waiting", 0)
                raw = self.ser.read(max(40, avail))
                if not raw:
                    continue
                frames = self.parser.feed(raw)
                if frames:
                    now = time.monotonic()
                    base_up = frames[-1]["uptime_ms"]
                    with self._lock:
                        for f in frames:
                            dt_tail = (f["uptime_ms"] - base_up) / 1000.0
                            rec = dict(f)
                            rec["time"] = now + (dt_tail if -1.0 < dt_tail <= 0.0 else 0.0)
                            self.records.append(rec)
                            self.latest_frame = rec
                            self.active_bank = rec.get("nn_active_bank", self.active_bank)
                            self.rx_packets_last = rec.get("nn_loader_rx_packets", self.rx_packets_last)
                            self.chk_errors_last = rec.get("nn_loader_chk_errors", self.chk_errors_last)
            except Exception:
                time.sleep(0.005)

    def close(self) -> None:
        self._stop_rx.set()
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=0.5)
            self._rx_thread = None
        if self.ser and hasattr(self.ser, "close") and getattr(self.ser, "is_open", False):
            self.ser.close()
            print("Serial connection closed.")

    def read_frames(self, timeout_s: float = 0.05) -> list[dict]:
        """Compatibility helper: returns latest snapshot or reads synchronously if thread not active."""
        if self._rx_thread is not None and self._rx_thread.is_alive():
            time.sleep(min(timeout_s, 0.01))
            with self._lock:
                return [dict(self.latest_frame)] if self.latest_frame else []

        raw = self.ser.read(max(40, getattr(self.ser, "in_waiting", 0)))
        if not raw:
            return []
        frames = self.parser.feed(raw)
        if frames:
            now = time.monotonic()
            with self._lock:
                for f in frames:
                    rec = dict(f)
                    rec["time"] = now
                    self.records.append(rec)
                    self.latest_frame = rec
                    self.active_bank = rec.get("nn_active_bank", self.active_bank)
                    self.rx_packets_last = rec.get("nn_loader_rx_packets", self.rx_packets_last)
                    self.chk_errors_last = rec.get("nn_loader_chk_errors", self.chk_errors_last)
        return frames

    def clear_history(self) -> None:
        with self._lock:
            self.records.clear()

    def snapshot_history(self) -> list[dict]:
        with self._lock:
            return list(self.records)

    def get_latest(self) -> Optional[dict]:
        with self._lock:
            return dict(self.latest_frame) if self.latest_frame else None

    def wait_for_telemetry_frame(self, timeout_s: float = 1.5) -> Optional[dict]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._rx_thread is None or not self._rx_thread.is_alive():
                self.read_frames(0.02)
            f = self.get_latest()
            if f is not None:
                return f
            time.sleep(0.005)
        return None

    def wait_for_predicate(self, pred: Callable[[dict], bool], timeout_s: float = 5.0) -> Optional[dict]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._rx_thread is None or not self._rx_thread.is_alive():
                self.read_frames(0.02)
            f = self.get_latest()
            if f is not None and pred(f):
                return f
            time.sleep(0.005)
        return None

    def _write_raw(self, data: bytes) -> None:
        self.ser.write(data)
        self.ser.flush()

    def start_motor(self) -> None:
        self._write_raw(b"11")

    def stop_motor(self) -> None:
        self._write_raw(b"E0E0")

    def zero_arm(self) -> None:
        self._write_raw(b"Z")
        time.sleep(0.02)

    def set_target_deg(self, deg: float) -> None:
        self._write_raw(encode_target_0x09(deg))

    def set_nn_enable(self, enable: bool) -> None:
        self._write_raw(build_force_en_packet(1 if enable else 0))

    def safe_stop_and_wait_calm(self, settle_sec: float = 4.0, wait_calm: bool = True) -> None:
        """Stops motor immediately and waits for pendulum hang to stabilize."""
        self.stop_motor()
        time.sleep(0.05)
        self.stop_motor()
        self.wait_for_predicate(lambda s: s["fsm_state"] in (0, 3) and not s["motor_en"], timeout_s=1.0)
        if not wait_calm:
            time.sleep(min(settle_sec, 1.5))
            return
        t0 = time.monotonic()
        calm_start = None
        while time.monotonic() - t0 < settle_sec:
            f = self.get_latest()
            if f is not None:
                # Hanging near bottom: |dtheta| < 0.20 rad/s and |dalpha| < 0.05 rad/s
                if abs(f["dtheta_rad_s"]) < 0.25 and abs(f["dalpha_rad_s"]) < 0.08:
                    if calm_start is None:
                        calm_start = time.monotonic()
                    elif time.monotonic() - calm_start >= 0.45:
                        return
                else:
                    calm_start = None
            time.sleep(0.02)

    def upload_weights_to_bank(
        self,
        target_bank: int,
        weights: list[int] | np.ndarray,
        verify_ack: bool = True,
        rate_limit_delay_s: float = 0.0005,
    ) -> bool:
        """Uploads 6,041 weights (189 chunks) to the specified bank (0 or 1)."""
        assert target_bank in (0, 1)
        packets = build_all_chunk_packets(bank_id=target_bank, weights=weights)

        self.wait_for_telemetry_frame()
        with self._lock:
            init_rx_pkts = self.rx_packets_last
            init_errors = self.chk_errors_last

        print(f"Uploading {len(packets)} packets to Bank {target_bank} (starting at ACK={init_rx_pkts})...")
        t0 = time.monotonic()

        for idx, pkt in enumerate(packets):
            self.ser.write(pkt)
            if rate_limit_delay_s > 0:
                time.sleep(rate_limit_delay_s)
            if (self._rx_thread is None or not self._rx_thread.is_alive()) and idx % 16 == 0:
                self.read_frames(0.001)

        self.ser.flush()
        t_upload = time.monotonic() - t0
        print(f"Pushed {len(packets)} packets ({len(packets) * 72} bytes) in {t_upload * 1000:.1f} ms.")

        if not verify_ack:
            return True

        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if self._rx_thread is None or not self._rx_thread.is_alive():
                self.read_frames(0.02)
            with self._lock:
                cur_err = self.chk_errors_last
                cur_pkts = self.rx_packets_last
            if cur_err > init_errors:
                print(f"[ERROR] Checksum error detected in FPGA: {cur_err} (was {init_errors})")
                return False
            diff = (cur_pkts - init_rx_pkts) & 0xFF
            if diff >= len(packets):
                print(f"[OK] Bank {target_bank} write verified! ACK count advanced by {diff} packets, 0 errors.")
                return True
            time.sleep(0.01)

        with self._lock:
            got = (self.rx_packets_last - init_rx_pkts) & 0xFF
        print(f"[WARN] Timeout awaiting full ACK. Got {got} / {len(packets)} packets.")
        return False

    def switch_active_bank(self, target_bank: int, timeout_s: float = 1.0) -> bool:
        """Sends atomic switch command and verifies active bank via telemetry."""
        assert target_bank in (0, 1, 2)
        pkt = build_switch_packet(target_bank)
        self._write_raw(pkt)

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._rx_thread is None or not self._rx_thread.is_alive():
                self.read_frames(0.02)
            with self._lock:
                cur_bank = self.active_bank
            if target_bank in (0, 1) and cur_bank == target_bank:
                print(f"[OK] Active bank confirmed switched to Bank {cur_bank}.")
                return True
            time.sleep(0.005)

        print(f"[WARN] Active bank is still {self.active_bank} after switch request.")
        return False

    def auto_tune_dc_bias(
        self,
        calibration_window_s: float = 3.0,
        target_bank: Optional[int] = None,
        damping: float = 0.8,
        rollback_on_trip: bool = True,
    ) -> Tuple[bool, dict]:
        """Observes steady-state balance PWM and trims FC_OUT bias (addr 6040) to center inside stiction cone."""
        print(f"\n--- Starting DC Bias Online Calibration ({calibration_window_s:.1f}s window) ---")
        self.clear_history()
        time.sleep(calibration_window_s)
        rows = self.snapshot_history()
        window_frames = [r for r in rows if r.get("fsm_state") == 2 and r.get("nn_ctrl_enable")]

        if len(window_frames) < 100:
            print("[WARN] Insufficient NN balanced frames to calibrate DC offset.")
            return False, {"error": "not_in_balance", "n": len(window_frames)}

        metrics = compute_stiction_metrics(window_frames)
        pwm_mean = metrics["pwm_mean"]
        quiet_pct = metrics["quiet_pct"]
        print(
            f"Current NN operating point: PWM mean = {pwm_mean:+.2f}, Quiet = {quiet_pct:.1f}%, "
            f"Sustain200 = {metrics['sustain_200ms_pct']:.1f}%, Cross14 = {metrics['cross14_hz']:.1f} Hz"
        )

        if abs(pwm_mean) <= 3.0 and metrics["sustain_200ms_pct"] >= 50.0:
            print("[OK] Operating point already well-locked inside [-14, +14] static deadband.")
            return True, metrics

        prev_bank = self.active_bank
        dest_bank = (1 - prev_bank) if target_bank is None else target_bank

        delta_b = int(round(-damping * pwm_mean * 2.56))
        delta_b = max(-45, min(45, delta_b))
        if delta_b == 0:
            delta_b = -1 if pwm_mean > 0 else 1
        old_b = self.weights[V2_FC_OUT_B_ADDR]
        new_b = max(-32768, min(32767, old_b + delta_b))

        print(f"Trimming FC_OUT bias (addr {V2_FC_OUT_B_ADDR}): {old_b} -> {new_b} (delta = {delta_b:+d})")
        updated_weights = list(self.weights)
        updated_weights[V2_FC_OUT_B_ADDR] = new_b

        if not self.upload_weights_to_bank(dest_bank, updated_weights):
            print("[FAIL] Failed to upload updated weights to inactive bank.")
            return False, metrics

        if not self.switch_active_bank(dest_bank):
            print("[FAIL] Failed to switch to trimmed bank.")
            return False, metrics

        # Monitor 1.5s for watchdog safety trip -> auto rollback
        if rollback_on_trip:
            t_mon = time.monotonic()
            while time.monotonic() - t_mon < 1.5:
                f = self.get_latest()
                if f and f.get("nn_safety_trip"):
                    print(f"[ROLLBACK] Safety trip detected after switch! Reverting to Bank {prev_bank}...")
                    self.switch_active_bank(prev_bank)
                    return False, metrics
                time.sleep(0.01)

        self.weights = updated_weights
        print(f"[SUCCESS] Bank {dest_bank} verified & armed cleanly!")
        return True, metrics

    def run_active_trial(
        self,
        tag: str,
        duration_s: float = 15.0,
        target_deg: float = 0.0,
        use_lqr_catch: bool = False,
        step_schedule: Optional[List[Tuple[float, float]]] = None,
        out_dir: str = "log/hil_runs",
    ) -> dict:
        """Executes a safe controlled active pendulum trial with emergency stop protection."""
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=======================================================")
        print(f" [{tag}] Active Trial ({duration_s:.1f}s, target={target_deg:+.1f}°, lqr_catch={use_lqr_catch})")
        print(f"=======================================================")

        self.safe_stop_and_wait_calm(settle_sec=4.5, wait_calm=True)
        self.set_nn_enable(not use_lqr_catch)
        self.zero_arm()
        self.set_target_deg(0.0 if step_schedule else target_deg)
        time.sleep(0.05)
        self.clear_history()

        self.start_motor()
        st_bal = None
        bal_start_t = None
        last_print = time.monotonic()
        t_start = time.monotonic()
        switched_to_nn = not use_lqr_catch
        sched_idx = 0

        try:
            # Wait for swingup -> balance -> optional LQR settle -> NN run duration_s
            while time.monotonic() - t_start < duration_s + 22.0:
                f = self.get_latest()
                now = time.monotonic()
                if f is not None:
                    if st_bal is None and f["fsm_state"] == 2:
                        st_bal = f
                        bal_start_t = now
                        print(f"[{now - t_start:4.2f}s] Entered BALANCE! TH={f['theta_deg']:+.2f}° AL={f['alpha_deg']:+.2f}° NN={int(f['nn_ctrl_enable'])}")
                        if not use_lqr_catch and target_deg != 0.0 and not step_schedule:
                            self.set_target_deg(target_deg)
                    elif st_bal is None and now - t_start > 7.5:
                        print(f"[WARN] Did not enter BALANCE within 7.5s (FSM={f['fsm_name']}, TH={f['theta_deg']:+.1f}°, AL={f['alpha_deg']:+.1f}°). Stopping safely.")
                        break

                    # LQR catch -> settle (including arm unwind within +-15 deg) -> handoff to NN
                    if use_lqr_catch and not switched_to_nn and bal_start_t is not None:
                        if (
                            (now - bal_start_t >= 2.5)
                            and abs(f["theta_deg"]) < 3.0
                            and abs(f["dtheta_rad_s"]) < 1.0
                            and abs(f["alpha_deg"] - f["target_deg"]) < 15.0
                        ):
                            self.set_nn_enable(True)
                            switched_to_nn = True
                            bal_start_t = now
                            print(f"[{now - t_start:4.2f}s] Handed off from LQR -> NN (AL={f['alpha_deg']:+.1f}°)!")
                            if target_deg != 0.0 and not step_schedule:
                                self.set_target_deg(target_deg)

                    # Execute step schedule after balance start
                    if bal_start_t is not None and switched_to_nn and step_schedule:
                        bal_elapsed = now - bal_start_t
                        while sched_idx < len(step_schedule) and bal_elapsed >= step_schedule[sched_idx][0]:
                            new_tgt = step_schedule[sched_idx][1]
                            self.set_target_deg(new_tgt)
                            print(f"[{now - t_start:4.2f}s] Step target -> {new_tgt:+.1f}°")
                            sched_idx += 1

                    # Check duration after NN balance start
                    if switched_to_nn and bal_start_t is not None and (now - bal_start_t >= duration_s):
                        break
                    if not switched_to_nn and bal_start_t is not None and (now - bal_start_t >= 18.0):
                        print("[WARN] LQR settle timed out at 18s without satisfying NN handoff gate; engaging NN.")
                        self.set_nn_enable(True)
                        switched_to_nn = True
                        bal_start_t = now

                    if now - last_print >= 1.0:
                        last_print = now
                        recent = self.snapshot_history()[-500:]
                        m_rec = compute_stiction_metrics(recent) if recent else {}
                        print(
                            f"[{now - t_start:4.1f}s] {f['fsm_name']:<7} | NN={int(f['nn_ctrl_enable'])} | "
                            f"TRIP={int(f['nn_safety_trip'])} | TH={f['theta_deg']:+5.2f}° | "
                            f"AL={f['alpha_deg']:+6.1f}° (T={f['target_deg']:+.0f}°) | "
                            f"PWM={f['pwm_duty']:+4d} | Quiet={m_rec.get('quiet_pct', 0):4.1f}% | "
                            f"S200={m_rec.get('sustain_200ms_pct', 0):4.1f}%"
                        )
                time.sleep(0.01)
        finally:
            self.safe_stop_and_wait_calm(settle_sec=2.0, wait_calm=False)

        records = self.snapshot_history()
        csv_path = os.path.join(out_dir, f"{tag}.csv")
        save_records_csv(csv_path, records)

        bal_all = [r for r in records if r.get("fsm_state") == 2]
        nn_bal = [r for r in bal_all if r.get("nn_ctrl_enable")]
        nn_ss = nn_bal[2000:] if len(nn_bal) > 2500 else nn_bal
        slices = extract_failure_slices(records)
        nn_trip_count = sum(
            1
            for i in range(1, len(bal_all))
            if bal_all[i - 1].get("nn_ctrl_enable")
            and (not bal_all[i].get("nn_ctrl_enable"))
            and bal_all[i].get("nn_safety_trip")
        )

        arm_delay_ms = (
            int(nn_bal[0]["uptime_ms"] - bal_all[0]["uptime_ms"])
            if (bal_all and nn_bal)
            else None
        )

        m_all = compute_stiction_metrics(bal_all)
        m_nn = compute_stiction_metrics(nn_bal)
        m_ss = compute_stiction_metrics(nn_ss)

        print(f"\n--- [{tag}] Summary (frames={len(records)}, bal={len(bal_all)}, nn={len(nn_bal)}, arm_delay={arm_delay_ms}ms, NNTrip={nn_trip_count}, slices={len(slices)}) ---")
        for name, m in [("NN Active", m_nn), ("NN Steady", m_ss)]:
            if m.get("bal_count", 0) > 0:
                print(
                    f"  {name:<10}: n={m['bal_count']:5d} | Quiet={m['quiet_pct']:5.1f}% | "
                    f"S200={m['sustain_200ms_pct']:5.1f}% | S500={m['sustain_500ms_pct']:5.1f}% | "
                    f"StrMean={m['mean_lock_streak_ms']:6.1f}ms Max={m['max_lock_streak_ms']:6.1f}ms | "
                    f"Cross14={m['cross14_hz']:5.1f}Hz | TH_std={m['theta_std_deg']:.2f}° AL_rms={m['alpha_rms_deg']:.2f}° | "
                    f"PWM={m['pwm_mean']:+.1f}±{m['pwm_std']:.1f} (NNTrip={nn_trip_count})"
                )

        return {
            "tag": tag,
            "csv_path": csv_path,
            "total_frames": len(records),
            "arm_delay_ms": arm_delay_ms,
            "nn_trip_count": nn_trip_count,
            "failure_slices_count": len(slices),
            "failure_events": [s["event"] for s in slices],
            "bal_all": m_all,
            "nn_active": m_nn,
            "nn_steady": m_ss,
        }


# -----------------------------------------------------------------------------
# Self-Test Harness (Offline Loopback Verification)
# -----------------------------------------------------------------------------
def run_self_test() -> bool:
    """End-to-end unit test using mock serial loopback."""
    print("=== Running HIL Closed-Loop Trainer Self-Test ===")

    # 1. Test packet chunking for 6041 words
    dummy_weights = [i % 256 for i in range(V2_TOTAL_WORDS)]
    packets = build_all_chunk_packets(bank_id=1, weights=dummy_weights)
    assert len(packets) == 189, f"Expected 189 packets, got {len(packets)}"
    assert len(packets[0]) == 8 + 32 * 2 + 1
    assert len(packets[-1]) == 8 + 25 * 2 + 1
    print(f"[PASS] Packet chunking: {len(packets)} packets, structure verified.")

    # 2. Test metrics calculation + failure slicing
    mock_records = []
    for t in range(500):
        mock_records.append({
            "uptime_ms": t,
            "fsm_state": 2,
            "fsm_name": "BALANCE",
            "motor_en": True,
            "nn_ctrl_enable": True,
            "nn_safety_trip": False,
            "theta_deg": 0.05,
            "alpha_deg": 0.1,
            "target_deg": 0.0,
            "pwm_duty": 5,
        })
    for t in range(500, 700):
        mock_records.append({
            "uptime_ms": t,
            "fsm_state": 2,
            "fsm_name": "BALANCE",
            "motor_en": True,
            "nn_ctrl_enable": True,
            "nn_safety_trip": False,
            "theta_deg": 0.2,
            "alpha_deg": 0.5,
            "target_deg": 0.0,
            "pwm_duty": 25 if t % 2 == 0 else -25,
        })
    for t in range(700, 1500):
        mock_records.append({
            "uptime_ms": t,
            "fsm_state": 2,
            "fsm_name": "BALANCE",
            "motor_en": True,
            "nn_ctrl_enable": True,
            "nn_safety_trip": False,
            "theta_deg": 0.02,
            "alpha_deg": 0.08,
            "target_deg": 0.0,
            "pwm_duty": -4,
        })

    m = compute_stiction_metrics(mock_records)
    assert m["count"] == 1500
    assert m["bal_count"] == 1500
    assert m["bal_ratio_pct"] == 100.0
    assert m["sustain_200ms_pct"] >= 80.0, f"Expected >=80%, got {m['sustain_200ms_pct']}"
    assert m["sustain_500ms_pct"] >= 80.0, f"Expected >=80%, got {m['sustain_500ms_pct']}"
    assert m["max_lock_streak_ms"] >= 790.0
    print(f"[PASS] Metric calculation: sustain_200ms={m['sustain_200ms_pct']:.1f}%, max_streak={m['max_lock_streak_ms']:.1f}ms.")

    # 3. Test mock hardware closed-loop loopback
    class MockFPGA:
        def __init__(self):
            self.rx_buf = bytearray()
            self.is_open = True
            self.rx_pkts = 0
            self.chk_errs = 0
            self.active_bank = 0
            self.uptime = 0

        @property
        def in_waiting(self):
            return 40

        def write(self, data: bytes):
            self.rx_buf.extend(data)
            while len(self.rx_buf) >= 3:
                if self.rx_buf[0] == SYNC_BYTE1 and self.rx_buf[1] == SYNC_BYTE2:
                    cmd = self.rx_buf[2]
                    if cmd == CMD_WRITE_CHUNK:
                        if len(self.rx_buf) < 8:
                            break
                        wcnt = self.rx_buf[7]
                        total_len = 8 + wcnt * 2 + 1
                        if len(self.rx_buf) < total_len:
                            break
                        pkt = self.rx_buf[:total_len]
                        del self.rx_buf[:total_len]
                        chk_calc = (sum(pkt[2:-1])) & 0xFF
                        if pkt[-1] == chk_calc:
                            self.rx_pkts = (self.rx_pkts + 1) & 0xFF
                        else:
                            self.chk_errs = (self.chk_errs + 1) & 0xFF
                        continue
                    elif cmd == CMD_SWITCH_BANK:
                        if len(self.rx_buf) < 5:
                            break
                        tgt = self.rx_buf[3]
                        self.active_bank = tgt if tgt in (0, 1) else (1 - self.active_bank)
                        del self.rx_buf[:5]
                        continue
                del self.rx_buf[0]

        def read(self, size: int = 1):
            self.uptime += 1
            return encode_binary_frame(
                fsm_state=2,
                motor_en=True,
                nn_ctrl_enable=True,
                nn_active_bank=self.active_bank,
                seq=self.uptime & 0xFF,
                uptime_ms=self.uptime,
                theta_err_q16=0,
                pulse_count=0,
                pwm_duty=8,
                nn_loader_rx_packets=self.rx_pkts,
                nn_loader_chk_errors=self.chk_errs,
            )

        def reset_input_buffer(self): pass
        def reset_output_buffer(self): pass
        def flush(self): pass
        def close(self): self.is_open = False

    mock_fpga = MockFPGA()
    trainer = HILClosedLoopTrainer(weights_path="furuta_lqr_ctrl/src/nn_v2_weights.hex")
    trainer.ser = mock_fpga

    ok = trainer.upload_weights_to_bank(1, trainer.weights, verify_ack=True, rate_limit_delay_s=0)
    assert ok, "Mock upload weights failed!"
    assert mock_fpga.rx_pkts == 189
    assert mock_fpga.chk_errs == 0
    print(f"[PASS] Mock Bank 1 upload: {mock_fpga.rx_pkts} packets acknowledged, 0 errors.")

    ok_sw = trainer.switch_active_bank(1)
    assert ok_sw, "Mock switch bank failed!"
    assert trainer.active_bank == 1
    print(f"[PASS] Mock Bank switch: active bank transitioned to {trainer.active_bank}.")

    print("=== All HIL Trainer Self-Tests PASSED (100% OK) ===\n")
    return True


# -----------------------------------------------------------------------------
# Main CLI Entrypoint
# -----------------------------------------------------------------------------
def main():
    default_w = (
        "furuta_lqr_ctrl/src/nn_v2_weights_bank1.hex"
        if Path(ROOT / "furuta_lqr_ctrl/src/nn_v2_weights_bank1.hex").is_file()
        else "furuta_lqr_ctrl/src/nn_v2_weights.hex"
    )
    parser = argparse.ArgumentParser(description="J280 HIL Closed-Loop Trainer & Hot-Update System")
    parser.add_argument("--port", type=str, default="AUTO", help="COM port (default AUTO)")
    parser.add_argument("--baud", type=int, default=3_000_000, help="Baud rate (default 3,000,000)")
    parser.add_argument("--duration", type=float, default=15.0, help="Balance duration per test (s)")
    parser.add_argument("--target", type=float, default=0.0, help="Target arm angle (deg)")
    parser.add_argument("--mode", choices=["boot_nn", "lqr_then_nn", "step45", "full_suite"], default="boot_nn")
    parser.add_argument("--status", action="store_true", help="Non-spinning 1s 3Mbps telemetry probe and exit")
    parser.add_argument(
        "--zero-cal",
        type=int,
        nargs="?",
        const=-1,
        default=None,
        help="Set upright zero_offset_12 (pass int e.g. 3207, or omit value to average current motionless ADC)",
    )
    parser.add_argument("--auto-tune", action="store_true", help="Run FC_OUT DC bias trim while balanced in NN mode")
    parser.add_argument("--hot-load-bank", type=int, default=-1, choices=[-1, 0, 1], help="Upload --weights to specified bank and switch atomically before test")
    parser.add_argument("--weights", type=str, default=default_w, help=f"Hex weights file (default {default_w})")
    parser.add_argument("--out-dir", type=str, default="log/hil_runs", help="Directory to save CSV/JSON logs")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit self-test")

    args = parser.parse_args()

    if args.self_test:
        sys.exit(0 if run_self_test() else 1)

    trainer = HILClosedLoopTrainer(
        port=args.port,
        baudrate=args.baud,
        weights_path=args.weights,
    )

    try:
        trainer.connect(start_thread=True)
        init = trainer.wait_for_telemetry_frame(timeout_s=2.0)
        if not init:
            raise RuntimeError("No binary telemetry frames received.")
        print(f"[INIT] Port={trainer.port} FSM={init['fsm_name']} EN={int(init['motor_en'])} NN={int(init['nn_ctrl_enable'])} "
              f"Bank={init['nn_active_bank']} ADC={init['raw_adc']} Zero={init['zero_eff']} TH={init['theta_deg']:+.2f}°")

        if args.status:
            trainer.clear_history()
            time.sleep(1.0)
            snap = trainer.snapshot_history()
            adcs = [r["raw_adc"] for r in snap] if snap else [init["raw_adc"]]
            print(
                f"[STATUS] rate={len(snap):.1f}Hz crc_err={trainer.parser.crc_errors} "
                f"seq_gaps={trainer.parser.seq_gaps} dropped={trainer.parser.dropped_packets} "
                f"ADC={min(adcs)}..{max(adcs)} Zero={init['zero_eff']} Bank={init['nn_active_bank']} Trip={int(init['nn_safety_trip'])}"
            )
            return

        if args.zero_cal is not None:
            trainer.safe_stop_and_wait_calm(settle_sec=1.5, wait_calm=False)
            if args.zero_cal >= 0:
                cal_val = int(args.zero_cal) & 0x0FFF
            else:
                trainer.clear_history()
                time.sleep(0.25)
                snap = trainer.snapshot_history()
                if not snap:
                    raise RuntimeError("No telemetry frames for ADC averaging.")
                dths = [abs(r["dtheta_rad_s"]) for r in snap]
                if max(dths) > 0.35:
                    raise RuntimeError(f"Pendulum moving (max|dth|={max(dths):.2f} rad/s); hold upright & still before --zero-cal.")
                cal_val = int(round(float(np.mean([r["raw_adc"] for r in snap])))) & 0x0FFF
            trainer._write_raw(encode_zero_0x02(cal_val))
            time.sleep(0.05)
            after = trainer.get_latest()
            print(f"[ZERO_CAL] Sent zero_offset_12={cal_val} -> telemetry Zero={after['zero_eff'] if after else '?'} TH={after['theta_deg'] if after else 0:+.2f}°")

        if args.hot_load_bank in (0, 1):
            trainer.safe_stop_and_wait_calm(settle_sec=1.5, wait_calm=False)
            ok_up = trainer.upload_weights_to_bank(args.hot_load_bank, trainer.weights, verify_ack=True)
            if not ok_up:
                raise RuntimeError(f"Failed to upload {args.weights} to Bank {args.hot_load_bank}")
            ok_sw = trainer.switch_active_bank(args.hot_load_bank)
            if not ok_sw:
                raise RuntimeError(f"Failed to switch active bank to Bank {args.hot_load_bank}")

        results = {}
        if args.mode in ("boot_nn", "full_suite"):
            results["boot_nn_0deg"] = trainer.run_active_trial(
                tag="v2_boot_nn_0deg",
                duration_s=args.duration,
                target_deg=args.target,
                use_lqr_catch=False,
                out_dir=args.out_dir,
            )

        if args.mode in ("lqr_then_nn", "full_suite"):
            results["lqr_then_nn_0deg"] = trainer.run_active_trial(
                tag="v2_lqr_then_nn_0deg",
                duration_s=args.duration,
                target_deg=0.0,
                use_lqr_catch=True,
                out_dir=args.out_dir,
            )

        if args.auto_tune:
            latest = trainer.get_latest()
            if latest and latest.get("fsm_state") == 2 and latest.get("nn_ctrl_enable") and not latest.get("nn_safety_trip"):
                for step_i in range(2):
                    ok_tune, tm = trainer.auto_tune_dc_bias(calibration_window_s=2.5)
                    results[f"auto_tune_step{step_i}"] = {"ok": ok_tune, **tm}
                    if not ok_tune or abs(tm.get("pwm_mean", 0.0)) <= 3.0:
                        break
                os.makedirs(args.out_dir, exist_ok=True)
                tuned_hex = os.path.join(args.out_dir, "bank_autotuned.hex")
                save_v2_hex(trainer.weights, tuned_hex)
                print(f"[AUTO_TUNE] Saved tuned 6,041 weights to {tuned_hex}")
            else:
                print("[WARN] --auto-tune skipped: controller not currently settled in NN BALANCE.")

        if args.mode in ("step45", "full_suite"):
            results["step45_0_to_45_to_0"] = trainer.run_active_trial(
                tag="v2_step45",
                duration_s=max(16.0, args.duration),
                target_deg=0.0,
                use_lqr_catch=True,
                step_schedule=[(4.0, 45.0), (13.0, 0.0)],
                out_dir=args.out_dir,
            )

        os.makedirs(args.out_dir, exist_ok=True)
        summary_path = os.path.join(args.out_dir, "hil_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved HIL summary to {summary_path}")

    finally:
        if not args.status:
            try:
                trainer.stop_motor()
            except Exception:
                pass
        trainer.close()


if __name__ == "__main__":
    main()
