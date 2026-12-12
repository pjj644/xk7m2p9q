"""Online Real-Time Neural Network Tuner and Hot-Updater for Furuta Pendulum.

Allows non-stop live running on hardware while:
1. Streaming 1000Hz compact 40-byte binary telemetry (0x5A 0xA5 + CRC16) @ 3Mbps.
2. Measuring physical steady-state metrics (arm drift, residual oscillation, static lock %).
3. Hot-updating weights to the inactive Ping-Pong bank over serial with ACK verification.
4. Atomically switching active bank with zero control glitch.
5. Auto-trimming hidden bias to lock motor PWM inside the static friction deadband (|PWM| <= 14).
"""

import sys
import os
import math
import time
import struct
import threading
import argparse
from collections import deque
import numpy as np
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

# Protocol Sync Bytes & Commands
SYNC_BYTE1 = 0xEA
SYNC_BYTE2 = 0xAE
CMD_WRITE_CHUNK = 0x10
CMD_SWITCH_BANK = 0x11
CMD_NN_FORCE_EN = 0x12

LAYER_FC1_W = 0  # 192 words (32 x 6)
LAYER_FC1_B = 1  # 32 words
LAYER_FC2_W = 2  # 1024 words (32 x 32)
LAYER_FC2_B = 3  # 32 words
LAYER_FC3_W = 4  # 32 words (1 x 32)
LAYER_FC3_B = 5  # 1 word

CHUNK_SIZE = 32  # max 32 words (64 bytes) per chunk packet


def build_chunk_packet(bank_id: int, layer_id: int, start_addr: int, data_words: list[int]) -> bytes:
    """Builds a CMD_WRITE_CHUNK packet with checksum."""
    word_cnt = len(data_words)
    assert 1 <= word_cnt <= CHUNK_SIZE
    header = bytearray([SYNC_BYTE1, SYNC_BYTE2, CMD_WRITE_CHUNK, bank_id & 1, layer_id & 7])
    header += struct.pack('>H', start_addr & 0xFFFF)
    header.append(word_cnt)

    payload = bytearray()
    for w in data_words:
        payload += struct.pack('>H', int(w) & 0xFFFF)

    # Checksum: (0x10 + bank_id + layer_id + start_addr_hi + start_addr_lo + word_cnt + sum(data_bytes)) & 0xFF
    chk = (CMD_WRITE_CHUNK + (bank_id & 1) + (layer_id & 7) +
           ((start_addr >> 8) & 0xFF) + (start_addr & 0xFF) + word_cnt + sum(payload)) & 0xFF

    return bytes(header + payload + bytes([chk]))


def build_switch_packet(target_bank: int) -> bytes:
    """Builds a CMD_SWITCH_BANK packet (0: Bank0, 1: Bank1, 2: Toggle)."""
    chk = (CMD_SWITCH_BANK + (target_bank & 3)) & 0xFF
    return bytes([SYNC_BYTE1, SYNC_BYTE2, CMD_SWITCH_BANK, target_bank & 3, chk])


def build_force_en_packet(force_en: int) -> bytes:
    """Builds a CMD_NN_FORCE_EN packet (0: LQR fallback, 1: NN enable)."""
    chk = (CMD_NN_FORCE_EN + (force_en & 1)) & 0xFF
    return bytes([SYNC_BYTE1, SYNC_BYTE2, CMD_NN_FORCE_EN, force_en & 1, chk])


def load_hex_weights(hex_dir: str = "furuta_lqr_ctrl/src") -> dict[str, list[int]]:
    """Loads default weights and biases from the .hex files."""
    files = {
        'fc1_w': f"{hex_dir}/fc1_w.hex",
        'fc1_b': f"{hex_dir}/fc1_b.hex",
        'fc2_w': f"{hex_dir}/fc2_w.hex",
        'fc2_b': f"{hex_dir}/fc2_b.hex",
        'fc3_w': f"{hex_dir}/fc3_w.hex",
        'fc3_b': f"{hex_dir}/fc3_b.hex",
    }
    weights = {}
    for key, path in files.items():
        with open(path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip() and not line.startswith('//')]
            vals = []
            for line in lines:
                v = int(line, 16)
                if v >= 0x8000:
                    v -= 0x10000
                vals.append(v)
            weights[key] = vals
    return weights


class HardwareTelemetryBridge:
    def __init__(self, port: str = "COM8", baudrate: int = 3000000):
        self.port = port
        self.baudrate = int(baudrate)
        self.ser = None
        self.running = False
        self.thread = None

        # Telemetry storage (pure 40-byte binary frames @ up to 1000Hz)
        self.lock = threading.Lock()
        self.tx_lock = threading.Lock()
        self.parser = BinaryFrameStreamParser()
        self.state_history = deque(maxlen=4000)
        self.latest_board_state = None
        self.latest_state = {
            'theta_deg': 0.0,
            'alpha_deg': 0.0,
            'target_deg': 0.0,
            'pulse_cnt': 0,
            'adc': 0,
            'zero_eff': 3196,
            'pwm': 0,
            'fsm': 0,
            'motor_en': 0,
            'soft_limit': 0,
            'calib_done': False,
            'nn_en': False,
            'nn_safety_trip': False,
            'active_bank': 0,
            'flags': 0,
            'seq': 0,
            'uptime_ms': 0,
            'nn_loader_rx_packets': 0,
            'nn_loader_chk_errors': 0,
            'timestamp': time.time(),
        }

    def open(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=0.02)
        self.ser.reset_input_buffer()
        self.parser.reset()
        self.running = True
        self.thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.thread.start()
        print(f"[Bridge] Connected to {self.port} @ {self.baudrate} bps (binary 40B)")

    def close(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.ser and self.ser.is_open:
            self.ser.close()
        print("[Bridge] Serial port closed.")

    def _write_bytes(self, data: bytes):
        with self.tx_lock:
            if self.ser and self.ser.is_open:
                self.ser.write(data)
                self.ser.flush()

    def send_char(self, ch: str):
        self._write_bytes(ch.encode('ascii'))

    def poll_state(self):
        self.send_char('V')

    def start_motor(self):
        self.send_char('1')

    def emergency_stop(self):
        for _ in range(3):
            self._write_bytes(b'E')
            time.sleep(0.01)

    def zero_arm(self):
        self.send_char('Z')

    def set_target_deg(self, target_deg: float):
        self._write_bytes(encode_target_0x09(target_deg))

    def ingest_bytes(self, data: bytes, now: float | None = None) -> int:
        """Feed raw binary telemetry bytes into parser and update state history."""
        if not data:
            return 0
        ts = time.time() if now is None else float(now)
        frames = self.parser.feed(data)
        if not frames:
            return 0

        with self.lock:
            for pkt in frames:
                rec = {
                    'timestamp': ts,
                    'uptime_ms': pkt['uptime_ms'],
                    'seq': pkt['seq'],
                    'theta_deg': pkt['theta_deg'],
                    'dtheta_rad_s': pkt['dtheta_rad_s'],
                    'alpha_deg': pkt['alpha_deg'],
                    'dalpha_rad_s': pkt['dalpha_rad_s'],
                    'target_deg': pkt['target_deg'],
                    'pulse_cnt': pkt['pulse_count'],
                    'adc': pkt['raw_adc'],
                    'zero_eff': pkt['zero_eff'],
                    'pwm': pkt['pwm_duty'],
                    'fsm': pkt['fsm_state'],
                    'motor_en': 1 if pkt['motor_en'] else 0,
                    'soft_limit': 1 if pkt['soft_limit_err'] else 0,
                    'calib_done': pkt['calib_done'],
                    'flags': pkt['flags'],
                    'nn_en': pkt['nn_ctrl_enable'],
                    'nn_safety_trip': pkt['nn_safety_trip'],
                    'active_bank': pkt['nn_active_bank'],
                    'nn_loader_rx_packets': pkt['nn_loader_rx_packets'],
                    'nn_loader_chk_errors': pkt['nn_loader_chk_errors'],
                }
                self.latest_board_state = rec
                self.state_history.append(rec)
                self.latest_state.update(rec)
        return len(frames)

    def _rx_loop(self):
        while self.running:
            try:
                in_wait = self.ser.in_waiting if self.ser else 0
                data = self.ser.read(max(40, in_wait or 40))
                if data:
                    self.ingest_bytes(data)
            except Exception:
                if self.running:
                    time.sleep(0.02)

    def get_stats(self, window_sec: float = 2.0, prefer_binary: bool = True) -> dict:
        """Computes statistical metrics over recent binary telemetry window."""
        with self.lock:
            now = time.time()
            recent = [s for s in self.state_history if now - s['timestamp'] <= window_sec]
            st = dict(self.latest_state)
            crc_errors = self.parser.crc_errors
            seq_gaps = self.parser.seq_gaps

        if not recent:
            return {
                'count': 0,
                'pwm_count': 0,
                'source': 'none',
                'mean_theta': st['theta_deg'],
                'std_theta': 0.0,
                'mean_alpha': st['alpha_deg'],
                'std_alpha': 0.0,
                'mean_pwm': float(st['pwm']),
                'std_pwm': 0.0,
                'quiet_pct': 100.0 if abs(st['pwm']) <= 14 else 0.0,
                'drift_rate': 0.0,
                'nn_en': st['nn_en'],
                'active_bank': st['active_bank'],
                'fsm': st['fsm'],
                'adc': st.get('adc', 0),
                'zero_eff': st.get('zero_eff', 3196),
                'nn_loader_rx_packets': st.get('nn_loader_rx_packets', 0),
                'nn_loader_chk_errors': st.get('nn_loader_chk_errors', 0),
                'crc_errors': crc_errors,
                'seq_gaps': seq_gaps,
            }

        pwms = [s['pwm'] for s in recent]
        alphas = [s['alpha_deg'] for s in recent]
        thetas = [s['theta_deg'] for s in recent]
        dt = recent[-1]['timestamp'] - recent[0]['timestamp']
        if dt <= 0.4 and len(recent) >= 2:
            # Allow synthetic bursts using board uptime_ms if wall-clock dt is small
            dt_hw = (recent[-1]['uptime_ms'] - recent[0]['uptime_ms']) / 1000.0
            drift_rate = (alphas[-1] - alphas[0]) / dt_hw if dt_hw > 0.4 else 0.0
        else:
            drift_rate = (alphas[-1] - alphas[0]) / dt if dt > 0.4 else 0.0

        mean_th = sum(thetas) / len(thetas)
        mean_al = sum(alphas) / len(alphas)
        mean_pwm = sum(pwms) / len(pwms)
        std_pwm = (sum((p - mean_pwm) ** 2 for p in pwms) / len(pwms)) ** 0.5
        quiet_cnt = sum(1 for p in pwms if abs(p) <= 14)
        quiet_pct = (quiet_cnt / len(pwms)) * 100.0

        return {
            'count': len(recent),
            'pwm_count': len(pwms),
            'source': 'BIN40',
            'mean_theta': mean_th,
            'std_theta': (sum((t - mean_th) ** 2 for t in thetas) / len(thetas)) ** 0.5,
            'mean_alpha': mean_al,
            'std_alpha': (sum((a - mean_al) ** 2 for a in alphas) / len(alphas)) ** 0.5,
            'mean_pwm': mean_pwm,
            'std_pwm': std_pwm,
            'quiet_pct': quiet_pct,
            'drift_rate': drift_rate,
            'nn_en': st['nn_en'],
            'active_bank': st['active_bank'],
            'fsm': st['fsm'],
            'adc': recent[-1].get('adc', st.get('adc', 0)),
            'zero_eff': recent[-1].get('zero_eff', st.get('zero_eff', 3196)),
            'nn_loader_rx_packets': recent[-1].get('nn_loader_rx_packets', 0),
            'nn_loader_chk_errors': recent[-1].get('nn_loader_chk_errors', 0),
            'crc_errors': crc_errors,
            'seq_gaps': seq_gaps,
        }

    def _chunk_pacing_sec(self, pkt_len: int) -> float:
        """Compute baud-aware serialization margin for loader packets."""
        tx_sec = (pkt_len * 10.0) / max(9600, self.baudrate)
        return max(0.0005, tx_sec * 1.35)

    def wait_for_loader_ack(
        self,
        baseline_rx: int,
        expected_delta: int = 1,
        baseline_chk_errors: int | None = None,
        timeout: float = 0.25,
    ) -> tuple[bool, int, int]:
        """Wait for nn_loader_rx_packets to advance by expected_delta with zero checksum errors."""
        deadline = time.monotonic() + timeout
        while True:
            with self.lock:
                cur_rx = int(self.latest_state.get('nn_loader_rx_packets', 0)) & 0xFF
                cur_err = int(self.latest_state.get('nn_loader_chk_errors', 0)) & 0xFF
            delta_rx = (cur_rx - (baseline_rx & 0xFF)) & 0xFF
            err_inc = (
                0 if baseline_chk_errors is None
                else ((cur_err - (baseline_chk_errors & 0xFF)) & 0xFF)
            )
            if delta_rx >= expected_delta and err_inc == 0:
                return True, cur_rx, cur_err
            if err_inc > 0:
                return False, cur_rx, cur_err
            if time.monotonic() >= deadline:
                return False, cur_rx, cur_err
            time.sleep(0.002)

    def upload_layer(
        self,
        bank_id: int,
        layer_id: int,
        data_words: list[int],
        verify_ack: bool = True,
        max_retries: int = 2,
    ) -> bool:
        """Uploads a single layer in 32-word chunks to bank_id with baud-aware pacing and ACK verification."""
        total_words = len(data_words)
        addr = 0
        all_ok = True
        while addr < total_words:
            chunk = data_words[addr : min(addr + CHUNK_SIZE, total_words)]
            pkt = build_chunk_packet(bank_id, layer_id, addr, chunk)
            chunk_ok = True

            with self.lock:
                stream_active = len(self.state_history) > 0
                base_rx = int(self.latest_state.get('nn_loader_rx_packets', 0))
                base_err = int(self.latest_state.get('nn_loader_chk_errors', 0))

            attempts = (1 + max_retries) if (verify_ack and stream_active) else 1
            for attempt in range(attempts):
                if attempt > 0:
                    with self.lock:
                        base_rx = int(self.latest_state.get('nn_loader_rx_packets', 0))
                        base_err = int(self.latest_state.get('nn_loader_chk_errors', 0))
                self._write_bytes(pkt)
                time.sleep(self._chunk_pacing_sec(len(pkt)))
                if verify_ack and stream_active:
                    chunk_ok, _, _ = self.wait_for_loader_ack(
                        baseline_rx=base_rx,
                        expected_delta=1,
                        baseline_chk_errors=base_err,
                        timeout=0.05,
                    )
                    if chunk_ok:
                        break
            if not chunk_ok:
                all_ok = False
                print(
                    f"[WARN] Chunk ACK missing/error: bank={bank_id} layer={layer_id} addr={addr}"
                )
            addr += len(chunk)
        return all_ok

    def upload_full_model(self, bank_id: int, weights: dict[str, list[int]], verify_ack: bool = True) -> bool:
        """Uploads all 6 layers (1313 words) into target bank."""
        layers = [
            (LAYER_FC1_W, weights['fc1_w']),
            (LAYER_FC1_B, weights['fc1_b']),
            (LAYER_FC2_W, weights['fc2_w']),
            (LAYER_FC2_B, weights['fc2_b']),
            (LAYER_FC3_W, weights['fc3_w']),
            (LAYER_FC3_B, weights['fc3_b']),
        ]
        ok = True
        for lid, wdata in layers:
            if not self.upload_layer(bank_id, lid, wdata, verify_ack=verify_ack):
                ok = False
        return ok

    def switch_bank(self, target_bank: int):
        """Sends atomic bank switch command."""
        pkt = build_switch_packet(target_bank)
        self._write_bytes(pkt)
        time.sleep(self._chunk_pacing_sec(len(pkt)))

    def set_nn_enable(self, enable: bool):
        """Forces NN or LQR fallback."""
        pkt = build_force_en_packet(1 if enable else 0)
        self._write_bytes(pkt)
        time.sleep(self._chunk_pacing_sec(len(pkt)))


def run_online_tuner(
    port: str = "COM8",
    baudrate: int = 3000000,
    auto_lock: bool = True,
    sync_weights: bool = False,
    hex_dir: str = "furuta_lqr_ctrl/src",
):
    bridge = HardwareTelemetryBridge(port=port, baudrate=baudrate)
    bridge.open()

    print("=====================================================================")
    print("  J280 Furuta Pendulum Online Real-Time NN Tuner & Self-Lock Engine")
    print("=====================================================================")
    print(f"Reading baseline weights from {hex_dir}...")
    current_weights = load_hex_weights(hex_dir)
    print(f"Baseline weights loaded: 1313 parameters ready (fc3_b={current_weights['fc3_b']}).")

    # 提取第一层权重矩阵 W1 (32, 6) 与偏置 b1 (32,)
    w1_mat = np.array(current_weights['fc1_w'], dtype=np.int32).reshape(32, 6)
    b1_vec = np.array(current_weights['fc1_b'], dtype=np.int32)
    last_good_b1 = b1_vec.copy()

    bridge.poll_state()
    time.sleep(0.6)
    st = bridge.get_stats(1.0)
    print(f"Initial State: FSM={st['fsm']} | Mode={'NN' if st['nn_en'] else 'LQR'} | ActiveBank={st['active_bank']} | ADC={st['adc']} | ZR={st['zero_eff']}")

    if sync_weights:
        target_bank = 1 - st['active_bank']
        print(f"Uploading full 1313-word model to inactive Bank {target_bank}...")
        bridge.upload_full_model(target_bank, current_weights)
        bridge.switch_bank(target_bank)
        time.sleep(0.2)
        bridge.poll_state()
        time.sleep(0.3)
        st = bridge.get_stats(0.5)
        print(f"Post-sync ActiveBank={st['active_bank']} | Mode={'NN' if st['nn_en'] else 'LQR'}")

    if not st['nn_en'] and st['fsm'] == 2 and abs(st['mean_theta']) < 5.0:
        print("Enabling Neural Network control core...")
        bridge.set_nn_enable(True)
        time.sleep(0.4)

    try:
        iteration = 0
        tune_sign = 1.0
        flipped_once = False
        tune_paused = False
        prev_quiet_pct = None
        prev_std_theta = None
        while True:
            iteration += 1
            for _ in range(10):
                bridge.poll_state()
                time.sleep(0.2)
            stats = bridge.get_stats(2.0)

            cur_bank = stats['active_bank']
            inactive_bank = 1 - cur_bank
            mode_str = "NN" if stats['nn_en'] else "LQR(Fallback)"

            print(f"[{iteration:03d}] {stats['source']:5s} | Mode:{mode_str:13s} | Bank:{cur_bank} | FSM:{stats['fsm']} | "
                  f"TH:{stats['mean_theta']:+6.2f}°(±{stats['std_theta']:.2f}) | "
                  f"AL:{stats['mean_alpha']:+6.2f}° | Drift:{stats['drift_rate']:+5.2f}°/s | "
                  f"PWM:{stats['mean_pwm']:+5.1f} | Quiet:{stats['quiet_pct']:5.1f}%")

            # Watchdog check: if tripped to LQR while in balance, only re-enable once safely inside ±4.5°
            if not stats['nn_en'] and stats['fsm'] == 2:
                if abs(stats['mean_theta']) < 4.5:
                    if auto_lock and not np.array_equal(b1_vec, last_good_b1):
                        print("  [ALERT] 6.0° Safety Watchdog tripped! Restoring last stable fc1_b and re-enabling NN...")
                        b1_vec = last_good_b1.copy()
                        current_weights['fc1_b'] = b1_vec.tolist()
                        bridge.upload_layer(inactive_bank, LAYER_FC1_B, current_weights['fc1_b'])
                        bridge.switch_bank(inactive_bank)
                        time.sleep(0.2)
                    else:
                        print("  [ALERT] Safety Watchdog had tripped; pole now inside ±4.5°, re-enabling NN...")
                    bridge.set_nn_enable(True)
                    time.sleep(0.5)
                continue

            # Auto-tuning for Static Friction Self-Locking:
            # When in balance (fsm == 2) and NN is running:
            if auto_lock and stats['nn_en'] and stats['fsm'] == 2:
                mean_pwm = stats['mean_pwm']
                quiet_pct = stats['quiet_pct']

                if quiet_pct >= 70.0 and abs(stats['drift_rate']) < 1.2:
                    last_good_b1 = b1_vec.copy()
                    prev_quiet_pct = quiet_pct
                    prev_std_theta = stats['std_theta']
                    tune_paused = False
                    print("  ==> [STATUS: LOCKED] Static friction self-locking achieved! Arm is stationary at setpoint.")
                elif not tune_paused and abs(mean_pwm) > 5.0 and abs(stats['std_theta']) < 2.0:
                    # Guard against positive-feedback zero-shift divergence: revert if lock quality degrades
                    if prev_quiet_pct is not None and (quiet_pct < prev_quiet_pct - 10.0 or stats['std_theta'] > prev_std_theta + 0.5):
                        print("  [REVERT] Last bias shift degraded lock quality; restoring last_good_b1...")
                        b1_vec = last_good_b1.copy()
                        current_weights['fc1_b'] = b1_vec.tolist()
                        bridge.upload_layer(inactive_bank, LAYER_FC1_B, current_weights['fc1_b'])
                        bridge.switch_bank(inactive_bank)
                        if not flipped_once:
                            tune_sign *= -1.0
                            flipped_once = True
                            prev_quiet_pct = None
                            prev_std_theta = None
                        else:
                            # Stop shifting after one direction reversal to avoid hunting oscillation
                            tune_paused = True
                        time.sleep(0.8)
                        continue

                    last_good_b1 = b1_vec.copy()
                    prev_quiet_pct = quiet_pct
                    prev_std_theta = stats['std_theta']

                    # Combine mean PWM and arm drift rate with conservative step clamp (±2.5 LSB_x0 ≈ ±0.07°)
                    eff_drive = 0.7 * mean_pwm + 0.3 * float(np.clip(stats['drift_rate'] * 0.5, -20.0, 20.0))
                    delta_x0 = float(np.clip(tune_sign * eff_drive * (0.18 / 3.0), -2.5, 2.5))
                    delta_b1 = np.round(-(w1_mat[:, 0].astype(np.float64) * delta_x0) / 256.0).astype(np.int32)
                    if np.any(delta_b1 != 0):
                        b1_vec = np.clip(b1_vec + delta_b1, -16384, 16383)
                        current_weights['fc1_b'] = b1_vec.tolist()
                        print(
                            f"  --> [TUNE] Shifting Layer 1 bias for delta_x0={delta_x0:+.2f} "
                            f"(sign={tune_sign:+.0f}, mean_pwm={mean_pwm:+.1f}, drift={stats['drift_rate']:+.1f}°/s)..."
                        )
                        bridge.upload_layer(inactive_bank, LAYER_FC1_B, current_weights['fc1_b'])
                        bridge.switch_bank(inactive_bank)
                        time.sleep(0.8)

    except KeyboardInterrupt:
        print("\nStopping online tuner...")
    finally:
        bridge.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Furuta Pendulum Online NN Tuner")
    parser.add_argument('--port', type=str, default='COM8', help='Serial COM port')
    parser.add_argument('--baud', type=int, default=3000000, help='Serial baud rate (default 3000000)')
    parser.add_argument('--hex-dir', type=str, default='furuta_lqr_ctrl/src', help='Directory containing fc*.hex')
    parser.add_argument('--sync-weights', action='store_true', help='Upload full hex weights before tuning')
    parser.add_argument('--no-auto-lock', action='store_true', help='Disable automatic bias trim')
    args = parser.parse_args()

    run_online_tuner(
        port=args.port,
        baudrate=args.baud,
        auto_lock=not args.no_auto_lock,
        sync_weights=args.sync_weights,
        hex_dir=args.hex_dir,
    )
