"""Online Real-Time Neural Network Tuner and Hot-Updater for Furuta Pendulum.

Allows non-stop live running on hardware while:
1. Streaming high-rate telemetry (ASCII + [STATE] binary).
2. Measuring physical steady-state metrics (arm drift, residual oscillation, static lock %).
3. Hot-updating weights to the inactive Ping-Pong bank over serial in the background.
4. Atomically switching active bank with zero control glitch.
5. Auto-trimming output layer bias to lock motor PWM inside the static friction deadband (|PWM| <= 14).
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
    from tools.board_state_protocol import decode_state
except ImportError:
    from board_state_protocol import decode_state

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
    def __init__(self, port: str = "COM8", baudrate: int = 115200):
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.running = False
        self.thread = None

        # Telemetry storage
        self.lock = threading.Lock()
        self.tx_lock = threading.Lock()
        self.history = deque(maxlen=400)       # 20Hz ASCII telemetry
        self.state_history = deque(maxlen=400) # High-precision binary [STATE] telemetry
        self.raw_log = []
        self.latest_board_state = None
        self.latest_state = {
            'theta_deg': 0.0,
            'alpha_deg': 0.0,
            'pulse_cnt': 0,
            'adc': 0,
            'zero_eff': 3196,
            'pwm': 0,
            'fsm': 0,
            'motor_en': 0,
            'mode': 0,
            'nn_en': False,
            'active_bank': 0,
            'flags': 0,
            'timestamp': time.time(),
        }

    def open(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=0.05)
        self.ser.reset_input_buffer()
        self.running = True
        self.thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.thread.start()
        print(f"[Bridge] Connected to {self.port} @ {self.baudrate}")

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
            time.sleep(0.02)

    def zero_arm(self):
        self.send_char('Z')

    def _rx_loop(self):
        buf = bytearray()
        while self.running:
            try:
                data = self.ser.read(self.ser.in_waiting or 1)
                if not data:
                    continue
                buf.extend(data)
                while b'\n' in buf:
                    idx = buf.find(b'\n')
                    line_bytes = buf[:idx].strip()
                    del buf[:idx+1]
                    if not line_bytes:
                        continue
                    try:
                        line = line_bytes.decode('ascii', errors='ignore')
                        self._parse_line(line)
                    except Exception:
                        pass
            except Exception:
                if self.running:
                    time.sleep(0.05)

    def _parse_line(self, line: str):
        now = time.time()
        if line.startswith('[STATE]'):
            try:
                bs = decode_state(line)
                th_deg = bs['theta_q16'] / 65536.0 * (180.0 / math.pi)
                al_deg = bs['pulse_count'] * (360.0 / 1040.0)
                dbg_fl = bs['dbg_flags']
                rec = {
                    'timestamp': now,
                    'uptime_ms': bs['uptime_ms'],
                    'theta_deg': th_deg,
                    'dtheta_rad_s': bs['dtheta_q16'] / 65536.0,
                    'alpha_deg': al_deg,
                    'dalpha_rad_s': bs['dalpha_q16'] / 65536.0,
                    'pulse_cnt': bs['pulse_count'],
                    'adc': bs['adc'],
                    'zero_eff': bs['zero_effective'],
                    'zero_adapt': bs['zero_adapt'],
                    'zero_config': bs['zero_config'],
                    'pwm': bs['pwm'],
                    'fsm': bs['fsm'],
                    'mode': bs['mode'],
                    'motor_en': bs['flags'] & 1,
                    'flags': dbg_fl,
                    'nn_en': bool(dbg_fl & 0x80),
                    'active_bank': 1 if (dbg_fl & 0x40) else 0,
                    'pk1': bs['pk1'],
                    'pk2': bs['pk2'],
                    'pk3': bs['pk3'],
                    'pk4': bs['pk4'],
                }
                with self.lock:
                    self.latest_board_state = rec
                    self.state_history.append(rec)
                    # Keep latest_state synchronized
                    self.latest_state.update({
                        'theta_deg': th_deg,
                        'alpha_deg': al_deg,
                        'pulse_cnt': bs['pulse_count'],
                        'adc': bs['adc'],
                        'zero_eff': bs['zero_effective'],
                        'pwm': bs['pwm'],
                        'fsm': bs['fsm'],
                        'motor_en': bs['flags'] & 1,
                        'mode': bs['mode'],
                        'nn_en': bool(dbg_fl & 0x80),
                        'active_bank': 1 if (dbg_fl & 0x40) else 0,
                        'flags': dbg_fl,
                        'timestamp': now,
                    })
            except Exception:
                pass
            return

        # Format 1: ASCII periodic telemetry (20Hz):
        if 'TH=' in line and 'PWM=' in line:
            st = dict(self.latest_state)
            st['timestamp'] = now
            parts = line.replace('[', '').replace(']', '').replace('|', ' ').split()
            for p in parts:
                if '=' in p:
                    k, v = p.split('=', 1)
                    try:
                        if k == 'TH':
                            st['theta_deg'] = float(v)
                        elif k == 'AL':
                            st['alpha_deg'] = float(v)
                        elif k == 'PLS':
                            st['pulse_cnt'] = int(v)
                            st['alpha_deg'] = int(v) * (360.0 / 1040.0)
                        elif k == 'ADC':
                            st['adc'] = int(v)
                        elif k == 'ZR':
                            st['zero_eff'] = int(v)
                        elif k == 'PWM':
                            st['pwm'] = int(v)
                        elif k == 'S':
                            st['fsm'] = int(v)
                        elif k == 'EN':
                            st['motor_en'] = int(v)
                        elif k == 'LM':
                            st['soft_limit'] = int(v)
                        elif k in ('FL', 'DBG:FL'):
                            fl_val = int(v, 16)
                            st['flags'] = fl_val
                            st['nn_en'] = bool(fl_val & 0x80)
                            st['active_bank'] = 1 if (fl_val & 0x40) else 0
                    except ValueError:
                        pass
            with self.lock:
                self.latest_state = st
                self.history.append(st)

    def get_stats(self, window_sec: float = 2.0, prefer_binary: bool = True) -> dict:
        """Computes statistical metrics over recent window (prefers sub-degree [STATE] if available)."""
        with self.lock:
            now = time.time()
            bin_recent = [s for s in self.state_history if now - s['timestamp'] <= window_sec]
            asc_recent = [s for s in self.history if now - s['timestamp'] <= window_sec]
            recent = bin_recent if (prefer_binary and len(bin_recent) >= 3) else asc_recent
            st = dict(self.latest_state)

        if not recent:
            return {
                'count': 0,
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
            }

        pwms = [s['pwm'] for s in (asc_recent if asc_recent else recent)]
        alphas = [s['alpha_deg'] for s in recent]
        thetas = [s['theta_deg'] for s in recent]
        dt = recent[-1]['timestamp'] - recent[0]['timestamp']
        drift_rate = (alphas[-1] - alphas[0]) / dt if dt > 0.4 else 0.0

        mean_th = sum(thetas) / len(thetas)
        mean_al = sum(alphas) / len(alphas)
        mean_pwm = sum(pwms) / len(pwms)
        std_pwm = (sum((p - mean_pwm)**2 for p in pwms) / len(pwms)) ** 0.5
        quiet_cnt = sum(1 for p in pwms if abs(p) <= 14)
        quiet_pct = (quiet_cnt / len(pwms)) * 100.0

        return {
            'count': len(recent),
            'pwm_count': len(pwms),
            'source': 'STATE' if recent is bin_recent else 'ASCII',
            'mean_theta': mean_th,
            'std_theta': (sum((t - mean_th)**2 for t in thetas) / len(thetas)) ** 0.5,
            'mean_alpha': mean_al,
            'std_alpha': (sum((a - mean_al)**2 for a in alphas) / len(alphas)) ** 0.5,
            'mean_pwm': mean_pwm,
            'std_pwm': std_pwm,
            'quiet_pct': quiet_pct,
            'drift_rate': drift_rate,
            'nn_en': st['nn_en'],
            'active_bank': st['active_bank'],
            'fsm': st['fsm'],
            'adc': recent[-1].get('adc', st.get('adc', 0)),
            'zero_eff': recent[-1].get('zero_eff', st.get('zero_eff', 3196)),
        }

    def upload_layer(self, bank_id: int, layer_id: int, data_words: list[int]):
        """Uploads a single layer in 32-word chunks to bank_id."""
        total_words = len(data_words)
        addr = 0
        while addr < total_words:
            chunk = data_words[addr : min(addr + CHUNK_SIZE, total_words)]
            pkt = build_chunk_packet(bank_id, layer_id, addr, chunk)
            self._write_bytes(pkt)
            time.sleep(0.008)  # 8ms pacing (> ~6ms serialization time @ 115200 baud for 73 bytes)
            addr += len(chunk)

    def upload_full_model(self, bank_id: int, weights: dict[str, list[int]]):
        """Uploads all 6 layers (1313 words) into target bank."""
        layers = [
            (LAYER_FC1_W, weights['fc1_w']),
            (LAYER_FC1_B, weights['fc1_b']),
            (LAYER_FC2_W, weights['fc2_w']),
            (LAYER_FC2_B, weights['fc2_b']),
            (LAYER_FC3_W, weights['fc3_w']),
            (LAYER_FC3_B, weights['fc3_b']),
        ]
        for lid, wdata in layers:
            self.upload_layer(bank_id, lid, wdata)

    def switch_bank(self, target_bank: int):
        """Sends atomic bank switch command."""
        pkt = build_switch_packet(target_bank)
        self._write_bytes(pkt)

    def set_nn_enable(self, enable: bool):
        """Forces NN or LQR fallback."""
        pkt = build_force_en_packet(1 if enable else 0)
        self._write_bytes(pkt)


def run_online_tuner(port: str = "COM8", auto_lock: bool = True, sync_weights: bool = False, hex_dir: str = "furuta_lqr_ctrl/src"):
    bridge = HardwareTelemetryBridge(port=port)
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

                if quiet_pct >= 85.0 and abs(stats['drift_rate']) < 0.3:
                    last_good_b1 = b1_vec.copy()
                    print("  ==> [STATUS: LOCKED] Static friction self-locking achieved! Arm is stationary at setpoint.")
                elif abs(mean_pwm) > 4.0 and abs(stats['std_theta']) < 2.0:
                    last_good_b1 = b1_vec.copy()
                    # Near origin, Stage3 NN sensitivity is ~3.0 PWM per 1 LSB of x0 (1 LSB_x0 = 0.028°).
                    # Use conservative 0.25/3.0 gain clamped to ±5.0 LSB_x0 per 2s step to avoid overshoot.
                    delta_x0 = float(np.clip(mean_pwm * (0.25 / 3.0), -5.0, 5.0))
                    delta_b1 = np.round(-(w1_mat[:, 0].astype(np.float64) * delta_x0) / 256.0).astype(np.int32)
                    if np.any(delta_b1 != 0):
                        b1_vec = np.clip(b1_vec + delta_b1, -16384, 16383)
                        current_weights['fc1_b'] = b1_vec.tolist()
                        print(f"  --> [TUNE] Shifting Layer 1 bias for delta_x0={delta_x0:+.2f} (mean_pwm={mean_pwm:+.1f})...")
                        bridge.upload_layer(inactive_bank, LAYER_FC1_B, current_weights['fc1_b'])
                        bridge.switch_bank(inactive_bank)
                        time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nStopping online tuner...")
    finally:
        bridge.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Furuta Pendulum Online NN Tuner")
    parser.add_argument('--port', type=str, default='COM8', help='Serial COM port')
    parser.add_argument('--hex-dir', type=str, default='furuta_lqr_ctrl/src', help='Directory containing fc*.hex')
    parser.add_argument('--sync-weights', action='store_true', help='Upload full hex weights before tuning')
    parser.add_argument('--no-auto-lock', action='store_true', help='Disable automatic bias trim')
    args = parser.parse_args()

    run_online_tuner(port=args.port, auto_lock=not args.no_auto_lock, sync_weights=args.sync_weights, hex_dir=args.hex_dir)
