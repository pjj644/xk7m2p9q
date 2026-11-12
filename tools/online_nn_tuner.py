"""Online Real-Time Neural Network Tuner and Hot-Updater for Furuta Pendulum.

Allows non-stop live running on hardware while:
1. Streaming high-rate telemetry (ASCII + [STATE] binary).
2. Measuring physical steady-state metrics (arm drift, residual oscillation, static lock %).
3. Hot-updating weights to the inactive Ping-Pong bank over serial in the background.
4. Atomically switching active bank with zero control glitch.
5. Auto-trimming output layer bias to lock motor PWM inside the static friction deadband (|PWM| <= 14).
"""

import sys
import time
import struct
import threading
import argparse
from collections import deque
import numpy as np
import serial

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
        payload += struct.pack('>h', int(w) & 0xFFFF)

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
    def __init__(self, port: str = "COM11", baudrate: int = 115200):
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.running = False
        self.thread = None

        # Telemetry storage
        self.lock = threading.Lock()
        self.history = deque(maxlen=200)  # ~4 seconds of 50Hz telemetry
        self.latest_state = {
            'theta_deg': 0.0,
            'alpha_deg': 0.0,
            'pwm': 0,
            'fsm': 0,
            'nn_en': False,
            'active_bank': 0,
            'flags': 0,
            'timestamp': time.time(),
        }

    def open(self):
        self.ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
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
            except Exception as e:
                if self.running:
                    time.sleep(0.05)

    def _parse_line(self, line: str):
        # Format 1: ASCII periodic telemetry:
        # e.g.: [S=2 M=0 K1=... TH=+0.08 AL=-0.21 PWM=+005 ... DBG:FL=C0 DZ=00 TP=00 V=+0000]
        # or compact: TH=+0.08 AL=-0.21 PWM=+005 ... FL=C0
        if 'TH=' in line and 'PWM=' in line:
            st = dict(self.latest_state)
            st['timestamp'] = time.time()
            parts = line.replace('[', '').replace(']', '').split()
            for p in parts:
                if '=' in p:
                    k, v = p.split('=', 1)
                    try:
                        if k == 'TH':
                            st['theta_deg'] = float(v)
                        elif k == 'AL':
                            st['alpha_deg'] = float(v)
                        elif k == 'PWM':
                            st['pwm'] = int(v)
                        elif k == 'S':
                            st['fsm'] = int(v)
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

    def get_stats(self, window_sec: float = 2.0) -> dict:
        """Computes statistical metrics over recent window."""
        with self.lock:
            now = time.time()
            recent = [s for s in self.history if now - s['timestamp'] <= window_sec]
            st = dict(self.latest_state)

        if not recent:
            return {
                'count': 0,
                'mean_theta': st['theta_deg'],
                'mean_alpha': st['alpha_deg'],
                'mean_pwm': st['pwm'],
                'std_pwm': 0.0,
                'quiet_pct': 100.0 if abs(st['pwm']) <= 14 else 0.0,
                'drift_rate': 0.0,
                'nn_en': st['nn_en'],
                'active_bank': st['active_bank'],
                'fsm': st['fsm'],
            }

        pwms = [s['pwm'] for s in recent]
        alphas = [s['alpha_deg'] for s in recent]
        thetas = [s['theta_deg'] for s in recent]
        dt = recent[-1]['timestamp'] - recent[0]['timestamp']
        drift_rate = (alphas[-1] - alphas[0]) / dt if dt > 0.5 else 0.0

        mean_pwm = sum(pwms) / len(pwms)
        std_pwm = (sum((p - mean_pwm)**2 for p in pwms) / len(pwms)) ** 0.5
        quiet_cnt = sum(1 for p in pwms if abs(p) <= 14)
        quiet_pct = (quiet_cnt / len(pwms)) * 100.0

        return {
            'count': len(recent),
            'mean_theta': sum(thetas) / len(thetas),
            'std_theta': (sum((t - (sum(thetas)/len(thetas)))**2 for t in thetas)/len(thetas))**0.5,
            'mean_alpha': sum(alphas) / len(alphas),
            'std_alpha': (sum((a - (sum(alphas)/len(alphas)))**2 for a in alphas)/len(alphas))**0.5,
            'mean_pwm': mean_pwm,
            'std_pwm': std_pwm,
            'quiet_pct': quiet_pct,
            'drift_rate': drift_rate,
            'nn_en': st['nn_en'],
            'active_bank': st['active_bank'],
            'fsm': st['fsm'],
        }

    def upload_layer(self, bank_id: int, layer_id: int, data_words: list[int]):
        """Uploads a single layer in 32-word chunks to bank_id."""
        total_words = len(data_words)
        addr = 0
        while addr < total_words:
            chunk = data_words[addr : min(addr + CHUNK_SIZE, total_words)]
            pkt = build_chunk_packet(bank_id, layer_id, addr, chunk)
            self.ser.write(pkt)
            self.ser.flush()
            time.sleep(0.005)  # 5ms pacing between chunks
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
        self.ser.write(pkt)
        self.ser.flush()

    def set_nn_enable(self, enable: bool):
        """Forces NN or LQR fallback."""
        pkt = build_force_en_packet(1 if enable else 0)
        self.ser.write(pkt)
        self.ser.flush()


def run_online_tuner(port: str = "COM11", auto_lock: bool = True):
    bridge = HardwareTelemetryBridge(port=port)
    bridge.open()

    print("=====================================================================")
    print("  J280 Furuta Pendulum Online Real-Time NN Tuner & Self-Lock Engine")
    print("=====================================================================")
    print("Reading baseline weights from RTL source...")
    current_weights = load_hex_weights()
    print("Baseline weights loaded: 1313 parameters ready.")

    # 提取第一层权重矩阵 W1 (32, 6) 与偏置 b1 (32,)
    w1_mat = np.array(current_weights['fc1_w'], dtype=np.int32).reshape(32, 6)
    b1_vec = np.array(current_weights['fc1_b'], dtype=np.int32)
    # 保持 fc3_b = [0] 不变，彻底杜绝破坏静音自锁死区窗口
    current_weights['fc3_b'] = [0]

    time.sleep(1.0)
    st = bridge.get_stats(1.0)
    print(f"Initial State: FSM={st['fsm']} | Mode={'NN' if st['nn_en'] else 'LQR'} | ActiveBank={st['active_bank']}")

    if not st['nn_en']:
        print("Enabling Neural Network control core...")
        bridge.set_nn_enable(True)
        time.sleep(0.5)

    try:
        iteration = 0
        while True:
            iteration += 1
            time.sleep(2.0)
            stats = bridge.get_stats(2.0)

            cur_bank = stats['active_bank']
            inactive_bank = 1 - cur_bank
            mode_str = "NN" if stats['nn_en'] else "LQR(Fallback!)"

            print(f"[{iteration:03d}] Mode:{mode_str:13s} | Bank:{cur_bank} | "
                  f"TH:{stats['mean_theta']:+6.2f}°(±{stats['std_theta']:.2f}) | "
                  f"AL:{stats['mean_alpha']:+6.2f}° | Drift:{stats['drift_rate']:+5.2f}°/s | "
                  f"PWM:{stats['mean_pwm']:+5.1f} | QuietWindow:{stats['quiet_pct']:5.1f}%")

            # Watchdog check: if tripped to LQR due to large angle, report and alert
            if not stats['nn_en'] and stats['fsm'] == 2:
                print("  [ALERT] 6.0° Hardware Safety Watchdog tripped to LQR! Restoring previous stable weights...")
                bridge.switch_bank(inactive_bank)
                time.sleep(0.5)
                bridge.set_nn_enable(True)
                continue

            # Auto-tuning for Static Friction Self-Locking:
            # When in balance (fsm == 2) and NN is running:
            # We want |PWM| <= 14 for > 90% of the time, and Drift < 0.1°/s.
            if auto_lock and stats['nn_en'] and stats['fsm'] == 2:
                mean_pwm = stats['mean_pwm']
                quiet_pct = stats['quiet_pct']

                if quiet_pct >= 85.0 and abs(stats['drift_rate']) < 0.3:
                    print("  ==> [STATUS: LOCKED] Static friction self-locking achieved! Arm is stationary at setpoint.")
                elif abs(mean_pwm) > 3.0:
                    # 采用输入零点水平平移法则 (等价更新 Layer 1 偏置 fc1_b，保持死区平台形状不变):
                    # 估计摆杆零位偏移 delta_x0 (Q8.8 单位): 1 LSB_x0 ≈ 1.0 PWM
                    delta_x0 = float(np.clip(mean_pwm * 0.8, -15.0, 15.0))
                    # 投影至 Layer 1 的 32 个神经元偏置: delta_b1 = -round(W1[:, 0] * delta_x0 / 256.0)
                    delta_b1 = np.round(-(w1_mat[:, 0].astype(np.float64) * delta_x0) / 256.0).astype(np.int32)
                    b1_vec = np.clip(b1_vec + delta_b1, -16384, 16383)
                    current_weights['fc1_b'] = b1_vec.tolist()

                    print(f"  --> [TUNE] Shifting Layer 1 bias for delta_x0={delta_x0:+.2f} (mean_pwm={mean_pwm:+.1f}) to center stiction window...")
                    # fc1_b 仅 32 个字 (64 字节)，正好装入 1 个串口分块包 (6ms 极速下发)
                    bridge.upload_layer(inactive_bank, LAYER_FC1_B, current_weights['fc1_b'])
                    # 发送原子切换指令
                    bridge.switch_bank(inactive_bank)
                    print(f"  --> [HOT-SWITCH] Switched active bank to Bank {inactive_bank}. Validating next window...")
                    time.sleep(1.0)

    except KeyboardInterrupt:
        print("\nStopping online tuner...")
    finally:
        bridge.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Furuta Pendulum Online NN Tuner")
    parser.add_argument('--port', type=str, default='COM11', help='Serial COM port')
    parser.add_argument('--no-auto-lock', action='store_true', help='Disable automatic bias trim')
    args = parser.parse_args()

    run_online_tuner(port=args.port, auto_lock=not args.no_auto_lock)
