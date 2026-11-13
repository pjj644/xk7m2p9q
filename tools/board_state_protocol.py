"""[STATE] v1/v2: atomic board snapshot, big-endian words, CRC16/CCITT-FALSE.

Wire: [STATE] <hex payload>*<4 hex CRC digits>\r\n
v1: 49 words / 392 hex digits. v2: 53 words / 424 hex digits.
Word 0: version (high 16) / total word count (low 16); word 1: snapshot sequence.
Remaining words match the numbered read-only tap in j280_hw_top.v.
"""
import binascii
import re
import struct

STATE_FIELDS = (
    'uptime_ms',  # 0
    'mode',  # 1
    'fsm',  # 2
    'flags',  # 3
    'keys',  # 4
    'target_q16',  # 5
    'effective_target_q16',  # 6
    'alpha_ref_q16',  # 7
    'dalpha_ref_q16',  # 8
    'theta_ref_q16',  # 9
    'mode2_target_q16',  # 10
    'pulse_count',  # 11
    'alpha_q16',  # 12
    'dalpha_q16',  # 13
    'theta_q16',  # 14
    'dtheta_q16',  # 15
    'adc',  # 16
    'zero_config',  # 17
    'zero_effective',  # 18
    'zero_adapt',  # 19
    'servo_bias',  # 20
    'k1',  # 21
    'k2',  # 22
    'k3',  # 23
    'k4_min',  # 24
    'k4_max',  # 25
    'kick',  # 26
    'active_k1',  # 27
    'active_k2',  # 28
    'active_k3',  # 29
    'active_k4',  # 30
    'trim_set',  # 31
    'trim_applied',  # 32
    'cal_bias',  # 33
    'pwm',  # 34
    'pk1',  # 35
    'pk2',  # 36
    'pk3',  # 37
    'pk4',  # 38
    'dbg_flags',  # 39
    'dbg_dz',  # 40
    'dbg_tp',  # 41
    'uart_target_q16',  # 42
    'uart_mode',  # 43
    'duration_ms',  # 44
    'query_seq',  # 45
    'zero_epoch',  # 46
)
STATE_FIELDS_V2 = STATE_FIELDS + (
    'mode3_live_target_q16', 'mode3_offset_q16', 'mode3_control_flags',
    'mode3_applied_reference_q16',
)
FIELDS_BY_VERSION = {1: STATE_FIELDS, 2: STATE_FIELDS_V2}
UNSIGNED_FIELDS = {"uptime_ms", "mode", "fsm", "flags", "keys", "adc", "zero_config", "zero_effective", "dbg_flags", "uart_mode", "duration_ms", "query_seq", "zero_epoch", "mode3_control_flags"}
STATE_PATTERN = re.compile(r"^\[STATE\] ([0-9A-Fa-f]+)\*([0-9A-Fa-f]{4})$")


def decode_state(line):
    """Return a validated snapshot or raise ValueError. Reject partial/corrupt lines."""
    match = STATE_PATTERN.fullmatch(line.strip())
    if not match:
        raise ValueError("Malformed state frame")
    try:
        payload = bytes.fromhex(match[1])
    except ValueError as exc:
        raise ValueError("Invalid state hex") from exc
    if len(payload) < 8 or len(payload) % 4:
        raise ValueError("Unexpected state payload length")
    if binascii.crc_hqx(payload, 0xFFFF) != int(match[2], 16):
        raise ValueError("State CRC mismatch")
    words = struct.unpack(">" + "I" * (len(payload) // 4), payload)
    version = words[0] >> 16
    fields = FIELDS_BY_VERSION.get(version)
    if fields is None or len(words) != len(fields) + 2 or words[0] & 0xFFFF != len(words):
        raise ValueError("Unsupported state version/length")
    state = {"version": version, "sequence": words[1]}
    for key, value in zip(fields, words[2:]):
        state[key] = value if key in UNSIGNED_FIELDS or value < 0x80000000 else value - 0x100000000
    if state["mode"] > 3 or state["fsm"] > 3 or state["keys"] > 15:
        raise ValueError("Invalid state enum")
    return state


# ==============================================================================
# High-Speed Compact Binary Telemetry (v3, 40 bytes) & Binary Command Protocol
# ==============================================================================
import math as _math
import struct as _struct
from typing import Any, Dict, List, Optional

BINARY_HEADER = b"\x5A\xA5"
BINARY_FRAME_LEN = 40
BINARY_PAYLOAD_LEN = 36

# Payload bytes [2..37] (36 bytes big-endian):
#   B flags, B seq, I uptime_ms,
#   i theta_err_q16, i dtheta_q16, i pulse_count, i dalpha_q16, i target_alpha_q16,
#   h pwm_duty, H raw_adc, H zero_eff,
#   B nn_loader_rx_packets, B nn_loader_chk_errors, B key_sw_raw, B zero_epoch_lo
BINARY_PAYLOAD_STRUCT = _struct.Struct(">BBIiiiiihHHBBBB")
assert BINARY_PAYLOAD_STRUCT.size == BINARY_PAYLOAD_LEN

FSM_NAMES = {
    0: "HANGING",
    1: "SWINGUP",
    2: "BALANCE",
    3: "PROTECT",
}

ENCODER_CPR = 1040.0
CTRL_TO_PHYS_RATIO = 4000.0 / ENCODER_CPR
Q16_SCALE = 65536.0
RAD_TO_DEG = 180.0 / _math.pi
STICTION_PWM_THRESHOLD = 14


def crc16_ccitt_false(payload: bytes) -> int:
    """Compute CRC16/CCITT-FALSE (init=0xFFFF, poly=0x1021, no xorout)."""
    return binascii.crc_hqx(payload, 0xFFFF) & 0xFFFF


def deg_to_ctrl_q16(target_deg: float) -> int:
    """Convert physical target angle (deg) to historical control Q12.16 scale."""
    val = int(_math.floor(_math.radians(float(target_deg)) * Q16_SCALE / CTRL_TO_PHYS_RATIO + 0.5))
    return max(-0x80000000, min(0x7FFFFFFF, val))


def ctrl_q16_to_deg(target_alpha_q16: int) -> float:
    """Convert historical control Q12.16 target angle back to physical degrees."""
    return float(target_alpha_q16) * (RAD_TO_DEG / Q16_SCALE) * CTRL_TO_PHYS_RATIO


def theta_q16_to_deg(theta_err_q16: int) -> float:
    """Convert pendulum angle Q16 radians to degrees."""
    return float(theta_err_q16) * (RAD_TO_DEG / Q16_SCALE)


def q16_to_float(val_q16: int) -> float:
    """Convert signed Q16 fixed-point integer to float."""
    return float(val_q16) / Q16_SCALE


def pulse_to_alpha_deg(pulse_count: int) -> float:
    """Convert 1040-CPR arm encoder pulse count to physical degrees."""
    return float(pulse_count) * (360.0 / ENCODER_CPR)


def _unpack_binary_payload(payload: bytes, recv_crc: int) -> Dict[str, Any]:
    (
        flags,
        seq,
        uptime_ms,
        theta_err_q16,
        dtheta_q16,
        pulse_count,
        dalpha_q16,
        target_alpha_q16,
        pwm_duty,
        raw_adc,
        zero_eff,
        nn_loader_rx_packets,
        nn_loader_chk_errors,
        key_sw_raw,
        zero_epoch_lo,
    ) = BINARY_PAYLOAD_STRUCT.unpack(payload)

    fsm_state = flags & 0x03
    motor_en = bool((flags >> 2) & 0x01)
    soft_limit_err = bool((flags >> 3) & 0x01)
    calib_done = bool((flags >> 4) & 0x01)
    nn_safety_trip = bool((flags >> 5) & 0x01)
    nn_active_bank = (flags >> 6) & 0x01
    nn_ctrl_enable = bool((flags >> 7) & 0x01)

    theta_deg = theta_q16_to_deg(theta_err_q16)
    dtheta_rad_s = q16_to_float(dtheta_q16)
    alpha_deg = pulse_to_alpha_deg(pulse_count)
    dalpha_rad_s = q16_to_float(dalpha_q16)
    target_deg = ctrl_q16_to_deg(target_alpha_q16)

    return {
        "version": 3,
        "flags": flags,
        "fsm_state": fsm_state,
        "fsm": fsm_state,
        "fsm_name": FSM_NAMES.get(fsm_state, f"STATE_{fsm_state}"),
        "motor_en": motor_en,
        "en": 1 if motor_en else 0,
        "soft_limit_err": soft_limit_err,
        "soft_limit": 1 if soft_limit_err else 0,
        "calib_done": calib_done,
        "calib": 1 if calib_done else 0,
        "nn_safety_trip": nn_safety_trip,
        "nn_active_bank": nn_active_bank,
        "nn_ctrl_enable": nn_ctrl_enable,
        "nn_en": 1 if nn_ctrl_enable else 0,
        "seq": seq,
        "uptime_ms": uptime_ms,
        "t_ms": uptime_ms,
        "theta_err_q16": theta_err_q16,
        "dtheta_q16": dtheta_q16,
        "pulse_count": pulse_count,
        "enc_cnt": pulse_count,
        "dalpha_q16": dalpha_q16,
        "target_alpha_q16": target_alpha_q16,
        "pwm_duty": pwm_duty,
        "pwm": pwm_duty,
        "raw_adc": raw_adc & 0x0FFF,
        "adc_raw": raw_adc & 0x0FFF,
        "zero_eff": zero_eff & 0x0FFF,
        "nn_loader_rx_packets": nn_loader_rx_packets & 0xFF,
        "nn_loader_chk_errors": nn_loader_chk_errors & 0xFF,
        "key_sw_raw": key_sw_raw & 0x0F,
        "zero_epoch_lo": zero_epoch_lo & 0xFF,
        "crc16": recv_crc,
        "theta_deg": theta_deg,
        "dtheta_rad_s": dtheta_rad_s,
        "dtheta_deg_s": dtheta_rad_s * RAD_TO_DEG,
        "alpha_deg": alpha_deg,
        "dalpha_rad_s": dalpha_rad_s,
        "dalpha_deg_s": dalpha_rad_s * RAD_TO_DEG,
        "target_deg": target_deg,
        "stiction_locked": abs(pwm_duty) <= STICTION_PWM_THRESHOLD,
    }


def encode_binary_frame(
    *,
    fsm_state: int = 2,
    motor_en: bool = True,
    calib_done: bool = True,
    soft_limit_err: bool = False,
    nn_ctrl_enable: bool = True,
    nn_active_bank: int = 0,
    nn_safety_trip: bool = False,
    seq: int = 0,
    uptime_ms: int = 0,
    theta_err_q16: int = 0,
    dtheta_q16: int = 0,
    pulse_count: int = 0,
    dalpha_q16: int = 0,
    target_alpha_q16: int = 0,
    pwm_duty: int = 0,
    raw_adc: int = 0,
    zero_eff: int = 3196,
    nn_loader_rx_packets: int = 0,
    nn_loader_chk_errors: int = 0,
    key_sw_raw: int = 0,
    zero_epoch_lo: int = 0,
) -> bytes:
    """Pack a 40-byte binary telemetry frame matching uart_telemetry.v."""
    flags = (
        ((1 if nn_ctrl_enable else 0) << 7)
        | ((nn_active_bank & 0x01) << 6)
        | ((1 if nn_safety_trip else 0) << 5)
        | ((1 if calib_done else 0) << 4)
        | ((1 if soft_limit_err else 0) << 3)
        | ((1 if motor_en else 0) << 2)
        | (fsm_state & 0x03)
    )
    payload = BINARY_PAYLOAD_STRUCT.pack(
        flags & 0xFF,
        seq & 0xFF,
        uptime_ms & 0xFFFFFFFF,
        int(theta_err_q16),
        int(dtheta_q16),
        int(pulse_count),
        int(dalpha_q16),
        int(target_alpha_q16),
        max(-32768, min(32767, int(pwm_duty))),
        raw_adc & 0x0FFF,
        zero_eff & 0x0FFF,
        nn_loader_rx_packets & 0xFF,
        nn_loader_chk_errors & 0xFF,
        key_sw_raw & 0x0F,
        zero_epoch_lo & 0xFF,
    )
    crc = crc16_ccitt_false(payload)
    return BINARY_HEADER + payload + _struct.pack(">H", crc)


def decode_binary_frame(frame: bytes) -> Optional[Dict[str, Any]]:
    """Decode a single 40-byte binary telemetry frame; return None if invalid."""
    if not isinstance(frame, (bytes, bytearray, memoryview)) or len(frame) != BINARY_FRAME_LEN:
        return None
    raw = bytes(frame)
    if raw[:2] != BINARY_HEADER:
        return None
    payload = raw[2:38]
    (recv_crc,) = _struct.unpack(">H", raw[38:40])
    if crc16_ccitt_false(payload) != recv_crc:
        return None
    return _unpack_binary_payload(payload, recv_crc)


class BinaryFrameStreamParser:
    """Streaming 40-byte binary frame parser with false-sync-safe resync."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.frames_ok = 0
        self.crc_errors = 0
        self.resync_bytes = 0
        self.seq_gaps = 0
        self.dropped_packets = 0
        self._last_seq: Optional[int] = None

    def reset(self) -> None:
        self._buf.clear()
        self.frames_ok = 0
        self.crc_errors = 0
        self.resync_bytes = 0
        self.seq_gaps = 0
        self.dropped_packets = 0
        self._last_seq = None

    def feed(self, data: bytes) -> List[Dict[str, Any]]:
        """Feed raw UART bytes and return a list of verified decoded packets."""
        if not data:
            return []
        self._buf.extend(data)
        out: List[Dict[str, Any]] = []

        while self._buf:
            idx = self._buf.find(BINARY_HEADER)
            if idx < 0:
                # Keep trailing 0x5A in case the 2-byte header spans two reads.
                keep = 1 if self._buf[-1] == 0x5A else 0
                discard = len(self._buf) - keep
                if discard > 0:
                    del self._buf[:discard]
                    self.resync_bytes += discard
                break

            if idx > 0:
                del self._buf[:idx]
                self.resync_bytes += idx

            if len(self._buf) < BINARY_FRAME_LEN:
                break

            payload = bytes(self._buf[2:38])
            (recv_crc,) = _struct.unpack(">H", self._buf[38:40])
            if crc16_ccitt_false(payload) != recv_crc:
                # Slide forward 1 byte so an embedded 0x5A 0xA5 inside noise doesn't mask the real header.
                self.crc_errors += 1
                del self._buf[0]
                self.resync_bytes += 1
                continue

            pkt = _unpack_binary_payload(payload, recv_crc)
            del self._buf[:BINARY_FRAME_LEN]
            self.frames_ok += 1

            seq = pkt["seq"]
            if self._last_seq is not None:
                delta = (seq - self._last_seq) & 0xFF
                if delta != 1:
                    self.seq_gaps += 1
                    if delta > 1:
                        self.dropped_packets += (delta - 1)
            self._last_seq = seq
            out.append(pkt)

        return out


def encode_target_q16_0x09(target_alpha_q16: int) -> bytes:
    """Encode compact 8-byte target frame (0xAA 0x55 0x09 <i32 target_q16 BE> <chk>)."""
    payload = _struct.pack(">i", max(-0x80000000, min(0x7FFFFFFF, int(target_alpha_q16))))
    chk = (0x09 + sum(payload)) & 0xFF
    return b"\xAA\x55\x09" + payload + bytes([chk])


def encode_target_0x09(target_deg: float) -> bytes:
    """Encode compact 8-byte target frame from physical arm angle in degrees."""
    return encode_target_q16_0x09(deg_to_ctrl_q16(target_deg))


def encode_target_0x04(
    target_deg: float,
    dur_ms: int = 0,
    mode: int = 2,
    flags: int = 0,
) -> bytes:
    """Encode 12-byte compatible target frame (0xAA 0x55 0x04)."""
    tq16 = deg_to_ctrl_q16(target_deg)
    payload = _struct.pack(">iHBB", tq16, dur_ms & 0xFFFF, mode & 0xFF, flags & 0xFF)
    chk = (0x04 + sum(payload)) & 0xFF
    return b"\xAA\x55\x04" + payload + bytes([chk])


def encode_zero_0x02(zero_offset_12: int) -> bytes:
    """Encode 6-byte pendulum zero offset frame (0xAA 0x55 0x02 <u16 BE> <chk>)."""
    payload = _struct.pack(">H", int(zero_offset_12) & 0x0FFF)
    chk = (0x02 + sum(payload)) & 0xFF
    return b"\xAA\x55\x02" + payload + bytes([chk])
