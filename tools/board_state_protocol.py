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
