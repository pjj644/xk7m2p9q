"""Mode 2 GUI protocol checks using a serial sink; never opens a hardware port."""
import json
import binascii
from pathlib import Path
import math
import struct
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import gui_tuner
from board_state_protocol import STATE_FIELDS, decode_state


class SerialSink:
    is_open = True

    def __init__(self):
        self.packets = []

    def write(self, packet):
        self.packets.append(packet)
        return len(packet)

    def flush(self):
        pass


def decode_target(packet):
    assert len(packet) == 12 and packet[:3] == b"\xaa\x55\x04"
    assert packet[-1] == sum(packet[2:-1]) & 255
    return struct.unpack(">iHBB", packet[3:-1])


def state_line(sequence=1, **updates):
    # Real stopped-board capture supplies the reference field values.
    capture = Path(__file__).resolve().parents[1] / "logs/board_state_initial_20261101.json"
    base = dict(json.loads(capture.read_text())["states"][0])
    base.update(updates)
    values = [0x00010031, sequence] + [base[k] & 0xFFFFFFFF for k in STATE_FIELDS]
    payload = struct.pack(">" + "I" * len(values), *values)
    return f"[STATE] {payload.hex().upper()}*{binascii.crc_hqx(payload, 0xFFFF):04X}"


class Mode2ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.hub = gui_tuner.SerialWorkbenchHub()
        self.sink = SerialSink()
        self.hub.ser = self.sink
        self.hub.running = True

    def readback(self, sequence=1, **changes):
        self.hub._parse_and_dispatch(state_line(sequence, **changes))

    def test_arbitrary_targets_use_mode2_but_never_optimistically_apply(self):
        for target in (0, 45, -45, 90, 360, -360, 12.3):
            self.assertTrue(self.hub.send_traj_0x04(target, 1024, 3, False)[0])
            q16, duration, mode, flags = decode_target(self.sink.packets[-2])
            self.assertEqual(self.sink.packets[-1], b"V")
            self.assertEqual((mode, duration, flags), (3, 1024, 0))
            self.assertAlmostEqual(q16 / 65536 * (4000.0 / 1040.0), math.radians(target),
                                   delta=(4000.0 / 1040.0) / 65536)
            self.assertIsNone(self.hub.traj_state)

    def test_unsolicited_mode_and_sw2_target_changes_come_from_board(self):
        self.readback(mode=2, mode2_target_q16=0)
        self.assertEqual(self.hub.traj_state["slot"], 2)
        self.readback(2, mode=2, mode2_target_q16=1487)
        self.assertAlmostEqual(self.hub.traj_state["target_deg"], 5, places=2)
        self.assertEqual(self.hub.traj_state["source"], "board")
        self.assertEqual(self.sink.packets, [])

    def test_physical_target_round_trips_through_board_readback(self):
        for sequence, target in enumerate((0, 45, -45, 120, -120, 360, -360), start=1):
            self.assertTrue(self.hub.send_traj_0x04(target, 1024, 3, False)[0])
            q16, _, _, _ = decode_target(self.sink.packets[-2])
            self.readback(sequence, mode=2, mode2_target_q16=q16)
            self.assertAlmostEqual(self.hub.traj_state["target_deg"], target, delta=0.002)

    def test_mode2_reports_requested_and_slewed_reference_separately(self):
        self.readback(mode=2, mode2_target_q16=2974, effective_target_q16=1487)
        self.assertAlmostEqual(self.hub.traj_state["target_deg"], 10, places=2)
        self.assertAlmostEqual(self.hub.traj_state["effective_target_deg"], 5, places=2)

    def test_mode2_independent_compensation_does_not_affect_target_angle(self):
        # 1. Start with target 45.0 deg, offset 0.0 deg
        ok, msg = self.hub.send_mode2_target(45.0)
        self.assertTrue(ok)
        self.assertEqual(self.hub.mode2_target_deg, 45.0)
        q16, duration, mode, flags = decode_target(self.sink.packets[-2])
        self.readback(1, mode=2, mode2_target_q16=q16, effective_target_q16=q16)
        self.assertAlmostEqual(self.hub.traj_state["target_deg"], 45.0, places=2)
        self.assertAlmostEqual(self.hub.traj_state["mode2_target_deg"], 45.0, places=2)
        self.assertAlmostEqual(self.hub.traj_state["mode2_offset_deg"], 0.0, places=2)

        # 2. Set independent offset +3.5 deg
        ok, msg = self.hub.send_mode2_offset(3.5)
        self.assertTrue(ok)
        # Target angle must NOT be affected by offset!
        self.assertEqual(self.hub.mode2_target_deg, 45.0)
        self.assertEqual(self.hub.mode2_offset_deg, 3.5)
        q16_offset, duration, mode, flags = decode_target(self.sink.packets[-2])
        # Wire command to board sends applied = 45.0 + 3.5 = 48.5 deg
        self.assertAlmostEqual(q16_offset / 65536 * (4000.0 / 1040.0), math.radians(48.5), delta=(4000.0 / 1040.0) / 65536)

        # 3. Board echoes back q16_offset (applied 48.5 deg)
        self.readback(2, mode=2, mode2_target_q16=q16_offset, effective_target_q16=q16_offset)
        # Target angle must strictly remain nominal target 45.0 deg, NOT 48.5 deg!
        self.assertAlmostEqual(self.hub.traj_state["target_deg"], 45.0, places=2)
        self.assertAlmostEqual(self.hub.traj_state["mode2_target_deg"], 45.0, places=2)
        self.assertAlmostEqual(self.hub.traj_state["mode2_offset_deg"], 3.5, places=2)
        self.assertAlmostEqual(self.hub.traj_state["effective_target_deg"], 48.5, places=2)

        # 4. Change target to 0.0 deg while offset is still +3.5 deg
        ok, msg = self.hub.send_mode2_target(0.0)
        self.assertTrue(ok)
        self.assertEqual(self.hub.mode2_target_deg, 0.0)
        self.assertEqual(self.hub.mode2_offset_deg, 3.5)
        q16_0, duration, mode, flags = decode_target(self.sink.packets[-2])
        # Wire command to board sends applied = 0.0 + 3.5 = 3.5 deg
        self.assertAlmostEqual(q16_0 / 65536 * (4000.0 / 1040.0), math.radians(3.5), delta=(4000.0 / 1040.0) / 65536)
        self.readback(3, mode=2, mode2_target_q16=q16_0, effective_target_q16=q16_0)
        self.assertAlmostEqual(self.hub.traj_state["target_deg"], 0.0, places=2)
        self.assertAlmostEqual(self.hub.traj_state["mode2_target_deg"], 0.0, places=2)
        self.assertAlmostEqual(self.hub.traj_state["mode2_offset_deg"], 3.5, places=2)
        self.assertAlmostEqual(self.hub.traj_state["effective_target_deg"], 3.5, places=2)

    def test_mode1_selection_does_not_depend_on_angle_payload(self):
        for angle in (0, 45, 120, 45 * 4000 / 1040):
            self.assertTrue(self.hub.send_traj_0x04(angle, 1024, 1)[0])
            q16, duration, mode, flags = decode_target(self.sink.packets[-2])
            self.assertEqual((mode, q16), (1, 137258))
        self.readback(mode=1, target_q16=35721, effective_target_q16=35721,
                      trim_set=0, trim_applied=0)
        self.assertEqual(self.hub.traj_state['target_deg'], 120)
        self.assertAlmostEqual(self.hub.traj_state['effective_target_deg'], 347 * 360 / 1040)
        self.assertEqual(self.hub.m1_trim['tgt'], 347)

    def test_mode3_amplitude_uses_physical_units_without_double_scaling(self):
        for angle in (0, 12.5, 25, 360, -25):
            self.assertTrue(self.hub.send_traj_0x04(angle, 5000, 2)[0])
            q16, duration, mode, flags = decode_target(self.sink.packets[-2])
            self.assertEqual((mode, duration), (2, 5000))
            self.assertAlmostEqual(q16 / 65536, math.radians(abs(angle)), delta=1 / 65536)

    def test_mode3_sw2_amplitude_readback_retains_physical_units(self):
        self.readback(mode=3, target_q16=28595, effective_target_q16=7435)
        self.assertAlmostEqual(self.hub.traj_state['target_deg'], 25, places=2)
        self.assertAlmostEqual(self.hub.traj_state['effective_target_deg'], 25, places=2)
        self.readback(2, mode=3, target_q16=34314, effective_target_q16=8921)
        self.assertAlmostEqual(self.hub.traj_state['target_deg'], 30, places=2)
        self.assertAlmostEqual(self.hub.traj_state['effective_target_deg'], 30, places=2)
        self.assertEqual(self.hub.traj_state['slot'], 3)

    def test_compensated_sine_keeps_requested_target_and_raw_measurement(self):
        self.readback(mode=3, flags=(1 << 13), target_q16=28595,
                      effective_target_q16=2323)
        self.assertAlmostEqual(self.hub.traj_state['target_deg'], 25, places=2)
        self.assertAlmostEqual(self.hub.traj_state['effective_target_deg'], 25, places=2)
        self.assertAlmostEqual(self.hub.traj_state['drive_amplitude_deg'], 7.8125, delta=.01)
        line = ('S=2 EN=1 CA=1 LM=0 K=1111 | ADC=3196 ZR=3196 | '
                'TH=+000 AL=+020 | PLS=+0231 PWM=+0000')
        self.hub._parse_and_dispatch(line)
        self.assertAlmostEqual(self.hub.history[-1]['alpha_deg_precise'], 79.962, places=3)

    def test_pwl_reference_uses_readback_ratio_and_removes_phase_lead(self):
        phase = 2 * math.pi * 4 / 128
        for seq, (target, drive) in enumerate(((28595, 650), (68629, 4250), (102944, 8950), (137258, 17401)), 1):
            self.readback(seq, mode=3, flags=(1 << 11) | (1 << 12) | (1 << 13),
                          target_q16=target, effective_target_q16=drive, trim_applied=0,
                          alpha_ref_q16=round(drive*math.sin(phase)),
                          dalpha_ref_q16=round(drive*2*math.pi*.2*math.cos(phase)))
            ref = self.hub.traj_state['reference']
            self.assertAlmostEqual(ref['position_deg'], 0, delta=.03)
            self.assertAlmostEqual(ref['velocity_deg_s'], target/65536*180/math.pi*2*math.pi*.2, delta=.05)

    def test_zero_sine_and_legacy_vs_normalized_trim(self):
        for seq, (normalized, scale) in enumerate(((False, 399), (True, 103)), 1):
            self.readback(seq, mode=3, flags=(1 << 11) | (1 << 12) | ((1 << 14) if normalized else 0),
                          target_q16=0, effective_target_q16=0, trim_applied=35, alpha_ref_q16=0)
            ref = self.hub.traj_state['reference']
            self.assertAlmostEqual(ref['position_deg'], 35*360/1040)
            self.assertAlmostEqual(ref['control_position_deg'], 35*scale/65536*180/math.pi*4000/1040)
            self.assertEqual(ref['velocity_deg_s'], 0)
        self.readback(3, mode=3, flags=0)
        self.assertIsNone(self.hub.traj_state['reference']['position_deg'])

    def test_mode3_phase_comes_from_verified_board_flags(self):
        for seq, flags, phase in ((1, 0, 'returning'), (2, 1 << 11, 'ramping'),
                                  (3, (1 << 11) | (1 << 12), 'tracking')):
            self.readback(seq, mode=3, fsm=2, flags=flags | 1)
            self.assertEqual(self.hub.traj_state['phase'], phase)
        self.readback(4, mode=3, fsm=0, flags=(1 << 11) | (1 << 12))
        self.assertEqual(self.hub.traj_state['phase'], 'stopped')
        self.readback(5, mode=3, fsm=1, flags=1)
        self.assertEqual(self.hub.traj_state['phase'], 'balancing')
        self.readback(6, mode=3, fsm=3, flags=1)
        self.assertEqual(self.hub.traj_state['phase'], 'protected')
        self.readback(7, mode=0, flags=0)
        self.assertIsNone(self.hub.traj_state['phase'])

    def test_command_waits_for_matching_query_reply(self):
        self.readback(query_seq=10)
        self.hub.send_char_cmd("Z")
        self.assertEqual(self.hub.pending_query_seq, 11)
        self.readback(2, query_seq=10)
        self.assertIsNotNone(self.hub.pending_query_seq)
        self.readback(3, query_seq=11)
        self.assertIsNone(self.hub.pending_query_seq)
        self.assertEqual(self.hub.command_sent_at, 0)

    def test_overlapping_commands_wait_for_latest_query(self):
        self.readback(query_seq=10)
        self.hub.send_char_cmd("M")
        self.hub.send_char_cmd("Z")
        self.assertEqual(self.hub.pending_query_seq, 12)
        self.readback(2, query_seq=11)
        self.assertIsNotNone(self.hub.pending_query_seq)
        self.readback(3, query_seq=12)
        self.assertIsNone(self.hub.pending_query_seq)

    def test_unknown_protocol_version_is_rejected_even_with_valid_crc(self):
        raw = state_line()
        payload = bytearray.fromhex(raw.split()[1].split("*")[0])
        payload[1] = 2
        raw = f"[STATE] {payload.hex()}*{binascii.crc_hqx(payload, 0xFFFF):04X}"
        with self.assertRaises(ValueError):
            decode_state(raw)
        with self.assertRaises(ValueError):
            decode_state("[STATE] 0000*0000")

    def test_bad_crc_and_stale_frames_cannot_override_actual_state(self):
        self.readback(10, mode=2, uptime_ms=5000)
        corrupt = state_line(11, mode=3)
        self.hub._parse_and_dispatch(corrupt[:-1] + ("0" if corrupt[-1] != "0" else "1"))
        self.hub._parse_and_dispatch(state_line(9, mode=3, uptime_ms=4900))
        self.assertEqual(self.hub.traj_state["slot"], 2)
        self.assertEqual(self.hub.state_errors, 1)

    def test_reset_and_zero_epoch_are_read_back(self):
        self.readback(50, mode=2, uptime_ms=10000, zero_epoch=5)
        self.readback(1, mode=0, uptime_ms=200, zero_epoch=0)
        self.assertTrue(self.hub.board_state["reboot_detected"])
        self.assertEqual(self.hub.traj_state["slot"], 0)
        self.assertEqual(self.hub.board_state["zero_epoch"], 0)

    def test_full_precision_and_configured_vs_active_values(self):
        self.readback(k1=-38000, active_k1=-26000, zero_config=3196, zero_effective=3204)
        self.assertEqual(self.hub.current_params["K1"], -38000)
        self.assertEqual(self.hub.current_params["ZERO"], 3196)
        self.assertEqual(self.hub.board_state["active_k1"], -26000)
        before = dict(self.hub.current_params)
        self.hub.send_zero_0x02(3200)
        self.hub.send_params_0x01({"K1": -30000})
        self.assertEqual(self.hub.current_params, before)

    def test_invalid_values_and_failed_writes_do_not_change_state(self):
        for target in (float("nan"), float("inf"), -361, 361):
            self.assertFalse(self.hub.send_traj_0x04(target, 1024, 3, False)[0])
        self.assertEqual(self.sink.packets, [])
        self.readback(mode=2)
        before = dict(self.hub.traj_state)
        self.hub.ser = None
        self.assertFalse(self.hub.send_traj_0x04(90, 1024, 3, False)[0])
        self.assertEqual(self.hub.traj_state, before)

    def test_real_wire_capture_crc_and_rate(self):
        path = Path(__file__).resolve().parents[1] / "logs/board_state_initial_20261101.json"
        capture = json.loads(path.read_text())
        self.assertEqual(len(capture["states"]), 15)
        for raw, expected in zip(capture["raw"], capture["states"]):
            self.assertEqual(decode_state(raw), expected)
        self.assertEqual(binascii.crc_hqx(b"123456789", 0xFFFF), 0x29B1)

    def test_status_endpoint_preserves_confirmed_board_values(self):
        self.readback(mode=2, mode2_target_q16=51472)
        with patch.object(gui_tuner, "HUB", self.hub):
            server = ThreadingHTTPServer(("127.0.0.1", 0), gui_tuner.WorkbenchRequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                request = urllib.request.Request(url + "/api/traj", b'{"target_deg":90,"mode_sel":3}', {"Content-Type": "application/json"})
                with urllib.request.urlopen(request) as response:
                    self.assertTrue(json.load(response)["ok"])
                with urllib.request.urlopen(url + "/api/status") as response:
                    status = json.load(response)
                    self.assertAlmostEqual(status["trajectory"]["target_deg"], 45 * (4000.0 / 1040.0), places=2)
                    self.assertTrue(status["pending"])
                    self.assertEqual(status["board_state"]["mode"], 2)
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
