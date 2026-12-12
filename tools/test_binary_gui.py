# -*- coding: utf-8 -*-
"""Offline unit & integration test suite for 40B binary UART protocol and minimal NN GUI."""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import board_state_protocol as proto
from tools import gui_tuner
from tools import online_nn_tuner
from tools import hil_closed_loop_trainer
from tools import test_nn_bench
from tools import uart_baud_limit_test


class MockSerialPort:
    """Thread-safe in-memory mock serial port with optional scripted FPGA responder."""

    def __init__(self, port: str = "COM8", baudrate: int = 2_000_000, timeout: float = 0.02) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True
        self._rx = bytearray()
        self._rx_lock = threading.Lock()
        self.tx_history: list[bytes] = []
        self.on_write = None

    @property
    def in_waiting(self) -> int:
        with self._rx_lock:
            return len(self._rx)

    def push_rx(self, data: bytes) -> None:
        with self._rx_lock:
            self._rx.extend(data)

    def read(self, size: int = 1) -> bytes:
        deadline = time.monotonic() + (self.timeout or 0.01)
        while True:
            with self._rx_lock:
                if self._rx:
                    take = min(size, len(self._rx))
                    out = bytes(self._rx[:take])
                    del self._rx[:take]
                    return out
            if time.monotonic() >= deadline:
                return b""
            time.sleep(0.001)

    def write(self, data: bytes) -> int:
        raw = bytes(data)
        self.tx_history.append(raw)
        if self.on_write is not None:
            self.on_write(raw)
        return len(raw)

    def flush(self) -> None:
        return None

    def reset_input_buffer(self) -> None:
        with self._rx_lock:
            self._rx.clear()

    def close(self) -> None:
        self.is_open = False


class TestBinaryProtocol(unittest.TestCase):
    def test_crc16_ccitt_false_standard_vector(self) -> None:
        self.assertEqual(proto.crc16_ccitt_false(b"123456789"), 0x29B1)

    def test_encode_decode_roundtrip_and_signed_fields(self) -> None:
        target_q16 = proto.deg_to_ctrl_q16(-123.45)
        frame = proto.encode_binary_frame(
            fsm_state=2,
            motor_en=True,
            calib_done=True,
            soft_limit_err=True,
            nn_ctrl_enable=True,
            nn_active_bank=1,
            nn_safety_trip=False,
            seq=254,
            uptime_ms=0x12345678,
            theta_err_q16=-12345,
            dtheta_q16=-65536,
            pulse_count=-520,
            dalpha_q16=32768,
            target_alpha_q16=target_q16,
            pwm_duty=-14,
            raw_adc=2047,
            zero_eff=3196,
            nn_loader_rx_packets=42,
            nn_loader_chk_errors=1,
            key_sw_raw=0xA,
            zero_epoch_lo=0x7F,
        )
        self.assertEqual(len(frame), 40)
        self.assertEqual(frame[:2], b"\x5A\xA5")

        pkt = proto.decode_binary_frame(frame)
        self.assertIsNotNone(pkt)
        assert pkt is not None
        self.assertEqual(pkt["fsm_state"], 2)
        self.assertEqual(pkt["fsm_name"], "BALANCE")
        self.assertTrue(pkt["motor_en"])
        self.assertTrue(pkt["calib_done"])
        self.assertTrue(pkt["soft_limit_err"])
        self.assertTrue(pkt["nn_ctrl_enable"])
        self.assertEqual(pkt["nn_active_bank"], 1)
        self.assertFalse(pkt["nn_safety_trip"])
        self.assertEqual(pkt["seq"], 254)
        self.assertEqual(pkt["uptime_ms"], 0x12345678)
        self.assertEqual(pkt["theta_err_q16"], -12345)
        self.assertEqual(pkt["dtheta_q16"], -65536)
        self.assertEqual(pkt["pulse_count"], -520)
        self.assertAlmostEqual(pkt["alpha_deg"], -180.0, places=5)
        self.assertAlmostEqual(pkt["target_deg"], -123.45, delta=0.01)
        self.assertEqual(pkt["pwm_duty"], -14)
        self.assertTrue(pkt["stiction_locked"])
        self.assertEqual(pkt["raw_adc"], 2047)
        self.assertEqual(pkt["zero_eff"], 3196)
        self.assertEqual(pkt["nn_loader_rx_packets"], 42)
        self.assertEqual(pkt["nn_loader_chk_errors"], 1)
        self.assertEqual(pkt["key_sw_raw"], 0xA)
        self.assertEqual(pkt["zero_epoch_lo"], 0x7F)

        pkt_unlocked = proto.decode_binary_frame(proto.encode_binary_frame(pwm_duty=15))
        assert pkt_unlocked is not None
        self.assertFalse(pkt_unlocked["stiction_locked"])

    def test_false_sync_resync_and_seq_wrap(self) -> None:
        parser = proto.BinaryFrameStreamParser()
        f254 = proto.encode_binary_frame(seq=254, uptime_ms=10)
        f255 = proto.encode_binary_frame(seq=255, uptime_ms=11)
        f0 = proto.encode_binary_frame(seq=0, uptime_ms=12)
        f1 = proto.encode_binary_frame(seq=1, uptime_ms=13)

        # False 0x5A 0xA5 inside leading noise followed immediately by real frame split across reads!
        noise_with_false_hdr = b"\x00\x11\x5A\xA5\xDE\xAD\xBE"
        stream = noise_with_false_hdr + f254 + f255 + f0 + f1

        decoded = []
        # Feed odd-sized fragments including 1-byte chunks around header boundaries
        i = 0
        steps = [3, 1, 2, 1, 7, 19, 13, 5, 11, 200]
        si = 0
        while i < len(stream):
            step = steps[si % len(steps)]
            decoded.extend(parser.feed(stream[i : i + step]))
            i += step
            si += 1

        self.assertEqual([p["seq"] for p in decoded], [254, 255, 0, 1])
        self.assertEqual(parser.frames_ok, 4)
        self.assertGreaterEqual(parser.crc_errors, 1)  # False header rejected by CRC, then 1-byte slide caught f254
        self.assertEqual(parser.seq_gaps, 0)
        self.assertEqual(parser.dropped_packets, 0)

        # Sequence drop check
        f3 = proto.encode_binary_frame(seq=3, uptime_ms=15)
        decoded2 = parser.feed(f3)
        self.assertEqual(len(decoded2), 1)
        self.assertEqual(parser.seq_gaps, 1)
        self.assertEqual(parser.dropped_packets, 1)

    def test_target_and_zero_command_encoders(self) -> None:
        p9 = proto.encode_target_0x09(90.0)
        self.assertEqual(len(p9), 8)
        self.assertEqual(p9[:3], b"\xAA\x55\x09")
        self.assertEqual(p9[-1], sum(p9[2:7]) & 0xFF)

        p4 = proto.encode_target_0x04(-45.0, dur_ms=500, mode=2, flags=0)
        self.assertEqual(len(p4), 12)
        self.assertEqual(p4[:3], b"\xAA\x55\x04")
        self.assertEqual(p4[-1], sum(p4[2:11]) & 0xFF)

        p2 = proto.encode_zero_0x02(3196)
        self.assertEqual(len(p2), 6)
        self.assertEqual(p2[:3], b"\xAA\x55\x02")
        self.assertEqual(p2[-1], sum(p2[2:5]) & 0xFF)

    def test_legacy_decode_state_still_available(self) -> None:
        self.assertTrue(hasattr(proto, "decode_state"))
        self.assertTrue(hasattr(proto, "STATE_FIELDS"))
        self.assertTrue(hasattr(proto, "STATE_FIELDS_V2"))


class TestGuiServerAndMinimalUi(unittest.TestCase):
    def test_no_legacy_lqr_or_mode_clutter_in_ui(self) -> None:
        html = (ROOT / "tools" / "gui_tuner.html").read_text(encoding="utf-8")
        py = (ROOT / "tools" / "gui_tuner.py").read_text(encoding="utf-8")
        forbidden_patterns = [
            r"\bLQR\b",
            r"\bMode\s*[0-3]\b",
            r"\bsetMode\b",
            r"\bK[1-4]\b",
            r"\bPK[1-4]\b",
            r"\bKICK\b",
            r"\bCalBias\b",
            r"\bTrim\b",
        ]
        for label, text in [("gui_tuner.html", html), ("gui_tuner.py", py)]:
            for pat in forbidden_patterns:
                self.assertIsNone(
                    re.search(pat, text, flags=re.IGNORECASE),
                    msg=f"Forbidden pattern {pat!r} found in {label}",
                )
        self.assertIn('option value="3000000" selected', html)

    def test_http_sse_batched_1000hz_stream_and_commands(self) -> None:
        created_ports: list[MockSerialPort] = []

        def mock_factory(port: str, baud: int, timeout: float = 0.02) -> MockSerialPort:
            sp = MockSerialPort(port, baud, timeout)
            created_ports.append(sp)
            return sp

        backend = gui_tuner.GuiTelemetryBackend(serial_factory=mock_factory, sse_batch_interval_sec=0.025)
        server, be, url = gui_tuner.create_server(http_port=0, backend=backend)
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()

        try:
            # 1. GET /
            with urllib.request.urlopen(url) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                self.assertIn("J280 Furuta Neural Studio", body)

            # 2. POST /api/connect
            req = urllib.request.Request(
                f"{url}api/connect",
                data=json.dumps({"port": "COM8", "baud": 3000000}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(res["ok"])
                self.assertTrue(res["status"]["connected"])
                self.assertEqual(res["status"]["baud"], 3000000)

            sp = created_ports[0]

            # 3. Open SSE subscriber and push 1000 binary frames
            sse_resp = urllib.request.urlopen(f"{url}api/stream", timeout=5.0)
            sse_samples = 0
            sse_events = 0
            stop_sse = False

            def _read_sse() -> None:
                nonlocal sse_samples, sse_events
                while not stop_sse:
                    line = sse_resp.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", errors="ignore").strip()
                    if text.startswith("data: "):
                        obj = json.loads(text[6:])
                        sse_events += 1
                        sse_samples += len(obj.get("samples", []))
                        if sse_samples >= 1000:
                            break

            sse_thread = threading.Thread(target=_read_sse, daemon=True)
            sse_thread.start()
            time.sleep(0.05)

            frames_blob = bytearray()
            for k in range(1000):
                frames_blob.extend(
                    proto.encode_binary_frame(
                        seq=k & 0xFF,
                        uptime_ms=1000 + k,
                        theta_err_q16=k % 100,
                        pulse_count=260,
                        target_alpha_q16=proto.deg_to_ctrl_q16(90.0),
                        pwm_duty=5 if (k % 2 == 0) else -6,
                    )
                )
            # Deliver in realistic 20-frame (~800B) bursts
            for off in range(0, len(frames_blob), 800):
                sp.push_rx(bytes(frames_blob[off : off + 800]))
                time.sleep(0.002)

            sse_thread.join(timeout=2.5)
            stop_sse = True
            sse_resp.close()

            self.assertEqual(sse_samples, 1000)
            # Coalesced SSE events should be much smaller than 1000!
            self.assertLess(sse_events, 250)

            # 4. Status + target + commands + unsupported cmd rejection + CSV export
            with urllib.request.urlopen(f"{url}api/status") as resp:
                st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["frames_ok"], 1000)
                self.assertEqual(st["crc_errors"], 0)
                self.assertEqual(st["dropped_packets"], 0)
                self.assertTrue(st["latest"]["stiction_locked"])

            for endpoint, payload, expected_tx in [
                ("api/target", {"deg": -90.0, "proto": "0x09"}, proto.encode_target_0x09(-90.0)),
                ("api/target", {"deg": 120.0, "proto": "0x04"}, proto.encode_target_0x04(120.0)),
                ("api/cmd", {"cmd": "start"}, b"1"),
                ("api/cmd", {"cmd": "stop"}, b"E0"),
                ("api/cmd", {"cmd": "zero"}, b"Z"),
                ("api/cmd", {"cmd": "calib"}, b"C"),
            ]:
                r = urllib.request.Request(
                    f"{url}{endpoint}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(r) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertIn(expected_tx, sp.tx_history)

            # Reject removed mode commands cleanly
            bad_req = urllib.request.Request(
                f"{url}api/cmd",
                data=json.dumps({"cmd": "mode2"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 400)

            with urllib.request.urlopen(f"{url}api/export_csv") as resp:
                csv_text = resp.read().decode("utf-8")
                rows = list(csv.reader(io.StringIO(csv_text)))
                self.assertEqual(len(rows), 1001)  # header + 1000 frames

            req_disc = urllib.request.Request(f"{url}api/disconnect", data=b"{}", method="POST")
            with urllib.request.urlopen(req_disc) as resp:
                self.assertFalse(json.loads(resp.read().decode("utf-8"))["status"]["connected"])
        finally:
            be.disconnect()
            server.shutdown()
            server.server_close()


class TestOnlineTunerAndBaudSweep(unittest.TestCase):
    def test_online_tuner_binary_ingest_and_ack(self) -> None:
        bridge = online_nn_tuner.HardwareTelemetryBridge(port="COM8")
        self.assertEqual(bridge.baudrate, 3_000_000)

        sp = MockSerialPort("COM8", 3_000_000)
        bridge.ser = sp
        rx_cnt = 255

        def _on_tx(raw: bytes) -> None:
            nonlocal rx_cnt
            if raw.startswith(b"\xEA\xAE\x10"):
                rx_cnt = (rx_cnt + 1) & 0xFF
                ack_frame = proto.encode_binary_frame(
                    seq=rx_cnt,
                    uptime_ms=2000 + rx_cnt,
                    nn_loader_rx_packets=rx_cnt,
                    nn_loader_chk_errors=0,
                    pwm_duty=7,
                )
                bridge.ingest_bytes(ack_frame)

        sp.on_write = _on_tx

        now = time.time()
        for k in range(10):
            f = proto.encode_binary_frame(
                fsm_state=2,
                nn_ctrl_enable=True,
                seq=k,
                uptime_ms=1000 + k * 60,
                pulse_count=100,
                pwm_duty=-10,
                nn_loader_rx_packets=rx_cnt,
            )
            bridge.ingest_bytes(f, now=now - 0.5 + k * 0.05)

        st = bridge.get_stats(window_sec=2.0)
        self.assertEqual(st["source"], "BIN40")
        self.assertEqual(st["quiet_pct"], 100.0)
        self.assertEqual(st["nn_loader_rx_packets"], 255)

        ok = bridge.upload_layer(bank_id=1, layer_id=online_nn_tuner.LAYER_FC1_B, data_words=[-32] * 32)
        self.assertTrue(ok)
        self.assertEqual(bridge.latest_state["nn_loader_rx_packets"], 0)

    def test_baud_limit_harness_mock_sweep(self) -> None:
        def _fake_open(port: str, baud: int) -> MockSerialPort:
            sp = MockSerialPort(port, baud, timeout=0.01)
            state = {
                "seq": 0,
                "target_q16": 0,
                "motor_en": False,
                "rx_pkts": 0,
                "chk_errs": 0,
                "stop": False,
            }

            def _tx_handler(raw: bytes) -> None:
                i = 0
                while i < len(raw):
                    if raw[i : i + 3] == b"\xAA\x55\x09" and i + 8 <= len(raw):
                        tq16 = int.from_bytes(raw[i + 3 : i + 7], "big", signed=True)
                        chk = sum(raw[i + 2 : i + 7]) & 0xFF
                        if chk == raw[i + 7]:
                            state["target_q16"] = tq16
                        i += 8
                    elif raw[i : i + 3] == b"\xAA\x55\x04" and i + 12 <= len(raw):
                        tq16 = int.from_bytes(raw[i + 3 : i + 7], "big", signed=True)
                        chk = sum(raw[i + 2 : i + 11]) & 0xFF
                        if chk == raw[i + 11]:
                            state["target_q16"] = tq16
                        i += 12
                    elif raw[i : i + 3] == b"\xEA\xAE\x10" and i + 9 <= len(raw):
                        chk = sum(raw[i + 2 : i + 8]) & 0xFF
                        if chk == raw[i + 8]:
                            state["rx_pkts"] = (state["rx_pkts"] + 1) & 0xFF
                        else:
                            state["chk_errs"] = (state["chk_errs"] + 1) & 0xFF
                        i += 9
                    else:
                        if raw[i : i + 1] in (b"E", b"e", b"0"):
                            state["motor_en"] = False
                        i += 1

            sp.on_write = _tx_handler

            def _stream_bg() -> None:
                t0 = time.monotonic()
                while sp.is_open and not state["stop"]:
                    f = proto.encode_binary_frame(
                        fsm_state=0,
                        motor_en=state["motor_en"],
                        seq=state["seq"] & 0xFF,
                        uptime_ms=int((time.monotonic() - t0) * 1000.0),
                        target_alpha_q16=state["target_q16"],
                        nn_loader_rx_packets=state["rx_pkts"],
                        nn_loader_chk_errors=state["chk_errs"],
                    )
                    sp.push_rx(f)
                    state["seq"] = (state["seq"] + 1) & 0xFF
                    time.sleep(0.002)

            threading.Thread(target=_stream_bg, daemon=True).start()
            return sp

        bauds = [921600, 1000000, 1500000, 2000000, 2500000, 3000000]
        results = uart_baud_limit_test.run_baud_sweep(
            port="COM8",
            bauds=bauds,
            stream_duration_sec=0.10,
            serial_opener=_fake_open,
        )
        self.assertEqual(len(results), len(bauds))
        for r in results:
            self.assertTrue(r["pass"], msg=f"Baud {r['baud']} failed: {r}")
            self.assertEqual(r["crc_errors"], 0)
            self.assertEqual(r["dropped_packets"], 0)
            self.assertTrue(r["cmd_0x09_ok"])
            self.assertTrue(r["cmd_0x04_ok"])
            self.assertTrue(r["nn_ack_ok"])

    def test_benchmark_metrics_calculation(self) -> None:
        recs = [
            {
                "time": 0.1 * i,
                "fsm_state": 2,
                "theta_deg": 0.2 if i % 2 == 0 else -0.2,
                "alpha_deg": 90.0,
                "target_deg": 90.0,
                "pwm_duty": 10 if i < 8 else 20,
            }
            for i in range(10)
        ]
        m = test_nn_bench.compute_benchmark_metrics(recs, duration_sec=1.0)
        self.assertAlmostEqual(m["bal_duration"], 0.9, places=4)
        self.assertAlmostEqual(m["stiction_lock_pct"], 80.0, places=2)

    def test_hil_closed_loop_trainer_self_test(self) -> None:
        """Verify Step 4 HIL closed loop trainer 6,041-word chunking, metrics, and loopback."""
        ok = hil_closed_loop_trainer.run_self_test()
        self.assertTrue(ok)
        pkt = hil_closed_loop_trainer.build_chunk_packet(1, 0, 6040, [-128, 32767, -32768])
        self.assertEqual(len(pkt), 8 + 6 + 1)
        self.assertEqual(pkt[-1], sum(pkt[2:-1]) & 0xFF)


if __name__ == "__main__":
    unittest.main(verbosity=2)
