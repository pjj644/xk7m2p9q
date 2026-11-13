# -*- coding: utf-8 -*-
"""
J280 Furuta Pendulum Neural Control Minimal GUI Backend
=======================================================
High-speed (up to 1000Hz @ 3Mbps) 40-byte binary UART bridge + HTTP/SSE studio server.
Provides batched SSE streaming (~50Hz batches) so browser canvas rendering stays at
60fps without UI freeze, plus target angle control, basic hardware commands, and CSV export.
"""

from __future__ import annotations

import argparse
import collections
import csv
import http.server
import io
import json
import math
import os
import queue
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

import serial
import serial.tools.list_ports

try:
    from tools.board_state_protocol import (
        BinaryFrameStreamParser,
        STICTION_PWM_THRESHOLD,
        deg_to_ctrl_q16,
        encode_binary_frame,
        encode_target_0x04,
        encode_target_0x09,
    )
except ImportError:
    from board_state_protocol import (
        BinaryFrameStreamParser,
        STICTION_PWM_THRESHOLD,
        deg_to_ctrl_q16,
        encode_binary_frame,
        encode_target_0x04,
        encode_target_0x09,
    )

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "gui_tuner.html"

DEFAULT_COM_PORT = "COM8"
DEFAULT_BAUD = 3_000_000
ALLOWED_BAUDS = [3_000_000, 2_500_000, 2_000_000, 1_500_000, 1_000_000, 921_600, 460_800, 115_200]

CMD_BYTE_MAP = {
    "start": b"1",
    "stop": b"E0",
    "estop": b"E0",
    "zero": b"Z",
    "calib": b"C",
    "1": b"1",
    "0": b"E0",
    "e": b"E0",
    "z": b"Z",
    "c": b"C",
    "v": b"V",
}


def _compact_sample(pkt: dict[str, Any]) -> dict[str, Any]:
    return {
        "uptime_ms": pkt["uptime_ms"],
        "seq": pkt["seq"],
        "theta_deg": round(pkt["theta_deg"], 3),
        "dtheta_deg_s": round(pkt["dtheta_deg_s"], 2),
        "alpha_deg": round(pkt["alpha_deg"], 3),
        "dalpha_deg_s": round(pkt["dalpha_deg_s"], 2),
        "target_deg": round(pkt["target_deg"], 3),
        "pwm_duty": pkt["pwm_duty"],
        "stiction_locked": pkt["stiction_locked"],
        "fsm_state": pkt["fsm_state"],
        "fsm_name": pkt["fsm_name"],
        "motor_en": pkt["motor_en"],
        "calib_done": pkt["calib_done"],
        "soft_limit_err": pkt["soft_limit_err"],
        "raw_adc": pkt["raw_adc"],
        "zero_eff": pkt["zero_eff"],
    }


class GuiTelemetryBackend:
    """Thread-safe serial binary bridge with batched SSE subscriber fan-out."""

    def __init__(
        self,
        serial_factory: Any = None,
        sse_batch_interval_sec: float = 0.02,
    ) -> None:
        self._serial_factory = serial_factory or serial.Serial
        self._sse_batch_interval = max(0.01, float(sse_batch_interval_sec))

        self._state_lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._ser: Any = None
        self._rx_thread: threading.Thread | None = None
        self._demo_thread: threading.Thread | None = None
        self._running = False
        self._demo_mode = False

        self.port = DEFAULT_COM_PORT
        self.baud = DEFAULT_BAUD
        self.parser = BinaryFrameStreamParser()
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=30000)
        self.latest: dict[str, Any] | None = None
        self.commanded_target_deg = 0.0

        # Sample-rate estimator
        self._rate_window: collections.deque[tuple[float, int]] = collections.deque(maxlen=200)
        self.sample_hz = 0.0

        # Per-client SSE pending sample lists + condition/queue notification
        self._sub_lock = threading.Lock()
        self._subscribers: dict[int, queue.Queue[list[dict[str, Any]]]] = {}
        self._next_sub_id = 1

    @property
    def connected(self) -> bool:
        with self._state_lock:
            if self._demo_mode:
                return True
            return self._ser is not None and bool(getattr(self._ser, "is_open", True))

    def list_ports(self) -> list[dict[str, str]]:
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append({
                "device": p.device,
                "description": p.description or p.device,
            })
        return ports

    def connect(self, port: str = DEFAULT_COM_PORT, baud: int = DEFAULT_BAUD) -> dict[str, Any]:
        self.disconnect()
        port_clean = (port or DEFAULT_COM_PORT).strip()
        baud_int = int(baud)
        ser = self._serial_factory(port_clean, baud_int, timeout=0.02)
        if hasattr(ser, "reset_input_buffer"):
            ser.reset_input_buffer()

        with self._state_lock:
            self.port = port_clean
            self.baud = baud_int
            self._ser = ser
            self._demo_mode = False
            self.parser.reset()
            self._rate_window.clear()
            self.sample_hz = 0.0
            self._running = True

        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()
        return self.get_status()

    def start_demo_stream(self, hz: float = 200.0) -> None:
        """Start an offline synthetic 40B binary stream for UI demonstration."""
        self.disconnect()
        with self._state_lock:
            self.port = "DEMO"
            self.baud = DEFAULT_BAUD
            self._demo_mode = True
            self.parser.reset()
            self._rate_window.clear()
            self._running = True

        def _demo_worker() -> None:
            seq = 0
            t0 = time.monotonic()
            dt = 1.0 / max(20.0, hz)
            alpha = 0.0
            while self._running and self._demo_mode:
                now = time.monotonic() - t0
                tgt = self.commanded_target_deg
                # Smooth underdamped arm approach with stiction lock once settled
                err = tgt - alpha
                if abs(err) > 0.35:
                    alpha += err * min(1.0, dt * 6.0)
                    pwm = int(max(-450, min(450, err * 9.0)))
                    theta_deg = max(-4.0, min(4.0, -err * 0.05 * math.cos(now * 7.0)))
                else:
                    pwm = int(round(6.0 * math.sin(now * 2.5)))  # Inside [-14, +14] lock band
                    theta_deg = 0.18 * math.sin(now * 4.0)

                theta_q16 = int(round(math.radians(theta_deg) * 65536.0))
                pulse_cnt = int(round(alpha * (1040.0 / 360.0)))
                frame = encode_binary_frame(
                    fsm_state=2,
                    motor_en=True,
                    calib_done=True,
                    soft_limit_err=False,
                    nn_ctrl_enable=True,
                    nn_active_bank=0,
                    nn_safety_trip=False,
                    seq=seq & 0xFF,
                    uptime_ms=int(now * 1000.0),
                    theta_err_q16=theta_q16,
                    dtheta_q16=0,
                    pulse_count=pulse_cnt,
                    dalpha_q16=0,
                    target_alpha_q16=deg_to_ctrl_q16(tgt),
                    pwm_duty=pwm,
                    raw_adc=2048,
                    zero_eff=2048,
                )
                self.ingest_bytes(frame)
                seq = (seq + 1) & 0xFF
                time.sleep(dt)

        self._demo_thread = threading.Thread(target=_demo_worker, daemon=True)
        self._demo_thread.start()

    def disconnect(self) -> dict[str, Any]:
        self._running = False
        self._demo_mode = False
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.5)
        if self._demo_thread and self._demo_thread.is_alive():
            self._demo_thread.join(timeout=0.5)
        with self._state_lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
            self._rx_thread = None
            self._demo_thread = None
            self.sample_hz = 0.0
        return self.get_status()

    def write_bytes(self, data: bytes) -> bool:
        with self._tx_lock:
            ser = self._ser
            if ser is not None and getattr(ser, "is_open", True):
                ser.write(data)
                if hasattr(ser, "flush"):
                    ser.flush()
                return True
            if self._demo_mode:
                return True
            return False

    def send_command(self, cmd: str) -> dict[str, Any]:
        key = str(cmd or "").strip().lower()
        payload = CMD_BYTE_MAP.get(key)
        if payload is None:
            raise ValueError(f"Unsupported command: {cmd!r}")
        ok = self.write_bytes(payload)
        return {"ok": ok, "cmd": key}

    def set_target_deg(self, deg: float, proto: str = "0x09") -> dict[str, Any]:
        clamped = max(-360.0, min(360.0, float(deg)))
        self.commanded_target_deg = clamped
        if proto == "0x04":
            pkt = encode_target_0x04(clamped)
        else:
            pkt = encode_target_0x09(clamped)
        ok = self.write_bytes(pkt)
        return {
            "ok": ok,
            "target_deg": clamped,
            "target_q16": deg_to_ctrl_q16(clamped),
            "proto": proto,
        }

    def clear_history(self) -> None:
        with self._state_lock:
            self.history.clear()

    def export_csv_text(self) -> str:
        with self._state_lock:
            rows = list(self.history)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "uptime_ms",
            "seq",
            "theta_deg",
            "dtheta_deg_s",
            "alpha_deg",
            "dalpha_deg_s",
            "target_deg",
            "pwm_duty",
            "stiction_locked",
            "fsm_state",
            "fsm_name",
            "motor_en",
            "calib_done",
            "soft_limit_err",
            "raw_adc",
            "zero_eff",
        ])
        for r in rows:
            writer.writerow([
                r["uptime_ms"],
                r["seq"],
                r["theta_deg"],
                r["dtheta_deg_s"],
                r["alpha_deg"],
                r["dalpha_deg_s"],
                r["target_deg"],
                r["pwm_duty"],
                1 if r["stiction_locked"] else 0,
                r["fsm_state"],
                r["fsm_name"],
                1 if r["motor_en"] else 0,
                1 if r["calib_done"] else 0,
                1 if r["soft_limit_err"] else 0,
                r["raw_adc"],
                r["zero_eff"],
            ])
        return buf.getvalue()

    def ingest_bytes(self, data: bytes) -> int:
        """Feed raw 40-byte binary UART bytes, update buffers, and notify SSE clients."""
        if not data:
            return 0
        pkts = self.parser.feed(data)
        if not pkts:
            return 0

        now = time.monotonic()
        compact = [_compact_sample(p) for p in pkts]

        with self._state_lock:
            for s in compact:
                self.history.append(s)
            self.latest = compact[-1]
            self._rate_window.append((now, len(compact)))
            while self._rate_window and now - self._rate_window[0][0] > 1.0:
                self._rate_window.popleft()
            if len(self._rate_window) >= 2:
                span = max(0.05, self._rate_window[-1][0] - self._rate_window[0][0])
                total = sum(c for _, c in self._rate_window)
                self.sample_hz = round(total / span, 1)
            else:
                self.sample_hz = float(len(compact))

        with self._sub_lock:
            for q in self._subscribers.values():
                try:
                    q.put_nowait(compact)
                except queue.Full:
                    # Drop oldest unread chunk on slow browser tab to remain real-time.
                    try:
                        q.get_nowait()
                        q.put_nowait(compact)
                    except queue.Empty:
                        pass
        return len(compact)

    def _rx_loop(self) -> None:
        while self._running:
            try:
                ser = self._ser
                if ser is None:
                    break
                in_wait = getattr(ser, "in_waiting", 0)
                to_read = max(40, min(4096, int(in_wait) if in_wait else 40))
                data = ser.read(to_read)
                if data:
                    self.ingest_bytes(data)
            except Exception:
                if self._running:
                    time.sleep(0.02)

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            latest = dict(self.latest) if self.latest is not None else None
            return {
                "connected": self._demo_mode or (self._ser is not None and bool(getattr(self._ser, "is_open", True))),
                "demo": self._demo_mode,
                "port": self.port,
                "baud": self.baud,
                "sample_hz": self.sample_hz,
                "frames_ok": self.parser.frames_ok,
                "crc_errors": self.parser.crc_errors,
                "dropped_packets": self.parser.dropped_packets,
                "seq_gaps": self.parser.seq_gaps,
                "stiction_threshold": STICTION_PWM_THRESHOLD,
                "commanded_target_deg": self.commanded_target_deg,
                "latest": latest,
            }

    def subscribe(self) -> tuple[int, queue.Queue[list[dict[str, Any]]]]:
        q: queue.Queue[list[dict[str, Any]]] = queue.Queue(maxsize=256)
        with self._sub_lock:
            sid = self._next_sub_id
            self._next_sub_id += 1
            self._subscribers[sid] = q
        return sid, q

    def unsubscribe(self, sid: int) -> None:
        with self._sub_lock:
            self._subscribers.pop(sid, None)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)):
            return
        super().handle_error(request, client_address)


def make_handler(backend: GuiTelemetryBackend) -> type[http.server.BaseHTTPRequestHandler]:
    """Bind a GuiTelemetryBackend instance to an HTTP request handler class."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if not raw:
                return {}
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                if not HTML_PATH.exists():
                    self._send_json(404, {"error": "gui_tuner.html not found"})
                    return
                body = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/ports":
                self._send_json(200, {"ports": backend.list_ports(), "bauds": ALLOWED_BAUDS})
                return

            if path == "/api/status":
                self._send_json(200, backend.get_status())
                return

            if path == "/api/export_csv":
                csv_bytes = backend.export_csv_text().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="furuta_nn_telemetry.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(csv_bytes)
                return

            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                sid, q = backend.subscribe()
                try:
                    # Immediate initial snapshot
                    init_pkt = {"status": backend.get_status(), "samples": []}
                    self.wfile.write(f"data: {json.dumps(init_pkt)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                    last_heartbeat = time.monotonic()
                    batch_interval = backend._sse_batch_interval
                    while True:
                        batch: list[dict[str, Any]] = []
                        try:
                            first = q.get(timeout=batch_interval)
                            batch.extend(first)
                            # Coalesce everything currently queued into one batched SSE frame (~50Hz cap).
                            while len(batch) < 128:
                                try:
                                    batch.extend(q.get_nowait())
                                except queue.Empty:
                                    break
                        except queue.Empty:
                            pass

                        now = time.monotonic()
                        if batch or (now - last_heartbeat >= 0.35):
                            last_heartbeat = now
                            msg = {"status": backend.get_status(), "samples": batch}
                            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    backend.unsubscribe(sid)
                return

            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/connect":
                port = str(body.get("port", DEFAULT_COM_PORT))
                baud = int(body.get("baud", DEFAULT_BAUD))
                try:
                    st = backend.connect(port=port, baud=baud)
                    self._send_json(200, {"ok": True, "status": st})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if path == "/api/disconnect":
                st = backend.disconnect()
                self._send_json(200, {"ok": True, "status": st})
                return

            if path == "/api/cmd":
                cmd = body.get("cmd", "")
                try:
                    res = backend.send_command(cmd)
                    self._send_json(200, res)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if path == "/api/target":
                try:
                    deg = float(body["deg"])
                    proto = str(body.get("proto", "0x09"))
                    res = backend.set_target_deg(deg, proto=proto)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if path == "/api/clear":
                backend.clear_history()
                self._send_json(200, {"ok": True})
                return

            self._send_json(404, {"error": f"Unknown path: {path}"})

    return Handler


def find_free_port(start: int = 8765) -> int:
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def open_app_window(url: str) -> None:
    """Launch GUI in Edge/Chrome --app mode when available, else default browser."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            try:
                subprocess.Popen([exe, f"--app={url}"])
                return
            except Exception:
                pass
    webbrowser.open(url)


def create_server(
    http_port: int = 0,
    backend: GuiTelemetryBackend | None = None,
) -> tuple[ThreadingHTTPServer, GuiTelemetryBackend, str]:
    be = backend or GuiTelemetryBackend()
    handler_cls = make_handler(be)
    server = ThreadingHTTPServer(("127.0.0.1", http_port), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    return server, be, url


def main() -> int:
    parser = argparse.ArgumentParser(description="J280 Furuta NN Minimal GUI Studio")
    parser.add_argument("--port", default=DEFAULT_COM_PORT, help="Default COM port (COM8)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Default baud (3000000)")
    parser.add_argument("--http-port", type=int, default=8765, help="Local HTTP port")
    parser.add_argument("--auto-connect", action="store_true", help="Connect to --port on launch")
    parser.add_argument("--demo", action="store_true", help="Run synthetic 200Hz demo stream")
    parser.add_argument("--no-browser", action="store_true", help="Do not launch browser window")
    args = parser.parse_args()

    http_port = find_free_port(args.http_port)
    server, backend, url = create_server(http_port=http_port)
    backend.port = args.port
    backend.baud = args.baud

    if args.demo:
        backend.start_demo_stream()
    elif args.auto_connect:
        try:
            backend.connect(args.port, args.baud)
        except Exception as exc:
            print(f"[WARN] Auto-connect failed: {exc}")

    print("=" * 64)
    print(f"  J280 NN Minimal GUI Studio -> {url}")
    print(f"  Default Serial: {args.port} @ {args.baud} bps (40B Binary)")
    print("=" * 64)

    if not args.no_browser:
        threading.Timer(0.25, lambda: open_app_window(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GUI studio...")
    finally:
        backend.disconnect()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
