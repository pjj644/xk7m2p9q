# -*- coding: utf-8 -*-
"""
J280 FPGA High-Speed Binary UART Baud-Limit Sweep & Link Integrity Harness
==========================================================================
Phase 2 hardware stress test (kept safe offline until COM8/FPGA merge):
  - Sweeps candidate baud rates: 921600, 1000000, 1500000, 2000000, 2500000, 3000000
  - Keeps motor safely stopped ('E') throughout the entire test
  - Verifies:
      1. Binary 40B stream CRC16/CCITT-FALSE pass rate & 0 dropped `seq` packets
      2. Compact 8-byte `0x09` target echo accuracy (within ±0.25°)
      3. Compat 12-byte `0x04` target echo accuracy (within ±0.25°)
      4. `0xEA 0xAE` safe 0-word NN loader packet ACK (`nn_loader_rx_packets` +1, `nn_loader_chk_errors` +0)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Callable, Iterable

try:
    from tools.board_state_protocol import (
        BinaryFrameStreamParser,
        encode_target_0x04,
        encode_target_0x09,
    )
except ImportError:
    from board_state_protocol import (
        BinaryFrameStreamParser,
        encode_target_0x04,
        encode_target_0x09,
    )

DEFAULT_BAUDS = [921600, 1000000, 1500000, 2000000, 2500000, 3000000]


def build_dummy_nn_ping_packet(bank_id: int = 0) -> bytes:
    """Build a safe 0-word 0xEA 0xAE CMD_WRITE_CHUNK packet.

    This exercises the full RX bypass in `uart_cmd_rx` and checksum/ACK pipeline in
    `uart_weight_loader` (`nn_loader_rx_packets += 1`, `nn_loader_chk_errors += 0`)
    without writing any weight memory words.
    """
    hdr = bytes([0xEA, 0xAE, 0x10, bank_id & 0x01, 0x00, 0x00, 0x00, 0x00])
    chk = sum(hdr[2:]) & 0xFF
    return hdr + bytes([chk])


def _read_pkts(ser: Any, parser: BinaryFrameStreamParser, max_bytes: int = 4096) -> list[dict]:
    in_wait = getattr(ser, "in_waiting", 0)
    to_read = max(40, min(max_bytes, int(in_wait) if in_wait else 40))
    data = ser.read(to_read)
    if not data:
        return []
    return parser.feed(data)


def _wait_for_condition(
    ser: Any,
    parser: BinaryFrameStreamParser,
    predicate: Callable[[dict], bool],
    timeout_sec: float = 0.35,
) -> dict | None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        pkts = _read_pkts(ser, parser)
        for pkt in pkts:
            if predicate(pkt):
                return pkt
        if not pkts:
            time.sleep(0.002)
    return None


def test_baud_connection(
    ser: Any,
    baud: int,
    stream_duration_sec: float = 1.5,
    target_tol_deg: float = 0.25,
) -> dict[str, Any]:
    """Run stream integrity, 0x09/0x04 echo, and 0xEA 0xAE ACK checks on an open port."""
    if hasattr(ser, "reset_input_buffer"):
        ser.reset_input_buffer()

    parser = BinaryFrameStreamParser()

    # Keep motor explicitly stopped during link stress testing.
    ser.write(b"EEE")
    if hasattr(ser, "flush"):
        ser.flush()

    # Drain initial startup residue briefly before measuring stream quality cleanly.
    warmup_end = time.monotonic() + 0.08
    latest: dict | None = None
    while time.monotonic() < warmup_end:
        pkts = _read_pkts(ser, parser)
        if pkts:
            latest = pkts[-1]
        else:
            time.sleep(0.002)

    if latest is None:
        latest = _wait_for_condition(ser, parser, lambda _p: True, timeout_sec=0.8)

    if latest is None:
        return {
            "baud": baud,
            "pass": False,
            "reason": "no_telemetry_frames",
            "frames_ok": 0,
            "crc_errors": parser.crc_errors,
            "crc_pass_rate": 0.0,
            "dropped_packets": 0,
            "seq_gaps": 0,
            "effective_hz": 0.0,
            "cmd_0x09_ok": False,
            "cmd_0x04_ok": False,
            "nn_ack_ok": False,
        }

    # Ensure motor stopped if still armed.
    if latest["motor_en"]:
        ser.write(b"E0E0")
        if hasattr(ser, "flush"):
            ser.flush()

    # Phase 1: High-rate telemetry stream soak
    parser.reset()
    t_start = time.monotonic()
    t_end = t_start + stream_duration_sec
    first_uptime = None
    last_uptime = None
    frames_in_window = 0

    while time.monotonic() < t_end:
        pkts = _read_pkts(ser, parser)
        if not pkts:
            time.sleep(0.001)
            continue
        frames_in_window += len(pkts)
        if first_uptime is None:
            first_uptime = pkts[0]["uptime_ms"]
        last_uptime = pkts[-1]["uptime_ms"]
        latest = pkts[-1]
        if latest["motor_en"]:
            ser.write(b"E")

    elapsed = max(1e-6, time.monotonic() - t_start)
    total_attempts = parser.frames_ok + parser.crc_errors
    crc_pass_rate = (parser.frames_ok / total_attempts * 100.0) if total_attempts > 0 else 0.0
    effective_hz = frames_in_window / elapsed

    # Phase 2: Command 0x09 compact target echo (+45.0° -> -30.0° -> 0.0°)
    cmd_0x09_ok = True
    for deg in (45.0, -30.0, 0.0):
        ser.write(encode_target_0x09(deg))
        if hasattr(ser, "flush"):
            ser.flush()
        matched = _wait_for_condition(
            ser,
            parser,
            lambda p, d=deg: abs(p["target_deg"] - d) <= target_tol_deg,
            timeout_sec=0.30,
        )
        if matched is None:
            cmd_0x09_ok = False
            break
        latest = matched

    # Phase 3: Command 0x04 compat target echo (+90.0° -> 0.0°)
    cmd_0x04_ok = True
    for deg in (90.0, 0.0):
        ser.write(encode_target_0x04(deg))
        if hasattr(ser, "flush"):
            ser.flush()
        matched = _wait_for_condition(
            ser,
            parser,
            lambda p, d=deg: abs(p["target_deg"] - d) <= target_tol_deg,
            timeout_sec=0.30,
        )
        if matched is None:
            cmd_0x04_ok = False
            break
        latest = matched

    # Phase 4: 0xEA 0xAE dummy 0-word NN weight packet ACK
    base_rx = latest["nn_loader_rx_packets"]
    base_err = latest["nn_loader_chk_errors"]
    ser.write(build_dummy_nn_ping_packet(bank_id=0))
    if hasattr(ser, "flush"):
        ser.flush()
    ack_pkt = _wait_for_condition(
        ser,
        parser,
        lambda p: ((p["nn_loader_rx_packets"] - base_rx) & 0xFF) >= 1,
        timeout_sec=0.30,
    )
    nn_ack_ok = (
        ack_pkt is not None
        and ((ack_pkt["nn_loader_rx_packets"] - base_rx) & 0xFF) >= 1
        and ((ack_pkt["nn_loader_chk_errors"] - base_err) & 0xFF) == 0
    )

    passed = (
        frames_in_window >= 10
        and parser.crc_errors == 0
        and parser.dropped_packets == 0
        and cmd_0x09_ok
        and cmd_0x04_ok
        and nn_ack_ok
    )

    return {
        "baud": baud,
        "pass": passed,
        "reason": "ok" if passed else "check_failed",
        "frames_ok": parser.frames_ok,
        "stream_frames": frames_in_window,
        "crc_errors": parser.crc_errors,
        "crc_pass_rate": round(crc_pass_rate, 3),
        "dropped_packets": parser.dropped_packets,
        "seq_gaps": parser.seq_gaps,
        "effective_hz": round(effective_hz, 1),
        "uptime_span_ms": (last_uptime - first_uptime) if (first_uptime is not None and last_uptime is not None) else 0,
        "cmd_0x09_ok": cmd_0x09_ok,
        "cmd_0x04_ok": cmd_0x04_ok,
        "nn_ack_ok": nn_ack_ok,
    }


def run_baud_sweep(
    port: str = "COM8",
    bauds: Iterable[int] = DEFAULT_BAUDS,
    stream_duration_sec: float = 1.5,
    serial_opener: Callable[[str, int], Any] | None = None,
) -> list[dict[str, Any]]:
    """Sweep candidate baud rates and return per-baud diagnostics."""
    if serial_opener is None:
        import serial

        def _default_open(p: str, b: int):
            return serial.Serial(p, b, timeout=0.02)

        serial_opener = _default_open

    results: list[dict[str, Any]] = []
    for baud in bauds:
        try:
            ser = serial_opener(port, int(baud))
        except Exception as exc:
            results.append({
                "baud": int(baud),
                "pass": False,
                "reason": f"open_failed: {exc}",
                "frames_ok": 0,
                "crc_errors": 0,
                "crc_pass_rate": 0.0,
                "dropped_packets": 0,
                "seq_gaps": 0,
                "effective_hz": 0.0,
                "cmd_0x09_ok": False,
                "cmd_0x04_ok": False,
                "nn_ack_ok": False,
            })
            continue

        try:
            res = test_baud_connection(ser, int(baud), stream_duration_sec=stream_duration_sec)
            results.append(res)
        finally:
            try:
                ser.write(b"E")
            except Exception:
                pass
            if hasattr(ser, "close"):
                ser.close()
    return results


def print_sweep_report(results: list[dict[str, Any]]) -> None:
    print("=" * 96)
    print("  J280 UART Binary Link Baud-Limit Sweep Report")
    print("=" * 96)
    print(
        f"{'Baud':>9} | {'Result':<6} | {'Frames':>7} | {'Hz':>7} | "
        f"{'CRC%':>7} | {'Drops':>5} | {'0x09':>4} | {'0x04':>4} | {'NN_ACK':>6} | Notes"
    )
    print("-" * 96)
    max_pass = 0
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        if r["pass"] and r["baud"] > max_pass:
            max_pass = r["baud"]
        print(
            f"{r['baud']:>9d} | {status:<6} | {r['frames_ok']:>7d} | {r['effective_hz']:>7.1f} | "
            f"{r['crc_pass_rate']:>6.2f}% | {r['dropped_packets']:>5d} | "
            f"{('OK' if r['cmd_0x09_ok'] else 'ERR'):>4} | "
            f"{('OK' if r['cmd_0x04_ok'] else 'ERR'):>4} | "
            f"{('OK' if r['nn_ack_ok'] else 'ERR'):>6} | {r['reason']}"
        )
    print("-" * 96)
    if max_pass > 0:
        print(f"Max verified lossless baud: {max_pass} bps")
    else:
        print("No baud rate passed all criteria.")


def main() -> int:
    parser = argparse.ArgumentParser(description="J280 UART High-Speed Binary Baud-Limit Test")
    parser.add_argument("--port", default="COM8", help="Serial COM port (default COM8)")
    parser.add_argument(
        "--bauds",
        nargs="+",
        type=int,
        default=DEFAULT_BAUDS,
        help="List of baud rates to probe",
    )
    parser.add_argument("--duration", type=float, default=1.5, help="Stream soak duration per baud (s)")
    parser.add_argument("--json", action="store_true", help="Print JSON output after summary")
    args = parser.parse_args()

    results = run_baud_sweep(port=args.port, bauds=args.bauds, stream_duration_sec=args.duration)
    print_sweep_report(results)
    if args.json:
        print(json.dumps(results, indent=2))
    return 0 if any(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
