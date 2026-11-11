"""Guarded Mode 2 hardware trial using ordinary ASCII telemetry only."""
import argparse
import json
import math
import re
import statistics
import struct
import time
from pathlib import Path

import serial
import serial.tools.list_ports

PATTERN = re.compile(
    r"S=(\d+)\s+EN=(\d+)\s+CA=(\d+)\s+LM=(\d+).*?"
    r"ADC=(\d+)\s+ZR=(\d+).*?PLS=([+-]?\d+)\s+PWM=([+-]?\d+).*?"
    r"PK1=([+-]?\d+)\s+PK2=([+-]?\d+)\s+PK3=([+-]?\d+)\s+PK4=([+-]?\d+).*?"
    r"DBG:FL=([0-9A-Fa-f]+)"
)
FIELDS = ("state", "en", "cal", "limit", "adc", "zero", "pulses", "pwm",
          "pk1", "pk2", "pk3", "pk4", "flags")


def pole(adc, zero):
    return ((adc - zero + 2048) % 4096 - 2048) * 360 / 4096


def summarize(data):
    if not data:
        return None
    errors = [f["angle"] - f["target"] for f in data]
    return {
        "samples": len(data), "interval_s": [data[0]["phase_t"], data[-1]["phase_t"]],
        "actual_range_deg": [min(f["angle"] for f in data), max(f["angle"] for f in data)],
        "error_range_deg": [min(errors), max(errors)],
        "mean_error_deg": statistics.mean(errors),
        "rms_error_deg": math.sqrt(statistics.mean(e * e for e in errors)),
        "std_error_deg": statistics.pstdev(errors),
        "pole_peak_deg": max(abs(f["pole"]) for f in data),
        "pwm_rms": math.sqrt(statistics.mean(f["pwm"] ** 2 for f in data)),
        "pwm_peak": max(abs(f["pwm"]) for f in data),
        "locked_samples": sum(bool(f["flags"] & 2) for f in data),
        "effective_zero_range": [min(f["zero"] for f in data), max(f["zero"] for f in data)],
        "pk_mean": {k: statistics.mean(f[k] for f in data) for k in FIELDS[8:12]},
        "pk_rms": {k: math.sqrt(statistics.mean(f[k] ** 2 for f in data)) for k in FIELDS[8:12]},
    }


class Trial:
    def __init__(self, args):
        self.args = args
        ports = [p.device for p in serial.tools.list_ports.comports() if "CH340" in p.description]
        port = args.port or (ports[0] if len(ports) == 1 else None)
        if not port:
            raise RuntimeError("Specify a port; CH340 inventory: " + str(ports))
        self.ser = serial.Serial(port=None, baudrate=115200, timeout=.1)
        self.ser.port, self.ser.dtr, self.ser.rts = port, False, False
        self.rows, self.commands, self.phases = [], [], []
        self.buffer = b""
        self.last = None
        self.origin = self.last_fast = time.monotonic()
        self.phase, self.phase_start, self.target = "prepare", self.origin, 0
        self.started = self.stopped = False

    def send(self, data, label):
        self.ser.write(data)
        self.ser.flush()
        self.commands.append({"t": time.monotonic() - self.origin, "label": label, "hex": data.hex()})
        print("COMMAND", label, flush=True)

    def trajectory(self, mode, target=0):
        q16 = round(math.radians(target) * 65536 * .26) if mode == 3 else 0
        payload = struct.pack(">iHBB", q16, 1024, mode, 0)
        self.send(b"\xaa\x55\x04" + payload + bytes([(4 + sum(payload)) & 255]),
                  "mode_sel=%d physical_target=%g Q16=%d" % (mode, target, q16))

    def read(self):
        self.buffer += self.ser.read(self.ser.in_waiting or 1)
        frames = []
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            if not line.startswith(b"S="):
                continue
            raw = line.decode("ascii", errors="replace").strip()
            match = PATTERN.search(raw)
            if not match:
                raise RuntimeError("Ordinary telemetry malformed: " + raw)
            values = [int(x) for x in match.groups()[:-1]] + [int(match.group(13), 16)]
            f = dict(zip(FIELDS, values))
            now = self.last_fast = time.monotonic()
            f.update(t=now - self.origin, phase=self.phase, phase_t=now - self.phase_start,
                     target=self.target, angle=f["pulses"] * 360 / 1040,
                     pole=pole(f["adc"], 3196), raw=raw)
            self.last = f
            self.rows.append(f)
            frames.append(f)
        return frames

    def wait(self, predicate, seconds, label):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for f in self.read():
                if predicate(f):
                    return f
        raise RuntimeError("Timeout: " + label)

    def drain(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.read()

    def safety(self, f):
        if not f["en"] or f["state"] == 3 or f["limit"]:
            raise RuntimeError("Board stopped or protection activated")
        if abs(f["pulses"]) > 1040:
            raise RuntimeError("Arm exceeded one turn from prestart zero")
        if f["state"] == 2:
            limit = 12 if self.phase == "swingup" or f["phase_t"] < 4 else 8
            if max(abs(f["pole"]), abs(pole(f["adc"], f["zero"]))) > limit:
                raise RuntimeError("Sampled pole %.3f deg exceeded %d deg protection" % (f["pole"], limit))

    def phase_data(self, label, lo, hi):
        return [f for f in self.rows if f["phase"] == label and f["state"] == 2 and f["en"]
                and lo <= f["phase_t"] < hi]

    def observe(self, label, target, seconds):
        self.phase, self.target, self.phase_start = label, target, time.monotonic()
        self.phases.append(label)
        end, next_print = self.phase_start + seconds, 0
        while time.monotonic() < end:
            for f in self.read():
                self.safety(f)
            if time.monotonic() - self.last_fast > 1.5:
                raise RuntimeError("Ordinary telemetry timeout")
            age = time.monotonic() - self.phase_start
            if self.last and age >= next_print:
                f = self.last
                print("SAMPLE", label, "t", round(age, 1), "arm", round(f["angle"], 2),
                      "pole", round(f["pole"], 2), "pwm", f["pwm"], flush=True)
                next_print += 5
        print("PHASE_RESULT", label, json.dumps(summarize(self.phase_data(label, 4, seconds))), flush=True)

    def run(self):
        error = None
        try:
            self.ser.open()
            self.wait(lambda f: f["state"] == 0 and not f["en"] and f["pwm"] == 0, 3, "board stopped")
            # Z changes the target in Mode 2. Select Mode 0 ONLY while stopped
            # for encoder zeroing, then select Mode 2 BEFORE starting the motor.
            self.trajectory(0)
            self.drain(.3)
            self.send(b"Z", "encoder zero before starting")
            self.wait(lambda f: f["state"] == 0 and not f["en"] and abs(f["pulses"]) <= 1,
                      3, "prestart zero")
            self.trajectory(3, self.args.target)
            self.drain(.3)
            self.phase, self.phase_start, self.target = "swingup", time.monotonic(), self.args.target
            self.started = True
            self.send(b"1", "start directly in Mode 2")
            # A frame already being serialized can still describe the stopped
            # state. Arm protection after the first motor-enabled response.
            first = self.wait(lambda f: bool(f["en"]) or f["state"] == 3 or bool(f["limit"]),
                              2, "motor enable acknowledgement")
            self.safety(first)
            end = time.monotonic() + 35
            while time.monotonic() < end:
                for f in self.read():
                    self.safety(f)
                if self.last and self.last["state"] == 2 and self.last["en"]:
                    break
                if time.monotonic() - self.last_fast > 1.5:
                    raise RuntimeError("Swingup telemetry timeout")
            else:
                raise RuntimeError("Balance capture timeout")
            print("CAPTURE_SECONDS", round(time.monotonic() - self.phase_start, 3), flush=True)
            self.observe("initial_hold", self.args.target, self.args.seconds)
            late = summarize(self.phase_data("initial_hold", self.args.seconds - 10, self.args.seconds))
            early = summarize(self.phase_data("initial_hold", 5, 15))
            quiet = (late and early and max(abs(x) for x in late["error_range_deg"]) <= 5
                     and late["pole_peak_deg"] <= 5
                     and late["rms_error_deg"] <= max(2, .8 * early["rms_error_deg"]))
            print("COMPARISON_GATE", bool(quiet), flush=True)
            if self.args.compare and quiet:
                for target in (10, -10, 0):
                    self.trajectory(3, target)
                    label = "target_%+g" % target
                    self.observe(label, target, 15)
                    summary = summarize(self.phase_data(label, 10, 15))
                    if (not summary or summary["pole_peak_deg"] > 5
                            or max(abs(x) for x in summary["error_range_deg"]) > 10):
                        break
        except BaseException as exc:
            error = repr(exc)
            print("TEST_ERROR", error, flush=True)
        finally:
            if self.ser.is_open:
                try:
                    if self.started:
                        self.phase, self.phase_start = "stopping", time.monotonic()
                        self.send(b"0", "stop after test")
                        f = self.wait(lambda f: f["state"] == 0 and not f["en"] and f["pwm"] == 0,
                                      4, "motor stopped")
                        self.stopped = True
                        print("STOP_CONFIRMED", f["raw"], flush=True)
                except BaseException as exc:
                    error = (error or "") + "; stop verification: " + repr(exc)
                    # Repeat an explicit stop if parsing or verification failed.
                    try:
                        self.ser.write(b"0")
                        self.ser.flush()
                    except Exception:
                        pass
                finally:
                    self.ser.close()
            print("SERIAL_RELEASED", self.ser.port, flush=True)
            metrics = {label: summarize(self.phase_data(label, 4, 10000)) for label in self.phases}
            metrics["early_5_15"] = summarize(self.phase_data("initial_hold", 5, 15))
            metrics["late_20_30"] = summarize(self.phase_data("initial_hold", 20, 30))
            result = dict(port=self.ser.port, user_code_label=self.args.user_code,
                          started=self.started, stopped=self.stopped, error=error, metrics=metrics)
            path = Path("scratch/mode2_control") / (self.args.tag + "_" + time.strftime("%Y%m%d_%H%M%S") + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(summary=result, commands=self.commands, fast=self.rows),
                                       ensure_ascii=False), encoding="utf-8")
            print("ARTIFACT", str(path.resolve()), flush=True)
            print("SUMMARY", json.dumps(result, ensure_ascii=False), flush=True)
        return 0 if not error and self.stopped else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    parser.add_argument("--user-code", required=True, help="Firmware identity verified before this trial")
    parser.add_argument("--tag", default="mode2_serial")
    parser.add_argument("--target", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.target) or abs(args.target) > 360 or not 30 <= args.seconds <= 120:
        parser.error("target must be finite within +/-360 deg; duration must be 30..120 seconds")
    raise SystemExit(Trial(args).run())
