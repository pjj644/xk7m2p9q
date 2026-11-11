"""Guarded direct Mode 2 trial plus a read-only 1kHz capture, dumped stopped."""
import argparse
import json
import re
import time
from pathlib import Path

from mode2_serial_bench import Trial, PATTERN, FIELDS, pole, summarize


class CaptureTrial(Trial):
    def __init__(self, args):
        super().__init__(args)
        self.capture = []
        self.capture_complete = False
        self.capture_armed = False
        self.capture_error = None
        self.raw_capture = []
        self.excitation_step = 0
        self.predict_command_sent = False

    def trajectory(self, mode, target=0):
        super().trajectory(mode, target)
        if mode == 3 and not self.started and self.args.predict_on and not self.predict_command_sent:
            self.drain(.05)
            self.send(b'K', 'enable bounded model-based predictive correction')
            self.predict_command_sent = True

    def read(self):
        self.buffer += self.ser.read(self.ser.in_waiting or 1)
        frames = []
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            line = line.strip()
            if line.startswith((b'D2 ', b'DE ')):
                self.raw_capture.append(line.decode('ascii', errors='replace'))
                m = re.fullmatch(rb'(D2|DE) ([0-9A-F]{4}) ([0-9A-F]{96})', line)
                if not m:
                    self.capture_error = 'Malformed capture row'
                    continue
                index = int(m[2], 16)
                if m[1] == b'DE':
                    self.capture_complete = index == len(self.capture) and index > 0
                    print('CAPTURE_END', index, self.capture_complete, flush=True)
                elif index != len(self.capture):
                    self.capture_error = f'Noncontiguous capture index: got {index}, expected {len(self.capture)}'
                else:
                    self.capture.append([int(m[3][i:i+8], 16) for i in range(0, 96, 8)])
                continue
            if not line.startswith(b'S='):
                continue
            raw = line.decode('ascii', errors='replace')
            m = PATTERN.search(raw)
            if not m:
                # A read-only dump can interrupt the legacy serialized frame.
                continue
            vals = [int(v) for v in m.groups()[:-1]] + [int(m.group(13), 16)]
            f = dict(zip(FIELDS, vals))
            now = self.last_fast = time.monotonic()
            f.update(t=now-self.origin, phase=self.phase, phase_t=now-self.phase_start,
                     target=self.target, angle=f['pulses']*360/1040,
                     pole=pole(f['adc'], 3196), raw=raw)
            self.last = f
            self.rows.append(f)
            frames.append(f)
        return frames

    def wait(self, predicate, seconds, label):
        if label == 'motor stopped' and self.capture_armed:
            seconds = 35  # ~19s ASCII dump at 115200 baud; motor is disabled.
        return super().wait(predicate, seconds, label)

    def observe(self, label, target, seconds):
        self.phase, self.target, self.phase_start = label, target, time.monotonic()
        self.phases.append(label)
        end, next_print = self.phase_start+seconds, 0
        while time.monotonic() < end:
            for f in self.read():
                self.safety(f)
            age = time.monotonic()-self.phase_start
            if time.monotonic()-self.last_fast > 1.5:
                raise RuntimeError('Ordinary telemetry timeout')
            capture_at = self.args.capture_at if self.args.capture_at is not None else seconds-3
            if age >= capture_at and not self.capture_armed:
                if self.args.identify_pwm:
                    self.send(b'J', 'enable guarded +/-16 PWM identification instrument')
                self.send(b'D', 'read-only 2048x1ms capture')
                self.capture_armed = True
            if self.args.excite and self.capture_armed:
                targets = (5, -5, 5, 0)
                if self.excitation_step < len(targets) and age >= capture_at+.5*self.excitation_step:
                    self.target = targets[self.excitation_step]
                    self.trajectory(3, self.target)
                    self.excitation_step += 1
            if (self.args.excite or self.args.identify_pwm) and self.capture_armed and age >= capture_at+3:
                break
            if age >= next_print and self.last:
                f = self.last
                print('SAMPLE', label, round(age, 1), 'angle', round(f['angle'], 2),
                      'pole', round(f['pole'], 2), 'pwm', f['pwm'], flush=True)
                next_print += 5
        print('PHASE_RESULT', json.dumps(summarize(self.phase_data(label, 4, seconds))), flush=True)

    def run(self):
        # Mechanical initial condition matters: state=0 alone does not mean
        # the falling pole has stopped. This sends no motion/zero commands.
        self.ser.open()
        try:
            end = time.monotonic()+20
            window = []
            while time.monotonic() < end:
                for f in self.read():
                    if f['state'] != 0 or f['en']:
                        raise RuntimeError('Prestart requires stopped board')
                    window.append(f)
                window = [f for f in window if self.rows[-1]['t']-f['t'] <= 1] if self.rows else []
                if len(window) >= 18 and abs(window[-1]['pole']) > 120 and (
                    max(f['adc'] for f in window)-min(f['adc'] for f in window) <= 16 and
                    max(f['pulses'] for f in window)-min(f['pulses'] for f in window) <= 2):
                    print('PRESTART_MECHANICALLY_QUIET', flush=True)
                    break
            else:
                raise RuntimeError('Pole did not settle in prestart window')
        finally:
            self.ser.close()
        result = super().run()
        path = Path('scratch/mode2_control') / (self.args.tag+'_capture_'+time.strftime('%Y%m%d_%H%M%S')+'.json')
        path.write_text(json.dumps(dict(user_code=self.args.user_code, rows=self.capture,
            complete=self.capture_complete, error=self.capture_error,
            raw_capture=self.raw_capture,
            fields=['time_ms','encoder_count','zero_adc','theta_fit_q16','dtheta_fit_q16',
                    'arm_velocity_legacy_q16','arm_velocity_feedback_legacy_q16',
                    'target_legacy_q16','pk1_pk2','pk3_pk4','raw_pwm_applied_pwm','flags'])), encoding='utf8')
        print('CAPTURE_ARTIFACT', path.resolve(), flush=True)
        return result or (1 if self.capture_error else 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port')
    p.add_argument('--user-code', required=True)
    p.add_argument('--tag', default='predict_capture')
    p.add_argument('--target', type=float, default=0)
    p.add_argument('--seconds', type=float, default=30)
    p.add_argument('--excite', action='store_true', help='four +/-5 degree reference changes during capture')
    p.add_argument('--capture-at', type=float)
    p.add_argument('--identify-pwm', action='store_true')
    p.add_argument('--predict-on', action='store_true')
    args = p.parse_args()
    args.compare = False
    if not 30 <= args.seconds <= 120 or abs(args.target)>360:
        p.error('duration 30..120s; target +/-360deg')
    raise SystemExit(CaptureTrial(args).run())
