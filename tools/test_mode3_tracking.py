"""Bounded physical Mode 3 capture; timestamps stay relative to the sent command."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from test_extension import ExtensionTester, ExtensionProtocol, TelemetryParser, save_csv_log

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', default='COM8')
    p.add_argument('--rep', required=True)
    p.add_argument('--seconds', type=float, default=23.)
    p.add_argument('--lead-in', type=float, default=2.052)
    p.add_argument('--phase-steps', type=int, default=4)
    p.add_argument('--internal-amplitude', type=float, default=13.4416)
    o = p.parse_args()
    if not 8 <= o.seconds <= 40:
        p.error('Use a bounded 8..40 second capture')
    paths = [ROOT/'furuta_lqr_ctrl/src'/s for s in ['j280_hw_top.v', 'traj_gen.v']]
    paths += [ROOT/'furuta_lqr_ctrl/impl/pnr/furuta_lqr_ctrl.fs']
    hashes = {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in paths}
    tester = ExtensionTester(port=o.port)
    frames, start, origin = [], None, None
    reason = 'duration'
    if not tester.connect():
        raise SystemExit(1)
    try:
        tester.send_char('0')
        tester.send_raw(ExtensionProtocol.pack_traj_target(0., 1024, 0, False))
        time.sleep(.15)
        tester.ser.reset_input_buffer()
        if not tester.ensure_balance(zero_after_balance=False):
            raise RuntimeError('No balance capture')
        deadline = time.monotonic()+6
        while time.monotonic() < deadline:
            f = TelemetryParser.parse_line(tester.read_line())
            if f and f.state == 2 and f.motor_en and abs(f.theta_deg) <= 1 and abs(f.raw_adc-f.zero_offset) <= 12 and abs(f.dbg_v or 0) <= 6:
                origin = f.to_dict()
                break
        if origin is None:
            raise RuntimeError('No quiet startup phase; no trajectory sent')
        tester.send_char('Z')
        time.sleep(.01)
        tester.ser.reset_input_buffer()
        start = time.time()
        end = time.monotonic()+o.seconds
        tester.send_raw(ExtensionProtocol.pack_traj_target(0., 5000, 2, False))
        print(f'MODE3 {o.rep}: command_time={start:.6f}, origin_pulses={origin["pulse_cnt"]}', flush=True)
        last_print, last_frame = -1., time.monotonic()
        while time.monotonic() < end:
            f = TelemetryParser.parse_line(tester.read_line())
            if not f:
                if time.monotonic()-last_frame > .75:
                    reason = 'telemetry_timeout'
                    break
                continue
            last_frame = time.monotonic()
            frames.append(f)
            elapsed = f.timestamp-start
            if elapsed-last_print >= .4:
                print(f'{elapsed:6.3f}s AL={f.alpha_deg_precise:+7.2f} TH={f.theta_deg:+3d} V={f.dbg_v:+4d} PWM={f.pwm_duty:+5d} PK3={f.pk3:+4d} ZR={f.zero_offset}', flush=True)
                last_print = elapsed
                if any(hashlib.sha256(s.read_bytes()).hexdigest() != hashes[str(s.relative_to(ROOT))] for s in paths[:2]):
                    reason = 'source_changed'
                    break
            if f.state != 2 or not f.motor_en:
                reason = 'balance_lost'
                break
            if f.soft_limit:
                reason = 'hardware_soft_limit'
                break
            if abs(f.alpha_deg_precise) > 65:
                reason = 'arm_outside_65_degrees'
                break
            if elapsed > 1 and abs(f.dbg_v or 0) > 100:
                reason = 'arm_speed_above_100_deg_s'
                break
    finally:
        tester.close()
    if not frames:
        raise RuntimeError('No tracking frames')
    base = ROOT/'logs'/f'mode3_tracking_{o.rep}'
    save_csv_log(str(base.with_suffix('.csv')), frames)
    meta = dict(rep=o.rep, command_time=start, stop_reason=reason, requested_duration_s=o.seconds,
                lead_in_s=o.lead_in, frequency_hz=.2, theoretical_amplitude_deg=25.,
                internal_amplitude_deg=o.internal_amplitude, internal_phase_steps=o.phase_steps,
                origin_before_zero=origin, hashes=hashes, sample_count=len(frames),
                elapsed_s=frames[-1].timestamp-start,
                balance_ratio_pct=100*sum(f.state == 2 and f.motor_en == 1 for f in frames)/len(frames),
                theta_max_deg=max(abs(f.theta_deg) for f in frames))
    base.with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
