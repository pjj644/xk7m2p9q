"""Exercise the real UART trim protocol with the motor stopped throughout."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct
import time

import serial
from mode1_trim import pack_trim, query_trim, wait_applied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM8')
    parser.add_argument('--json-out', type=Path, default=Path('logs/mode1_trim_protocol_195.json'))
    args = parser.parse_args()
    results = []
    with serial.Serial(args.port, 115200, timeout=.1) as ser:
        ser.write(b'0R')
        ser.flush()
        time.sleep(.1)

        def check(name, packet, expected):
            ser.reset_input_buffer()
            ser.write(packet)
            ser.flush()
            status = wait_applied(ser, expected)
            results.append(dict(test=name, **asdict(status)))
            print(f'PASS {name}: {status}', flush=True)

        def params():
            ser.reset_input_buffer()
            ser.write(b'P')
            end = time.monotonic()+1
            while time.monotonic()<end:
                line=ser.readline().decode('ascii',errors='ignore').strip()
                if line.startswith('[PARAMS]'):
                    return line
            raise TimeoutError('Missing legacy parameter reply')

        baseline = params()
        try:
            check('default', b'U', 11)
            check('minus one', b'<', 10)
            check('plus one', b'>', 11)
            check('minus five', b'{', 6)
            check('plus five', b'}', 11)
            check('clear', b'T', 0)
            check('signed binary', pack_trim(-17), -17)
            bad = bytearray(pack_trim(23)); bad[-1] ^= 1
            check('bad checksum ignored', bad, -17)
            payload=struct.pack('>h',32767)
            check('positive binary clamp', bytes([0xAA,0x55,6])+payload+bytes([(6+sum(payload))&255]), 50)
            check('positive ASCII clamp', b'>}', 50)
            payload=struct.pack('>h',-32768)
            check('negative binary clamp', bytes([0xAA,0x55,6])+payload+bytes([(6+sum(payload))&255]), -50)
            check('negative ASCII clamp', b'<{', -50)
            check('set seven', pack_trim(7), 7)
            check('stop retains', b'0', 7)
            check('encoder zero retains', b'Z', 7)
            from test_extension import ExtensionProtocol, MODE_POINT_SERVO, MODE_SELF_BALANCE
            check('Mode 1 selection retains', ExtensionProtocol.pack_traj_target(45.,1024,MODE_POINT_SERVO), 7)
            check('Mode 0 selection retains', ExtensionProtocol.pack_traj_target(0.,1024,MODE_SELF_BALANCE), 7)
            ser.write(bytes([0xAA,0x55,6,0])); ser.flush(); time.sleep(.6)
            check('partial frame timeout', b'U', 7)
            assert params()==baseline, 'Trim altered legacy gains/zero'
            results.append(dict(test='legacy Mode 0 parameters unchanged', reply=baseline))
            check('reset restores default', b'R', 11)
            ser.reset_input_buffer()
            end=time.monotonic()+.5
            stopped=False
            while time.monotonic()<end:
                line=ser.readline().decode('ascii',errors='ignore')
                if line.startswith('S='):
                    assert 'S=0 EN=0' in line, 'Motor unexpectedly enabled'
                    stopped=True
            assert stopped, 'No stopped telemetry'
            results.append(dict(test='motor remained stopped',passed=True))
        finally:
            ser.write(b'0R'); ser.flush()
    args.json_out.parent.mkdir(parents=True,exist_ok=True)
    args.json_out.write_text(json.dumps(dict(passed=True,tests=results),indent=2),encoding='utf-8')
    print(f'{len(results)} checks passed -> {args.json_out}')


if __name__ == '__main__':
    main()
