"""Read/set the Mode 1 target trim; never starts or stops the motor.

ASCII: >/< = +/-1 pulse, }/{ = +/-5, T = zero, U = query.
One pulse is ~0.346 degrees (1040 CPR). Default +11; R restores +11. Stop and Z retain it.
Binary set: AA 55 06 <signed int16 big-endian> <sum(cmd+payload)&255>.
"""
import argparse
from dataclasses import dataclass
import re
import struct
import time


TRIM_RE = re.compile(r'^\[M1TRIM\] SET=([+-]\d{2}) AP=([+-]\d{2}) TGT=(\d{4})$')


@dataclass(frozen=True)
class TrimStatus:
    requested: int
    applied: int
    target: int


def pack_trim(pulses):
    if not -50 <= pulses <= 50:
        raise ValueError('Trim must be within -50..+50 pulses')
    payload = struct.pack('>h', pulses)
    return bytes([0xAA, 0x55, 0x06]) + payload + bytes([(6 + sum(payload)) & 255])


def parse_trim_status(line):
    match = TRIM_RE.fullmatch(line.strip())
    return TrimStatus(*(int(v) for v in match.groups())) if match else None


def read_status(ser, timeout=1.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = parse_trim_status(ser.readline().decode('ascii', errors='ignore'))
        if status is not None:
            return status
    raise TimeoutError('No M1TRIM reply; this command needs the serial-trim bitstream')


def query_trim(ser):
    ser.reset_input_buffer()
    ser.write(b'U')
    ser.flush()
    return read_status(ser)


def wait_applied(ser, requested, timeout=4.):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = query_trim(ser)
        if status.requested == status.applied == requested and status.target == 500 + requested:
            return status
        time.sleep(.05)
    raise TimeoutError(f'Trim {requested:+d} not applied: {status}')


def main():
    import serial
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', default='COM8')
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--set', type=int, dest='pulses', help='Absolute trim in encoder pulses (-50..50)')
    operation.add_argument('--clear', action='store_true', help='Set trim to zero (internal target +45 degrees)')
    args = parser.parse_args()
    value = 0 if args.clear else args.pulses
    packet = pack_trim(value) if value is not None else None
    with serial.Serial(args.port, 115200, timeout=.1) as ser:
        if packet is not None:
            ser.reset_input_buffer()
            ser.write(packet)
            ser.flush()
            status = wait_applied(ser, value)
        else:
            status = query_trim(ser)
        print(f'SET={status.requested:+d} pulses | AP={status.applied:+d} | '
              f'TGT={status.target} pulses ({status.target * (360.0 / 1040.0):.2f} deg)')


if __name__ == '__main__':
    main()
