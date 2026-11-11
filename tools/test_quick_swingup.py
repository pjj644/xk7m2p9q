import serial
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from test_k3_sweep import read_frame

ser = serial.Serial('COM8', 115200, timeout=0.1)
ser.write(b'E')
time.sleep(0.1)
ser.write(b'Z')
time.sleep(0.2)
ser.write(b'1')
ser.flush()

t0 = time.time()
while time.time() - t0 < 6.0:
    f = read_frame(ser)
    if f:
        t = time.time() - t0
        print(f"t={t:5.2f}s | S={f['state']} | TH={f['theta_deg']:+5.1f} | AL={f['alpha_deg']:+6.1f} | PWM={f['pwm_duty']:+5d} | ADC={f['raw_adc']}")
        if f['state'] == 2 and t > 4.5:
            break

ser.write(b'E')
ser.close()
print("Test completed.")
