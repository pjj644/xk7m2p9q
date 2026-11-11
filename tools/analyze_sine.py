import csv
import math

with open('logs/baseline_mode3_sine.csv', 'r', encoding='utf-8') as f:
    r = csv.DictReader(f)
    rows = list(r)

t0 = float(rows[0]['timestamp'])
times = [float(row['timestamp']) - t0 for row in rows]
alphas = [float(row['alpha_deg_precise']) for row in rows]

# Find peak positive and peak negative and zero crossings in steady state (t > 2.0s)
print(f"Total samples: {len(rows)}")
for t, al in zip(times, alphas):
    if t >= 1.0:
        ref_0 = 25.0 * math.sin(2.0 * math.pi * 0.2 * (t - 1.024))
        # Ref with 30-step lead (84.4 deg = 1.4726 rad)
        ref_lead = 14.08 * math.sin(2.0 * math.pi * 0.2 * (t - 1.024) + 84.375 * math.pi / 180.0)
        print(f"t={t:5.2f}s | Actual AL={al:+6.2f} | Ref_unlead={ref_0:+6.2f} | Ref_FPGA_internal={ref_lead:+6.2f}")
