import csv
import sys

csv_file = sys.argv[1] if len(sys.argv) > 1 else 'logs/baseline_mode1_pos45.csv'
with open(csv_file, 'r', encoding='utf-8') as f:
    r = csv.DictReader(f)
    rows = list(r)

print(f"File: {csv_file}, Total rows: {len(rows)}")
if not rows:
    sys.exit(0)

t0 = float(rows[0]['timestamp'])
for i, row in enumerate(rows):
    if i % 10 == 0 or i == len(rows) - 1:
        t = float(row['timestamp']) - t0
        al = float(row['alpha_deg_precise'])
        pwm = int(row['pwm_duty'])
        pk1 = int(row['pk1']) if row.get('pk1') else 0
        pk2 = int(row['pk2']) if row.get('pk2') else 0
        pk3 = int(row['pk3']) if row.get('pk3') else 0
        pk4 = int(row['pk4']) if row.get('pk4') else 0
        th = float(row['theta_deg'])
        print(f"t={t:5.2f}s | AL={al:+6.2f} deg | TH={th:+5.1f} deg | PWM={pwm:+5d} | PK1={pk1:+5d} PK2={pk2:+5d} PK3={pk3:+5d} PK4={pk4:+5d}")
