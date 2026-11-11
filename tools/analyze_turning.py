import pandas as pd
df = pd.read_csv("logs/mode1_pos45_g22_rep45.csv")

def analyze_segment(start, end, label):
    print(f"\n=== {label} (Rows {start}-{end}) ===")
    for i in range(start, end+1):
        r = df.iloc[i]
        t = r['timestamp'] / 1000.0
        print(f"Row {i:3d}: alpha={r['alpha_deg']:5.1f}°, pulse={int(r['pulse_cnt']):4d}, zo={int(r['zero_offset']):4d}, th={r['theta_deg']:4.1f}°, pwm={int(r['pwm_duty']):4d}, pk1={int(r['pk1']):4d}, pk2={int(r['pk2']):4d}, pk3={int(r['pk3']):4d}, pk4={int(r['pk4']):4d}")

analyze_segment(68, 75, "Forward crossing 500 (45°)")
analyze_segment(90, 98, "High turning point ~56° (pulse ~617)")
analyze_segment(103, 110, "Backward crossing 500 (45°)")
analyze_segment(124, 132, "Low turning point ~32° (pulse ~364)")
analyze_segment(148, 155, "Second Forward crossing 500 (45°)")
