import pandas as pd
df = pd.read_csv('logs/mode1_pos45_g19_rep1.csv')
df['t'] = df['timestamp'] - df['timestamp'].iloc[0]
df['dalpha'] = df['alpha_deg_precise'].diff() / df['timestamp'].diff()
sub = df[(df['t'] >= 3.0) & (df['t'] <= 5.0)]
print(f"{'t(s)':6s} {'al':6s} {'dalpha':7s} {'raw':5s} {'zo':5s} {'th':4s} {'pk1':5s} {'pk3':5s} {'pk4':5s} {'pwm':5s}")
for idx, r in sub.iterrows():
    print(f"{r['t']:05.2f}s {r['alpha_deg_precise']:05.2f} {r['dalpha']:06.1f} {int(r['raw_adc']):5d} {int(r['zero_offset']):5d} {int(r['theta_deg']):+3d} {int(r['pk1']):+5d} {int(r['pk3']):+5d} {int(r['pk4']):+5d} {int(r['pwm_duty']):+5d}")
