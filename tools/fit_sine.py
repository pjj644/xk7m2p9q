import csv
import math

with open('logs/baseline_mode3_sine.csv', 'r', encoding='utf-8') as f:
    r = list(csv.DictReader(f))

t0 = float(r[0]['timestamp'])
data = []
for row in r:
    t = float(row['timestamp']) - t0
    if t >= 2.0: # steady state
        al = float(row['alpha_deg_precise'])
        data.append((t, al))

# Fit A * sin(2*pi*0.2*(t - 1.024) + phi) + C
# Grid search over A in [15, 35], phi in [-pi, pi], C in [-40, 10]
best_rmse = 999.0
best_params = None

for a_cand in [20.0, 25.0, 28.0, 30.0, 32.0, 35.0]:
    for phi_deg in range(-180, 180, 5):
        phi_rad = phi_deg * math.pi / 180.0
        for c_cand in range(-40, 10, 2):
            errs = []
            for t, al in data:
                pred = a_cand * math.sin(2.0 * math.pi * 0.2 * (t - 1.024) + phi_rad) + c_cand
                errs.append((al - pred)**2)
            rmse = math.sqrt(sum(errs) / len(errs))
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = (a_cand, phi_deg, c_cand)

print(f"Best fit of actual motion: Amplitude={best_params[0]} deg, Phase={best_params[1]} deg, DC offset={best_params[2]} deg, RMSE={best_rmse:.2f} deg")
