"""Compare fixed-time sine errors, harmonic phase, cycle drift and reversal times.

No fitted time shift is applied to the acceptance error. Phase fits and a local
seven-frame least-squares smoother are diagnostic only (20 Hz telemetry).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def analyze(path):
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    rows = list(csv.DictReader(path.open(encoding='utf-8')))
    t = np.array([float(r['timestamp'])-meta['command_time'] for r in rows])
    y = np.array([float(r['alpha_deg_precise']) for r in rows])
    th = np.array([float(r['theta_deg']) for r in rows])
    w = 2*np.pi*meta['frequency_hz']
    tau = t-meta['lead_in_s']
    ref = np.where(tau >= 0, 25*np.sin(w*tau), 0)
    err = y-ref
    # Three complete cycles, after the first full sine cycle, when available.
    end = meta['lead_in_s']+5*np.floor(max(0, tau[-1])/5)
    full_mask = (tau >= 0) & (t < end)
    mask = (t >= meta['lead_in_s']+5) & (t < end)
    if mask.sum() < 40:
        mask = tau >= 1
    x = tau[mask]
    design = np.column_stack([np.ones(len(x)), x-x.mean(), np.sin(w*x), np.cos(w*x)])
    b = np.linalg.lstsq(design, y[mask], rcond=None)[0]
    fit = design@b
    phase = float(np.arctan2(b[3], b[2]))
    smooth = np.array([np.polyval(np.polyfit(t[max(0,i-3):i+4]-t[i], y[max(0,i-3):i+4], 2), 0) for i in range(len(t))])
    reversals = []
    for k in range(16):
        expected = meta['lead_in_s']+1.25+2.5*k
        if expected+1.1 > t[-1]:
            break
        indices = np.where((t >= expected-.8) & (t <= expected+1.1))[0]
        if len(indices) < 5:
            continue
        j = indices[np.argmax(smooth[indices]) if k % 2 == 0 else np.argmin(smooth[indices])]
        # Sub-sample parabolic interpolation around the smoothed extremum.
        tr = t[j]
        if 0 < j < len(t)-1:
            q = np.polyfit(t[j-1:j+2]-t[j], smooth[j-1:j+2], 2)
            if abs(q[0]) > 1e-8 and abs(-q[1]/(2*q[0])) < .1:
                tr += -q[1]/(2*q[0])
        reversals.append(dict(direction='positive_peak' if k % 2 == 0 else 'negative_peak',
                              reference_time_s=expected, actual_time_s=float(tr),
                              delay_s=float(tr-expected), actual_deg=float(smooth[j]),
                              bounded_search=bool(j == indices[0] or j == indices[-1])))
    cycles = []
    for k in range(int(max(0, tau[-1])//5)):
        m = (tau >= 5*k) & (tau < 5*(k+1))
        d = np.column_stack([np.ones(m.sum()), np.sin(w*tau[m]), np.cos(w*tau[m])])
        c = np.linalg.lstsq(d,y[m],rcond=None)[0]
        cycles.append(dict(cycle=k+1,mean_deg=float(c[0]),amplitude_deg=float(np.hypot(c[1],c[2])),
                           lag_s=float(-np.arctan2(c[2],c[1])/w),rms_error_deg=float(np.sqrt(np.mean(err[m]**2)))))
    steady_reversals = [r for r in reversals if t[mask][0] <= r['reference_time_s'] <= t[mask][-1] and not r['bounded_search']]
    delays = np.array([r['delay_s'] for r in steady_reversals])
    metrics = dict(rep=meta['rep'], analysis_window_s=[float(t[mask][0]),float(t[mask][-1])],
                   full_sine_window_s=[float(t[full_mask][0]),float(t[full_mask][-1])] if np.any(full_mask) else None,
                   full_sine_rms_error_deg=float(np.sqrt(np.mean(err[full_mask]**2))) if np.any(full_mask) else None,
                   full_sine_max_error_deg=float(np.max(np.abs(err[full_mask]))) if np.any(full_mask) else None,
                   theta_max_entire_capture_deg=float(np.max(np.abs(th))),
                   samples=int(mask.sum()), rms_error_deg=float(np.sqrt(np.mean(err[mask]**2))),
                   max_error_deg=float(np.max(np.abs(err[mask]))),mean_error_deg=float(np.mean(err[mask])),
                   fitted_center_deg=float(b[0]),center_drift_deg_s=float(b[1]),
                   fitted_amplitude_deg=float(np.hypot(b[2],b[3])),fitted_lag_s=float(-phase/w),
                   fitted_phase_deg=float(np.degrees(phase)),
                   non_sine_residual_rms_deg=float(np.sqrt(np.mean((y[mask]-fit)**2))),
                   theta_max_deg=float(np.max(np.abs(th[mask]))),balance_ratio_pct=meta['balance_ratio_pct'],
                   stop_reason=meta['stop_reason'],cycles=cycles,reversals=reversals,
                   reversal_median_delay_s=float(np.median(delays)) if len(delays) else None,
                   reversal_median_abs_timing_error_s=float(np.median(np.abs(delays))) if len(delays) else None,
                   reversal_max_delay_s=float(np.max(delays)) if len(delays) else None,
                   timing_note='Command-clock reference; RTL lead-in 2.052 s; host telemetry at 20 Hz, no fitted phase removal from error')
    path.with_name(path.stem+'_analysis.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    with path.with_name(path.stem+'_error.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['elapsed_s','actual_deg','theory_deg','error_deg','smoothed_actual_deg','theta_deg'])
        writer.writerows(zip(t,y,ref,err,smooth,th))
    fig, axs = plt.subplots(3,1,figsize=(13,9),sharex=True)
    axs[0].plot(t,ref,'k--',label='Theory: 25 sin(2 pi 0.2 t)')
    axs[0].plot(t,y,label='Actual encoder')
    for r in reversals:
        axs[0].axvline(r['reference_time_s'],color='gray',alpha=.25)
        axs[0].plot(r['actual_time_s'],r['actual_deg'],'ro',ms=3)
    axs[0].set_ylabel('Arm (deg)'); axs[0].legend(loc='upper right')
    axs[1].plot(t,err,color='#c34d24',label='Actual - theory (no time alignment)')
    axs[1].axhline(0,color='black',lw=.7); axs[1].set_ylabel('Error (deg)'); axs[1].legend(loc='upper right')
    axs[2].plot(t,th,color='#6552ad',label='Reported pole angle')
    axs[2].set_ylabel('Pole (deg)'); axs[2].set_xlabel('Seconds after command'); axs[2].legend(loc='upper right')
    for ax in axs:
        ax.grid(alpha=.25); ax.axvspan(t[mask][0],t[mask][-1],color='#25a96c',alpha=.06)
    fig.suptitle(f"{meta['rep']} | RMS {metrics['rms_error_deg']:.2f} deg | amplitude {metrics['fitted_amplitude_deg']:.2f} deg | lag {metrics['fitted_lag_s']*1000:.0f} ms | center {metrics['fitted_center_deg']:+.2f} deg")
    fig.tight_layout(); fig.savefig(path.with_suffix('.png'),dpi=150); plt.close(fig)
    print(json.dumps(metrics,indent=2))
    return metrics


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path,nargs='+')
    for path in p.parse_args().csv:
        analyze(path)
