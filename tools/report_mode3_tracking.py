"""Standalone local comparison of Mode 3 tracking errors and reversal delay."""
import argparse
import base64
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',nargs='+',type=Path)
    p.add_argument('--out',type=Path,default=Path('logs/mode3_tracking_comparison.html'))
    p.add_argument('--selected',help='Trial name currently selected on hardware')
    o=p.parse_args()
    records=[]
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
    for path in o.csv:
        m=json.loads(path.with_name(path.stem+'_analysis.json').read_text(encoding='utf-8'))
        meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        rows=list(csv.DictReader(path.with_name(path.stem+'_error.csv').open(encoding='utf-8')))
        t=np.array([float(r['elapsed_s']) for r in rows])
        err=np.array([float(r['error_deg']) for r in rows])
        th=np.array([float(r['theta_deg']) for r in rows])
        mask=(t>=m['analysis_window_s'][0])&(t<=m['analysis_window_s'][1])
        phase=(t-meta['lead_in_s'])%5
        bins=np.arange(0,5,.1)+.05
        avg=np.array([np.mean(err[mask&(np.abs(phase-b)<.05)]) if np.any(mask&(np.abs(phase-b)<.05)) else np.nan for b in bins])
        pole=np.array([np.sqrt(np.mean(th[mask&(np.abs(phase-b)<.05)]**2)) if np.any(mask&(np.abs(phase-b)<.05)) else np.nan for b in bins])
        axes[0].plot(bins,avg,label=m['rep'])
        axes[1].plot(bins,pole,label=m['rep'])
        rs=[r for r in m['reversals'] if r['reference_time_s']>=m['analysis_window_s'][0] and not r['bounded_search']]
        delay=np.array([r['delay_s'] for r in rs])
        records.append((path,m,meta,float(np.median(delay)) if len(delay) else float('nan')))
    axes[0].set_ylabel('Mean actual - theory (deg)'); axes[0].axhline(0,color='black',lw=.7)
    axes[1].set_ylabel('Pole RMS (deg)'); axes[1].set_xlabel('Phase time within each 5 s sine cycle')
    for ax in axes:
        for t in [1.25,3.75]: ax.axvline(t,color='#777777',ls='--',lw=1)
        ax.grid(alpha=.25); ax.legend(fontsize=8,ncol=2)
    fig.suptitle('Cycle-folded error: dashed lines mark ideal reversals')
    fig.tight_layout()
    png=o.out.with_suffix('.png'); fig.savefig(png,dpi=150); plt.close(fig)
    def img(path): return '<img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'
    parts=['<!doctype html><meta charset="utf-8"><title>Mode 3 跟踪误差比较</title>',
           '<style>body{font:16px system-ui;margin:30px auto;max-width:1250px;padding:0 20px;color:#243147}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d6dce3;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}img{width:100%}details{margin:20px 0}p{line-height:1.6}</style>',
           '<h1>Mode 3：实测减理论，以及反向延迟</h1>',
           ('<p><strong>当前保留测试版本：'+html.escape(o.selected)+'</strong></p>') if o.selected else '',
           '<p>理论轨迹为 ±25°、0.2 Hz。时间原点采用下发命令时刻，先回零约 2.052 秒再启动正弦。评价排除第一个正弦周期，使用其后的完整周期；未用拟合相位、偏置或幅度修正原始误差。</p>',
           '<p>“整体滞后”来自基频拟合；“反向延迟”来自各峰值时刻。它们分别反映整体相位和局部黏滞，不能互相替代。遥测为 20 Hz，局部峰值使用 7 帧二次平滑，毫秒显示仅方便比较，不代表毫秒级测量精度。不同轮起摆后机械朝向可不同。</p>',
           '<table><tr><th>版本</th><th>含首周期RMS °</th><th>稳态RMS °</th><th>稳态最大误差 °</th><th>拟合振幅 °</th><th>中心 °</th><th>整体滞后 ms</th><th>反向延迟中位数 ms</th><th>摆杆峰值(全段) °</th><th>倒立 %</th></tr>']
    for path,m,meta,delay in records:
        parts.append('<tr><td>'+html.escape(m['rep'])+'</td>'+''.join(f'<td>{v:.2f}</td>' for v in [m['full_sine_rms_error_deg'],m['rms_error_deg'],m['max_error_deg'],m['fitted_amplitude_deg'],m['fitted_center_deg'],1000*m['fitted_lag_s'],1000*delay,m['theta_max_entire_capture_deg'],m['balance_ratio_pct']])+'</tr>')
    parts+=['</table><h2>按周期叠加后的误差</h2><p>每轮三个完整周期按相位对齐求均值；竖虚线为理论正向和负向反向时刻。下面的原始误差图保留各周期波动和瞬时尖峰。</p>',img(png)]
    for path,m,meta,delay in records:
        parts+=['<details open><summary>'+html.escape(m['rep'])+'</summary>',img(path.with_suffix('.png')),'<table><tr><th>理论反向时刻 s</th><th>实测反向时刻 s</th><th>延迟 ms</th><th>峰值 °</th></tr>']
        for r in m['reversals']:
            parts.append(f'<tr><td>{r["reference_time_s"]:.3f}</td><td>{r["actual_time_s"]:.3f}</td><td>{1000*r["delay_s"]:.0f}</td><td>{r["actual_deg"]:.2f}</td></tr>')
        parts+=['</table><p>原始数据：'+html.escape(path.name)+'；差值数据：'+html.escape(path.stem+'_error.csv')+'；统计窗口 '+str([round(x,3) for x in m['analysis_window_s']])+' 秒。</p></details>']
    o.out.write_text('\n'.join(parts),encoding='utf-8')
    if o.selected:
        selected=next(path for path,m,meta,delay in records if m['rep']==o.selected)
        focused,ax=plt.subplots(2,1,figsize=(12,7),sharex=True,sharey=True)
        for subplot,path in zip(ax,[o.csv[0],selected]):
            m=json.loads(path.with_name(path.stem+'_analysis.json').read_text(encoding='utf-8'))
            rows=list(csv.DictReader(path.with_name(path.stem+'_error.csv').open(encoding='utf-8')))
            t=np.array([float(r['elapsed_s']) for r in rows]); e=np.array([float(r['error_deg']) for r in rows])
            mask=(t>=m['analysis_window_s'][0])&(t<=m['analysis_window_s'][1])
            subplot.plot(t[mask],e[mask],color='#d5532e' if path==o.csv[0] else '#217fb5')
            subplot.axhline(0,color='black',lw=.8); subplot.grid(alpha=.25)
            subplot.set_title(f"{m['rep']} | RMS {m['rms_error_deg']:.2f} deg | max {m['max_error_deg']:.2f} deg")
            subplot.set_ylabel('Actual - theory (deg)')
        ax[-1].set_xlabel('Seconds after command (same fixed-time theoretical reference)')
        focused.tight_layout();focused.savefig(o.out.with_name('mode3_tracking_selected_comparison.png'),dpi=150);plt.close(focused)
    print(o.out.resolve())


if __name__=='__main__': main()
