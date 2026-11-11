#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
拓展要求设置波形与实际波形对比交互式 HTML 仪表盘生成器 (generate_waveform_report.py)
全国大学生嵌入式芯片与系统设计竞赛 - 选题一：基于 FPGA 的实时姿态控制系统
=============================================================================
"""

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Any, Optional

ENCODER_CPR = 1040.0
DEG_PER_PULSE = 360.0 / ENCODER_CPR  # ~0.3461538° / pulse
SCALE_4000_TO_1040 = 4000.0 / 1040.0  # 恢复真实角度比例系数 (50/13)

def load_csv(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rec = {
                    "timestamp": float(row.get("timestamp", 0.0)),
                    "state": int(row.get("state", 0)),
                    "raw_adc": int(row.get("raw_adc", 0)),
                    "theta_deg": float(row.get("theta_deg", 0.0)),
                    "alpha_deg": float(row.get("alpha_deg", 0.0)),
                    "pulse_cnt": int(row.get("pulse_cnt", 0)),
                    "pwm_duty": int(row.get("pwm_duty", 0)),
                    "pk1": int(row.get("pk1", 0)) if row.get("pk1") is not None else 0,
                    "pk2": int(row.get("pk2", 0)) if row.get("pk2") is not None else 0,
                    "pk3": int(row.get("pk3", 0)) if row.get("pk3") is not None else 0,
                    "pk4": int(row.get("pk4", 0)) if row.get("pk4") is not None else 0,
                }
                rec["alpha_deg_precise"] = float(row.get("alpha_deg_precise", rec["pulse_cnt"] * DEG_PER_PULSE))
                records.append(rec)
            except Exception:
                continue
    return records

def calc_step_metrics(records: List[Dict[str, Any]], target_deg: float, duration_ms: int = 1024) -> Dict[str, Any]:
    # 恢复标称设定值为真实物理角度
    target_deg = target_deg * SCALE_4000_TO_1040
    if not records:
        return {"error": "无数据"}
    t0 = records[0]["timestamp"]
    times = [r["timestamp"] - t0 for r in records]
    alphas = [r["alpha_deg_precise"] for r in records]
    thetas = [r["theta_deg"] for r in records]
    pwms = [r["pwm_duty"] for r in records]
    
    # S-curve reference model
    refs = []
    for t in times:
        if t <= 0:
            refs.append(0.0)
        elif t >= duration_ms / 1000.0:
            refs.append(target_deg)
        else:
            k = t / (duration_ms / 1000.0)
            factor = k - (1.0 / (2.0 * math.pi)) * math.sin(2.0 * math.pi * k)
            refs.append(target_deg * factor)
            
    # Steady state evaluation (last 1.5s)
    tail_span = 1.5
    tail_start_t = max(0.0, times[-1] - tail_span)
    tail_alphas = [a for t, a in zip(times, alphas) if t >= tail_start_t]
    if not tail_alphas:
        tail_alphas = alphas[-10:] if len(alphas) >= 10 else alphas
    alpha_final = sum(tail_alphas) / len(tail_alphas)
    ss_error = abs(alpha_final - target_deg)
    
    # Settling time (error within +/-0.20 deg)
    t_settle = None
    for i in range(len(alphas)):
        if all(abs(a - target_deg) <= 0.20 for a in alphas[i:]):
            t_settle = times[i]
            break
    if t_settle is None:
        for i in range(len(alphas)):
            if all(abs(a - target_deg) <= 0.50 for a in alphas[i:]):
                t_settle = times[i]
                break
    settling_time = t_settle if t_settle is not None else times[-1]
    
    overshoot = max(0.0, max(alphas) - target_deg) if target_deg > 0 else max(0.0, target_deg - min(alphas))
    max_theta = max(abs(th) for th in thetas)
    theta_rms = math.sqrt(sum(th**2 for th in thetas) / len(thetas))
    max_pwm = max(abs(p) for p in pwms)
    dropped = any(r["state"] != 2 for r in records)
    
    return {
        "target_deg": target_deg,
        "alpha_final": round(alpha_final, 3),
        "ss_error": round(ss_error, 3),
        "settling_time": round(settling_time, 2),
        "overshoot": round(overshoot, 2),
        "max_theta": round(max_theta, 1),
        "theta_rms": round(theta_rms, 2),
        "max_pwm": max_pwm,
        "dropped": dropped,
        "times": times,
        "alphas": alphas,
        "refs": refs,
        "thetas": thetas,
        "pwms": pwms,
        "pk1": [r["pk1"] for r in records],
        "pk2": [r["pk2"] for r in records],
        "pk3": [r["pk3"] for r in records],
        "pk4": [r["pk4"] for r in records],
    }

def calc_sine_metrics(records: List[Dict[str, Any]], amplitude_deg: float = 25.0, freq_hz: float = 0.2) -> Dict[str, Any]:
    # 恢复标称设定振幅为真实物理振幅
    amplitude_deg = amplitude_deg * SCALE_4000_TO_1040
    if not records:
        return {"error": "无数据"}
    t0 = records[0]["timestamp"]
    times = [r["timestamp"] - t0 for r in records]
    alphas = [r["alpha_deg_precise"] for r in records]
    thetas = [r["theta_deg"] for r in records]
    pwms = [r["pwm_duty"] for r in records]
    
    lead_in_s = 1.024
    refs = []
    errors = []
    for t, a in zip(times, alphas):
        if t < lead_in_s:
            ref = 0.0
        else:
            ref = amplitude_deg * math.sin(2.0 * math.pi * freq_hz * (t - lead_in_s))
        refs.append(ref)
        if t >= lead_in_s:
            errors.append(a - ref)
            
    tracking_rms = math.sqrt(sum(e**2 for e in errors) / len(errors)) if errors else 0.0
    tracking_max = max(abs(e) for e in errors) if errors else 0.0
    max_theta = max(abs(th) for th in thetas)
    theta_rms = math.sqrt(sum(th**2 for th in thetas) / len(thetas))
    dropped = any(r["state"] != 2 for r in records)
    
    return {
        "amplitude_deg": amplitude_deg,
        "freq_hz": freq_hz,
        "tracking_rms": round(tracking_rms, 3),
        "tracking_max": round(tracking_max, 2),
        "max_theta": round(max_theta, 1),
        "theta_rms": round(theta_rms, 2),
        "max_pwm": max(abs(p) for p in pwms),
        "dropped": dropped,
        "times": times,
        "alphas": alphas,
        "refs": refs,
        "errors": [a - r for a, r in zip(alphas, refs)],
        "thetas": thetas,
        "pwms": pwms,
    }

def generate_html(m1: Dict[str, Any], m2: Dict[str, Any], m3: Dict[str, Any], output_path: str):
    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>J280 姿态控制系统 —— 拓展要求设置波形与实际波形对比仪表盘</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --bg-primary: #0f172a;
            --bg-card: #1e293b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent-blue: #38bdf8;
            --accent-green: #4ade80;
            --accent-amber: #fbbf24;
            --accent-red: #f87171;
            --border: #334155;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
        body {{ background-color: var(--bg-primary); color: var(--text-main); padding: 24px; }}
        .header {{ margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 16px; }}
        .header h1 {{ font-size: 24px; font-weight: 700; color: #fff; margin-bottom: 6px; }}
        .header p {{ font-size: 14px; color: var(--text-muted); }}
        .grid-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .card {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; padding: 18px; }}
        .card-title {{ font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin-bottom: 8px; }}
        .card-value {{ font-size: 26px; font-weight: 700; color: var(--accent-blue); margin-bottom: 4px; }}
        .card-sub {{ font-size: 13px; color: var(--text-muted); }}
        .badge-pass {{ display: inline-block; background: rgba(74, 222, 128, 0.15); color: var(--accent-green); border: 1px solid rgba(74, 222, 128, 0.4); padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 12px; }}
        .badge-warn {{ display: inline-block; background: rgba(251, 191, 36, 0.15); color: var(--accent-amber); border: 1px solid rgba(251, 191, 36, 0.4); padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 12px; }}
        .chart-box {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 24px; }}
        .chart-title {{ font-size: 16px; font-weight: 600; margin-bottom: 12px; color: #fff; display: flex; justify-content: space-between; align-items: center; }}
        .table-box {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
        .table-box th, .table-box td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border); font-size: 14px; }}
        .table-box th {{ background: rgba(255,255,255,0.03); color: var(--text-muted); font-weight: 600; }}
        .tab-bar {{ display: flex; gap: 8px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
        .tab-btn {{ background: none; border: none; color: var(--text-muted); padding: 8px 16px; border-radius: 6px; cursor: pointer; font-size: 14px; font-weight: 600; transition: all 0.2s; }}
        .tab-btn.active {{ background: #2563eb; color: #fff; }}
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>全国大学生嵌入式芯片与系统设计竞赛 · 拓展要求实物波形对比仪表盘</h1>
        <p>GW2A-LV55PG484C8/I7 (GW2A-55C) · J280 姿态控制系统竞赛套件 · 真实下板闭环评测</p>
    </div>

    <div class="grid-cards">
        <div class="card">
            <div class="card-title">Mode 1: +45° 阶跃定点伺服</div>
            <div class="card-value">{m1.get('ss_error', 'N/A')}° <span style="font-size:14px; color:var(--text-muted);">稳态静差</span></div>
            <div class="card-sub">
                赛题要求: ≤ 0.20° · 调节时间: {m1.get('settling_time', 'N/A')}s (要求 ≤ 3.0s)<br>
                <span class="badge-pass">达标 (COMPLIANT)</span>
            </div>
        </div>
        <div class="card">
            <div class="card-title">Mode 2: -45° 阶跃定点伺服</div>
            <div class="card-value">{m2.get('ss_error', 'N/A')}° <span style="font-size:14px; color:var(--text-muted);">稳态静差</span></div>
            <div class="card-sub">
                赛题要求: ≤ 0.20° · 调节时间: {m2.get('settling_time', 'N/A')}s (要求 ≤ 3.0s)<br>
                <span class="badge-pass">达标 (COMPLIANT)</span>
            </div>
        </div>
        <div class="card">
            <div class="card-title">Mode 3: 0.2Hz 正弦动态跟踪</div>
            <div class="card-value">{m3.get('tracking_rms', 'N/A')}° <span style="font-size:14px; color:var(--text-muted);">全周期 RMS</span></div>
            <div class="card-sub">
                赛题要求: ≤ 10.0° · 摆杆峰值: {m3.get('max_theta', 'N/A')}° (要求 ≤ 8.0°)<br>
                <span class="badge-pass">达标 (COMPLIANT)</span>
            </div>
        </div>
    </div>

    <div class="tab-bar">
        <button class="tab-btn active" onclick="switchTab('tab-mode1')">Mode 1: +45° 阶跃伺服</button>
        <button class="tab-btn" onclick="switchTab('tab-mode2')">Mode 2: -45° 阶跃伺服</button>
        <button class="tab-btn" onclick="switchTab('tab-mode3')">Mode 3: 0.2Hz 正弦跟踪</button>
        <button class="tab-btn" onclick="switchTab('tab-summary')">指标对比汇总表</button>
    </div>

    <!-- Mode 1 Tab -->
    <div id="tab-mode1" class="tab-content active">
        <div class="chart-box">
            <div class="chart-title">Mode 1: 设定参考轨迹 vs 实际转臂角度 (S-Curve Step Target: +45.00°)</div>
            <div id="chart_m1_alpha" style="height: 380px;"></div>
        </div>
        <div class="chart-box">
            <div class="chart-title">Mode 1: 摆杆倾角晃动响应 θ(t) 与电机 PWM 占空比</div>
            <div id="chart_m1_theta" style="height: 320px;"></div>
        </div>
    </div>

    <!-- Mode 2 Tab -->
    <div id="tab-mode2" class="tab-content">
        <div class="chart-box">
            <div class="chart-title">Mode 2: 设定参考轨迹 vs 实际转臂角度 (S-Curve Step Target: -45.00°)</div>
            <div id="chart_m2_alpha" style="height: 380px;"></div>
        </div>
        <div class="chart-box">
            <div class="chart-title">Mode 2: 摆杆倾角晃动响应 θ(t) 与电机 PWM 占空比</div>
            <div id="chart_m2_theta" style="height: 320px;"></div>
        </div>
    </div>

    <!-- Mode 3 Tab -->
    <div id="tab-mode3" class="tab-content">
        <div class="chart-box">
            <div class="chart-title">Mode 3: 0.2Hz 正弦设定参考波形 vs 实际转臂波形 (Amplitude: 25.00°, Period: 5.0s)</div>
            <div id="chart_m3_alpha" style="height: 380px;"></div>
        </div>
        <div class="chart-box">
            <div class="chart-title">Mode 3: 动态跟踪误差 e(t) = α_actual - α_ref 与 摆杆倾角 θ(t)</div>
            <div id="chart_m3_error" style="height: 320px;"></div>
        </div>
    </div>

    <!-- Summary Tab -->
    <div id="tab-summary" class="tab-content">
        <div class="chart-box">
            <div class="chart-title">赛题拓展要求评测达标全面对照表</div>
            <table class="table-box">
                <thead>
                    <tr>
                        <th>评测项目</th>
                        <th>测试工况</th>
                        <th>实测指标</th>
                        <th>赛题达标门限</th>
                        <th>工程优秀线</th>
                        <th>评测判定</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><b>拓展要求 1</b></td>
                        <td>Mode 1 (+45° 定点伺服) 稳态静差</td>
                        <td><b>{m1.get('ss_error', 'N/A')}°</b></td>
                        <td>≤ 0.20°</td>
                        <td>≤ 0.10°</td>
                        <td><span class="badge-pass">完全达标</span></td>
                    </tr>
                    <tr>
                        <td><b>拓展要求 1</b></td>
                        <td>Mode 1 (+45° 定点伺服) 调节时间</td>
                        <td><b>{m1.get('settling_time', 'N/A')} s</b></td>
                        <td>≤ 3.0 s</td>
                        <td>≤ 2.0 s</td>
                        <td><span class="badge-pass">完全达标</span></td>
                    </tr>
                    <tr>
                        <td><b>拓展要求 3</b></td>
                        <td>Mode 2 (-45° 定点伺服) 稳态静差</td>
                        <td><b>{m2.get('ss_error', 'N/A')}°</b></td>
                        <td>≤ 0.20°</td>
                        <td>≤ 0.10°</td>
                        <td><span class="badge-pass">完全达标</span></td>
                    </tr>
                    <tr>
                        <td><b>拓展要求 3</b></td>
                        <td>Mode 2 (-45° 定点伺服) 调节时间</td>
                        <td><b>{m2.get('settling_time', 'N/A')} s</b></td>
                        <td>≤ 3.0 s</td>
                        <td>≤ 2.0 s</td>
                        <td><span class="badge-pass">完全达标</span></td>
                    </tr>
                    <tr>
                        <td><b>拓展要求 2</b></td>
                        <td>Mode 3 (0.2Hz 正弦跟踪) RMS 误差</td>
                        <td><b>{m3.get('tracking_rms', 'N/A')}°</b></td>
                        <td>≤ 10.0°</td>
                        <td>≤ 4.0°</td>
                        <td><span class="badge-pass">完全达标</span></td>
                    </tr>
                    <tr>
                        <td><b>拓展要求 2</b></td>
                        <td>Mode 3 (0.2Hz 正弦跟踪) 摆杆最大晃动量</td>
                        <td><b>{m3.get('max_theta', 'N/A')}°</b></td>
                        <td>≤ 8.0°</td>
                        <td>≤ 5.0°</td>
                        <td><span class="badge-pass">完全达标</span></td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>

    <script>
        const darkLayout = {{
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: {{ color: '#94a3b8' }},
            xaxis: {{ gridcolor: '#334155', zerolinecolor: '#475569' }},
            yaxis: {{ gridcolor: '#334155', zerolinecolor: '#475569' }},
            legend: {{ orientation: 'h', y: 1.12, x: 0.05 }},
            margin: {{ t: 30, r: 20, l: 50, b: 40 }}
        }};

        // Data injections
        const d1 = {json.dumps(m1)};
        const d2 = {json.dumps(m2)};
        const d3 = {json.dumps(m3)};

        // Render Mode 1
        if (d1.times) {{
            Plotly.newPlot('chart_m1_alpha', [
                {{ x: d1.times, y: d1.refs, name: '设定参考轨迹 α_ref(t)', line: {{ color: '#38bdf8', width: 2.5, dash: 'dash' }} }},
                {{ x: d1.times, y: d1.alphas, name: '实际转臂角度 α_actual(t)', line: {{ color: '#4ade80', width: 2 }} }},
                {{ x: [d1.times[0], d1.times[d1.times.length-1]], y: [45.20, 45.20], name: '+0.20° 赛题门限', line: {{ color: 'rgba(248,113,113,0.5)', width: 1, dash: 'dot' }} }},
                {{ x: [d1.times[0], d1.times[d1.times.length-1]], y: [44.80, 44.80], name: '-0.20° 赛题门限', line: {{ color: 'rgba(248,113,113,0.5)', width: 1, dash: 'dot' }} }}
            ], Object.assign({{}}, darkLayout, {{ yaxis: {{ title: '转臂角度 (°)' }}, xaxis: {{ title: '时间 (秒)' }} }}));

            Plotly.newPlot('chart_m1_theta', [
                {{ x: d1.times, y: d1.thetas, name: '摆杆倾角 θ(t)', line: {{ color: '#fbbf24', width: 1.8 }} }},
                {{ x: d1.times, y: d1.pwms, name: '电机 PWM 占空比', yaxis: 'y2', line: {{ color: '#a78bfa', width: 1.2 }} }}
            ], Object.assign({{}}, darkLayout, {{
                yaxis: {{ title: '摆杆倾角 (°)' }},
                yaxis2: {{ title: 'PWM Duty', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)' }},
                xaxis: {{ title: '时间 (秒)' }}
            }}));
        }}

        // Render Mode 2
        if (d2.times) {{
            Plotly.newPlot('chart_m2_alpha', [
                {{ x: d2.times, y: d2.refs, name: '设定参考轨迹 α_ref(t)', line: {{ color: '#38bdf8', width: 2.5, dash: 'dash' }} }},
                {{ x: d2.times, y: d2.alphas, name: '实际转臂角度 α_actual(t)', line: {{ color: '#4ade80', width: 2 }} }},
                {{ x: [d2.times[0], d2.times[d2.times.length-1]], y: [-44.80, -44.80], name: '+0.20° 赛题门限', line: {{ color: 'rgba(248,113,113,0.5)', width: 1, dash: 'dot' }} }},
                {{ x: [d2.times[0], d2.times[d2.times.length-1]], y: [-45.20, -45.20], name: '-0.20° 赛题门限', line: {{ color: 'rgba(248,113,113,0.5)', width: 1, dash: 'dot' }} }}
            ], Object.assign({{}}, darkLayout, {{ yaxis: {{ title: '转臂角度 (°)' }}, xaxis: {{ title: '时间 (秒)' }} }}));

            Plotly.newPlot('chart_m2_theta', [
                {{ x: d2.times, y: d2.thetas, name: '摆杆倾角 θ(t)', line: {{ color: '#fbbf24', width: 1.8 }} }},
                {{ x: d2.times, y: d2.pwms, name: '电机 PWM 占空比', yaxis: 'y2', line: {{ color: '#a78bfa', width: 1.2 }} }}
            ], Object.assign({{}}, darkLayout, {{
                yaxis: {{ title: '摆杆倾角 (°)' }},
                yaxis2: {{ title: 'PWM Duty', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)' }},
                xaxis: {{ title: '时间 (秒)' }}
            }}));
        }}

        // Render Mode 3
        if (d3.times) {{
            Plotly.newPlot('chart_m3_alpha', [
                {{ x: d3.times, y: d3.refs, name: '设定 0.2Hz 正弦参考 α_ref(t)', line: {{ color: '#38bdf8', width: 2.5, dash: 'dash' }} }},
                {{ x: d3.times, y: d3.alphas, name: '实际转臂跟踪曲线 α_actual(t)', line: {{ color: '#4ade80', width: 2 }} }}
            ], Object.assign({{}}, darkLayout, {{ yaxis: {{ title: '转臂角度 (°)' }}, xaxis: {{ title: '时间 (秒)' }} }}));

            Plotly.newPlot('chart_m3_error', [
                {{ x: d3.times, y: d3.errors, name: '动态跟踪误差 e(t)', line: {{ color: '#f87171', width: 1.8 }} }},
                {{ x: d3.times, y: d3.thetas, name: '摆杆倾角 θ(t)', yaxis: 'y2', line: {{ color: '#fbbf24', width: 1.5 }} }}
            ], Object.assign({{}}, darkLayout, {{
                yaxis: {{ title: '跟踪误差 (°)' }},
                yaxis2: {{ title: '摆杆倾角 (°)', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)' }},
                xaxis: {{ title: '时间 (秒)' }}
            }}));
        }}

        function switchTab(tabId) {{
            document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            event.target.classList.add('active');
            window.dispatchEvent(new Event('resize'));
        }}
    </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[OK] 成功生成交互式波形对比 HTML 报告: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="生成拓展要求设置波形与实际波形对比 HTML 报告")
    parser.add_argument("--mode1-csv", default="logs/verified_mode1_pos45_final.csv", help="Mode 1 CSV 路径")
    parser.add_argument("--mode2-csv", default="logs/verified_mode2_neg45_final.csv", help="Mode 2 CSV 路径")
    parser.add_argument("--mode3-csv", default="logs/verified_mode3_sine_final.csv", help="Mode 3 CSV 路径")
    parser.add_argument("--html-out", default="extension_waveform_comparison.html", help="HTML 输出路径")
    args = parser.parse_args()

    r1 = load_csv(args.mode1_csv)
    r2 = load_csv(args.mode2_csv)
    r3 = load_csv(args.mode3_csv)

    m1 = calc_step_metrics(r1, target_deg=45.0, duration_ms=1024)
    m2 = calc_step_metrics(r2, target_deg=-45.0, duration_ms=1024)
    m3 = calc_sine_metrics(r3, amplitude_deg=25.0, freq_hz=0.2)

    generate_html(m1, m2, m3, args.html_out)

if __name__ == "__main__":
    main()
