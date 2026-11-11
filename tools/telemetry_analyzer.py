#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 姿态控制系统 —— 硬件串口遥测数据深度诊断分析引擎 (Telemetry Analyzer)
全国大学生嵌入式芯片与系统设计竞赛 - 选题一：基于 FPGA 的实时姿态控制系统

本模块专为 Subagent 及后台无污染分析设计:
1. 解析由 hil_serial_tuner.py 导出的 1ms 遥测 CSV 文件
2. 提取全流程姿态动力学特征 (起摆、狭角捕获、倒立自平衡、稳态静差、PWM高频毛刺)
3. 自动匹配并诊断 J280 硬件现场 4 大典型机械痛点 (提前接杆/冲顶欠冲/L型偏心/电压饱和)
4. 输出紧凑 JSON 评分与 Markdown 诊断报告，防止主上下文被大量原始串口数据污染
=============================================================================
"""

import sys
import os
import json
import argparse
from typing import Dict, List, Any, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    from diagnostic_engine import analyze_telemetry
    from report_generator import generate_markdown_report, generate_html_report
except ImportError:
    analyze_telemetry = None
    generate_markdown_report = None
    generate_html_report = None

def analyze_csv(csv_path: str) -> Dict[str, Any]:
    if not os.path.exists(csv_path):
        return {"error": f"File not found: {csv_path}", "status": "error"}

    if analyze_telemetry:
        res = analyze_telemetry(csv_path)
        res["csv_path"] = csv_path
        if "score" not in res and "overall_score" in res:
            res["score"] = res["overall_score"]
        subs = res.get("subsystems", {})
        if "th_rms_deg" not in res:
            res["th_rms_deg"] = subs.get("attitude_stiffness", {}).get("metrics", {}).get("th_rms_deg")
        if "al_err_deg" not in res:
            res["al_err_deg"] = subs.get("arm_autorotation", {}).get("metrics", {}).get("al_err_mean_deg")
        if "al_drift_rate_deg_s" not in res:
            res["al_drift_rate_deg_s"] = subs.get("arm_autorotation", {}).get("metrics", {}).get("omega_avg_deg_s")
        if "pwm_chatter" not in res:
            res["pwm_chatter"] = subs.get("damping_chatter", {}).get("metrics", {}).get("pwm_diff_mean")
        if "pwm_sat_ratio" not in res:
            sat_pct = subs.get("actuator_margin", {}).get("metrics", {}).get("pwm_sat_ratio_pct")
            res["pwm_sat_ratio"] = (sat_pct / 100.0) if sat_pct is not None else 0.0
        if "min_abs_theta_deg" not in res:
            res["min_abs_theta_deg"] = subs.get("swingup_catch", {}).get("metrics", {}).get("min_abs_theta_deg")
        if "diagnoses" not in res:
            all_diags = []
            if res.get("root_cause_summary"):
                all_diags.append(res["root_cause_summary"])
            for s in subs.values():
                for d in s.get("diagnoses", []):
                    if d not in all_diags:
                        all_diags.append(d)
            res["diagnoses"] = all_diags
        return res

    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()
        headers = [h.strip() for h in header_line.split(",")]
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != len(headers):
                continue
            try:
                row = {
                    "timestamp": float(parts[0]),
                    "state": int(parts[1]),
                    "motor_en": int(parts[2]),
                    "calib_done": int(parts[3]),
                    "soft_limit": int(parts[4]),
                    "key_mask": parts[5],
                    "raw_adc": int(parts[6]),
                    "zero_offset": int(parts[7]),
                    "theta_deg": int(parts[8]),
                    "alpha_deg": int(parts[9]),
                    "pulse_cnt": int(parts[10]),
                    "pwm_duty": int(parts[11]),
                }
                rows.append(row)
            except ValueError:
                continue

    if not rows:
        return {"error": "No valid telemetry rows found in file", "status": "empty"}

    total_frames = len(rows)
    t_start = rows[0]["timestamp"]
    t_end = rows[-1]["timestamp"]
    duration = max(0.001, t_end - t_start)
    sample_rate_hz = total_frames / duration if duration > 0 else 0

    # 1. 状态分布
    state_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for r in rows:
        s = r["state"]
        if s in state_counts:
            state_counts[s] += 1

    bal_frames = [r for r in rows if r["state"] == 2]
    bal_ratio = len(bal_frames) / total_frames if total_frames > 0 else 0.0

    # 2. 起摆与接杆特征
    swing_frames = [r for r in rows if r["state"] == 1]
    time_to_first_bal = None
    catch_frame = None
    prev_s = rows[0]["state"]
    catch_events = []
    for i, r in enumerate(rows):
        cur_s = r["state"]
        if prev_s == 1 and cur_s == 2:
            catch_events.append(r)
            if time_to_first_bal is None:
                time_to_first_bal = r["timestamp"] - t_start
                catch_frame = r
        prev_s = cur_s

    # 最小接近倒立点偏角 (倒立点偏角越小代表起摆冲得越高)
    min_abs_theta = min(abs(r["theta_deg"]) for r in rows)

    # 3. 倒立平衡态指标
    th_rms = 99.0
    th_max = 99.0
    al_err = 99.0
    al_max = 99.0
    al_drift_rate = 0.0
    pwm_chatter = 99.0
    pwm_rms = 99.0
    pwm_sat_ratio = 0.0

    if bal_frames:
        thetas = [r["theta_deg"] for r in bal_frames]
        alphas = [r["alpha_deg"] for r in bal_frames]
        pwms = [r["pwm_duty"] for r in bal_frames]

        th_rms = (sum(t ** 2 for t in thetas) / len(thetas)) ** 0.5
        th_max = max(abs(t) for t in thetas)
        al_err = sum(abs(a) for a in alphas) / len(alphas)
        al_max = max(abs(a) for a in alphas)

        # 漂移斜率 (线性回归评估转臂单向偏航, deg/s)
        if len(bal_frames) > 10:
            bal_t = [r["timestamp"] - bal_frames[0]["timestamp"] for r in bal_frames]
            t_mean = sum(bal_t) / len(bal_t)
            a_mean = sum(alphas) / len(alphas)
            num = sum((bal_t[i] - t_mean) * (alphas[i] - a_mean) for i in range(len(bal_t)))
            den = sum((bal_t[i] - t_mean) ** 2 for i in range(len(bal_t)))
            al_drift_rate = (num / den) if den > 1e-6 else 0.0

        # PWM 差分抖动
        pwm_diffs = [abs(pwms[i] - pwms[i-1]) for i in range(1, len(pwms))]
        pwm_chatter = (sum(d ** 2 for d in pwm_diffs) / len(pwm_diffs)) ** 0.5 if pwm_diffs else 0.0
        pwm_rms = (sum(p ** 2 for p in pwms) / len(pwms)) ** 0.5
        pwm_sat_frames = sum(1 for p in pwms if abs(p) >= 950)
        pwm_sat_ratio = pwm_sat_frames / len(pwms)

    # 4. 痛点与异常智能诊断
    diagnoses: List[str] = []
    pain_points_detected: Dict[str, bool] = {
        "pain_1_premature_catch": False,
        "pain_2_swing_undershoot": False,
        "pain_3_l_shape_drift": False,
        "pain_4_pwm_saturation": False,
    }

    # 痛点 1: 提前接杆摔落 (捕获角 |TH| > 11° 或接杆后迅速跌出平衡)
    if catch_events:
        for c in catch_events:
            if abs(c["theta_deg"]) > 11:
                pain_points_detected["pain_1_premature_catch"] = True
                diagnoses.append(f"【痛点1预警】检测到接杆偏角为 {c['theta_deg']}° (>11°)，存在提前接杆摔落风险！")
                break
    if len(catch_events) > 2 and bal_ratio < 0.5:
        pain_points_detected["pain_1_premature_catch"] = True
        diagnoses.append(f"【痛点1预警】接杆触发达 {len(catch_events)} 次但平衡保持率仅 {bal_ratio*100:.1f}%，频繁接杆跌落！")

    # 痛点 2: 起摆冲顶欠冲 (min_abs_theta > 12° 且始终未进入平衡)
    if bal_ratio < 0.1 and min_abs_theta > 12:
        pain_points_detected["pain_2_swing_undershoot"] = True
        diagnoses.append(f"【痛点2预警】起摆最高接近倒立点偏角仅 {min_abs_theta}° (>12°)，起摆冲顶欠冲，需增大 KICK 推力或摩擦补偿！")

    # 痛点 3: L型摆杆偏心单向滑落 (转臂单向漂移斜率 > 1.5°/s，或稳态偏角 AL 持续累积)
    if bal_frames and (abs(al_drift_rate) > 1.5 or (al_err > 10 and th_rms < 1.0)):
        pain_points_detected["pain_3_l_shape_drift"] = True
        diagnoses.append(f"【痛点3预警】转臂稳态偏角达 {al_err:.1f}°，单向漂移速率 {al_drift_rate:+.2f}°/s，吻合 L 型摆杆折弯偏心机理！建议微调 DEF_ZERO_OFFSET 约 50~90 码。")

    # 痛点 4: 电机电压饱和削波 (PWM >= 950 占比 > 5%)
    if pwm_sat_ratio > 0.05:
        pain_points_detected["pain_4_pwm_saturation"] = True
        diagnoses.append(f"【痛点4预警】PWM 饱和削波帧占比达 {pwm_sat_ratio*100:.1f}%，挤占摆杆平衡动力轨，建议收紧转臂动力限幅 ARM_ERR_SAT 或降低 K3/K4。")

    # 5. 综合打分
    if bal_ratio >= 0.2:
        score = th_rms * 30.0 + al_err * 15.0 + pwm_chatter * 0.20 + (1.0 - bal_ratio) * 100.0
        status = "balanced"
    else:
        score = 400.0 + min_abs_theta * 3.0 + (1.0 - bal_ratio) * 100.0
        status = "unbalanced"

    result = {
        "status": status,
        "score": round(score, 2),
        "total_frames": total_frames,
        "duration_sec": round(duration, 2),
        "sample_rate_hz": round(sample_rate_hz, 1),
        "bal_ratio": round(bal_ratio, 3),
        "time_to_first_bal": round(time_to_first_bal, 2) if time_to_first_bal else None,
        "min_abs_theta_deg": min_abs_theta,
        "th_rms_deg": round(th_rms, 3) if bal_frames else None,
        "th_max_deg": th_max if bal_frames else None,
        "al_err_deg": round(al_err, 3) if bal_frames else None,
        "al_max_deg": al_max if bal_frames else None,
        "al_drift_rate_deg_s": round(al_drift_rate, 3) if bal_frames else None,
        "pwm_chatter": round(pwm_chatter, 2) if bal_frames else None,
        "pwm_rms": round(pwm_rms, 2) if bal_frames else None,
        "pwm_sat_ratio": round(pwm_sat_ratio, 3) if bal_frames else None,
        "pain_points": pain_points_detected,
        "diagnoses": diagnoses,
        "csv_path": csv_path
    }
    return result

def main():
    parser = argparse.ArgumentParser(description="J280 遥测数据深度诊断分析引擎")
    parser.add_argument("csv_path", type=str, help="遥测 CSV 文件路径")
    parser.add_argument("--json", action="store_true", help="输出纯 JSON 格式结果")
    parser.add_argument("--markdown", action="store_true", help="输出格式化 Markdown 报告")
    args = parser.parse_args()

    res = analyze_csv(args.csv_path)

    if args.json or (not args.markdown):
        res_clean = {k: v for k, v in res.items() if k != "points"}
        print(json.dumps(res_clean, ensure_ascii=False, indent=2))

    if args.markdown:
        if generate_markdown_report and "subsystems" in res:
            print(generate_markdown_report(res))
        else:
            print("\n### 📊 硬件遥测闭环诊断分析报告\n")
            print(f"- **日志文件**: `{res.get('csv_path')}`")
            print(f"- **总采样时长**: {res.get('duration_sec')} 秒 ({res.get('total_frames')} 帧 @ {res.get('sample_rate_hz')} Hz)")
            print(f"- **倒立平衡保持率**: {res.get('bal_ratio', 0)*100:.1f} %")
            if res.get("time_to_first_bal"):
                print(f"- **首次进入平衡耗时**: {res.get('time_to_first_bal')} 秒")
            print(f"- **摆杆最高接近倒立点偏角**: {res.get('min_abs_theta_deg')}°")
            if res.get("th_rms_deg") is not None:
                print(f"- **摆杆残余抖动 RMS**: {res.get('th_rms_deg')}° (峰值: {res.get('th_max_deg')}°)")
                print(f"- **转臂稳态静差**: {res.get('al_err_deg')}° (漂移率: {res.get('al_drift_rate_deg_s'):+.2f}°/s)")
                print(f"- **执行器 PWM 抖动**: {res.get('pwm_chatter')} (饱和帧比例: {res.get('pwm_sat_ratio', 0)*100:.1f}%)")
            print(f"- **★ 综合性能评分**: **{res.get('score')}** (越低越优)")
            print("\n#### 🔍 机械与控制痛点诊断:")
            if res.get("diagnoses"):
                for d in res["diagnoses"]:
                    print(f"- {d}")
            else:
                print("- ✅ 未检测到显著痛点，起摆捕获平稳，平衡态维持良好！")

if __name__ == "__main__":
    main()
