#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 姿态控制系统 —— 遥测 CSV 标准化指标分析 (纯标准库，可离线运行)
全国大学生嵌入式芯片与系统设计竞赛 - 选题一：基于 FPGA 的实时姿态控制系统

为什么需要这个模块:
  项目里历史分析脚本各自定义口径（有的把 alpha 相对 0° 当静差、有的把
  10 s 起摆段和 25 s 平衡段混在一起），导致同一份数据会得出不同结论。
  本模块固定一套口径，调参工作流、归档报告和人工复核都调用它。

固定口径:
  1. 只分析“最后一段连续 state==2”的平衡段；
  2. 剔除进入平衡后的前 settle_s 秒（默认 2 s，避开接杆瞬态）；
  3. 振幅类指标取平衡段最后 last_s 秒（默认 10 s）；
  4. 转臂指标围绕该窗口均值计算（模式 0 锁定捕获角，不能以 0° 为参考）；
  5. PK3 饱和阈值按当前 K3 动态计算（20° × K3 × 83.333），不能用固定 68；
  6. 2→1 或 2→3 记为跌落；收尾时 2→0 的停机不计跌落。

用法:
  python tools/tune_metrics.py a.csv b.csv
  python tools/tune_metrics.py a.csv --params -16000 -500 -3000 -2000 -3200 857222
  python tools/tune_metrics.py a.csv --json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence

CSV_FIELDS = [
    "timestamp", "state", "motor_en", "calib_done", "soft_limit", "key_mask",
    "raw_adc", "zero_offset", "theta_deg", "alpha_deg", "pulse_cnt", "pwm_duty",
    "pk1", "pk2", "pk3", "pk4",
]

# 物理标度: 12 V 对应 1000 PWM
PWM_PER_VOLT = 1000.0 / 12.0


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_csv(path: str) -> List[Dict[str, Any]]:
    """读取 12/16 列遥测 CSV，统一成 float/int 字典。"""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            if not raw:
                continue
            row: Dict[str, Any] = {}
            for key, value in raw.items():
                if key is None:
                    continue
                key = key.strip()
                if key == "key_mask":
                    row[key] = value
                else:
                    row[key] = _num(value)
            if "timestamp" not in row or "state" not in row:
                continue
            row["state"] = int(row["state"])
            row["motor_en"] = int(row.get("motor_en", 0))
            row["calib_done"] = int(row.get("calib_done", 0))
            if "pulse_cnt" in row and row["pulse_cnt"] is not None:
                row["alpha_deg"] = row["pulse_cnt"] * (360.0 / 1040.0)
            row["soft_limit"] = int(row.get("soft_limit", 0))
            rows.append(row)
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def write_csv(path: str, frames: Sequence[Dict[str, Any]]) -> None:
    """写出全字段 CSV；缺失的 pk 字段留空。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in frames:
            out = {}
            for field in CSV_FIELDS:
                value = row.get(field, "")
                if isinstance(value, float):
                    out[field] = f"{value:.4f}" if field == "timestamp" else (
                        f"{value:g}" if not value.is_integer() else f"{int(value)}"
                    )
                else:
                    out[field] = value
            writer.writerow(out)


def _median_dt(rows: Sequence[Dict[str, Any]]) -> float:
    diffs = [rows[i]["timestamp"] - rows[i - 1]["timestamp"] for i in range(1, len(rows))]
    diffs = [d for d in diffs if d > 1e-9]
    return statistics.median(diffs) if diffs else 0.0


def _dominant_freq(rows: Sequence[Dict[str, Any]], key: str,
                   fmin: float = 0.05, fmax: float = 2.0, df: float = 0.005) -> Optional[float]:
    """纯标准库 DFT，找 0.05~2 Hz 的主频。数据不足时返回 None。"""
    if len(rows) < 16:
        return None
    dt = _median_dt(rows)
    if dt <= 0:
        return None
    x = [r.get(key, 0.0) for r in rows]
    mean_x = statistics.mean(x)
    x = [v - mean_x for v in x]
    best_f, best_p = None, -1.0
    f = fmin
    n = len(x)
    while f <= fmax + 1e-9:
        re = im = 0.0
        w = 2.0 * math.pi * f * dt
        for i, v in enumerate(x):
            re += v * math.cos(w * i)
            im -= v * math.sin(w * i)
        p = re * re + im * im
        if p > best_p:
            best_p, best_f = p, f
        f += df
    return best_f


def _pk3_saturation(rows: Sequence[Dict[str, Any]], k3_q10: Optional[float]) -> Optional[float]:
    """
    PK3 限幅值是 20° × K3(Q10) × (1000/12)。
    统计 |PK3| 落在该限幅 ±10% 内的比例；没有 K3 或没有 pk3 列时返回 None。
    """
    if k3_q10 is None:
        return None
    vals = [abs(r["pk3"]) for r in rows if "pk3" in r]
    if not vals:
        return None
    limit = math.radians(20.0) * (abs(k3_q10) / 1024.0) * PWM_PER_VOLT
    if limit <= 1.0:
        return None
    lo, hi = 0.9 * limit, 1.1 * limit
    return 100.0 * sum(1 for v in vals if lo <= v <= hi) / len(vals)


def _segment_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """找出最后一段连续 state==2，并统计进/出平衡次数。"""
    if not rows:
        return {"entries": 0, "falls": 0, "segment": []}
    entries = 0
    falls = 0
    for i in range(1, len(rows)):
        prev_state = rows[i - 1]["state"]
        state = rows[i]["state"]
        if state == 2 and prev_state != 2:
            entries += 1
        if prev_state == 2 and state in (1, 3):
            falls += 1
    # 从后往前找最后一段 state==2
    end = None
    for i in range(len(rows) - 1, -1, -1):
        if rows[i]["state"] == 2:
            end = i
            break
    if end is None:
        return {"entries": entries, "falls": falls, "segment": []}
    start = end
    while start > 0 and rows[start - 1]["state"] == 2:
        start -= 1
    return {"entries": entries, "falls": falls, "segment": rows[start:end + 1]}


def analyze_rows(rows: Sequence[Dict[str, Any]],
                 params: Optional[Dict[str, float]] = None,
                 settle_s: float = 2.0,
                 last_s: float = 10.0,
                 min_balance_s: float = 10.0,
                 th_limit: float = 5.0) -> Dict[str, Any]:
    """对一份遥测数据计算固定口径指标。"""
    params = params or {}
    result: Dict[str, Any] = {
        "source_rows": len(rows),
        "status": "no_balance",
        "settle_s": settle_s,
        "last_s": last_s,
        "params": dict(params),
    }
    if not rows:
        result["rank_key"] = [1, 1e9, 1e9, 1e9, 1e9]
        return result

    run_time = max(0.0, rows[-1]["timestamp"] - rows[0]["timestamp"])
    result["run_time_s"] = run_time
    seg_info = _segment_stats(rows)
    seg = seg_info["segment"]
    result.update({
        "balance_entries": seg_info["entries"],
        "falls": seg_info["falls"],
        "soft_limit": int(max((r.get("soft_limit", 0) for r in rows), default=0)),
    })
    if not seg:
        result["rank_key"] = [1, 1e9, 1e9, 1e9, 1e9]
        return result

    t0, t1 = seg[0]["timestamp"], seg[-1]["timestamp"]
    duration = max(0.0, t1 - t0)
    result["balance_time_s"] = duration
    result["balance_start_s"] = t0 - rows[0]["timestamp"]
    result["bal_ratio"] = 100.0 * duration / run_time if run_time > 0 else 0.0

    steady = [r for r in seg if r["timestamp"] - t0 >= settle_s]
    if len(steady) < 5:
        steady = seg
    last = [r for r in steady if r["timestamp"] >= t1 - last_s] if last_s > 0 else steady
    if len(last) < 5:
        last = steady

    th_steady = [r.get("theta_deg", 0.0) for r in steady]
    th_last = [r.get("theta_deg", 0.0) for r in last]
    al_last = [r.get("alpha_deg", 0.0) for r in last]
    pwm_steady = [abs(r.get("pwm_duty", 0.0)) for r in steady]
    pwm_last = [abs(r.get("pwm_duty", 0.0)) for r in last]

    def rms(vals: Sequence[float]) -> float:
        return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else 0.0

    al_mean = statistics.mean(al_last) if al_last else 0.0
    al_rms_ac = math.sqrt(sum((v - al_mean) ** 2 for v in al_last) / len(al_last)) if al_last else 0.0
    al_pp = (max(al_last) - min(al_last)) if al_last else 0.0

    al_all = [r.get("alpha_deg", 0.0) for r in steady]
    al_travel = sum(abs(al_all[i] - al_all[i - 1]) for i in range(1, len(al_all)))
    al_reversals = 0
    for i in range(2, len(al_all)):
        d1 = al_all[i - 1] - al_all[i - 2]
        d2 = al_all[i] - al_all[i - 1]
        if abs(d1) > 0.5 and abs(d2) > 0.5 and d1 * d2 < 0:
            al_reversals += 1

    pwm_diffs = [abs(pwm_steady[i] - pwm_steady[i - 1]) for i in range(1, len(pwm_steady))]

    def pct(vals: Sequence[float], q: float) -> float:
        if not vals:
            return 0.0
        ordered = sorted(vals)
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    k3 = params.get("K3")
    pk3_sat = _pk3_saturation(steady, k3)

    result.update({
        "status": "ok",
        "th_rms": rms(th_steady),
        "th_pp": (max(th_steady) - min(th_steady)) if th_steady else 0.0,
        "th_max": max((abs(v) for v in th_steady), default=0.0),
        "th_gt11_pct": 100.0 * sum(1 for v in th_steady if abs(v) > 11.0) / len(th_steady) if th_steady else 0.0,
        "th_gt20_pct": 100.0 * sum(1 for v in th_steady if abs(v) > 20.0) / len(th_steady) if th_steady else 0.0,
        "th_rms_last": rms(th_last),
        "th_pp_last": (max(th_last) - min(th_last)) if th_last else 0.0,
        "al_mean": al_mean,
        "al_rms_ac": al_rms_ac,
        "al_pp": al_pp,
        "al_travel_deg": al_travel,
        "al_reversals": al_reversals,
        "pwm_rms": rms(pwm_steady),
        "pwm_p99": pct(pwm_steady, 0.99),
        "pwm_max": max(pwm_steady, default=0.0),
        "pwm_p99_last": pct(pwm_last, 0.99),
        "pwm_chatter": rms(pwm_diffs),
        "pwm_gt400_pct": 100.0 * sum(1 for v in pwm_steady if v > 400.0) / len(pwm_steady) if pwm_steady else 0.0,
        "pk3_sat_pct": pk3_sat,
        "pk3_mean_abs": statistics.mean([abs(r["pk3"]) for r in steady if "pk3" in r]) if any("pk3" in r for r in steady) else None,
        "pk4_mean_abs": statistics.mean([abs(r["pk4"]) for r in steady if "pk4" in r]) if any("pk4" in r for r in steady) else None,
        "raw_mean_last": statistics.mean([r.get("raw_adc", 0.0) for r in last]) if last else None,
        "zero_offset": statistics.median([r.get("zero_offset", 0.0) for r in last]) if last else None,
        "freq_al_hz": _dominant_freq(last, "alpha_deg"),
        "freq_th_hz": _dominant_freq(last, "theta_deg"),
    })

    short = duration < min_balance_s or len(steady) < 5
    if short:
        result["status"] = "short_balance"
    valid = (
        result["status"] == "ok"
        and result["falls"] == 0
        and result["soft_limit"] == 0
        and result["th_rms"] <= th_limit
    )
    result["valid"] = bool(valid)
    # 字典序排序键: 先合法；合法内部按 AL pp / AL RMS / TH RMS / PWM p99。
    # 非法内部先按“还差多少平衡时长”排序，避免短片段的小振幅排到长片段前面。
    if valid:
        result["rank_key"] = [
            0,
            round(result["al_pp"], 6),
            round(result["al_rms_ac"], 6),
            round(result["th_rms"], 6),
            round(result["pwm_p99"], 6),
        ]
    else:
        result["rank_key"] = [
            1,
            round(max(0.0, min_balance_s - duration), 6),
            round(result["al_pp"], 6),
            round(result["al_rms_ac"], 6),
            round(result["th_rms"], 6),
        ]
    result["score"] = (
        result["al_pp"] + result["al_rms_ac"] + 2.0 * result["th_rms"]
        + 0.02 * result["pwm_p99"] + (0.0 if valid else 1000.0)
    )
    return result


def analyze_csv(path: str, params: Optional[Dict[str, float]] = None, **kwargs: Any) -> Dict[str, Any]:
    rows = load_csv(path)
    result = analyze_rows(rows, params=params, **kwargs)
    result["csv"] = os.path.abspath(path)
    return result


def _params_from_sequence(values: Optional[Sequence[float]]) -> Dict[str, float]:
    if not values:
        return {}
    names = ["K1", "K2", "K3", "K4_min", "K4_max", "KICK"]
    return {name: values[i] for i, name in enumerate(names) if i < len(values)}


def format_row(label: str, m: Dict[str, Any]) -> str:
    def f(key: str, fmt: str = "%.2f", default: str = "-") -> str:
        value = m.get(key)
        return default if value is None else fmt % value

    return (
        "%-24s %-13s %6s %6s %6s %6s %6s %6s %6s %6s %3s %5s" % (
            label[:24], m.get("status", "?"),
            f("th_rms"), f("th_pp"), f("th_gt11_pct", "%.0f"),
            f("al_pp"), f("al_rms_ac"), f("pwm_p99", "%.0f"),
            f("pk3_sat_pct", "%.0f"), f("bal_ratio", "%.0f"),
            str(m.get("falls", "-")),
            "YES" if m.get("valid") else "no",
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J280 遥测 CSV 标准化指标分析")
    parser.add_argument("csv", nargs="+", help="遥测 CSV 文件")
    parser.add_argument("--params", type=float, nargs="+", default=None,
                        help="参数: K1 K2 K3 K4_min K4_max [KICK] (用于动态 PK3 饱和阈值)")
    parser.add_argument("--settle", type=float, default=2.0, help="剔除进入平衡后的前 N 秒")
    parser.add_argument("--last", type=float, default=10.0, help="振幅指标使用最后 N 秒")
    parser.add_argument("--min-balance", type=float, default=10.0, help="判定有效所需最短平衡时长")
    parser.add_argument("--th-limit", type=float, default=5.0,
                        help="判定有效允许的 TH RMS 上限 (赛题判据 5.0°)")
    parser.add_argument("--json", action="store_true", help="输出 JSON（供工作流消费）")
    args = parser.parse_args(argv)

    params = _params_from_sequence(args.params)
    results = []
    for path in args.csv:
        metrics = analyze_csv(path, params=params, settle_s=args.settle,
                              last_s=args.last, min_balance_s=args.min_balance,
                              th_limit=args.th_limit)
        metrics["label"] = os.path.basename(path)
        results.append(metrics)

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    print("%-24s %-13s %6s %6s %6s %6s %6s %6s %6s %6s %3s %5s" % (
        "file", "status", "THrms", "THpp", ">11%", "ALpp", "ALrms", "PWM99",
        "PK3sat", "bal%", "fall", "valid"))
    print("-" * 112)
    for m in results:
        print(format_row(m["label"], m))
    return 0


if __name__ == "__main__":
    sys.exit(main())