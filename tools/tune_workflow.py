#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 姿态控制系统 —— 可自动化的实物调参工作流
全国大学生嵌入式芯片与系统设计竞赛 - 选题一：基于 FPGA 的实时姿态控制系统

设计目标:
  1. 复用 tools/hil_serial_tuner.py 的 24 字节参数注入与安全启停协议；
  2. 每次实验固定流程: 预检 -> 下发参数 -> 起摆 -> 等待入平衡 -> 采集
     N 秒 -> 自动急停 -> 保存 CSV -> 用 tune_metrics.py 统一口径打分；
  3. 所有结果追加到 logs/tuning/results.jsonl，可重新生成排行榜；
  4. 支持单次 (run)、计划批跑 (sweep)、坐标自动搜索 (auto) 三种模式；
  5. 硬件安全: 未标定/串口断开/软限位/保护态/跌落时立即停机。

依赖:
  串口模式需要 pyserial，请使用项目虚拟环境:
    .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py ...
  纯离线分析 (analyze/report/best) 用任意 Python 3.9+ 即可。

典型流程:
  # 0. 只读自检
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py check

  # 1. 单次实验
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py run \
      --label k4min_2400 --params -16000 -500 -3000 -2400 -3200 857222 \
      --duration 20

  # 2. 按 JSON 计划批跑
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py sweep \
      --plan tools/tuning_plan.example.json --duration 20

  # 3. 坐标自动搜索
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py auto \
      --start -16000 -500 -3000 -2000 -3200 857222 --rounds 2 --duration 20

  # 4. 汇总 / 下发 / 固化
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py report
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py apply-best
  .\\.venv\\Scripts\\python.exe tools\\tune_workflow.py flash-best
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import tune_metrics  # noqa: E402

try:
    from hil_serial_tuner import HilSerialTuner  # noqa: E402
    HAS_TUNER = True
except Exception as exc:  # pragma: no cover - only when pyserial missing
    HilSerialTuner = None  # type: ignore
    HAS_TUNER = False
    TUNER_IMPORT_ERROR = exc

DEFAULT_RESULTS = os.path.join(PROJECT_ROOT, "logs", "tuning", "results.jsonl")
DEFAULT_RUNS_DIR = os.path.join(PROJECT_ROOT, "logs", "tuning", "runs")
DEFAULT_SUMMARY = os.path.join(PROJECT_ROOT, "logs", "tuning", "summary.md")

# 遥测行解析: 兼容不带 PK1~PK4 的旧固件
FRAME_RE = re.compile(
    r"S=(\d+)\s+EN=(\d+)\s+CA=(\d+)\s+LM=(\d+)\s+K=([01]{4}).*?"
    r"ADC=(\d+)\s+ZR=(\d+).*?"
    r"TH=([+-]?\d+)\s+AL=([+-]?\d+).*?"
    r"PLS=([+-]?\d+)\s+PWM=([+-]?\d+)"
    r"(?:\s*\|\s*PK1=([+-]?\d+)\s+PK2=([+-]?\d+)\s+PK3=([+-]?\d+)\s+PK4=([+-]?\d+))?"
)

PARAM_NAMES = ["K1", "K2", "K3", "K4_min", "K4_max", "KICK"]


# =============================================================================
# 1. 基础工具
# =============================================================================
def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sanitize(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", text).strip("_") or "run"


def _params_from_list(values: Optional[Sequence[float]]) -> Dict[str, int]:
    if not values:
        return {}
    return {name: int(values[i]) for i, name in enumerate(PARAM_NAMES) if i < len(values)}


def _params_from_dict(data: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name in PARAM_NAMES + ["ZERO"]:
        if name in data and data[name] is not None:
            out[name] = int(data[name])
    return out


def _merged(base: Dict[str, int], override: Dict[str, Any]) -> Dict[str, int]:
    out = dict(base)
    out.update(_params_from_dict(override))
    return out


def _validate_params(params: Dict[str, int]) -> None:
    limits = {
        "K1": (-32768, 0), "K2": (-32768, 0), "K3": (-32768, 0),
        "K4_min": (-32768, 0), "K4_max": (-32768, 0),
        "KICK": (0, 2_000_000), "ZERO": (0, 4095),
    }
    for name, value in params.items():
        if name not in limits:
            continue
        lo, hi = limits[name]
        if not (lo <= value <= hi):
            raise ValueError(f"{name}={value} 超出协议允许范围 [{lo}, {hi}]")
    for name in ("K1", "K2", "K3", "K4_min", "K4_max"):
        if name in params and params[name] > 0:
            raise ValueError(f"{name} 应为负增益，收到 {params[name]}")


def _require_tuner() -> None:
    if not HAS_TUNER:
        raise RuntimeError(
            "串口依赖不可用（pyserial 未安装或导入失败）。请使用 "
            r".\.venv\Scripts\python.exe" + f" 运行本脚本。原始错误: {TUNER_IMPORT_ERROR if 'TUNER_IMPORT_ERROR' in globals() else 'unknown'}"
        )


# =============================================================================
# 2. 串口帧读取
# =============================================================================
def read_full_frame(ser: Any, timeout: float = 0.2) -> Optional[Dict[str, Any]]:
    """读取并解析一帧完整遥测（含可选 PK1~PK4）。"""
    deadline = time.time() + timeout
    old_timeout = getattr(ser, "timeout", None)
    try:
        ser.timeout = max(0.02, min(0.2, timeout))
        while time.time() < deadline:
            line = ser.readline()
            if not line:
                continue
            try:
                text = line.decode("ascii", errors="ignore").strip()
            except Exception:
                continue
            m = FRAME_RE.search(text)
            if not m:
                continue
            v = m.groups()
            frame = {
                "timestamp": time.time(),
                "state": int(v[0]),
                "motor_en": int(v[1]),
                "calib_done": int(v[2]),
                "soft_limit": int(v[3]),
                "key_mask": v[4],
                "raw_adc": int(v[5]),
                "zero_offset": int(v[6]),
                "theta_deg": float(v[7]),
                "alpha_deg": float(v[8]),
                "pulse_cnt": int(v[9]),
                "pwm_duty": int(v[10]),
            }
            if v[11] is not None:
                frame.update({
                    "pk1": int(v[11]), "pk2": int(v[12]),
                    "pk3": int(v[13]), "pk4": int(v[14]),
                })
            return frame
    finally:
        if old_timeout is not None:
            ser.timeout = old_timeout
    return None


# =============================================================================
# 3. 单次实验
# =============================================================================
def run_one(tuner: Any,
            params: Dict[str, int],
            label: str,
            duration: float = 20.0,
            max_wait: float = 45.0,
            settle_s: float = 2.0,
            last_s: float = 10.0,
            min_balance_s: float = 10.0,
            th_limit: float = 5.0,
            allow_uncalibrated: bool = False,
            stop_on_fall: bool = False,
            verbose: bool = True) -> Dict[str, Any]:
    """执行一次完整实验并返回 metrics + 元数据。"""
    _validate_params(params)
    run_id = f"{_stamp()}_{_sanitize(label)}"
    csv_path = os.path.join(DEFAULT_RUNS_DIR, f"{run_id}.csv")
    result: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp": _now_iso(),
        "label": label,
        "params": dict(params),
        "duration_target_s": duration,
        "csv": csv_path,
        "status": "error",
        "abort_reason": None,
    }

    pre = read_full_frame(tuner.ser, timeout=1.0)
    if pre is None:
        result["abort_reason"] = "no_telemetry"
        result["metrics"] = {"status": "no_data", "rank_key": [1, 1e9, 1e9, 1e9, 1e9]}
        return result
    if pre["calib_done"] != 1 and not allow_uncalibrated:
        result["abort_reason"] = "calib_required (请先扶直摆杆按 SW3)"
        result["metrics"] = {"status": "calib_required", "rank_key": [1, 1e9, 1e9, 1e9, 1e9]}
        return result
    if pre["state"] != 0:
        if verbose:
            print(f"[PRE] 当前 state={pre['state']}，先急停并等待回到 HANGING...")
        tuner.stop_motor()
        time.sleep(0.5)
        pre = read_full_frame(tuner.ser, timeout=1.0)
        if pre is None or pre["state"] != 0:
            result["abort_reason"] = f"not_hanging (state={pre['state'] if pre else '?'})"
            result["metrics"] = {"status": "not_hanging", "rank_key": [1, 1e9, 1e9, 1e9, 1e9]}
            return result

    if verbose:
        print(f"\n[RUN] {label}")
        print(f"      K1={params.get('K1')} K2={params.get('K2')} K3={params.get('K3')} "
              f"K4min={params.get('K4_min')} K4max={params.get('K4_max')} KICK={params.get('KICK')}")

    tuner.send_params(
        params["K1"], params["K2"], params["K3"],
        params["K4_min"], params["K4_max"], params["KICK"],
    )
    if "ZERO" in params and params["ZERO"] is not None:
        tuner.send_zero_offset(int(params["ZERO"]))
    time.sleep(0.2)

    frames: List[Dict[str, Any]] = []
    balance_start: Optional[float] = None
    abort_reason: Optional[str] = None
    t_start = time.time()
    prev_state: Optional[int] = None

    try:
        tuner.start_motor()
        while True:
            frame = read_full_frame(tuner.ser, timeout=0.2)
            if frame is not None:
                frames.append(frame)
                state = frame["state"]
                if state == 3:
                    abort_reason = "protect_state"
                if frame["soft_limit"] == 1:
                    abort_reason = "soft_limit"
                if state == 2 and balance_start is None:
                    balance_start = frame["timestamp"]
                    if verbose:
                        print(f"[BAL] 已进入平衡，开始计时 {duration:.0f}s...")
                if stop_on_fall and prev_state == 2 and state == 1:
                    abort_reason = "fall"
                prev_state = state
                if abort_reason:
                    break
                if balance_start is not None and frame["timestamp"] - balance_start >= duration:
                    break
                if frame["motor_en"] == 0 and time.time() - t_start > 1.0:
                    abort_reason = "motor_disabled"
                    break
            if time.time() - t_start > max_wait:
                abort_reason = "balance_timeout"
                break
    except Exception as exc:
        abort_reason = f"exception: {exc}"
    finally:
        try:
            tuner.stop_motor()
        except Exception:
            pass
        time.sleep(0.2)

    tune_metrics.write_csv(csv_path, frames)
    metrics = tune_metrics.analyze_rows(
        frames, params=params, settle_s=settle_s, last_s=last_s,
        min_balance_s=min_balance_s, th_limit=th_limit,
    )
    result.update({
        "status": "ok" if metrics.get("status") == "ok" else metrics.get("status", "error"),
        "abort_reason": abort_reason,
        "balance_start_s": metrics.get("balance_start_s"),
        "balance_time_s": metrics.get("balance_time_s"),
        "metrics": metrics,
        "csv": csv_path,
    })
    if verbose:
        print(f"[RES] {label}: status={metrics.get('status')} "
              f"THrms={metrics.get('th_rms', 0):.2f}° ALpp={metrics.get('al_pp', 0):.1f}° "
              f"PWM99={metrics.get('pwm_p99', 0):.0f} valid={metrics.get('valid')} "
              f"{'abort=' + abort_reason if abort_reason else ''}")
    return result


# =============================================================================
# 4. 结果归档
# =============================================================================
def append_result(result: Dict[str, Any], path: str = DEFAULT_RESULTS) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def load_results(path: str = DEFAULT_RESULTS) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _rank_of(result: Dict[str, Any]) -> List[float]:
    key = result.get("metrics", {}).get("rank_key")
    if not key:
        return [1, 1e9, 1e9, 1e9, 1e9]
    return key


def reclassify(results: Sequence[Dict[str, Any]], th_limit: float,
               min_balance: float) -> List[Dict[str, Any]]:
    """按当前 --th-limit 重算 valid 与排序键，便于 5.0° 赛题口径/6.0° 开发口径切换。"""
    for r in results:
        m = r.get("metrics", {})
        if "th_rms" not in m:
            continue
        ok = (
            m.get("status") == "ok"
            and m.get("falls", 0) == 0
            and m.get("soft_limit", 0) == 0
            and m.get("th_rms", 99.0) <= th_limit
        )
        m["valid"] = bool(ok)
        duration = m.get("balance_time_s", 0.0)
        if ok:
            m["rank_key"] = [
                0, round(m.get("al_pp", 0.0), 6), round(m.get("al_rms_ac", 0.0), 6),
                round(m.get("th_rms", 0.0), 6), round(m.get("pwm_p99", 0.0), 6),
            ]
        else:
            m["rank_key"] = [
                1, round(max(0.0, min_balance - duration), 6),
                round(m.get("al_pp", 0.0), 6), round(m.get("al_rms_ac", 0.0), 6),
                round(m.get("th_rms", 0.0), 6),
            ]
    return list(results)


def sort_results(results: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(results, key=_rank_of)


def best_result(results: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    ordered = sort_results(results)
    return ordered[0] if ordered else None


def write_summary(results: Sequence[Dict[str, Any]], path: str = DEFAULT_SUMMARY) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ordered = sort_results(results)
    lines = [
        "# J280 实物调参结果汇总",
        "",
        f"生成时间: {_now_iso()}",
        "",
        "> 口径: 最后一段连续平衡态；剔除进入平衡后前 2 s；振幅取最后 10 s；"
        "AL 围绕窗口均值；PK3 饱和按 20°×K3 动态阈值。",
        "",
        "| # | 标签 | K1 | K2 | K3 | K4min | K4max | TH RMS | TH pp | AL pp | AL RMS | PWM99 | PK3sat | 跌落 | valid |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for idx, r in enumerate(ordered, 1):
        p = r.get("params", {})
        m = r.get("metrics", {})

        def fmt(key: str, spec: str = "{:.2f}") -> str:
            value = m.get(key)
            return "-" if value is None else spec.format(value)

        lines.append(
            "| {idx} | {label} | {k1} | {k2} | {k3} | {k4min} | {k4max} | {th} | {thpp} | "
            "{alpp} | {alrms} | {pwm} | {pk3} | {falls} | {valid} |".format(
                idx=idx, label=r.get("label", "?"),
                k1=p.get("K1", "-"), k2=p.get("K2", "-"), k3=p.get("K3", "-"),
                k4min=p.get("K4_min", "-"), k4max=p.get("K4_max", "-"),
                th=fmt("th_rms"), thpp=fmt("th_pp", "{:.1f}"),
                alpp=fmt("al_pp", "{:.1f}"), alrms=fmt("al_rms_ac", "{:.1f}"),
                pwm=fmt("pwm_p99", "{:.0f}"), pk3=fmt("pk3_sat_pct", "{:.0f}"),
                falls=m.get("falls", "-"), valid="YES" if m.get("valid") else "no",
            )
        )
    lines += [
        "",
        "## 说明",
        "",
        "- `valid` 要求: 最后一段平衡 ≥10 s、无 2→1/2→3 跌落、无软限位、**TH RMS ≤5.0°**（赛题判据）。",
        "- 开发期可用 `--th-limit 6.0` 重排；该视图不代表赛题合规。",
        "- 排序优先级: valid → AL 峰峰值 → AL RMS → TH RMS → PWM p99。",
        "- 原始 CSV 位于 `logs/tuning/runs/`，逐次结果位于 `logs/tuning/results.jsonl`。",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[REPORT] 已生成 {path}")


# =============================================================================
# 5. 命令实现
# =============================================================================
def _connect(args: argparse.Namespace) -> Any:
    _require_tuner()
    tuner = HilSerialTuner(port=args.port, baud=args.baud)
    if not tuner.connect():
        raise RuntimeError("串口连接失败；请检查 USB-UART 与端口占用")
    return tuner


def cmd_check(args: argparse.Namespace) -> int:
    tuner = _connect(args)
    try:
        for i in range(3):
            frame = read_full_frame(tuner.ser, timeout=1.0)
            if frame is None:
                print(f"[CHECK] 第 {i+1} 帧读取失败")
                continue
            print(f"[CHECK] S={frame['state']} EN={frame['motor_en']} CA={frame['calib_done']} "
                  f"LM={frame['soft_limit']} ADC={frame['raw_adc']} ZR={frame['zero_offset']} "
                  f"TH={frame['theta_deg']:+.0f} AL={frame['alpha_deg']:+.0f} "
                  f"PWM={frame['pwm_duty']:+d} PK={'yes' if 'pk1' in frame else 'no'}")
        return 0
    finally:
        tuner.close()


def cmd_import(args: argparse.Namespace) -> int:
    params = _params_from_list(args.params) or {}
    for csv_path in args.csv:
        metrics = tune_metrics.analyze_csv(
            csv_path, params=params, settle_s=args.settle, last_s=args.last,
            min_balance_s=args.min_balance, th_limit=args.th_limit,
        )
        result = {
            "run_id": f"{_stamp()}_import_{_sanitize(os.path.basename(csv_path))}",
            "timestamp": _now_iso(),
            "label": args.label or os.path.basename(csv_path),
            "params": params,
            "duration_target_s": None,
            "csv": os.path.abspath(csv_path),
            "status": metrics.get("status"),
            "abort_reason": None,
            "metrics": metrics,
            "imported": True,
        }
        append_result(result, args.results)
        print(f"[IMPORT] {os.path.basename(csv_path)}: "
              f"THrms={metrics.get('th_rms', 0):.2f}° ALpp={metrics.get('al_pp', 0):.1f}° "
              f"valid={metrics.get('valid')}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    params = _params_from_list(args.params)
    if not params:
        raise SystemExit("run 需要 --params K1 K2 K3 K4_min K4_max KICK")
    if getattr(args, "zero", None) is not None:
        params["ZERO"] = int(args.zero)
    if args.dry_run:
        print(f"[DRY] {args.label}: {params}")
        return 0
    tuner = _connect(args)
    try:
        result = run_one(
            tuner, params, args.label, duration=args.duration, max_wait=args.max_wait,
            settle_s=args.settle, last_s=args.last, min_balance_s=args.min_balance,
            th_limit=args.th_limit, allow_uncalibrated=args.allow_uncalibrated,
            stop_on_fall=args.stop_on_fall,
        )
        append_result(result, args.results)
        write_summary(reclassify(load_results(args.results), args.th_limit, args.min_balance), args.summary)
        return 0 if result.get("metrics", {}).get("status") == "ok" else 1
    finally:
        tuner.close()


def cmd_sweep(args: argparse.Namespace) -> int:
    with open(args.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)
    base = _params_from_dict(plan.get("base", {}))
    candidates = plan.get("candidates", [])
    if not base:
        raise SystemExit("plan.base 缺少参数")
    _validate_params(base)

    if args.dry_run:
        for cand in candidates:
            params = _merged(base, cand.get("params", {}))
            print(f"[DRY] {cand.get('label', 'candidate')}: {params}")
        return 0

    tuner = _connect(args)
    best: Optional[Dict[str, Any]] = None
    try:
        for idx, cand in enumerate(candidates, 1):
            label = cand.get("label") or f"cand_{idx}"
            params = _merged(base, cand.get("params", {}))
            print(f"\n[SWEEP {idx}/{len(candidates)}] {label}")
            result = run_one(
                tuner, params, label, duration=args.duration, max_wait=args.max_wait,
                settle_s=args.settle, last_s=args.last, min_balance_s=args.min_balance,
                th_limit=args.th_limit, allow_uncalibrated=args.allow_uncalibrated,
                stop_on_fall=args.stop_on_fall,
            )
            append_result(result, args.results)
            write_summary(reclassify(load_results(args.results), args.th_limit, args.min_balance), args.summary)
            if best is None or _rank_of(result) < _rank_of(best):
                best = result
            if args.stop_on_fall and result.get("abort_reason") in ("fall", "soft_limit", "protect_state"):
                print(f"[SWEEP] 检测到 {result['abort_reason']}，按安全策略停止后续候选。")
                break
            time.sleep(args.between)
        if best:
            print(f"\n[SWEEP] 本批最优: {best['label']} -> {best.get('params')}")
        return 0
    finally:
        tuner.close()


def cmd_auto(args: argparse.Namespace) -> int:
    base = _params_from_list(args.start)
    if not base:
        raise SystemExit("auto 需要 --start K1 K2 K3 K4_min K4_max KICK")
    _validate_params(base)

    axes = [
        ("K4_min", 400), ("K3", 200), ("K1", 1000),
        ("K2", 250), ("K4_max", 400),
    ]
    if args.axes:
        wanted = {a.strip() for a in args.axes.split(",")}
        axes = [a for a in axes if a[0] in wanted]

    bounds = {
        "K1": (-24000, -8000), "K2": (-4000, 0), "K3": (-6000, 0),
        "K4_min": (-6000, 0), "K4_max": (-8000, 0),
    }

    if args.dry_run:
        print("[DRY] auto 搜索轴:", ", ".join(f"{a}±{s}" for a, s in axes))
        return 0

    tuner = _connect(args)
    best_params = dict(base)
    try:
        # 先跑一次基线，确保后续比较的是同一批硬件条件下的同一组参数
        print("[AUTO] 采集基线...")
        baseline = run_one(
            tuner, best_params, "auto_baseline", duration=args.duration, max_wait=args.max_wait,
            settle_s=args.settle, last_s=args.last, min_balance_s=args.min_balance,
            th_limit=args.th_limit, allow_uncalibrated=args.allow_uncalibrated,
            stop_on_fall=args.stop_on_fall,
        )
        append_result(baseline, args.results)
        write_summary(reclassify(load_results(args.results), args.th_limit, args.min_balance), args.summary)
        best = baseline
        best_key = _rank_of(baseline)
        for rnd in range(1, args.rounds + 1):
            improved = False
            print(f"\n[AUTO] === 第 {rnd}/{args.rounds} 轮 ===")
            for axis, step in axes:
                lo, hi = bounds.get(axis, (-32768, 0))
                accepted = False
                for delta in (step, -step):
                    value = best_params.get(axis, 0) + delta
                    if not (lo <= value <= hi):
                        continue
                    params = dict(best_params)
                    params[axis] = value
                    label = f"auto_r{rnd}_{axis}_{value}"
                    result = run_one(
                        tuner, params, label, duration=args.duration, max_wait=args.max_wait,
                        settle_s=args.settle, last_s=args.last, min_balance_s=args.min_balance,
                        th_limit=args.th_limit, allow_uncalibrated=args.allow_uncalibrated,
                        stop_on_fall=args.stop_on_fall,
                    )
                    append_result(result, args.results)
                    write_summary(reclassify(load_results(args.results), args.th_limit, args.min_balance), args.summary)
                    key = _rank_of(result)
                    if key < best_key and result.get("metrics", {}).get("valid"):
                        best_key = key
                        best_params = params
                        best = result
                        improved = True
                        accepted = True
                        print(f"[AUTO] ★ 接受 {axis}={value}，新最优 {key}")
                        break
                    if args.stop_on_fall and result.get("abort_reason") in ("fall", "soft_limit", "protect_state"):
                        raise SystemExit("安全策略中止 auto 搜索")
                if not accepted:
                    print(f"[AUTO] {axis} 两个方向均未改善")
            if not improved:
                print("[AUTO] 本轮无改善，提前收敛。")
                break
        if best:
            print(f"\n[AUTO] 最终最优: {best['label']} -> {best.get('params')}")
        return 0
    finally:
        tuner.close()


def cmd_report(args: argparse.Namespace) -> int:
    results = reclassify(load_results(args.results), args.th_limit, args.min_balance)
    if not results:
        print(f"[REPORT] 没有找到结果: {args.results}")
        return 1
    write_summary(results, args.summary)
    ordered = sort_results(results)
    print(f"{'#':>3} {'label':<28} {'K1':>7} {'K3':>6} {'K4min':>6} "
          f"{'THrms':>6} {'ALpp':>6} {'PWM99':>6} {'valid':>5}")
    for idx, r in enumerate(ordered[:20], 1):
        p, m = r.get("params", {}), r.get("metrics", {})
        print(f"{idx:>3} {r.get('label','?')[:28]:<28} {p.get('K1','-'):>7} {p.get('K3','-'):>6} "
              f"{p.get('K4_min','-'):>6} {m.get('th_rms', 0):>6.2f} "
              f"{m.get('al_pp', 0):>6.1f} {m.get('pwm_p99', 0):>6.0f} "
              f"{'YES' if m.get('valid') else 'no':>5}")
    return 0


def cmd_best(args: argparse.Namespace) -> int:
    best = best_result(reclassify(load_results(args.results), args.th_limit, args.min_balance))
    if not best:
        print("[BEST] 没有结果")
        return 1
    print(json.dumps(best, ensure_ascii=False, indent=2))
    return 0


def cmd_apply_best(args: argparse.Namespace) -> int:
    best = best_result(reclassify(load_results(args.results), args.th_limit, args.min_balance))
    if not best:
        print("[BEST] 没有结果")
        return 1
    params = best["params"]
    print(f"[APPLY] 下发最优参数: {params}")
    tuner = _connect(args)
    try:
        tuner.send_params(params["K1"], params["K2"], params["K3"],
                          params["K4_min"], params["K4_max"], params["KICK"])
        return 0
    finally:
        tuner.close()


def cmd_flash_best(args: argparse.Namespace) -> int:
    best = best_result(reclassify(load_results(args.results), args.th_limit, args.min_balance))
    if not best:
        print("[BEST] 没有结果")
        return 1
    params = best["params"]
    _require_tuner()
    from hil_serial_tuner import flash_parameters_to_fpga
    print(f"[FLASH] 固化最优参数: {params}")
    ok = flash_parameters_to_fpga(params)
    if not ok:
        return 1
    if getattr(args, "sram_only", False):
        print("[FLASH] 已完成 SRAM 烧录；按 --sram-only 跳过外部 SPI Flash。")
        return 0
    # 再写一次外部 SPI Flash，保证掉电不丢失 (复用 eda.ps1 的既有流程)
    eda_ps1 = os.path.join(PROJECT_ROOT, "furuta_lqr_ctrl", "eda.ps1")
    if os.path.exists(eda_ps1):
        print("[FLASH] 正在写入外部 SPI Flash (掉电不丢失)...")
        ret = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", eda_ps1, "flash"],
            cwd=os.path.join(PROJECT_ROOT, "furuta_lqr_ctrl"),
        )
        return 0 if ret.returncode == 0 else 1
    print("[WARN] 未找到 eda.ps1，跳过外部 SPI Flash。")
    return 0


# =============================================================================
# 6. CLI
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    # 公共参数用 parent parser 同时挂到主命令和子命令上，默认 SUPPRESS，
    # 这样 `--port COM3 run ...` 和 `run ... --port COM3` 两种写法都能用，
    # 且子命令不会用默认值覆盖主命令已经解析的值。
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", default=argparse.SUPPRESS, help="串口端口 (默认自动发现)")
    common.add_argument("--baud", type=int, default=argparse.SUPPRESS)
    common.add_argument("--results", default=argparse.SUPPRESS, help="结果 JSONL 路径")
    common.add_argument("--summary", default=argparse.SUPPRESS, help="Markdown 汇总路径")
    common.add_argument("--settle", type=float, default=argparse.SUPPRESS, help="剔除进入平衡后的前 N 秒")
    common.add_argument("--last", type=float, default=argparse.SUPPRESS, help="振幅取最后 N 秒")
    common.add_argument("--min-balance", type=float, default=argparse.SUPPRESS, help="有效所需最短平衡时长")
    common.add_argument("--th-limit", type=float, default=argparse.SUPPRESS,
                        help="有效允许的 TH RMS 上限 (赛题判据 5.0°)")
    common.add_argument("--allow-uncalibrated", action="store_true", default=argparse.SUPPRESS,
                        help="跳过 CA=1 预检 (不推荐)")
    common.add_argument("--stop-on-fall", action="store_true", default=argparse.SUPPRESS,
                        help="跌落/软限位时中止后续实验")

    parser = argparse.ArgumentParser(description="J280 可自动化实物调参工作流", parents=[common])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="只读自检：连接串口并打印 3 帧", parents=[common])
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("import-csv", help="把已有 CSV 导入结果归档", parents=[common])
    p.add_argument("csv", nargs="+")
    p.add_argument("--label", default=None)
    p.add_argument("--params", type=float, nargs=6, default=None,
                   metavar=("K1", "K2", "K3", "K4_MIN", "K4_MAX", "KICK"))
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("run", help="单次实验", parents=[common])
    p.add_argument("--label", required=True)
    p.add_argument("--params", type=float, nargs=6, required=True,
                   metavar=("K1", "K2", "K3", "K4_MIN", "K4_MAX", "KICK"),
                   help="K1 K2 K3 K4_min K4_max KICK")
    p.add_argument("--duration", type=float, default=20.0, help="进入平衡后采集秒数")
    p.add_argument("--max-wait", type=float, default=45.0, help="从启动到放弃的总超时")
    p.add_argument("--zero", type=int, default=None, help="Gravity zero offset")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sweep", help="按 JSON 计划批跑", parents=[common])
    p.add_argument("--plan", required=True)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--max-wait", type=float, default=45.0)
    p.add_argument("--between", type=float, default=1.0, help="候选间隔秒数")
    p.add_argument("--zero", type=int, default=None, help="Gravity zero offset")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("auto", help="坐标自动搜索", parents=[common])
    p.add_argument("--start", type=float, nargs=6, required=True,
                   metavar=("K1", "K2", "K3", "K4_MIN", "K4_MAX", "KICK"),
                   help="K1 K2 K3 K4_min K4_max KICK")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--axes", default=None, help="逗号分隔，如 K4_min,K3,K1")
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--max-wait", type=float, default=45.0)
    p.add_argument("--zero", type=int, default=None, help="Gravity zero offset")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_auto)

    p = sub.add_parser("report", help="重新生成排行榜", parents=[common])
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("best", help="打印最优结果 JSON", parents=[common])
    p.set_defaults(func=cmd_best)

    p = sub.add_parser("apply-best", help="把最优参数下发到 RAM", parents=[common])
    p.set_defaults(func=cmd_apply_best)

    p = sub.add_parser("flash-best", help="把最优参数写回 Verilog 并固化烧录", parents=[common])
    p.add_argument("--sram-only", action="store_true", help="只烧 SRAM，不写外部 SPI Flash")
    p.set_defaults(func=cmd_flash_best)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    defaults = {
        "port": None, "baud": 115200, "results": DEFAULT_RESULTS,
        "summary": DEFAULT_SUMMARY, "settle": 2.0, "last": 10.0,
        "min_balance": 10.0, "th_limit": 5.0,
        "allow_uncalibrated": False, "stop_on_fall": False,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[ABORT] 用户中断；电机已在 finally 中急停。")
        return 130
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())