#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
J280 Mode 1/2 摆杆零点偏置开环标定工具 (calib_zero_bias.py)

目标: 为 f(Δzero) 控制律标定三个物理参数 (§6.2)

  1. Δ_min  破摩阈值      —— 使转臂从静止起动所需的最小 Δz (12 位 ADC 码)
  2. Kz     偏置→加速度增益 —— (°/s²) / 码, 由 a(k) 直线拟合斜率得到
  3. A_br   最大刹车角加速度 —— 反向 Δz 从 v0 刹停: A_br = v0² / (2·d_stop)

方法 (全部为开环恒偏置激励, 通过 CMD=0x05 帧覆盖 13e 的零点偏置):

  实验 A  a(k) 扫描: 对 k = k_lo..k_hi 各保持 0.6 s, 用脉冲位置对时间做
          最小二乘二次/一次拟合得到该偏置下的转臂角加速度 a(k)。
          对 a>0 的有效点做直线拟合 a = Kz·(k − Δ_min):
            Kz      = 斜率
            Δ_min   = 直线与 a=0 的交点 (天然吸收 ±0.45° 软死区与库仑摩擦)
  实验 B  刹车能力: 用 +k_acc 把转臂加速到约 v0≈18°/s 后立刻反相 −k_br,
          测刹停距离 d_stop 与刹停时间 t_stop, A_br = v0²/(2·d_stop)。

安全:
  * 全部实验只在 Mode 1 平衡态下进行, 每个窗口都有 |TH| 与位移硬门限;
  * 任何异常 (|TH|≥TH_ABORT, 位移越界) 立即撤销偏置并结束;
  * 结束时必定发送 enable=0; 也可随时 Ctrl+C, 异常路径同样会撤销偏置。

用法:
  python tools/calib_zero_bias.py --port COM8 --csv-out logs/calib_zerobias.csv
  python tools/calib_zero_bias.py --self-test        # 离线校验封包/拟合
=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_extension import (  # noqa: E402
    DEG_PER_PULSE,
    MODE_POINT_SERVO,
    ExtensionProtocol,
    ExtensionTester,
    TelemetryFrame,
    TelemetryParser,
)

CMD_CAL_BIAS = 0x05

# 安全门限
TH_ABORT_DEG = 6.0          # |TH| 超过即中止 (标定非考核, 6° 留足裕量)
DISP_ABORT_DEG = 60.0       # 转臂相对目标偏离超过即中止
ARM_STOP_VEL = 2.0          # 判定"停稳"的速度门限 (deg/s)


# =============================================================================
# 1. 协议封包
# =============================================================================
def pack_cal_bias(enable: bool, bias_codes: int = 0) -> bytes:
    """CMD=0x05 六字节帧: AA 55 05 <enable> <bias int8> <chk>"""
    b = max(-127, min(127, int(bias_codes)))
    payload = bytes([0x01 if enable else 0x00, b & 0xFF])
    chk = (CMD_CAL_BIAS + sum(payload)) & 0xFF
    return bytes([0xAA, 0x55, CMD_CAL_BIAS]) + payload + bytes([chk])


# =============================================================================
# 2. 数值工具 (纯 Python, 无 numpy 依赖)
# =============================================================================
def lin_fit(xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
    """最小二乘直线拟合 y = a·x + b, 返回 (a, b, R²)"""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    syy = sum(y * y for y in ys)
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return 0.0, sy / n, 0.0
    a = (n * sxy - sx * sy) / den
    b = (sy - a * sx) / n
    var = n * syy - sy * sy
    ss_res = sum((y - (a * x + b)) ** 2 for x, y in zip(xs, ys))
    r2 = 0.0 if var <= 1e-12 else max(0.0, 1.0 - ss_res / (var / n) / n)
    return a, b, r2


class Window:
    """一段遥测窗口的统计量"""

    def __init__(self, frames: List[TelemetryFrame]):
        self.frames = frames
        self.t0 = frames[0].timestamp if frames else 0.0
        self.disp_pulses = (frames[-1].pulse_cnt - frames[0].pulse_cnt) if len(frames) >= 2 else 0
        self.disp_deg = self.disp_pulses * DEG_PER_PULSE
        self.th_max = max((abs(f.theta_deg) for f in frames), default=0)
        self.pwm_max = max((abs(f.pwm_duty) for f in frames), default=0)
        self.dur = (frames[-1].timestamp - self.t0) if len(frames) >= 2 else 0.0
        self.v_end = 0.0
        self.a_fit = 0.0
        self.v_fit = 0.0
        self._analyse()

    def _analyse(self):
        if len(self.frames) < 4:
            return
        ts = [f.timestamp - self.t0 for f in self.frames]
        ps = [f.pulse_cnt * DEG_PER_PULSE for f in self.frames]  # 度

        # 速度: 全窗口直线斜率 (下滑段) 为平均速度, 末段单独算终速
        self.v_fit, _, _ = lin_fit(ts, ps)
        n_tail = max(3, len(ts) // 4)
        self.v_end, _, _ = lin_fit(ts[-n_tail:], ps[-n_tail:])

        # 加速度: 取窗口后半段做二次拟合 y = c0 + c1·t + c2·t², a = 2·c2
        half = len(ts) // 2
        if half < 3:
            return
        t_h = [t - ts[half] for t in ts[half:]]
        p_h = ps[half:]
        a2, _, _ = _quad_fit_coef(t_h, p_h)
        self.a_fit = 2.0 * a2

    def summary(self) -> str:
        return (f"n={len(self.frames):3d} {self.dur * 1000:4.0f}ms "
                f"disp={self.disp_deg:+6.2f}° v_end={self.v_end:+7.2f}°/s "
                f"a={self.a_fit:+8.1f}°/s² THmax={self.th_max:2d}°")


def _quad_fit_coef(ts: List[float], ys: List[float]) -> Tuple[float, float, float]:
    """三点以上最小二乘二次拟合 y = c0 + c1 t + c2 t², 返回 (c2, c1, c0)"""
    n = len(ts)
    if n < 3:
        return 0.0, 0.0, 0.0
    s = [sum(t ** k for t in ts) for k in range(5)]
    b = [sum(y * (t ** k) for t, y in zip(ts, ys)) for k in range(3)]
    # 高斯消元解 3x3
    m = [[s[0], s[1], s[2], b[0]],
         [s[1], s[2], s[3], b[1]],
         [s[2], s[3], s[4], b[2]]]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(m[r][i]))
        if abs(m[piv][i]) < 1e-12:
            return 0.0, 0.0, 0.0
        m[i], m[piv] = m[piv], m[i]
        for r in range(i + 1, 3):
            f = m[r][i] / m[i][i]
            for c in range(i, 4):
                m[r][c] -= f * m[i][c]
    x = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        acc = m[i][3] - sum(m[i][c] * x[c] for c in range(i + 1, 3))
        x[i] = acc / m[i][i]
    return x[2], x[1], x[0]


# =============================================================================
# 3. 标定执行器
# =============================================================================
class ZeroBiasCalibrator:
    def __init__(self, tester: ExtensionTester, target_deg: float):
        self.t = tester
        self.target_pulse = int(round(target_deg / DEG_PER_PULSE))
        self.rows: List[Dict[str, Any]] = []
        self.raw_rows: List[Dict[str, Any]] = []

    # ---------------- 基础 I/O ----------------
    def set_bias(self, enable: bool, bias: int = 0):
        self.t.send_raw(pack_cal_bias(enable, bias))

    def capture(self, dur: float, tag: str = "") -> List[TelemetryFrame]:
        frames: List[TelemetryFrame] = []
        t_end = time.time() + dur
        while time.time() < t_end:
            line = self.t.read_line()
            f = TelemetryParser.parse_line(line)
            if f is not None:
                frames.append(f)
                self.raw_rows.append({
                    "tag": tag, "t": round(f.timestamp, 3), "pls": f.pulse_cnt,
                    "th": f.theta_deg, "pwm": f.pwm_duty, "state": f.state,
                })
        return frames

    def _log(self, tag: str, bias: int, w: Window):
        self.rows.append({
            "tag": tag,
            "bias_codes": bias,
            "n": len(w.frames),
            "dur_ms": round(w.dur * 1000),
            "disp_deg": round(w.disp_deg, 3),
            "v_end_dps": round(w.v_end, 2),
            "v_mean_dps": round(w.v_fit, 2),
            "acc_dps2": round(w.a_fit, 1),
            "th_max_deg": w.th_max,
            "pwm_max": w.pwm_max,
            "pls_start": w.frames[0].pulse_cnt if w.frames else 0,
            "pls_end": w.frames[-1].pulse_cnt if w.frames else 0,
        })
        print(f"    [{tag:>8}] bias={bias:+3d}  {w.summary()}")

    def guard(self, w: Window) -> bool:
        if w.th_max >= TH_ABORT_DEG:
            print(f"    [ABORT] |TH|={w.th_max}° 超限, 撤销偏置")
            return False
        if w.frames and abs(w.frames[-1].pulse_cnt - self.target_pulse) > DISP_ABORT_DEG / DEG_PER_PULSE:
            print("    [ABORT] 转臂偏离目标过远, 撤销偏置")
            return False
        return True

    def settle(self, timeout: float = 8.0, open_loop: bool = False,
               v_quiet: float = 1.2, th_quiet: float = 2.5) -> Window:
        """等待转臂真正静止 (准静态起点)。返回最近 6 帧窗口,
        可通过 w.dur>0.2 与 |v_end|<v_quiet 判断是否真正静置成功。"""
        self.set_bias(open_loop, 0)
        frames: List[TelemetryFrame] = []
        t_end = time.time() + timeout
        while time.time() < t_end:
            line = self.t.read_line()
            f = TelemetryParser.parse_line(line)
            if f is None:
                continue
            frames.append(f)
            if len(frames) >= 6:
                w = Window(frames[-6:])
                if (not open_loop) and abs(f.pulse_cnt - self.target_pulse) >= 120:
                    continue
                if abs(w.v_end) < v_quiet and w.dur > 0.2 and w.th_max < th_quiet:
                    break
        return Window(frames[-6:]) if frames else Window([])

    @staticmethod
    def is_quiet(w: Window, v_quiet: float = 1.2) -> bool:
        return len(w.frames) >= 5 and w.dur > 0.2 and abs(w.v_end) < v_quiet

    # ---------------- 实验 A: a(k) 扫描 ----------------
    def sweep_gain(self, direction: int, k_list: List[int], dwell: float = 0.5,
                   reps: int = 3) -> List[Dict[str, Any]]:
        """从大偏置向小偏置递减扫描 a(k), 每点重复 reps 次取中位数。
        严格静置门限: 只有真正静止 (|v|<1.2°/s) 的起点才计入, 否则重试/跳过。"""
        print(f"\n=== 实验 A: {'正' if direction > 0 else '反'}向增益扫描 a(k) (递减, 每点 {reps} 次) ===")
        pts: List[Dict[str, Any]] = []
        for k in k_list:
            accs: List[float] = []
            disps: List[float] = []
            safe = True
            for r in range(reps):
                settle_w = self.settle(timeout=8.0, open_loop=False)
                if not self.is_quiet(settle_w):
                    print(f"    [SKIP] k={direction * k:+d} rep{r + 1}: 未能静置, 跳过该次")
                    continue
                v0 = settle_w.v_end
                self.set_bias(True, direction * k)
                w = Window(self.capture(dwell, tag=f"gain{direction:+d}_{direction * k:+d}"))
                self.set_bias(False, 0)          # 立刻回闭环, 抢占恢复
                self._log(f"gain{direction:+d}", direction * k, w)
                safe = self.guard(w)
                a = direction * ((w.v_end - v0) / w.dur) if w.dur > 0.1 else 0.0
                accs.append(a)
                disps.append(direction * w.disp_deg)
                if not safe:
                    break
            if not accs:
                continue
            accs.sort()
            disps.sort()
            med = accs[len(accs) // 2]
            pts.append({
                "k": k,
                "acc": med,
                "acc_all": accs,
                "disp": disps[len(disps) // 2],
                "moved": disps[len(disps) // 2] > 0.9,
                "n": len(accs),
            })
            print(f"    => k={direction * k:+d}  中位加速度={med:+6.1f}°/s²  全部={['%.0f' % x for x in accs]}")
            if not safe:
                break
        return pts

    # ---------------- 实验 B: 刹车能力 ----------------
    def brake_test(self, acc_dir: int, k_acc: int, k_br: int,
                   a_assumed: float = 25.0, v_target: float = 15.0) -> Optional[Dict[str, Any]]:
        print(f"\n=== 实验 B: 制动能力 (加速 {acc_dir * k_acc:+d} → 反相 {acc_dir * -k_br:+d}) ===")
        st = self.settle(timeout=5.0, open_loop=True)
        if st.th_max >= 4:
            print("    [SKIP] 静置阶段摆杆不稳, 跳过制动试验")
            return None
        t_acc = max(0.2, min(0.6, v_target / max(a_assumed, 10.0)))
        self.set_bias(True, acc_dir * k_acc)
        w_acc = Window(self.capture(t_acc, tag=f"brake_acc_{acc_dir * k_acc:+d}"))
        self._log("brake_acc", acc_dir * k_acc, w_acc)
        v0 = w_acc.v_end
        if abs(v0) < 3.0:
            print(f"    [SKIP] 加速段终速过小 (v0={v0:.1f}°/s)")
            self.set_bias(False, 0)
            return None
        # 立刻反相刹车
        self.set_bias(True, acc_dir * -k_br)
        w_br = Window(self.capture(0.8, tag=f"brake_brk_{acc_dir * -k_br:+d}"))
        self.set_bias(False, 0)
        self._log("brake_brk", acc_dir * -k_br, w_br)

        # 从刹车窗口里提取速度序列 (3 帧滑窗拟合), 再对速度做线性拟合得到刹车减速度
        d_stop_deg = None
        t_stop = None
        a_slope = None
        fr = w_br.frames
        if len(fr) >= 5:
            sign0 = 1.0 if v0 > 0 else -1.0
            p0 = fr[0].pulse_cnt * DEG_PER_PULSE
            vts: List[float] = []
            vels: List[float] = []
            for i in range(3, len(fr)):
                sub = fr[max(0, i - 3): i + 1]
                ts = [s.timestamp - fr[0].timestamp for s in sub]
                ps = [s.pulse_cnt * DEG_PER_PULSE for s in sub]
                v, _, _ = lin_fit(ts, ps)
                vts.append(ts[-1])
                vels.append(v)
            # 第一次速度反号即为刹停时刻
            for i, v in enumerate(vels):
                if sign0 * v <= 0.0:
                    t_stop = vts[i]
                    d_stop_deg = sign0 * (fr[i + 3].pulse_cnt * DEG_PER_PULSE - p0)
                    vels = vels[:i + 1]
                    vts = vts[:i + 1]
                    break
            if len(vts) >= 3:
                a_slope, _, _ = lin_fit(vts, vels)
        a_brake = abs(a_slope) if a_slope else None
        res = {
            "v0": v0,
            "d_stop_deg": d_stop_deg,
            "t_stop": t_stop,
            "a_brake": a_brake,
            "a_from_dist": (v0 * v0 / (2 * d_stop_deg)) if d_stop_deg and d_stop_deg > 0.05 else None,
        }
        if a_brake:
            extra = f"  d_stop={d_stop_deg:.2f}°(t={t_stop:.2f}s)" if d_stop_deg else "  未在窗口内刹停"
            print(f"    → v0={v0:+.1f}°/s  A_br={a_brake:.1f}°/s² (速度斜率法){extra}")
        else:
            print(f"    → v0={v0:+.1f}°/s  速度样本不足")
        return res

    # ---------------- 主流程 ----------------
    def run(self, k_min: int, k_max: int, k_step: int) -> Dict[str, Any]:
        # 递减扫描: 大偏置 → 小偏置
        k_list = list(range(k_max, k_min - 1, -max(1, k_step)))
        pos = self.sweep_gain(+1, k_list)
        self.settle(timeout=5.0, open_loop=False)
        neg = self.sweep_gain(-1, k_list)
        self.settle(timeout=5.0, open_loop=False)

        fit = {}
        for name, pts in (("pos", pos), ("neg", neg)):
            moved = [p["k"] for p in pts if p["moved"]]
            k_thr = min(moved) if moved else float("nan")     # 实测破摩阈值 (最小能动码值)
            use = [p for p in pts if p["moved"] and p["acc"] > 0.5]
            if len(use) >= 2:
                xs = [float(p["k"]) for p in use]
                ys = [p["acc"] for p in use]
                slope, icpt, r2 = lin_fit(xs, ys)
                d_min = (-icpt / slope) if slope > 1e-9 else float("nan")
                fit[name] = {"Kz": slope, "Delta_min_fit": d_min, "Delta_min_meas": k_thr,
                             "R2": r2, "n": len(use)}
                print(f"\n  [{name}] 有效点 {len(use)} 个: 拟合 Kz={slope:.2f} (°/s²)/码, "
                      f"Δ_min(拟合)={d_min:.1f} 码, Δ_min(实测最小能动)={k_thr} 码, R²={r2:.3f}")
            else:
                fit[name] = {"Kz": float("nan"), "Delta_min_fit": float("nan"),
                             "Delta_min_meas": k_thr, "R2": 0.0, "n": len(use)}
                print(f"\n  [{name}] 有效点不足 ({len(use)}), 实测最小能动码值={k_thr}")

        # 实验 B: 两个方向的刹车能力
        k_br = k_max
        br_pos = self.brake_test(+1, k_max, k_br)
        self.settle(timeout=5.0, open_loop=False)
        br_neg = self.brake_test(-1, k_max, k_br)
        self.settle(timeout=5.0, open_loop=False)

        return {"fit": fit, "brake_pos": br_pos, "brake_neg": br_neg,
                "sweep_pos": pos, "sweep_neg": neg}


# =============================================================================
# 4. 自检 (离线, 不需要硬件)
# =============================================================================
def run_self_test() -> int:
    ok = 0
    total = 0

    total += 1
    pkt = pack_cal_bias(True, 20)
    assert len(pkt) == 6 and pkt[0] == 0xAA and pkt[1] == 0x55 and pkt[2] == 0x05
    assert pkt[3] == 1 and pkt[4] == 20
    assert pkt[5] == (0x05 + 1 + 20) & 0xFF
    ok += 1
    print("  [PASS] 测试 1: CMD=0x05 封包与校验和")

    total += 1
    pkt = pack_cal_bias(True, -27)
    assert pkt[4] == (-27 & 0xFF) and pkt[3] == 1
    assert pkt[5] == (0x05 + 1 + (0xE5)) & 0xFF
    ok += 1
    print("  [PASS] 测试 2: 负偏置 int8 补码与校验和")

    total += 1
    xs = [0.0, 1.0, 2.0, 3.0]
    ys = [0.0, 2.0, 4.0, 6.0]
    a, b, r2 = lin_fit(xs, ys)
    assert abs(a - 2.0) < 1e-9 and abs(b) < 1e-9 and r2 > 0.999
    ok += 1
    print("  [PASS] 测试 3: 直线拟合")

    total += 1
    # y = 5t²/2 → a = 5
    ys = [0.5 * 5.0 * t * t for t in [0.0, 0.1, 0.2, 0.3, 0.4]]
    c2, c1, c0 = _quad_fit_coef([0.0, 0.1, 0.2, 0.3, 0.4], ys)
    assert abs(2 * c2 - 5.0) < 1e-6
    ok += 1
    print("  [PASS] 测试 4: 二次拟合加速度")

    total += 1
    # a = Kz(k - dmin) => Kz=5, dmin=10 反解
    ks = [12.0, 15.0, 20.0, 25.0, 30.0]
    accs = [5.0 * (k - 10.0) for k in ks]
    slope, icpt, _ = lin_fit(ks, accs)
    dmin = -icpt / slope
    assert abs(slope - 5.0) < 1e-6 and abs(dmin - 10.0) < 1e-6
    ok += 1
    print("  [PASS] 测试 5: Δ_min / Kz 反解")

    print(f"\n自检: {ok}/{total} 通过")
    return 0 if ok == total else 1


# =============================================================================
# 5. CLI
# =============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Mode 1/2 摆杆零点偏置开环标定 (Δ_min / Kz / A_br)")
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--target-deg", type=float, default=45.0)
    ap.add_argument("--k-min", type=int, default=8, help="扫描起始偏置 (码)")
    ap.add_argument("--k-max", type=int, default=30, help="扫描最大偏置 (码), 也是刹车偏置")
    ap.add_argument("--k-step", type=int, default=4, help="扫描步长 (码)")
    ap.add_argument("--csv-out", default="logs/calib_zerobias.csv")
    ap.add_argument("--json-out", default="logs/calib_zerobias.json")
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    tester = ExtensionTester(port=args.port, baud=args.baud)
    if not tester.connect():
        return 2

    calib = ZeroBiasCalibrator(tester, args.target_deg)
    result: Dict[str, Any] = {}
    try:
        print("\n[1/4] 恢复固件默认参数与绝对垂直零位 ('R')")
        tester.send_char("R")
        time.sleep(0.6)
        if not tester.ensure_balance(max_wait_sec=15.0):
            print("[ERROR] 未能进入倒立平衡态, 中止标定")
            return 3

        # 进入伺服前必须再发一次 'R': Mode 0 运行期间 zero_adapt_off 可能已累积 ±8 码,
        # 该偏移会无条件叠加进 zero_eff, 造成标定偏置的直流误差 ('R' 会将其清零)。
        print("    [FIX] 发送 'R' 清零 Mode 0 残留的 zero_adapt_off (±8 码) 与零位")
        tester.send_char("R")
        time.sleep(0.5)
        tester.ser.reset_input_buffer()

        print("\n[2/4] 下发 +%0.1f° 定点伺服指令并等待到位" % args.target_deg)
        tester.send_raw(ExtensionProtocol.pack_traj_target(
            args.target_deg, duration_ms=1024, mode_sel=MODE_POINT_SERVO, feedforward=True))
        # 等到位: 连续 5 帧 |AL-目标| < 10° 且 |速度| < 6°/s 才认为 S 曲线走完
        t_end = time.time() + 14.0
        frame = None
        hist: List[TelemetryFrame] = []
        arrived = False
        while time.time() < t_end:
            frame = TelemetryParser.parse_line(tester.read_line())
            if frame is None:
                continue
            hist.append(frame)
            if len(hist) >= 6:
                w = Window(hist[-6:])
                if abs(frame.alpha_deg - args.target_deg) < 10.0 and abs(w.v_end) < 6.0:
                    arrived = True
                    break
        if frame:
            print(f"    当前 S={frame.state} AL={frame.alpha_deg}° PLS={frame.pulse_cnt} "
                  f"TH={frame.theta_deg}° PWM={frame.pwm_duty} 到位={arrived}")
        if frame is None or frame.alpha_deg < 20:
            print("[ERROR] 定点伺服指令未生效 (转臂未起动), 中止标定")
            return 4
        print("    [WAIT] 再等 2.5s 让伺服进入准稳态 (慢极限环低幅段)")
        time.sleep(2.5)

        print("\n[3/4] 进入开环零点偏置标定 (CMD=0x05)")
        tester.ser.reset_input_buffer()
        result = calib.run(args.k_min, args.k_max, args.k_step)

    except KeyboardInterrupt:
        print("\n[WARN] 用户中断, 撤销偏置...")
    finally:
        try:
            for _ in range(3):
                calib.set_bias(False, 0)
                time.sleep(0.05)
            print("[SAFETY] 已发送 enable=0 撤销开环偏置, 回到 13d 闭环。")
        except Exception:
            pass
        tester.close()

    # ---------------- 报告 ----------------
    print("\n[4/4] 标定结论")
    fit = result.get("fit", {})
    for name in ("pos", "neg"):
        f = fit.get(name, {})
        print(f"  {name}: Kz={f.get('Kz', float('nan')):.2f} (°/s²)/码  "
              f"Δ_min(实测)={f.get('Delta_min_meas')} 码  "
              f"Δ_min(拟合)={f.get('Delta_min_fit', float('nan')):.1f} 码  R²={f.get('R2', 0):.3f}")
    for name in ("brake_pos", "brake_neg"):
        b = result.get(name) or {}
        if b.get("a_brake"):
            print(f"  {name}: v0={b['v0']:+.1f}°/s  d_stop={b['d_stop_deg']:.2f}°  "
                  f"A_br={b['a_brake']:.1f}°/s²")

    if args.csv_out and calib.rows:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_out)), exist_ok=True)
        with open(args.csv_out, "w", encoding="utf-8", newline="") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(calib.rows[0].keys()))
            wr.writeheader()
            wr.writerows(calib.rows)
        print(f"[OK] 明细 CSV: {args.csv_out}")

    if args.csv_out and calib.raw_rows:
        base, ext = os.path.splitext(args.csv_out)
        raw_path = f"{base}_raw{ext or '.csv'}"
        with open(raw_path, "w", encoding="utf-8", newline="") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(calib.raw_rows[0].keys()))
            wr.writeheader()
            wr.writerows(calib.raw_rows)
        print(f"[OK] 原始遥测 CSV: {raw_path}")

    if args.json_out and result:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump({"config": vars(args), "result": result}, fp, ensure_ascii=False, indent=2)
        print(f"[OK] 结论 JSON: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
