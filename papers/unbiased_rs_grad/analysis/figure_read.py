"""논문 그림의 벡터 경로에서 곡선 값을 읽는다 (그림 판독 값).

원문 PDF(arXiv:2612.22624v1)의 그림 2, 3, 7, 8, 9, 10은 matplotlib 벡터 그림이다. 축 눈금(눈금선 위치와 눈금 글자),
곡선 경로의 꼭짓점, 표지(marker) 중심을 PyMuPDF로 읽어 데이터 좌표로 바꾼다. 화면 해상도와 상관없는 좌표라
눈으로 읽는 것보다 정확하지만, 논문이 숫자로 준 값이 아니므로 결과는 모두 "그림 판독 값"이다.
축 밖으로 잘려 화면에 보이지 않는 점(clip)도 경로에는 남아 있어 따로 표시한다.

읽은 값으로 하는 계산
  F2: 그림 2 첫 열의 f(θ)에서 뛰는 크기 J와 기울기 f'(θ)을 읽고, 명제 2·3의 상수로 그림 2의 표본 수 N을 역산한다.
  F3: 그림 3에서 ZoBG가 상대 오차 1e-2, QFoBG가 1e-5에 닿는 시간(로그-로그 보간).
  F7: 그림 7의 AoBG 상대 편향 범위.
  F8: 그림 8의 σ 격자, 기울기, 추정량 사이 비, 표 1의 분산 AUC를 그림 8·10 곡선 적분으로 다시 얻을 수 있는지.
  F9: 그림 9의 N 의존성과 CFoBG/FoBG 비를 a + b/(N-1)로 맞춘 값.
  F10: 그림 10(Platformer)의 ZoBG/CFoBG 비와 FoBG 분산.

입력: paper/paper.pdf (README의 curl 명령으로 받음). 그림을 다시 그리거나 잘라 저장하지 않는다.
실행: python3 analysis/figure_read.py   -> analysis/figure_read_results.json   (PyMuPDF, numpy, 수 초)
"""
import json
import re
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "analysis" / "figure_read_results.json"

COL = {  # matplotlib 색 (PDF 안의 RGB)
    "red": (0.86, 0.15, 0.15), "orange": (0.92, 0.35, 0.05), "blue": (0.15, 0.39, 0.92),
    "green": (0.09, 0.64, 0.29), "purple": (0.49, 0.23, 0.93), "ink": (0.10, 0.10, 0.10),
    "g_blue": (0.11, 0.31, 0.85), "g_teal": (0.03, 0.57, 0.70), "g_brown": (0.71, 0.33, 0.04),
    "m_blue": (0.12, 0.47, 0.71), "m_orange": (1.0, 0.5, 0.05), "m_green": (0.17, 0.63, 0.17), "m_red": (0.84, 0.15, 0.16),
}
KAPPA1 = 0.25 - 1 / (2 * np.pi)          # 명제 3의 κ_n, n = 1


def same(c, ref, tol=0.02):
    return c is not None and all(abs(a - b) <= tol for a, b in zip(c, ref))


def spans(page):
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                t = "".join(ch["c"] for ch in s["chars"]).strip()
                if t:
                    out.append({"t": t, "bbox": s["bbox"], "size": s["size"]})
    return out


def minus_rects(drawings):
    """mathtext의 빼기 기호는 글자가 아니라 얇은 채운 사각형으로 그려진다(그림 2, 7, 8, 9, 10)."""
    out = []
    for d in drawings:
        r = d["rect"]
        if d["type"] == "f" and d.get("fill") == (0.0, 0.0, 0.0) and len(d["items"]) == 4 and r.height < 0.7 and 1.2 < r.width < 9:
            out.append(r)
    return out


def tick_label_value(base, exp, minus):
    """'10' + 지수 글자(+빼기 사각형)를 값으로 바꾼다. 지수 없이 숫자만 있으면 그 숫자."""
    if exp is None:
        v = float(base["t"].replace("\u2212", "-"))
        bx0 = base["bbox"][0]
        neg = any(bx0 - 4 <= r.x1 <= bx0 + 0.6 and base["bbox"][1] <= r.y0 <= base["bbox"][3] for r in minus)
        return -v if neg else v
    e = float(exp["t"].replace("\u2212", "-"))
    if e < 0:  # 빼기 기호가 글자로 들어 있는 그림(그림 3)
        return 10.0 ** e
    ex0, ey0, ex1, ey1 = exp["bbox"]
    neg = any(r.x1 <= ex0 + 0.6 and r.x0 >= base["bbox"][2] - 1.0 and ey0 - 1 <= (r.y0 + r.y1) / 2 <= ey1 + 1 for r in minus)
    return 10.0 ** (-e if neg else e)


def axis_ticks(drawings, frame, which):
    """프레임 가장자리에 붙은 짧은 검은 선(주 눈금)의 위치."""
    x0, y0, x1, y1 = frame
    pos = []
    for d in drawings:
        if len(d["items"]) != 1 or d["items"][0][0] != "l" or not same(d.get("color"), (0, 0, 0), 0.01):
            continue
        p, q = d["items"][0][1], d["items"][0][2]
        length = abs(p.x - q.x) + abs(p.y - q.y)
        if not (0.5 < length < 5):
            continue
        if which == "y" and abs(p.y - q.y) < 1e-3 and min(abs(p.x - x0), abs(q.x - x0)) < 0.6 and y0 - 1 <= p.y <= y1 + 1:
            pos.append((p.y, length))
        if which == "x" and abs(p.x - q.x) < 1e-3 and min(abs(p.y - y1), abs(q.y - y1)) < 0.6 and x0 - 1 <= p.x <= x1 + 1:
            pos.append((p.x, length))
    if not pos:
        return []
    major = max(L for _, L in pos)
    return sorted({round(v, 3) for v, L in pos if L > 0.8 * major})


def axis_map(page, drawings, frame, which, log):
    """눈금 위치와 눈금 글자로 좌표 -> 값 사상을 만든다 (로그 축이면 log10 값에 선형)."""
    sp, minus = spans(page), minus_rects(drawings)
    x0, y0, x1, y1 = frame
    pairs = []
    for t in axis_ticks(drawings, frame, which):
        if which == "y":
            cand = [s for s in sp if x0 - 30 <= s["bbox"][2] <= x0 + 0.5 and abs((s["bbox"][1] + s["bbox"][3]) / 2 - t) < 7]
        else:
            cand = [s for s in sp if y1 - 2.0 <= s["bbox"][1] <= y1 + 14 and abs((s["bbox"][0] + s["bbox"][2]) / 2 - t) < 9]
        nums = [s for s in cand if re.fullmatch(r"[\u2212-]?[0-9]+(\.[0-9]+)?", s["t"])]
        if not nums:
            continue
        big = max(s["size"] for s in nums)
        bases = [s for s in nums if s["size"] >= 0.9 * big]
        exps = [s for s in nums if s["size"] < 0.85 * big]
        center = (lambda s: (s["bbox"][1] + s["bbox"][3]) / 2) if which == "y" else (lambda s: (s["bbox"][0] + s["bbox"][2]) / 2)
        base = min(bases, key=lambda s: abs(center(s) - t))
        exp = None
        if base["t"] == "10" and exps:
            right = [s for s in exps if base["bbox"][2] - 1.5 <= s["bbox"][0] <= base["bbox"][2] + 6 and abs(s["bbox"][1] - base["bbox"][1]) < 4]
            if right:
                exp = min(right, key=lambda s: s["bbox"][0])
        if log and exp is None:
            continue
        v = tick_label_value(base, exp, minus)
        pairs.append((t, np.log10(v) if log else v))
    if len(pairs) < 2:
        raise RuntimeError(f"눈금이 부족합니다: {which} {frame} {pairs}")
    c = np.array(pairs)
    A = np.c_[c[:, 0], np.ones(len(c))]
    coef = np.linalg.lstsq(A, c[:, 1], rcond=None)[0]
    return {"coef": coef.tolist(), "log": log, "ticks": [[float(a), float(b)] for a, b in pairs],
            "fit_max_err": float(np.max(np.abs(A @ coef - c[:, 1])))}


def to_val(m, coord):
    v = m["coef"][0] * coord + m["coef"][1]
    return 10.0 ** v if m["log"] else v


def polylines(drawings, frame, color, min_items=3, pad=3):
    x0, y0, x1, y1 = frame
    out = []
    for d in drawings:
        if d["type"] != "s" or not same(d.get("color"), color) or len(d["items"]) < min_items:
            continue
        r = d["rect"]
        if r.x0 < x0 - pad or r.x1 > x1 + pad or not (r.y0 <= y1 + pad and r.y1 >= y0 - pad):
            continue
        pts = []
        for it in d["items"]:
            if it[0] == "l":
                for p in (it[1], it[2]):
                    if not pts or abs(pts[-1][0] - p.x) + abs(pts[-1][1] - p.y) > 1e-6:
                        pts.append((p.x, p.y))
        out.append(pts)
    return out


def markers(drawings, frame, color, pad=2):
    x0, y0, x1, y1 = frame
    out = []
    for d in drawings:
        if d["type"] != "fs" or not same(d.get("fill"), color):
            continue
        r = d["rect"]
        if r.width > 6 or r.height > 6:
            continue
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
            out.append((cx, cy))
    return sorted(out)


def read_curves(drawings, frame, color, xm, ym, min_items=3):
    res = []
    for pts in polylines(drawings, frame, color, min_items):
        res.append({"x": [to_val(xm, p[0]) for p in pts], "y": [to_val(ym, p[1]) for p in pts],
                    "clipped_outside_axes": [bool(p[1] > frame[3] + 0.5 or p[1] < frame[1] - 0.5) for p in pts]})
    return res


def slope(x, y):
    return float(np.polyfit(np.log10(np.asarray(x)), np.log10(np.asarray(y)), 1)[0])


def frames_on(drawings, min_w=50):
    """흰 배경 사각형 가운데 축 크기인 것."""
    out = []
    for d in drawings:
        r = d["rect"]
        if d["type"] == "f" and d.get("fill") == (1.0, 1.0, 1.0) and len(d["items"]) == 1 and d["items"][0][0] == "re" and r.width > min_w:
            out.append((r.x0, r.y0, r.x1, r.y1))
    return out


def cross_time(t, e, level):
    """로그-로그 선형 보간으로 오차가 level 아래로 처음 내려가는 시간."""
    t, e = np.log10(np.asarray(t)), np.log10(np.asarray(e))
    L = np.log10(level)
    for i in range(len(e) - 1):
        if e[i] >= L >= e[i + 1]:
            w = (e[i] - L) / (e[i] - e[i + 1])
            return float(10 ** (t[i] + w * (t[i + 1] - t[i])))
    return None


def auc_variants(sig, var):
    """표 1의 '로그 σ 축의 AUC'를 몇 가지 정의로 계산한다(정의가 본문에 없음)."""
    s, v = np.asarray(sig), np.asarray(var)
    o = np.argsort(s)
    s, v = s[o], v[o]
    l10 = np.log10(s)
    trap10 = float(np.sum((v[1:] + v[:-1]) / 2 * np.diff(l10)))
    return {"trapz_log10": trap10, "trapz_ln": trap10 * np.log(10), "mean_over_points": float(v.mean()),
            "trapz_log10_over_range": trap10 / float(l10[-1] - l10[0])}


# ---------------------------------------------------------------- 그림별 읽기
def read_fig2(doc):
    page = doc[5]
    dr = page.get_drawings()
    fr = frames_on(dr, min_w=40)
    rows = ["A_bounce", "B_wall", "C_bar"]
    fcol = sorted([f for f in fr if f[0] < 200 and f[2] < 290], key=lambda f: f[1])
    vcol = sorted([f for f in fr if f[0] > 290 and f[2] - f[0] < 100], key=lambda f: (round(f[1]), f[0]))
    res = {}
    for i, row in enumerate(rows):
        f = fcol[i]
        xm, ym = axis_map(page, dr, f, "x", log=False), axis_map(page, dr, f, "y", log=False)
        curve = read_curves(dr, f, COL["ink"], xm, ym, min_items=3)[0]
        lines = {}
        for nm, c in (("theta_disc", COL["orange"]), ("theta_away", COL["blue"])):
            for d in dr:
                r = d["rect"]
                if d["type"] == "s" and same(d.get("color"), c) and len(d["items"]) == 1 and abs(r.x0 - r.x1) < 0.01 and f[0] < r.x0 < f[2] and abs(r.y0 - f[1]) < 1:
                    lines[nm] = round(to_val(xm, r.x0), 4)
        res[f"fig2_{row}_f"] = {"x_axis": xm, "y_axis": ym, "f": curve, **lines}
        for j, kind in enumerate(("at_discontinuity", "away")):
            g = vcol[2 * i + j]
            xm2, ym2 = axis_map(page, dr, g, "x", log=True), axis_map(page, dr, g, "y", log=True)
            d = {"x_axis": xm2, "y_axis": ym2}
            for est, c in (("ZoBG", "green"), ("CFoBG", "purple")):
                cur = read_curves(dr, g, COL[c], xm2, ym2, min_items=10)
                d[est] = cur[0] if cur else None
            res[f"fig2_{row}_{kind}"] = d
    return res


def read_fig3(doc):
    page = doc[6]
    dr = page.get_drawings()
    f = [fr for fr in frames_on(dr, min_w=100) if fr[2] - fr[0] < 190][0]
    xm, ym = axis_map(page, dr, f, "x", log=True), axis_map(page, dr, f, "y", log=True)
    out = {"x_axis": xm, "y_axis": ym}
    legend = (408.0, 538.0, 500.0, 562.0)   # 범례 상자 안의 선 표본은 뺀다
    for nm, c in (("Cylinder", "m_blue"), ("Suction cup", "m_orange"), ("Rubik's cube", "m_green"), ("Elephant", "m_red")):
        curves = []
        for pts in polylines(dr, f, COL[c], min_items=2):
            if all(legend[0] <= p[0] <= legend[2] and legend[1] <= p[1] <= legend[3] for p in pts):
                continue
            curves.append({"t_us": [to_val(xm, p[0]) for p in pts], "rel_err": [to_val(ym, p[1]) for p in pts],
                           "clipped_outside_axes": [bool(p[1] > f[3] + 0.5) for p in pts]})
        zo = max(curves, key=lambda c: max(c["t_us"]))      # ZoBG는 시간이 긴 쪽(10–2e4 µs)
        qf = min(curves, key=lambda c: max(c["t_us"]))      # QFoBG는 1 µs 안팎
        out[nm] = {"ZoBG": zo, "QFoBG": qf}
    return out


def read_fig7_8(doc):
    page = doc[15]
    dr = page.get_drawings()
    fr = frames_on(dr)
    res = {}
    f7 = sorted([f for f in fr if f[1] < 150 and f[2] - f[0] < 150], key=lambda f: f[0])
    for name, f in zip(["fig7_bounce", "fig7_wall", "fig7_bar"], f7):
        xm, ym = axis_map(page, dr, f, "x", log=True), axis_map(page, dr, f, "y", log=True)
        d = {"x_axis": xm, "y_axis": ym}
        for gam, c in (("0.01", "g_blue"), ("0.1", "g_teal"), ("0.5", "g_brown"), ("1.0", "red")):
            cur = read_curves(dr, f, COL[c], xm, ym, min_items=10)
            d[f"gamma_{gam}"] = cur[0] if cur else None
        res[name] = d
    f8 = sorted([f for f in fr if f[1] > 300 and f[2] - f[0] < 160], key=lambda f: f[0])
    for name, f in zip(["fig8_jump", "fig8_land_jump"], f8):
        xm, ym = axis_map(page, dr, f, "x", log=True), axis_map(page, dr, f, "y", log=True)
        d = {"x_axis": xm, "y_axis": ym}
        for est, c in (("ZoBG", "red"), ("FoBG", "orange"), ("CFoBG", "blue")):
            cur = read_curves(dr, f, COL[c], xm, ym, min_items=5)
            d[est] = cur[0] if cur else None
            d[est + "_band_upper"] = band_upper(dr, f, COL[c], xm, ym)
        res[name] = d
    return res


def band_upper(dr, f, color, xm, ym):
    """±1 표준편차 띠(채운 다각형)의 위쪽 가장자리. 아래쪽은 평균 - 표준편차 <= 0이면 로그 축에서 무한대로 내려간다."""
    for d in dr:
        if d["type"] == "fs" and same(d.get("fill"), color) and len(d["items"]) >= 10 and f[0] - 3 <= d["rect"].x0 and d["rect"].x1 <= f[2] + 3:
            pts = []
            for it in d["items"]:
                if it[0] == "l":
                    for p in (it[1], it[2]):
                        if not pts or abs(pts[-1][0] - p.x) + abs(pts[-1][1] - p.y) > 1e-6:
                            pts.append((p.x, p.y))
            half = len(pts) // 2
            lower = pts[1:half + 1]
            upper = pts[half + 1:]
            return {"x": [to_val(xm, q[0]) for q in upper], "y": [to_val(ym, q[1]) for q in upper],
                    "lower_edge_infinite": [bool(q[1] > 4000) for q in lower]}
    return None


def on_grid(x, y, grid, tol=0.005):
    """축 경계에서 잘린 경로의 인공 꼭짓점(격자에 없는 x)을 뺀다."""
    keep = [(a, b) for a, b in zip(x, y) if np.min(np.abs(np.asarray(grid) / a - 1)) < tol]
    return np.array([k[0] for k in keep]), np.array([k[1] for k in keep])


def read_fig9_10(doc):
    page = doc[16]
    dr = page.get_drawings()
    fr = frames_on(dr)
    res = {}
    f9 = sorted([f for f in fr if f[1] < 150 and f[2] - f[0] < 160], key=lambda f: f[0])
    for name, f in zip(("fig9_jump", "fig9_land_jump"), f9):
        xm, ym = axis_map(page, dr, f, "x", log=False), axis_map(page, dr, f, "y", log=True)
        d = {"x_axis": xm, "y_axis": ym}
        for est, c in (("ZoBG", "red"), ("FoBG", "orange"), ("CFoBG", "blue")):
            mk = [m for m in markers(dr, f, COL[c]) if not (f[2] - 40 < m[0] < f[2] and f[1] + 30 < m[1] < f[1] + 60)]  # 범례 표지 제외
            d[est] = {"N": [round(to_val(xm, m[0]), 3) for m in mk], "mean_variance": [to_val(ym, m[1]) for m in mk]}
        res[name] = d
    f = [f for f in fr if f[1] > 350 and f[2] - f[0] < 260][0]
    xm, ym = axis_map(page, dr, f, "x", log=True), axis_map(page, dr, f, "y", log=True)
    d = {"x_axis": xm, "y_axis": ym}
    for est, c in (("ZoBG", "red"), ("FoBG", "orange"), ("CFoBG", "blue")):
        cur = read_curves(dr, f, COL[c], xm, ym, min_items=10)
        d[est] = cur[0] if cur else None
    res["fig10_platformer"] = d
    return res


# ---------------------------------------------------------------- 계산
def summarize(raw):
    s = {}
    # F2: 그림 2 첫 열에서 J, f'을 읽고 명제 2·3으로 N을 역산
    f2 = {}
    for row in ("A_bounce", "B_wall", "C_bar"):
        fd = raw[f"fig2_{row}_f"]
        x, y = np.array(fd["f"]["x"]), np.array(fd["f"]["y"])
        td, ta = fd["theta_disc"], fd["theta_away"]
        i = int(np.argmin(np.abs(x - td)))
        left = y[x < td - 1e-3][-1] if np.any(x < td - 1e-3) else None
        right = y[x > td + 1e-3][0] if np.any(x > td + 1e-3) else None
        J = float(right - left)
        m = np.abs(x - ta) < 0.12
        fprime = float(np.polyfit(x[m], y[m], 1)[0]) if m.sum() >= 2 else 0.0
        at, aw = raw[f"fig2_{row}_at_discontinuity"], raw[f"fig2_{row}_away"]
        out = {"theta_disc": td, "theta_away": ta, "jump_J": J, "fprime_away": fprime}
        for est in ("ZoBG", "CFoBG"):
            sx, sv = np.array(at[est]["x"]), np.array(at[est]["y"])
            k = int(np.argmin(sx))
            out[f"N_from_prop3_{est}"] = float(KAPPA1 * J ** 2 / (sx[k] ** 2 * sv[k]))
            ax_, av = np.array(aw[est]["x"]), np.array(aw[est]["y"])
            small = ax_ <= 0.1 + 1e-12
            out[f"slope_at_disc_sigma_le_0.1_{est}"] = slope(sx[sx <= 0.1 + 1e-12], sv[sx <= 0.1 + 1e-12])
            pos = av > 1e-29
            out[f"slope_away_sigma_le_0.1_{est}"] = slope(ax_[small & pos], av[small & pos]) if (small & pos).sum() >= 3 else None
            out[f"var_away_min_sigma_{est}"] = float(av[int(np.argmin(ax_))])
            out[f"var_at_min_sigma_{est}"] = float(sv[k])
        out["sigma_min"] = float(np.min(np.array(at["ZoBG"]["x"])))
        if abs(fprime) > 1e-6:
            out["N_from_prop2_ZoBG"] = float(2 * fprime ** 2 / out["var_away_min_sigma_ZoBG"])
        out["ZoBG_equals_CFoBG_everywhere"] = bool(np.allclose(at["ZoBG"]["y"], at["CFoBG"]["y"], rtol=1e-9) and
                                                   np.allclose(aw["ZoBG"]["y"], aw["CFoBG"]["y"], rtol=1e-9))
        out["away_ratio_ZoBG_over_CFoBG_min_sigma"] = out["var_away_min_sigma_ZoBG"] / out["var_away_min_sigma_CFoBG"]
        f2[row] = out
    s["F2_fig2"] = f2
    # F3: 그림 3
    f3 = {}
    for nm in ("Cylinder", "Suction cup", "Rubik's cube", "Elephant"):
        d = raw["fig3"][nm]
        z, q = d["ZoBG"], d["QFoBG"]
        f3[nm] = {"ZoBG_time_to_1e-2_us": cross_time(z["t_us"], z["rel_err"], 1e-2),
                  "ZoBG_time_range_us": [min(z["t_us"]), max(z["t_us"])], "ZoBG_err_range": [min(z["rel_err"]), max(z["rel_err"])],
                  "ZoBG_slope_err_vs_time": slope(z["t_us"], z["rel_err"]),
                  "QFoBG_time_to_1e-5_us": cross_time(q["t_us"], q["rel_err"], 1e-5),
                  "QFoBG_time_range_us": [min(q["t_us"]), max(q["t_us"])],
                  "QFoBG_points_clipped_below_axes": int(sum(q["clipped_outside_axes"]))}
    s["F3_fig3"] = f3
    # F7
    f7 = {}
    for k in ("fig7_bounce", "fig7_wall", "fig7_bar"):
        d = raw[k]
        f7[k] = {g: {"bias_at_sigma_min": float(np.array(d[g]["y"])[np.argmin(d[g]["x"])]),
                     "bias_at_sigma_1": float(np.array(d[g]["y"])[np.argmax(d[g]["x"])]), "max_bias": float(max(d[g]["y"]))}
                 for g in ("gamma_0.01", "gamma_0.1", "gamma_0.5", "gamma_1.0") if d[g]}
        f7[k]["sigma_range"] = [float(min(d["gamma_0.01"]["x"])), float(max(d["gamma_0.01"]["x"]))]
    s["F7_fig7"] = f7
    # F8 + 표 1 AUC
    table1 = {"fig8_jump": {"ZoBG": 9.05, "FoBG": 1.4e-3, "CFoBG": 2.6e-3},
              "fig8_land_jump": {"ZoBG": 1.6e1, "FoBG": 8.5e-4, "CFoBG": 1.8e-3},
              "fig10_platformer": {"ZoBG": 8.0e1, "FoBG": 0.0, "CFoBG": 8.0e1}}
    f8 = {}
    for k in ("fig8_jump", "fig8_land_jump"):
        d = raw[k]
        sig = np.array(d["ZoBG"]["x"])
        out = {"sigma_grid": sig.tolist(), "sigma_ratio_between_levels": float(np.exp(np.mean(np.diff(np.log(sig))))),
               "levels_to_reach_from_1": float(np.log(sig.min()) / np.log(np.exp(np.mean(np.diff(np.log(sig))))))}
        for e in ("ZoBG", "FoBG", "CFoBG"):
            x, y = on_grid(d[e]["x"], d[e]["y"], sig)
            o = np.argsort(-x)
            x, y = x[o], y[o]
            small = x <= 0.042
            bu = d[e + "_band_upper"]
            bx, by = on_grid(bu["x"], bu["y"], sig)
            sd_over_mean = [float((by[np.argmin(np.abs(bx - a))] - b) / b) for a, b in zip(x, y)]
            out[e] = {"sigma": x.tolist(), "var": y.tolist(), "slope_all": slope(x, y),
                      "slope_sigma_le_0.042": slope(x[small], y[small]) if small.sum() >= 2 else None,
                      "local_slopes": [float(np.log(y[i] / y[i + 1]) / np.log(x[i] / x[i + 1])) for i in range(len(x) - 1)],
                      "n_grid_points_drawn": int(len(x)), "n_points_below_axes": int(sum(d[e]["clipped_outside_axes"])),
                      "sd_over_mean_across_steps": sd_over_mean,
                      "lower_band_edge_infinite_at": [float(a) for a, inf in zip(bx, bu["lower_edge_infinite"]) if inf] if bu else None,
                      "auc": auc_variants(x, y), "table1_auc": table1[k][e]}
            out[e]["table1_over_trapz_log10"] = table1[k][e] / out[e]["auc"]["trapz_log10"]
            out[e]["table1_over_trapz_ln"] = table1[k][e] / out[e]["auc"]["trapz_ln"]
        n = min(len(out[e]["var"]) for e in ("ZoBG", "FoBG", "CFoBG"))
        z, f, c = (np.array(out[e]["var"][:n]) for e in ("ZoBG", "FoBG", "CFoBG"))
        out["ratio_ZoBG_over_CFoBG"] = (z / c).tolist()
        out["ratio_CFoBG_over_FoBG"] = (c / f).tolist()
        out["auc_ratio_ZoBG_over_CFoBG_fig"] = out["ZoBG"]["auc"]["trapz_log10"] / out["CFoBG"]["auc"]["trapz_log10"]
        out["auc_ratio_ZoBG_over_CFoBG_table1"] = table1[k]["ZoBG"] / table1[k]["CFoBG"]
        out["auc_ratio_CFoBG_over_FoBG_fig"] = out["CFoBG"]["auc"]["trapz_log10"] / out["FoBG"]["auc"]["trapz_log10"]
        out["auc_ratio_CFoBG_over_FoBG_table1"] = table1[k]["CFoBG"] / table1[k]["FoBG"]
        f8[k] = out
    s["F8_fig8_table1_auc"] = f8
    # F9
    f9 = {}
    for k in ("fig9_jump", "fig9_land_jump"):
        d = raw[k]
        N = np.array(d["ZoBG"]["N"])
        z, f, c = (np.array(d[e]["mean_variance"]) for e in ("ZoBG", "FoBG", "CFoBG"))
        r = c / f
        A = np.c_[np.ones(len(N)), 1 / (N - 1)]
        (a, b), *_ = np.linalg.lstsq(A, r, rcond=None)
        i4 = int(np.argmin(np.abs(N - 4)))
        f9[k] = {"N": N.tolist(), "ZoBG": z.tolist(), "FoBG": f.tolist(), "CFoBG": c.tolist(),
                 "slope_vs_N": {"ZoBG": slope(N, z), "FoBG": slope(N, f), "CFoBG": slope(N, c)},
                 "ratio_ZoBG_over_CFoBG": (z / c).tolist(), "ratio_ZoBG_over_FoBG": (z / f).tolist(),
                 "ratio_CFoBG_over_FoBG": r.tolist(), "fit_ratio_a_plus_b_over_Nm1": {"a": float(a), "b": float(b),
                 "max_abs_resid": float(np.max(np.abs(A @ np.array([a, b]) - r)))},
                 "ZoBG_pairs_to_match_CFoBG_N4": float(4 * z[i4] / c[i4]), "ZoBG_pairs_to_match_FoBG_N4": float(4 * z[i4] / f[i4])}
    s["F9_fig9"] = f9
    # F10
    d = raw["fig10_platformer"]
    z, c = np.array(d["ZoBG"]["y"]), np.array(d["CFoBG"]["y"])
    fo = d["FoBG"]
    s["F10_fig10"] = {"sigma_range": [float(min(d["ZoBG"]["x"])), float(max(d["ZoBG"]["x"]))], "n_sigma_points": len(z),
                      "ratio_ZoBG_over_CFoBG_range": [float((z / c).min()), float((z / c).max())],
                      "ZoBG_var_range": [float(z.min()), float(z.max())], "ZoBG_sigma_at_max": float(np.array(d["ZoBG"]["x"])[np.argmax(z)]),
                      "FoBG_var_range": [float(min(fo["y"])), float(max(fo["y"]))], "FoBG_sigma_last_drawn": float(min(fo["x"])),
                      "FoBG_points_clipped": int(sum(fo["clipped_outside_axes"])),
                      "auc_ZoBG": auc_variants(d["ZoBG"]["x"], z), "auc_FoBG_drawn_part": auc_variants(fo["x"], fo["y"]),
                      "table1_auc": table1["fig10_platformer"]}
    return s


def main():
    doc = pymupdf.open(PDF)
    raw = {}
    raw.update(read_fig2(doc))
    raw["fig3"] = read_fig3(doc)
    raw.update(read_fig7_8(doc))
    raw.update(read_fig9_10(doc))
    summ = summarize(raw)
    out = {"note": "그림 판독 값: 원문 PDF 벡터 경로 좌표를 축 눈금으로 환산한 값. 논문이 숫자로 준 값이 아님.",
           "pdf": "arXiv:2612.22624v1", "kappa_1": KAPPA1, "summary": summ, "raw": raw}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(summ["F2_fig2"], indent=1, ensure_ascii=False))
    print(json.dumps(summ["F3_fig3"], indent=1, ensure_ascii=False))
    for k in ("fig8_jump", "fig8_land_jump"):
        o = summ["F8_fig8_table1_auc"][k]
        print(k, "grid ratio", round(o["sigma_ratio_between_levels"], 4), "levels", round(o["levels_to_reach_from_1"], 2))
        for e in ("ZoBG", "FoBG", "CFoBG"):
            print("  ", e, "slope<=0.042", o[e]["slope_sigma_le_0.042"], "AUC log10", o[e]["auc"]["trapz_log10"], "table", o[e]["table1_auc"],
                  "ratio", o[e]["table1_over_trapz_log10"])
    for k in ("fig9_jump", "fig9_land_jump"):
        o = summ["F9_fig9"][k]
        print(k, o["fit_ratio_a_plus_b_over_Nm1"], o["slope_vs_N"], round(o["ZoBG_pairs_to_match_CFoBG_N4"]), round(o["ZoBG_pairs_to_match_FoBG_N4"]))
    print(json.dumps(summ["F10_fig10"], indent=1, ensure_ascii=False))
    print(json.dumps(summ["F7_fig7"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
