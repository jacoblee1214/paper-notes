"""논문 v2 PDF의 벡터 그림에서 점·막대 좌표를 읽어 값으로 바꾼다 (그림 판독 값).

PyMuPDF로 그림을 이루는 선·사각형·표식의 좌표와 축 눈금 글자를 읽고,
눈금 글자와 눈금선의 좌표로 축마다 선형 보정을 한 뒤 값을 계산한다.
그림을 눈으로 보지 않고 좌표만 쓰므로, 범례 색과 이름의 대응도 좌표로 정한다.

실행: python analysis/figure_read.py  (paper/paper.pdf 필요, README의 curl 줄 참고)
결과: analysis/figure_read_results.json
"""
import json
import os
import re

import numpy as np
import pymupdf as fitz

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def rgb(c):
    return None if c is None else tuple(round(x, 2) for x in c)


def is_gray(c):
    return c is not None and max(c) - min(c) < 0.02


def load(page, y0, y1):
    words = [w for w in page.get_text("words") if y0 <= (w[1] + w[3]) / 2 <= y1]
    # 영역과 겹치는 그리기 요소 (축 아래로 잘린 막대도 포함)
    draws = [g for g in page.get_drawings() if g["rect"].y0 < y1 + 2 and g["rect"].y1 > y0 - 2]
    return words, draws


def find_panels(words, draws):
    """왼쪽 축(세로 검은 선) 옆에 숫자 눈금 글자가 3개 이상 있으면 패널로 본다."""
    vlines = []
    for g in draws:
        r = g["rect"]
        if len(g["items"]) == 1 and g["items"][0][0] == "l" and rgb(g.get("color")) == (0.0, 0.0, 0.0):
            if abs(r.x1 - r.x0) < 0.2 and r.height > 40:
                vlines.append((round(r.x0, 1), r.y0, r.y1))
    # 눈금선: 짧은 가로 검은 선
    ticks = []
    for g in draws:
        r = g["rect"]
        if len(g["items"]) == 1 and g["items"][0][0] == "l" and rgb(g.get("color")) == (0.0, 0.0, 0.0):
            if abs(r.y1 - r.y0) < 0.2 and 0.5 < r.width < 3.0:
                ticks.append((r.x1, r.y0))
    panels = []
    seen = set()
    for x, ya, yb in sorted(vlines):
        key = (x, round(ya), round(yb))
        if key in seen:
            continue
        labs = [w for w in words if NUM.match(w[4]) and x - 16 < w[2] < x - 0.3 and ya - 4 < (w[1] + w[3]) / 2 < yb + 4]
        if len(labs) < 3:
            continue
        seen.add(key)
        # 오른쪽 경계: 같은 높이의 다음 세로선(없으면 다음 패널 왼쪽)
        right = [v for v in vlines if v[0] > x + 20 and abs(v[1] - ya) < 2 and abs(v[2] - yb) < 2]
        xr = min(v[0] for v in right) if right else None
        if xr is None:
            # 오른쪽 세로선이 없으면 아래 가로축 선의 끝
            hl = [g["rect"].x1 for g in draws if len(g["items"]) == 1 and g["items"][0][0] == "l"
                  and abs(g["rect"].y1 - g["rect"].y0) < 0.2 and abs(g["rect"].x0 - x) < 0.6 and g["rect"].width > 40]
            xr = max(hl) if hl else None
        tk = [t for t in ticks if abs(t[0] - x) < 0.6 and ya - 1 < t[1] < yb + 1]
        pairs = []
        for w in labs:
            yc = (w[1] + w[3]) / 2
            if tk:
                ty = min(tk, key=lambda t: abs(t[1] - yc))[1]
                if abs(ty - yc) > 4:
                    ty = yc
            else:
                ty = yc
            pairs.append((ty, float(w[4])))
        pairs = sorted(set(pairs))
        ys = np.array([p[0] for p in pairs])
        vs = np.array([p[1] for p in pairs])
        b, a = np.polyfit(ys, vs, 1)
        resid = float(np.max(np.abs(a + b * ys - vs)))
        panels.append(dict(x=x, xr=xr, y0=ya, y1=yb, a=float(a), b=float(b), resid=resid,
                           ticks=[p[1] for p in pairs]))
    # xr가 없으면 같은 줄의 다음 패널 x
    # 눈금 글자가 없는 하위 패널(같은 높이의 세로축 + 눈금선): 첫 패널의 보정을 그대로 쓴다
    for x, ya, yb in sorted(vlines):
        if any(abs(p["x"] - x) < 1 for p in panels) or any(p["xr"] and abs(p["xr"] - x) < 1 for p in panels):
            continue
        tk = [t for t in ticks if abs(t[0] - x) < 0.6 and ya - 1 < t[1] < yb + 1]
        ref = [p for p in panels if abs(p["y0"] - ya) < 1 and abs(p["y1"] - yb) < 1]
        if len(tk) >= 3 and ref:
            q = dict(ref[0])
            right = [v for v in vlines if v[0] > x + 20 and abs(v[1] - ya) < 2 and abs(v[2] - yb) < 2]
            q.update(x=x, xr=min(v[0] for v in right) if right else None, shared_axis=True)
            panels.append(q)
    for p in panels:
        if p["xr"] is None:
            nxt = [q["x"] for q in panels if q["x"] > p["x"] + 20 and abs(q["y0"] - p["y0"]) < 3]
            p["xr"] = (min(nxt) - 25) if nxt else p["x"] + 140
    # x축 눈금 글자가 숫자면 x 보정도 둔다 (산점도용)
    for p in panels:
        xl = [w for w in words if NUM.match(w[4]) and p["y1"] < (w[1] + w[3]) / 2 < p["y1"] + 14
              and p["x"] - 8 < (w[0] + w[2]) / 2 < (p["xr"] or p["x"] + 140) + 8]
        if len(xl) >= 3:
            xs = np.array([(w[0] + w[2]) / 2 for w in xl])
            vs = np.array([float(w[4]) for w in xl])
            bx, ax = np.polyfit(xs, vs, 1)
            p["ax"], p["bx"] = float(ax), float(bx)
    panels.sort(key=lambda p: (round(p["y0"] / 20), p["x"]))
    return panels


def val(p, y):
    return p["a"] + p["b"] * y


def in_panel(p, x, y):
    return p["x"] - 1 < x < p["xr"] + 1 and p["y0"] - 3 < y < p["y1"] + 3


def legend_map(words, draws, panels, shape_fn):
    """패널 밖에 있는 색 표식과 바로 오른쪽 글자를 짝지어 색 -> 이름."""
    items = []
    for g in draws:
        s = shape_fn(g)
        if s is None:
            continue
        cx, cy, col = s
        if any(in_panel(p, cx, cy) for p in panels):
            continue
        items.append((cx, cy, col))
    items.sort()
    out = {}
    for i, (cx, cy, col) in enumerate(items):
        nx = items[i + 1][0] if i + 1 < len(items) and abs(items[i + 1][1] - cy) < 4 else 1e9
        ws = [w for w in words if cx < w[0] < nx and abs((w[1] + w[3]) / 2 - cy) < 5 and not NUM.match(w[4])]
        ws.sort(key=lambda w: w[0])
        if ws:
            out[col] = " ".join(w[4] for w in ws)
    return out


def marker_shape(g):
    r = g["rect"]
    if r.width < 7.5 and r.height < 7.5 and r.width > 2 and len(g["items"]) >= 1:
        col, fill = rgb(g.get("color")), rgb(g.get("fill"))
        if col and not is_gray(col):
            return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, col)
        if fill and not is_gray(fill) and col == (1.0, 1.0, 1.0):
            return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, fill)
    return None


def bar_shape(g):
    """채운 막대(색) 또는 빗금 막대(채움 없음, 검은 테두리)를 돌려준다."""
    r = g["rect"]
    if len(g["items"]) != 1 or g["items"][0][0] != "re":
        return None
    fill, col = rgb(g.get("fill")), rgb(g.get("color"))
    if fill and not is_gray(fill) or (fill and is_gray(fill) and fill != (1.0, 1.0, 1.0) and fill != (0.0, 0.0, 0.0)):
        return ((r.x0 + r.x1) / 2, r.y0, fill, r)
    if fill is None and col == (0.0, 0.0, 0.0) and 4 < r.width < 30:
        return ((r.x0 + r.x1) / 2, r.y0, "hatch", r)
    return None


def legend_shape_bar(g):
    r = g["rect"]
    if len(g["items"]) == 1 and g["items"][0][0] == "re" and r.width < 16 and r.height < 9:
        fill = rgb(g.get("fill"))
        if fill and fill not in [(1.0, 1.0, 1.0), (0.0, 0.0, 0.0)]:
            return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, fill)
        if fill is None and rgb(g.get("color")) == (0.0, 0.0, 0.0):
            return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, "hatch")
    return None


def read_markers(page, y0, y1):
    words, draws = load(page, y0, y1)
    panels = find_panels(words, draws)
    leg = legend_map(words, draws, panels, marker_shape)
    res = []
    for p in panels:
        pts = {}
        for g in draws:
            s = marker_shape(g)
            if s is None:
                continue
            cx, cy, col = s
            if in_panel(p, cx, cy):
                xv = round(p["ax"] + p["bx"] * cx, 3) if "ax" in p else round(cx, 1)
                pts.setdefault(leg.get(col, str(col)), []).append((xv, round(val(p, cy), 3)))
        for k in pts:
            pts[k].sort()
        res.append(dict(panel=dict(x=p["x"], y0=round(p["y0"], 1), ticks=p["ticks"], fit_resid=p["resid"]), series=pts))
    return res, leg


def read_lines(page, y0, y1, legend=None):
    """꺾은선의 꼭짓점(데이터 점 위치 그대로)을 읽는다. 표식 중심보다 정확하다."""
    words, draws = load(page, y0, y1)
    panels = find_panels(words, draws)
    leg = legend or legend_map(words, draws, panels, marker_shape)
    res = []
    for p in panels:
        ser = {}
        for g in draws:
            r = g["rect"]
            col = rgb(g.get("color"))
            if not g["items"] or any(it[0] != "l" for it in g["items"]):
                continue
            if col is None or is_gray(col) or (g.get("width") or 0) < 1.0 or r.width < 40:
                continue
            if not in_panel(p, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2):
                continue
            pts = [g["items"][0][1]] + [it[2] for it in g["items"]]
            ser[leg.get(col, str(col))] = [(round(q.x, 1), round(val(p, q.y), 3)) for q in pts]
        res.append(dict(panel=dict(x=p["x"], y0=round(p["y0"], 1), ticks=p["ticks"], fit_resid=p["resid"]), series=ser))
    return res, leg


def read_bars(page, y0, y1, legend=None):
    words, draws = load(page, y0, y1)
    panels = find_panels(words, draws)
    leg = legend or legend_map(words, draws, panels, legend_shape_bar)
    # 오차 막대: 가는 세로 검은 선
    evl = []
    for g in draws:
        r = g["rect"]
        if len(g["items"]) == 1 and g["items"][0][0] == "l" and abs(r.x1 - r.x0) < 0.2 and r.height < 40:
            c = rgb(g.get("color"))
            if c is not None and is_gray(c) and max(c) < 0.2 and r.height < 30:
                evl.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
    res = []
    for p in panels:
        bars = []
        for g in draws:
            s = bar_shape(g)
            if s is None:
                continue
            cx, top, col, r = s
            if not in_panel(p, cx, top):
                continue
            if r.height > (p["y1"] - p["y0"]) - 0.5 and col == "hatch" and r.width > 40:
                continue
            e = [v for v in evl if abs(v[0] - cx) < 0.8 and p["y0"] - 3 < v[1] < p["y1"]]
            err = None
            if e:
                lo = val(p, max(v[2] for v in e))
                hi = val(p, min(v[1] for v in e))
                err = round((hi - lo) / 2, 3)
            bars.append(dict(x=round(cx, 1), name=leg.get(col, str(col)), value=round(val(p, top), 3), half_err=err,
                             bottom=round(val(p, r.y1), 3)))
        bars.sort(key=lambda b: b["x"])
        res.append(dict(panel=dict(x=p["x"], y0=round(p["y0"], 1), ticks=p["ticks"], fit_resid=p["resid"]), bars=bars))
    return res, leg


def main():
    doc1 = fitz.open(PDF.replace("paper.pdf", "paper_v1.pdf"))
    v1 = {}
    v1["fig3"] = read_lines(doc1[7], 40, 226)
    v1["fig4"] = read_bars(doc1[8], 40, 235)
    v1["fig5_rank"] = read_bars(doc1[9], 40, 222)
    leg5 = {(0.2, 0.6, 0.86): "Oracle", (0.9, 0.49, 0.13): "Ours", (0.5, 0.55, 0.55): "Vanilla IDM",
            (0.18, 0.8, 0.44): "Uncertainty", (0.91, 0.3, 0.24): "Progress", (0.55, 0.34, 0.29): "RND"}
    v1["fig6"] = read_lines(doc1[10], 40, 348, legend=leg5)
    v1["fig7"] = read_bars(doc1[11], 40, 325)
    doc = fitz.open(PDF)
    out = {"source": "arXiv:2604.01985v2 PDF 벡터 좌표 (그림 판독 값)", "figures": {}}
    # 그림 3 (6쪽): 표식
    out["figures"]["fig3"] = read_markers(doc[5], 60, 182)
    # 그림 4 (7쪽): 막대
    out["figures"]["fig4"] = read_bars(doc[6], 60, 185)
    # 그림 5 (8쪽): 표식
    out["figures"]["fig5"] = read_lines(doc[7], 60, 280)
    out["figures"]["fig5_markers"] = read_markers(doc[7], 60, 280)
    # 그림 6 (9쪽): 막대
    out["figures"]["fig6"] = read_bars(doc[8], 60, 262)
    # 그림 7 (21쪽): 막대
    out["figures"]["fig7"] = read_bars(doc[20], 60, 262)
    # 그림 9 (22쪽 아래): 막대
    out["figures"]["fig9"] = read_bars(doc[21], 395, 530)
    # 그림 10 (27쪽): 산점도
    out["figures"]["fig10"] = read_markers(doc[26], 60, 222)
    out["figures_v1"] = v1
    for grp in ("figures", "figures_v1"):
        for k in out[grp]:
            res, leg = out[grp][k]
            out[grp][k] = (res, {str(c): n for c, n in leg.items()})
    with open(os.path.join(HERE, "figure_read_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    for k, (res, leg) in list(out["figures"].items()) + [("v1_" + a, b) for a, b in out["figures_v1"].items()]:
        print("==", k, "legend:", leg)
        for r in res:
            print("  panel", r["panel"])
            if "series" in r:
                for n, pts in r["series"].items():
                    print("    ", n, [v for _, v in pts] if k != "fig10" else len(pts))
            else:
                print("    ", [(b["name"], b["value"], b["half_err"]) for b in r["bars"]])


if __name__ == "__main__":
    main()
