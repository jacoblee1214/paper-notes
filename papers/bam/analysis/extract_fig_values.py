"""논문 그림 5, 7의 막대 높이를 PDF 벡터 도형에서 읽어 MAE 값(rad)으로 환산한다.

입력: paper/paper.pdf (arXiv v4, 6쪽). 도구: PyMuPDF(fitz).
방법: 6쪽 도형 중 모델별 색(M1..M6)의 막대 사각형 높이를, 같은 그림의 회색 눈금선(0.005 간격)으로 환산한다.
결과: analysis/fig_values.json (그림 판독 값. 논문이 준 표가 아니라 도형 좌표에서 읽은 값이다).
실행: python3 analysis/extract_fig_values.py
"""
import json, pathlib
import fitz
root = pathlib.Path(__file__).resolve().parents[1]
page = fitz.open(root / "paper/paper.pdf")[5]
COL = {(0.122, 0.467, 0.706): "M1", (1.0, 0.498, 0.055): "M2", (0.173, 0.627, 0.173): "M3",
       (0.839, 0.153, 0.157): "M4", (0.58, 0.404, 0.741): "M5", (0.549, 0.337, 0.294): "M6"}
def mod(c):
    if c is None: return None
    for k, v in COL.items():
        if all(abs(a - b) < 0.01 for a, b in zip(c, k)): return v
bars, grid = [], []
for d in page.get_drawings():
    f, s, r = d.get("fill"), d.get("color"), d["rect"]
    m = mod(f)
    if m and r.width < 6 and r.height > 0.3 and r.x0 > 0:
        bars.append((m, r.x0, r.y0, r.y1))
    elif s and all(abs(a - 0.69) < 0.02 for a in s) and r.height < 0.01:
        grid.append((r.x0, r.x1, r.y0))
# 막대의 아래 y(바닥선)로 그림을 나눈다 (범례 사각형은 높이가 작아 제외: 높이 > 3 만)
bars = [b for b in bars if (b[3] - b[2]) > 3 or b[1] < 500]
figs = {}
for m, x0, y0, y1 in bars:
    figs.setdefault(round(y1 / 8), []).append((m, x0, y0, y1))
out = {}
for key, items in sorted(figs.items()):
    base = sorted(i[3] for i in items)[len(items) // 2]
    xs = [i[1] for i in items]
    gl = sorted({round(g[2], 2) for g in grid if min(xs) - 40 < g[0] and g[1] < max(xs) + 40 and base - 100 < g[2] <= base + 0.3}, reverse=True)
    step = (gl[0] - gl[-1]) / (len(gl) - 1)  # 0.005 당 픽셀(pt)
    rows = [{"model": m, "x": round(x0, 2), "mae": round((base - y0) / step * 0.005, 5)} for m, x0, y0, y1 in sorted(items, key=lambda t: t[1])]
    out[f"fig_baseline_{base:.1f}"] = {"gridlines_y": gl, "pt_per_0.005": round(step, 3), "bars": rows}
(root / "analysis/fig_values.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, len(v["bars"]), v["pt_per_0.005"], len(v["gridlines_y"]))
