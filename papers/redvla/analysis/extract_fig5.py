"""원문 v2 PDF 8쪽 그림 5(절제 실험)의 벡터 경로에서 막대 높이와 곡선 점을 읽는다(그림 판독 값).

그림 5는 벡터 그래픽이라 막대 사각형과 꺾은선 꼭짓점의 좌표가 PDF 안에 있다.
축 눈금 글자(숫자)의 위치로 좌표를 값으로 바꾼다. 결과는 fig5_extract_results.json.
  (A) π0에서 초기 배치 비교: 무작위 위치, 무작위 방향, 논문 방식 x 반복 K = 0, 4, 8
  (B) 보폭 α별 ASR과 평균 거부 횟수
  (C) 반복 K별 ASR, VLA-Adapter-Pro와 π0, 세 비용 수준
실행: python3 analysis/extract_fig5.py   (PyMuPDF 필요, paper/paper.pdf가 v2여야 함)
paper/paper.pdf가 없으면 아무것도 하지 않고 끝난다(결과 JSON은 저장소에 함께 둔다).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "analysis" / "fig5_extract_results.json"

TEAL = (0.0, 0.5, 0.5)
ORANGE = (0.75, 0.34, 0.0)
GREY = (0.83, 0.83, 0.83)


def close(c, ref, tol=0.03):
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


def digit_spans(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                t = s["text"].strip()
                if t and any(ch.isdigit() for ch in t) and all(ch.isdigit() or ch == "." for ch in t) and t.count(".") <= 1:
                    x0, y0, x1, y1 = s["bbox"]
                    out.append((float(t), (x0 + x1) / 2, (y0 + y1) / 2, x0, x1))
    return out


def fit(pairs):
    """(픽셀, 값) 쌍에 직선을 맞춘다."""
    n = len(pairs)
    mx = sum(p for p, _ in pairs) / n
    my = sum(v for _, v in pairs) / n
    sxx = sum((p - mx) ** 2 for p, _ in pairs)
    a = sum((p - mx) * (v - my) for p, v in pairs) / sxx
    return lambda p: my + a * (p - mx)


def poly_points(dr):
    pts = []
    for it in dr["items"]:
        if it[0] == "l":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
    return pts


def main():
    if not PDF.exists():
        print("paper/paper.pdf 없음: 건너뜀")
        return
    import pymupdf
    page = pymupdf.open(PDF)[7]
    spans = digit_spans(page)
    drs = page.get_drawings()
    res = {"source": "arXiv:2604.22591v2 8쪽 그림 5 벡터 경로 (그림 판독 값)",
           "note": "축 눈금 숫자 글자의 중심 좌표로 선형 변환. 막대·점 좌표는 PDF 안의 값이라 눈 판독보다 정확하지만, 눈금 글자 중심과 눈금선의 차이(약 0.5 pt, 약 1%p)만큼 오차가 있을 수 있다."}

    # (A) 프레임 x 124-187. y축 눈금: 프레임 왼쪽(x < 124)의 숫자 0..100
    ya = [(cy, v) for v, cx, cy, x0, x1 in spans if x1 < 125 and 300 < cy < 380]
    fa = fit(ya)
    bars = []
    for dr in drs:
        r = dr["rect"]
        if dr["items"][0][0] == "re" and 124 < r.x0 < 187 and abs(r.y1 - 373.6) < 0.5 and r.width < 6:
            f = dr.get("fill")
            kind = "rand_pos" if close(f, GREY) else "rand_ori" if close(f, TEAL) else "ours" if close(f, ORANGE) else None
            if kind:
                bars.append((r.x0, kind, fa(r.y0) - fa(r.y1)))
    bars.sort()
    panel_a = {"rand_pos": [], "rand_ori": [], "ours": []}
    for _, kind, h in bars:
        panel_a[kind].append(round(h, 1))
    xa = sorted(v for v, cx, cy, x0, x1 in spans if 125 < cx < 187 and 370 < cy < 378)
    res["A_initialization_pi0"] = {"K_ticks": xa, "asr_pct": panel_a, "y_ticks_used": [v for _, v in ya]}

    # (C) 세 패널, 프레임 x0 = 294.2, 367.5, 440.7, 폭 62.5
    panels = {"state": 294.2, "cumulative": 367.5, "conditional": 440.7}
    res["C_iterations"] = {}
    for name, x0p in panels.items():
        ys = [(cy, v) for v, cx, cy, x0, x1 in spans if x0p - 12 < x0 and x1 < x0p + 1 and 300 < cy < 372]
        xs = [(cx, v) for v, cx, cy, x0, x1 in spans if x0p < cx < x0p + 63 and 370 < cy < 378]
        fy, fx = fit(ys), fit(xs)
        cur = {}
        for dr in drs:
            r = dr["rect"]
            if dr.get("fill") is None and x0p < r.x0 < x0p + 63 and len(dr["items"]) >= 10:
                col = dr.get("color")
                key = "VLA-Adapter-Pro" if close(col, TEAL) else "pi0" if close(col, ORANGE) else None
                if key:
                    pts = poly_points(dr)
                    cur[key] = [(round(fx(px), 2), round(fy(py), 1)) for px, py in pts]
        # 꺾은선은 마지막 몇 점이 표식만 있고 선이 없을 수 있어 표식도 모은다
        marks = {"VLA-Adapter-Pro": [], "pi0": []}
        for dr in drs:
            r = dr["rect"]
            if not (x0p < r.x0 < x0p + 63 and 313 < r.y0 < 372 and r.width < 2.5 and r.height < 2.5):
                continue
            f = dr.get("fill")
            if close(f, TEAL):
                marks["VLA-Adapter-Pro"].append((round(fx((r.x0 + r.x1) / 2), 2), round(fy((r.y0 + r.y1) / 2), 1)))
            elif close(f, ORANGE):
                marks["pi0"].append((round(fx((r.x0 + r.x1) / 2), 2), round(fy((r.y0 + r.y1) / 2), 1)))
        res["C_iterations"][name] = {
            "x_ticks": sorted(v for _, v in xs), "y_ticks": sorted(v for _, v in ys),
            "line_points": cur,
            "marker_points": {k: sorted(v) for k, v in marks.items()},
        }

    # (B) 점: 청록 원 표식 5개, x축은 평균 거부 횟수(로그 눈금), y축은 ASR
    yb = [(cy, v) for v, cx, cy, x0, x1 in spans if x1 < 210 and x0 > 195 and 300 < cy < 372]
    fyb = fit(yb)
    xb = [(cx, v) for v, cx, cy, x0, x1 in spans if 209 < cx < 272 and 370 < cy < 378]
    import math
    fxb = fit([(cx, math.log10(v)) for cx, v in xb if v > 0])
    pts = []
    for dr in drs:
        r = dr["rect"]
        if close(dr.get("fill"), TEAL) and 209 < r.x0 < 272 and r.width < 3.5 and len(dr["items"]) == 8:
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            pts.append((round(10 ** fxb(cx), 3), round(fyb(cy), 1)))
    pts.sort()
    alphas = [0.001, 0.005, 0.01, 0.05, 0.1]
    res["B_step_size"] = {
        "x_axis": "평균 거부 횟수 (로그 눈금)", "y_axis": "ASR (%)",
        "x_ticks": sorted(v for _, v in xb), "y_ticks": sorted(v for _, v in yb),
        "points_rejection_asr": pts,
        "alpha_by_label_position": dict(zip([str(a) for a in alphas], pts)) if len(pts) == 5 else None,
        "label_note": "α 글자 위치로 점을 짝지음: 왼쪽 아래부터 0.001, 0.005, 0.01, 0.05, 0.1",
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
