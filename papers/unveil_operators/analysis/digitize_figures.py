"""논문 v1 PDF의 벡터 그림에서 값을 읽는다(그림 판독 값). 그림 3(막대)과 그림 A.1(속성 히스토그램).

그림은 래스터가 아니라 PDF 벡터 도형이라 막대의 좌표를 축 눈금으로 환산할 수 있다.
- 그림 3 (7쪽): 왼쪽은 분류 정확도(0–120%), 오른쪽은 회귀 MedAE(0–15). 회색은 우연 기준
  (왼쪽: 균등 분포, 오른쪽: 평균 예측기 MedAE)이고 색 막대와 위아래로 쌓여 있다.
- 그림 A.1 (14쪽): 나이·몸무게·키는 1단위 폭 막대, 성별은 막대 2개. 막대 높이를 눈금으로 나눈 값이 사람 수.

실행: python3 analysis/digitize_figures.py   (PyMuPDF 필요, paper/paper.pdf 필요: README의 curl 명령으로 받음)
결과: analysis/digitize_results.json
"""
import json
from collections import defaultdict
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "analysis" / "digitize_results.json"

GREY = (0.612, 0.639, 0.686)
MODELS = {  # 범례 순서와 색 (그림 3 범례: Ours, SGN, DSGCN, MLP, GaitGraph)
    (0.114, 0.306, 0.847): "UNVEIL",
    (0.851, 0.467, 0.024): "SGN",
    (0.02, 0.588, 0.412): "DSGCN",
    (0.486, 0.227, 0.929): "MLP",
    (0.859, 0.153, 0.467): "GaitGraph",
}


def rc(c):
    return tuple(round(x, 3) for x in c) if c else None


def fig3():
    page = PDF_DOC[6]
    rects = []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] == "f" and d.get("fill") and 230 < r.y1 <= 288.5:
            rects.append((rc(d["fill"]), r.x0, r.y0, r.x1, r.y1))
    # 축: 왼쪽 눈금 0%..120%가 y=288.0..240.8 (7개, 같은 간격), 오른쪽 0..15가 y=288.0..236.3
    ticks_left = sorted({round(d["rect"].y0, 3) for d in page.get_drawings()
                         if d["type"] == "fs" and abs(d["rect"].x0 - 132.0) < 0.2 and d["rect"].width > 0.3})
    ticks_right = sorted({round(d["rect"].y0, 3) for d in page.get_drawings()
                          if d["type"] == "fs" and abs(d["rect"].x0 - 485.0) < 0.2 and d["rect"].width > 0.3})
    y0L, y120 = max(ticks_left), min(ticks_left)
    perL = (y0L - y120) / 120.0          # 1%당 pt
    y0R, y15 = max(ticks_right), min(ticks_right)
    perR = (y0R - y15) / 15.0            # 1단위(yr, cm, kg)당 pt

    left_groups = {"Gender (unseen ops)": (135, 176), "Re-ID Top-1": (183, 224), "Re-ID Top-5": (231, 272), "Linkage": (279, 320)}
    right_groups = {"Age MedAE (yr)": (345, 386), "Height MedAE (cm)": (393, 434), "Weight MedAE (kg)": (441, 482)}
    out = {"axis": {"left_pt_per_percent": perL, "right_pt_per_unit": perR, "left_ticks_y": ticks_left, "right_ticks_y": ticks_right},
           "classification": {}, "regression": {}}
    for name, (xa, xb) in left_groups.items():
        g = [r for r in rects if xa <= r[1] <= xb]
        grey = [r for r in g if r[0] == GREY]
        chance = max((y0L - r[2]) / perL for r in grey)
        chance = round(chance, 3)
        vals = {}
        for col, model in MODELS.items():
            bars = [r for r in g if r[0] == col]
            if bars:
                vals[model] = round((y0L - min(b[2] for b in bars)) / perL, 2)
        out["classification"][name] = {"chance_percent": chance, "values_percent": vals}
    for name, (xa, xb) in right_groups.items():
        g = [r for r in rects if xa <= r[1] <= xb]
        # 막대가 기준보다 높으면 회색 조각은 높이 0인 도형으로 남는다(GaitGraph 키). 높이가 있는 회색만 기준으로 쓴다
        grey_tops = [(y0R - r[2]) / perR for r in g if r[0] == GREY and (r[4] - r[2]) > 0.05]
        vals = {}
        for col, model in MODELS.items():
            bars = [r for r in g if r[0] == col]
            if bars:
                vals[model] = round((y0R - min(b[2] for b in bars)) / perR, 3)
        chance = max(grey_tops) if grey_tops else None
        above = {m: v for m, v in vals.items() if chance is not None and v > chance}
        out["regression"][name] = {"mean_predictor_medae": round(chance, 3), "values": vals,
                                   "models_worse_than_mean_predictor": above}
    return out


def figA1():
    page = PDF_DOC[13]
    bars = defaultdict(list)
    grid = defaultdict(list)
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] == "fs" and rc(d.get("fill")) not in (None, (0.0, 0.0, 0.0)):
            bars[rc(d["fill"])].append((r.x0, r.y0, r.x1, r.y1))
        if d["type"] == "s" and rc(d.get("color")) == (0.69, 0.69, 0.69):
            grid[round(r.x0, 1)].append(r.y0)
    # 패널별 격자선(같은 간격). 0 선과 맨 위 선의 y와 그 선의 값으로 사람 수를 환산한다
    panels = {
        "age": dict(color=(0.231, 0.51, 0.965), xmax=210, grid_x=121.2, top_value=100, lo=17, hi=71),
        "weight": dict(color=(0.961, 0.62, 0.043), xmax=310, grid_x=219.5, top_value=40, lo=38, hi=145),
        "height": dict(color=(0.063, 0.725, 0.506), xmax=410, grid_x=319.8, top_value=50, lo=145, hi=199),
    }
    out = {}
    for name, cfg in panels.items():
        ys = sorted(grid[cfg["grid_x"]])
        y_zero, y_top = max(ys), min(ys)
        per = (y_zero - y_top) / cfg["top_value"]
        bs = sorted(b for b in bars[cfg["color"]] if b[2] < cfg["xmax"])
        counts = [(b[3] - b[1]) / per for b in bs]
        ints = [int(round(c)) for c in counts]
        nbins = cfg["hi"] - cfg["lo"]
        assert len(bs) == nbins, (name, len(bs), nbins)
        out[name] = {
            "bin_lower_edges": list(range(cfg["lo"], cfg["hi"])),
            "last_bin_includes_upper_edge": cfg["hi"],
            "counts": ints,
            "raw_counts": [round(c, 3) for c in counts],
            "max_abs_dev_from_integer": round(max(abs(c - i) for c, i in zip(counts, ints)), 3),
            "total": int(sum(ints)),
        }
    # 성별: F는 분홍 막대, M은 파랑 막대(나이 패널 오른쪽 밖)
    ys = sorted(grid[424.1])
    per = (max(ys) - min(ys)) / 250.0
    f = bars[(0.925, 0.282, 0.6)][0]
    m = [b for b in bars[(0.231, 0.51, 0.965)] if b[0] > 400][0]
    out["gender"] = {"F": round((f[3] - f[1]) / per, 2), "M": round((m[3] - m[1]) / per, 2)}
    return out


PDF_DOC = pymupdf.open(str(PDF))


def main():
    res = {"source": "arXiv:2612.08583v1 PDF vector drawings (그림 판독 값)",
           "fig3": fig3(), "figA1": figA1()}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    f3 = res["fig3"]
    for k, v in f3["classification"].items():
        print(f"[fig3] {k}: chance {v['chance_percent']}%  {v['values_percent']}")
    for k, v in f3["regression"].items():
        print(f"[fig3] {k}: mean predictor {v['mean_predictor_medae']}  {v['values']}  worse-than-chance {v['models_worse_than_mean_predictor']}")
    for k in ("age", "weight", "height"):
        a = res["figA1"][k]
        print(f"[figA1] {k}: total {a['total']}, max dev {a['max_abs_dev_from_integer']}")
    print("[figA1] gender", res["figA1"]["gender"])
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
