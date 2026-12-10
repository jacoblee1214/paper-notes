#!/usr/bin/env python3
"""논문 그림 3·4(벡터 꺾은선)의 좌표에서 PDMS 값을 읽어 fig3_4_values.json으로 저장한다.

입력: paper/paper.pdf (arXiv:2612.05215v1, 다시 받는 명령은 README 참조)
방법: PyMuPDF로 7쪽의 꺾은선(색으로 계열 구분)과 눈금선 위치를 읽어 y 좌표를 PDMS로 바꾼다.
      계열 대응은 범례 위치(왼쪽부터 Full / Future BEV+History / Only Future Gaussian /
      Only Future BEV)와 마커 색으로 정했고, 오른쪽 끝 값은 그림에 적힌 숫자와 대조한다.
      판독 오차는 눈금 간격의 1% 안쪽(약 0.02 PDMS)이다.
실행: python3 analysis/digitize_fig3_4.py
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import fitz  # PyMuPDF

HERE = os.path.dirname(os.path.abspath(__file__))
doc = fitz.open(os.path.join(HERE, "..", "paper", "paper.pdf"))
pg = doc[6]

SERIES = {  # 선 색(R) -> 계열
    0.463: "Full(GaussFut+Hist)",
    0.549: "FutBEV+Hist",
    0.369: "OnlyFutGauss",
    0.678: "OnlyFutBEV",
}


def calib(ticks):
    """[(값, 눈금선 y)] -> (a, b): 값 = a + b*y (최소제곱)."""
    n = len(ticks)
    mv = sum(v for v, _ in ticks) / n
    my = sum(y for _, y in ticks) / n
    b = sum((v - mv) * (y - my) for v, y in ticks) / sum((y - my) ** 2 for _, y in ticks)
    return mv - b * my, b


def lines_of(box):
    """box=(x0,y0,x1,y1) 안의 꺾은선(채움 없음, 3개 선분)을 계열별 점 목록으로."""
    out = {}
    for d in pg.get_drawings():
        if d["type"] != "s" or len(d["items"]) != 3 or any(it[0] != "l" for it in d["items"]):
            continue
        r = d["rect"]
        if not (box[0] <= r.x0 and r.x1 <= box[2] and box[1] <= r.y0 and r.y1 <= box[3]):
            continue
        key = round(d["color"][0], 3)
        if key not in SERIES:
            continue
        its = d["items"]
        pts = [(its[0][1].x, its[0][1].y)] + [(it[2].x, it[2].y) for it in its]
        out[SERIES[key]] = pts
    return out


# 그림 3: 눈금선 y(88,90,92,94,96) = 133.3, 120.9, 108.4, 96.0, 83.6
a3, b3 = calib([(88, 133.3), (90, 120.9), (92, 108.4), (94, 96.0), (96, 83.6)])
# 이 쪽의 세로 눈금선을 직접 읽어 확인
panels3 = {
    "localization_m(clean,0.5,1,2)": (78, 60, 175, 142),
    "representation_sigma(clean,0.25,0.5,1)": (199, 60, 296, 142),
    "missed_pct(clean,25,50,75)": (320, 60, 417, 142),
    "phantom(clean,1,2,3)": (441, 60, 538, 142),
}
res = {"fig3": {}, "fig4": {}}
for name, box in panels3.items():
    res["fig3"][name] = {s: [round(a3 + b3 * y, 2) for _, y in pts] for s, pts in lines_of(box).items()}

# 그림 4: 눈금 숫자(84,88,92,96)의 y 중심 = 단어 상단 + 3.3
words = [(w[1], w[4]) for w in pg.get_text("words") if 255 < w[1] < 312 and w[0] < 75]
tick = {int(t): y + 3.3 for y, t in words if t in ("84", "88", "92", "96")}
a4, b4 = calib([(v, y) for v, y in tick.items()])
panels4 = {"token_accuracy(Best,Good,Fair,Poor)": (72, 250, 172, 312),
           "critic_IoU(Best,Good,Fair,Poor)": (190, 250, 290, 312)}
for name, box in panels4.items():
    res["fig4"][name] = {s: [round(a4 + b4 * y, 2) for _, y in pts] for s, pts in lines_of(box).items()}
res["calib"] = {"fig3": [a3, b3], "fig4": [a4, b4], "fig4_ticks": tick}

with open(os.path.join(HERE, "fig3_4_values.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
for g in ("fig3", "fig4"):
    for p, v in res[g].items():
        print(g, p)
        for s, vals in v.items():
            print("   ", s, vals)
