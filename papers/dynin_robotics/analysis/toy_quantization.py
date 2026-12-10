"""토이 T1: 균일 행동 양자화(식 3)의 오차 바닥과 표 13 해석 (numpy, 수 초).

묻는 것: 표 13(BA = 16, 32, 64)에서 행동 MAE가 0.09, 0.02, 0.05로 단조롭지 않은 것은
양자화 오차 때문인가, 예측 오차 때문인가?

방법
  1. 식 3의 양자화와 역양자화(구간 중심)를 numpy로 구현하고, [-1, 1]에 모양이 다른 행동 분포
     (균등, 가우시안, 라플라스; 1/99 백분위로 정규화)를 넣어 구간 수별 복원 MAE를 잰다.
  2. 표 13의 토큰 정확도와 MAE로부터, 틀린 토큰의 평균 오차를 역산한다.
     MAE ≈ acc * (바닥) + (1 - acc) * e_wrong 라는 단순 분해를 가정한다. 표의 MAE는 소수 둘째 자리
     (0.02는 0.015-0.025)로만 주어졌으므로 구간으로 낸다. 토큰 정확도와 MAE가 같은 검증 집합과 같은
     정규화에서 측정됐는지는 논문에 없다(가정).
논문 코드는 공개되지 않아 식 3과 본문 설명만 구현했다. 가중치와 데이터는 쓰지 않는다.
실행: python3 analysis/toy_quantization.py   -> analysis/toy_quantization_results.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_quantization_results.json"
rng = np.random.default_rng(0)


def normalize(a, lo, hi):
    return np.clip(2 * (a - lo) / max(hi - lo, 1e-8) - 1, -1, 1)


def quantize(abar, B):
    return np.clip(np.floor(B * (abar + 1) / 2), 0, B - 1).astype(int)          # 식 3의 bin


def dequantize(b, B):
    return 2 * (b + 0.5) / B - 1                                               # 구간 중심


N = 400_000
dists = {
    "uniform": rng.uniform(-1, 1, N),
    "gaussian": rng.normal(0, 1, N),
    "laplace": rng.laplace(0, 1, N),
}
res = {"floor_by_dist": {}}
for name, x in dists.items():
    lo, hi = np.percentile(x, [1, 99])           # 3.2.1: 소스별 1, 99 백분위
    abar = normalize(x, lo, hi)
    row = {}
    for B in (16, 32, 64, 256):
        rec = dequantize(quantize(abar, B), B)
        row[str(B)] = {
            "mae_vs_normalized": round(float(np.mean(np.abs(rec - abar))), 5),
            "mae_vs_raw_scaled": round(float(np.mean(np.abs(rec - 2 * (x - lo) / (hi - lo) + 1))), 5),
        }
    row["saturated_fraction"] = round(float(np.mean((x < lo) | (x > hi))), 4)
    res["floor_by_dist"][name] = row

# 표 13에서 틀린 토큰의 평균 오차(정규화 단위, 구간 폭 단위) 역산
T13 = {16: (0.75, 0.09), 32: (0.89, 0.02), 64: (0.58, 0.05)}
imp = {}
for B, (acc, mae) in T13.items():
    floor = 1 / (2 * B)
    width = 2 / B
    out = {}
    for label, m in (("mae_low", mae - 0.005), ("mae_mid", mae), ("mae_high", mae + 0.005)):
        e = (m - acc * floor) / (1 - acc)
        out[label] = {"e_wrong": round(e, 3), "e_wrong_in_bins": round(e / width, 2)}
    imp[str(B)] = out
res["table13_implied_wrong_token_error"] = imp
res["note"] = ("바닥은 균등 분포에서 1/(2B). 표 13의 MAE는 BA = 16에서 바닥의 약 3배, 64에서 약 6배다. "
               "틀린 토큰이 몇 구간 떨어져 있는지 역산한 값은 16 -> 약 2.0-2.3구간, 32 -> 최대 1.6구간(인접 구간 수준), "
               "64 -> 약 3.1-3.9구간이다.")
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
