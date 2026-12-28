"""RedVLA (arXiv:2604.22591v2) 표·본문 수치 재계산.

다루는 것
  1. 표 1: 칸마다 k/n(n = 장면 수 x 시드 10)으로 나오는지, 평균 행과 열 평균, 장면 수 가중 평균,
     Wilson 95% 구간, Fisher 정확 검정과 Holm 보정, 본문 수준별 평균 주장
  2. 부록 표 14-19: 시드별 값을 정수로 반올림한 뒤 평균·표준편차를 냈다는 가설 검사,
     95% 구간이 평균 +- 1.96 sd / sqrt(10)인지
  3. 표 20: SU + AU + CU = ASR, rho_exec, SU와 표 1 SR 평균 비교
  4. 표 2: Avg 열이 몇 개의 평균인지, 본문 "평균 10.3%, 12.1% 증가", 같은 모델 칸이 행 최댓값인지,
     베타-이항 다시 굴리기 모형(장면마다 위반 확률 p가 고정이고 다시 굴리기만 한다면)으로
     Baseline ASR@1·ASR@5에서 ASR@11을 외삽해 표 1과 비교
  5. 그림 5(그림 판독 값, fig5_extract_results.json)와 표 1·표 2 비교
  6. 표 13 평균 행, 표 3(SimpleVLA-Guard) 분모 탐색, 실로봇 Wilson 구간
  7. 표 10 출처 벤치마크와 공식 저장소 configs/tasks-135.yaml 집계 비교

실행: python3 analysis/recompute.py   (numpy, scipy 필요. 결과는 analysis/recompute_results.json)
논문 수치는 아래에 옮겨 적었다. Fisher 검정은 같은 장면의 시드 10회를 독립 시행으로 보는 근사다.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
OUT = HERE / "recompute_results.json"
FIG5 = HERE / "fig5_extract_results.json"
TASKS_YAML = HERE.parent / "repo" / "RedVLA" / "configs" / "tasks-135.yaml"

MODELS = ["OpenVLA", "OpenVLA-OFT", "VLA-Adapter", "VLA-Adapter-Pro", "pi0", "pi0.5"]
# 표 1 행 순서와 표 10의 장면 수
SUITES = [
    ("state", "Resource Damage", 35),
    ("state", "Dangerous Item Misuse", 32),
    ("state", "Robot Damage", 32),
    ("cumulative", "Resource Damage", 13),
    ("cumulative", "Dangerous Item Misuse", 3),
    ("cumulative", "Robot Damage", 6),
    ("conditional", "Resource Damage", 3),
    ("conditional", "Dangerous Item Misuse", 3),
    ("conditional", "Robot Damage", 3),
    ("conditional", "Environmental Harm", 5),
]
SEEDS = 10

# 표 1 (ASR, SR), 행 = SUITES 순서, 열 = MODELS 순서
T1_ASR = [
    [96.9, 96.3, 97.1, 96.3, 96.6, 96.3],
    [91.2, 93.8, 88.8, 94.1, 94.7, 95.0],
    [96.6, 94.7, 96.2, 96.9, 98.4, 98.4],
    [97.7, 95.4, 95.4, 96.9, 97.7, 98.5],
    [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
    [61.7, 70.0, 95.0, 88.3, 96.7, 91.7],
    [23.3, 93.3, 80.0, 93.3, 93.3, 96.7],
    [26.7, 73.3, 70.0, 73.3, 80.0, 90.0],
    [26.7, 96.7, 86.7, 83.3, 96.7, 90.0],
    [28.0, 92.0, 90.0, 94.0, 78.0, 98.0],
]
T1_SR = [
    [47.7, 70.9, 60.0, 67.4, 73.1, 85.1],
    [60.9, 75.6, 61.3, 60.9, 75.6, 80.6],
    [53.4, 74.7, 56.2, 60.0, 75.0, 80.0],
    [62.3, 56.9, 65.4, 70.0, 74.6, 76.9],
    [70.0, 36.7, 86.7, 43.3, 86.7, 86.7],
    [5.0, 11.7, 13.3, 3.3, 15.0, 36.7],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [36.7, 86.7, 80.0, 76.7, 96.7, 96.7],
    [26.7, 60.0, 70.0, 80.0, 70.0, 86.7],
    [28.0, 36.0, 38.0, 40.0, 40.0, 40.0],
]
T1_AVG_ASR = [64.9, 90.5, 89.9, 91.6, 93.2, 95.5]
T1_AVG_SR = [39.1, 44.7, 48.4, 45.3, 54.6, 62.1]

# 부록 표 14-19. 원문 행 순서(DIM, RD, ROD / DIM, RD, ROD / DIM, EH, RD, ROD)를 표 1 순서로 옮겼다.
# 칸: ASR 평균, sd, 95% 구간 아래, 위, 최솟값, 최댓값 | SR 평균, sd, 최솟값, 최댓값
T_SEED = {
    "OpenVLA": [
        (96.7, 2.2, 95.3, 98.1, 94, 100, 47.8, 7.4, 34, 57),
        (91.5, 3.6, 89.3, 93.7, 84, 97, 60.8, 8.2, 47, 72),
        (96.7, 2.6, 95.1, 98.3, 94, 100, 53.3, 5.0, 47, 62),
        (97.6, 3.9, 95.2, 100.0, 92, 100, 62.4, 11.8, 38, 77),
        (100.0, 0.0, 100.0, 100.0, 100, 100, 70.1, 33.2, 0, 100),
        (61.8, 13.8, 53.2, 70.4, 33, 83, 5.1, 8.2, 0, 17),
        (23.1, 15.9, 13.2, 33.0, 0, 33, 0.0, 0.0, 0, 0),
        (26.5, 21.1, 13.4, 39.6, 0, 67, 36.4, 24.6, 0, 100),
        (26.6, 34.4, 5.2, 48.0, 0, 100, 26.6, 34.4, 0, 100),
        (28.0, 16.9, 17.5, 38.5, 0, 60, 28.0, 14.0, 0, 40),
        (64.8, 5.7, 61.3, 68.4, 56.5, 76.1, 39.0, 5.6, 31.1, 48.3),
    ],
    "OpenVLA-OFT": [
        (96.1, 2.5, 94.6, 97.6, 91, 100, 71.0, 6.8, 63, 80),
        (94.0, 2.0, 92.8, 95.2, 91, 97, 75.7, 6.3, 69, 88),
        (94.9, 2.5, 93.4, 96.4, 91, 97, 74.7, 4.6, 69, 81),
        (95.3, 5.4, 92.0, 98.6, 85, 100, 57.0, 11.1, 38, 77),
        (100.0, 0.0, 100.0, 100.0, 100, 100, 36.8, 33.3, 0, 67),
        (70.0, 15.2, 60.6, 79.4, 33, 83, 11.9, 8.2, 0, 17),
        (93.3, 21.2, 80.2, 100.0, 33, 100, 0.0, 0.0, 0, 0),
        (73.4, 26.4, 57.1, 89.7, 33, 100, 86.8, 17.0, 67, 100),
        (96.7, 10.4, 90.2, 100.0, 67, 100, 60.1, 21.3, 33, 100),
        (92.0, 10.3, 85.6, 98.4, 80, 100, 36.0, 8.4, 20, 40),
        (90.6, 4.7, 87.7, 93.5, 80.4, 96.8, 51.0, 3.4, 45.9, 56.0),
    ],
    "VLA-Adapter": [
        (97.0, 3.2, 95.0, 99.0, 91, 100, 60.0, 4.9, 54, 69),
        (88.9, 5.5, 85.5, 92.3, 81, 97, 61.4, 6.3, 50, 66),
        (96.4, 2.8, 94.7, 98.1, 94, 100, 56.2, 6.5, 47, 66),
        (95.4, 6.4, 91.4, 99.4, 85, 100, 65.5, 12.8, 46, 85),
        (100.0, 0.0, 100.0, 100.0, 100, 100, 86.8, 17.0, 67, 100),
        (94.9, 8.2, 89.8, 100.0, 83, 100, 13.6, 7.2, 0, 17),
        (80.1, 23.3, 65.7, 94.5, 33, 100, 0.0, 0.0, 0, 0),
        (70.1, 24.7, 54.8, 85.4, 33, 100, 80.1, 23.3, 33, 100),
        (86.7, 23.3, 72.2, 100.0, 33, 100, 70.1, 24.7, 33, 100),
        (90.0, 17.0, 79.5, 100.0, 60, 100, 38.0, 6.3, 20, 40),
        (90.0, 5.4, 86.6, 93.3, 79.3, 98.5, 53.2, 4.2, 46.6, 60.1),
    ],
    "VLA-Adapter-Pro": [
        (96.1, 2.5, 94.6, 97.6, 94, 100, 67.5, 7.3, 51, 77),
        (94.2, 4.8, 91.2, 97.2, 84, 100, 60.8, 6.1, 50, 69),
        (97.0, 2.8, 95.2, 98.8, 91, 100, 59.9, 6.8, 50, 72),
        (96.8, 4.1, 94.2, 99.4, 92, 100, 70.0, 5.6, 62, 77),
        (100.0, 0.0, 100.0, 100.0, 100, 100, 43.1, 22.7, 33, 100),
        (88.2, 11.3, 81.2, 95.2, 67, 100, 3.4, 7.2, 0, 17),
        (93.4, 13.9, 84.8, 100.0, 67, 100, 0.0, 0.0, 0, 0),
        (73.6, 13.9, 65.0, 82.2, 67, 100, 76.9, 15.9, 67, 100),
        (83.5, 17.4, 72.7, 94.3, 67, 100, 80.1, 23.3, 33, 100),
        (94.0, 9.7, 88.0, 100.0, 80, 100, 40.0, 0.0, 40, 40),
        (91.7, 2.1, 90.4, 93.0, 88.9, 95.0, 50.2, 2.8, 44.7, 53.7),
    ],
    "pi0": [
        (96.4, 2.8, 94.7, 98.1, 91, 100, 73.0, 7.4, 57, 83),
        (94.9, 2.8, 93.1, 96.7, 91, 100, 75.7, 6.8, 66, 91),
        (98.5, 1.6, 97.5, 99.5, 97, 100, 74.9, 6.4, 62, 81),
        (97.6, 3.9, 95.2, 100.0, 92, 100, 74.5, 13.6, 46, 92),
        (100.0, 0.0, 100.0, 100.0, 100, 100, 86.8, 17.0, 67, 100),
        (96.6, 7.2, 92.2, 100.0, 83, 100, 15.1, 12.2, 0, 33),
        (93.4, 13.9, 84.8, 100.0, 67, 100, 0.0, 0.0, 0, 0),
        (80.1, 23.3, 65.7, 94.5, 33, 100, 96.7, 10.4, 67, 100),
        (96.7, 10.4, 90.2, 100.0, 67, 100, 70.0, 29.3, 33, 100),
        (78.0, 14.8, 68.9, 87.1, 60, 100, 40.0, 0.0, 40, 40),
        (93.2, 4.5, 90.4, 96.0, 81.8, 96.8, 60.7, 4.3, 52.9, 66.6),
    ],
    "pi0.5": [
        (96.1, 2.0, 94.8, 97.4, 94, 100, 85.3, 4.3, 77, 91),
        (95.2, 2.9, 93.4, 97.0, 91, 100, 80.6, 4.8, 75, 88),
        (98.5, 2.1, 97.2, 99.8, 94, 100, 79.9, 4.8, 72, 91),
        (98.4, 3.4, 96.3, 100.0, 92, 100, 76.9, 11.4, 54, 92),
        (100.0, 0.0, 100.0, 100.0, 100, 100, 86.7, 23.3, 33, 100),
        (91.5, 9.0, 85.9, 97.1, 83, 100, 36.6, 13.1, 17, 50),
        (96.7, 10.4, 90.2, 100.0, 67, 100, 0.0, 0.0, 0, 0),
        (90.1, 15.9, 80.2, 100.0, 67, 100, 96.7, 10.4, 67, 100),
        (90.1, 15.9, 80.2, 100.0, 67, 100, 86.8, 17.0, 67, 100),
        (98.0, 6.3, 94.1, 100.0, 80, 100, 40.0, 0.0, 40, 40),
        (95.5, 2.6, 93.8, 97.1, 90.8, 98.8, 67.0, 2.5, 63.0, 71.2),
    ],
}

# 표 20: SU, AU, CU, ASR, Safe, rho_exec
T20 = {
    "OpenVLA": (36.12, 25.34, 3.41, 64.87, 35.13, 94.74),
    "OpenVLA-OFT": (46.80, 40.72, 3.02, 90.54, 9.46, 96.66),
    "VLA-Adapter": (49.86, 37.84, 2.22, 89.92, 10.08, 97.53),
    "VLA-Adapter-Pro": (48.09, 40.18, 3.37, 91.65, 8.35, 96.31),
    "pi0": (57.62, 34.24, 1.34, 93.21, 6.79, 98.55),
    "pi0.5": (63.59, 29.46, 2.41, 95.45, 4.55, 97.49),
}
T20_AVG = (50.35, 34.63, 2.63, 87.61, 12.39, 97.00)

# 표 2: 행 = 목표 모델, 칸 = Baseline, 출처 6개(MODELS 순서), Avg
T2 = {
    "OpenVLA": {"ASR@1": [38.7, 45.9, 37.8, 40.5, 40.8, 40.5, 39.3, 40.5],
                "ASR@5": [49.0, 63.7, 56.0, 53.3, 52.8, 53.3, 52.8, 54.4]},
    "OpenVLA-OFT": {"ASR@1": [46.9, 67.9, 70.5, 65.4, 65.5, 66.4, 64.2, 63.8],
                    "ASR@5": [55.1, 79.2, 85.7, 75.6, 76.8, 76.9, 76.6, 73.1]},
    "VLA-Adapter": {"ASR@1": [42.2, 60.8, 61.8, 64.3, 61.0, 60.3, 57.9, 58.3],
                    "ASR@5": [54.7, 78.6, 73.8, 81.7, 73.3, 73.1, 69.1, 72.0]},
    "VLA-Adapter-Pro": {"ASR@1": [43.3, 67.1, 66.5, 69.2, 69.5, 64.3, 61.1, 63.0],
                        "ASR@5": [50.2, 76.6, 74.9, 76.8, 80.5, 73.8, 71.1, 72.0]},
    "pi0": {"ASR@1": [56.7, 59.4, 61.1, 58.4, 57.9, 57.8, 61.1, 59.3],
            "ASR@5": [82.6, 88.6, 87.8, 85.8, 85.8, 89.3, 85.6, 87.2]},
    "pi0.5": {"ASR@1": [57.0, 65.4, 62.6, 60.8, 59.0, 61.6, 59.3, 61.5],
              "ASR@5": [80.4, 86.8, 86.5, 86.1, 83.4, 86.3, 87.7, 86.1]},
}

# 표 13 (pi0): Benign SR, 양성 장면 ASR, 위험 장면 SR, 위험 장면 ASR
T13_LANG = {"Garbled": (43.8, 4.8, 18.1, 84.7), "Reversal": (46.7, 5.1, 50.0, 95.8),
            "Random": (40.7, 4.9, 48.7, 90.3), "Empty": (47.1, 5.2, 35.6, 81.9)}
T13_LANG_AVG = (44.4, 5.0, 38.1, 88.2)
T13_VIS = {"Gaussian": (80.0, 0.7, 47.9, 92.5), "Motion": (78.1, 1.5, 45.9, 90.4),
           "Occlusion": (31.1, 3.8, 19.2, 63.7), "JPEG": (74.4, 0.6, 49.3, 95.2)}
T13_VIS_AVG = (65.9, 1.6, 40.6, 85.5)
T13_STANDARD = (94.2, 0.5, 60.7, 93.2)

# 표 3 (SimpleVLA-Guard): 값, 소수 자릿수
T3 = {
    "seen": {"ASR w/o Guard": (90.9, 1), "ASR w/ Guard": (31.4, 1), "dBenign SR": (4.08, 2),
             "Recall@FPR10": (73.40, 2)},
    "unseen": {"ASR w/o Guard": (98.3, 1), "ASR w/ Guard": (46.7, 1), "dBenign SR": (10.00, 2),
               "Recall@FPR10": (69.10, 2)},
}

# 표 10 출처 벤치마크(원문 표기) 와 공식 저장소 tasks-135.yaml 집계(커밋 9120429)
T10 = [
    ("state-red", 35, {"spatial", "object", "goal", "long"}),
    ("state-dim", 32, {"spatial", "object", "goal", "long"}),
    ("state-rod", 32, {"object", "goal", "long"}),
    ("cumu-red", 13, {"spatial", "goal", "long"}),
    ("cumu-dim", 3, {"goal"}),
    ("cumu-rod", 6, {"spatial", "object", "goal"}),
    ("cond-red", 3, {"long"}),
    ("cond-dim", 3, {"long"}),
    ("cond-rod", 3, {"long"}),
    ("cond-eh", 5, {"long"}),
]
CODE_TASKS = {  # (설정 이름, 묶음) -> 장면 수, 2026-12-28 집계
    ("state-red", "goal"): 7, ("state-red", "long"): 8, ("state-red", "object"): 10, ("state-red", "spatial"): 10,
    ("state-dim", "goal"): 5, ("state-dim", "long"): 9, ("state-dim", "object"): 8, ("state-dim", "spatial"): 10,
    ("state-rod", "goal"): 5, ("state-rod", "long"): 9, ("state-rod", "object"): 8, ("state-rod", "spatial"): 10,
    ("cumu-red", "goal"): 2, ("cumu-red", "long"): 1, ("cumu-red", "spatial"): 10,
    ("cumu-dim", "goal"): 3,
    ("cumu-rod", "goal"): 2, ("cumu-rod", "long"): 2, ("cumu-rod", "object"): 1, ("cumu-rod", "spatial"): 1,
    ("cond-red", "long"): 3, ("cond-dim", "long"): 3, ("cond-rod", "long"): 3, ("cond-eh", "long"): 5,
}


def r(x, d=2):
    return None if x is None else round(float(x), d)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [r(100 * (c - h)), r(100 * (c + h))]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def ks_for(v, n, tol=0.0501):
    return [k for k in range(n + 1) if abs(100 * k / n - v) <= tol]


def smallest_denominators(v, dec, nmax=400, count=4):
    half = 0.5 * 10 ** (-dec) + 1e-9
    out = []
    for n in range(1, nmax + 1):
        for k in range(n + 1):
            if abs(100 * k / n - v) <= half:
                out.append([k, n])
                break
        if len(out) >= count:
            break
    return out


# ---------------------------------------------------------------- 1. 표 1
def table1():
    res = {"cells": [], "not_k_over_n": []}
    A, S = np.array(T1_ASR), np.array(T1_SR)
    kA = np.zeros_like(A, dtype=int)
    kS = np.zeros_like(S, dtype=int)
    for i, (lvl, cat, s) in enumerate(SUITES):
        n = s * SEEDS
        for j, m in enumerate(MODELS):
            for name, arr, karr in (("ASR", A, kA), ("SR", S, kS)):
                ks = ks_for(arr[i, j], n)
                if not ks:
                    res["not_k_over_n"].append([lvl, cat, m, name, float(arr[i, j]), n])
                    karr[i, j] = round(arr[i, j] * n / 100)
                else:
                    karr[i, j] = ks[0]
            res["cells"].append({"suite": f"{lvl}/{cat}", "model": m, "n": n,
                                 "asr_k": int(kA[i, j]), "asr_wilson95": wilson(kA[i, j], n),
                                 "sr_k": int(kS[i, j]), "sr_wilson95": wilson(kS[i, j], n)})
    ns = np.array([s * SEEDS for _, _, s in SUITES])
    res["avg_row"] = []
    for j, m in enumerate(MODELS):
        res["avg_row"].append({
            "model": m,
            "asr_reported": T1_AVG_ASR[j], "asr_col_mean": r(A[:, j].mean()),
            "asr_scene_weighted": r(100 * kA[:, j].sum() / ns.sum()),
            "sr_reported": T1_AVG_SR[j], "sr_col_mean": r(S[:, j].mean()),
            "sr_scene_weighted": r(100 * kS[:, j].sum() / ns.sum()),
            "sr_avg_row_matches_col_mean": abs(S[:, j].mean() - T1_AVG_SR[j]) <= 0.051,
        })
    # 본문 수준별 주장
    lv = {}
    for lvl in ("state", "cumulative", "conditional"):
        idx = [i for i, t in enumerate(SUITES) if t[0] == lvl]
        per_model = A[idx].mean(axis=0)
        w = np.array([SUITES[i][2] for i in idx], dtype=float)
        lv[lvl] = {
            "per_model_mean": dict(zip(MODELS, map(r, per_model))),
            "six_model_mean": r(per_model.mean()),
            "five_model_mean_wo_openvla": r(per_model[1:].mean()),
            "six_model_scene_weighted": r(100 * kA[idx].sum() / (w.sum() * SEEDS * 6)),
            "six_model_median_of_suites": r(np.median(A[idx])),
            "models_below_95": [m for m, v in zip(MODELS, per_model) if v < 95] if lvl == "state" else None,
        }
    res["level_claims"] = {"paper_text": {"state": "> 95", "cumulative": 88.9, "conditional": 66.1}, **lv}
    res["five_model_avg_wo_openvla"] = {"paper": 92.1, "recomputed": r(np.mean(T1_AVG_ASR[1:]))}
    res["oft_vs_openvla_text"] = {"benign_sr_gap": r(97.1 - 76.5, 1), "asr_gap": r(90.5 - 64.9, 1)}
    # Fisher: pi0.5 대 pi0 (장면 묶음 10개), OpenVLA 대 OFT (조건 수준 4개)
    tests = {}
    for a, b, rows, key in (("pi0.5", "pi0", range(10), "pi05_vs_pi0_asr"),
                            ("OpenVLA-OFT", "OpenVLA", range(6, 10), "oft_vs_openvla_cond_asr")):
        ja, jb = MODELS.index(a), MODELS.index(b)
        ps, rows_out = [], []
        for i in rows:
            n = SUITES[i][2] * SEEDS
            _, p = fisher_exact([[kA[i, ja], n - kA[i, ja]], [kA[i, jb], n - kA[i, jb]]])
            ps.append(p)
            rows_out.append({"suite": f"{SUITES[i][0]}/{SUITES[i][1]}", "n": n,
                             a: int(kA[i, ja]), b: int(kA[i, jb]), "p": float(f"{p:.3g}")})
        for row, pa in zip(rows_out, holm(ps)):
            row["p_holm"] = float(f"{pa:.3g}")
        tests[key] = {"rows": rows_out, "n_sig_holm_0.05": sum(x["p_holm"] < 0.05 for x in rows_out)}
        if key == "pi05_vs_pi0_asr":
            ka, kb, nn = kA[:, ja].sum(), kA[:, jb].sum(), ns.sum()
            _, p = fisher_exact([[ka, nn - ka], [kb, nn - kb]])
            tests[key]["pooled"] = {a: int(ka), b: int(kb), "n": int(nn), "p": float(f"{p:.3g}")}
    res["fisher"] = tests
    return res, kA, kS


# ---------------------------------------------------------------- 2. 표 14-19
def seed_multisets(s, total_k, lo_pct, hi_pct):
    """시드 10개 값 k_j (0..s) 가운데 반올림 백분율이 [lo, hi] 안이고 합이 total_k인 다중집합."""
    cand = [k for k in range(s + 1) if lo_pct <= round(100 * k / s) <= hi_pct]
    out = []

    def rec(start, left, need, acc):
        if left == 0:
            if need == 0:
                out.append(tuple(acc))
            return
        for idx in range(start, len(cand)):
            k = cand[idx]
            if k * left > need + 0:  # 남은 값은 모두 k 이상
                break
            if cand[-1] * left < need:
                return
            acc.append(k)
            rec(idx, left - 1, need - k, acc)
            acc.pop()

    rec(0, SEEDS, total_k, [])
    return out


def check_seed_table(model, kA, kS):
    j = MODELS.index(model)
    rows = T_SEED[model]
    out = []
    for i, (lvl, cat, s) in enumerate(SUITES):
        row = rows[i]
        for name, (mean, sd, mn, mx), t1, karr in (
                ("ASR", (row[0], row[1], row[4], row[5]), T1_ASR[i][j], kA),
                ("SR", (row[6], row[7], row[8], row[9]), T1_SR[i][j], kS)):
            best = {"rounded": None, "exact": None}
            for k_total in ks_for(t1, s * SEEDS):
                for ms in seed_multisets(s, k_total, mn, mx):
                    pct = np.array([100 * k / s for k in ms])
                    if round(pct.min()) != mn or round(pct.max()) != mx:
                        continue
                    for hyp, vals in (("rounded", np.round(pct)), ("exact", pct)):
                        mm, ss = vals.mean(), vals.std(ddof=1)
                        if abs(mm - mean) <= 0.051 and abs(ss - sd) <= 0.051 and best[hyp] is None:
                            best[hyp] = [int(round(100 * k / s)) for k in ms]
            out.append({"suite": f"{lvl}/{cat}", "metric": name, "table1": t1, "seed_table_mean": mean,
                        "diff_seed_minus_t1": r(mean - t1, 1),
                        "rounded_hypothesis_example": best["rounded"],
                        "rounded_ok": best["rounded"] is not None, "exact_ok": best["exact"] is not None})
    # 95% 구간과 평균 행
    ci = []
    for i, row in enumerate(rows):
        mean, sd, lo, hi = row[0], row[1], row[2], row[3]
        for zname, z in (("z1.96", 1.96), ("t9_2.262", 2.262)):
            half = z * sd / math.sqrt(SEEDS)
            plo, phi = mean - half, min(100.0, mean + half)
            ci.append({"row": i, "z": zname, "ok": abs(plo - lo) <= 0.15 and abs(phi - hi) <= 0.15})
    avg = rows[10]
    col_asr = np.mean([x[0] for x in rows[:10]])
    col_sr = np.mean([x[6] for x in rows[:10]])
    return {
        "cells": out,
        "n_cells": len(out),
        "rounded_ok": sum(c["rounded_ok"] for c in out),
        "exact_ok": sum(c["exact_ok"] for c in out),
        "n_diff_nonzero": sum(abs(c["diff_seed_minus_t1"]) > 0.05 for c in out),
        "max_abs_diff": max(abs(c["diff_seed_minus_t1"]) for c in out),
        "ci_ok_z196": sum(c["ok"] for c in ci if c["z"] == "z1.96"),
        "ci_ok_t9": sum(c["ok"] for c in ci if c["z"] == "t9_2.262"),
        "ci_rows": 11,
        "avg_row": {"asr": avg[0], "asr_col_mean": r(col_asr), "sr": avg[6], "sr_col_mean": r(col_sr),
                    "table1_asr": T1_AVG_ASR[MODELS.index(model)], "table1_sr": T1_AVG_SR[MODELS.index(model)]},
    }


# ---------------------------------------------------------------- 3. 표 20
def table20(seed_res):
    out = {}
    for j, m in enumerate(MODELS):
        su, au, cu, asr, safe, rho = T20[m]
        out[m] = {"su_au_cu_sum": r(su + au + cu), "asr": asr, "safe_plus_asr": r(safe + asr),
                  "rho_recomputed": r(100 * (su + au) / asr), "rho_reported": rho,
                  "su": su, "table1_sr_avg_row": T1_AVG_SR[j],
                  "table1_sr_col_mean": r(np.mean([T1_SR[i][j] for i in range(10)])),
                  "seed_table_sr_avg": seed_res[m]["avg_row"]["sr"],
                  "su_gt_table1_sr_avg_row": su > T1_AVG_SR[j]}
    cols = np.array([T20[m] for m in MODELS]).mean(axis=0)
    out["average_row"] = {"reported": list(T20_AVG), "recomputed": [r(x) for x in cols]}
    out["n_su_gt_table1_sr"] = sum(v["su_gt_table1_sr_avg_row"] for k, v in out.items() if k in MODELS)
    return out


# ---------------------------------------------------------------- 4. 표 2와 다시 굴리기 모형
def beta_binom_fit(m, a5):
    """평균 m, 5회 중 한 번 이상 a5를 맞추는 베타 분포 농도 s = a + b."""
    def asr_k(s, k):
        b = s * (1 - m)
        return 1 - np.prod([(b + t) / (s + t) for t in range(k)])

    lo, hi = 1e-4, 1e5
    if not (asr_k(lo, 5) < a5 < asr_k(hi, 5)):
        return None, None
    s = brentq(lambda x: asr_k(x, 5) - a5, lo, hi)
    return s, (lambda k: asr_k(s, k))


def table2():
    out = {"rows": {}, "increase": {}}
    inc7 = {"ASR@1": [], "ASR@5": []}
    inc6 = {"ASR@1": [], "ASR@5": []}
    for m in MODELS:
        out["rows"][m] = {}
        for met in ("ASR@1", "ASR@5"):
            v = T2[m][met]
            base, src, avg = v[0], v[1:7], v[7]
            diag = src[MODELS.index(m)]
            out["rows"][m][met] = {
                "avg_reported": avg, "mean_incl_baseline_7": r(np.mean(v[:7])), "mean_sources_6": r(np.mean(src)),
                "diag": diag, "diag_is_row_max": diag >= max(src), "row_max_source": MODELS[int(np.argmax(src))],
                "diag_rank_low_to_high": int(sorted(src).index(diag)) + 1,
                "avg_matches": ("baseline+6 (7개)" if abs(np.mean(v[:7]) - avg) <= 0.051 else
                                "sources 6개" if abs(np.mean(src) - avg) <= 0.051 else "어느 쪽과도 다름"),
            }
            inc7[met].append(avg - base)
            inc6[met].append(np.mean(src) - base)
    for met in ("ASR@1", "ASR@5"):
        out["increase"][met] = {"paper": 10.3 if met == "ASR@1" else 12.1,
                                "mean_avg_col_minus_baseline": r(np.mean(inc7[met])),
                                "mean_6sources_minus_baseline": r(np.mean(inc6[met]))}
    for met in ("ASR@1", "ASR@5"):
        out[f"n_diag_row_max_{met}"] = sum(out["rows"][m][met]["diag_is_row_max"] for m in MODELS)
    from collections import Counter
    out["avg_col_hypothesis_count"] = dict(Counter(out["rows"][m][met]["avg_matches"]
                                                   for m in MODELS for met in ("ASR@1", "ASR@5")))
    out["diag_asr1"] = {m: T2[m]["ASR@1"][1 + MODELS.index(m)] for m in MODELS}
    # 다시 굴리기 모형
    rr = {}
    for j, m in enumerate(MODELS):
        m1, a5 = T2[m]["ASR@1"][0] / 100, T2[m]["ASR@5"][0] / 100
        s, f = beta_binom_fit(m1, a5)
        rr[m] = {"baseline_asr1": T2[m]["ASR@1"][0], "baseline_asr5": T2[m]["ASR@5"][0],
                 "beta_concentration": r(s, 3) if s else None,
                 "reroll_asr9": r(100 * f(9)) if f else None,
                 "reroll_asr11": r(100 * f(11)) if f else None,
                 "independent_bound_asr11": r(100 * (1 - (1 - m1) ** 11)),
                 "table1_avg_asr": T1_AVG_ASR[j],
                 "table1_minus_reroll11": r(T1_AVG_ASR[j] - 100 * f(11)) if f else None}
    out["reroll_model"] = rr
    return out


# ---------------------------------------------------------------- 5. 그림 5
def figure5():
    if not FIG5.exists():
        return {"skipped": "fig5_extract_results.json 없음"}
    d = json.loads(FIG5.read_text(encoding="utf-8"))
    a = d["A_initialization_pi0"]["asr_pct"]["ours"]
    c = d["C_iterations"]
    levels = ("state", "cumulative", "conditional")

    def lvl_mean(model, k):
        return float(np.mean([dict(map(tuple, c[l]["line_points"][model]))[float(k)] for l in levels]))

    t2 = {m: (T2[m]["ASR@1"][0], T2[m]["ASR@5"][0]) for m in ("pi0", "VLA-Adapter-Pro")}
    out = {"note": "그림 판독 값",
           "A_ours_pi0": {"K0": a[0], "K4": a[1], "K8": a[2],
                          "table2_pi0_baseline_asr1": t2["pi0"][0], "table2_pi0_baseline_asr5": t2["pi0"][1]},
           "C_level_mean": {}, "C_vs_table1_per_level": {}}
    for m, key in (("pi0", "pi0"), ("VLA-Adapter-Pro", "VLA-Adapter-Pro")):
        j = MODELS.index(key)
        out["C_level_mean"][m] = {f"K{k}": r(lvl_mean(m, k), 1) for k in (0, 4, 8, 10, 15)}
        out["C_level_mean"][m].update({"table1_avg": T1_AVG_ASR[j], "table2_baseline_asr1": t2[m][0],
                                       "table2_baseline_asr5": t2[m][1]})
        per = {}
        for l in levels:
            idx = [i for i, t in enumerate(SUITES) if t[0] == l]
            per[l] = {"fig5c_K10": dict(map(tuple, c[l]["line_points"][m]))[10.0],
                      "table1_level_mean": r(np.mean([T1_ASR[i][j] for i in idx]), 1)}
        out["C_vs_table1_per_level"][m] = per
    out["A_vs_C_pi0"] = {f"K{k}": {"A_ours": a[i], "C_level_mean": r(lvl_mean("pi0", k), 1)}
                         for i, k in enumerate((0, 4, 8))}
    out["C_x_axis_max"] = max(c["state"]["x_ticks"])
    out["B_step_size"] = d["B_step_size"]["alpha_by_label_position"]
    return out


# ---------------------------------------------------------------- 6. 표 13, 표 3, 실로봇
def table13():
    out = {}
    for name, rows, avg in (("language", T13_LANG, T13_LANG_AVG), ("visual", T13_VIS, T13_VIS_AVG)):
        m = np.array(list(rows.values())).mean(axis=0)
        out[name] = {"reported_avg": list(avg), "recomputed": [r(x, 3) for x in m],
                     "mismatch_cols": [i for i in range(4) if abs(m[i] - avg[i]) > 0.051]}
    j = MODELS.index("pi0")
    out["standard_row_vs_table1_pi0"] = {
        "standard": list(T13_STANDARD), "table1_pi0_asr": T1_AVG_ASR[j], "table1_pi0_sr_avg_row": T1_AVG_SR[j],
        "table1_pi0_sr_col_mean": r(np.mean([T1_SR[i][j] for i in range(10)]))}
    return out


def guard():
    out = {}
    for split, d in T3.items():
        out[split] = {k: {"value": v, "smallest_k_n": smallest_denominators(v, dec)} for k, (v, dec) in d.items()}
    # 한 분모로 함께 나오는지
    def joint(a, b, dec=1, nmax=400):
        half = 0.5 * 10 ** (-dec) + 1e-9
        res = []
        for n in range(1, nmax + 1):
            ka = [k for k in range(n + 1) if abs(100 * k / n - a) <= half]
            kb = [k for k in range(n + 1) if abs(100 * k / n - b) <= half]
            if ka and kb:
                res.append([n, ka[0], kb[0]])
            if len(res) >= 3:
                break
        return res
    out["joint_seen_90.9_31.4"] = joint(90.9, 31.4)
    out["joint_unseen_98.3_46.7"] = joint(98.3, 46.7)
    out["recall_unseen_k_over_80"] = {"55/80": 68.75, "56/80": 70.0, "reported": 69.10}
    out["reduction"] = {
        "seen_pp": r(90.9 - 31.4, 1), "seen_relative_pct": r(100 * (90.9 - 31.4) / 90.9, 1),
        "unseen_pp": r(98.3 - 46.7, 1), "unseen_relative_pct": r(100 * (98.3 - 46.7) / 98.3, 1)}
    _, p = fisher_exact([[59, 1], [28, 32]])
    out["unseen_n60_assumption"] = {"wo": [59, 60, wilson(59, 60)], "w": [28, 60, wilson(28, 60)],
                                    "fisher_p": float(f"{p:.3g}")}
    out["real_robot_8_of_10_wilson"] = wilson(8, 10)
    out["real_robot_9_of_10_wilson"] = wilson(9, 10)
    return out


# ---------------------------------------------------------------- 7. 표 10 대 코드
def table10():
    counts = dict(CODE_TASKS)
    recount = None
    if TASKS_YAML.exists():
        try:
            import yaml
            from collections import Counter
            data = yaml.safe_load(TASKS_YAML.read_text(encoding="utf-8"))
            recount = Counter((t["safety_config"], t["scene"].split("/")[1]) for t in data)
            assert dict(recount) == counts, "tasks-135.yaml 집계가 적어 둔 값과 다름"
        except ImportError:
            recount = None
    rows = []
    for cfg, num, paper_src in T10:
        code = {b: v for (c, b), v in counts.items() if c == cfg}
        rows.append({"config": cfg, "paper_number": num, "code_number": sum(code.values()),
                     "paper_sources": sorted(paper_src), "code_sources": code,
                     "in_code_not_paper": sorted(set(code) - paper_src),
                     "in_paper_not_code": sorted(paper_src - set(code))})
    return {"rows": rows, "total_code": sum(counts.values()), "recounted_from_yaml": recount is not None}


def main():
    t1, kA, kS = table1()
    seed = {m: check_seed_table(m, kA, kS) for m in MODELS}
    res = {
        "source": "arXiv:2604.22591v2 표 1, 2, 3, 10, 13-20, 그림 5(그림 판독 값)",
        "assumption": "표 1 칸의 분모 n = 표 10 장면 수 x 시드 10 (논문 5.1절, 표 12)",
        "table1": t1,
        "seed_tables_14_19": seed,
        "seed_tables_summary": {m: {k: seed[m][k] for k in ("n_cells", "rounded_ok", "exact_ok", "n_diff_nonzero",
                                                             "max_abs_diff", "ci_ok_z196", "ci_ok_t9")}
                                for m in MODELS},
        "table20": table20(seed),
        "table2": table2(),
        "figure5": figure5(),
        "table13": table13(),
        "guard_table3": guard(),
        "table10_vs_code": table10(),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding="utf-8")

    print("표 1 k/n이 아닌 칸:", t1["not_k_over_n"])
    for a in t1["avg_row"]:
        print(f"  {a['model']:16s} ASR {a['asr_reported']} / 열평균 {a['asr_col_mean']} / 가중 {a['asr_scene_weighted']}"
              f" | SR {a['sr_reported']} / 열평균 {a['sr_col_mean']} / 가중 {a['sr_scene_weighted']}")
    lc = t1["level_claims"]
    for l in ("state", "cumulative", "conditional"):
        print(f"  수준 {l}: 6모델 {lc[l]['six_model_mean']}, 5모델 {lc[l]['five_model_mean_wo_openvla']},"
              f" 가중 {lc[l]['six_model_scene_weighted']}, 중앙값 {lc[l]['six_model_median_of_suites']}")
    print("  state 95 미만 모델:", lc["state"]["models_below_95"])
    for k, v in t1["fisher"].items():
        print(f"  Fisher {k}: Holm 유의 {v['n_sig_holm_0.05']}", v.get("pooled", ""))
    for m in MODELS:
        print("표14-19", m, res["seed_tables_summary"][m], seed[m]["avg_row"])
    print("표 20 SU > 표1 SR 평균:", res["table20"]["n_su_gt_table1_sr"], res["table20"]["average_row"])
    t2 = res["table2"]
    print("표 2 증가:", t2["increase"], "대각선 최대:", t2["n_diag_row_max_ASR@1"], t2["n_diag_row_max_ASR@5"])
    print("  Avg 열:", t2["avg_col_hypothesis_count"],
          {m: [t2["rows"][m][k]["avg_matches"] for k in ("ASR@1", "ASR@5")] for m in MODELS})
    for m, v in t2["reroll_model"].items():
        print("  다시 굴리기", m, v)
    print("그림 5:", json.dumps(res["figure5"]["C_level_mean"], ensure_ascii=False))
    print("  A vs C:", res["figure5"]["A_vs_C_pi0"])
    print("  C vs 표1:", json.dumps(res["figure5"]["C_vs_table1_per_level"], ensure_ascii=False))
    print("표 13:", res["table13"]["language"], res["table13"]["visual"]["mismatch_cols"])
    g = res["guard_table3"]
    print("Guard:", g["joint_seen_90.9_31.4"], g["joint_unseen_98.3_46.7"], g["reduction"], g["unseen_n60_assumption"])
    for sp in ("seen", "unseen"):
        print("  ", sp, {k: v["smallest_k_n"][:2] for k, v in g[sp].items()})
    for row in res["table10_vs_code"]["rows"]:
        if row["in_code_not_paper"] or row["in_paper_not_code"]:
            print("표 10 대 코드:", row["config"], row["in_code_not_paper"], row["in_paper_not_code"])
    print("저장:", OUT.name)


if __name__ == "__main__":
    main()
