"""NDPP-Grasp (arXiv:2606.02432 v2) 표 수치 재계산과 일관성 검사.

논문에 시행 수(테스트 파지 수)가 없어서, 정수 가능성 검사와 유의성 계산은 가정한 n으로 한다(결과 JSON에 n을 적는다).
실행: python3 analysis/recompute.py   (numpy, scipy 필요, 수 초)  → analysis/recompute_results.json
"""
import json
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
res = {}

# ---------------- 논문 표 값 (v2) ----------------
# 표 1 표준 분할: Succ, Q1, Pen, FID, CD, Con, dt, dr, dq
T1_STD = {
    "GraspCVAE": [29.12, 0.054, 0.551, 31.26, 3.138, 0.096, 0.179, 1.762, 0.179],
    "GraspTTA": [43.46, 0.071, 0.188, 35.41, 12.19, 0.111, 2.111, 6.150, 3.869],
    "DGTR": [51.91, 0.078, 0.163, 23.31, 2.895, 0.078, 2.037, 14.01, 4.299],
    "SceneDiffuser": [62.24, 0.083, 0.253, 20.44, 1.679, 0.045, 0.346, 3.455, 0.387],
    "AffordDexGrasp": [62.81, 0.082, 0.228, 6.538, 1.198, 0.039, 5.924, 53.86, 5.918],
    "Text2Grasp": [60.43, 0.080, 0.197, 21.83, 1.812, 0.051, 0.398, 4.123, 0.452],
    "Ours[T2G]": [63.27, 0.084, 0.163, 21.78, 1.798, 0.049, 0.402, 4.131, 0.461],
    "DexTOG": [62.67, 0.082, 0.234, 13.82, 1.452, 0.041, 3.827, 32.15, 3.912],
    "Ours[DexTOG]": [65.94, 0.086, 0.192, 13.79, 1.438, 0.040, 3.842, 32.23, 3.931],
    "DexGYS": [63.31, 0.083, 0.223, 6.538, 1.198, 0.036, 6.118, 55.68, 6.118],
    "Ours[DexGYS]": [67.05, 0.088, 0.182, 6.487, 1.184, 0.035, 6.132, 55.74, 6.127],
}
T1_OPEN = {
    "GraspCVAE": [24.36, 0.048, 0.716, 41.57, 3.985, 0.128, 0.158, 1.583, 0.157],
    "GraspTTA": [38.71, 0.064, 0.246, 47.10, 15.48, 0.148, 1.876, 5.527, 3.438],
    "DGTR": [46.23, 0.071, 0.215, 31.12, 3.684, 0.104, 1.812, 12.47, 3.821],
    "SceneDiffuser": [57.48, 0.076, 0.330, 27.26, 2.139, 0.060, 0.306, 3.117, 0.343],
    "AffordDexGrasp": [59.17, 0.077, 0.279, 8.712, 1.523, 0.047, 5.307, 48.58, 5.368],
    "Text2Grasp": [55.36, 0.073, 0.272, 28.43, 2.301, 0.065, 0.357, 3.642, 0.405],
    "Ours[T2G]": [58.18, 0.077, 0.224, 28.37, 2.287, 0.063, 0.361, 3.651, 0.413],
    "DexTOG": [57.82, 0.075, 0.253, 18.43, 1.849, 0.054, 3.394, 28.97, 3.472],
    "Ours[DexTOG]": [61.08, 0.079, 0.213, 18.27, 1.836, 0.052, 3.412, 29.04, 3.489],
    "DexGYS": [58.42, 0.076, 0.291, 8.724, 1.526, 0.048, 5.383, 48.95, 5.392],
    "Ours[DexGYS]": [61.89, 0.081, 0.239, 8.683, 1.519, 0.047, 5.391, 49.12, 5.401],
}
T1_TIME = {"GraspCVAE": 48.3, "GraspTTA": 1873.4, "DGTR": 41.7, "SceneDiffuser": 44.1, "AffordDexGrasp": 493.1,
           "Text2Grasp": 287.4, "Ours[T2G]": 20.5, "DexTOG": 389.6, "Ours[DexTOG]": 17.5, "DexGYS": 23.2,
           "Ours[DexGYS]": 11.6}
# 표 2 DexTOG-80K: Overall-Succ, Q1, Pen, eta_f, Time
T2 = {
    "GraspTTA": [3.20, 0.031, 0.524, 18.7, 1901.7],
    "AffordDexGrasp": [22.41, 0.076, 0.462, 35.2, 501.3],
    "Text2Grasp": [17.85, 0.062, 0.391, 28.7, 308.4],
    "Ours[T2G]": [20.41, 0.067, 0.323, 34.2, 20.7],
    "DexGYS": [23.87, 0.078, 0.448, 36.8, 23.6],
    "Ours[DexGYS]": [26.53, 0.083, 0.374, 42.4, 11.8],
    "DexTOG": [28.60, 0.093, 0.385, 50.5, 395.8],
    "Ours[DexTOG]": [31.92, 0.098, 0.318, 56.8, 17.7],
}
COLS = ["Succ", "Q1", "Pen", "FID", "CD", "Con", "dt", "dr", "dq"]
BETTER_LOW = {"Pen", "FID", "CD", "Con"}  # 낮을수록 좋은 열 (나머지는 높을수록)
PAIRS = [("Text2Grasp", "Ours[T2G]"), ("DexTOG", "Ours[DexTOG]"), ("DexGYS", "Ours[DexGYS]")]


# ---------------- 도구 ----------------
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def feasible_n(pcts, decimals, nmax):
    """모든 퍼센트 값이 k/n (반올림 소수 decimals자리)으로 나올 수 있는 가장 작은 n들을 돌려준다."""
    ok = []
    scale = 10 ** decimals
    for n in range(1, nmax + 1):
        good = True
        for v in pcts:
            target = round(v * scale)
            # k/n*100*scale 이 target에 반올림되는 정수 k가 있는가
            lo = (target - 0.5) / scale / 100 * n
            hi = (target + 0.5) / scale / 100 * n
            kmin = int(np.ceil(lo - 1e-12))
            kmax = int(np.floor(hi + 1e-12))
            if kmin > kmax:
                good = False
                break
        if good:
            ok.append(n)
    return ok


def two_prop_z(p1, p2, n):
    """독립 두 비율(각 n회)의 z 검정 양측 p."""
    pb = (p1 + p2) / 2
    se = sqrt(2 * pb * (1 - pb) / n)
    z = (p1 - p2) / se
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def n_needed(p1, p2, alpha=0.05, power=0.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pb = (p1 + p2) / 2
    return ((za * sqrt(2 * pb * (1 - pb)) + zb * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p1 - p2) ** 2


# ---------------- V1: 성공률의 정수 가능성 ----------------
succ_std = [v[0] for v in T1_STD.values()]
succ_open = [v[0] for v in T1_OPEN.values()]
abl = [54.27, 62.91, 60.74, 59.86, 67.05, 61.32, 62.45, 64.74, 61.92, 65.42, 67.06, 67.07, 63.71, 65.18, 65.34,
       63.28, 63.25, 63.26, 67.42, 67.71, 67.96, 51.43, 63.31]
allv = sorted(set(succ_std + succ_open + abl))
feas_all = feasible_n(allv, 2, 20000)
feas_std = feasible_n(succ_std, 2, 20000)
res["V1_succ_integer_feasibility"] = {
    "n_values": len(allv),
    "smallest_joint_n_all_succ_values": feas_all[:12],
    "smallest_joint_n_table1_std": feas_std[:12],
    "n10000_all_ok": 10000 in feas_all,
    "note": "소수 둘째 자리 퍼센트 값 전부가 k/n으로 반올림되는 n. 공동 최소 n이 크다는 것은 표본이 큼을 뜻한다.",
}
# 표 2 DexTOG-80K 5과제 평균 격자(0.2 배수)
grid = {}
for k, v in T2.items():
    x = v[0] * 5
    grid[k] = {"succ": v[0], "on_0.2_grid": bool(abs(x - round(x)) < 1e-6)}
res["V2_table2_overall_succ_grid"] = grid

# ---------------- V3: 유의성 (n 가정) ----------------
sig = {}
for n in (1000, 5000, 8000, 10000):
    rows = []
    for split, T in (("std", T1_STD), ("open", T1_OPEN)):
        for base, ours in PAIRS:
            p1, p2 = T[ours][0] / 100, T[base][0] / 100
            z, p = two_prop_z(p2, p1, n)
            rows.append({"split": split, "pair": f"{ours} vs {base}", "diff_pp": round(100 * (p1 - p2), 2),
                         "z": round(z, 2), "p": float(f"{p:.3g}")})
    sig[f"n={n}"] = rows
res["V3_succ_significance_assumed_n"] = sig
res["V3_n_needed_80pct_power"] = {
    f"{split}:{ours} vs {base}": int(np.ceil(n_needed(T[base][0] / 100, T[ours][0] / 100)))
    for split, T in (("std", T1_STD), ("open", T1_OPEN)) for base, ours in PAIRS
}
# 같은 모델을 더 크게 늘린 절제 차이(0.01 pp)는 한 파지 차이와 같다
res["V3_one_grasp_equals_pp"] = {f"n={n}": round(100 / n, 4) for n in (1000, 5000, 8000, 10000, 20000)}

# ---------------- V4: 표 1·2 개선 방향 집계 ----------------
count = {}
for split, T in (("std", T1_STD), ("open", T1_OPEN)):
    for base, ours in PAIRS:
        better = []
        for i, c in enumerate(COLS):
            d = T[ours][i] - T[base][i]
            ok = (d < 0) if c in BETTER_LOW else (d > 0)
            better.append({"col": c, "delta": round(d, 4), "better": bool(ok)})
        count[f"{split}:{ours}"] = {"n_better": sum(b["better"] for b in better), "of": 9,
                                    "not_better": [b["col"] for b in better if not b["better"]],
                                    "succ_delta": better[0]["delta"], "pen_delta": better[2]["delta"],
                                    "pen_rel_pct": round(100 * better[2]["delta"] / T[base][2], 1)}
res["V4_table1_direction_counts"] = count
# 표 1에서 Ours[DexGYS] 대비 다른 방법이 더 좋은 열
best = {}
for split, T in (("std", T1_STD), ("open", T1_OPEN)):
    for i, c in enumerate(COLS):
        vals = {k: v[i] for k, v in T.items()}
        bk = min(vals, key=vals.get) if c in BETTER_LOW else max(vals, key=vals.get)
        best[f"{split}:{c}"] = {"best": bk, "value": vals[bk],
                                "ours_dexgys": vals["Ours[DexGYS]"]}
res["V4_table1_best_per_column"] = best
# 표 1의 AffordDexGrasp와 DexGYS 값 일치 (표준 분할 FID 6.538, CD 1.198)
res["V5_table1_equal_values"] = {
    "std FID/CD AffordDexGrasp == DexGYS": [T1_STD["AffordDexGrasp"][3:5], T1_STD["DexGYS"][3:5]],
    "open FID/CD AffordDexGrasp vs DexGYS": [T1_OPEN["AffordDexGrasp"][3:5], T1_OPEN["DexGYS"][3:5]],
}
# DexGYS 원 논문(arXiv:2405.19291) 표 1과의 일치 (data/ref/dexgys.txt에서 옮긴 값)
DEXGYS_ORIG = {
    "GraspCVAE": [29.12, 0.054, 0.551, 31.26, 3.138, 0.096, 0.179, 1.762, 0.179],
    "GraspTTA": [43.46, 0.071, 0.188, 35.41, 12.19, 0.111, 2.111, 6.150, 3.869],
    "SceneDiffuser": [62.24, 0.083, 0.253, 20.44, 1.679, 0.045, 0.346, 3.455, 0.387],
    "DGTR": [51.91, 0.078, 0.163, 23.31, 2.895, 0.078, 2.037, 14.01, 4.299],
    "DexGYS": [63.31, 0.083, 0.223, 6.538, 1.198, 0.036, 6.118, 55.68, 6.118],
}
res["V5_dexgys_paper_table1_match"] = {k: bool(DEXGYS_ORIG[k] == T1_STD[k]) for k in DEXGYS_ORIG}

# ---------------- V6: 시간 ----------------
# 표 11 H-step resampling 시간, 표 9 M별 시간
H = np.array([1, 10, 20, 30, 50])
tH = np.array([10.7, 58.5, 109.8, 164.7, 274.5])
bH = np.polyfit(H, tH, 1)
M = np.array([1, 4, 8, 16, 32])
tM = np.array([8.9, 10.1, 11.6, 14.7, 21.0])
bM = np.polyfit(M, tM, 1)
H_equiv_complete = (261.4 - bH[1]) / bH[0]
res["V6_time_model"] = {
    "H_linear_fit_slope_ms_per_H": round(float(bH[0]), 3), "H_linear_fit_intercept_ms": round(float(bH[1]), 2),
    "H_equiv_of_complete_261.4ms": round(float(H_equiv_complete), 1),
    "M_linear_fit_slope_ms_per_M": round(float(bM[0]), 3), "M_linear_fit_intercept_ms": round(float(bM[1]), 2),
    "ratio_complete_over_H20": round(261.4 / 109.8, 2),
    "ratio_H20_over_ours": round(109.8 / 11.6, 1),
    "ratio_complete_over_ours": round(261.4 / 11.6, 1),
    "table11_H50_vs_table4_complete_time": [274.5, 261.4],
}
half = {}
for name in ("DexGYS",):
    half["T1 DexGYS/Ours"] = [T1_TIME["DexGYS"], T1_TIME["Ours[DexGYS]"], round(T1_TIME["DexGYS"] / T1_TIME["Ours[DexGYS]"], 3)]
    half["T2 DexGYS/Ours"] = [T2["DexGYS"][4], T2["Ours[DexGYS]"][4], round(T2["DexGYS"][4] / T2["Ours[DexGYS]"][4], 3)]
half["T1 DexTOG/Ours"] = [T1_TIME["DexTOG"], T1_TIME["Ours[DexTOG]"], round(T1_TIME["DexTOG"] / T1_TIME["Ours[DexTOG]"], 1)]
half["T1 Text2Grasp/Ours"] = [T1_TIME["Text2Grasp"], T1_TIME["Ours[T2G]"], round(T1_TIME["Text2Grasp"] / T1_TIME["Ours[T2G]"], 1)]
res["V6_time_ratios"] = half
res["V6_ours_time_vs_dexgys_guidance_overhead"] = {
    "M1_time_ms": 8.9, "M8_time_ms": 11.6,
    "extrapolated_M0_ms": round(float(bM[1]), 2),
    "note": "표 9에서 M=1이 8.9 ms, M=8이 11.6 ms. DexGYS 기준선 23.2 ms는 후처리 포함 총 시간으로 보이며 분해는 논문에 없다.",
}

# ---------------- V7: 절제 표 일관성 ----------------
T6 = {1: [61.92, .080, .218, 6.892, 1.247, .040, 5.974, 54.21, 5.967],
      10: [65.42, .086, .197, 6.642, 1.213, .037, 6.072, 55.04, 6.068],
      20: [67.05, .088, .182, 6.487, 1.184, .035, 6.132, 55.74, 6.127],
      30: [67.06, .088, .182, 6.486, 1.184, .035, 6.132, 55.74, 6.127],
      50: [67.07, .089, .183, 6.485, 1.184, .035, 6.133, 55.74, 6.127]}
T11 = {1: [61.92, .080, .218, 6.892, 1.247, .040, 5.974, 54.21, 5.967],
       10: [65.42, .086, .197, 6.642, 1.213, .037, 6.072, 55.04, 6.068],
       20: [67.05, .088, .182, 6.488, 1.184, .035, 6.131, 55.73, 6.126],
       30: [67.05, .088, .182, 6.486, 1.184, .035, 6.132, 55.74, 6.127],
       50: [67.06, .089, .183, 6.485, 1.184, .035, 6.133, 55.74, 6.127]}
T9 = {1: [63.71, .083, .220, 6.948, 1.262, .041, 5.918, 53.87, 5.912],
      4: [65.18, .086, .198, 6.658, 1.217, .037, 6.064, 55.02, 6.058],
      8: [67.05, .088, .182, 6.487, 1.184, .035, 6.132, 55.74, 6.127],
      16: [67.05, .088, .182, 6.486, 1.184, .035, 6.132, 55.74, 6.127],
      32: [67.07, .089, .182, 6.485, 1.184, .035, 6.133, 55.74, 6.127]}
res["V7_table6_vs_table11_rows"] = {f"H={h}": {"identical_all_9": T6[h] == T11[h],
                                              "max_abs_diff": round(max(abs(a - b) for a, b in zip(T6[h], T11[h])), 4)}
                                    for h in T6}
res["V7_table9_M8_vs_M16_identical"] = T9[8] == T9[16]
res["V7_saturation_spread_succ_pp"] = {
    "H20_30_50 (table6)": [T6[h][0] for h in (20, 30, 50)],
    "M8_16_32 (table9)": [T9[m][0] for m in (8, 16, 32)],
    "binomial_se_pp_n8000_assumed": round(100 * sqrt(.6705 * .3295 / 8000), 3),
    "binomial_se_pp_n10000_assumed": round(100 * sqrt(.6705 * .3295 / 10000), 3),
    "binomial_se_pp_n1000_assumed": round(100 * sqrt(.6705 * .3295 / 1000), 3),
    "note": "독립 난수라면 이 정도 n에서 성공률이 ±0.47 pp(n=10^4 가정) 흔들린다. 보고된 변동은 0.02 pp 이내라서 같은 난수열을 공유했을 가능성이 있다(논문에 시드 서술 없음).",
}
# 표 7: K 증가에 따른 이득
T7 = {3: (63.31, 67.05), 4: (63.28, 67.42), 5: (63.25, 67.71), 6: (63.26, 67.96)}
res["V8_table7_gain_by_K"] = {f"K={k}": {"base": a, "ours": b, "gain_pp": round(b - a, 2)} for k, (a, b) in T7.items()}
# 표 3·5·12 변형 대비 승수
VAR = {
    "A": [54.27, .071, .378, 12.64, 1.987, .061, 4.213, 41.28, 4.317],
    "B": [62.91, .084, .211, 6.583, 1.192, .036, 6.094, 55.21, 6.092],
    "C": [60.74, .079, .238, 6.728, 1.203, .038, 6.024, 54.41, 6.038],
    "D": [59.86, .077, .247, 6.793, 1.214, .039, 5.978, 53.97, 5.991],
    "E": [61.32, .080, .231, 6.706, 1.213, .038, 6.057, 54.83, 6.061],
    "F": [62.45, .082, .221, 6.687, 1.205, .037, 6.072, 54.96, 6.078],
    "G": [64.74, .085, .208, 6.642, 1.198, .038, 6.076, 53.42, 5.892],
    "Ours": [67.05, .088, .182, 6.487, 1.184, .035, 6.132, 55.74, 6.127],
}
wins = {}
for i, c in enumerate(COLS):
    vals = {k: v[i] for k, v in VAR.items()}
    bk = min(vals, key=vals.get) if c in BETTER_LOW else max(vals, key=vals.get)
    wins[c] = bk
res["V9_table5_best_per_col"] = wins
res["V9_variantB_vs_ours"] = {"succ_gap_pp": round(67.05 - 62.91, 2), "variantG_gap_pp": round(67.05 - 64.74, 2)}
res["V9_reuse_without_correction"] = {"succ": 51.43, "baseline_dexgys_succ": 63.31, "below_baseline_by_pp": round(63.31 - 51.43, 2),
                                      "below_variantA_by_pp": round(54.27 - 51.43, 2)}

# ---------------- V10: 실로봇과 사용자 연구 ----------------
rw = {"Lotion pump": 7, "Cup": 6, "Apple": 9, "Banana": 8, "Trigger sprayer": 6, "Mug": 8}
tot = sum(rw.values())
res["V10_realworld"] = {
    "total": f"{tot}/60", "rate_pct": round(100 * tot / 60, 1), "wilson95": [round(x, 1) for x in wilson(tot, 60)],
    "per_object_wilson95": {k: [round(x, 1) for x in wilson(v, 10)] for k, v in rw.items()},
    "appendix_H_mug_claim": "Appendix H: mug 60% (DexGYS 20%) vs Table 14 Mug 8/10, Cup 6/10",
    "mug_8of10_wilson95": [round(x, 1) for x in wilson(8, 10)],
    "dexgys_paper_realworld_total": {"counts": [9, 4, 3, 8, 5, 3, 6], "sum": 38, "of": 70, "rate_pct": round(100 * 38 / 70, 1),
                                     "note": "DexGYS 원 논문 부록 표 5. 물체 집합이 달라 직접 비교 불가"},
    "fisher_ours_vs_dexgys_mug_if_60_vs_20_n10": float(f"{stats.fisher_exact([[6, 4], [2, 8]])[1]:.3g}"),
    "fisher_ours_8of10_vs_20pct_n10": float(f"{stats.fisher_exact([[8, 2], [2, 8]])[1]:.3g}"),
}
# 사용자 연구: 100 파지 x 10 명, 1-5점. 평균 차이를 낼 수 있는 SD 범위
us = {}
for nr, label in ((100, "평가 단위 100 파지 (평균)"), (1000, "평가 1000건 (파지x참가자, 독립 가정)")):
    for sd in (1.0, 1.5):
        for name, d in (("physical", 1.0), ("task", 0.2)):
            se = sd * sqrt(2 / nr)
            z = d / se
            us[f"{label}|SD={sd}|{name}"] = {"diff": d, "z": round(z, 2), "p": float(f"{2 * (1 - stats.norm.cdf(z)):.3g}")}
res["V11_user_study_assumed"] = us

# ---------------- V12: 표 10 개선 ----------------
T10 = {"SceneDiffuser": [26.6, 66.9, 31.0, 0.15], "Ours[SD]": [31.4, 70.1, 22.7, 0.16],
       "DexDiffuser": [38.2, 75.4, 27.8, 0.13], "Ours[DD]": [41.7, 79.0, 20.4, 0.14]}
res["V12_table10_deltas"] = {
    "SceneDiffuser": [round(a - b, 2) for a, b in zip(T10["Ours[SD]"], T10["SceneDiffuser"])],
    "DexDiffuser": [round(a - b, 2) for a, b in zip(T10["Ours[DD]"], T10["DexDiffuser"])],
    "pen_unit_note": "표 10 Pen은 mm(31.0, 22.7 등), 표 1은 cm(0.182 등). DexGraspNet과 DexGYSNet의 정의 차이는 논문에 설명 없음",
}
# 표 8 (flow matching)
res["V12_table8_delta"] = {"succ_pp": round(65.34 - 62.81, 2), "time_ms": [493.1, 28.4]}

# ---------------- V13: 표 2 순위와 주장 ----------------
r2 = sorted(T2.items(), key=lambda kv: -kv[1][0])
res["V13_table2_rank"] = [(k, v[0]) for k, v in r2]
res["V13_table2_ours_below_other_baseline"] = {
    "Ours[T2G] 20.41 < AffordDexGrasp 22.41 and DexGYS 23.87 and DexTOG 28.60": True,
    "Ours[DexGYS] 26.53 < DexTOG 28.60": True,
}
res["V13_table1_std_rank_succ"] = sorted([(k, v[0]) for k, v in T1_STD.items()], key=lambda x: -x[1])
# DexTOG 원 논문 (arXiv:2504.04573) 표 II unseen 평균과 표 III
dextog_unseen = [46, 14, 27, 41, 15]
graspTTA_unseen = [4, 9, 0, 0, 3]
res["V14_dextog_paper_match"] = {
    "DexTOG unseen task rates mean": round(float(np.mean(dextog_unseen)), 2),
    "GraspTTA* unseen task rates mean": round(float(np.mean(graspTTA_unseen)), 2),
    "NDPP table2 DexTOG/GraspTTA overall": [28.60, 3.20],
    "DexTOG paper table III unseen (Q1, pen, eta_f)": [0.0930, 0.385, 50.5],
    "NDPP table2 DexTOG (Q1, Pen, eta_f)": [0.093, 0.385, 50.5],
}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({k: res[k] for k in ("V1_succ_integer_feasibility", "V6_time_model", "V7_saturation_spread_succ_pp",
                                       "V10_realworld", "V14_dextog_paper_match")}, ensure_ascii=False, indent=1))
