#!/usr/bin/env python3
"""GaussPilot(arXiv:2612.05215 v1) 표·본문 수치 재계산과 검정. 결과는 recompute_results.json.

입력: 아래 상수(논문 표 1·2·3, 부록 H·S2·S3, 그림 3·4 값). 그림 3·4 값은 analysis/fig3_4_values.json
      (analysis/digitize_fig3_4.py가 원문 PDF 벡터에서 읽음)에서 가져온다.
선택 입력: data/project_page.html (프로젝트 페이지를 저장한 것. 있으면 표 값 일치 검사 V16을 수행)
실행: python3 analysis/recompute.py   (numpy, scipy, 수 초)

표시 규칙: V = 수치 재계산·일관성 검사. 시행 수나 SD를 논문에서 얻지 못한 곳은 가정을 결과에 적는다.
"""
import itertools
import json
import math
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}

# ---------------------------------------------------------------- 표 1 (NAVSIM v1)
# (방법, NC, DAC, TTC, Comf, EP, PDMS)  Comf가 None이면 논문이 "–"
V1 = {
    "UniAD": (97.8, 91.9, 92.9, 100, 78.8, 83.4),
    "TransFuser": (97.7, 92.8, 92.8, 100, 79.2, 84.0),
    "LTF": (97.4, 92.8, 92.4, 100, 79.0, 83.8),
    "Hydra-MDP": (98.3, 96.0, 94.6, 100, 78.7, 86.5),
    "DiffusionDrive": (98.2, 96.2, 94.7, 100, 82.2, 88.1),
    "GoalFlow": (98.4, 98.3, 94.6, 100, 85.0, 90.3),
    "SparseDriveV2": (98.5, 98.4, 95.0, 99.9, 88.6, 92.0),
    "FlowR2A": (98.8, 98.0, 96.0, 100, 90.1, 92.8),
    "DrivoR": (98.9, 98.3, 96.2, 100, 89.1, 93.1),
    "ChainFlow-VLA": (98.8, 98.6, 96.1, 100, 90.8, 93.6),
    "DriveSuprim": (98.6, 98.6, 95.5, 100, 91.3, 93.5),
    "RAP-DINO": (99.1, 98.9, 96.7, 100, 90.3, 93.8),
    "GaussianFusion": (98.7, 98.1, 95.7, None, 88.2, 92.0),
    "DiffusionDriveV2": (98.3, 97.9, 94.8, 99.9, 87.5, 91.2),
    "WoTE": (98.5, 96.8, 94.9, 99.9, 81.9, 88.3),
    "DriveVLA-W0": (99.3, 97.4, 97.0, 99.9, 88.3, 93.0),
    "DriveDreamer-Policy": (98.4, 97.1, 95.1, 100, 83.5, 89.2),
    "World4Drive": (97.4, 94.3, 92.8, 100, 79.9, 85.1),
    "RFWorld": (99.0, 97.8, 96.0, 100, 84.6, 90.5),
    "SeerDrive": (98.8, 98.6, 95.8, 100, 84.2, 90.7),
    "OWMDrive": (98.2, 97.6, 94.6, 99.8, 87.3, 90.8),
    "GeoWorldAD": (99.0, 97.8, 95.8, 99.9, 85.9, 91.0),
    "DriveFuture": (98.8, 99.1, 95.4, 100, 84.2, 90.7),
    "CoWorld-VLA": (99.1, 97.0, 96.5, 100, 84.0, 90.0),
    "GaussPilot": (97.9, 98.8, 94.4, 100, 93.4, 93.9),
}
COLS1 = ["NC", "DAC", "TTC", "Comf", "EP", "PDMS"]


def pdms_approx(nc, dac, ttc, comf, ep):
    """평균값으로 근사한 PDMS: NC*DAC*(5 TTC + 2 Comf + 5 EP)/12 (장면별 곱의 평균과는 다르다)."""
    return nc * dac / 1e4 * (5 * ttc + 2 * comf + 5 * ep) / 12


rows = []
for name, (nc, dac, ttc, comf, ep, pdms) in V1.items():
    c = 100 if comf is None else comf
    a = pdms_approx(nc, dac, ttc, c, ep)
    rows.append((name, round(a, 2), pdms, round(pdms - a, 2), comf is None))
gaps = [r[3] for r in rows if r[0] != "GaussPilot"]
gp = [r for r in rows if r[0] == "GaussPilot"][0]
OUT["V1_pdms_approx"] = {
    "note": "평균 부분점수로 만든 근사. 장면별 곱의 평균은 보통 이 근사보다 크다(보고값 - 근사 > 0). GaussianFusion은 Comf가 없어 100으로 둠.",
    "rows": [{"method": r[0], "approx": r[1], "reported": r[2], "gap": r[3]} for r in rows],
    "others_gap_mean": round(float(np.mean(gaps)), 2),
    "others_gap_sd": round(float(np.std(gaps, ddof=1)), 2),
    "others_gap_range": [min(gaps), max(gaps)],
    "gausspilot_gap": gp[3],
    "gausspilot_gap_z": round((gp[3] - float(np.mean(gaps))) / float(np.std(gaps, ddof=1)), 2),
}

# V2: 표 1의 방법별 순위와 GaussPilot의 열별 위치
rank = {}
for j, col in enumerate(COLS1):
    vals = {n: v[j] for n, v in V1.items() if v[j] is not None}
    order = sorted(vals.items(), key=lambda kv: -kv[1])
    r = [i for i, (n, _) in enumerate(order, 1) if n == "GaussPilot"][0]
    best_other = max(((n, x) for n, x in vals.items() if n != "GaussPilot"), key=lambda t: t[1])
    rank[col] = {"rank": r, "of": len(order), "gausspilot": vals["GaussPilot"], "best_other": best_other}
OUT["V2_table1_rank"] = rank
top = [n for n, v in V1.items() if v[5] >= 92.0 and n != "GaussPilot"]
OUT["V2_top_pdms_methods"] = {
    "methods(PDMS>=92.0)": top,
    "NC_min_among_them": min(V1[n][0] for n in top),
    "TTC_min_among_them": min(V1[n][2] for n in top),
    "EP_max_among_them": max(V1[n][4] for n in top),
    "gausspilot": {"NC": 97.9, "TTC": 94.4, "EP": 93.4, "DAC": 98.8},
}
gf = V1["GaussianFusion"]
gpv = V1["GaussPilot"]
OUT["V2_vs_GaussianFusion"] = {c: round(gpv[j] - gf[j], 1) for j, c in enumerate(COLS1) if gf[j] is not None}
rap = V1["RAP-DINO"]
OUT["V2_vs_RAP-DINO"] = {c: round(gpv[j] - rap[j], 1) for j, c in enumerate(COLS1)}

# 본문 문장 대조
OUT["V3_text_claims"] = {
    "exceeds RAP-DINO by 0.1 (PDMS)": round(93.9 - 93.8, 1),
    "exceeds GaussianFusion by 1.9 (PDMS)": round(93.9 - 92.0, 1),
    "EPDMS exceeds GeoWorldAD by 0.9": round(91.3 - 90.4, 1),
}

# ---------------------------------------------------------------- 표 1 (NAVSIM v2)
V2 = {  # NC DAC DDC TLC EP TTC LK HC EC EPDMS
    "LTF": (97.6, 91.9, 99.2, 99.8, 87.6, 97.2, 96.6, 98.3, 86.3, 83.6),
    "DiffusionDrive": (98.2, 95.9, 99.4, 99.8, 87.5, 97.3, 96.8, 98.3, 87.7, 84.5),
    "SparseDriveV2": (98.1, 98.1, 99.6, 99.8, 91.1, 97.3, 96.9, 98.2, 78.4, 90.1),
    "FlowR2A": (98.9, 98.1, 99.1, 99.7, 91.5, 98.5, 95.0, 98.3, 65.2, 88.9),
    "DiffusionDriveV2": (97.7, 96.6, 99.2, 99.8, 88.9, 97.2, 96.0, 97.8, 91.0, 87.5),
    "WoTE": (98.5, 96.8, 98.8, 99.8, 86.1, 97.9, 95.5, 98.3, 82.9, 87.7),
    "DriveDreamer-Policy": (98.4, 97.1, 99.5, 99.9, 87.9, 97.7, 97.6, 98.3, 79.4, 88.7),
    "GeoWorldAD": (99.0, 97.8, 99.6, 99.7, 89.1, 98.6, 97.6, 98.0, 82.2, 90.4),
    "DriveFuture": (98.8, 99.1, 99.6, 99.9, 86.6, 98.4, 96.4, 98.3, 74.8, 89.9),
    "CoWorld-VLA": (99.1, 97.0, 99.6, 99.9, 87.8, 98.5, 97.7, 98.2, 86.2, 90.0),
    "GaussPilot": (98.1, 98.5, 99.7, 99.8, 92.7, 97.7, 97.3, 98.4, 80.6, 91.3),
}
COLS2 = ["NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC", "EPDMS"]
r2 = []
for name, v in V2.items():
    nc, dac, ddc, tlc, ep, ttc, lk, hc, ec, e = v
    a = nc * dac * ddc * tlc / 1e8 * (5 * ep + 5 * ttc + 2 * lk + 2 * hc + 2 * ec) / 16
    r2.append((name, round(a, 2), e, round(e - a, 2)))
g2 = [r[3] for r in r2 if r[0] != "GaussPilot"]
OUT["V4_epdms_approx"] = {
    "note": "EPDMS = NC*DAC*DDC*TLC * (5EP+5TTC+2LK+2HC+2EC)/16 를 평균 부분점수로 근사. 장면별 곱의 평균은 이보다 크다.",
    "rows": [{"method": r[0], "approx": r[1], "reported": r[2], "gap": r[3]} for r in r2],
    "others_gap_mean": round(float(np.mean(g2)), 2),
    "others_gap_sd": round(float(np.std(g2, ddof=1)), 2),
    "gausspilot_gap": [r for r in r2 if r[0] == "GaussPilot"][0][3],
}
g = V2["GaussPilot"]
rank2 = {}
for j, col in enumerate(COLS2):
    vals = {n: v[j] for n, v in V2.items()}
    order = sorted(vals.items(), key=lambda kv: -kv[1])
    rank2[col] = {"rank": [i for i, (n, _) in enumerate(order, 1) if n == "GaussPilot"][0], "of": len(order),
                  "gausspilot": g[j], "best_other": max(((n, x) for n, x in vals.items() if n != "GaussPilot"), key=lambda t: t[1])}
OUT["V4_table1_v2_rank"] = rank2

# ---------------------------------------------------------------- 부록 H: 충돌·이탈 횟수로 NC, DAC 재계산
N = 12146
coll, static, dac_out = 255, 11, 147
nc = 100 * (1 - (coll + 0.5 * static) / N)
dac = 100 * (1 - dac_out / N)
OUT["V5_appendixH"] = {
    "navtest_scenes": N,
    "NC_from_counts": round(nc, 2), "NC_reported": 97.9,
    "DAC_from_counts": round(dac, 2), "DAC_reported": 98.8,
    "road_user_split_sum": 236 + 13 + 6,
}
# PDMS 범위: PDMS = E[m W], m = NC*DAC 곱셈 항, W = (5TTC+2Comf+5EP)/12 의 장면 평균.
W = (5 * 94.4 + 2 * 100 + 5 * 93.4) / 12
mfail = (coll + 0.5 * static + dac_out) / N  # 곱셈 항이 줄어든 양의 평균(겹침 없음 가정)
OUT["V5_pdms_bounds"] = {
    "mean_W_pct": round(W, 2),
    "mean_deficit_of_multiplier_pct(겹침 없음 가정)": round(100 * mfail, 2),
    "PDMS_upper_bound_pct(=mean W)": round(W, 2),
    "PDMS_lower_bound_pct(W-deficit)": round(W - 100 * mfail, 2),
    "implied_mean_W_in_multiplier_deficit_scenes": round((W - 93.9) / (100 * mfail), 3),
    "note": "W 평균은 표 1의 TTC, Comf, EP 평균에서 선형으로 나온다. PDMS = E[mW] = E[W] - E[(1-m)W] 이므로 93.9는 두 한계 사이에 있어야 한다.",
}

# ---------------------------------------------------------------- 평가 잡음 한계 (장면 SD를 모르므로 상한 사용)
sd_max = math.sqrt(0.939 * (1 - 0.939))  # [0,1] 값의 평균 0.939에서 가능한 최대 SD
se_full = sd_max / math.sqrt(N)
OUT["V6_eval_noise_bounds"] = {
    "per_scene_SD_upper_bound": round(sd_max, 3),
    "SE_full_navtest_pp(상한)": round(100 * se_full, 3),
    "SE_of_difference_between_two_independent_models_pp(상한)": round(100 * se_full * math.sqrt(2), 3),
    "SE_300_scenes_pp(상한)": round(100 * sd_max / math.sqrt(300), 2),
    "sample300_PDMS_94.7_vs_full_93.9": {"diff": 0.8, "z_upper_bound_SE": round(0.8 / (100 * sd_max / math.sqrt(300)), 2)},
    "note": "평균 0.939인 [0,1] 값의 SD는 최대 sqrt(m(1-m)). 실제 장면 SD는 더 작아 SE도 더 작다. 학습 시드 변동은 포함하지 않는다.",
}
t3 = {"w/o Gaussian futures": (92.3, -1.6), "w/o prediction-guided training": (87.0, -6.9),
      "Imitation Planner": (91.1, -2.8), "GaussianFusion Proposal": (91.0, -2.9), "LSP-Optimized Planner": (90.9, -3.0)}
OUT["V6_table3"] = {k: {"PDMS": v[0], "delta_reported": v[1], "delta_recomputed": round(v[0] - 93.9, 1),
                        "delta_over_noise_bound": round(abs(v[1]) / (100 * se_full * math.sqrt(2)), 1)}
                    for k, v in t3.items()}

# ---------------------------------------------------------------- 표 S2 (300 장면, 짝지은 PDMS 변화 ± 표준오차)
S2 = {
    "forecast shift 1 m": (0.7, 0.6), "forecast shift 2 m": (-0.3, 0.8), "forecast shift 4 m": (-1.9, 0.9),
    "forecast noise x1": (-0.5, 0.6), "forecast noise x2": (-1.4, 0.8), "forecast features->mean": (-8.8, 1.7),
    "current shift 2 m": (-0.1, 0.1), "current features->mean": (-2.0, 0.8),
    "preceding shift 2 m": (-0.1, 0.2), "preceding features->mean": (-1.2, 0.7),
}
OUT["V7_tableS2_z"] = {k: {"dPDMS": v[0], "SE": v[1], "z": round(v[0] / v[1], 2),
                           "p_two_sided_normal": float(f"{2 * stats.norm.sf(abs(v[0] / v[1])):.3g}")} for k, v in S2.items()}
OUT["V7_tableS2_implied_scene_SD_of_dPDMS"] = {k: round(v[1] * math.sqrt(300), 1) for k, v in S2.items()}

# ---------------------------------------------------------------- 표 2 (NavSafe-inf) Welch, 시드 3개
T2 = {  # 방법: DS, SR, DE, Comf, TC, VRUC, TV, TI  각 (평균, SD)
    "LTF": [(53.04, 1.92), (27.74, 1.76), (163.71, .11), (97.81, .15), (31.67, .58), (25.0, 7.5), (28.48, 1.89), (15.56, 1.92)],
    "DiffusionDrive": [(44.77, .75), (20.95, .55), (165.08, 1.84), (97.68, .56), (21.33, 1.15), (11.67, 1.44), (23.64, 0), (22.22, 1.92)],
    "DrivoR": [(64.74, 1.6), (50.71, .71), (188.02, 1.07), (87.92, 1.25), (58.67, 2.52), (31.67, 5.77), (52.42, 2.62), (43.33, 0)],
    "RAP": [(47.7, .66), (27.26, .41), (220.78, 3.77), (48.38, .6), (32.33, 1.15), (14.17, 6.29), (28.79, .52), (22.22, 3.85)],
    "SparseDriveV2": [(65.26, 1.72), (48.81, 3.04), (167.99, 1.01), (93.41, .43), (54.0, 0), (43.33, 8.04), (48.18, 4.17), (41.11, 3.85)],
    "GTRS-Dense-V2-99": [(64.27, .76), (49.52, 1.15), (163.88, .87), (95.9, .63), (52.0, 1.73), (40.0, 2.5), (54.24, .52), (36.67, 0)],
    "ReCogDrive-2B-IL": [(48.98, .95), (28.21, 1.43), (166.94, 3.15), (97.58, .11), (30.0, 1.0), (16.67, 3.82), (31.21, .52), (26.67, 3.33)],
    "MTDrive-SFT": [(48.78, .88), (31.79, 1.43), (173.77, .76), (94.51, 1.25), (30.33, 1.15), (15.0, 6.61), (35.76, 1.39), (44.44, 1.92)],
    "ReCogDrive-2B-RL": [(53.64, 1.42), (30.95, 2.06), (173.96, 1.9), (85.1, .49), (35.33, 2.31), (18.33, 6.29), (32.42, 1.39), (27.78, 5.09)],
    "MTDrive-mtGRPO": [(55.86, .5), (40.6, .9), (277.62, 3.17), (93.94, .41), (40.33, 2.89), (16.67, 1.44), (46.36, .91), (52.22, 3.85)],
    "AutoVLA": [(51.05, .8), (29.52, 2.43), (186.02, .58), (65.37, .47), (33.0, 2.65), (15.0, 4.33), (29.7, 2.92), (36.67, 8.82)],
    "SimWAM": [(57.53, 2.72), (37.5, 1.56), (160.54, 1.64), (97.19, .27), (41.33, .58), (26.67, 7.22), (40.61, .52), (27.78, 5.09)],
}
GP2 = [(71.92, 1.18), (57.71, 1.79), (203.9, 5.25), (93.53, 1.15), (59.19, 3.17), (50.83, 2.89), (60.0, 2.73), (53.33, 6.67)]
C2 = ["DS", "SR", "DE", "Comf", "TC", "VRUC", "TV", "TI"]


def welch(m1, s1, m2, s2, n=3):
    se2 = s1 ** 2 / n + s2 ** 2 / n
    if se2 == 0:
        return float("inf"), 0.0
    t = (m1 - m2) / math.sqrt(se2)
    dfree = se2 ** 2 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
    return t, 2 * stats.t.sf(abs(t), dfree)


v8 = {}
for j, c in enumerate(C2):
    best = max(T2.items(), key=lambda kv: kv[1][j][0])
    m_best, s_best = best[1][j]
    t, p = welch(GP2[j][0], GP2[j][1], m_best, s_best)
    # 두 번째로 높은 값과의 비교만이 아니라 상위 3개 기준선
    top3 = sorted(T2.items(), key=lambda kv: -kv[1][j][0])[:3]
    v8[c] = {
        "gausspilot": GP2[j],
        "best_baseline": [best[0], m_best, s_best],
        "gausspilot_is_highest": GP2[j][0] > m_best,
        "diff": round(GP2[j][0] - m_best, 2),
        "welch_t": round(t, 2), "welch_p": float(f"{p:.3g}"),
        "top3_baselines": [[n, v[j][0], v[j][1]] for n, v in top3],
        "p_vs_top3": [float(f"{welch(GP2[j][0], GP2[j][1], v[j][0], v[j][1])[1]:.3g}") for _, v in top3],
    }
OUT["V8_table2_welch_n3"] = v8
# 모든 8개 열 x 상위 1개 기준선 = 8개 검정, Holm 보정
ps = [(c, v8[c]["welch_p"]) for c in C2 if v8[c]["gausspilot_is_highest"]]
order = sorted(ps, key=lambda t: t[1])
holm = {}
m = len(order)
run = 0
for i, (c, p) in enumerate(order):
    run = max(run, min(1.0, p * (m - i)))
    holm[c] = round(run, 4)
OUT["V8_holm_on_highest_columns"] = holm

# ---------------------------------------------------------------- V9: 표 2의 정수 가능성 (GRIM형)
def triples_feasible(mean, sd, ns, tol=0.005 + 1e-9):
    """시드 3개의 점수가 k_i/n_i(%)일 때 보고된 평균·표본 SD(소수 둘째 자리)를 낼 정수 k가 있는가.
    ns: 시드별 분모 후보 목록(길이 3 튜플의 모든 조합을 본다)."""
    for n1, n2, n3 in ns:
        g = [np.arange(0, n + 1) * 100.0 / n for n in (n1, n2, n3)]
        a, b, c = np.meshgrid(*g, indexing="ij")
        vals = np.stack([a, b, c], -1).reshape(-1, 3)
        mu = vals.mean(1)
        s = vals.std(1, ddof=1)
        if (((np.abs(np.round(mu, 2) - mean) < tol) & (np.abs(np.round(s, 2) - sd) < tol)).any()):
            return True
    return False


# 범주별 시나리오 수 n: 기준선 평균이 모두 k/(3n) 꼴이 되는 가장 작은 n (아래에서 탐색)
cols_ability = {"TC": 4, "VRUC": 5, "TV": 6, "TI": 7}
all_rows = dict(T2)
all_rows["GaussPilot"] = GP2
base_rows = dict(T2)
v9 = {}
n_found = {}
for c, j in cols_ability.items():
    means = [r[j][0] for r in base_rows.values()]
    cand = [n for n in range(2, 151) if all(abs(round(100.0 * round(mu * 3 * n / 100) / (3 * n), 2) - mu) < 1e-9 for mu in means)]
    n_found[c] = cand[:4]
OUT["V9_ability_n_candidates_from_baseline_means"] = n_found
# 후보 중 합이 280이 되는 조합 확인
N_PER = {"TC": 100, "VRUC": 40, "TV": 110, "TI": 30}
OUT["V9_n_sum"] = {"assumed_n": N_PER, "sum": sum(N_PER.values()), "benchmark_total_scenarios": 280}
for c, j in cols_ability.items():
    n = N_PER[c]
    bad_b, bad_gp = [], None
    for name, r in all_rows.items():
        if name == "Human":
            continue
        ok = triples_feasible(r[j][0], r[j][1], [(n, n, n)])
        if not ok:
            (bad_gp := name) if name == "GaussPilot" else bad_b.append(name)
    v9[c] = {"n_per_seed": n, "baseline_rows_not_feasible": bad_b, "gausspilot_feasible": bad_gp is None}
OUT["V9_table2_ability_integer_feasibility"] = v9
# GaussPilot의 TC 59.19와 SR 57.71: 시드 하나에서 분모가 1이나 2 작은 경우(인프라 실패 제외)로 설명되는지
tc_alt = triples_feasible(59.19, 3.17, [(100, 100, 100), (99, 100, 100), (100, 99, 100), (100, 100, 99), (98, 100, 100), (100, 98, 100), (100, 100, 98)])
OUT["V9_GaussPilot_TC_with_one_seed_denominator_99_or_98"] = tc_alt
# SR: 시드마다 280 장면이면 평균은 k/840
sr_bad = []
for name, r in all_rows.items():
    mu = r[1][0]
    k = round(mu * 840 / 100)
    if abs(round(100 * k / 840, 2) - mu) > 1e-9:
        sr_bad.append([name, mu, k, round(100 * k / 840, 2)])
OUT["V9_SR_280_scenarios_means"] = {"rows_not_of_form_k_over_840": sr_bad, "rows_total": len(all_rows)}
sr_alt = False
for ns in [(280, 280, 279), (280, 279, 280), (279, 280, 280), (280, 280, 278), (279, 279, 280), (280, 278, 280), (278, 280, 280)]:
    g = [np.arange(0, n + 1) * 100.0 / n for n in ns]
    a, b, c_ = np.meshgrid(*g, indexing="ij")
    vals = np.stack([a, b, c_], -1).reshape(-1, 3)
    mu = vals.mean(1)
    s = vals.std(1, ddof=1)
    if (((np.abs(np.round(mu, 2) - 57.71) < 0.005 + 1e-9) & (np.abs(np.round(s, 2) - 1.79) < 0.005 + 1e-9)).any()):
        sr_alt = True
        break
OUT["V9_GaussPilot_SR_with_one_seed_denominator_278_to_279"] = sr_alt

# ---------------------------------------------------------------- V10: 그림 3·4 값과 프로젝트 페이지
fig = json.load(open(os.path.join(HERE, "fig3_4_values.json")))
PP = {  # 프로젝트 페이지의 그림 3 값(텍스트로 적힌 값): 계열별 [Clean, ..., 최대]
    "localization": {"Full": [95.75, 95.72, 95.68, 95.46], "FutBEV+Hist": [93.25, 93.23, 93.21, 92.68],
                     "OnlyFutGauss": [95.03, 95.02, 94.96, 94.31], "OnlyFutBEV": [92.65, 92.52, 91.87, 90.59]},
    "representation": {"Full": [95.75, 95.75, 95.75, 95.73], "FutBEV+Hist": [93.25, 93.20, 93.19, 92.98],
                       "OnlyFutGauss": [95.03, 95.00, 94.97, 94.87], "OnlyFutBEV": [92.65, 92.60, 92.61, 92.61]},
    "missed": {"Full": [95.75, 95.56, 95.37, 95.24], "FutBEV+Hist": [93.25, 92.88, 92.47, 92.13],
               "OnlyFutGauss": [95.03, 94.74, 94.43, 93.92], "OnlyFutBEV": [92.65, 91.11, 89.51, 87.78]},
    "phantom": {"Full": [95.75, 95.35, 95.05, 94.82], "FutBEV+Hist": [93.25, 91.84, 90.00, 88.32],
                "OnlyFutGauss": [95.03, 93.49, 91.70, 89.60], "OnlyFutBEV": [92.65, 91.10, 89.75, 88.68]},
}
OUT["V10_fig3_values_from_project_page"] = PP
drop = {p: {s: round(v[0] - v[-1], 2) for s, v in d.items()} for p, d in PP.items()}
OUT["V10_fig3_drop_clean_to_max"] = drop
# 그림 1(초록 영역 막대)과 그림 3의 정합: Full과 Only Future BEV(=기준선) 손실
fig1 = {"localization": (0.29, 2.06), "representation": (0.02, 0.04), "missed": (0.51, 4.87), "phantom": (0.94, 3.96)}
OUT["V10_fig1_vs_fig3"] = {p: {"fig1_full_loss": a, "fig3_full_loss": drop[p]["Full"],
                               "fig1_baseline_loss": b, "fig3_OnlyFutBEV_loss": drop[p]["OnlyFutBEV"],
                               "fig3_FutBEV+Hist_loss": drop[p]["FutBEV+Hist"]} for p, (a, b) in fig1.items()}
# 디지타이저와 프로젝트 페이지 값의 최대 차이
keymap = {"localization_m": "localization", "representation_sigma": "representation", "missed_pct": "missed", "phantom": "phantom"}
sermap = {"Full(GaussFut+Hist)": "Full", "FutBEV+Hist": "FutBEV+Hist", "OnlyFutGauss": "OnlyFutGauss", "OnlyFutBEV": "OnlyFutBEV"}
mx = 0.0
for pname, d in fig["fig3"].items():
    k = keymap[pname.split("(")[0]]
    for s, vals in d.items():
        mx = max(mx, max(abs(a - b) for a, b in zip(vals, PP[k][sermap[s]])))
OUT["V10_digitizer_vs_project_page_max_abs_diff_fig3"] = round(mx, 3)
# 순위: 각 지점에서 Full이 최고인가
hi = []
for p, d in PP.items():
    for i in range(4):
        vals = {s: d[s][i] for s in d}
        hi.append(max(vals, key=vals.get) == "Full")
OUT["V10_full_highest_at_all_16_points"] = all(hi)
OUT["V10_clean_gaps"] = {"Full - OnlyFutGauss (history effect, oracle future)": round(95.75 - 95.03, 2),
                         "OnlyFutGauss - OnlyFutBEV (Gaussian vs decoded BEV, clean)": round(95.03 - 92.65, 2),
                         "Full(oracle future) - Table1 real forecast": round(95.75 - 93.9, 2)}

# 그림 4: 읽은 값의 사분위 평균과 표 1
f4 = fig["fig4"]
labels4 = {"token": [88.85, 87.00, 86.01, 84.79], "critic": [90.85, 90.06, 88.83, 86.42]}  # Poor 쪽 끝 라벨
# 디지타이저 값은 끝 라벨에 맞춰 같은 오프셋만큼 이동 (좌표계 보정)
def shifted(vals_by_series, labels):
    order_series = ["Full(GaussFut+Hist)", "OnlyFutGauss", "FutBEV+Hist", "OnlyFutBEV"]
    ends = {s: vals_by_series[s][-1] for s in order_series}
    off = np.mean([lab - ends[s] for s, lab in zip(order_series, sorted(labels, reverse=True))])
    return {s: [round(x + off, 2) for x in v] for s, v in vals_by_series.items()}, round(float(off), 3)

# 라벨 대응: token 패널의 끝 라벨(위→아래) 88.85(Full) 87.00(OnlyFutGauss) 86.01(FutBEV+Hist) 84.79(OnlyFutBEV)
tok, off_t = shifted(f4["token_accuracy(Best,Good,Fair,Poor)"], labels4["token"])
cri, off_c = shifted(f4["critic_IoU(Best,Good,Fair,Poor)"], [90.85, 90.06, 88.83, 86.42])
OUT["V11_fig4"] = {
    "token_panel_shifted_by_end_labels": tok, "offset": off_t,
    "critic_panel_shifted_by_end_labels": cri, "offset_critic": off_c,
    "token_panel_quartile_mean_Full": round(float(np.mean(tok["Full(GaussFut+Hist)"])), 2),
    "table1_PDMS": 93.9,
    "token_panel_best_to_poor_drop": {s: round(v[0] - v[-1], 2) for s, v in tok.items()},
    "critic_panel_best_to_poor_drop": {s: round(v[0] - v[-1], 2) for s, v in cri.items()},
    "text_claims": {"poor group token: Full - strongest alternative": round(88.85 - 87.00, 2),
                    "poor group IoU: Full - strongest alternative": round(90.85 - 90.06, 2)},
}
OUT["V11_fig4"]["note"] = "그림 4의 y 눈금 숫자 위치 보정 오차(0.06)를 끝 라벨 값으로 맞췄다. 라벨 대응은 끝 라벨 순서(위에서 아래)와 계열 선 높이 순서의 일치로 정함."

# ---------------------------------------------------------------- 부록 E: 표 S3 정수·가중 평균 검사
S3 = {  # (이동/정지, 앞/뒤): {2s: (teacher, copy, gsf, boxes), 4s: (...)}
    ("moving", "ahead"): {2: (97, 44, 68, 231), 4: (100, 31, 36, 118)},
    ("moving", "behind"): {2: (75, 31, 41, 328), 4: (74, 31, 37, 297)},
    ("stationary", "ahead"): {2: (96, 94, 89, 543), 4: (97, 94, 83, 376)},
    ("stationary", "behind"): {2: (75, 88, 65, 487), 4: (66, 91, 50, 524)},
}
tot = {h: sum(v[h][3] for v in S3.values()) for h in (2, 4)}
cov = {}
for h in (2, 4):
    for i, nm in enumerate(["teacher", "copy", "GSF"]):
        cov[f"{nm}@{h}s_all4groups"] = round(sum(v[h][i] * v[h][3] for v in S3.values()) / tot[h], 1)
    ah = [v for k, v in S3.items() if k[1] == "ahead"]
    bh = [v for k, v in S3.items() if k[1] == "behind"]
    cov[f"GSF@{h}s_ahead_moving+stationary"] = round(sum(x[h][2] * x[h][3] for x in ah) / sum(x[h][3] for x in ah), 1)
    cov[f"teacher@{h}s_behind"] = round(sum(x[h][0] * x[h][3] for x in bh) / sum(x[h][3] for x in bh), 1)
    cov[f"GSF@{h}s_behind"] = round(sum(x[h][2] * x[h][3] for x in bh) / sum(x[h][3] for x in bh), 1)
OUT["V12_tableS3"] = {"boxes_total_at_2s": tot[2], "boxes_total_at_4s": tot[4], "text_says": [1589, 1315],
                      "recomputed_coverages": cov,
                      "text_says_coverage": {"GSF all four groups @+2s/+4s": [69, 55], "ahead GSF @+2s/+4s": [83, 72],
                                              "behind teacher @+4s": 69, "behind GSF @+4s": 45},
                      "note": "표 S3는 +2 s와 +4 s만 준다. 본문의 +1 s, +3 s 값은 이 표로 검산할 수 없다."}

# ---------------------------------------------------------------- 부록 D: 식 S7 역변환, 어텐션 산술
lam = 3.0
def pveh(s):
    return s / (s + lam * (1 - s))
OUT["V13_eqS7"] = {"P_veh(0.65)": round(pveh(0.65), 3), "P_veh(0.85)": round(pveh(0.85), 3),
                   "text_says": {"threshold 0.65 -> Pveh": 0.38, "0.85 -> 65%": 0.65},
                   "forward_check_score_from_P(0.382)": round(lam * 0.382 / (lam * 0.382 + 1 - 0.382), 3)}
OUT["V14_attention_arithmetic"] = {
    "current 0.23 over uniform 1/12": round(0.23 / (1 / 12), 2), "text_says": 2.7,
    "shares sum (forecast .59 + current .23 + preceding .18)": round(0.59 + 0.23 + 0.18, 2),
    "forecast per-frame share range x8 contains 0.59": [round(8 * 0.07, 2), round(8 * 0.09, 2)],
    "N_Z=(Np+1+Nf)*N+1": (3 + 1 + 8) * 1024 + 1, "text_says_N_Z": 12289,
    "Np*dt": 3 * 0.5, "Nf*dt": 8 * 0.5,
}
# 식 S5의 지수 계수: 공간 편향 b의 기울기(중앙값 0.15, 최대 2.9 / m)로 올린 상한 로짓 변화 zeta_e
zet = {}
for shift in (0.5, 1, 2, 4):
    zet[f"shift{shift}m"] = {"zeta_e_median_slope": round(0.15 * shift, 2), "factor_exp(2 zeta_e)_median": round(math.exp(2 * 0.15 * shift), 2),
                             "zeta_e_max_slope": round(2.9 * shift, 2), "factor_exp(2 zeta_e)_max": float(f"{math.exp(2 * 2.9 * shift):.3g}")}
OUT["V15_boundS5_exp_factor"] = zet

# ---------------------------------------------------------------- V16: 프로젝트 페이지와 논문 표 값 대조
pp_path = os.path.join(HERE, "..", "data", "project_page.html")
if os.path.exists(pp_path):
    import html as _h
    t = open(pp_path, encoding="utf-8").read()
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    t = _h.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"\s+", " ", t)
    paper = open(os.path.join(HERE, "..", "paper", "paper.txt"), encoding="utf-8").read()
    # 표 2 행: "방법 ... 숫자 ± 숫자 ..." 을 숫자열로 비교
    def nums(s):
        return re.findall(r"\d+\.\d+|\d+", s)
    p_lines = [l for l in paper.splitlines() if len(re.findall(r"\d+\.\d\d ±", l)) >= 8]
    p_set = ["|".join(re.findall(r"\d+\.\d\d", l)) for l in p_lines]
    t_pairs = re.findall(r"((?:\d+\.\d\d ±\s?\d+\.\d\d\s*){8})", t)
    t_set = ["|".join(re.findall(r"\d+\.\d\d", s)) for s in t_pairs]
    OUT["V16_table2_project_vs_paper"] = {
        "paper_rows": len(p_set), "project_rows": len(t_set),
        "all_project_rows_in_paper": all(x in p_set for x in t_set),
        "paper_rows_not_on_project_page": [x for x in p_set if x not in t_set],
    }
    # 표 1 행: 항목 수 24 (v1) / 11 (v2)
    p1 = [l for l in paper.splitlines() if re.search(r"\b(C|C\+L)\s+\d", l)]
    OUT["V16_table1_rows_paper_lines"] = len(p1)
    ab = ["92.3 −1.6", "87.0 −6.9", "91.1 −2.8", "91.0 −2.9", "90.9 −3.0"]
    OUT["V16_ablation_on_project_page"] = {a: (a in t) for a in ab}
    seq1 = {}
    for name, v in V1.items():
        if v[3] is None:
            continue
        txt = " ".join(("100" if float(x) == 100 else str(x)) for x in v)
        seq1[name] = txt in t
    OUT["V16_table1_v1_rows_found_on_project_page"] = {"found": sum(seq1.values()), "of": len(seq1), "missing": [k for k, x in seq1.items() if not x]}
    OUT["V16_project_abstract_wording"] = {"project_page_says_state-of-the-art": "state-of-the-art" in t,
                                           "arxiv_abstract_says": "top-ranking"}
else:
    OUT["V16"] = "data/project_page.html 없음: 건너뜀"

# ---------------------------------------------------------------- V17: 학습·평가 비용 산술 (부록 B 수치로)
scenes_train = 99513
per_round = scenes_train * 16          # 공칭 1 + 섭동 15 (v1, 부록 B)
tfl = 11.06                            # 장면당 TFLOPs, 배치 1, 후보 64, 변형 가능 어텐션 CUDA 연산 제외 (부록 B)
params = 551.7e6
OUT["V17_cost_arithmetic"] = {
    "simulator_scores_per_round_v1": per_round,
    "simulator_scores_20_rounds_v1": per_round * 20,
    "simulator_scores_10_rounds_v2": per_round * 10,
    "navtest_forward_TFLOPs_total(12146 x 11.06)": round(12146 * tfl),
    "hours_at_assumed_sustained_2_TFLOPs": round(12146 * tfl / 2 / 3600, 1),
    "assumption": "가정: 지속 2 TFLOP/s(이 맥에서 측정한 값이 아님). 변형 가능 어텐션 연산은 제외된 하한.",
    "params_fp16_GB": round(params * 2 / 1e9, 2),
    "params_fp32_GB": round(params * 4 / 1e9, 2),
    "adam_fp32_params_grads_states_GB": round(params * 16 / 1e9, 1),
}

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False)[:20000])
