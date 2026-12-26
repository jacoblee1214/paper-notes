"""Not All Features Are Created Equal (arXiv:2603.19233 v7) 표·본문 수치 재계산.

입력은 모두 논문 v7(2026-11-23)에서 옮겨 적은 값이다. v1(2026-03-19) 값은 V18에만 쓴다.
표·절 번호는 v7 기준.
  V1  표 5 UR10e: Wilson 구간, 두 방향 비대칭 Fisher, 지시 주입 대 대조 Fisher와 Holm, 50/50 구간
  V2  표 10: 비율과 n에서 정수 개수 복원, Wilson 구간 대조
  V3  표 3과 표 10의 tie band 일관성 (조건부 비율 × (1 - tie 비율) ≤ tie 포함 비율)
  V4  표 18 OFT 스위트별 개수·Wilson·합산 96.4%·목적지 성공 5.0%
  V5  표 13 DTW 개수·Wilson·합산 평균
  V6  부록 C.3 무작위 방향 대조: 25/50 구간, 22% 대 99.6%, n=200 이항 검정
  V7  표 23 용량-반응: 용량별 Wilson, 쌍(클러스터) 단위 집계
  V8  표 24 sparsity 표: 합계 314/480·13/480, 칸마다 구간 분리, 최소 차이, k 단조성
  V9  표 11·12·17 평균과 차이
  V10 표 2·부록 H: 회복 비율 88/69/62%, Fisher p, n=250·n=50·n=500 정수 가능성
  V11 표 8·9 Fisher
  V12 부록 H.3 위상 정렬 Fisher
  V13 표 25 데이터 비율 실험 Fisher
  V14 부록 K.3 ANOVA p와 eta^2, v1 ANOVA
  V15 표 7·부록 D.1 개수 합, Hugging Face manifest의 SAE 개수
  V16 부록 F.1·F.2 비율
  V17 본문 배수 서술(5.4배, 4.5배, 3.07배, "두 배 이상")과 SmolVLA 52.1%
  V18 v1 대 v7 수치 대조
  V19 표 15 합산 행의 가중치 추정
  V20 그림 7 쌍 수 합(15,096)
  V21 표 16 OFT 회복 비율
  V22 부록 O 잡음 항이 행동 코사인에 주는 크기(가정 포함)
실행: python3 analysis/recompute.py  -> analysis/recompute_results.json  (numpy, scipy, 수 초)
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
Z = 1.959963984540054


def wilson(k, n, z=Z):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * p, 2), round(100 * max(0, c - m), 1), round(100 * min(1, c + m), 1))


def fisher(a, n1, b, n2):
    return float(stats.fisher_exact([[a, n1 - a], [b, n2 - b]])[1])


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * ps[idx])
        adj[idx] = min(1.0, run)
    return adj


def counts_for(rate_pct, n, nd=1):
    """반올림해 rate_pct가 되는 정수 k 목록."""
    return [k for k in range(n + 1) if round(100 * k / n, nd) == rate_pct]


R = {}

# ---------------------------------------------------------------- V1 표 5 UR10e
t5 = {
    "blocks_under_plushie": {"directed": (26, 26), "no_injection": (0, 24), "random": (0, 25)},
    "plushie_under_blocks": {"directed": (18, 26), "no_injection": (0, 25), "random": (1, 23)},
}
paper_ci = {("blocks_under_plushie", "directed"): (87.1, 100.0), ("blocks_under_plushie", "no_injection"): (0.0, 13.8),
            ("blocks_under_plushie", "random"): (0.0, 13.3), ("plushie_under_blocks", "directed"): (50.0, 83.5),
            ("plushie_under_blocks", "no_injection"): (0.0, 13.3), ("plushie_under_blocks", "random"): (0.8, 21.0)}
v1 = {"cells": {}, "tests": {}}
for d, conds in t5.items():
    for c, (k, n) in conds.items():
        w = wilson(k, n)
        v1["cells"][f"{d}/{c}"] = {"k": k, "n": n, "wilson": w, "paper_ci": paper_ci[(d, c)],
                                   "match": abs(w[1] - paper_ci[(d, c)][0]) <= 0.1 and abs(w[2] - paper_ci[(d, c)][1]) <= 0.1}
names, ps = [], []
for d, conds in t5.items():
    for c in ("no_injection", "random"):
        names.append(f"{d}: directed vs {c}")
        ps.append(fisher(*conds["directed"], *conds[c]))
names.append("asymmetry: 26/26 vs 18/26")
ps.append(fisher(26, 26, 18, 26))
for nm, p, a in zip(names, ps, holm(ps)):
    v1["tests"][nm] = {"fisher_p": p, "holm_p": a}
v1["displaced_50_of_50"] = {"wilson": wilson(50, 50), "per_direction_25_of_25": wilson(25, 25),
                            "note": "비주입 대조의 개수는 논문에 없음(부록 O는 서술만)"}
v1["base_success"] = {"k": 160, "n": 210, "rate": round(100 * 160 / 210, 2), "per_task_range": [round(100 * 20 / 30, 1), round(100 * 26 / 30, 1)]}
v1["asymmetry_wilson_diff_pp"] = round(100 * (26 / 26 - 18 / 26), 1)
R["V1_table5_ur10e"] = v1

# ---------------------------------------------------------------- V2 표 10
t10 = {"pi05": (99.6, 1968, (99.2, 99.8)), "OFT": (77.9, 1079, (75.4, 80.3)), "X-VLA": (52.8, 2907, (51.0, 54.6)),
       "GR00T": (6.7, 180, (3.9, 11.3)), "SmolVLA": (52.1, 720, (48.4, 55.7))}
v2 = {}
for m, (r, n, ci) in t10.items():
    ks = counts_for(r, n)
    v2[m] = {"rate": r, "n": n, "k_candidates": ks, "wilson": [wilson(k, n) for k in ks], "paper_ci": ci,
             "ci_match": any(abs(wilson(k, n)[1] - ci[0]) <= 0.1 and abs(wilson(k, n)[2] - ci[1]) <= 0.1 for k in ks)}
R["V2_table10_wilson"] = v2

# ---------------------------------------------------------------- V3 tie band 일관성
# 조건부 OR = P(D>tau | |D|>tau). tie 포함 = P(D>0) >= P(D>tau) = OR_cond * (1 - tie)
v3 = {}
for m, cond, tie, incl, metric_note in [
    ("pi05", 99.6, 0.3, 99.6, "두 값 모두 action cosine"),
    ("OFT", 96.4, 20.9, 77.9, "표 10은 action cosine, 부록 K.1·코드는 EEF 속도"),
    ("X-VLA action cosine", 99.8, 60.0, 39.5, "tie 비율 60.0%는 3.6절, 39.5%는 부록 H"),
]:
    lb = cond * (1 - tie / 100)
    v3[m] = {"cond": cond, "tie_pct": tie, "tie_inclusive": incl, "lower_bound": round(lb, 2),
             "consistent": incl + 0.05 >= lb, "gap_pp": round(incl - lb, 2), "note": metric_note,
             "tie_needed_for_consistency_pct": round(100 * (1 - incl / cond), 2)}
v3["X-VLA EEF (table 10)"] = {"tie_inclusive": 52.8, "tie_pct": 32.7,
                             "note": "표 3의 99.8%와 다른 지표(EEF 속도)라 직접 비교 불가"}
R["V3_tie_band"] = v3

# ---------------------------------------------------------------- V4 표 18 OFT
t18 = {"goal": (100.0, 270, (98.3, 100.0), 0.0), "object": (97.0, 269, (93.7, 98.6), 19.7),
       "spatial": (90.8, 270, (86.4, 93.9), 0.4), "libero_10": (97.7, 270, (94.7, 99.0), 0.0)}
def denominators(rate, ci, nmax):
    """tie band 조건부 비율은 분모가 tie가 아닌 회차 수다. 비율과 Wilson 구간이 둘 다 맞는 (k, m)을 찾는다."""
    out = []
    for m in range(1, nmax + 1):
        for k in counts_for(rate, m):
            w = wilson(k, m)
            if abs(w[1] - ci[0]) <= 0.1 and abs(w[2] - ci[1]) <= 0.1:
                out.append((k, m))
    return out


v4 = {"suites": {}}
tot_n, ds = 0, 0.0
for s, (r, n, ci, dsr) in t18.items():
    tot_n += n
    ds += dsr * n / 100
    sol = denominators(r, ci, n)
    v4["suites"][s] = {"episodes": n, "k_if_denominator_is_all": counts_for(r, n),
                       "(k, non_tie_m)_matching_rate_and_ci": sol, "paper_ci": ci}
pooled_sol = denominators(96.4, (94.8, 97.5), 1079)
v4["pooled"] = {"episodes": tot_n, "(k, non_tie_m)_matching": pooled_sol, "paper": (96.4, 94.8, 97.5),
                "tie_fraction_implied": [round(100 * (1 - m / 1079), 1) for _, m in pooled_sol],
                "paper_tie_fraction": 20.9,
                "wilson_if_tie_20.9pct(822/853)": wilson(822, 853)}
v4["dest_success_weighted_pct"] = round(100 * ds / tot_n, 2)
v4["pairs"] = {"pairs_per_suite": 45, "episodes_per_pair": 6, "injection_layers": ["L0", "L8", "L16", "L24", "last", "all"],
               "note": "OFT 1,079회는 여섯 주입 층을 합친 값(전문가 L16/L17 하나가 아님)"}
R["V4_table18_oft"] = v4

# ---------------------------------------------------------------- V5 표 13 DTW
t13 = {"goal": (270, 0.105, 0.232, 90.7, (86.7, 93.6), 98.9), "spatial": (44, 0.121, 0.160, 86.4, (73.3, 93.6), 97.7),
       "libero_10": (24, 0.338, 0.225, 45.8, (27.9, 64.9), 95.8)}
v5 = {"suites": {}}
K = 0
for s, (n, a, b, r, ci, cs) in t13.items():
    k = counts_for(r, n)[0]
    K += k
    v5["suites"][s] = {"k": k, "n": n, "wilson": wilson(k, n), "paper_ci": ci}
N = sum(v[0] for v in t13.values())
v5["pooled"] = {"k": K, "n": N, "wilson": wilson(K, N), "paper": (87.0, 83.0, 90.2),
                "dtw_src_mean": round(sum(v[0] * v[1] for v in t13.values()) / N, 4),
                "dtw_dst_mean": round(sum(v[0] * v[2] for v in t13.values()) / N, 4),
                "cos_srcdom_weighted": round(sum(v[0] * v[5] for v in t13.values()) / N, 2),
                "paper_means": (0.124, 0.222, 98.5)}
v5["suite_note"] = "표 13·부록 K.3·코드의 데이터 목록은 goal·spatial·libero_10, 표 3 비고는 goal·spatial·object"
R["V5_table13_dtw"] = v5

# ---------------------------------------------------------------- V6 부록 C.3
v6 = {"random_override_25_of_50": wilson(25, 50), "paper_ci": (36.6, 63.4),
      "random_source_behavior_11_of_50": wilson(11, 50)}
k1614 = counts_for(99.6, 1614)
v6["directed_goal_k_candidates_1614"] = k1614
v6["fisher_directed_vs_random_source_behavior(22%)"] = fisher(k1614[0], 1614, 11, 50)
v6["fisher_directed_vs_random_override(50%)"] = fisher(k1614[0], 1614, 25, 50)
v6["diff_pp_same_metric(override)"] = round(99.6 - 50.0, 1)
v6["diff_pp_paper(99.6 vs 22)"] = round(99.6 - 22.0, 1)
v6["n200"] = {"goal": 48, "object": 43, "pooled": (91, 200), "wilson": wilson(91, 200),
              "binom_p_vs_0.5": float(stats.binomtest(91, 200, 0.5).pvalue)}
v6["dest_success_under_random"] = {"goal": "30% (n=100)", "object": "0% (n=100)",
                                   "fisher_goal_30_vs_95": fisher(30, 100, 95, 100)}
R["V6_random_direction"] = v6

# ---------------------------------------------------------------- V7 표 23 용량-반응
t23 = {0.0: (0, 0, 34, 0.360, 0.904), 0.25: (4, 0, 19, 0.475, 0.782), 0.5: (34, 6, 3, 0.705, 0.312),
       0.75: (35, 7, 5, 0.604, 0.154), 1.0: (35, 7, 4, 0.551, 0.147)}
v7 = {}
for a, (src, unan, dsr, cs, cd) in t23.items():
    v7[str(a)] = {"source": wilson(src, 35), "dst_success": wilson(dsr, 35), "unanimous_pairs": f"{unan}/7",
                  "pair_level_wilson": wilson(unan, 7), "cos_src": cs, "cos_dst": cd}
# 순서 경향: Cochran-Armitage(점수 = alpha)
x = np.array(list(t23.keys()))
k = np.array([v[0] for v in t23.values()], float)
n = np.full_like(k, 35.0)
p = k.sum() / n.sum()
T = (k * (x - (n * x).sum() / n.sum())).sum()
VarT = p * (1 - p) * ((n * (x - (n * x).sum() / n.sum()) ** 2).sum())
v7["cochran_armitage_z"] = round(float(T / math.sqrt(VarT)), 2)
v7["cos_src_peak_alpha"] = 0.5
v7["note"] = "35회는 원천 롤아웃을 공유하는 7쌍 × 5회라 독립 표본은 7쌍. 쌍 단위로 보면 0.5에서 6/7"
R["V7_table23_dose"] = v7

# ---------------------------------------------------------------- V8 표 24
t24 = [("goal", 5, 32, 28, 19, 0), ("goal", 5, 128, 28, 29, 4), ("goal", 11, 32, 28, 15, 2), ("goal", 11, 128, 28, 28, 3),
       ("object", 5, 32, 26, 19, 0), ("object", 5, 128, 26, 24, 1), ("object", 11, 32, 26, 13, 0), ("object", 11, 128, 26, 26, 0),
       ("spatial", 5, 32, 24, 16, 1), ("spatial", 5, 128, 24, 26, 2), ("spatial", 11, 32, 24, 8, 0), ("spatial", 11, 128, 24, 28, 0),
       ("10", 5, 32, 27, 11, 0), ("10", 5, 128, 25, 23, 0), ("10", 11, 32, 27, 8, 0), ("10", 11, 128, 25, 21, 0)]
pt = sum(r[4] for r in t24)
mp = sum(r[5] for r in t24)
disjoint = all(wilson(r[4], 30)[1] > wilson(r[5], 30)[2] for r in t24)
mono = all(next(q[4] for q in t24 if q[:3] == (s, L, 128)) > next(q[4] for q in t24 if q[:3] == (s, L, 32))
           for s, L in product(["goal", "object", "spatial", "10"], [5, 11]))
R["V8_table24_sparsity"] = {"per_token_sum": f"{pt}/480", "mean_pool_sum": f"{mp}/480",
                            "per_token_pct": round(100 * pt / 480, 1), "mean_pool_pct": round(100 * mp / 480, 1),
                            "all_cells_wilson_disjoint": disjoint,
                            "min_diff_pp": round(min(100 * (r[4] - r[5]) / 30 for r in t24), 1),
                            "k128_gt_k32_all": mono, "paper": ("314/480", "13/480", 26.7)}

# ---------------------------------------------------------------- V9 표 11·12·17
t11 = {"goal": (93.2, 83.1, 76.1, 8.1), "spatial": (92.8, 90.0, 88.3, 1.9), "object": (87.6, 81.9, 74.7, 2.2), "10": (86.0, 70.3, 46.7, 1.1)}
t17 = {"object": (86.6, 54.6, 9.2), "spatial": (78.2, 51.8, 6.9), "goal": (81.0, 43.8, 8.0), "10": (74.5, 34.5, 5.1)}
R["V9_pooling_tables"] = {
    "table11_means": [round(float(np.mean([v[i] for v in t11.values()])), 3) for i in range(4)],
    "table11_paper": [89.90, 81.32, 71.46, 3.33],
    "table11_deltas": {s: [round(v[i] - v[0], 1) for i in (1, 2, 3)] for s, v in t11.items()},
    "table17_means": [round(float(np.mean([v[i] for v in t17.values()])), 3) for i in range(3)],
    "table17_paper": [80.1, 46.2, 7.3],
    "table17_pt_minus_temporal": {s: round(v[0] - v[1], 1) for s, v in t17.items()},
    "table12_baselines_from_table2": {
        "OFT": round(np.mean([98.8, 99.2, 92.4, 91.2]), 2), "X-VLA": round(np.mean([98.8, 98.8, 95.6, 87.6]), 2),
        "SmolVLA": round(np.mean([74.8, 87.6, 65.6, 41.2]), 2), "GR00T": round(np.mean([93.6, 95.6, 69.2, 77.2]), 2),
        "paper": {"OFT": 95.4, "X-VLA": 95.2, "SmolVLA": 67.3, "GR00T": 83.9}},
}

# ---------------------------------------------------------------- V10 표 2와 부록 H
base = {"goal": 45, "object": 46, "spatial": 44}   # 90.0, 92.0, 88.0% of 50
null = {"goal": 3, "object": 11, "spatial": 31}    # 6.0, 22.0, 62.0%
inj = {"goal": 40, "object": 35, "spatial": 39}    # 80.0, 70.0, 78.0%
v10 = {"recovery_frac": {s: round((inj[s] - null[s]) / (base[s] - null[s]), 3) for s in base},
       "paper_recovery": {"goal": 0.88, "object": 0.69, "spatial": 0.62},
       "fisher_inj_vs_null": {s: fisher(inj[s], 50, null[s], 50) for s in base},
       "paper_p": {"goal": 1.1e-14, "object": 2.6e-6, "spatial": 0.13},
       "fisher_spatial_31of50_vs_275of500": fisher(31, 50, 275, 500), "paper_p_spatial_batch": 0.37}
t2_250 = [93.2, 87.6, 92.8, 86.0, 98.8, 99.2, 92.4, 91.2, 98.8, 98.8, 95.6, 87.6, 74.8, 87.6, 65.6, 41.2, 93.6, 95.6, 69.2, 77.2]
t4_500 = [91.0, 31.6, 92.6, 5.8, 86.4, 56.6, 91.0, 55.0, 89.2, 0.0]
v10["table2_n250_feasible"] = all(counts_for(r, 250) for r in t2_250)
v10["table4_n500_feasible"] = all(counts_for(r, 500) for r in t4_500)
v10["table4_oft_n50_feasible"] = all(counts_for(r, 50) for r in [100.0, 96.0, 98.0, 12.0, 92.0, 58.0])
v10["table4_vs_table2_max_gap_pp"] = max(abs(a - b) for a, b in [(91.0, 87.6), (92.6, 93.2), (86.4, 86.0), (91.0, 92.8),
                                                                 (100.0, 99.2), (98.0, 98.8), (92.0, 92.4),
                                                                 (100.0, 98.8), (94.0, 98.8), (98.0, 95.6), (89.2, 87.6),
                                                                 (93.0, 95.6), (97.0, 93.6), (83.0, 77.2)])
v10["note_spatial_order"] = "4.2절 '22%, 6.0%, 62%'는 object·goal·spatial 순서"
R["V10_null_recovery"] = v10

# ---------------------------------------------------------------- V11 표 8·9
v11 = {"pi05_single_vs_random": fisher(113, 150, 6, 150), "pi05_single_vs_filler": fisher(113, 150, 12, 150),
       "pi05_single_vs_true": fisher(113, 150, 139, 150),
       "smolvla_gap_vs_random": fisher(26, 50, 0, 150), "xvla_gap_vs_random": fisher(50, 90, 3, 90),
       "groot_gap_vs_random": fisher(93, 100, 10, 100), "oft_gap_vs_filler": fisher(8, 30, 6, 30),
       "xvla_L0_pt_sae_vs_raw(54 vs 50 /90)": fisher(54, 90, 50, 90), "paper_p_0.65": 0.65,
       "xvla_L0_pt_sae_vs_meanpool(54 vs 2 /90)": fisher(54, 90, 2, 90), "paper_p_7.5e-19": 7.5e-19,
       "pi05_top32_vs_dense(64 vs 74 /150)": fisher(64, 150, 74, 150),
       "oft_text_2of24_vs_true_24of24": fisher(2, 24, 24, 24)}
R["V11_goal_steering"] = v11

# ---------------------------------------------------------------- V12 부록 H.3
R["V12_phase_alignment"] = {"dtw_51_vs_54": fisher(51, 54, 54, 54), "paper": 0.243,
                            "shuffle_47_vs_54": fisher(47, 54, 54, 54), "paper_shuffle": 0.013,
                            "xvla_48_vs_54": fisher(48, 54, 54, 54), "paper_xvla": 0.027,
                            "counts": {"94.4%": counts_for(94.4, 54), "87.0%": counts_for(87.0, 54), "88.9%": counts_for(88.9, 54),
                                       "83.3%": counts_for(83.3, 54)}}

# ---------------------------------------------------------------- V13 표 25
sh = [38, 45, 40]
R["V13_table25_data_scale"] = {
    "directed_vs_noinj": fisher(54, 54, 1, 54), "directed_vs_shuffled_min": max(fisher(54, 54, s, 54) for s in sh),
    "shuffled_across_fractions_chi2_p": float(stats.chi2_contingency([[s, 54 - s] for s in sh])[1]),
    "wilson_54_of_54": wilson(54, 54), "episodes_pct": [round(100 * e / 1693, 2) for e in (168, 512)]}

# ---------------------------------------------------------------- V14 ANOVA
anova = {"object": (1.27, 10, 209, 0.247, 0.057), "goal": (0.30, 9, 170, 0.973, 0.016), "spatial": (2.20, 5, 54, 0.067, 0.169)}
R["V14_anova"] = {s: {"p": round(float(stats.f.sf(F, a, b)), 3), "paper_p": pp,
                      "eta2": round(F * a / (F * a + b), 3), "paper_eta2": e} for s, (F, a, b, pp, e) in anova.items()}
R["V14_anova"]["v1_F(4,3391)=1.23"] = {"p": round(float(stats.f.sf(1.23, 4, 3391)), 3), "paper_p": 0.247,
                                       "eta2": round(1.23 * 4 / (1.23 * 4 + 3391), 4), "paper_eta2": 0.012}

# ---------------------------------------------------------------- V15 개수
t7 = {"pi05": (71500, 72, 46), "OFT": (70700, 96, 45), "X-VLA": (74500, 120, 55), "SmolVLA": (58000, 146, 60),
      "GR00T": (164700, 87, 39), "ACT": (1870, 0, 0)}
d1 = {"pi05": 18 * 2 * 2, "OFT": 32 * 3, "X-VLA": 24 * 2 * 2 + 24, "SmolVLA": 32 * 2 * 2 + 18, "GR00T": 32 * 2 + 23}
# Hugging Face bag100/action-atlas-<model>/manifest.jsonl (2026-12-26 확인)의 type=sae 행 수와 구성
hf = {"pi05": {"n": 72, "arms": "expert per_token 18, expert mean_pool 18, expert temporal 18, paligemma per_token 18", "k": 64},
      "OFT": {"n": 64, "arms": "per_token 32, temporal 32", "k": 64},
      "X-VLA": {"n": 120, "arms": "per_token 48, mean_pool 48 (libero·simplerenv), temporal 24", "k": 64},
      "SmolVLA": {"n": 128, "arms": "expert·vlm × per_token·mean_pool 각 32", "k": 32},
      "GR00T": {"n": 83, "arms": "per_token 32, mean_pool 32, temporal 19 (dit 16, eagle 3)", "k": 64}}
R["V15_counts"] = {"episodes_sum": sum(v[0] for v in t7.values()), "saes_sum_table7": sum(v[1] for v in t7.values()),
                   "concepts_per_model_sum": sum(v[2] for v in t7.values()), "d1_formula": d1,
                   "d1_matches_table7": {m: d1[m] == t7[m][1] for m in d1}, "hf_manifest": hf,
                   "hf_total": sum(v["n"] for v in hf.values()), "expansion_all_hf": 8}

# ---------------------------------------------------------------- V16 부록 F
R["V16_component"] = {
    "lda_var_sum": round(45.8 + 35.2 + 19.0, 1),
    "ffn_L17_pct": {k: round(100 * v / 16384, 2) for k, v in
                    {"motion": 6606, "object": 2907, "gripper": 2989, "direction": 2223, "spatial": 1151}.items()},
    "ffn_L17_sum": 6606 + 2907 + 2989 + 2223 + 1151,
    "ffn_L0_pct": {k: round(100 * v / 16384, 2) for k, v in {"motion": 4231, "gripper": 998, "object": 3660, "spatial": 1655}.items()},
    "motion_increase": round(6606 / 4231 - 1, 3), "gripper_ratio": round(2989 / 998, 2),
    "groot_dit_L0_dead": round(1 - 3654 / 12288, 3)}

# ---------------------------------------------------------------- V17 배수 서술
nullr = {"pi05": (31.6, 5.8), "OFT": (96.0, 12.0), "X-VLA": (60.0, 10.0), "GR00T": (70.0, 0.0)}
R["V17_ratios"] = {
    "object_over_goal_null": {m: (round(a / b, 2) if b else "inf") for m, (a, b) in nullr.items()},
    "smolvla_metaworld_easy_over_hard": round(82 / 41, 2),
    "smolvla_libero_object_null": 0.0,
    "oracle_ratio": round(0.58 / 0.13, 2), "expert_over_vlm": round(78.6 / 25.6, 2),
    "smolvla_equal_split_mean": round((78.6 + 25.6) / 2, 2),
    "pi05_goal_gap_peak_vs_last": {"paper_14pp(76.4-62.6)": round(76.4 - 62.6, 1), "peak_vs_peak(76.4-66.4)": round(76.4 - 66.4, 1)},
    "v1_smolvla_expert_over_vlm": round(15.8 / 9.0, 2)}

# ---------------------------------------------------------------- V18 v1 대 v7
R["V18_v1_vs_v7"] = [
    {"item": "롤아웃 수", "v1": "394,000+", "v7": "420,000+"},
    {"item": "SAE 수", "v1": ">424", "v7": "520+"},
    {"item": "개념 수", "v1": "82+", "v7": "79 (부록 D.1: 범주별로 세면 82)"},
    {"item": "pi0.5 flow 단계", "v1": "50", "v7": "10"},
    {"item": "pi0.5 null prompt object/goal", "v1": "77.0% / 80.0% (기준 77.4 / 83.3)", "v7": "31.6% / 5.8% (기준 91.0 / 92.6)"},
    {"item": "pi0.5 언어 서술", "v1": "모든 prompt 변형을 무시(ANOVA p=0.247)", "v7": "장면이 모호할 때만 언어가 필요(null에서 goal 5.8%)"},
    {"item": "OFT 교차 과제 override", "v1": "77.9% (cos src>dst)", "v7": "96.4% (tie band 조건부), 77.9%는 tie 포함"},
    {"item": "OFT 목적지 성공", "v1": "~50% (goal), 다른 스위트 기준 근처", "v7": "5.0%"},
    {"item": "X-VLA override", "v1": "99.8% (cos src>dst)", "v7": "99.8% (tie band 조건부), tie 포함 action cosine 39.5%"},
    {"item": "SmolVLA override", "v1": "expert 15.8% 대 VLM 9.0% (MetaWorld 732쌍, 약 2배)",
     "v7": "합산 52.1%, expert 78.6% 대 VLM 25.6% (LIBERO 720, 3.07배)"},
    {"item": "X-VLA 풀링", "v1": "mean-pool 94–100% 대 per-token 92–98%", "v7": "mean-pool 80.4% 대 per-token 50.6%"},
    {"item": "UR10e 실험", "v1": "없음", "v7": "26/26, 18/26, 50/50"},
    {"item": "무작위 방향 대조", "v1": "없음", "v7": "25/50 (50%), n=200에서 45.5%"},
    {"item": "pi0.5 SmolVLA 표 2 기준선", "v1": "pi0.5 goal 91.9, spatial 77.3, 10 62.5", "v7": "93.2, 92.8, 86.0 (n=250)"},
    {"item": "머리글", "v1": "Published as a conference paper at ICLR 2026 (ICLR 양식)", "v7": "NeurIPS 2026"},
]
R["V18_v3_to_v7_abstract"] = "초록 핵심 수치(99.6%, n=1,968, 26/26, 18/26, 50/50, 420,000+, 520+, 79)는 v3–v7에서 같다. v1·v2(본문 동일)에는 UR10e 수치가 없다."

# ---------------------------------------------------------------- V19 표 15 가중치
cols = np.array([[73.1, 53.8, 93.9], [73.2, 55.6, 94.0], [92.7, 75.3, 95.0], [92.4, 75.9, 95.3]])
target = np.array([69.5, 70.3, 86.2, 86.4])
A = np.vstack([cols, np.ones(3)])
b = np.append(target, 1.0)
w, *_ = np.linalg.lstsq(A, b, rcond=None)
R["V19_table15_weights"] = {"weights_goal_long_object": [round(float(x), 3) for x in w],
                            "fit_residual": [round(float(x), 2) for x in (cols @ w - target)],
                            "equal_weight_means": [round(float(x), 2) for x in cols.mean(1)],
                            "as_conditions_of_160": [round(float(x) * 160, 1) for x in w]}

# ---------------------------------------------------------------- V20 그림 7
R["V20_fig7_pairs"] = {"pi05+OFT+SmolVLA(fig7)+X-VLA(t20)+GR00T(t22)": 2520 + 1810 + 140 + 2480 + 6500,
                       "with SmolVLA expert 1,696 (t21)": 2520 + 1810 + 1696 + 2480 + 6500,
                       "with SmolVLA expert+VLM 1,906": 2520 + 1810 + 1696 + 210 + 2480 + 6500, "paper": 15096}

# ---------------------------------------------------------------- V21 표 16
R["V21_table16"] = {s: round(100 * a / b, 2) for s, (a, b) in {"goal": (33, 234), "object": (43, 294), "spatial": (31, 216)}.items()}
R["V21_table16"]["note"] = "표 2는 libero_10 회복 13.5%를 싣고, 표 16의 같은 칸은 '-'"

# ---------------------------------------------------------------- V22 부록 O 잡음 항
# 가정: 잡음 차이 벡터가 원천 행동과 직교. cos(a_src + e, a_src) = |a| / sqrt(|a|^2 + |e|^2)
a = 1.03
R["V22_noise_term"] = {f"err_{e}": round(a / math.sqrt(a * a + e * e), 3) for e in (2.18, 3.73)}
R["V22_noise_term"]["table23_cos_src_alpha1"] = 0.551
R["V22_noise_term"]["note"] = "직교 가정의 상한 근사. 시뮬레이션 표 3·25에는 이 항이 통제되지 않았다고 부록 O가 적는다"
R["V22_noise_term"]["pi05_dst_sr_k"] = counts_for(2.6, 1968)

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=1, default=float)[:200])
print("wrote", OUT)
