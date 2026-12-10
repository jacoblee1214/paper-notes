"""Dynin-Robotics (arXiv:2609.13053 v1) 표 수치 재계산과 검정.

실행: python3 analysis/recompute.py   (numpy, scipy, 수 초)  -> analysis/recompute_results.json

표 값은 논문 v1의 표 2-15를 그대로 옮긴 것이다. 논문에 시행 수가 없는 곳은 "가정"이라고 표시해
가정 시행 수별로 결과를 낸다. 공식 코드는 공개되지 않아 이 스크립트는 코드를 읽지 않는다.
검사 번호: V1-V12 (재계산), K1-K8 (표 사이, 본문, 프로젝트 페이지 일관성).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def feasible(pct, n, dec):
    """pct(소수 dec자리 반올림)가 k/n (정수 k)으로 나올 수 있는가."""
    lo, hi = (pct - 0.5 * 10 ** -dec) * n / 100, (pct + 0.5 * 10 ** -dec) * n / 100
    return math.ceil(lo - 1e-9) <= hi + 1e-9


def r1(x):
    return round(float(x), 1)


# ---------------------------------------------------------------- 표 2 (LIBERO)
T2 = {
    "Diffusion Policy": ([78.5, 87.5, 73.5, 64.8], 76.1),
    "OpenVLA": ([84.7, 88.4, 79.2, 53.7], 76.5),
    "SpatialVLA": ([88.2, 89.9, 78.6, 55.5], 78.1),
    "CoT-VLA": ([87.5, 91.6, 87.6, 69.0], 83.9),
    "pi0-FAST": ([96.4, 96.8, 88.6, 60.2], 85.5),
    "GR00T-N1": ([94.4, 97.6, 93.0, 90.6], 93.9),
    "pi0": ([98.0, 96.8, 94.4, 88.4], 94.4),
    "F1": ([98.2, 97.8, 95.4, 91.3], 95.7),
    "InternVLA-M1": ([98.0, 99.0, 93.8, 92.6], 95.9),
    "Discrete Diffusion VLA": ([97.2, 98.6, 97.4, 92.0], 96.3),
    "pi0.5": ([98.8, 98.2, 98.0, 92.4], 96.9),
    "GR00T-N1.6": ([97.7, 98.5, 97.5, 94.4], 97.0),
    "OpenVLA-OFT": ([97.6, 98.4, 97.9, 94.5], 97.1),
    "X-VLA": ([98.2, 98.6, 97.8, 97.6], 98.1),
    "ABot-M0": ([98.8, 99.8, 99.0, 96.6], 98.6),
    "Cosmos Policy": ([98.1, 100.0, 98.2, 97.6], 98.5),
    "CogVLA": ([98.6, 98.8, 96.6, 95.4], 97.4),
    "LingBot-VA": ([98.5, 99.6, 97.2, 98.5], 98.5),
    "Fast-WAM": ([98.2, 100.0, 97.0, 95.2], 97.6),
    "dVLA": ([97.4, 97.9, 98.2, 92.2], 96.4),
    "WorldVLA": ([87.6, 96.2, 83.4, 60.0], 81.8),
    "RynnVLA-002": ([99.0, 99.8, 96.4, 94.4], 97.4),
    "UD-VLA": ([94.1, 95.7, 91.2, 89.6], 92.7),
    "MMaDA-VLA": ([98.8, 99.8, 98.0, 95.2], 98.0),
    "Dynin-Robotics": ([98.9, 99.8, 97.8, 95.8], 98.1),
}
rows = []
for name, (v, printed) in T2.items():
    m = sum(v) / 4
    rows.append({"model": name, "mean": round(m, 3), "printed": printed,
                 "match": abs(round(m + 1e-9, 1) - printed) < 0.051})
R["V1_table2_avg"] = rows
R["V1_table2_mismatch"] = [r["model"] for r in rows if not r["match"]]
rank = sorted(T2.items(), key=lambda kv: -kv[1][1])
R["V1_table2_rank_by_printed_avg"] = [(k, v[1]) for k, v in rank]
dy = T2["Dynin-Robotics"][0]
R["V1_dynin_suite_rank"] = {s: 1 + sum(1 for k, (v, _) in T2.items() if k != "Dynin-Robotics" and v[i] > dy[i])
                            for i, s in enumerate(["Spatial", "Object", "Goal", "Long"])}

# LIBERO 정수 점검: 스위트당 500회(단일 시행), 1000, 1500(3 시드), 2000, 2500(5 시드)
feas = {}
for n in (500, 1000, 1500, 2000, 2500):
    cnt = tot = 0
    for name, (v, _) in T2.items():
        for x in v:
            tot += 1
            cnt += feasible(x, n, 1)
    feas[n] = [cnt, tot]
R["V8_libero_integer_feasible_by_n"] = feas
R["V8_dynin_libero_feasible"] = {n: [feasible(x, n, 1) for x in dy] for n in (500, 1000, 1500, 2000)}

# ---------------------------------------------------------------- 표 3 (LIBERO-Plus)
T3 = {
    "OpenVLA": ([0.8, 3.5, 23.0, 8.1, 34.8, 15.2, 28.5], 16.3, None),
    "OpenVLA-OFT": ([56.4, 31.9, 79.5, 88.7, 93.3, 75.8, 74.2], 71.4, 69.6),
    "OpenVLA-OFT_w": ([10.4, 38.7, 70.5, 76.8, 93.6, 49.9, 69.9], 58.5, None),
    "OpenVLA-OFT_m": ([55.6, 21.7, 81.0, 92.7, 91.0, 78.6, 68.7], 69.9, None),
    "NORA": ([2.2, 37.0, 65.1, 45.7, 58.6, 12.8, 62.1], 40.5, None),
    "UniVLA": ([1.8, 46.2, 69.6, 69.0, 81.0, 21.2, 31.9], 45.8, 42.9),
    "pi0": ([13.8, 6.0, 58.8, 85.0, 81.4, 79.0, 68.9], 56.1, 53.6),
    "pi0-FAST": ([65.1, 21.6, 61.0, 73.2, 73.2, 74.4, 68.8], 62.5, 61.6),
    "RIPT-VLA": ([55.2, 31.2, 77.6, 88.4, 91.6, 73.5, 74.2], 70.2, 68.4),
    "ABot-M0": ([60.4, 67.9, 86.4, 96.2, 91.6, 86.4, 82.6], 81.6, 80.5),
    "WorldVLA": ([0.1, 27.9, 41.6, 43.7, 17.1, 10.9, 38.0], 25.6, None),
    "Dynin-Robotics": ([59.8, 48.2, 85.0, 83.5, 84.6, 78.2, 71.8], 73.0, 73.0),
}
rows = []
for name, (v, printed, page) in T3.items():
    m = sum(v) / 7
    rows.append({"model": name, "mean": round(m, 3), "printed": printed, "project_page": page,
                 "match": abs(round(m + 1e-9, 1) - printed) < 0.051})
R["V2_table3_avg"] = rows
R["V2_table3_mismatch"] = [r["model"] for r in rows if not r["match"]]
dy3 = T3["Dynin-Robotics"][0]
cats = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
R["K1_dynin_vs_abot_gap"] = {c: round(a - b, 1) for c, a, b in zip(cats, T3["ABot-M0"][0], dy3)}
R["K1_dynin_vs_ooft_diff"] = {c: round(b - a, 1) for c, a, b in zip(cats, T3["OpenVLA-OFT"][0], dy3)}
R["K1_dynin_wins_vs_ooft"] = sum(1 for b, a in zip(dy3, T3["OpenVLA-OFT"][0]) if b > a)
R["K1_page_vs_paper_avg_diff"] = {r["model"]: round(r["printed"] - r["project_page"], 1)
                                  for r in rows if r["project_page"] is not None}
# 프로젝트 페이지 값이 가중 평균인 가능성: 공개 값이 없어 확인 불가. 단순 평균과의 차이만 기록

# ---------------------------------------------------------------- 표 5 (실로봇)
T5 = {
    "pi0.5": [96.5, 83.5, 63.5, 64.0, 76.9],
    "GR00T-N1.6": [91.0, 78.0, 59.5, 63.5, 73.0],
    "Cosmos Policy": [98.0, 87.0, 67.5, 42.0, 73.6],
    "Mimic-Video": [96.5, 84.5, 64.0, 39.5, 71.1],
    "Dynin-Robotics": [97.5, 85.5, 62.0, 68.5, 78.4],
}
conds = ["Fruit PnP", "Cube Sort", "Cube Stack", "Color-Ordered Stack"]
rows = []
for name, v in T5.items():
    m = sum(v[:4]) / 4
    rows.append({"model": name, "mean": round(m, 3), "printed": v[4], "match": abs(round(m + 1e-9, 1) - v[4]) < 0.051})
R["V3_table5_avg"] = rows
R["V3_text_diffs_vs_pi05"] = {c: round(a - b, 1) for c, a, b in zip(conds, T5["Dynin-Robotics"], T5["pi0.5"])}
R["V3_avg_adv"] = round(sum(T5["Dynin-Robotics"][:4]) / 4 - sum(T5["pi0.5"][:4]) / 4, 3)
R["V8_table5_granularity"] = {n: all(feasible(x, n, 1) for v in T5.values() for x in v[:4]) for n in (20, 40, 50, 100, 200, 400)}
R["V8_table5_min_n"] = next(n for n in range(1, 2001) if all(feasible(x, n, 1) for v in T5.values() for x in v[:4]))
# 가정 n = 200 (표 5 값이 0.5 단위이므로 단일 시행 집합이면 200이 최소)
sig = {}
for n in (50, 100, 200, 400):
    d = {}
    for c_i, c in enumerate(conds):
        k_d = round(T5["Dynin-Robotics"][c_i] * n / 100)
        for other in ("pi0.5", "GR00T-N1.6", "Cosmos Policy", "Mimic-Video"):
            k_o = round(T5[other][c_i] * n / 100)
            d[f"{c}|vs {other}"] = [k_d, k_o, round(fisher(k_d, n, k_o, n), 4)]
    # 네 조건 합산 (평균과 같은 가중)
    for other in ("pi0.5", "GR00T-N1.6", "Cosmos Policy", "Mimic-Video"):
        k_d = round(sum(T5["Dynin-Robotics"][:4]) * n / 100)
        k_o = round(sum(T5[other][:4]) * n / 100)
        d[f"pooled|vs {other}"] = [k_d, k_o, round(fisher(k_d, 4 * n, k_o, 4 * n), 4)]
    sig[str(n)] = d
R["V3_fisher_by_assumed_n"] = sig
R["V3_wilson_n200"] = {name: [wilson(round(x * 2), 200) for x in v[:4]] for name, v in T5.items()}
# 비디오 기반 정책의 Color-Ordered 하락 (Cube Stack 대비 지정 순서)
R["V3_order_drop"] = {name: round(v[3] - v[2], 1) for name, v in T5.items()}

# ---------------------------------------------------------------- 표 4 (지시문 민감도)
T4 = {("Mimic-Video", "InsertFlower"): (0.18, 0.28, +0.10, 0.58, 0.63, +0.05),
      ("Mimic-Video", "SelectFruit"): (0.08, 0.10, +0.02, 0.53, 0.53, 0.00),
      ("pi0.5", "InsertFlower"): (0.32, 0.16, -0.16, 0.65, 0.57, -0.08),
      ("pi0.5", "SelectFruit"): (0.64, 0.34, -0.30, 0.82, 0.53, -0.29)}
rows = []
for (m, t), (o, rn, d, po, pr, dp) in T4.items():
    n = 50  # 가정: 값이 모두 0.02 단위
    ko, kr = round(o * n), round(rn * n)
    rows.append({"model": m, "task": t, "delta_ok": abs((rn - o) - d) < 1e-9, "prog_delta_ok": abs((pr - po) - dp) < 1e-9,
                 "n_assumed": n, "ko": ko, "kr": kr,
                 "fisher_p": round(fisher(ko, n, kr, n), 4),
                 "wilson_orig": wilson(ko, n), "wilson_rand": wilson(kr, n)})
R["V4_table4"] = rows
R["V8_table4_min_n"] = next(n for n in range(1, 500) if all(feasible(x * 100, n, 2) for t in T4.values() for x in t[:2]))

# ---------------------------------------------------------------- 표 6, 7
R["K2_table6_vs_7_dynin_wm"] = {"T6": [20.79, 0.573, 0.299], "T7": [20.7941, 0.5731, 0.2994],
                                "consistent": round(20.7941, 2) == 20.79 and round(0.5731, 3) == 0.573 and round(0.2994, 3) == 0.299}
R["K2_persistence_gap"] = {"PSNR": round(31.07 - 20.79, 2), "SSIM": round(0.953 - 0.573, 3), "LPIPS": round(0.299 - 0.013, 3),
                           "lpips_ratio": round(0.299 / 0.013, 1)}

# ---------------------------------------------------------------- 표 8, 9, 14 (처리량)
base_tps, bl7_tps, bl35_tps = 9.221, 91.236, 268.834
R["V6_speedups"] = {"BL7": round(bl7_tps / base_tps, 3), "BL35": round(bl35_tps / base_tps, 3)}
lat = {"base": 3795.7, "BL7": 383.6, "BL35": 130.2}
evals = {"base": 35.00, "BL7": 5.14, "BL35": 1.73}
R["V6_tps_from_latency"] = {k: round(35 / (lat[k] / 1000), 3) for k in lat}   # 35 토큰 / 질의 지연
R["V6_tpf"] = {k: round(35 / evals[k], 2) for k in evals}
R["V6_amortized_ms"] = {k: round(lat[k] / 5, 2) for k in lat}
R["V6_ms_per_eval"] = {k: round(lat[k] / evals[k], 1) for k in lat}
R["V6_speedup_decomposition"] = {
    "fewer_evals_BL7": round(35 / 5.14, 2), "per_eval_BL7": round((3795.7 / 35) / (383.6 / 5.14), 2),
    "fewer_evals_BL35": round(35 / 1.73, 2), "per_eval_BL35": round((3795.7 / 35) / (130.2 / 1.73), 2)}
R["V6_vs_baselines_BL35"] = {"pi0.5": round(bl35_tps / 7.351, 1), "OpenVLA-OFT": round(bl35_tps / 19.114, 1),
                             "base_vs_pi0.5": round(base_tps / 7.351, 2)}
R["V6_token_error_pct"] = {"base": round(100 - 99.7545, 4), "BL7": round(100 - 99.8214, 4), "BL35": round(100 - 99.4643, 4)}
# 질의 지연 130 ms는 한 청크(5행동) 시간. 15 Hz 제어(66.7 ms)와 비교
R["V6_control_period_ms_15hz"] = round(1000 / 15, 1)
# 모델 크기 추정: Dynin-Omni 가중치 파일 합(GitHub/HF 메타데이터의 크기) / 2 byte
omni_bytes = 4962027000 + 4932693832 + 4999819560 + 1337983360
R["V6_omni_params_est_B"] = round(omni_bytes / 2 / 1e9, 2)
R["V6_omni_bf16_GB"] = round(omni_bytes / 1e9, 2)
flop_full = 2 * (omni_bytes / 2) * 2048
R["V6_flops_full_context_TFLOP"] = round(flop_full / 1e12, 1)
R["V6_effective_TFLOPs_base_per_eval_if_full"] = round(flop_full / 1e12 / (lat["base"] / 35 / 1000), 0)
# Table 14 성공률의 SD: 시드 수 가정(3)으로 Welch
ms = {"base": (97.8, 0.4), "BL7": (97.7, 0.2), "BL35": (97.2, 0.4)}
w = {}
for a, b in (("base", "BL7"), ("base", "BL35")):
    for ns in (3, 5):
        (m1, s1), (m2, s2) = ms[a], ms[b]
        t = stats.ttest_ind_from_stats(m1, s1, ns, m2, s2, ns, equal_var=False)
        w[f"{a}-{b}|seeds={ns}"] = [round(float(t.statistic), 2), round(float(t.pvalue), 3)]
R["V6_table14_welch_assumed_seeds"] = w

# ---------------------------------------------------------------- 표 11, 12, 13, 15 산술
T11 = {"Policy Only": (47.15, 33.88, 13.27), "+ WM": (46.01, 39.54, 6.47), "+ TU": (49.38, 45.29, 4.09), "All": (49.61, 47.28, 2.33)}
R["V7_table11_gap_ok"] = {k: round(i - o, 2) == g for k, (i, o, g) in T11.items()}
R["V7_table11_text_deltas"] = {"ID_all_vs_policy": round(49.61 - 47.15, 2), "OOD_all_vs_policy": round(47.28 - 33.88, 2),
                               "WM_OOD": round(39.54 - 33.88, 2), "WM_ID": round(46.01 - 47.15, 2),
                               "GP_OOD": round(47.28 - 45.29, 2), "GP_ID": round(49.61 - 49.38, 2)}
T12 = {"a": (45.8, 41.4, 4.4, 9.238), "b": (46.4, 40.5, 5.9, 8.805), "c": (45.6, 38.2, 7.4, 9.208),
       "d": (46.3, 42.0, 4.3, 4.904), "e": (49.6, 47.3, 2.3, 8.709), "f": (48.9, 47.7, 1.2, 4.828)}
R["V7_table12_gap_ok"] = {k: round(i - o, 1) == g for k, (i, o, g, _) in T12.items()}
R["V7_table12_text"] = {"c_vs_a_OOD": round(41.4 - 38.2, 1), "e_vs_a_ID": round(49.6 - 45.8, 1), "e_vs_a_OOD": round(47.3 - 41.4, 1),
                        "e_tps_drop_pct": round(100 * (1 - 8.709 / 9.238), 2),
                        "f_vs_e_tps_drop_pct": round(100 * (1 - 4.828 / 8.709), 1),
                        "f_vs_e_OOD": round(47.7 - 47.3, 1), "f_vs_e_ID": round(48.9 - 49.6, 1),
                        "d_tps_vs_a_pct": round(100 * (1 - 4.904 / 9.238), 1)}
page12 = {"a": (45.8, 41.4, 4.4), "b": (46.4, 40.5, 5.9), "c": (45.6, 38.2, 7.1), "d": (46.3, 42.0, 4.3), "e": (49.6, 47.2, 2.4), "f": (48.9, 47.7, 1.4)}
R["K3_project_page_table12_diff"] = {k: {"paper_gap_from_cells": round(T12[k][0] - T12[k][1], 1), "paper_printed_gap": T12[k][2],
                                          "page_cells": page12[k][:2], "page_printed_gap": page12[k][2],
                                          "page_gap_from_cells": round(page12[k][0] - page12[k][1], 1)} for k in T12}
# 표 11 = 표 12(e) = 표 13(32) = 표 15(1.0x) = 표 10 의 같은 칸
R["K4_same_cell_reuse"] = {"T10_pretrained": (49.61, 47.28), "T11_All": (49.61, 47.28), "T12_e": (49.6, 47.3),
                           "T13_B32": (49.61, 47.28), "T15_alpha1": (49.61, 47.28)}
R["V9_table15_gap"] = {"0.5x": round(49.42 - 45.91, 2), "1.0x": round(49.61 - 47.28, 2), "2.0x": round(38.05 - 36.70, 2)}
R["V9_table15_dID_vs_1x"] = {"0.5x": round(49.42 - 49.61, 2), "2.0x": round(38.05 - 49.61, 2)}
R["V9_table13_dID_vs_32"] = {"16": round(27.84 - 49.61, 2), "64": round(32.90 - 49.61, 2)}
# 양자화 바닥: 균일 B 구간의 구간 중심 복원, 균등 분포 가정 시 정규화 [-1,1] 에서 평균 절대 오차 = 1/(2B)
R["V9_quant_floor_MAE_uniform"] = {str(b): round(1 / (2 * b), 4) for b in (16, 32, 64, 256)}
R["V9_table13_reported_MAE"] = {"16": 0.09, "32": 0.02, "64": 0.05}
R["V9_table13_floor_ratio"] = {str(b): round(m / (1 / (2 * b)), 1) for b, m in ((16, 0.09), (32, 0.02), (64, 0.05))}

# ---------------------------------------------------------------- 학습 설정 산술
R["V10_training"] = {
    "updates": 21.8 + 5.8, "micro_steps_k": round((21.8 + 5.8) * 8, 1), "lanes": 8, "ranks": 8 * 4,
    "avg_transitions_per_trajectory": round(65217081 / 1332985, 2),
    "datasets_fig7_c": 1 + 2 + 9 + 32 + 1 + 3, "datasets_fig7_d": 36 + 11 + 1, "datasets_fig7_e": 1 + 1 + 6 + 5 + 22 + 1 + 2 + 8 + 1 + 1,
    "fig7a_policy_wm_sum": round(36.9 + 10.6 + 8.4 + 5.6 + 3.7 + 3.6 + 31.2, 2),
    "fig7a_tu_gp_sum": round(73.8 + 7.2 + 0.84 + 1.2 + 0.19 + 6.7 + 10.0, 2),
    "fig7b_single_arm_datasets": round(100 * 40 / 48, 1), "fig7b_mobile_datasets": round(100 * 4 / 48, 1),
    "stage1_weights": [1, 0.2, 0.05, 0.2], "stage1_weight_sum": round(1 + 0.2 + 0.05 + 0.2, 2),
    "stage2_exposure_sum": {"WM": 0.8 + 0.2, "TU": 0.75 + 0.2 + 0.05, "All": 0.65 + 0.2 + 0.05 + 0.10},
}

# ---------------------------------------------------------------- VLABench 정수 복원
def min_common_n(vals, dec=2, upper=20000):
    for n in range(1, upper + 1):
        if all(feasible(v, n, dec) for v in vals):
            return n
    return None


R["V8_vlabench_min_n"] = {
    "T11_ID": min_common_n([49.61, 47.15, 46.01, 49.38]),
    "T11_OOD": min_common_n([47.28, 33.88, 39.54, 45.29]),
    "T13_ID": min_common_n([27.84, 49.61, 32.90]),
    "T15_ID": min_common_n([49.42, 49.61, 38.05]),
    "T10_ID": min_common_n([3.26, 49.61]),
    "each_ID_cell": {str(v): min_common_n([v]) for v in (49.61, 47.15, 46.01, 49.38, 3.26, 27.84, 32.90, 49.42, 38.05)},
    "T12_one_decimal_ID_n50": [feasible(v, 50, 1) for v in (45.8, 46.4, 45.6, 46.3, 49.6, 48.9)],
}

# ---------------------------------------------------------------- 가정 시행 수별 Fisher (표 10-15 핵심 대비)
def contrast(p1, p2, n):
    k1, k2 = round(p1 * n / 100), round(p2 * n / 100)
    return round(fisher(k1, n, k2, n), 4)


pairs = {
    "T10 ID 49.61 vs 3.26": (49.61, 3.26, "ID"),
    "T10 OOD 47.28 vs 0.70": (47.28, 0.70, "OOD"),
    "T11 ID All 49.61 vs PolicyOnly 47.15": (49.61, 47.15, "ID"),
    "T11 OOD All 47.28 vs PolicyOnly 33.88": (47.28, 33.88, "OOD"),
    "T11 OOD +WM 39.54 vs PolicyOnly 33.88": (39.54, 33.88, "OOD"),
    "T11 OOD +TU 45.29 vs +WM 39.54": (45.29, 39.54, "OOD"),
    "T11 OOD All 47.28 vs +TU 45.29": (47.28, 45.29, "OOD"),
    "T12 ID (e) 49.6 vs (a) 45.8": (49.6, 45.8, "ID"),
    "T12 OOD (e) 47.3 vs (a) 41.4": (47.3, 41.4, "OOD"),
    "T12 OOD (c) 38.2 vs (a) 41.4": (38.2, 41.4, "OOD"),
    "T12 OOD (f) 47.7 vs (e) 47.3": (47.7, 47.3, "OOD"),
    "T13 ID B=32 49.61 vs B=64 32.90": (49.61, 32.90, "ID"),
    "T15 ID alpha=1 49.61 vs 0.5 49.42": (49.61, 49.42, "ID"),
    "T15 OOD alpha=1 47.28 vs 0.5 45.91": (47.28, 45.91, "OOD"),
    "T15 ID alpha=1 49.61 vs 2 38.05": (49.61, 38.05, "ID"),
}
sc = {}
for label, (p1, p2, kind) in pairs.items():
    sc[label] = {}
    for n in (50, 100, 200, 500, 1000, 2200):
        nn = n if kind == "ID" else 2 * n   # OOD는 두 트랙 평균: 같은 시행 수의 두 트랙을 합친 것으로 가정
        sc[label][str(n)] = contrast(p1, p2, nn)
R["V11_fisher_by_assumed_n_per_cell"] = sc
# 최소검출효과(80% 검정력, 양측 5%, 정규근사): p=0.47 부근 이항
def mde(n, p=0.47):
    return round(100 * (1.96 + 0.84) * math.sqrt(2 * p * (1 - p) / n), 1)
R["V11_mde_pp_80pct_power"] = {str(n): mde(n) for n in (50, 100, 200, 500, 1000, 2200)}
R["V11_mde_pp_real_world_p0.7"] = {str(n): mde(n, 0.7) for n in (20, 50, 100, 200)}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
print("table2 mismatch:", R["V1_table2_mismatch"], "| table3 mismatch:", R["V2_table3_mismatch"])
