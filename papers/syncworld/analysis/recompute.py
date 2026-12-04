"""SyncWorld (arXiv:2609.09155 v1) 표 수치 재계산과 일관성 검사. numpy, scipy만 쓰고 1초 안에 끝난다.

실행: python3 analysis/recompute.py   → analysis/recompute_results.json

항목 이름: V = 재계산, K = 본문·표·부록 사이 일관성 검사. 논문 값은 모두 논문 표에서 옮긴 것이다(표 번호는 주석).
논문에 없는 시행 수는 가정이라고 결과 문장에 밝힌다(정책 개선 표는 과제당 50회, 본문 4.4절).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
res = {}

# ---------------------------------------------------------------- 논문 표 값
# 표 1: 방법별 [PSNR, SSIM, LPIPS, FID] x (LIBERO, ManiSkill, Real)
T1 = {
    "IRASim": [[23.5, 0.876, 0.149, 19.9], [21.8, 0.755, 0.188, 29.4], [24.2, 0.826, 0.165, 31.2]],
    "WorldGym": [[24.1, 0.882, 0.142, 17.4], [22.2, 0.764, 0.183, 27.6], [24.6, 0.845, 0.154, 24.4]],
    "Ctrl-World": [[24.8, 0.892, 0.137, 16.5], [22.6, 0.770, 0.178, 26.5], [25.2, 0.856, 0.142, 22.8]],
    "SyncWorld w/o Calib": [[27.9, 0.933, 0.049, 8.7], [26.0, 0.845, 0.071, 14.0], [28.8, 0.934, 0.042, 5.9]],
    "SyncWorld w/ Calib": [[28.3, 0.935, 0.035, 7.0], [27.0, 0.870, 0.049, 9.7], [29.2, 0.936, 0.039, 5.5]],
}
# 표 4 (절제), 표 9 (증강 확률)
T4 = {
    "SyncWorld": [[27.9, 0.933, 0.049, 8.7], [26.0, 0.845, 0.071, 14.0], [28.8, 0.934, 0.042, 5.9]],
    "(-) Calib.": [[25.0, 0.895, 0.134, 15.6], [23.2, 0.777, 0.174, 25.7], [26.7, 0.872, 0.128, 18.2]],
    "(-) Distill.": [[24.2, 0.885, 0.148, 17.8], [22.5, 0.758, 0.192, 27.3], [26.0, 0.859, 0.142, 20.1]],
}
T9 = {
    "SyncWorld (p=0.6)": [[28.3, 0.935, 0.035, 7.0], [27.0, 0.870, 0.049, 9.7], [29.2, 0.936, 0.039, 5.5]],
    "Aug 0.0": [[26.6, 0.920, 0.055, 8.2], [24.1, 0.848, 0.088, 10.9], [27.4, 0.920, 0.050, 6.2]],
    "Aug 0.3": [[27.5, 0.927, 0.041, 8.0], [26.0, 0.861, 0.059, 11.1], [28.3, 0.929, 0.040, 5.7]],
    "Aug 0.9": [[26.7, 0.917, 0.053, 8.6], [26.0, 0.860, 0.060, 10.9], [28.0, 0.922, 0.045, 6.4]],
}
# 표 2 (Met3R, 낮을수록 좋음): LIBERO, ManiSkill, Real, 보고된 Avg
T2 = {
    "IRASim": ([0.579, 0.633, 0.468], 0.560),
    "WorldGym": ([0.583, 0.632, 0.515], 0.577),
    "Ctrl-World": ([0.559, 0.642, 0.494], 0.565),
    "SyncWorld w/o Calib.": ([0.545, 0.607, 0.474], 0.542),
    "SyncWorld w/ Calib.": ([0.540, 0.602, 0.473], 0.538),
    "Oracle": ([0.515, 0.594, 0.459], 0.523),
}
T5 = {
    "SyncWorld": ([0.545, 0.607, 0.474], 0.542),
    "(-) Calib.": ([0.560, 0.643, 0.496], 0.566),
    "(-) Distill.": ([0.569, 0.649, 0.504], 0.574),
    "Oracle": ([0.515, 0.594, 0.459], 0.523),
}
# 표 3, 표 8: 성공률 (과제당 50회, 본문 4.4절)
N_EP = 50
T3 = {  # 과제: [baseline, w/o Calib, w/ Calib, oracle]
    "BBQ Sauce": [0.52, 0.54, 0.58, 0.60],
    "Orange Juice": [0.56, 0.68, 0.72, 0.80],
    "Black Bowl": [0.48, 0.58, 0.60, 0.66],
}
T8 = {  # 과제: [baseline, SyncWorld(변형 미표기), oracle]
    "Alphabet Soup": [0.58, 0.58, 0.62],
    "Ketchup": [0.80, 0.72, 0.74],
    "Put Cream Cheese": [0.34, 0.34, 0.30],
}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


# ---------------------------------------------------------------- V1: 표 2·5 평균 열
v1 = {}
for tab, name in ((T2, "table2"), (T5, "table5")):
    rows = {}
    for k, (vals, rep) in tab.items():
        m = float(np.mean(vals))
        rows[k] = {"recomputed_mean": round(m, 4), "reported": rep, "abs_diff": round(abs(m - rep), 4)}
    v1[name] = rows
res["V1_met3r_avg_columns"] = v1

# ---------------------------------------------------------------- V2: 표 사이 동일성 (표 1 ↔ 4 ↔ 9, 표 2 ↔ 5)
res["V2_cross_table_identity"] = {
    "table4_SyncWorld_equals_table1_wo_calib": T4["SyncWorld"] == T1["SyncWorld w/o Calib"],
    "table9_SyncWorld_equals_table1_w_calib": T9["SyncWorld (p=0.6)"] == T1["SyncWorld w/ Calib"],
    "table5_SyncWorld_equals_table2_wo_calib": T5["SyncWorld"][0] == T2["SyncWorld w/o Calib."][0],
    "table5_oracle_equals_table2_oracle": T5["Oracle"][0] == T2["Oracle"][0],
}

# ---------------------------------------------------------------- V3: 표 1 개선량과 보정 효과
names = ["LIBERO", "ManiSkill", "Real"]
mets = ["PSNR", "SSIM", "LPIPS", "FID"]
v3 = {"gain_vs_best_baseline(Ctrl-World)": {}, "calib_effect_w_vs_wo": {}}
for di, d in enumerate(names):
    g, c = {}, {}
    for mi, m in enumerate(mets):
        base = T1["Ctrl-World"][di][mi]
        wo = T1["SyncWorld w/o Calib"][di][mi]
        w = T1["SyncWorld w/ Calib"][di][mi]
        g[m] = {"wo_calib_abs": round(wo - base, 4), "wo_calib_rel_pct": round(100 * (wo - base) / base, 1)}
        c[m] = {"abs": round(w - wo, 4), "rel_pct_of_wo": round(100 * (w - wo) / wo, 1)}
    v3["gain_vs_best_baseline(Ctrl-World)"][d] = g
    v3["calib_effect_w_vs_wo"][d] = c
res["V3_table1_gains"] = v3

# 표 1에서 "SyncWorld가 모든 칸에서 최고"인지, 세 기준선 중 최고 기준선이 Ctrl-World인지
best_ok = True
ctrl_best = True
for di in range(3):
    for mi, m in enumerate(mets):
        vals = {k: T1[k][di][mi] for k in ("IRASim", "WorldGym", "Ctrl-World")}
        better = max if m in ("PSNR", "SSIM") else min
        if better(vals.values()) != vals["Ctrl-World"]:
            ctrl_best = False
        sw = T1["SyncWorld w/o Calib"][di][mi]
        if better(list(vals.values()) + [sw]) != sw:
            best_ok = False
res["V3_table1_gains"]["syncworld_wo_best_in_all_12_cells"] = best_ok
res["V3_table1_gains"]["best_baseline_is_ctrlworld_in_all_12_cells"] = ctrl_best

# ---------------------------------------------------------------- V4: 표 4 절제 vs 기준선, 순서
v4 = {}
for di, d in enumerate(names):
    row = {}
    for mi, m in enumerate(mets):
        base = T1["Ctrl-World"][di][mi]
        calib = T4["(-) Calib."][di][mi]
        dist = T4["(-) Distill."][di][mi]
        better = (lambda a, b: a > b) if m in ("PSNR", "SSIM") else (lambda a, b: a < b)
        row[m] = {
            "calib_ablated_vs_ctrlworld": round(calib - base, 4),
            "distill_ablated_vs_ctrlworld": round(dist - base, 4),
            "distill_ablated_worse_than_calib_ablated": bool(better(calib, dist)),
            "distill_ablated_worse_than_ctrlworld": bool(better(base, dist)),
        }
    v4[d] = row
res["V4_table4_ablation_vs_baseline"] = v4
res["V4_table4_ablation_vs_baseline"]["count_cells_distill_ablated_worse_than_calib_ablated_of_12"] = sum(
    v4[d][m]["distill_ablated_worse_than_calib_ablated"] for d in names for m in mets)
res["V4_table4_ablation_vs_baseline"]["count_cells_distill_ablated_worse_than_ctrlworld_of_12"] = sum(
    v4[d][m]["distill_ablated_worse_than_ctrlworld"] for d in names for m in mets)

# ---------------------------------------------------------------- V5: 증강 확률 (표 9)
v5 = {"default_best_cells_of_12": 0, "details": {}}
for di, d in enumerate(names):
    for mi, m in enumerate(mets):
        vals = {k: T9[k][di][mi] for k in T9}
        best = (max if m in ("PSNR", "SSIM") else min)(vals.values())
        if vals["SyncWorld (p=0.6)"] == best:
            v5["default_best_cells_of_12"] += 1
        v5["details"][f"{d}-{m}"] = vals
# 증강 0.0 → 0.6 효과 vs 테스트 보정 효과 (PSNR, dB)
v5["psnr_aug0_to_default"] = {d: round(T9["SyncWorld (p=0.6)"][i][0] - T9["Aug 0.0"][i][0], 2) for i, d in enumerate(names)}
v5["psnr_calib_test_time_effect"] = {d: round(T1["SyncWorld w/ Calib"][i][0] - T1["SyncWorld w/o Calib"][i][0], 2) for i, d in enumerate(names)}
res["V5_table9_augmentation"] = v5

# ---------------------------------------------------------------- V6: Met3R 해석 (표 2)
v6 = {}
order_ok = {}
for di, d in enumerate(names):
    base_vals = {k: T2[k][0][di] for k in ("IRASim", "WorldGym", "Ctrl-World")}
    sw_wo = T2["SyncWorld w/o Calib."][0][di]
    sw_w = T2["SyncWorld w/ Calib."][0][di]
    orc = T2["Oracle"][0][di]
    best_base = min(base_vals.values())
    order_ok[d] = {"syncworld_lower_than_all_baselines": bool(sw_wo < best_base and sw_w < best_base),
                   "best_baseline": min(base_vals, key=base_vals.get), "best_baseline_value": best_base,
                   "sw_wo": sw_wo, "sw_w": sw_w, "oracle": orc}
    v6[d] = {"fraction_of_gap_closed_wo": round((best_base - sw_wo) / (best_base - orc), 3),
             "fraction_of_gap_closed_w": round((best_base - sw_w) / (best_base - orc), 3),
             "gap_between_baselines_max_min": round(max(base_vals.values()) - min(base_vals.values()), 3),
             "sw_minus_oracle": round(sw_w - orc, 3)}
res["V6_met3r_interpretation"] = {"per_domain": v6, "ordering": order_ok}
avg_gap = {k: round(T2[k][1] - T2["Oracle"][1], 3) for k in T2}
res["V6_met3r_interpretation"]["avg_minus_oracle"] = avg_gap

# ---------------------------------------------------------------- V7: 정책 개선 (표 3, 표 8), 정수성, 구간, 검정
def k_of(p):
    k = p * N_EP
    return k, abs(k - round(k)) < 1e-9


v7 = {"integer_check": {}, "table3": {}, "table8": {}, "pooled": {}}
for tab in (T3, T8):
    for t, vals in tab.items():
        v7["integer_check"][t] = [k_of(p)[1] for p in vals]
res_t3 = {}
for t, (b, wo, w, o) in T3.items():
    kb, kwo, kw, ko = (round(x * N_EP) for x in (b, wo, w, o))
    res_t3[t] = {
        "k": {"baseline": kb, "wo": kwo, "w": kw, "oracle": ko},
        "wilson95": {"baseline": wilson(kb, N_EP), "wo": wilson(kwo, N_EP), "w": wilson(kw, N_EP), "oracle": wilson(ko, N_EP)},
        "fisher_p_w_vs_baseline": round(stats.fisher_exact([[kw, N_EP - kw], [kb, N_EP - kb]])[1], 3),
        "fisher_p_wo_vs_baseline": round(stats.fisher_exact([[kwo, N_EP - kwo], [kb, N_EP - kb]])[1], 3),
        "fisher_p_oracle_vs_baseline": round(stats.fisher_exact([[ko, N_EP - ko], [kb, N_EP - kb]])[1], 3),
        "fisher_p_w_vs_wo": round(stats.fisher_exact([[kw, N_EP - kw], [kwo, N_EP - kwo]])[1], 3),
        "fisher_p_oracle_vs_w": round(stats.fisher_exact([[ko, N_EP - ko], [kw, N_EP - kw]])[1], 3),
        "gain_w": round(w - b, 2), "gain_oracle": round(o - b, 2),
        "fraction_of_oracle_gain_recovered_w": round((w - b) / (o - b), 2),
        "fraction_of_oracle_gain_recovered_wo": round((wo - b) / (o - b), 2),
    }
v7["table3"] = res_t3
res_t8 = {}
for t, (b, s, o) in T8.items():
    kb, ks, ko = (round(x * N_EP) for x in (b, s, o))
    res_t8[t] = {
        "k": {"baseline": kb, "syncworld": ks, "oracle": ko},
        "wilson95": {"baseline": wilson(kb, N_EP), "syncworld": wilson(ks, N_EP), "oracle": wilson(ko, N_EP)},
        "fisher_p_syncworld_vs_baseline": round(stats.fisher_exact([[ks, N_EP - ks], [kb, N_EP - kb]])[1], 3),
        "fisher_p_oracle_vs_baseline": round(stats.fisher_exact([[ko, N_EP - ko], [kb, N_EP - kb]])[1], 3),
        "gain_syncworld": round(s - b, 2), "gain_oracle": round(o - b, 2),
    }
v7["table8"] = res_t8
# 여섯 과제 합산 (SyncWorld = 표 3은 w/ Calib, 표 8은 변형 미표기 열 그대로)
kb_all = sum(round(T3[t][0] * N_EP) for t in T3) + sum(round(T8[t][0] * N_EP) for t in T8)
ks_all = sum(round(T3[t][2] * N_EP) for t in T3) + sum(round(T8[t][1] * N_EP) for t in T8)
ko_all = sum(round(T3[t][3] * N_EP) for t in T3) + sum(round(T8[t][2] * N_EP) for t in T8)
n_all = 6 * N_EP
v7["pooled"] = {
    "n_per_arm": n_all, "k_baseline": kb_all, "k_syncworld": ks_all, "k_oracle": ko_all,
    "rate_baseline": round(kb_all / n_all, 4), "rate_syncworld": round(ks_all / n_all, 4), "rate_oracle": round(ko_all / n_all, 4),
    "fisher_p_syncworld_vs_baseline": round(stats.fisher_exact([[ks_all, n_all - ks_all], [kb_all, n_all - kb_all]])[1], 3),
    "fisher_p_oracle_vs_baseline": round(stats.fisher_exact([[ko_all, n_all - ko_all], [kb_all, n_all - kb_all]])[1], 3),
    "wilson95_syncworld": wilson(ks_all, n_all), "wilson95_baseline": wilson(kb_all, n_all),
    "note": "과제 6개(표 3의 3개 + 표 8의 3개) 합산, 과제당 50회 가정. 과제가 층이라 단순 합산은 참고용. 표 3 과제는 오라클 이득으로 골랐다.",
}
# 표 3 세 과제만: 과제 층화 Mantel-Haenszel 대신 단순 합산
kb3 = sum(round(T3[t][0] * N_EP) for t in T3); kw3 = sum(round(T3[t][2] * N_EP) for t in T3)
kwo3 = sum(round(T3[t][1] * N_EP) for t in T3); ko3 = sum(round(T3[t][3] * N_EP) for t in T3)
v7["table3_pooled"] = {
    "n": 3 * N_EP, "k_baseline": kb3, "k_wo": kwo3, "k_w": kw3, "k_oracle": ko3,
    "fisher_p_w_vs_baseline": round(stats.fisher_exact([[kw3, 3 * N_EP - kw3], [kb3, 3 * N_EP - kb3]])[1], 4),
    "fisher_p_wo_vs_baseline": round(stats.fisher_exact([[kwo3, 3 * N_EP - kwo3], [kb3, 3 * N_EP - kb3]])[1], 4),
    "fisher_p_oracle_vs_baseline": round(stats.fisher_exact([[ko3, 3 * N_EP - ko3], [kb3, 3 * N_EP - kb3]])[1], 4),
    "fisher_p_w_vs_wo": round(stats.fisher_exact([[kw3, 3 * N_EP - kw3], [kwo3, 3 * N_EP - kwo3]])[1], 3),
}
res["V7_policy_improvement"] = v7

# 검출력: 과제당 n = 50, 기준 0.5, 진짜 차이 +0.10 / +0.16 일 때 Fisher 양측 α = 0.05
def fisher_power(p0, p1, n, alpha=0.05):
    ks = np.arange(n + 1)
    pm0 = stats.binom.pmf(ks, n, p0)
    pm1 = stats.binom.pmf(ks, n, p1)
    power = 0.0
    for a, wa in zip(ks, pm1):
        for b, wb in zip(ks, pm0):
            if stats.fisher_exact([[a, n - a], [b, n - b]])[1] < alpha and a > b:
                power += wa * wb
    return power


res["V7b_power"] = {
    "n_per_cell": N_EP,
    "power_p0.50_to_0.60": round(fisher_power(0.50, 0.60, N_EP), 3),
    "power_p0.50_to_0.66": round(fisher_power(0.50, 0.66, N_EP), 3),
    "power_p0.50_to_0.74": round(fisher_power(0.50, 0.74, N_EP), 3),
    "note": "독립 두 이항, Fisher 양측 5%. 같은 초기 상태를 쓰는 쌍체 설계면 검출력이 더 높을 수 있으나 논문에 쌍 정보가 없다.",
}

# ---------------------------------------------------------------- V8: 데이터·학습 산술 (부록 B)
v8 = {}
v8["hours_to_videos"] = {"166h_over_20s": round(166 * 3600 / 20), "reported_videos": 29880}
v8["videos_to_trajectories"] = {"29880_over_3.6": round(29880 / 3.6), "reported": 8300}
v8["real_fraction"] = {"54_over_166": round(54 / 166, 4), "sim_hours": 166 - 54}
v8["calibration_frames"] = {"12x5": 12 * 5, "reported": 60}
v8["frames_per_sample"] = {"60+25+16": 60 + 25 + 16, "is_4n_plus_1": (60 + 25 + 16 - 1) % 4 == 0,
                          "latent_frames_if_joint": 1 + (60 + 25 + 16 - 1) // 4}
v8["tokens_if_joint_encoding"] = {"latent_frames": 26, "tokens_per_latent_frame_512px_patch2": (512 // 16 // 2) ** 2,
                                 "total_tokens": 26 * (512 // 16 // 2) ** 2,
                                 "assumption": "VAE 4x16x16 + patch 1x2x2 (부록 B.1.1), 101프레임을 한 번에 인코딩한다고 가정"}
v8["batch"] = {"gpus_4x8": 32, "per_device_2": 2 * 32, "reported_total": 64}
v8["gpu_hours_2_to_3_days"] = {"low": 32 * 48, "high": 32 * 72}
v8["pose_token"] = {"8dim_x4": 32}
res["V8_data_training_arithmetic"] = v8

# ---------------------------------------------------------------- V9: 추론 시간 (표 6)
v9 = {
    "per_step_s": {"WorldGym A100 50": round(37.2 / 50, 3), "Ctrl-World H100 50": round(4.0 / 50, 3),
                   "Ours H100 50": round(39.4 / 50, 3), "Ours H100 20": round(15.6 / 20, 3), "Ours 4xH100 20": round(3.2 / 20, 3)},
    "ours_vs_ctrlworld_per_step_ratio_1gpu": round((39.4 / 50) / (4.0 / 50), 2),
    "speedup_4gpu_vs_1gpu_at_20_steps": round(15.6 / 3.2, 3),
    "ideal_speedup": 4,
    "latency_per_decision_if_candidates_sequential_s": {
        "8_candidates_x_1_view_at_3.2s": round(8 * 3.2, 1), "8_candidates_x_2_views_at_3.2s": round(16 * 3.2, 1)},
    "note": "정책 개선 한 결정에서 후보 8개, 시점 2개를 순차로 돌린다고 가정(병렬 여부는 논문에 없음).",
}
res["V9_inference_time"] = v9

# ---------------------------------------------------------------- V10: 평가 표본 구조
res["V10_eval_sample_structure"] = {
    "videos": {"LIBERO": 100, "ManiSkill": 100, "Real": 50},
    "trajectories": {"LIBERO": 50, "ManiSkill": 50, "Real": 25},
    "two_views_per_trajectory": True,
    "released_eval_sets_tasks_x_episodes": {"LIBERO": "5 x 10", "ManiSkill": "5 x 10"},
    "fid_rank_deficiency": "FID는 2048차원 특징의 공분산을 쓴다. 프레임 수가 2048 미만이면 공분산이 특이하다. "
                           "청크 하나(16프레임)만 쓰면 Real 50개 x 16 = 800프레임이라 해당. 논문이 쓰는 프레임 수는 미기재.",
    "real_frames_if_one_chunk": 50 * 16,
}

# ---------------------------------------------------------------- K 항목: 서술과 표 사이
k = {}
k["K1_met3r_text_vs_table2"] = {
    "text": "SyncWorld consistently achieves lower Met3r scores than all baselines across ManiSkill, LIBERO, and real-world (4.3절)",
    "table2_real": {"IRASim": 0.468, "SyncWorld w/o": 0.474, "SyncWorld w/": 0.473},
    "holds_in_real": False, "holds_in_libero_maniskill": True,
}
k["K2_equation_reference"] = "부록 B.2.3은 '식 (5)'의 정규 순서를 가리키나, 정규 순서는 본문 식 (4)이고 식 (5)는 후보 행동 표집이다."
k["K3_table_reference"] = "부록 D는 증강 절제를 '표 4'로 가리키나 해당 표는 표 9다(표 4는 보정·증류 절제)."
k["K4_paxis_reference"] = "부록 B.1.4가 p_axis = 0.3, 0.6을 '본문과 같다'고 쓰나 본문 3.2절에는 확률 값이 없다."
k["K5_table4_condition"] = "표 4 SyncWorld 행은 표 1의 w/o Calib 행과 12칸 일치(V2). 표 캡션에는 평가 시 보정 유무가 없다. 증류 제거 효과가 '보정이 없을 때 주로 나타난다'는 본문 서술은 표 4에 보정 있는 평가 열이 없어 표로는 볼 수 없다."
k["K6_differentiable_simulator"] = "부록 C.4.2는 세계모델을 '미분 가능한 시뮬레이터'로 쓰는 MPC라고 쓰나, 3.3절과 표 7은 표집·순위 방식이며 기울기를 쓰지 않는다."
k["K7_zero_shot_policy"] = "부록 C.4.1은 LIBERO에서 학습한 π0 체크포인트를 '과제별 미세조정 없이' 쓴다고 쓴다. LIBERO 데이터로 이미 학습된 정책이므로 '제로샷'은 개선 절차(학습 없음)를 가리킨다."
k["K8_close_without_calibration"] = "4.5절 '보정 없이도 보정 변형에 근접'. 표 1에서 보정 유무 차이: PSNR +0.4/+1.0/+0.4 dB, LPIPS −29%/−31%/−7%, FID −20%/−31%/−7%(V3)."
k["K9_overlapping_segments"] = "4.2절은 청크 하나(16행동) 예측이라 쓰고 부록 C.1은 '겹치는 구간, 보폭 16'이라 쓴다. 구간 길이가 16프레임이면 겹치지 않으므로 둘이 같은 평가인지 확인이 필요하다."
res["K_consistency"] = k

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({"V1": res["V1_met3r_avg_columns"], "V2": res["V2_cross_table_identity"]}, ensure_ascii=False, indent=1)[:1500])
print("V4 counts", res["V4_table4_ablation_vs_baseline"]["count_cells_distill_ablated_worse_than_calib_ablated_of_12"],
      res["V4_table4_ablation_vs_baseline"]["count_cells_distill_ablated_worse_than_ctrlworld_of_12"])
print("V5", v5["default_best_cells_of_12"], v5["psnr_aug0_to_default"], v5["psnr_calib_test_time_effect"])
print("V6", json.dumps(res["V6_met3r_interpretation"], ensure_ascii=False)[:900])
print("V7 t3", json.dumps(res["V7_policy_improvement"]["table3"], ensure_ascii=False)[:1800])
print("V7 pooled", res["V7_policy_improvement"]["pooled"], res["V7_policy_improvement"]["table3_pooled"])
print("V7b", res["V7b_power"])
print("V9", v9)
