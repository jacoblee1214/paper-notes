"""Metric-VLA (arXiv:2611.37830 v1) 표 값 재계산과 일관성 검사.

실행: python3 analysis/recompute.py  → analysis/recompute_results.json
의존: numpy, scipy. 수 초.

시행 수는 논문 5.1절의 값입니다: LIBERO-Pose 540개(Metric 270, Semantic 180, Compose 90, Unseen 180),
ROP 121개(Metric 54, Semantic 44, Composed 23, Unseen 20). 이 분모로 정수 성공 수를 복원할 수 있는지 검사합니다.
시드는 하나, 과제당 롤아웃은 하나(5.1절)라서 구간은 과제 단위 이항 불확실성만 반영합니다.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
N = {"met": 270, "sem": 180, "comp": 90, "all": 540, "unseen": 180}

# 표 1 LIBERO-Pose: (metric SR, semantic SR, compose SR, all SR, unseen SR, ADD-S, MSSD, et, eR)
T1 = {
    "pi0.5": (1.1, 10.0, 3.3, 4.4, 0.6, 40.0, 5.6, 6.00, 24.4),
    "OpenVLA-OFT": (0.7, 2.8, 0.0, 1.3, 0.0, 39.6, 5.6, 6.08, 24.0),
    "Fast-WAM": (0.4, 3.3, 0.0, 1.3, 0.0, 40.0, 5.9, 6.96, 31.9),
    "Cosmos Policy": (3.0, 39.4, 16.7, 17.4, 7.2, 37.0, 5.9, 6.00, 21.2),
    "PointACT": (0.0, 1.1, 0.0, 0.4, 0.6, 38.5, 5.6, 8.00, 39.9),
    "SpatialVLA": (0.7, 10.0, 1.1, 3.9, 2.2, 34.8, 5.2, 6.58, 31.7),
    "GeoVLA": (0.7, 8.3, 2.2, 3.5, 1.7, 36.7, 5.6, 7.99, 38.9),
    "Metric-VLA (pred)": (67.8, 78.3, 67.8, 71.3, 60.6, 84.8, 57.8, 0.72, 4.1),
    "Planner+exec (GT)": (31.5, 50.0, 38.9, 38.9, 39.4, 68.1, 30.0, 1.61, 11.0),
    "Metric-VLA (GT)": (75.2, 87.8, 83.3, 80.7, 64.4, 86.7, 74.8, 0.66, 1.0),
}
ROP = {  # 표 1 ROP: metric SR, ADD-S, MSSD, semantic SR, compose SR, all SR, unseen SR
    "pi0.5": (11.1, 25.9, 1.9, 45.5, 13.0, 24.0, 10.0),
    "Metric-VLA": (70.4, 79.6, 42.6, 72.7, 78.3, 72.7, 70.0),
}
ROP_N = {"met": 54, "sem": 44, "comp": 23, "all": 121, "unseen": 20}
ROP_FAMILY = {  # 표 2a: cases, pi0.5, Metric-VLA
    "Translation": (30, 1, 22), "Rotation & joint": (24, 5, 16), "Spatial relations": (35, 20, 27),
    "Part orientation": (9, 0, 5), "Composed": (23, 3, 18),
}


def feasible(pct, n, dec=1):
    """pct(소수 dec자리)가 n개 중 k개의 반올림과 같은 k를 모두 반환한다."""
    return [k for k in range(n + 1) if round(100 * k / n + 1e-9, dec) == round(pct, dec)]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def mcnemar_exact(b, c):
    n = b + c
    return float(stats.binomtest(min(b, c), n, 0.5).pvalue) if n else 1.0


res = {}

# V1 표 1 LIBERO-Pose 정수 복원과 가중 평균
v1 = {}
for name, row in T1.items():
    m, s, c, a, u = row[:5]
    km, ks, kc, ka, ku = (feasible(x, n) for x, n in zip((m, s, c, a, u), (270, 180, 90, 540, 180)))
    ok = all(len(k) >= 1 for k in (km, ks, kc, ka, ku))
    # 가중 평균과 모든 정수 조합 중 All과 맞는 것이 있는지
    combos = [(i, j, l) for i in km for j in ks for l in kc if round(100 * (i + j + l) / 540 + 1e-9, 1) == a]
    v1[name] = {"integer_ok": ok, "k_metric": km, "k_semantic": ks, "k_compose": kc,
                "k_all": ka, "k_unseen": ku, "all_matches_weighted": bool(combos),
                "weighted_all": round(100 * (km[0] + ks[0] + kc[0]) / 540, 2)}
    # MSSD, ADD-S: 270 중 정수
    v1[name]["addS_int"] = bool(feasible(row[5], 270))
    v1[name]["mssd_int"] = bool(feasible(row[6], 270))
res["V1_table1_libero"] = v1

# V2 ROP 표 1 vs 표 2a
fam_m = ROP_FAMILY["Translation"][0] + ROP_FAMILY["Rotation & joint"][0]
fam_s = ROP_FAMILY["Spatial relations"][0] + ROP_FAMILY["Part orientation"][0]
v2 = {"case_sum": sum(v[0] for v in ROP_FAMILY.values()),
      "pi05_sum": sum(v[1] for v in ROP_FAMILY.values()),
      "metricvla_sum": sum(v[2] for v in ROP_FAMILY.values()),
      "metric_cases": fam_m, "semantic_cases": fam_s}
for j, nm in ((1, "pi0.5"), (2, "Metric-VLA")):
    km = ROP_FAMILY["Translation"][j] + ROP_FAMILY["Rotation & joint"][j]
    ks = ROP_FAMILY["Spatial relations"][j] + ROP_FAMILY["Part orientation"][j]
    kc = ROP_FAMILY["Composed"][j]
    row = ROP[nm]
    v2[nm] = {
        "metric_pct_from_2a": round(100 * km / 54, 2), "metric_pct_table1": row[0],
        "semantic_pct_from_2a": round(100 * ks / 44, 2), "semantic_pct_table1": row[3],
        "compose_pct_from_2a": round(100 * kc / 23, 2), "compose_pct_table1": row[4],
        "all_pct_from_2a": round(100 * (km + ks + kc) / 121, 2), "all_pct_table1": row[5],
        "addS_int_54": feasible(row[1], 54), "mssd_int_54": feasible(row[2], 54),
        "unseen_int_20": feasible(row[6], 20),
    }
res["V2_rop_consistency"] = v2

# V3 표 2b, 2c 정수 복원과 본문 차이
t2b = {"start res. only": (11.7, 5.6), "frozen start": (26.7, 12.2), "w/o residual": (8.1, 5.0),
       "w/o modul.": (79.8, 57.8), "Metric-VLA": (80.7, 64.4)}
res["V3_table2b_integer"] = {k: {"all": feasible(a, 540), "unseen": feasible(u, 180)} for k, (a, u) in t2b.items()}
met_text = {"w/o residual metric 1.5": 1.5, "start res only metric 4.1": 4.1, "frozen metric 10.4": 10.4,
            "GT metric 75.2": 75.2}
res["V3_text_metric_int_270"] = {k: feasible(v, 270) for k, v in met_text.items()}
t2c = {"GT/GT": (80.7, 74.8), "track/GT": (76.7, 61.5), "pred+/pred": (72.6, 58.9), "pred/pred": (71.3, 57.8)}
res["V3_table2c_integer"] = {k: {"sr_540": feasible(a, 540), "mssd_270": feasible(m, 270)} for k, (a, m) in t2c.items()}
res["V3_text_deltas"] = {
    "80.7-76.7": round(80.7 - 76.7, 1), "76.7-72.6 (text: 4.1)": round(76.7 - 72.6, 1),
    "72.6-71.3 (text: 1.3)": round(72.6 - 71.3, 1), "80.7-79.8 (text: 0.9)": round(80.7 - 79.8, 1),
}
res["V3_table2c_vs_table1_pred_all"] = {"table1_all": 71.3, "table2c_pred_pred": 71.3, "equal": True}

# V4 표 3a 가중 평균
t3a = {"w/o primitives (GT)": (2.2, 75.6, 37.8, 32.6), "w/o learned placement (GT)": (100.0, 81.7, 73.3, 89.4),
       "Reasoner (GT)": (100.0, 90.6, 90.0, 95.2), "Reasoner (pred)": (82.6, 85.6, 86.7, 84.3)}
v4 = {}
for k, (m, s, c, a) in t3a.items():
    km, ks, kc = feasible(m, 270), feasible(s, 180), feasible(c, 90)
    w = 100 * (km[0] + ks[0] + kc[0]) / 540 if km and ks and kc else None
    v4[k] = {"k": [km, ks, kc], "weighted_all": None if w is None else round(w, 2), "table_all": a}
res["V4_table3a_weighted"] = v4

# V5 표 3b와 본문 퍼센트
rm = {"visual only": 73.0, "kin (IMM)": 90.2, "kin (rigid)": 35.9, "IMM fused": 13.8}
res["V5_table3b"] = {
    "gain_over_rigid_pct": round(100 * (1 - 13.8 / 35.9), 2), "text_rigid": 61,
    "gain_over_visual_pct": round(100 * (1 - 13.8 / 73.0), 2), "text_visual": 81,
    "rot_gain_over_rigid_pct": round(100 * (1 - 15.1 / 23.9), 1),
    "rot_gain_over_visual_pct": round(100 * (1 - 15.1 / 26.0), 1),
}

# V6 헤드라인과 Wilson 구간
ks = {"Metric-VLA pred": 385, "Cosmos Policy": 94, "pi0.5": 24, "Metric-VLA GT": 436,
      "Planner GT": 210, "SpatialVLA": 21, "GeoVLA": 19}
res["V6_wilson_540"] = {k: {"k": v, "pct": round(100 * v / 540, 2),
                            "ci95": [round(x, 1) for x in wilson(v, 540)]} for k, v in ks.items()}
res["V6_fisher_vs_cosmos"] = {"k1": 385, "k2": 94, "p": fisher(385, 540, 94, 540)}
res["V6_fisher_vs_planner_gt"] = {"k1": 385, "k2": 210, "p": fisher(385, 540, 210, 540)}
res["V6_rop_wilson"] = {
    "Metric-VLA 88/121": [round(x, 1) for x in wilson(88, 121)],
    "pi0.5 29/121": [round(x, 1) for x in wilson(29, 121)],
    "fisher_p": fisher(88, 121, 29, 121),
}
fam = {}
for name, (n, a, b) in ROP_FAMILY.items():
    fam[name] = {"n": n, "pi0.5": a, "metric_vla": b, "fisher_p": fisher(b, n, a, n),
                 "wilson_metric_vla": [round(x, 1) for x in wilson(b, n)]}
res["V7_rop_family"] = fam
res["V7_rop_unseen_vs_seen"] = {"unseen": [14, 20], "seen": [74, 101], "fisher_p": fisher(14, 20, 74, 101),
                                "pi05_unseen": [2, 20], "pi05_seen": [27, 101]}

# V8 절제 유의성: 비쌍 Fisher, McNemar 민감도
v8 = {"w/o modul. vs full (all)": {"k": [431, 436], "fisher_p": fisher(431, 540, 436, 540)},
      "w/o modul. vs full (unseen)": {"k": [104, 116], "fisher_p": fisher(104, 180, 116, 180)},
      "pred vs GT (all)": {"k": [385, 436], "fisher_p": fisher(385, 540, 436, 540)},
      "pred vs GT (unseen)": {"k": [109, 116], "fisher_p": fisher(109, 180, 116, 180)},
      "track/GT vs GT/GT (all)": {"k": [414, 436], "fisher_p": fisher(414, 540, 436, 540)},
      "pred+ vs track/GT (all)": {"k": [392, 414], "fisher_p": fisher(392, 540, 414, 540)},
      "pred vs pred+ (all)": {"k": [385, 392], "fisher_p": fisher(385, 540, 392, 540)}}
res["V8_ablation_unpaired"] = v8
# 쌍체: 두 변형의 성공 수 차이 d, 불일치 쌍 수 D = b + c (b = 변형만 성공, c = 기준만 성공, c - b = d)
mc = {}
for label, d in (("0.9pt (5 tasks)", 5), ("pred vs track 22 tasks", 22), ("unseen 12 tasks", 12)):
    mc[label] = {str(D): round(mcnemar_exact((D - d) // 2, (D + d) // 2), 4)
                 for D in range(d, d + 80, 2) if (D - d) % 2 == 0 and D in (d, d + 2, d + 10, d + 20, d + 40, d + 60)}
res["V8_mcnemar_sensitivity"] = mc

# V9 seen/unseen 분해 (Unseen 180, Seen = All - Unseen의 360)
v9 = {}
for name, row in T1.items():
    ka, ku = feasible(row[3], 540)[0], feasible(row[4], 180)[0]
    seen = ka - ku
    v9[name] = {"unseen": f"{ku}/180", "seen": f"{seen}/360",
                "unseen_pct": round(100 * ku / 180, 1), "seen_pct": round(100 * seen / 360, 1),
                "fisher_p": fisher(ku, 180, seen, 360)}
v9["_pred_vs_GT_seen"] = {"k": [276, 320], "n": 360, "fisher_p": fisher(276, 360, 320, 360)}
v9["_pred_vs_GT_unseen"] = {"k": [109, 116], "n": 180, "fisher_p": fisher(109, 180, 116, 180)}
res["V9_seen_unseen"] = v9

# V10 본문 수치
res["V10_text"] = {
    "pi05_gripper_never_closes_358_of_540_pct": round(100 * 358 / 540, 1),
    "train_samples_30k_x_256": 30000 * 256,
    "epochs_if_frames_per_demo_200_400_650": {str(f): round(30000 * 256 / (15000 * f), 2) for f in (200, 400, 650)},
    "rop_recordings_2665_minus_310": 2665 - 310, "rop_demos_reported": 2288,
    "rop_unreconciled": 2665 - 310 - 2288,
    "rop_train_plus_test": 2288 + 121,
    "libero_tasks_30x6x3": 30 * 6 * 3, "libero_metric_30x3x3": 30 * 3 * 3, "libero_sem_30x2x3": 30 * 2 * 3,
    "libero_comp_30x1x3": 30 * 1 * 3, "unseen_10x6x3": 10 * 6 * 3,
    "translation_tasks_text": 189, "translation_tasks_if_POS_JNT_90_each": 180,
    "ADD-S_baseline_range": [min(r[5] for n, r in T1.items() if n in list(T1)[:7]),
                              max(r[5] for n, r in T1.items() if n in list(T1)[:7])],
    "MSSD_baseline_range": [min(r[6] for n, r in T1.items() if n in list(T1)[:7]),
                             max(r[6] for n, r in T1.items() if n in list(T1)[:7])],
}
# 기준선 ADD-S/MSSD와 SR의 순위 상관 (7개 기준선)
base = list(T1)[:7]
res["V10_baseline_rank_corr"] = {
    "spearman_SR_all_vs_ADDS": float(stats.spearmanr([T1[b][3] for b in base], [T1[b][5] for b in base])[0]),
    "spearman_SR_all_vs_MSSD": float(stats.spearmanr([T1[b][3] for b in base], [T1[b][6] for b in base])[0]),
}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("wrote", OUT)
bad = [n for n, v in v1.items() if not (v["integer_ok"] and v["all_matches_weighted"])]
print("table1 rows failing integer/weighted checks:", bad)
