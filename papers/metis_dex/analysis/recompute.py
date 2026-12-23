"""METIS (arXiv:2511.17366v2) 표 재계산.

논문 표의 값을 손으로 옮겨 적고, 평균·시행 수 격자·Wilson 구간·Fisher 정확 검정·
층화 정확 검정(과제별 초기하분포의 합성곱)·Holm 보정·처리량 환산·EgoAtlas 통계와
공식 저장소 혼합 가중치를 다시 계산한다. 결과는 recompute_results.json.
실행: python3 analysis/recompute.py (numpy, scipy만 사용, 1초 이내)
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, hypergeom, norm

OUT = Path(__file__).with_name("recompute_results.json")
N_TRIAL = 20  # 표 1 캡션 "Each experiment is evaluated with 20 trials"

# ---------------- 표 1 (v2 Table 1 = v1 Table 2, 값 동일) ----------------
TASKS6 = ["Pick and Place", "Close Laptop", "Open Drawer", "Grasp Two Drinks", "Put Cola", "Drawer+Bread"]
T1_SR = {
    "ACT": [35, 65, 95, 25, 50, 5],
    "OpenVLA-OFT": [50, 80, 10, 40, 55, 0],
    "pi0.5": [60, 85, 70, 65, 75, 60],
    "GR00T N1.5": [70, 80, 80, 65, 70, 70],
    "METIS": [85, 95, 90, 75, 70, 75],
}
T1_PSR = {  # 긴 과제 세 개의 PSR
    "ACT": [40.0, 53.3, 5.0],
    "OpenVLA-OFT": [57.5, 56.7, 1.0],
    "pi0.5": [72.5, 76.7, 65.0],
    "GR00T N1.5": [70.0, 73.3, 72.5],
    "METIS": [85.0, 76.7, 82.5],
}
# ---------------- 표 2 (v2에서 새로 생김, 도구 과제) ----------------
TASKS2 = ["Pour Drinks", "Water Flowers"]
T2_SR = {"pi0.5": [40, 15], "GR00T N1.5": [60, 50], "METIS": [80, 60]}
T2_PSR = {"pi0.5": [41.7, 18.3], "GR00T N1.5": [75.0, 53.3], "METIS": [83.3, 63.3]}
# ---------------- 표 3 (사전학습 절제) ----------------
T3 = {  # Pick and Place, Open Drawer and Put Bread
    "NoPretrain": [60, 35],
    "HumanPretrain": [70, 60],
    "HumanRobotPretrain": [80, 65],  # v2에서 새로 생긴 행
    "FullPretrain": [85, 75],
}
# ---------------- 표 4 (추론 절제) ----------------
T4 = {  # Drawer+Bread SR, Pour Drinks SR, throughput Hz
    "No-reasoning": [70, 65, 28.30],
    "Always-reasoning": [75, 75, 17.27],
    "Adaptive-reasoning": [75, 80, 23.58],
}
# ---------------- 표 5 (토크나이저 절제, 사전학습 없이) ----------------
T5 = {  # token count, throughput Hz, Pick&Place, Drawer+Bread, Pour Drinks
    "Naive": [1440, 0.93, 15, 10, 0],
    "FAST": [138, 9.87, 50, 25, 15],
    "Motion-aware": [44, 28.30, 60, 35, 30],
}
T5_V1 = {"w/o motion-aware": [30, 0], "w/ motion-aware": [85, 75]}  # v1 Table 5
# ---------------- 표 6 (OOD, Drawer+Bread) ----------------
OOD = ["Background", "Lighting", "Object", "Cluttered"]
T6 = {"pi0.5": [50, 70, 65, 55], "GR00T N1.5": [65, 65, 65, 60], "METIS": [70, 65, 70, 65]}
T6_V1_METIS = [70, 65, 70, 70]  # v1 Table 3
# ---------------- 표 7 ----------------
T7A = {"Visual-only": [45, 50], "Motion-only": [60, 55], "Motion-aware": [75, 80]}
T7B = {2: (0.80, 1.2e-2), 4: (1.00, 6.0e-4), 6: (0.95, 3.9e-4), 8: (0.95, 2.4e-4)}
# ---------------- 표 8 (EgoAtlas 통계) ----------------
T8 = {  # trajs, frames, hours
    "ARCTIC": (296, 214.5e3, 2.0),
    "H2O": (109, 65.3e3, 0.6),
    "HoloAssist": (100, 777.3e3, 7.3),
    "OakInk": (134, 146e3, 1.4),
    "EgoDex": (314.8e3, 77.9e6, 721.3),
    "PH2D": (1.8e3, 416.5e3, 3.9),
    "ActionNet": (15.7e3, 7.4e6, 68.4),
    "Ours": (10e3, 2.8e6, 38.9),
}
# ---------------- 표 9 (사전학습 혼합 비율) ----------------
T9 = {"H2O": 0.8, "OakInk": 1.9, "PH2D": 5.4, "ARCTIC": 2.8, "EgoDex": 40.3,
      "HoloAssist": 10.6, "ActionNet": 13.4, "Ours": 25.4}
# 공식 저장소 metis/vla/datasets/rlds/oxe/mixtures.py "egoatlas" (커밋 d9d9f9c)
REPO_MIX = {"H2O": 1.0, "PH2D": 1.0, "OakInk": 1.0, "ARCTIC": 1.0,
            "EgoDex": [0.038, 0.039, 0.042, 0.041, 0.040], "ActionNet": 0.14}


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def k_of(pct, n=N_TRIAL):
    return int(round(pct * n / 100))


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return [float(round(a, 4)) for a in adj]


def strat_exact(pairs, n=N_TRIAL):
    """과제별 2x2(같은 n)에서 METIS 성공 수 합의 조건부 정확 분포. 한쪽(METIS가 더 큼) p와 양쪽 p."""
    dist = np.array([1.0])
    obs = 0
    for k1, k2 in pairs:
        tot = k1 + k2
        lo, hi = max(0, tot - n), min(n, tot)
        pmf = np.zeros(hi + 1)
        for x in range(lo, hi + 1):
            pmf[x] = hypergeom.pmf(x, 2 * n, tot, n)
        dist = np.convolve(dist, pmf)
        obs += k1
    one = float(dist[obs:].sum())
    two = float(dist[dist <= dist[obs] * (1 + 1e-9)].sum())
    return round(one, 4), round(min(1.0, two), 4)


def mh_or(pairs, n=N_TRIAL):
    num = sum(k1 * (n - k2) / (2 * n) for k1, k2 in pairs)
    den = sum(k2 * (n - k1) / (2 * n) for k1, k2 in pairs)
    return round(num / den, 3) if den > 0 else None


def psr_lattice(vals, n=N_TRIAL, mmax=12, tol=0.051):
    """PSR = (완료한 하위 과제 수 합) / (n*m) 꼴이라고 볼 때 모든 값을 설명하는 가장 작은 m."""
    out = {}
    for m in range(1, mmax + 1):
        ok = all(abs(v * n * m / 100 - round(v * n * m / 100)) * 100 / (n * m) <= tol for v in vals)
        out[m] = ok
    first = [m for m, ok in out.items() if ok]
    return first[0] if first else None


R = {"meta": {"paper": "arXiv:2511.17366v2", "n_trials_per_cell": N_TRIAL,
              "note": "표 값은 원문 v2 표에서 옮겨 적음. 시행 수는 표 1 캡션의 20회를 모든 표에 가정."}}

# 1. 평균
avg6 = {m: round(sum(v) / 6, 2) for m, v in T1_SR.items()}
avg_short = {m: round(sum(v[:3]) / 3, 2) for m, v in T1_SR.items()}
avg_long = {m: round(sum(v[3:]) / 3, 2) for m, v in T1_SR.items()}
avg8 = {m: round((sum(T1_SR[m]) + sum(T2_SR[m])) / 8, 2) for m in T2_SR}
best = {}
for i, t in enumerate(TASKS6):
    col = {m: v[i] for m, v in T1_SR.items()}
    top = max(col.values())
    best[t] = {"best": [m for m, v in col.items() if v == top], "value": top, "METIS": col["METIS"]}
for i, t in enumerate(TASKS2):
    col = {m: v[i] for m, v in T2_SR.items()}
    top = max(col.values())
    best[t] = {"best": [m for m, v in col.items() if v == top], "value": top, "METIS": col["METIS"]}
psr_best = {}
for i, t in enumerate(TASKS6[3:]):
    col = {m: v[i] for m, v in T1_PSR.items()}
    top = max(col.values())
    psr_best[t] = {"best": [m for m, v in col.items() if v == top], "value": top}
R["table1_2_averages"] = {
    "avg_sr_6tasks": avg6, "avg_sr_short3": avg_short, "avg_sr_long3": avg_long,
    "avg_sr_8tasks_3methods": avg8,
    "note_8tasks": "ACT, OpenVLA-OFT는 표 2(도구 과제)에 없음. 8과제 평균은 pi0.5, GR00T N1.5, METIS 세 방법만 가능.",
    "per_task_best_sr": best, "psr_best_long": psr_best,
    "metis_not_strictly_best_sr": [t for t, b in best.items() if b["best"] != ["METIS"]],
}

# 2. 격자
sr_all = [v for d in (T1_SR, T2_SR, T3, T6, T7A) for row in d.values() for v in row]
sr_all += [v for row in T4.values() for v in row[:2]] + [v for row in T5.values() for v in row[2:]]
R["lattice"] = {
    "all_sr_multiple_of_5pct": all(abs(v / 5 - round(v / 5)) < 1e-9 for v in sr_all),
    "n_sr_values_checked": len(sr_all),
    "psr_min_subtasks_m": {
        "Grasp Two Drinks": psr_lattice([T1_PSR[m][0] for m in T1_PSR]),
        "Put Cola": psr_lattice([T1_PSR[m][1] for m in T1_PSR]),
        "Drawer+Bread": psr_lattice([T1_PSR[m][2] for m in T1_PSR]),
        "Pour Drinks": psr_lattice([T2_PSR[m][0] for m in T2_PSR]),
        "Water Flowers": psr_lattice([T2_PSR[m][1] for m in T2_PSR]),
    },
    "drawer_bread_psr_detail": {
        "values": [T1_PSR[m][2] for m in T1_PSR],
        "m4_grid_pct": 100 / (20 * 4), "m5_grid_pct": 100 / (20 * 5),
        "note": "1.0%는 m=5(1% 격자)에서만, 72.5%·82.5%는 짝수 m에서만 나옴. 둘을 함께 만족하는 가장 작은 m은 10.",
    },
    "psr_ge_sr": all(T1_PSR[m][i] >= T1_SR[m][3 + i] for m in T1_SR for i in range(3))
    and all(T2_PSR[m][i] >= T2_SR[m][i] for m in T2_SR for i in range(2)),
}

# 3. Wilson
R["wilson95"] = {m: {t: wilson(k_of(v), N_TRIAL) for t, v in zip(TASKS6, T1_SR[m])} for m in ("METIS", "GR00T N1.5", "pi0.5")}

# 4. Fisher (METIS 대 각 기준선, 과제별) + Holm, 층화
fis = {}
for b in ("ACT", "OpenVLA-OFT", "pi0.5", "GR00T N1.5"):
    ps, rows = [], {}
    for i, t in enumerate(TASKS6):
        k1, k2 = k_of(T1_SR["METIS"][i]), k_of(T1_SR[b][i])
        p = fisher_exact([[k1, N_TRIAL - k1], [k2, N_TRIAL - k2]])[1]
        ps.append(p)
        rows[t] = {"k_metis": k1, "k_base": k2, "p_two": round(float(p), 4)}
    adj = holm(ps)
    for (t, r), a in zip(rows.items(), adj):
        r["p_holm6"] = a
    pairs = [(k_of(a), k_of(c)) for a, c in zip(T1_SR["METIS"], T1_SR[b])]
    one, two = strat_exact(pairs)
    fis[b] = {"per_task": rows, "pooled_6": {"k_metis": sum(p[0] for p in pairs), "k_base": sum(p[1] for p in pairs),
                                              "n": 6 * N_TRIAL, "strat_exact_one_sided": one, "strat_exact_two_sided": two,
                                              "mh_odds_ratio": mh_or(pairs)}}
for b in ("pi0.5", "GR00T N1.5"):
    pairs = [(k_of(a), k_of(c)) for a, c in zip(T1_SR["METIS"] + T2_SR["METIS"], T1_SR[b] + T2_SR[b])]
    one, two = strat_exact(pairs)
    fis[b]["pooled_8"] = {"k_metis": sum(p[0] for p in pairs), "k_base": sum(p[1] for p in pairs), "n": 8 * N_TRIAL,
                          "strat_exact_one_sided": one, "strat_exact_two_sided": two, "mh_odds_ratio": mh_or(pairs)}
    for i, t in enumerate(TASKS2):
        k1, k2 = k_of(T2_SR["METIS"][i]), k_of(T2_SR[b][i])
        fis[b].setdefault("tool_tasks", {})[t] = {"k_metis": k1, "k_base": k2,
                                                   "p_two": round(float(fisher_exact([[k1, 20 - k1], [k2, 20 - k2]])[1]), 4)}
# 가장 가까운 기준선 대비 몇 개 과제에서 p<0.05인가
R["fisher_metis_vs_baselines"] = fis
R["fisher_summary"] = {b: sum(1 for r in fis[b]["per_task"].values() if r["p_two"] < 0.05) for b in fis}

# 사후 검정력: GR00T와 METIS의 차이(평균 9.2%p)를 과제당 20회로 잡아낼 확률(정규 근사, 한쪽 5%)
p1, p2 = sum(T1_SR["METIS"]) / 600, sum(T1_SR["GR00T N1.5"]) / 600
def power(n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return round(float(norm.cdf((p1 - p2) / se - 1.6449)), 3)
R["power_metis_vs_groot"] = {"p_metis": round(p1, 4), "p_groot": round(p2, 4),
                             "power_n20_per_task_single": power(20), "power_n120_pooled": power(120),
                             "n_per_arm_for_80pct": next(n for n in range(20, 5000) if power(n) >= 0.8)}

# 5. 표 3, 5, 6, 7 검정
def f2(a, b):
    k1, k2 = k_of(a), k_of(b)
    return round(float(fisher_exact([[k1, 20 - k1], [k2, 20 - k2]])[1]), 4)

t3 = {}
for v in ("NoPretrain", "HumanPretrain", "HumanRobotPretrain"):
    t3[v] = {"pick_place_p": f2(T3["FullPretrain"][0], T3[v][0]), "drawer_bread_p": f2(T3["FullPretrain"][1], T3[v][1])}
ps = [t3[v][k] for v in t3 for k in ("pick_place_p", "drawer_bread_p")]
R["table3_full_vs_variant"] = {"raw": t3, "holm6": holm(ps),
                               "order": [f"{v}:{k}" for v in t3 for k in ("pick_place_p", "drawer_bread_p")],
                               "adjacent_steps_pp": {"None->Human": [10, 25], "Human->HumanRobot": [10, 5], "HumanRobot->Full": [5, 10]},
                               "adjacent_p": {"HumanRobot_vs_Full_pick": f2(85, 80), "HumanRobot_vs_Full_bread": f2(75, 65)}}
t5 = {}
for v in ("Naive", "FAST"):
    t5[v] = [f2(T5["Motion-aware"][2 + i], T5[v][2 + i]) for i in range(3)]
R["table5_motion_vs_tokenizer_p"] = {"tasks": ["Pick and Place", "Drawer+Bread", "Pour Drinks"], **t5,
                                     "holm6": holm(t5["Naive"] + t5["FAST"])}
R["table6_ood"] = {
    "metis_vs_groot_p": {o: f2(a, b) for o, a, b in zip(OOD, T6["METIS"], T6["GR00T N1.5"])},
    "metis_best_or_tie": {o: [m for m in T6 if T6[m][i] == max(T6[x][i] for x in T6)] for i, o in enumerate(OOD)},
    "drop_from_in_dist_pp": {m: [T1_SR[m][5] - v for v in T6[m]] for m in T6},
    "v1_v2_change": {"Cluttered METIS": {"v1": T6_V1_METIS[3], "v2": T6["METIS"][3]}},
    "text_note": "본문은 METIS와 GR00T N1.5만 비교한다고 쓰지만 표에는 pi0.5도 있음. 조명 조건에서 pi0.5 70% > METIS 65%.",
}
R["table7a_p"] = {"motion_aware_vs_visual_only": [f2(75, 45), f2(80, 50)], "motion_aware_vs_motion_only": [f2(75, 60), f2(80, 55)]}
R["cross_embodiment_box"] = {"metis": "3/20", "groot": "0/20", "p_two": round(float(fisher_exact([[3, 17], [0, 20]])[1]), 4),
                             "wilson_metis": wilson(3, 20)}

# 6. 표 사이 일치
R["cross_table_consistency"] = {
    "T5_motion_aware_eq_T3_NoPretrain": T5["Motion-aware"][2:4] == T3["NoPretrain"],
    "T5_throughput_eq_T4_noreason": T5["Motion-aware"][1] == T4["No-reasoning"][2],
    "T4_adaptive_eq_T1_T2_METIS": [T4["Adaptive-reasoning"][0], T4["Adaptive-reasoning"][1]] == [T1_SR["METIS"][5], T2_SR["METIS"][0]],
    "T7a_motion_aware_eq_T1_T2_METIS": T7A["Motion-aware"] == [T1_SR["METIS"][5], T2_SR["METIS"][0]],
    "T3_full_eq_T1_METIS": T3["FullPretrain"] == [T1_SR["METIS"][0], T1_SR["METIS"][5]],
    "T5_pour_no_pretrain_vs_full": [T5["Motion-aware"][4], T2_SR["METIS"][0]],
}

# 7. 처리량 환산 (chunk 32 가정, 본문 "action chunk of length 32")
CH = 32
sec = {m: round(CH / v[1], 3) for m, v in T5.items()}
tok = np.array([T5[m][0] for m in T5], float)
tt = np.array([CH / T5[m][1] for m in T5], float)
A = np.vstack([np.ones_like(tok), tok]).T
coef, *_ = np.linalg.lstsq(A, tt, rcond=None)
two_pt = ((tt[0] - tt[2]) / (tok[0] - tok[2]))
pred_fast = (tt[2] + two_pt * (tok[1] - tok[2]))
R["throughput"] = {
    "sec_per_chunk": sec,
    "tokens_per_sec": {m: round(T5[m][0] / (CH / T5[m][1]), 1) for m in T5},
    "two_point_slope_s_per_token": round(float(two_pt), 5),
    "fast_pred_hz_from_two_point": round(CH / pred_fast, 2),
    "lstsq_intercept_s": round(float(coef[0]), 4), "lstsq_slope_s_per_token": round(float(coef[1]), 5),
    "reasoning_overhead_s_per_chunk": {m: round(CH / v[2] - CH / T4["No-reasoning"][2], 3) for m, v in T4.items()},
    "adaptive_over_always_overhead_ratio": round((CH / 23.58 - CH / 28.30) / (CH / 17.27 - CH / 28.30), 3),
    "naive_token_count_check": {"48x30": 48 * 30, "48x32": 48 * 32, "table5": 1440,
                                "note": "표 5의 1440은 48차원 x 30단계와 같음. 본문은 길이 32 청크라고 씀(48x32=1536). 저장소 코드의 naive 분기도 48*32개를 자름."},
    "metis_token_count": {"visual": 4, "motion": 40, "total": 44, "motion_from_code": "2 microaction x 10 fingertip x 2 RQ level = 40"},
}

# 8. 표 8 통계
tr = sum(v[0] for v in T8.values())
fr = sum(v[1] for v in T8.values())
hr = sum(v[2] for v in T8.values())
R["table8"] = {
    "sum_trajs": tr, "sum_frames_M": round(fr / 1e6, 4), "sum_hours": round(hr, 1),
    "paper_total": {"trajs": "343K", "frames": "89.72M"},
    "fps_implied": {k: round(v[1] / (v[2] * 3600), 1) for k, v in T8.items()},
    "frames_per_traj": {k: round(v[1] / v[0], 1) for k, v in T8.items()},
    "share_frames_pct": {k: round(100 * v[1] / fr, 2) for k, v in T8.items()},
    "human_robot_frames_M": {
        "robot": round((T8["ActionNet"][1] + 0.339 * T8["PH2D"][1]) / 1e6, 3),
        "human": round((fr - T8["ActionNet"][1] - 0.339 * T8["PH2D"][1]) / 1e6, 3)},
}

# 9. 표 9와 저장소 혼합
s9 = sum(T9.values())
fr8 = {k: v[1] for k, v in T8.items()}
eg_w = sum(REPO_MIX["EgoDex"]) / 5  # 다섯 부분 크기가 같다고 가정
eff = {"H2O": fr8["H2O"] * 1.0, "PH2D": fr8["PH2D"] * 1.0, "OakInk": fr8["OakInk"] * 1.0, "ARCTIC": fr8["ARCTIC"] * 1.0,
       "EgoDex": fr8["EgoDex"] * eg_w, "ActionNet": fr8["ActionNet"] * 0.14}
se = sum(eff.values())
repo_share = {k: round(100 * v / se, 2) for k, v in eff.items()}
six = [k for k in eff]
s6 = sum(T9[k] for k in six)
t9_renorm = {k: round(100 * T9[k] / s6, 2) for k in six}
R["table9_vs_repo"] = {
    "table9_sum_pct": round(s9, 1),
    "repo_sources": list(eff), "repo_missing_vs_table9": [k for k in T9 if k not in eff],
    "repo_effective_share_pct": repo_share,
    "table9_renormalized_over_repo_sources_pct": t9_renorm,
    "max_abs_diff_pp": round(max(abs(repo_share[k] - t9_renorm[k]) for k in six), 2),
    "table9_mass_of_missing_pct": round(T9["HoloAssist"] + T9["Ours"], 1),
    "assumption": "저장소는 balance_weights=True(가중치 x 전이 수). 전이 수를 표 8 프레임 수로, EgoDex 다섯 부분을 같은 크기로 가정.",
    "implied_weight_if_same_rule": {
        "HoloAssist": round(T9["HoloAssist"] / T9["H2O"] * fr8["H2O"] / fr8["HoloAssist"], 3),
        "Ours": round(T9["Ours"] / T9["H2O"] * fr8["H2O"] / fr8["Ours"], 3)},
}

# 10. 표 7b 본문 단위
R["table7b"] = {"values": {str(k): v for k, v in T7B.items()},
                "text": "본문: 'reduces reconstruction error from 6.0 to 2.4' (표 값은 6.0e-4, 2.4e-4)",
                "ratio_4_to_8": round(T7B[4][1] / T7B[8][1], 2), "ratio_2_to_4": round(T7B[2][1] / T7B[4][1], 1),
                "label_conflict": "표 7(b)와 5.5절은 'visual reconstruction error', 부록 그림 11(c)는 같은 네 값을 'Motion Reconstruction Analysis'(가로축 Visual / Hand Tokens 2/20..8/80)로 표시."}

# 10b. 식 2와 학습 설정 산술
exp_bor = sum(1 - abs(d) / 20 for d in range(-10, 11))
R["eq2_and_training_arith"] = {
    "eq2_p_at_boundary": 1.0, "eq2_p_at_pm10": 1 - 10 / 20, "eq2_candidate_frames": 21,
    "eq2_expected_bor_frames_per_transition": round(exp_bor, 2),
    "pretrain": {"global_batch": 768, "gpus": 24, "per_device": 32, "check": 24 * 32, "steps": 60000,
                 "samples_seen_M": round(768 * 60000 / 1e6, 1),
                 "egoatlas_frames_M": 89.72, "epochs_equiv_over_all_frames": round(768 * 60000 / 89.72e6, 3)},
    "posttrain_paper": {"gpus": 8, "per_device": 4, "global_batch": 32, "steps": 80000, "samples_seen_M": round(32 * 80000 / 1e6, 2)},
    "posttrain_repo": {"gpus": 8, "per_device": 4, "grad_accum": 2, "global_batch": 64, "max_steps": 100000,
                       "samples_seen_M": round(64 * 100000 / 1e6, 2)},
    "per_task_demo_frames_note": "과제당 시연 100개. 시연 길이는 논문에 없어 미세조정 epoch 수는 계산하지 않음.",
}

# 11. v1 -> v2 변경
R["v1_v2_changes"] = [
    {"where": "초록", "v1": "highest average success rate in six real-world tasks", "v2": "eight real-world tasks"},
    {"where": "표 1(v1 표 2)", "v1": "값 동일", "v2": "값 동일"},
    {"where": "표 2", "v1": "없음", "v2": "도구 과제 Pour Drinks, Water Flowers 추가(3개 방법)"},
    {"where": "표 3(v1 표 4)", "v1": "3행", "v2": "HumanRobotPretrain 행 추가(80/65)"},
    {"where": "표 4", "v1": "없음", "v2": "추론 절제(No/Always/Adaptive)와 처리량"},
    {"where": "표 5", "v1": "w/o motion-aware 30/0 대 w/ 85/75 (사전학습 포함 여부 표기 없음)",
     "v2": "Naive/FAST/Motion-aware 비교, 사전학습 없이, 처리량 포함. v1의 30/0 행은 없어짐"},
    {"where": "표 6(v1 표 3)", "v1": "Cluttered METIS 70%", "v2": "Cluttered METIS 65%"},
    {"where": "표 7", "v1": "없음", "v2": "visual/motion 성분 절제와 visual token 예산"},
    {"where": "표 8(v1 표 1)", "v1": "Hours 열 없음", "v2": "Hours 열 추가"},
    {"where": "4.3 행동 디코더", "v1": "30 future steps at 30 Hz", "v2": "32 future steps"},
    {"where": "4.3 시각 특징 차원", "v1": "SigLIP 1024, DINOv2 1152", "v2": "SigLIP 1152, DINOv2 1024"},
    {"where": "게이트 토큰", "v1": "추론 [BOA], 행동 [BOD]", "v2": "추론 [BOR], 행동 [BOD] + 식 2 확률 창(+-10프레임). 코드는 추론 <BOR>, 행동 <BOA>"},
    {"where": "부록 E.2", "v1": "총 단계 수 없음", "v2": "80000 steps"},
    {"where": "부록 E.3", "v1": "-", "v2": "'All baselines are trained on the same datasets' 문장 추가"},
    {"where": "5.4 교차 형태", "v1": "Grasp Apple 85%, Tool Use 70%", "v2": "+ Box Packaging 15% (GR00T 0/20)"},
    {"where": "부록", "v1": "-", "v2": "A.6 Pinocchio IK, H 실패 사례, 그림 11 통계 추가"},
]

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("table1_2_averages", "fisher_summary", "power_metis_vs_groot", "table9_vs_repo", "throughput", "lattice")}, ensure_ascii=False, indent=1)[:6000])
