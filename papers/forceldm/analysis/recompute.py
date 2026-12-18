"""ForceLDM (arXiv:2611.03294 v1) 표와 본문 수치 재계산.

V1  표 1: 성공 수 복원(시행 수는 부록 A.3), 평균(반올림 칸, 정확한 분수, 시행 합산), Wilson 구간, Fisher, 층화 정확 검정, Holm
V2  표 2: OOD 6조건(조건당 15회), 같은 검정
V3  표 3: 미래 대상 소거
V4  표 4·5: ID·OOD 칸의 시행 수 판별(15회 대 30회), 평균 재계산(표 5 '74.1'), 소거 차이의 검정
V5  표 9·11: Piper-X(과제당 20회)
V6  표 10: 예측 지평선 H, 표 1과 같은 설정(H = 32) 값의 차이, 반올림
V7  표 7과 공개 데이터셋 카드(474편, 362,339프레임), FAVLA 표 4의 오이 깎기 프레임 수
V8  파라미터 수(부록 C의 3.56B)와 추론 토큰 수 (공식 코드의 층 모양으로 셈), 학습 비용·메모리 산술(측정 전 추정)
V9  잡음 주입 시간표(표 8, 공식 코드 식)와 RMS 척도 잡음의 크기
V10 학습률 시간표(표 8)
V11 광류 색칠의 크기 정규화(공식 코드 식, 데이터 카드의 카메라 해상도)
V12 같은 연구진의 FAVLA(arXiv:2602.23648 v3) 그림 5 값과 표 1 기준선 값의 비교
V13 검정력: 각 과제 시행 수에서 p < 0.05가 되려면 기준선이 몇 회 이하여야 하는지

실행: python3 analysis/recompute.py  → analysis/recompute_results.json  (numpy, scipy; 수 초)
시행 수는 부록 A.3(USB 25, Gear 30, Box 20, Board 20, VGA 20), §4.3(OOD 조건당 15), 부록 E.1(Piper-X 20)을 따른다.
표 3–5와 표 10의 시행 수는 논문에 없어서 같은 과제의 표 1 시행 수와 OOD 두 조건 합산(30회)을 가정한다(V4에서 근거).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"

TASKS = ["USB", "Gear", "Box", "Board", "VGA"]
TASK_N = {"USB": 25, "Gear": 30, "Box": 20, "Board": 20, "VGA": 20}
METHODS = ["pi0_wo_force", "pi0_w_force", "TA-VLA", "ForceVLA", "Seer_w_force", "Ours"]

# 표 1 (ID, %), 마지막 값은 논문의 평균
TABLE1 = {
    "pi0_wo_force": [44.0, 46.7, 55.0, 60.0, 0.0, 41.1],
    "pi0_w_force": [64.0, 83.3, 70.0, 70.0, 5.0, 58.5],
    "TA-VLA": [80.0, 93.3, 80.0, 75.0, 10.0, 67.7],
    "ForceVLA": [52.0, 66.7, 65.0, 65.0, 5.0, 50.7],
    "Seer_w_force": [76.0, 70.0, 95.0, 70.0, 50.0, 72.2],
    "Ours": [92.0, 83.3, 95.0, 80.0, 85.0, 87.1],
}
# 표 2 (OOD, 조건당 15회)
OOD_COLS = ["USB_Object", "USB_Occlusion", "Gear_Height", "Gear_Color", "Box_Material", "Box_Size"]
OOD_N = 15
TABLE2 = {
    "pi0_wo_force": [20.0, 26.7, 0.0, 40.0, 26.7, 0.0, 18.9],
    "pi0_w_force": [40.0, 73.3, 0.0, 46.7, 26.7, 33.3, 36.7],
    "TA-VLA": [20.0, 66.7, 13.3, 66.7, 13.3, 26.7, 34.5],
    "ForceVLA": [26.7, 20.0, 0.0, 40.0, 0.0, 13.3, 16.7],
    "Seer_w_force": [46.7, 20.0, 53.3, 60.0, 73.3, 40.0, 48.9],
    "Ours": [86.7, 86.7, 46.7, 60.0, 80.0, 53.3, 68.9],
}
# 표 3 (USB, Box, VGA, 평균)
TABLE3 = {
    "motion_only": [92.0, 60.0, 60.0, 70.7],
    "force_only": [84.0, 90.0, 30.0, 68.0],
    "visual_force": [80.0, 85.0, 35.0, 66.7],
    "force_motion": [92.0, 95.0, 85.0, 90.7],
}
T3_N = [25, 20, 20]
# 표 4·5 (USB ID, USB OOD, Box ID, Box OOD, VGA, 평균)
AB_COLS = ["USB_ID", "USB_OOD", "Box_ID", "Box_OOD", "VGA"]
TABLE4 = {
    "wo_Ldistill": [44.0, 30.0, 85.0, 30.0, 25.0, 42.8],
    "wo_LT": [60.0, 36.7, 80.0, 16.7, 10.0, 40.7],
    "wo_stopgrad": [68.0, 50.0, 60.0, 16.7, 20.0, 42.9],
    "full": [92.0, 86.7, 95.0, 66.7, 85.0, 85.1],
}
TABLE5 = {
    "joint_prediction": [84.0, 76.7, 65.0, 20.0, 65.0, 62.1],
    "wo_progressive_noise": [84.0, 73.3, 90.0, 40.0, 85.0, 74.1],
    "full": [92.0, 86.7, 95.0, 66.7, 85.0, 85.1],
}
# 표 9·11 (Piper-X, 과제당 20회): USB, Charger, 평균
TABLE9 = {
    "GR00T_N1.5": [15.0, 25.0, 20.0],
    "GR00T_N1.5_torque": [25.0, 10.0, 17.5],
    "TA-VLA": [70.0, 55.0, 62.5],
    "ForceLDM_RAFT": [80.0, 60.0, 70.0],
    "ForceLDM_DPFlow": [75.0, 70.0, 72.5],
}
# 표 10 (Box, Gear, 평균)
TABLE10 = {16: [100.0, 86.7, 93.4], 32: [100.0, 90.0, 95.0], 50: [90.0, 70.0, 80.0]}
# 표 7 (xArm 7): 시연 수, 프레임, 시간(h)
TABLE7 = {
    "USB": (100, 55_667, 0.52), "Gear": (80, 64_091, 0.59), "Box": (80, 71_795, 0.66),
    "Board": (80, 70_810, 0.66), "VGA": (80, 69_874, 0.65),
}
TABLE7_TOTAL = (420, 332_237, 3.08)
TABLE7_PIPER = {"USB": (100, 48_438, 0.45), "Charger": (100, 41_651, 0.39)}
TABLE7_PIPER_TOTAL = (200, 90_089, 0.83)
HF_CARD = {"episodes": 474, "frames": 362_339, "fps": 30, "revision": "ee424c789ee8e43c95d34d08ba88c9f6b39870f6",
           "tasks_listed": ["USB insertion", "gear assembly", "box flipping", "board wiping", "VGA insertion", "cucumber peeling"],
           "total_bytes": 9_560_254_738}
FAVLA_TABLE4 = {"USB": (80, 44_716), "Gear": (80, 58_038), "Box": (50, 47_476), "Board": (50, 48_020), "Cucumber": (50, 30_102)}
# FAVLA v3 그림 5에 적힌 막대 값 (같은 xArm 7, 같은 시행 수 USB 25·Gear 30·Box 20·Board 20, LoRA 미세조정)
FAVLA_FIG5 = {
    "pi0": [52.0, 63.3, 50.0, 10.0], "TA-VLA*": [88.0, 76.6, 50.0, 60.0], "TA-VLA": [56.0, 80.0, 80.0, 50.0],
    "ForceVLA": [72.0, 70.0, 80.0, 50.0], "FAVLA": [88.0, 90.0, 95.0, 75.0],
}


def count_from_pct(p, n):
    """반올림된 백분율 p와 시행 수 n에서 성공 수 k를 복원한다. 맞는 정수가 없으면 None."""
    k = int(round(p * n / 100))
    ok = abs(100 * k / n - p) <= 0.05 + 1e-9
    return k if ok else None


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return [float(x) for x in adj]


def stratified_exact(strata):
    """층화(과제별) 2×2 표의 조건부 정확 검정. strata = [(k1, n1, k2, n2), ...].
    귀무가설(공통 오즈비 1)에서 첫 행 성공 수의 합 S는 초기하 분포들의 합성곱이다.
    한쪽 p = P(S >= 관측), 양쪽 p = 관측 확률 이하인 값들의 확률 합. MH 오즈비도 돌려준다."""
    dist = np.array([1.0])
    lo_total = 0
    s_obs = 0
    num = den = 0.0
    for k1, n1, k2, n2 in strata:
        t = k1 + k2
        N = n1 + n2
        lo, hi = max(0, t - n2), min(n1, t)
        pmf = stats.hypergeom.pmf(np.arange(lo, hi + 1), N, t, n1)
        dist = np.convolve(dist, pmf)
        lo_total += lo
        s_obs += k1
        a, b, c, d = k1, n1 - k1, k2, n2 - k2
        num += a * d / N
        den += b * c / N
    idx = s_obs - lo_total
    p_one = float(dist[idx:].sum())
    p_two = float(dist[dist <= dist[idx] * (1 + 1e-9)].sum())
    or_mh = num / den if den > 0 else float("inf")
    return {"p_one_sided": p_one, "p_two_sided": min(1.0, p_two), "or_mh": or_mh}


def mean1(xs):
    return round(sum(xs) / len(xs), 2)


def v1_table1():
    out = {"n": TASK_N, "rows": {}}
    counts = {}
    for m in METHODS:
        vals = TABLE1[m]
        ks = [count_from_pct(v, TASK_N[t]) for v, t in zip(vals[:5], TASKS)]
        counts[m] = ks
        exact = [100 * k / TASK_N[t] for k, t in zip(ks, TASKS)]
        pooled_k, pooled_n = sum(ks), sum(TASK_N.values())
        out["rows"][m] = {
            "counts": dict(zip(TASKS, ks)),
            "all_on_grid": all(k is not None for k in ks),
            "reported_avg": vals[5],
            "macro_avg_of_rounded_cells": mean1(vals[:5]),
            "macro_avg_exact": mean1(exact),
            "pooled_trials": f"{pooled_k}/{pooled_n}",
            "pooled_pct": round(100 * pooled_k / pooled_n, 2),
            "wilson95": {t: wilson(k, TASK_N[t]) for t, k in zip(TASKS, ks)},
            "wilson95_pooled": wilson(pooled_k, pooled_n),
        }
    # Ours 대 각 기준선: 과제별 Fisher, Holm(25개), 층화 정확 검정
    comps = []
    for m in METHODS[:-1]:
        for t, k_o, k_b in zip(TASKS, counts["Ours"], counts[m]):
            comps.append((m, t, fisher(k_o, TASK_N[t], k_b, TASK_N[t])))
    adj = holm([c[2] for c in comps])
    out["fisher_ours_vs_baseline"] = [
        {"baseline": m, "task": t, "p": round(p, 4), "p_holm25": round(a, 4)} for (m, t, p), a in zip(comps, adj)
    ]
    out["n_task_comparisons_p_lt_005"] = sum(1 for c in comps if c[2] < 0.05)
    out["n_task_comparisons_holm_lt_005"] = sum(1 for a in adj if a < 0.05)
    strat = {}
    for m in METHODS[:-1]:
        s = stratified_exact([(k_o, TASK_N[t], k_b, TASK_N[t]) for t, k_o, k_b in zip(TASKS, counts["Ours"], counts[m])])
        strat[m] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}
    out["stratified_ours_vs_baseline"] = strat
    out["strongest_baseline_per_task"] = {
        t: max(METHODS[:-1], key=lambda m: TABLE1[m][i]) for i, t in enumerate(TASKS)
    }
    # 과제별로 가장 강한 기준선과의 비교
    best = {}
    for i, t in enumerate(TASKS):
        bm = max(METHODS[:-1], key=lambda m: counts[m][i])
        best[t] = {"baseline": bm, "ours": f"{counts['Ours'][i]}/{TASK_N[t]}", "base": f"{counts[bm][i]}/{TASK_N[t]}",
                   "diff_pp": round(100 * (counts["Ours"][i] - counts[bm][i]) / TASK_N[t], 1),
                   "p": round(fisher(counts["Ours"][i], TASK_N[t], counts[bm][i], TASK_N[t]), 4)}
    out["ours_vs_strongest_per_task"] = best
    out["text_checks"] = {
        "ours_minus_seer_avg_pp": round(TABLE1["Ours"][5] - TABLE1["Seer_w_force"][5], 1),
        "claim_14.9": True,
    }
    return out, counts


def v2_table2():
    out = {"n_per_condition": OOD_N, "rows": {}}
    counts = {}
    for m in METHODS:
        vals = TABLE2[m]
        ks = [count_from_pct(v, OOD_N) for v in vals[:6]]
        counts[m] = ks
        exact = [100 * k / OOD_N for k in ks]
        out["rows"][m] = {
            "counts": dict(zip(OOD_COLS, ks)), "all_on_grid": all(k is not None for k in ks),
            "reported_avg": vals[6], "macro_avg_of_rounded_cells": mean1(vals[:6]), "macro_avg_exact": mean1(exact),
            "pooled": f"{sum(ks)}/{6 * OOD_N}", "wilson95_pooled": wilson(sum(ks), 6 * OOD_N),
            "wilson95": {c: wilson(k, OOD_N) for c, k in zip(OOD_COLS, ks)},
        }
    comps = []
    for m in METHODS[:-1]:
        for c, k_o, k_b in zip(OOD_COLS, counts["Ours"], counts[m]):
            comps.append((m, c, fisher(k_o, OOD_N, k_b, OOD_N)))
    adj = holm([c[2] for c in comps])
    out["fisher_ours_vs_baseline"] = [
        {"baseline": m, "cond": c, "p": round(p, 4), "p_holm30": round(a, 4)} for (m, c, p), a in zip(comps, adj)
    ]
    out["n_cond_comparisons_p_lt_005"] = sum(1 for c in comps if c[2] < 0.05)
    out["n_cond_comparisons_holm_lt_005"] = sum(1 for a in adj if a < 0.05)
    out["stratified_ours_vs_baseline"] = {
        m: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in
            stratified_exact([(k_o, OOD_N, k_b, OOD_N) for k_o, k_b in zip(counts["Ours"], counts[m])]).items()}
        for m in METHODS[:-1]
    }
    # 조건별 최강 기준선과의 차이 (동률 포함)
    best = {}
    for i, c in enumerate(OOD_COLS):
        bk = max(counts[m][i] for m in METHODS[:-1])
        bms = [m for m in METHODS[:-1] if counts[m][i] == bk]
        best[c] = {"baselines": bms, "ours": counts["Ours"][i], "best_base": bk,
                   "p": round(fisher(counts["Ours"][i], OOD_N, bk, OOD_N), 4)}
    out["ours_vs_strongest_per_condition"] = best
    # 표 4·5의 OOD 칸이 두 조건 합산(30회)이라면 Ours의 값: USB = (Object + Occlusion)/30, Box = (Material + Size)/30
    o = counts["Ours"]
    out["pooled_two_conditions_ours"] = {
        "USB": {"k": o[0] + o[1], "pct": round(100 * (o[0] + o[1]) / 30, 2)},
        "Box": {"k": o[4] + o[5], "pct": round(100 * (o[4] + o[5]) / 30, 2)},
    }
    out["pooled_two_conditions_pi0_w_force"] = {
        "USB": round(100 * (counts["pi0_w_force"][0] + counts["pi0_w_force"][1]) / 30, 2),
        "Box": round(100 * (counts["pi0_w_force"][4] + counts["pi0_w_force"][5]) / 30, 2),
    }
    out["text_checks"] = {"ours_minus_seer_avg_pp": round(TABLE2["Ours"][6] - TABLE2["Seer_w_force"][6], 1)}
    return out, counts


def v3_table3():
    out = {"n_assumed": dict(zip(["USB", "Box", "VGA"], T3_N)), "rows": {}}
    counts = {}
    for m, vals in TABLE3.items():
        ks = [count_from_pct(v, n) for v, n in zip(vals[:3], T3_N)]
        counts[m] = ks
        out["rows"][m] = {"counts": ks, "all_on_grid": all(k is not None for k in ks), "reported_avg": vals[3],
                          "macro_avg": mean1(vals[:3]), "pooled": f"{sum(ks)}/{sum(T3_N)}"}
    full = counts["force_motion"]
    out["full_vs_variant"] = {}
    for m in ("motion_only", "force_only", "visual_force"):
        ks = counts[m]
        out["full_vs_variant"][m] = {
            "per_task_p": [round(fisher(a, n, b, n), 4) for a, b, n in zip(full, ks, T3_N)],
            "stratified": {k: round(v, 6) for k, v in stratified_exact([(a, n, b, n) for a, b, n in zip(full, ks, T3_N)]).items()},
        }
    out["consistency_with_table1_ours"] = {"USB": TABLE1["Ours"][0], "Box": TABLE1["Ours"][2], "VGA": TABLE1["Ours"][4],
                                           "table3_full": TABLE3["force_motion"][:3]}
    return out


def v4_tables45():
    ns15 = {"USB_ID": 25, "USB_OOD": 15, "Box_ID": 20, "Box_OOD": 15, "VGA": 20}
    ns30 = {"USB_ID": 25, "USB_OOD": 30, "Box_ID": 20, "Box_OOD": 30, "VGA": 20}
    out = {"grid_check": {}, "rows": {}}
    allrows = {**{f"T4_{k}": v for k, v in TABLE4.items()}, **{f"T5_{k}": v for k, v in TABLE5.items()}}
    off15, off30 = [], []
    for name, vals in allrows.items():
        g15 = {c: count_from_pct(v, ns15[c]) for c, v in zip(AB_COLS, vals[:5])}
        g30 = {c: count_from_pct(v, ns30[c]) for c, v in zip(AB_COLS, vals[:5])}
        off15 += [f"{name}:{c}={vals[i]}" for i, c in enumerate(AB_COLS) if g15[c] is None]
        off30 += [f"{name}:{c}={vals[i]}" for i, c in enumerate(AB_COLS) if g30[c] is None]
        exact30 = [100 * g30[c] / ns30[c] if g30[c] is not None else vals[i] for i, c in enumerate(AB_COLS)]
        out["rows"][name] = {"counts_if_ood30": g30, "reported_avg": vals[5], "macro_avg_of_rounded_cells": mean1(vals[:5]),
                             "macro_avg_exact": mean1(exact30)}
    out["grid_check"]["ood_cells_off_grid_if_15_trials"] = off15
    out["grid_check"]["cells_off_grid_if_ood_30_trials"] = off30
    out["grid_check"]["n_ood_cells"] = 2 * len(allrows)
    # 표 5 '74.1' 재현 시도: 칸 하나를 다른 값으로 바꿔 평균 74.1(±0.05)이 되는 정수 시행 값이 있는지
    vals = TABLE5["wo_progressive_noise"]
    target_lo, target_hi = 74.05 * 5, 74.15 * 5
    hits = []
    for i, c in enumerate(AB_COLS):
        n = ns30[c]
        for k in range(n + 1):
            alt = vals[:5].copy()
            alt[i] = round(100 * k / n, 1)
            if target_lo - 1e-9 <= sum(alt) <= target_hi + 1e-9:
                hits.append({"col": c, "value": alt[i], "orig": vals[i]})
    out["T5_wo_PN_avg_74.1_single_cell_alternatives"] = hits
    out["T5_wo_PN_avg_recomputed"] = mean1(vals[:5])
    # 소거 검정 (ID 시행 수는 표 1과 같고, OOD는 두 조건 합산 30회 가정)
    full = [count_from_pct(v, ns30[c]) for v, c in zip(TABLE5["full"][:5], AB_COLS)]
    tests = {}
    for name, vals in [("wo_Ldistill", TABLE4["wo_Ldistill"]), ("wo_LT", TABLE4["wo_LT"]), ("wo_stopgrad", TABLE4["wo_stopgrad"]),
                       ("joint_prediction", TABLE5["joint_prediction"]), ("wo_progressive_noise", TABLE5["wo_progressive_noise"])]:
        ks = [count_from_pct(v, ns30[c]) for v, c in zip(vals[:5], AB_COLS)]
        per = {c: {"full": f"{a}/{ns30[c]}", "variant": f"{b}/{ns30[c]}", "diff_pp": round(100 * (a - b) / ns30[c], 1),
                   "p": round(fisher(a, ns30[c], b, ns30[c]), 4)} for c, a, b in zip(AB_COLS, full, ks)}
        id_cols = ["USB_ID", "Box_ID", "VGA"]
        ood_cols = ["USB_OOD", "Box_OOD"]
        idx = {c: i for i, c in enumerate(AB_COLS)}
        tests[name] = {
            "per_column": per,
            "stratified_all": {k: round(v, 6) for k, v in stratified_exact([(full[i], ns30[c], ks[i], ns30[c]) for c, i in idx.items()]).items()},
            "stratified_ID": {k: round(v, 6) for k, v in stratified_exact([(full[idx[c]], ns30[c], ks[idx[c]], ns30[c]) for c in id_cols]).items()},
            "stratified_OOD": {k: round(v, 6) for k, v in stratified_exact([(full[idx[c]], ns30[c], ks[idx[c]], ns30[c]) for c in ood_cols]).items()},
            "pooled_ID": f"{sum(full[idx[c]] for c in id_cols)}/{sum(ns30[c] for c in id_cols)} vs {sum(ks[idx[c]] for c in id_cols)}/{sum(ns30[c] for c in id_cols)}",
            "pooled_OOD": f"{sum(full[idx[c]] for c in ood_cols)}/60 vs {sum(ks[idx[c]] for c in ood_cols)}/60",
            "drop_ID_pp_mean": round(np.mean([100 * (full[idx[c]] - ks[idx[c]]) / ns30[c] for c in id_cols]), 2),
            "drop_OOD_pp_mean": round(np.mean([100 * (full[idx[c]] - ks[idx[c]]) / ns30[c] for c in ood_cols]), 2),
        }
    out["ablation_tests_ood30_assumed"] = tests
    # 'w/o L_distill' 행과 표 1·2의 π0 w/ Force를 같은 다섯 칸으로 맞춘 비교
    p_w = TABLE1["pi0_w_force"]
    pw_usb_ood = (count_from_pct(TABLE2["pi0_w_force"][0], 15) + count_from_pct(TABLE2["pi0_w_force"][1], 15)) / 30 * 100
    pw_box_ood = (count_from_pct(TABLE2["pi0_w_force"][4], 15) + count_from_pct(TABLE2["pi0_w_force"][5], 15)) / 30 * 100
    pw5 = [p_w[0], pw_usb_ood, p_w[2], pw_box_ood, p_w[4]]
    out["pi0_w_force_on_ablation_columns"] = {"values": [round(v, 1) for v in pw5], "avg": mean1(pw5),
                                              "wo_Ldistill_avg": TABLE4["wo_Ldistill"][5]}
    return out


def v5_piper():
    n = 20
    out = {"n": n, "rows": {}}
    ks = {}
    for m, vals in TABLE9.items():
        k = [count_from_pct(v, n) for v in vals[:2]]
        ks[m] = k
        out["rows"][m] = {"counts": k, "avg_reported": vals[2], "avg": mean1(vals[:2]), "pooled": f"{sum(k)}/40",
                          "wilson95_pooled": wilson(sum(k), 40)}
    def comp(a, b):
        return {"USB_p": round(fisher(ks[a][0], n, ks[b][0], n), 4), "Charger_p": round(fisher(ks[a][1], n, ks[b][1], n), 4),
                "stratified": {k: round(v, 6) for k, v in stratified_exact([(ks[a][0], n, ks[b][0], n), (ks[a][1], n, ks[b][1], n)]).items()}}
    out["ForceLDM_vs_TA-VLA"] = comp("ForceLDM_RAFT", "TA-VLA")
    out["ForceLDM_vs_GR00T"] = comp("ForceLDM_RAFT", "GR00T_N1.5")
    out["DPFlow_vs_RAFT"] = comp("ForceLDM_DPFlow", "ForceLDM_RAFT")
    out["GR00T_torque_vs_GR00T"] = comp("GR00T_N1.5_torque", "GR00T_N1.5")
    return out


def v6_horizon(counts1):
    ns = [20, 30]
    out = {"n_assumed": {"Box": 20, "Gear": 30}, "rows": {}}
    ks = {}
    for h, vals in TABLE10.items():
        k = [count_from_pct(v, n) for v, n in zip(vals[:2], ns)]
        ks[h] = k
        exact = [100 * kk / n for kk, n in zip(k, ns)]
        out["rows"][str(h)] = {"counts": k, "reported_avg": vals[2], "avg_of_rounded": round((vals[0] + vals[1]) / 2, 3),
                               "avg_exact": round(sum(exact) / 2, 3), "pooled": f"{sum(k)}/50"}
    out["H32_vs_H50"] = {"Box_p": round(fisher(ks[32][0], 20, ks[50][0], 20), 4), "Gear_p": round(fisher(ks[32][1], 30, ks[50][1], 30), 4),
                         "stratified": {k: round(v, 6) for k, v in stratified_exact([(ks[32][0], 20, ks[50][0], 20), (ks[32][1], 30, ks[50][1], 30)]).items()}}
    out["H16_vs_H32"] = {"stratified": {k: round(v, 6) for k, v in stratified_exact([(ks[32][0], 20, ks[16][0], 20), (ks[32][1], 30, ks[16][1], 30)]).items()}}
    ours_box, ours_gear = counts1["Ours"][2], counts1["Ours"][1]
    out["table1_vs_table10_H32"] = {
        "Box": {"table1": f"{ours_box}/20", "table10": f"{ks[32][0]}/20", "p": round(fisher(ks[32][0], 20, ours_box, 20), 4)},
        "Gear": {"table1": f"{ours_gear}/30", "table10": f"{ks[32][1]}/30", "p": round(fisher(ks[32][1], 30, ours_gear, 30), 4)},
        "avg_table1_cells": round((TABLE1["Ours"][2] + TABLE1["Ours"][1]) / 2, 2), "avg_table10_H32": TABLE10[32][2],
    }
    return out


def v7_dataset():
    rows = {}
    for t, (eps, fr, hrs) in TABLE7.items():
        rows[t] = {"episodes": eps, "frames": fr, "hours_reported": hrs, "hours_at_30Hz": round(fr / 30 / 3600, 4),
                   "frames_per_episode": round(fr / eps, 1), "seconds_per_episode": round(fr / eps / 30, 2)}
    tot_eps = sum(v[0] for v in TABLE7.values())
    tot_fr = sum(v[1] for v in TABLE7.values())
    piper = {t: {"hours_at_30Hz": round(fr / 30 / 3600, 4), "hours_reported": hrs} for t, (eps, fr, hrs) in TABLE7_PIPER.items()}
    diff_eps = HF_CARD["episodes"] - tot_eps
    diff_fr = HF_CARD["frames"] - tot_fr
    return {
        "xarm_rows": rows, "xarm_sum_episodes": tot_eps, "xarm_sum_frames": tot_fr, "xarm_total_reported": TABLE7_TOTAL,
        "xarm_total_hours_at_30Hz": round(tot_fr / 30 / 3600, 4),
        "sum_of_rounded_hours": round(sum(v[2] for v in TABLE7.values()), 2),
        "piper_rows": piper, "piper_sum_frames": sum(v[1] for v in TABLE7_PIPER.values()), "piper_total_reported": TABLE7_PIPER_TOTAL,
        "hf_card": HF_CARD, "hf_minus_table7": {"episodes": diff_eps, "frames": diff_fr,
                                               "frames_per_extra_episode": round(diff_fr / diff_eps, 1),
                                               "seconds_per_extra_episode": round(diff_fr / diff_eps / 30, 2)},
        "favla_table4": FAVLA_TABLE4,
        "favla_cucumber_frames_equals_hf_extra": FAVLA_TABLE4["Cucumber"][1] == diff_fr,
        "favla_cucumber_episodes": FAVLA_TABLE4["Cucumber"][0],
    }


def v8_params():
    def gemma(width, depth, mlp, heads, kv, hd, vocab=0):
        per = width * heads * hd + 2 * width * kv * hd + heads * hd * width + 3 * width * mlp + 2 * width
        return per * depth + width + vocab * width
    g2b = gemma(2048, 18, 16_384, 8, 1, 256, vocab=257_152)
    g300 = gemma(1024, 18, 4096, 8, 1, 256)
    # SigLIP So400m/14, 224 입력(256 패치), 출력 투영 1152 -> 2048
    w, d, mlp = 1152, 27, 4304
    per = 4 * w * w + 4 * w + 2 * w * mlp + mlp + w + 4 * w
    siglip = per * d + 14 * 14 * 3 * w + w + 256 * w + 2 * w + w * 2048 + 2048
    lin = lambda i, o: i * o + o  # noqa: E731
    W, A = 1024, 32
    extras = {
        "time_mlp_student_teacher": 2 * (lin(2 * W, W) + lin(W, W)),
        "state_proj_x2": 2 * lin(A, W), "action_in_proj_x2": 2 * lin(A, W), "action_out_proj_x2": 2 * lin(W, A),
        "history_force_proj_x2": 2 * lin(10 * 6, W), "future_force_proj_teacher": lin(32 * 6, W),
        "student_force_query_and_unused_mask_token": 2 * W,
        "force_distill_projector": lin(W, W) + lin(W, W), "flow_distill_projector": lin(W, W) + lin(W, W),
        "flow_queries_student_teacher_and_embedding": 3 * 16 * W,
        "flow_vae_proj_in_out_norm": lin(4 * 4, W) + lin(W, W) + 2 * W,
        "flow_qkv_proj": 3 * lin(W, W),
    }
    extra_total = sum(extras.values())
    total = g2b + siglip + 2 * g300 + extra_total
    pi0_extras = lin(A, W) + lin(A, W) + lin(2 * W, W) + lin(W, W) + lin(W, A)
    pi0_total = g2b + siglip + g300 + pi0_extras
    student_inference = g2b + siglip + g300 + lin(A, W) + lin(A, W) + lin(W, A) + lin(2 * W, W) + lin(W, W) + lin(60, W) + W + 16 * W
    # 학습 비용 산술 (측정 전 추정). 6 × (파라미터 × 토큰) 근사. 임베딩 표(257,152 × 2048)는 곱셈이 없어 빼고,
    # 주의(attention)의 토큰 제곱 항과 SDXL-VAE 부호화(앞먹임만)는 뺀다. 접두 토큰 = 이미지 2 × 256 + 언어 최대 48,
    # 접미 토큰 = 학생·교사 각 51. 배치 16, 30,000걸음, A100 bf16 최고 312 TFLOP/s.
    emb = 257_152 * 2048
    tok_prefix, tok_suffix = 2 * 256 + 48, 51
    nt = (g2b - emb) * tok_prefix + siglip * 2 * 256 + 2 * g300 * tok_suffix
    flops_sample = 6 * nt
    flops_total = flops_sample * 16 * 30_000
    a100 = 312e12
    gpu_hours = {f"mfu_{m}": round(flops_total / (a100 * m) / 3600, 1) for m in (0.25, 0.4)}
    # 학습 상태 메모리: 파라미터 fp32 4 + 기울기 4 + AdamW 두 모멘트 8 바이트 (활성값 제외)
    mem_train_gb = round(total * 16 / 1e9, 1)
    mem_infer_bf16_gb = round(student_inference * 2 / 1e9, 1)
    return {
        "train_cost_estimate": {"param_token_products_per_sample": nt, "flops_per_sample": flops_sample,
                                "flops_total_30k_steps_batch16": flops_total, "a100_bf16_peak_flops": a100,
                                "a100_hours": gpu_hours, "train_state_memory_gb_fp32_adamw": mem_train_gb,
                                "student_inference_weights_bf16_gb": mem_infer_bf16_gb,
                                "note": "측정 전 산술. 6NT 근사, 임베딩·주의 제곱 항·VAE 부호화 제외, 활성값 메모리 제외"},
        "gemma_2b": g2b, "siglip_so400m": siglip, "backbone": g2b + siglip, "gemma_300m_expert": g300,
        "extras": extras, "extras_total": extra_total, "forceldm_trainable_total": total,
        "paper_claim": {"total_B": 3.56, "backbone_B": 2.92, "expert_M": 311},
        "pi0_total": pi0_total, "student_inference_params": student_inference,
        "suffix_tokens": {"pi0": 1 + 32, "forceldm_student": 1 + 1 + 1 + 16 + 32, "forceldm_teacher": 1 + 1 + 1 + 16 + 32},
        "prefix_tokens": {"images": 2 * 256, "language_max": 48},
        "not_loaded_from_pi0_checkpoint_by_name": ["state_proj_*", "action_in_proj_*", "action_out_proj_*", "student/teacher_time_mlp_*"],
        "not_loaded_param_count": 2 * (lin(A, W) + lin(A, W) + lin(W, A) + lin(2 * W, W) + lin(W, W)),
    }


def v9_noise():
    steps = 30_000
    smax, ps, pe = 0.3, 0.3, 0.7
    sig = lambda p: smax * min(max((p - ps) / max(pe - ps, 1e-6), 0.0), 1.0)  # noqa: E731
    prog = lambda s: s / max(steps - 1, 1)  # noqa: E731
    first_nonzero = next(s for s in range(steps) if sig(prog(s)) > 0)
    first_max = next(s for s in range(steps) if sig(prog(s)) >= smax - 1e-12)
    mean_sigma = float(np.mean([sig(prog(s)) for s in range(steps)]))
    rng = np.random.default_rng(0)
    D = 1024
    cos = []
    for _ in range(2000):
        q = rng.normal(size=D) * 0.02
        rms = np.sqrt(np.mean(q ** 2) + 1e-6)
        qn = q + smax * rms * rng.normal(size=D)
        cos.append(float(q @ qn / np.linalg.norm(q) / np.linalg.norm(qn)))
    # 주의: 코드의 RMS에는 +1e-6이 들어 있다. 질의 값이 0.02 척도면 RMS^2 = 4e-4라 영향이 작다.
    return {"sigma_max": smax, "p_start": ps, "p_end": pe, "steps": steps,
            "first_step_with_noise": first_nonzero, "first_step_at_max": first_max,
            "fraction_of_steps_at_max": round((steps - first_max) / steps, 4), "mean_sigma_over_training": round(mean_sigma, 4),
            "cos_query_vs_noisy_query_mean": round(float(np.mean(cos)), 4), "cos_theory_1_over_sqrt_1_plus_s2": round(1 / math.sqrt(1 + smax ** 2), 4),
            "noise_norm_over_query_norm": smax, "seed": 0, "n_draws": 2000,
            "default_config_pi0_forceldm_sigma_max": 0.0, "noise_config_pi0_forceldm_noise_sigma_max": 0.3}


def v10_lr():
    peak, end, warm, decay = 2.5e-5, 2.5e-6, 1000, 30_000
    init = peak / (warm + 1)

    def lr(s):
        if s < warm:
            return init + (peak - init) * s / warm
        t = min(s - warm, decay - warm) / (decay - warm)
        return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * t))
    return {"init": init, "at_0": lr(0), "at_1000": lr(1000), "at_15000": lr(15_000), "at_29999": lr(29_999),
            "paper": "cosine 2.5e-5 -> 2.5e-6 after 1,000 warmup steps", "optax": "warmup_cosine_decay_schedule(decay_steps=30000 includes warmup)"}


def v11_flow():
    H = W = 224
    scale = 0.08 * math.sqrt(H * H + W * W)
    nat_w, nat_h = 640, 360
    ratio = max(nat_w / W, nat_h / H)
    rh, rw = int(nat_h / ratio), int(nat_w / ratio)
    diag_nat = math.sqrt(nat_w ** 2 + nat_h ** 2)
    return {"magnitude_scale_px": round(scale, 3), "flow_units": "원 해상도(640x360) 화소, 224 상자로 줄일 때 벡터 값은 그대로",
            "resize_ratio": round(ratio, 4), "resized_content_hw": [rh, rw], "padding_rows_total": H - rh,
            "content_area_fraction": round(rh * rw / (H * W), 4),
            "saturation_as_fraction_of_native_diagonal": round(scale / diag_nat, 4),
            "videojam_sigma_if_on_native": 0.08, "saturation_px_if_scale_on_native": round(0.08 * diag_nat, 2),
            "saturation_in_224_pixels": round(scale / ratio, 2),
            "per_frame_motion_at_saturation_native_px": round(scale / 32, 3), "future_step": 32, "fps": 30,
            "future_window_s": round(32 / 30, 3)}


def v12_favla(counts1):
    tasks4 = ["USB", "Gear", "Box", "Board"]
    rows = {}
    pairs = [("pi0", "pi0_wo_force"), ("TA-VLA*", "pi0_w_force"), ("TA-VLA", "TA-VLA"), ("ForceVLA", "ForceVLA")]
    for fav, ldm in pairs:
        diffs = [round(TABLE1[ldm][i] - FAVLA_FIG5[fav][i], 1) for i in range(4)]
        rows[f"{fav} (FAVLA) / {ldm} (ForceLDM)"] = {
            "favla": FAVLA_FIG5[fav], "forceldm": TABLE1[ldm][:4], "forceldm_minus_favla_pp": diffs,
            "max_abs_diff_pp": max(abs(d) for d in diffs)}
    fav_k = [count_from_pct(v, TASK_N[t]) for v, t in zip(FAVLA_FIG5["FAVLA"], tasks4)]
    ours_k = counts1["Ours"][:4]
    rows["FAVLA (FAVLA) / Ours (ForceLDM)"] = {
        "favla": FAVLA_FIG5["FAVLA"], "forceldm": TABLE1["Ours"][:4],
        "forceldm_minus_favla_pp": [round(TABLE1["Ours"][i] - FAVLA_FIG5["FAVLA"][i], 1) for i in range(4)],
        "favla_counts": fav_k, "ours_counts": ours_k,
        "pooled_4task": f"{sum(ours_k)}/{sum(TASK_N[t] for t in tasks4)} vs {sum(fav_k)}/{sum(TASK_N[t] for t in tasks4)}",
        "stratified": {k: round(v, 6) for k, v in stratified_exact([(a, TASK_N[t], b, TASK_N[t]) for a, b, t in zip(ours_k, fav_k, tasks4)]).items()},
    }
    return {"note": "두 논문은 학습 데이터(FAVLA 310편, ForceLDM 420편)와 미세조정(LoRA 대 전체)이 달라 직접 비교 대상이 아니다. 같은 이름의 기준선 값이 설정에 따라 얼마나 달라지는지 보는 참고 값이다.",
            "favla_version": "arXiv:2602.23648 v3, 그림 5에 적힌 값", "rows": rows}


def v13_power(counts1):
    out = {}
    for t, i in zip(TASKS, range(5)):
        n = TASK_N[t]
        k_o = counts1["Ours"][i]
        thr = max([k for k in range(n + 1) if fisher(k_o, n, k, n) < 0.05], default=None)
        out[t] = {"ours": f"{k_o}/{n}", "max_baseline_k_for_p_lt_005": thr,
                  "max_baseline_pct": None if thr is None else round(100 * thr / n, 1),
                  "needed_gap_pp": None if thr is None else round(100 * (k_o - thr) / n, 1)}
    # OOD 15회
    for c, i in zip(OOD_COLS, range(6)):
        pass
    k = 13
    thr = max([kk for kk in range(16) if fisher(k, 15, kk, 15) < 0.05], default=None)
    out["OOD_15_if_ours_13"] = {"max_baseline_k": thr, "needed_gap_pp": round(100 * (k - thr) / 15, 1)}
    # 표 5 w/o PN 대 Full을 같은 효과 크기로 유의하게 하려면 필요한 시행 수(근사, 정규 근사 두 비율 검정, 검정력 0.8)
    def n_needed(p1, p2, alpha=0.05, power=0.8):
        za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
        pbar = (p1 + p2) / 2
        num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        return math.ceil(num / (p1 - p2) ** 2)
    out["n_per_arm_for_power08"] = {
        "full_vs_woPN_OOD_pooled_0.767_vs_0.567": n_needed(46 / 60, 34 / 60),
        "full_vs_woPN_ID_pooled_0.909_vs_0.862": n_needed(59 / 65, 56 / 65),
        "ours_vs_seer_ID_pooled": n_needed(100 / 115, 83 / 115),
        "forceldm_vs_tavla_piper": n_needed(28 / 40, 25 / 40),
    }
    return out


def main():
    res = {"paper": "arXiv:2611.03294 v1", "assumptions": {
        "table1_trials": TASK_N, "table2_trials_per_condition": OOD_N,
        "tables3_5_trials": "ID 칸은 표 1과 같은 과제 시행 수(USB 25, Box 20, VGA 20), OOD 칸은 두 조건 합산 30회(V4에서 근거)",
        "table10_trials": "Box 20, Gear 30 (표 1과 같다고 가정)", "piper_trials": 20}}
    v1, counts1 = v1_table1()
    v2, _ = v2_table2()
    res["V1_table1"] = v1
    res["V2_table2"] = v2
    res["V3_table3"] = v3_table3()
    res["V4_tables45"] = v4_tables45()
    res["V5_piper"] = v5_piper()
    res["V6_horizon"] = v6_horizon(counts1)
    res["V7_dataset"] = v7_dataset()
    res["V8_params"] = v8_params()
    res["V9_noise"] = v9_noise()
    res["V10_lr"] = v10_lr()
    res["V11_flow"] = v11_flow()
    res["V12_favla"] = v12_favla(counts1)
    res["V13_power"] = v13_power(counts1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    # 요약 출력
    print("V1 avg check:", {m: (v["reported_avg"], v["macro_avg_of_rounded_cells"], v["pooled_pct"]) for m, v in v1["rows"].items()})
    print("V1 strongest per task:", v1["ours_vs_strongest_per_task"])
    print("V1 stratified:", {m: (v["p_two_sided"], round(v["or_mh"], 2)) for m, v in v1["stratified_ours_vs_baseline"].items()})
    print("V1 #p<.05:", v1["n_task_comparisons_p_lt_005"], "#holm<.05:", v1["n_task_comparisons_holm_lt_005"])
    print("V2 strongest:", v2["ours_vs_strongest_per_condition"])
    print("V2 stratified:", {m: v["p_two_sided"] for m, v in v2["stratified_ours_vs_baseline"].items()}, "#p<.05", v2["n_cond_comparisons_p_lt_005"], "#holm", v2["n_cond_comparisons_holm_lt_005"])
    print("V2 pooled two cond:", v2["pooled_two_conditions_ours"])
    v4 = res["V4_tables45"]
    print("V4 off-grid 15:", len(v4["grid_check"]["ood_cells_off_grid_if_15_trials"]), "of", v4["grid_check"]["n_ood_cells"], "off-grid 30:", v4["grid_check"]["cells_off_grid_if_ood_30_trials"])
    print("V4 74.1 alt:", v4["T5_wo_PN_avg_74.1_single_cell_alternatives"], "recomputed", v4["T5_wo_PN_avg_recomputed"])
    for k, v in v4["ablation_tests_ood30_assumed"].items():
        print("  ", k, v["stratified_all"]["p_two_sided"], "ID", v["stratified_ID"]["p_two_sided"], "OOD", v["stratified_OOD"]["p_two_sided"], v["pooled_ID"], v["pooled_OOD"], v["drop_ID_pp_mean"], v["drop_OOD_pp_mean"])
    print("V4 pi0 w/ force on ablation cols:", v4["pi0_w_force_on_ablation_columns"])
    print("V5:", {k: v for k, v in res["V5_piper"].items() if k != "rows"})
    print("V6:", res["V6_horizon"]["rows"], res["V6_horizon"]["H32_vs_H50"], res["V6_horizon"]["table1_vs_table10_H32"])
    print("V7:", res["V7_dataset"]["hf_minus_table7"], res["V7_dataset"]["favla_cucumber_frames_equals_hf_extra"])
    p = res["V8_params"]
    print("V8:", p["backbone"], p["gemma_300m_expert"], p["extras_total"], p["forceldm_trainable_total"], p["pi0_total"], p["student_inference_params"], p["not_loaded_param_count"])
    print("V9:", res["V9_noise"])
    print("V10:", res["V10_lr"])
    print("V11:", res["V11_flow"])
    print("V12:", {k: v["forceldm_minus_favla_pp"] for k, v in res["V12_favla"]["rows"].items()}, res["V12_favla"]["rows"]["FAVLA (FAVLA) / Ours (ForceLDM)"]["stratified"])
    print("V13:", res["V13_power"])


if __name__ == "__main__":
    main()
