"""FAVLA (arXiv:2602.23648 v3) 표와 그림에 적힌 수치를 다시 계산한다. 재현 실험은 하지 않는다.

입력은 논문 PDF에서 옮긴 값이다.
  - 그림 5 막대 값: 원문 8쪽의 막대 위 글자(pdftotext -bbox로 좌표 순서 확인)
  - 표 1, 2, 3, 4, 6, 7, 8과 부록 A.5의 지연 시간
  - v1(2026-02-27) 그림 6, 표 1의 값 (버전 비교용)
성공 횟수는 논문에 없다. 평가 시행 수(USB 25, Gear 30, Box 20, Board 20, Cucumber 25, 4.1절)와
막대의 퍼센트로 k = round(p * n / 100)을 되돌린 값이며, 모든 퍼센트가 정수 횟수로 설명되는지 함께 검사한다.
표 2(OOD)의 시행 수는 논문에 없어, 퍼센트가 허용하는 가장 작은 시행 수를 가정한다(결과에 "가정"으로 표시).

실행: python3 analysis/recompute.py   → analysis/recompute_results.json (numpy, scipy, 수 초)
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "recompute_results.json"

TASKS = ["USB", "Gear", "Box", "Board", "Cucumber"]
N_V3 = {"USB": 25, "Gear": 30, "Box": 20, "Board": 20, "Cucumber": 25}
N_V1 = {"USB": 25, "Gear": 30, "Box": 20, "Board": 10}
METHODS = ["pi0", "TA-VLA*", "TA-VLA", "ForceVLA", "FAVLA"]

# 그림 5 (v3): 과제별 막대 값(%)
FIG5 = {
    "USB":      [52.0, 88.0, 56.0, 72.0, 88.0],
    "Gear":     [63.3, 76.6, 80.0, 70.0, 90.0],
    "Box":      [50.0, 50.0, 80.0, 80.0, 95.0],
    "Board":    [10.0, 60.0, 50.0, 50.0, 75.0],
    "Cucumber": [40.0, 48.0, 72.0, 76.0, 96.0],
}
FIG5_AVG = [43.1, 64.5, 67.6, 69.6, 88.8]

# 그림 6 (v1): 방법 순서는 pi0, pi0+Force, TA-VLA, ForceVLA, FAVLA
FIG6_V1 = {
    "USB":   [48.0, 76.0, 36.0, 68.0, 80.0],
    "Gear":  [63.3, 80.0, 83.3, 70.0, 93.3],
    "Box":   [50.0, 50.0, 80.0, 80.0, 80.0],
    "Board": [10.0, 60.0, 50.0, 50.0, 70.0],
}
FIG6_V1_AVG = [42.8, 66.5, 62.3, 67.0, 80.8]

# 표 1 (v3, v1): 평균 최대 접촉력 (N)
T1_V3 = {"Gear": [12.5, 13.0, 13.5, 10.9, 7.6], "Box": [12.8, 13.9, 11.0, 12.6, 10.9]}
T1_V1 = {"Gear": [12.0, 13.0, 11.3, 10.9, 7.7], "Box": [12.2, 13.8, 10.0, 12.4, 9.9]}

# 표 2 (OOD): (과제, 설정, TA-VLA SR, TA-VLA MaxF, FAVLA SR, FAVLA MaxF)
T2 = [
    ("Gear", "Unseen colors", 70.0, 14.4, 75.0, 9.6),
    ("Gear", "Placement height", 60.0, 15.9, 80.0, 9.5),
    ("Gear", "Unseen geometry", 30.0, 20.6, 60.0, 13.6),
    ("Gear", "Background", 53.3, 14.4, 90.0, 8.2),
    ("Gear", "Camera viewpoint", 53.3, 17.8, 70.0, 12.2),
    ("Box", "Unseen geometry", 40.0, 14.6, 50.0, 15.2),
    ("Box", "Background", 80.0, 13.6, 95.0, 10.5),
    ("Box", "Camera viewpoint", 65.0, 14.4, 80.0, 10.1),
]

# 표 3 (절제): 구성 -> (Gear SR, Gear MaxF, Box SR, Box MaxF)
T3 = {
    "Vision-Only": (63.3, 12.5, 50.0, 12.8),
    "w/ Force Pred.": (70.0, 13.6, 70.0, 11.7),
    "w/ FAMI": (73.3, 12.0, 80.0, 10.1),
    "w/ FGDF (full)": (90.0, 7.6, 95.0, 10.9),
}
# 표 7 (스케줄러, FGDF 유지): (Gear SR, Gear MaxF, Box SR, Box MaxF)
T7 = {
    "Fixed 1:1": (76.6, 9.2, 85.0, 14.1),
    "Fixed 1:2": (83.3, 8.7, 95.0, 11.4),
    "Fixed 1:4": (86.6, 8.5, 95.0, 11.9),
    "Force threshold": (83.3, 9.0, 95.0, 11.1),
    "Current-force variance": (90.0, 8.6, 95.0, 11.8),
    "Predicted FAMI": (90.0, 7.6, 95.0, 10.9),
}
# 표 8 (고정 게이트): (Gear SR, Gear MaxF, Box SR, Box MaxF), None = 표의 대시
T8 = {
    "Fixed a=0.2": (80.0, 8.2, 55.0, 21.3),
    "Fixed a=0.5": (0.0, None, 40.0, 21.5),
    "Fixed a=0.8": (0.0, None, 0.0, None),
    "Learned FGDF": (90.0, 7.6, 95.0, 10.9),
}
T3_T7_N = {"Gear": 30, "Box": 20}


# ---------------------------------------------------------------- 도구
def counts(p, n):
    """퍼센트 p를 n회 시행의 정수 성공 횟수로 되돌린다. (k, |오차 %p|, 정수로 설명되는가)"""
    k = round(p * n / 100)
    err = abs(100 * k / n - p)
    return k, round(err, 3), err < 0.1  # 76.6은 76.67의 버림 표기라 0.1까지 허용한다


def wilson(k, n, z=1.959964):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def stratified_exact(pairs):
    """층(과제)별 2x2 표의 합. 각 층에서 첫 군의 성공 수는 주변합 고정 아래 초기하분포를 따르고,
    층 합의 분포는 합성곱이다. 양쪽 p는 관측 확률 이하인 꼬리를 모두 더한다.
    pairs = [(k1, n1, k2, n2), ...]"""
    dist = np.array([1.0])
    obs = 0
    for k1, n1, k2, n2 in pairs:
        tot_s = k1 + k2
        tot_n = n1 + n2
        lo, hi = max(0, tot_s - n2), min(n1, tot_s)
        pm = np.zeros(hi + 1)
        for x in range(lo, hi + 1):
            pm[x] = stats.hypergeom.pmf(x, tot_n, tot_s, n1)
        dist = np.convolve(dist, pm)
        obs += k1
    pobs = dist[obs]
    return float(dist[dist <= pobs + 1e-12].sum())


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.zeros(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def min_n(p):
    """퍼센트 p를 정수 횟수로 만드는 가장 작은 시행 수(10 이상, 100 이하)"""
    for n in range(10, 101):
        if abs(100 * round(p * n / 100) / n - p) < 0.1:
            return n
    return None


def power_n(p1, p2, alpha=0.05, power=0.8):
    z1, z2 = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pb = (p1 + p2) / 2
    num = (z1 * math.sqrt(2 * pb * (1 - pb)) + z2 * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return num / (p1 - p2) ** 2


def main():
    R = {}

    # ---------------- V1 그림 5 막대가 정수 횟수로 설명되는가
    feas, K = {}, {}
    for t in TASKS:
        K[t] = []
        for m, p in zip(METHODS, FIG5[t]):
            k, err, ok = counts(p, N_V3[t])
            K[t].append(k)
            feas[f"{t}|{m}"] = {"p": p, "n": N_V3[t], "k": k, "err_pp": err, "ok": ok}
    R["V1_fig5_integer_feasibility"] = {"all_ok": all(v["ok"] for v in feas.values()),
                                        "n_cells": len(feas),
                                        "truncated_not_rounded": [k for k, v in feas.items() if 0.01 < v["err_pp"] < 0.1],
                                        "cells": feas}

    # ---------------- V2 평균과 본문 차이
    avg_printed = dict(zip(METHODS, FIG5_AVG))
    avg_from_printed_bars = {m: round(float(np.mean([FIG5[t][i] for t in TASKS])), 2) for i, m in enumerate(METHODS)}
    avg_from_counts = {m: round(float(np.mean([100 * K[t][i] / N_V3[t] for t in TASKS])), 2) for i, m in enumerate(METHODS)}
    pooled = {}
    for i, m in enumerate(METHODS):
        k = sum(K[t][i] for t in TASKS)
        n = sum(N_V3[t] for t in TASKS)
        pooled[m] = {"k": k, "n": n, "rate": round(100 * k / n, 1), "wilson95": wilson(k, n)}
    R["V2_averages"] = {
        "printed": avg_printed,
        "mean_of_printed_bars": avg_from_printed_bars,
        "mean_of_counts": avg_from_counts,
        "text_gap_vs_pi0_pp": round(88.8 - 43.1, 1),
        "text_gap_vs_ForceVLA_pp": round(88.8 - 69.6, 1),
        "relative_gain_vs_pi0_pct": round(100 * (88.8 / 43.1 - 1), 1),
        "relative_gain_vs_ForceVLA_pct": round(100 * (88.8 / 69.6 - 1), 1),
        "pooled_over_120_trials": pooled,
    }

    # ---------------- V3 과제별 Fisher
    per_task = {}
    flat = []
    for t in TASKS:
        n = N_V3[t]
        kf = K[t][4]
        for i, m in enumerate(METHODS[:4]):
            p = fisher(kf, n, K[t][i], n)
            per_task[f"{t}|FAVLA vs {m}"] = {"k": f"{kf}/{n} vs {K[t][i]}/{n}", "diff_pp": round(100 * (kf - K[t][i]) / n, 1),
                                             "p_fisher_2sided": round(p, 4)}
            flat.append((f"{t}|FAVLA vs {m}", p))
    adj = holm([p for _, p in flat])
    for (key, _), a in zip(flat, adj):
        per_task[key]["p_holm_20"] = round(a, 4)
    R["V3_per_task_fisher"] = per_task

    # ---------------- V4 과제를 층으로 합친 정확검정과 부호검정
    strat = {}
    for i, m in enumerate(METHODS[:4]):
        pairs = [(K[t][4], N_V3[t], K[t][i], N_V3[t]) for t in TASKS]
        strat[m] = {"stratified_exact_p": round(stratified_exact(pairs), 5),
                    "pooled_fisher_p": round(fisher(sum(K[t][4] for t in TASKS), 120, sum(K[t][i] for t in TASKS), 120), 5),
                    "tasks_FAVLA_higher": sum(K[t][4] > K[t][i] for t in TASKS),
                    "tasks_tied": sum(K[t][4] == K[t][i] for t in TASKS)}
    R["V4_stratified_over_5_tasks"] = strat
    sign_p = float(stats.binomtest(5, 5, 0.5).pvalue)
    R["V4_sign_test_5_of_5_two_sided"] = round(sign_p, 4)

    # 가장 강한 기준선(과제별 최고) 대비
    best = []
    for t in TASKS:
        i = int(np.argmax(K[t][:4]))
        best.append((t, METHODS[i], K[t][4], K[t][i], N_V3[t]))
    R["V4_vs_task_best_baseline"] = [
        {"task": t, "best_baseline": m, "FAVLA": f"{kf}/{n}", "baseline": f"{kb}/{n}", "p_fisher": round(fisher(kf, n, kb, n), 4)}
        for t, m, kf, kb, n in best]

    # ---------------- V5 검정력
    R["V5_power"] = {
        "required_n_per_group_80pct_power_base_0.7": {f"+{d}pp": round(power_n(0.7, 0.7 + d / 100), 1) for d in (10, 15, 20, 25)},
        "required_n_per_group_80pct_power_base_0.5": {f"+{d}pp": round(power_n(0.5, 0.5 + d / 100), 1) for d in (15, 25, 35)},
        "note": "정규 근사, 양측 alpha 0.05. 과제당 시행 수는 20-30이다.",
    }

    # ---------------- V6 최대 접촉력
    red = {t: {"v3_pi0_minus_FAVLA": round(T1_V3[t][0] - T1_V3[t][4], 1),
               "relative_pct": round(100 * (T1_V3[t][0] - T1_V3[t][4]) / T1_V3[t][0], 1)} for t in ("Gear", "Box")}
    R["V6_peak_force"] = {
        "text_reductions": red,
        "Table1_equals_Table3_visiononly": T1_V3["Gear"][0] == T3["Vision-Only"][1] and T1_V3["Box"][0] == T3["Vision-Only"][3],
        "Table1_FAVLA_equals_Table3_full_Table7_Table8": (T1_V3["Gear"][4] == T3["w/ FGDF (full)"][1] == T7["Predicted FAMI"][1] == T8["Learned FGDF"][1]
                                                         and T1_V3["Box"][4] == T3["w/ FGDF (full)"][3] == T7["Predicted FAMI"][3] == T8["Learned FGDF"][3]),
        "Table3_step_changes_N": {
            "Gear": [round(b[1] - a[1], 1) for a, b in zip(list(T3.values())[:-1], list(T3.values())[1:])],
            "Box": [round(b[3] - a[3], 1) for a, b in zip(list(T3.values())[:-1], list(T3.values())[1:])]},
        "FGDF_without_FAMI_Table7_fixed1to1_vs_visiononly_N": {"Gear": round(T7["Fixed 1:1"][1] - T3["Vision-Only"][1], 1),
                                                               "Box": round(T7["Fixed 1:1"][3] - T3["Vision-Only"][3], 1)},
        "FAMI_without_FGDF_Table3_vs_visiononly_N": {"Gear": round(T3["w/ FAMI"][1] - T3["Vision-Only"][1], 1),
                                                     "Box": round(T3["w/ FAMI"][3] - T3["Vision-Only"][3], 1)},
        "FAMI_on_top_of_FGDF_Table7_vs_fixed1to1_N": {"Gear": round(T7["Predicted FAMI"][1] - T7["Fixed 1:1"][1], 1),
                                                      "Box": round(T7["Predicted FAMI"][3] - T7["Fixed 1:1"][3], 1)},
    }

    # ---------------- V7 OOD
    ood = []
    for task, setting, sr_t, f_t, sr_f, f_f in T2:
        # 가정: 본 과제의 시행 수(Gear 30, Box 20)로 두 값이 모두 정수로 설명되면 그것을 쓰고,
        # 아니면 20 이상에서 둘 다 설명하는 가장 작은 시행 수를 쓴다.
        n_in = N_V3[task]
        n_common = n_in if (counts(sr_t, n_in)[2] and counts(sr_f, n_in)[2]) else next(
            n for n in range(20, 101) if counts(sr_t, n)[2] and counts(sr_f, n)[2])
        kt, kf = counts(sr_t, n_common)[0], counts(sr_f, n_common)[0]
        ood.append({"task": task, "setting": setting, "SR_TA_VLA": sr_t, "SR_FAVLA": sr_f,
                    "n_assumed": n_common, "k_TA_VLA": kt, "k_FAVLA": kf,
                    "diff_pp": round(sr_f - sr_t, 1), "p_fisher_assumed_n": round(fisher(kf, n_common, kt, n_common), 4),
                    "maxF_TA_VLA": f_t, "maxF_FAVLA": f_f})
    R["V7_ood"] = {
        "rows": ood,
        "sr_FAVLA_higher_rows": sum(r["SR_FAVLA"] > r["SR_TA_VLA"] for r in ood),
        "sign_test_8_of_8_two_sided": round(float(stats.binomtest(8, 8, 0.5).pvalue), 4),
        "maxF_FAVLA_lower_rows": sum(r["maxF_FAVLA"] < r["maxF_TA_VLA"] for r in ood),
        "gear_unseen_colors_joint_min_n_ge20": next(n for n in range(20, 101) if counts(70.0, n)[2] and counts(75.0, n)[2]),
        "gear_background_joint_min_n_ge20": next(n for n in range(20, 101) if counts(53.3, n)[2] and counts(90.0, n)[2]),
        "note": "표 2의 시행 수는 논문에 없다. 70.0과 75.0이 함께 정수 횟수이려면 n이 20의 배수이고, 53.3과 90.0이 함께 정수 횟수이려면 n이 30의 배수이므로, "
                "Gear 행이 모두 같은 n이면 n은 60의 배수여야 한다(common_n_all_gear_rows).",
        "common_n_all_gear_rows": next(n for n in range(10, 301)
                                       if all(counts(r[k], n)[2] for r in T2 if r[0] == "Gear" for k in (2, 4))),
    }
    # 평균 접촉력 차이(OOD)와 인도메인 대비 성능 저하
    R["V7_ood"]["in_domain_reference_SR"] = {"Gear_TA_VLA": 80.0, "Gear_FAVLA": 90.0, "Box_TA_VLA": 80.0, "Box_FAVLA": 95.0}

    # ---------------- V8 절제 표
    def step_tests(table, task_idx):
        names = list(table.keys())
        out = []
        for a, b in zip(names[:-1], names[1:]):
            out.append({"from": a, "to": b, "task": ("Gear", "Box")[task_idx]})
        return out

    abl = {}
    for ti, task in enumerate(("Gear", "Box")):
        n = T3_T7_N[task]
        names = list(T3.keys())
        steps = []
        for a, b in zip(names[:-1], names[1:]):
            ka, kb = counts(T3[a][2 * ti], n)[0], counts(T3[b][2 * ti], n)[0]
            steps.append({"step": f"{a} -> {b}", "k": f"{ka}/{n} -> {kb}/{n}", "p_fisher": round(fisher(kb, n, ka, n), 3)})
        k0, k3 = counts(T3[names[0]][2 * ti], n)[0], counts(T3[names[-1]][2 * ti], n)[0]
        steps.append({"step": "Vision-Only -> full", "k": f"{k0}/{n} -> {k3}/{n}", "p_fisher": round(fisher(k3, n, k0, n), 4)})
        abl[task] = steps
    R["V8_table3_steps"] = abl

    sched = {}
    for ti, task in enumerate(("Gear", "Box")):
        n = T3_T7_N[task]
        kf = counts(T7["Predicted FAMI"][2 * ti], n)[0]
        sched[task] = {name: {"k": f"{counts(v[2 * ti], n)[0]}/{n}",
                              "p_vs_FAMI_fisher": round(fisher(kf, n, counts(v[2 * ti], n)[0], n), 3)}
                       for name, v in T7.items() if name != "Predicted FAMI"}
    R["V8_table7_vs_FAMI"] = sched

    fixed = {}
    for ti, task in enumerate(("Gear", "Box")):
        n = T3_T7_N[task]
        kf = counts(T8["Learned FGDF"][2 * ti], n)[0]
        fixed[task] = {name: {"k": f"{counts(v[2 * ti], n)[0]}/{n}", "p_vs_learned_fisher": round(fisher(kf, n, counts(v[2 * ti], n)[0], n), 5)}
                       for name, v in T8.items() if name != "Learned FGDF"}
    R["V8_table8_vs_learned"] = fixed

    feas_abl = {}
    for label, tab in (("T3", T3), ("T7", T7), ("T8", T8)):
        for name, v in tab.items():
            for ti, task in enumerate(("Gear", "Box")):
                feas_abl[f"{label}|{name}|{task}"] = counts(v[2 * ti], T3_T7_N[task])[2]
    R["V8_integer_feasibility_all_ok"] = all(feas_abl.values())

    # ---------------- V9 산술: 지연, 데이터셋, 파라미터
    vlm, ae = 47.0, 27.0
    lat = {}
    for n in (1, 2, 3, 4):
        cyc = vlm + n * ae
        lat[f"1:{n}"] = {"cycle_ms": cyc, "VLM_Hz": round(1000 / cyc, 2), "AE_Hz": round(1000 * n / cyc, 2)}
    R["V9_latency"] = {"model": "cycle = 47 ms (VLM) + n x 27 ms (AE), RTX 4090, 부록 A.5", "by_ratio": lat,
                       "paper_1to1": "74 ms, 13.5 Hz", "paper_1to4": "155 ms, 6.5 Hz VLM, 25.8 Hz AE",
                       "data_rate_Hz": 30, "AE_max_Hz_below_data_rate": lat["1:4"]["AE_Hz"] < 30}
    traj = {"USB": (80, 44716), "Gear": (80, 58038), "Box": (50, 47476), "Board": (50, 48020), "Cucumber": (50, 30102)}
    R["V9_dataset"] = {
        "sum_traj": sum(v[0] for v in traj.values()), "sum_frames": sum(v[1] for v in traj.values()),
        "matches_paper_310_228352": sum(v[0] for v in traj.values()) == 310 and sum(v[1] for v in traj.values()) == 228352,
        "frames_per_traj": {k: round(v[1] / v[0], 1) for k, v in traj.items()},
        "seconds_per_traj_at_30Hz": {k: round(v[1] / v[0] / 30, 1) for k, v in traj.items()},
        "chunk32_seconds_at_30Hz": round(32 / 30, 2), "force_history10_seconds_at_30Hz": round(10 / 30, 2),
    }
    tcn_params = 4 * 2 * (1024 * 1024 * 3)  # 4블록 x 합성곱 2개 x (1024 x 1024 x 커널 3), 편향 제외
    var_pred = 6144 * 256 + 256 + 256 * 128 + 128 + 128 * 2 + 2
    gate_one = 4098 * 1024 + 1024 + 1024 * 1 + 1
    R["V9_params"] = {
        "TCN_4blocks_2convs_each_M": round(tcn_params / 1e6, 2), "paper_TCN_M": 25.2,
        "VarPredictor_MLP_6144_256_128_2_M": round(var_pred / 1e6, 3), "paper_VarPredictor_M": 1.6,
        "gate_MLP_one_layer_M": round(gate_one / 1e6, 2), "gate_MLP_18_layers_M": round(18 * gate_one / 1e6, 1),
        "AE_params_M_paper": 300, "gate_MLPs_share_of_AE_pct": round(100 * 18 * gate_one / 300e6, 1),
        "gate_input_4098_decomposition_if_2048+2x1024+2": 2048 + 2 * 1024 + 2,
        "note": "TCN과 변동 예측기 파라미터는 표 6과 맞는다. 게이트 입력 4098과 변동 예측기 입력 6144의 구성은 본문에 없다.",
    }
    # 식 4 계단
    R["V9_eq4_steps"] = {f"nu<= {x}": int(max(1, math.ceil(x * 4))) for x in (0.0, 0.25, 0.26, 0.5, 0.51, 0.75, 0.76, 0.99)}

    # ---------------- V10 버전 비교 (v1 -> v3)
    ver = {"cells": [], "n_changed": 0, "n_same": 0}
    names_v1 = ["pi0", "pi0+Force(=TA-VLA*, 가정)", "TA-VLA", "ForceVLA", "FAVLA"]
    for t in ("USB", "Gear", "Box", "Board"):
        for i in range(5):
            a, b = FIG6_V1[t][i], FIG5[t][i]
            same = abs(a - b) < 1e-9
            ver["cells"].append({"task": t, "method": names_v1[i], "v1": a, "v3": b, "same": same,
                                 "n_v1": N_V1[t], "n_v3": N_V3[t],
                                 "k_v1": counts(a, N_V1[t])[0], "k_v3": counts(b, N_V3[t])[0]})
            ver["n_changed" if not same else "n_same"] += 1
    ver["avg_v1_printed"] = dict(zip(names_v1, FIG6_V1_AVG))
    ver["avg_v1_recomputed"] = {names_v1[i]: round(float(np.mean([FIG6_V1[t][i] for t in FIG6_V1])), 2) for i in range(5)}
    shared = {names_v1[i]: round(float(np.mean([FIG5[t][i] for t in FIG6_V1])), 2) for i in range(5)}
    ver["v3_mean_on_the_4_v1_tasks"] = shared
    ver["margin_vs_ForceVLA_pp"] = {"v1_text": 13.8, "v1_recomputed": round(80.8 - 67.0, 1),
                                    "v3_five_tasks": round(88.8 - 69.6, 1),
                                    "v3_on_v1_four_tasks": round(shared["FAVLA"] - shared["ForceVLA"], 2)}
    ver["margin_vs_pi0_pp"] = {"v1_text": 38.0, "v1_recomputed": round(80.8 - 42.8, 1), "v3_five_tasks": round(88.8 - 43.1, 1),
                               "v3_on_v1_four_tasks": round(shared["FAVLA"] - shared["pi0"], 2)}
    ver["peak_force_v1_to_v3"] = {t: {"v1": T1_V1[t], "v3": T1_V3[t]} for t in ("Gear", "Box")}
    ver["peak_force_changed_cells"] = sum(a != b for t in ("Gear", "Box") for a, b in zip(T1_V1[t], T1_V3[t]))
    ver["v1_gear_ablation_freq"] = {"Gear": {"n=1": 70, "n=2": 77, "n=4": 90, "adaptive": 93},
                                    "USB": {"n=1": 52, "n=2": 52, "n=4": 60, "adaptive": 80}}
    R["V10_v1_vs_v3"] = ver

    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
    # 요약 출력
    print("V1 all ok:", R["V1_fig5_integer_feasibility"]["all_ok"], R["V1_fig5_integer_feasibility"]["truncated_not_rounded"])
    print("V2:", R["V2_averages"]["mean_of_counts"], R["V2_averages"]["pooled_over_120_trials"]["FAVLA"])
    print("V4:", json.dumps(R["V4_stratified_over_5_tasks"]))


if __name__ == "__main__":
    main()
