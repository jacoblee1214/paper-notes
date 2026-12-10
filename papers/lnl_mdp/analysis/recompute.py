"""LNL-MDP / LARBRID (arXiv:2611.07275v1) 표와 본문 수치의 재계산과 일관성 검사.

입력은 논문의 표 1, 2, 3(텍스트 추출 후 옮긴 값)과 그림 6 막대 라벨, analysis/digitize_results.json(그림 판독),
analysis/toy_bridge_results.json(토이)이다. 시행 수는 논문에 "시드 4개"로만 나오므로 n = 4를 가정하고,
표의 ± 가 표준편차(SD)인지 표준오차(SE)인지는 논문에 정의가 없어 두 경우를 모두 계산한다.

검사 항목(V1-V9):
  V1  표 3 다섯 과제 평균 대 표 1 visual 열
  V2  표 1과 표 2의 같은 방법·같은 과제(오프라인 1M 스텝) 값 비교
  V3  본문 서술("10과제 중 7", "1.5배", "3배", "7%") 재계산
  V4  n = 4 시드에서 [0, 100] 값의 ± 가능성(SD와 SE 두 해석)
  V5  표 2 서술("그 조합으로 모두 해결")과 그림 7·8 판독 대조
  V6  표 1 핵심 비교의 Welch 검정(n = 4 가정, SD/SE 두 해석)
  V7  그림 6 학습 시간 비 (3.6 ms 대 1.4 ms)
  V8  그림 2·3 판독 끝값 대 본문 "21%", "약 70%"
  V9  분리 비평가(SC) 소거: 이득 중 브리지 몫(그림 판독)과 토이 2 쌍체 검정

실행: python3 analysis/recompute.py   (numpy, scipy)
결과: analysis/recompute_results.json
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "recompute_results.json"
N_SEEDS = 4  # 논문 §6.1, §6.2, 체크리스트 7번: 모든 실험 4 시드

T1_COLS = ["ant-large", "ant-giant", "hum-med", "hum-large", "soccer", "cube-s", "cube-d", "scene", "pz-3x3", "pz-4x4", "visual"]
# 표 1 (논문 9쪽): (평균, ±)
T1 = {
    "IQL": [(48, 9), (0, 0), (32, 7), (3, 1), (3, 2), (85, 8), (1, 1), (12, 3), (2, 1), (5, 2), (42, 4)],
    "REBRAC": [(91, 10), (27, 22), (16, 9), (2, 1), (0, 0), (92, 4), (7, 3), (50, 13), (2, 1), (10, 3), (60, 2)],
    "IDQL": [(0, 0), (0, 0), (1, 1), (0, 0), (0, 1), (96, 2), (16, 10), (33, 14), (0, 0), (26, 6), None],
    "SRPO": [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (82, 16), (0, 0), (2, 2), (0, 0), (7, 4), None],
    "CAC": [(42, 7), (0, 0), (38, 19), (1, 1), (0, 0), (80, 30), (2, 2), (50, 40), (0, 0), (1, 1), None],
    "FAWAC": [(1, 1), (0, 0), (6, 2), (0, 0), (12, 13), (81, 9), (2, 1), (18, 8), (1, 1), (0, 0), None],
    "FBRAC": [(70, 20), (0, 1), (25, 8), (0, 1), (24, 4), (83, 13), (22, 12), (46, 10), (2, 2), (5, 1), (22, 2)],
    "IFQL": [(24, 17), (0, 0), (69, 19), (6, 2), (16, 9), (73, 3), (9, 5), (0, 0), (0, 0), (21, 11), (50, 5)],
    "FQL": [(80, 8), (4, 5), (19, 12), (7, 6), (39, 6), (97, 2), (36, 6), (76, 6), (16, 5), (11, 3), (65, 2)],
    "DSRL": [(40, 29), (0, 0), (34, 20), (10, 12), (28, 9), (93, 14), (53, 14), (88, 9), (0, 0), (37, 13), None],
    "LARBRID-I": [(95, 0), (0, 0), (96, 1), (35, 15), (36, 9), (93, 5), (51, 2), (89, 5), (9, 2), (16, 1), (70, 3)],
}
# 표 2 (논문 9쪽): 열 = cube-double, scene, puzzle-4x4, hum-med, ant soccer. 각 칸 = (오프라인 평균, ±, 온라인 평균, ±)
T2_COLS = ["cube-double", "scene", "puzzle-4x4", "hum-med", "soccer"]
T2 = {
    "IQL": [(0, 1, 0, 0), (14, 11, 10, 9), (5, 2, 1, 1), (21, 13, 16, 8), (2, 1, 0, 0)],
    "REBRAC": [(6, 5, 28, 28), (55, 10, 100, 0), (8, 4, 14, 35), (16, 20, 1, 1), (0, 0, 0, 0)],
    "Cal-QL": [(0, 0, 0, 0), (1, 2, 50, 53), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)],
    "RLPD": [(0, 0, 0, 0), (0, 0, 100, 0), (0, 0, 100, 1), (0, 0, 0, 8), (0, 0, 0, 0)],
    "IFQL": [(12, 9, 40, 5), (0, 1, 60, 39), (23, 6, 19, 33), (56, 35, 82, 20), (26, 15, 39, 10)],
    "FQL": [(40, 11, 92, 3), (82, 11, 100, 1), (8, 3, 38, 52), (12, 7, 22, 12), (28, 8, 86, 5)],
    "LARBRID": [(0, 0, 99, 1), (0, 0, 100, 0), (0, 0, 100, 0), (0, 0, 0, 0), (0, 0, 0, 0)],
    "LARBRID-I": [(51, 2, 98, 2), (88, 5, 100, 0), (16, 1, 68, 47), (96, 1, 100, 0), (36, 9, 99, 1)],
}
# 표 3 (부록 H.2, 논문 25쪽): 시각 과제 5개. (평균, ±)
T3_COLS = ["cube-single", "cube-double", "scene", "puzzle-3x3", "puzzle-4x4"]
T3 = {
    "IQL": [(70, 12), (34, 23), (97, 2), (7, 15), (0, 0)],
    "ReBRAC": [(83, 6), (4, 4), (98, 4), (88, 4), (26, 6)],
    "FBRAC": [(55, 8), (6, 2), (46, 4), (7, 2), (0, 0)],
    "IFQL": [(49, 7), (8, 6), (86, 10), (100, 0), (8, 15)],
    "FQL": [(81, 12), (21, 11), (98, 3), (94, 1), (33, 6)],
    "LARBRID-I": [(83, 8), (32, 11), (97, 3), (87, 7), (49, 16)],
}
T1_TO_T3 = {"IQL": "IQL", "REBRAC": "ReBRAC", "FBRAC": "FBRAC", "IFQL": "IFQL", "FQL": "FQL", "LARBRID-I": "LARBRID-I"}


def max_sd(n, mean):
    """[0, 100]의 값 n개로 평균이 mean일 때 가능한 표본 표준편차(ddof=1)의 최댓값(극단 점 배치)."""
    s = n * mean
    k = int(s // 100)
    rest = s - 100 * k
    vals = [100.0] * k + ([rest] if k < n else []) + [0.0] * max(0, n - k - 1)
    vals = vals[:n]
    return float(np.std(vals, ddof=1))


def feasible(mean_rounded, pm, n, mode):
    """반올림 오차(평균 ±0.5, ± 값 ±0.5)를 허용해 보고된 ±가 가능한지.
    mode 'SD': ± = 표본 표준편차, 'SE': ± = 표준오차(SD = ± * sqrt(n))."""
    best = 0.0
    for m in np.linspace(max(0, mean_rounded - 0.5), min(100, mean_rounded + 0.5), 41):
        best = max(best, max_sd(n, m))
    need = (pm - 0.5) if mode == "SD" else (pm - 0.5) * np.sqrt(n)
    return best + 1e-9 >= max(need, 0), best


def main():
    R = {}

    # V1 -----------------------------------------------------------------
    v1 = {}
    for m1, m3 in T1_TO_T3.items():
        mean3 = float(np.mean([x[0] for x in T3[m3]]))
        rep = T1[m1][10][0]
        v1[m1] = {"table3_mean": round(mean3, 2), "table1_visual": rep, "diff": round(mean3 - rep, 2),
                  "rounds_to": int(np.floor(mean3 + 0.5))}
    R["V1_table3_vs_table1_visual"] = v1

    # V2 -----------------------------------------------------------------
    pairs = [("hum-med", 2, 3), ("soccer", 4, 4), ("cube-d", 6, 0), ("scene", 7, 1), ("pz-4x4", 9, 2)]
    v2 = []
    for method in ("IQL", "REBRAC", "IFQL", "FQL", "LARBRID-I"):
        for name, i1, i2 in pairs:
            a, sa = T1[method][i1]
            b, sb = T2[method][i2][0], T2[method][i2][1]
            v2.append({"method": method, "task": name, "table1": f"{a}±{sa}", "table2_offline": f"{b}±{sb}", "diff": a - b})
    R["V2_table1_vs_table2_offline"] = v2
    R["V2_summary"] = {
        "cells": len(v2),
        "identical_mean_and_pm": sum(1 for x in v2 if x["table1"] == x["table2_offline"]),
        "mean_equal": sum(1 for x in v2 if x["diff"] == 0),
        "max_abs_diff": max(abs(x["diff"]) for x in v2),
        "larbrid_i_differs": [x for x in v2 if x["method"] == "LARBRID-I" and x["diff"] != 0],
    }

    # V3 -----------------------------------------------------------------
    lar = T1["LARBRID-I"]
    strict, within = [], []
    for j, name in enumerate(T1_COLS[:10]):
        best_other = max(T1[m][j][0] for m in T1 if m != "LARBRID-I" and T1[m][j])
        best_name = [m for m in T1 if m != "LARBRID-I" and T1[m][j] and T1[m][j][0] == best_other]
        best_pm = max(T1[m][j][1] for m in best_name)
        if lar[j][0] >= best_other:
            strict.append(name)
        if lar[j][0] + lar[j][1] >= best_other - best_pm or lar[j][0] >= best_other:
            within.append(name)
    # '최고 기준선의 ±1 SD 안'은 두 평균 사이 거리가 두 ± 합 이하인지로 계산
    within2 = []
    for j, name in enumerate(T1_COLS[:10]):
        best_other = max(T1[m][j][0] for m in T1 if m != "LARBRID-I" and T1[m][j])
        pm_o = max(T1[m][j][1] for m in T1 if m != "LARBRID-I" and T1[m][j] and T1[m][j][0] == best_other)
        if lar[j][0] >= best_other or best_other - lar[j][0] <= pm_o + lar[j][1]:
            within2.append(name)
    ratios = {}
    for name, j in (("hum-med", 2), ("hum-large", 3)):
        others = sorted(((T1[m][j][0], m) for m in T1 if m != "LARBRID-I" and T1[m][j]), reverse=True)
        ratios[name] = {"larbrid_i": lar[j][0], "best_other": others[0], "second_best_other": others[1],
                        "ratio_vs_best": round(lar[j][0] / others[0][0], 2),
                        "ratio_vs_fql": round(lar[j][0] / T1["FQL"][j][0], 2),
                        "ratio_vs_dsrl": round(lar[j][0] / T1["DSRL"][j][0], 2)}
    ratio_all = {}
    for j, name in enumerate(T1_COLS):
        others = [T1[m][j][0] for m in T1 if m != "LARBRID-I" and T1[m][j]]
        ratio_all[name] = round(lar[j][0] / max(others), 2) if max(others) > 0 else None
    vis = {}
    second = max(T1[m][10][0] for m in T1 if m != "LARBRID-I" and T1[m][10])
    vis["second_best_visual"] = second
    vis["abs_gain_points"] = lar[10][0] - second
    vis["rel_gain_pct_from_rounded"] = round(100 * (lar[10][0] / second - 1), 1)
    vis["rel_gain_pct_from_table3_means"] = round(100 * (np.mean([x[0] for x in T3["LARBRID-I"]]) / np.mean([x[0] for x in T3["FQL"]]) - 1), 1)
    R["V3_claims"] = {
        "tasks_where_larbrid_i_is_top_or_tied": strict,
        "n_strict_top": len(strict),
        "tasks_within_best_baseline_plusminus": within2,
        "n_within": len(within2),
        "hum_ratios": ratios,
        "ratio_vs_best_baseline_all_tasks": ratio_all,
        "visual_vs_fql": vis,
    }

    # V4 -----------------------------------------------------------------
    infeas = {"SD": [], "SE": []}
    total = 0
    for method, row in T1.items():
        for j, cell in enumerate(row):
            if cell is None or T1_COLS[j] == "visual" and False:
                continue
            total += 1
            for mode in ("SD", "SE"):
                ok, best = feasible(cell[0], cell[1], N_SEEDS, mode)
                if not ok:
                    infeas[mode].append({"table": 1, "method": method, "task": T1_COLS[j], "cell": f"{cell[0]}±{cell[1]}", "max_sd_n4": round(best, 1)})
    for method, row in T2.items():
        for j, c in enumerate(row):
            for part, (mu, pm) in (("offline", (c[0], c[1])), ("online", (c[2], c[3]))):
                total += 1
                for mode in ("SD", "SE"):
                    ok, best = feasible(mu, pm, N_SEEDS, mode)
                    if not ok:
                        infeas[mode].append({"table": 2, "method": method, "task": T2_COLS[j], "part": part, "cell": f"{mu}±{pm}", "max_sd_n4": round(best, 1)})
    for method, row in T3.items():
        for j, (mu, pm) in enumerate(row):
            total += 1
            for mode in ("SD", "SE"):
                ok, best = feasible(mu, pm, N_SEEDS, mode)
                if not ok:
                    infeas[mode].append({"table": 3, "method": method, "task": T3_COLS[j], "cell": f"{mu}±{pm}", "max_sd_n4": round(best, 1)})
    lar_only = {mode: [x for x in infeas[mode] if x["method"] in ("LARBRID", "LARBRID-I")] for mode in infeas}
    # 기준선 값은 [56], [38]에서 옮긴 것이라 시드 수가 다를 수 있다(8 시드 가정 시 SD 해석 재검사)
    infeas8 = []
    for method, row in T1.items():
        for j, cell in enumerate(row):
            if cell is not None and not feasible(cell[0], cell[1], 8, "SD")[0]:
                infeas8.append({"table": 1, "method": method, "task": T1_COLS[j], "cell": f"{cell[0]}±{cell[1]}"})
    for method, row in T2.items():
        for j, c in enumerate(row):
            for part, (mu, pm) in (("offline", (c[0], c[1])), ("online", (c[2], c[3]))):
                if not feasible(mu, pm, 8, "SD")[0]:
                    infeas8.append({"table": 2, "method": method, "task": T2_COLS[j], "part": part, "cell": f"{mu}±{pm}"})
    R["V4_feasibility_n4"] = {
        "cells_checked": total,
        "infeasible_if_pm_is_SD": infeas["SD"],
        "infeasible_if_pm_is_SD_n8_baselines": infeas8,
        "infeasible_if_pm_is_SE_count": len(infeas["SE"]),
        "infeasible_if_pm_is_SE_larbrid_rows": lar_only["SE"],
        "puzzle4x4_larbrid_i_online_68_47": {
            "max_sd_for_mean68_n4": round(max_sd(4, 68.0), 2),
            "example_values": [100, 100, 72, 0],
        },
    }

    # V5 -----------------------------------------------------------------
    best_comb = []
    for j, c in enumerate(T2_COLS):
        a = max(T2["LARBRID"][j][2], T2["LARBRID-I"][j][2])
        best_comb.append({"task": c, "larbrid_online": T2["LARBRID"][j][2], "larbrid_i_online": T2["LARBRID-I"][j][2],
                          "best_of_two": a, "solved_ge_98": a >= 98})
    base_best = []
    for j, c in enumerate(T2_COLS):
        o = max((T2[m][j][2], m) for m in T2 if not m.startswith("LARBRID"))
        base_best.append({"task": c, "best_baseline": o})
    R["V5_table2"] = {"combined": best_comb, "best_baseline_online": base_best,
                      "larbrid_offline_column_all_zero": all(T2["LARBRID"][j][0] == 0 and T2["LARBRID"][j][1] == 0 for j in range(5)),
                      "fig7_puzzle4x4_end_mean_pm_read": {"mean": 0.66, "lower": 0.33, "upper": 1.0,
                                                           "half_width": 0.33, "se_max_n4_for_mean_0.667": round(max_sd(4, 66.7) / 2, 1),
                                                           "note": "그림 판독 값. SE 상한은 %단위. 반폭 33%는 n=4 SE 상한(약 24%)보다 크다"}}

    # V6 -----------------------------------------------------------------
    cmp_list = [("ant-large", 0, "REBRAC"), ("hum-med", 2, "IFQL"), ("hum-large", 3, "DSRL"),
                ("soccer", 4, "FQL"), ("cube-s", 5, "FQL"), ("cube-d", 6, "DSRL"), ("scene", 7, "DSRL"),
                ("pz-3x3", 8, "FQL"), ("pz-4x4", 9, "DSRL"), ("visual", 10, "FQL")]
    v6 = []
    for name, j, other in cmp_list:
        a, sa = T1["LARBRID-I"][j]
        b, sb = T1[other][j]
        row = {"task": name, "vs": other, "larbrid_i": f"{a}±{sa}", "other": f"{b}±{sb}"}
        for mode in ("SD", "SE"):
            sda = sa if mode == "SD" else sa * np.sqrt(N_SEEDS)
            sdb = sb if mode == "SD" else sb * np.sqrt(N_SEEDS)
            if sda == 0 and sdb == 0:
                p = 0.0 if a != b else 1.0
            else:
                p = float(stats.ttest_ind_from_stats(a, max(sda, 1e-9), N_SEEDS, b, max(sdb, 1e-9), N_SEEDS, equal_var=False).pvalue)
            row[f"welch_p_{mode}"] = round(p, 4)
        v6.append(row)
    R["V6_welch_n4"] = v6

    # V7 -----------------------------------------------------------------
    R["V7_fig6"] = {"fql_ms": 1.4, "larbrid_i_ms": 3.6, "ratio": round(3.6 / 1.4, 3),
                    "ratio_range_if_labels_rounded": [round(3.55 / 1.45, 2), round(3.65 / 1.35, 2)]}

    # V8 -----------------------------------------------------------------
    dg = json.loads((HERE / "digitize_results.json").read_text())
    v8 = {}
    for panel, methods in dg.items():
        if panel == "SC_ablation":
            continue
        L = methods["LARBRID"]
        best_other = max(((v["tail10_mean"], m) for m, v in methods.items() if m != "LARBRID" and v["tail10_mean"] is not None))
        best_other_end = max(((v["end"], m) for m, v in methods.items() if m != "LARBRID" and v["end"] is not None))
        D = methods["DSRL"]
        v8[panel] = {
            "larbrid_end": L["end"], "larbrid_tail10": L["tail10_mean"],
            "dsrl_end": D["end"], "dsrl_tail10": D["tail10_mean"],
            "best_other_end": best_other_end,
            "gain_vs_best_other_end_pct": round(100 * (L["end"] / best_other_end[0] - 1), 1),
            "gain_vs_dsrl_end_pct": round(100 * (L["end"] / D["end"] - 1), 1) if D["end"] else None,
            "gain_vs_dsrl_tail10_pct": round(100 * (L["tail10_mean"] / D["tail10_mean"] - 1), 1),
        }
    R["V8_figure_read"] = v8

    # V9 -----------------------------------------------------------------
    sc = dg["SC_ablation"]
    v9 = {}
    for panel, base_name in (("Halfcheetah_SC", "Halfcheetah"), ("Walker_SC", "Walker")):
        L = sc[panel]["LARBRID"]["tail10_mean"]
        S = sc[panel]["LARBRID-SC"]["tail10_mean"]
        D = dg[base_name]["DSRL"]["tail10_mean"]
        v9[panel] = {"larbrid": L, "larbrid_sc": S, "dsrl": D,
                     "total_gain_over_dsrl": round(L - D, 1), "gain_kept_by_sc": round(S - D, 1),
                     "bridge_share_of_gain_pct": round(100 * (L - S) / (L - D), 1)}
    tb = json.loads((HERE / "toy_bridge_results.json").read_text())["toy2_value_vs_feature"]
    paired = {}
    for M, v in tb.items():
        a, b = np.array(v["value"]["runs"]), np.array(v["feature"]["runs"])
        t = stats.ttest_rel(a, b)
        paired[M] = {"value_mean": round(float(a.mean()), 3), "feature_mean": round(float(b.mean()), 3),
                     "paired_t_p": round(float(t.pvalue), 3), "diff_feature_minus_value": round(float((b - a).mean()), 3)}
    R["V9_sc_ablation_figure_read"] = v9
    R["V9_toy2_paired"] = paired

    OUT.write_text(json.dumps(R, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    # 요약 출력
    print("V1", json.dumps(v1))
    print("V2", R["V2_summary"]["cells"], "cells; identical", R["V2_summary"]["identical_mean_and_pm"], "mean_equal", R["V2_summary"]["mean_equal"], "max diff", R["V2_summary"]["max_abs_diff"])
    print("V3", json.dumps(R["V3_claims"], ensure_ascii=False))
    print("V4 SD-infeasible:", json.dumps(infeas["SD"], ensure_ascii=False))
    print("V4 SD-infeasible n=8:", json.dumps(infeas8, ensure_ascii=False))
    print("V4 SE-infeasible count", len(infeas["SE"]), "LARBRID rows:", json.dumps(lar_only["SE"], ensure_ascii=False))
    print("V4 puzzle", R["V4_feasibility_n4"]["puzzle4x4_larbrid_i_online_68_47"])
    print("V5", json.dumps(R["V5_table2"], ensure_ascii=False))
    for r in v6:
        print("V6", r)
    print("V7", R["V7_fig6"])
    print("V8", json.dumps(v8, ensure_ascii=False))
    print("V9", json.dumps(v9), json.dumps(paired))


if __name__ == "__main__":
    main()
