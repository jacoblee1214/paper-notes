"""Hide-and-Seek (arXiv:2605.30834 v2) 표·본문 수치 재계산.

실행: python3 analysis/recompute.py  -> analysis/recompute_results.json (numpy, scipy, 수 초)

- 표 1·2·3: 각 칸의 1등이 Ours인지, 가장 강한 기준선과의 차이, 평균±표준편차(시드 3개)로 Welch t 검정과 Holm 보정
- 본문 차이 수치(+6.8, +8.1, +7.2, +10.8, +11.7, +15.0, +2.6, +2.1, +1.8, +3.2, +13.1, 2,000배)
- 성공률과 롤아웃 수의 정수 일치(표 15, E.2, F.2, C.4)
- 표 4와 표 14의 반올림 구간 일치, 그림 4b 여백 격자의 "평균에서 4% 이내"
- 표 10·11·13·14의 Ours 행이 표 1과 같은지
- bACC에서 나오는 TNR 하한(2·bACC − 1)과 등각 띠의 목표 오경보율 비교
- 표 13의 검출 지연과 TWA·bACC에서 나오는 검출 시점 하한의 일치
- 이항 근사로 본 bACC 표준오차와 구분 가능한 차이(평가 롤아웃 수와 성공률에서 가정)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")
METRICS = ["seen_bACC", "seen_wACC", "seen_TWA", "unseen_bACC", "unseen_wACC", "unseen_TWA"]

# 표 1 (LIBERO-10). 값: (평균, 표준편차) 6칸 = seen bACC, wACC, TWA, unseen bACC, wACC, TWA
T1_OPENVLA = {
    "Max Entropy": [(.514, .065), (.527, .063), (.455, .030), (.521, .031), (.518, .072), (.488, .033)],
    "Avg. Entropy": [(.513, .020), (.524, .038), (.478, .035), (.491, .059), (.490, .049), (.456, .032)],
    "Max NLL": [(.494, .054), (.493, .039), (.456, .050), (.525, .033), (.528, .057), (.488, .022)],
    "Avg. NLL": [(.506, .039), (.522, .028), (.475, .024), (.495, .027), (.487, .045), (.470, .022)],
    "Mahalanobis": [(.670, .038), (.667, .033), (.604, .039), (.513, .064), (.495, .112), (.504, .044)],
    "Cosine k-NN": [(.758, .060), (.757, .057), (.632, .048), (.639, .080), (.590, .130), (.522, .056)],
    "PCA KMeans": [(.534, .031), (.544, .018), (.494, .024), (.486, .019), (.494, .097), (.442, .045)],
    "RND": [(.526, .039), (.523, .034), (.493, .036), (.509, .051), (.504, .078), (.478, .040)],
    "LogpZO": [(.658, .091), (.665, .089), (.594, .067), (.545, .028), (.502, .049), (.505, .030)],
    "Cluster Entropy": [(.552, .030), (.524, .012), (.516, .023), (.570, .064), (.578, .104), (.548, .034)],
    "EigenScore": [(.663, .034), (.636, .039), (.536, .032), (.671, .044), (.672, .035), (.524, .029)],
    "STAC": [(.665, .057), (.651, .073), (.545, .051), (.624, .062), (.642, .089), (.528, .042)],
    "ACE": [(.607, .071), (.631, .083), (.516, .041), (.604, .087), (.602, .072), (.542, .033)],
    "SAFE-LSTM": [(.670, .100), (.665, .104), (.593, .039), (.686, .133), (.666, .152), (.553, .108)],
    "SAFE-MLP": [(.823, .036), (.819, .034), (.630, .056), (.775, .062), (.741, .082), (.590, .039)],
    "Ours": [(.852, .051), (.853, .052), (.660, .035), (.834, .036), (.828, .034), (.663, .010)],
}
T1_PI0 = {
    "Mahalanobis": [(.788, .043), (.840, .083), (.715, .043), (.634, .054), (.510, .057), (.543, .037)],
    "Cosine k-NN": [(.580, .040), (.841, .031), (.565, .032), (.623, .035), (.696, .100), (.542, .025)],
    "RND": [(.706, .067), (.784, .131), (.629, .069), (.520, .031), (.643, .052), (.505, .021)],
    "PCA KMeans": [(.591, .140), (.595, .234), (.476, .048), (.461, .093), (.471, .122), (.394, .089)],
    "LogpZO": [(.786, .040), (.835, .078), (.691, .035), (.681, .050), (.679, .136), (.574, .028)],
    "Cluster Entropy": [(.548, .096), (.749, .163), (.454, .047), (.732, .158), (.604, .201), (.552, .088)],
    "EigenScore": [(.691, .057), (.761, .037), (.534, .030), (.613, .143), (.668, .100), (.495, .071)],
    "STAC": [(.619, .068), (.751, .057), (.501, .044), (.490, .044), (.596, .093), (.440, .033)],
    "ACE": [(.672, .074), (.764, .099), (.572, .049), (.609, .066), (.630, .063), (.505, .029)],
    "SAFE-LSTM": [(.774, .024), (.851, .041), (.663, .047), (.609, .057), (.528, .176), (.524, .080)],
    "SAFE-MLP": [(.870, .038), (.915, .047), (.688, .060), (.801, .083), (.867, .091), (.648, .088)],
    "Ours": [(.885, .041), (.926, .054), (.693, .021), (.892, .011), (.921, .044), (.705, .043)],
}
# 표 2 (VLABench, π0.5)
T2_PI05 = {
    "Mahalanobis": [(.637, .076), (.519, .114), (.581, .079), (.611, .101), (.548, .092), (.545, .073)],
    "Cosine k-NN": [(.535, .023), (.384, .044), (.485, .035), (.704, .072), (.676, .095), (.584, .088)],
    "PCA KMeans": [(.642, .052), (.669, .085), (.529, .002), (.616, .065), (.618, .068), (.520, .053)],
    "RND": [(.628, .007), (.618, .012), (.545, .013), (.551, .044), (.537, .014), (.507, .017)],
    "LogpZO": [(.618, .067), (.503, .102), (.552, .071), (.674, .030), (.628, .028), (.581, .021)],
    "Cluster Entropy": [(.629, .050), (.656, .069), (.602, .029), (.526, .055), (.506, .067), (.490, .050)],
    "EigenScore": [(.553, .027), (.487, .030), (.532, .024), (.566, .017), (.538, .025), (.554, .017)],
    "STAC": [(.615, .058), (.586, .072), (.556, .068), (.591, .017), (.598, .048), (.576, .021)],
    "ACE": [(.596, .032), (.545, .008), (.553, .033), (.591, .018), (.595, .019), (.552, .006)],
    "SAFE-LSTM": [(.629, .012), (.524, .030), (.587, .027), (.484, .063), (.533, .115), (.482, .065)],
    "SAFE-MLP": [(.788, .111), (.766, .106), (.581, .084), (.641, .029), (.634, .084), (.500, .038)],
    "Ours": [(.856, .075), (.827, .098), (.662, .100), (.713, .035), (.709, .023), (.608, .017)],
}
# 표 3 (실로봇 π0.5, 표준편차 없음). 칸: CUBE seen bACC, TWA, unseen bACC, TWA, KITCHEN seen bACC, TWA, unseen bACC, TWA
T3_COLS = ["CUBE_seen_bACC", "CUBE_seen_TWA", "CUBE_unseen_bACC", "CUBE_unseen_TWA",
           "KITCHEN_seen_bACC", "KITCHEN_seen_TWA", "KITCHEN_unseen_bACC", "KITCHEN_unseen_TWA"]
T3 = {
    "Mahalanobis": [.683, .652, .681, .623, .779, .754, .630, .608],
    "Cosine k-NN": [.674, .617, .658, .647, .693, .612, .644, .592],
    "PCA KMeans": [.525, .509, .472, .463, .541, .522, .566, .553],
    "RND": [.517, .505, .547, .538, .679, .661, .615, .605],
    "LogpZO": [.699, .666, .660, .639, .895, .811, .837, .794],
    "SAFE-LSTM": [.723, .597, .714, .623, .846, .780, .595, .577],
    "SAFE-MLP": [.992, .847, .797, .650, .784, .748, .878, .768],
    "Ours": [.966, .852, .914, .800, .968, .863, .972, .876],
}
CLASSIFIER = ["SAFE-LSTM", "SAFE-MLP"]

# 표 4(요약)와 표 14(자세히): seen, unseen bACC
T4 = {"OpenVLA": {"MLP": .765, "GRU": .834, "Transformer": .804, "LSTM": .843},
      "pi0": {"MLP": .743, "GRU": .893, "Transformer": .824, "LSTM": .888}}
T14 = {"OpenVLA": {"MLP": (.757, .772), "GRU": (.844, .822), "Transformer": (.818, .788), "LSTM": (.852, .834)},
       "pi0": {"MLP": (.770, .714), "GRU": (.868, .916), "Transformer": (.836, .811), "LSTM": (.885, .892)}}
T5 = {"inter_only": {"OpenVLA": .825, "pi0": .856}, "intra_only": {"OpenVLA": .579, "pi0": .601},
      "both": {"OpenVLA": .843, "pi0": .888}}
# 그림 4b(π0, 행 m_r = 0.1, 0.2, 0.5, 1.0, 열 m_o = 0.1, 0.2, 0.5, 1.0), 단위 %
FIG4B = np.array([[86.0, 87.8, 87.2, 86.0], [85.3, 85.5, 81.2, 81.2], [85.4, 86.8, 86.4, 84.8], [85.0, 88.2, 88.8, 84.4]])
# 표 10: 추정 onset(정규화)
T10_ONSET = {"OpenVLA": {"Oracle": .401, "tmax": .508, "tonset": .417}, "pi0": {"Oracle": .478, "tmax": .546, "tonset": .470}}
# 표 13: 검출 지연(평균, 표준편차), 순서 OpenVLA seen, unseen, π0 seen, unseen
T13_LAG = {"SAFE-LSTM": [(.035, .054), (-.147, .087), (.196, .091), (.037, .102)],
           "SAFE-MLP": [(-.057, .045), (-.272, .189), (.121, .102), (-.052, .154)],
           "Ours": [(.042, .043), (.019, .016), (.078, .030), (.052, .093)]}
T13_BACC = {"SAFE-LSTM": [.670, .686, .774, .609], "SAFE-MLP": [.823, .775, .870, .801], "Ours": [.852, .834, .885, .892]}
# 표 10·11·14의 Ours(t_onset, Functional CP, LSTM) 행
T10_TONSET = {"OpenVLA": [.852, .853, .660, .834, .828, .663], "pi0": [.885, .926, .693, .892, .921, .705]}
T11_FCP = T10_TONSET
T14_LSTM = {"OpenVLA": [.852, .853, .660, .834, .828, .663], "pi0": [.885, .926, .693, .892, .921, .705]}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def welch(m1, s1, m2, s2, n=3):
    v1, v2 = s1 ** 2 / n, s2 ** 2 / n
    se = math.sqrt(v1 + v2)
    if se == 0:
        return None, None, None
    t = (m1 - m2) / se
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n - 1) + v2 ** 2 / (n - 1))
    return t, df, float(2 * stats.t.sf(abs(t), df))


def table_winners(table, cols, with_sd=True):
    rows = []
    for j, col in enumerate(cols):
        vals = {k: (v[j][0] if with_sd else v[j]) for k, v in table.items()}
        best_base = max((k for k in vals if k != "Ours"), key=lambda k: vals[k])
        rows.append({"cell": col, "ours": vals["Ours"], "best_baseline": best_base,
                     "best_baseline_value": vals[best_base],
                     "ours_minus_best": round(vals["Ours"] - vals[best_base], 4),
                     "ours_is_best": vals["Ours"] > vals[best_base]})
    return rows


def bacc_se(n_s, n_f, tpr, tnr):
    return 0.5 * math.sqrt(tpr * (1 - tpr) / n_f + tnr * (1 - tnr) / n_s)


def main():
    res = {"source": "arXiv:2605.30834 v2 (2026-09-25); v1 (2026-05-29) 표 1–11·13·14와 값 같음",
           "assumptions": {
               "seeds": "표 1·2의 ±는 시드 3개의 표준편차로 읽음(ddof 미기재). Welch 검정은 n = 3으로 계산",
               "independence": "같은 시드의 같은 분할을 쓰므로 방법 사이 쌍체가 맞지만 시드별 값이 없어 독립 표본 Welch로 근사",
               "eval_counts": "평가 롤아웃 수는 표 15, 성공률은 표 1·2·3 머리글(과제 분할마다 달라질 수 있음)"}}

    # 1. 칸별 1등과 Welch + Holm
    sims = {"T1_OpenVLA": T1_OPENVLA, "T1_pi0": T1_PI0, "T2_pi05_VLABench": T2_PI05}
    winners, tests = {}, []
    for name, tab in sims.items():
        winners[name] = table_winners(tab, METRICS)
        for w in winners[name]:
            j = METRICS.index(w["cell"])
            o, b = tab["Ours"][j], tab[w["best_baseline"]][j]
            t, df, p = welch(o[0], o[1], b[0], b[1])
            tests.append({"table": name, "cell": w["cell"], "vs": w["best_baseline"], "diff": round(o[0] - b[0], 4),
                          "t": None if t is None else round(t, 3), "df": None if df is None else round(df, 2), "p": p})
    adj = holm([x["p"] for x in tests])
    for x, a in zip(tests, adj):
        x["p_holm"] = a
    winners["T3_real"] = table_winners(T3, T3_COLS, with_sd=False)
    n_cells = sum(len(v) for v in winners.values())
    n_best = sum(w["ours_is_best"] for v in winners.values() for w in v)
    res["sota_cells"] = {"cells": n_cells, "ours_best": n_best,
                         "exceptions": [dict(table=k, **w) for k, v in winners.items() for w in v if not w["ours_is_best"]],
                         "per_table": winners}
    res["welch_vs_strongest_baseline"] = {"tests": tests, "n": len(tests),
                                          "p_below_0.05": sum(x["p"] < .05 for x in tests),
                                          "holm_below_0.05": sum(x["p_holm"] < .05 for x in tests)}
    # SAFE-MLP와 칸별 Welch(본문이 비교하는 상대)
    safe_tests = []
    for name, tab in sims.items():
        for j, col in enumerate(METRICS):
            o, b = tab["Ours"][j], tab["SAFE-MLP"][j]
            t, df, p = welch(o[0], o[1], b[0], b[1])
            safe_tests.append({"table": name, "cell": col, "diff": round(o[0] - b[0], 4), "t": round(t, 3), "p": p})
    for x, a in zip(safe_tests, holm([x["p"] for x in safe_tests])):
        x["p_holm"] = a
    res["welch_vs_safe_mlp"] = {"tests": safe_tests, "p_below_0.05": sum(x["p"] < .05 for x in safe_tests),
                                "holm_below_0.05": sum(x["p_holm"] < .05 for x in safe_tests),
                                "min_p": min(x["p"] for x in safe_tests)}

    # 2. 본문 차이 수치
    t2o, t2s = T2_PI05["Ours"], T2_PI05["SAFE-MLP"]
    text = {
        "VLABench seen bACC +6.8": round(t2o[0][0] - t2s[0][0], 3),
        "VLABench seen TWA +8.1": round(t2o[2][0] - t2s[2][0], 3),
        "VLABench unseen bACC +7.2": round(t2o[3][0] - t2s[3][0], 3),
        "VLABench unseen TWA +10.8": round(t2o[5][0] - t2s[5][0], 3),
        "VLABench unseen bACC, 가장 강한 기준선(Cosine k-NN)과의 차": round(t2o[3][0] - T2_PI05["Cosine k-NN"][3][0], 3),
        "CUBE unseen bACC +11.7 (SAFE-MLP)": round(T3["Ours"][2] - T3["SAFE-MLP"][2], 3),
        "CUBE unseen TWA +15.0": round(T3["Ours"][3] - T3["SAFE-MLP"][3], 3),
        "Mahalanobis OpenVLA 67.0 -> 51.3": [T1_OPENVLA["Mahalanobis"][0][0], T1_OPENVLA["Mahalanobis"][3][0]],
        "SAFE-MLP 평균 bACC OpenVLA": round((T1_OPENVLA["SAFE-MLP"][0][0] + T1_OPENVLA["SAFE-MLP"][3][0]) / 2, 4),
        "SAFE-MLP 평균 bACC pi0": round((T1_PI0["SAFE-MLP"][0][0] + T1_PI0["SAFE-MLP"][3][0]) / 2, 4),
        "표 5 inter 단독 - SAFE-MLP OpenVLA (+2.6)": round(T5["inter_only"]["OpenVLA"] - (.823 + .775) / 2, 4),
        "표 5 inter 단독 - SAFE-MLP pi0 (+2.1)": round(T5["inter_only"]["pi0"] - (.870 + .801) / 2, 4),
        "표 5 both - inter OpenVLA (+1.8)": round(T5["both"]["OpenVLA"] - T5["inter_only"]["OpenVLA"], 3),
        "표 5 both - inter pi0 (+3.2)": round(T5["both"]["pi0"] - T5["inter_only"]["pi0"], 3),
        "표 6 VLM 대비 (+13.1)": round(.843 - .712, 3),
        "표 6 속도비(0.001 s 표기의 반올림 범위 0.0005–0.0015 s)": [round(2.343 / .001), round(2.343 / .0015), round(2.343 / .0005)],
        "그림 4a 균일 표지 bACC(본문 차이로 역산)": {"OpenVLA": round(.843 - .194, 3), "pi0": round(.888 - .186, 3)},
    }
    # "up to +11.7% over the strongest classifier-based baseline": 칸별 Ours - max(SAFE-LSTM, SAFE-MLP)의 최댓값
    gaps = []
    for name, tab in sims.items():
        j = 0
        for j in (0, 3):
            gaps.append((name + ":" + METRICS[j], round(tab["Ours"][j][0] - max(tab[c][j][0] for c in CLASSIFIER), 3),
                         round(tab["Ours"][j][0] - tab["SAFE-MLP"][j][0], 3)))
    for j in (0, 2, 4, 6):
        gaps.append(("T3:" + T3_COLS[j], round(T3["Ours"][j] - max(T3[c][j] for c in CLASSIFIER), 3),
                     round(T3["Ours"][j] - T3["SAFE-MLP"][j], 3)))
    text["bACC 이득(칸, 두 SAFE 중 큰 값 대비, SAFE-MLP 대비)"] = gaps
    text["두 SAFE 중 큰 값 대비 최대 이득"] = max(g[1] for g in gaps)
    text["SAFE-MLP 대비 최대 이득"] = max(g[2] for g in gaps)
    res["text_numbers"] = text

    # 3. 정수 일치
    def pct_options(k, n):
        v = 100 * k / n
        return {"k": k, "n": n, "pct": round(v, 4), "round_half_even_1dp": round(v, 1),
                "truncate_1dp": math.floor(v * 10 + 1e-9) / 10}
    integer = {
        "LIBERO OpenVLA 51.0% of 500": pct_options(255, 500),
        "LIBERO pi0 84.2% of 500": pct_options(421, 500),
        "VLABench 40.3% of 500: 0.403*500": 0.403 * 500,
        "VLABench 후보": [pct_options(201, 500), pct_options(202, 500)],
        "VLABench 40.3%가 되는 n (n ≤ 600, 반올림)": [n for n in range(50, 601) if any(abs(100 * k / n - 40.3) < .05 for k in range(n + 1))][:12],
        "CUBE 98/160": pct_options(98, 160),
        "KITCHEN 102/160": pct_options(102, 160),
        "F.2 90.7% of 304": [pct_options(275, 304), pct_options(276, 304)],
        "F.2 75.0% of 76": pct_options(57, 76),
        "F.2 304 = 76 x 4": 76 * 4,
        "표 15 LIBERO 분할 (과제당 50회, 60/10/30%)": {"train": 7 * 30, "calib": 7 * 5, "seen": 7 * 15, "unseen": 3 * 50},
        "표 15 실로봇 분할 (과제당 40회)": {"train": 3 * 24, "calib": 3 * 4, "seen": 3 * 12, "unseen": 40, "total": 160},
    }
    # C.4: 83.4 → 87.4 %. 가능한 n과 Fisher
    c4 = {}
    for n in (150, 450, 500):
        k1, k2 = round(.834 * n), round(.874 * n)
        ok = abs(100 * k1 / n - 83.4) < .05 and abs(100 * k2 / n - 87.4) < .05
        entry = {"k_base": k1, "k_steer": k2, "both_match": ok}
        if ok:
            entry["fisher_two_sided_p"] = float(stats.fisher_exact([[k2, n - k2], [k1, n - k1]])[1])
        c4[str(n)] = entry
    c4["n_le_600_both_match"] = [n for n in range(20, 601)
                                 if any(abs(100 * k / n - 83.4) < .05 for k in range(n + 1))
                                 and any(abs(100 * k / n - 87.4) < .05 for k in range(n + 1))]
    integer["C.4 정책 조종 83.4 -> 87.4 (n 가정)"] = c4
    res["integer_checks"] = integer

    # 4. 표 4 대 표 14 반올림 구간
    t4chk = {}
    for pol in T14:
        for arch, (s, u) in T14[pol].items():
            lo, hi = (s - .0005 + u - .0005) / 2, (s + .0005 + u + .0005) / 2
            t4chk[f"{pol}/{arch}"] = {"table14_mean": round((s + u) / 2, 4), "possible_range": [round(lo, 4), round(hi, 4)],
                                      "table4": T4[pol][arch],
                                      # 표 14 두 값의 반올림 전 평균 구간 [lo, hi)와 표 4 값의 반올림 전 구간이 겹치는지
                                      "consistent": bool(lo < T4[pol][arch] + .0005 - 1e-9 and hi > T4[pol][arch] - .0005 + 1e-9)}
    res["table4_vs_table14"] = t4chk
    res["table4_vs_table14_inconsistent"] = [k for k, v in t4chk.items() if not v["consistent"]]

    # 5. 그림 4b
    mean = float(FIG4B.mean())
    dev = FIG4B - mean
    res["fig4b_margin_grid"] = {"mean": round(mean, 3), "min": float(FIG4B.min()), "max": float(FIG4B.max()),
                                "max_abs_dev_pp": round(float(np.abs(dev).max()), 3),
                                "max_rel_dev_pct": round(float(np.abs(dev).max() / mean * 100), 2),
                                "cells_over_4pp": int((np.abs(dev) > 4).sum()),
                                "best": "m_r = 1.0, m_o = 0.5 -> 88.8"}

    # 6. 표 10·11·13·14의 Ours 행이 표 1과 같은지
    same = {}
    for pol, t1 in (("OpenVLA", T1_OPENVLA), ("pi0", T1_PI0)):
        ours = [m for m, _ in t1["Ours"]]
        same[pol] = {"T10_tonset": T10_TONSET[pol] == ours, "T11_functionalCP": T11_FCP[pol] == ours,
                     "T14_LSTM": T14_LSTM[pol] == ours,
                     "T13_bACC": T13_BACC["Ours"][0:2] == [ours[0], ours[3]] if pol == "OpenVLA" else T13_BACC["Ours"][2:4] == [ours[0], ours[3]]}
    for m in ("SAFE-LSTM", "SAFE-MLP"):
        same[m + "_T13_vs_T1"] = T13_BACC[m] == [T1_OPENVLA[m][0][0], T1_OPENVLA[m][3][0], T1_PI0[m][0][0], T1_PI0[m][3][0]]
    res["rows_identical_to_table1"] = same
    res["table10_onset_offsets"] = {pol: {"tmax - oracle": round(v["tmax"] - v["Oracle"], 3),
                                          "tonset - oracle": round(v["tonset"] - v["Oracle"], 3)} for pol, v in T10_ONSET.items()}

    # 7. TNR 하한: bACC = (TPR + TNR)/2 ≤ (1 + TNR)/2 → TNR ≥ 2·bACC − 1. 등각 띠의 목표 TNR은 1 − α(평균 α = 0.2 → 0.8)
    tnr = []
    for name, tab in sims.items():
        for k, v in tab.items():
            for j in (0, 3):
                lb = 2 * v[j][0] - 1
                if lb > .8:
                    tnr.append({"table": name, "method": k, "cell": METRICS[j], "bACC": v[j][0], "TNR_min": round(lb, 3)})
    for k, v in T3.items():
        for j in (0, 2, 4, 6):
            lb = 2 * v[j] - 1
            if lb > .8:
                tnr.append({"table": "T3_real", "method": k, "cell": T3_COLS[j], "bACC": v[j], "TNR_min": round(lb, 3)})
    res["tnr_lower_bound_above_0.8"] = tnr
    # π0(성공률 84.2%)는 wACC가 TNR 쪽으로 기울어 TNR을 풀 수 있다. β를 전체 성공률로 근사(분할마다 다를 수 있음)
    beta = .842
    implied = {}
    for k, v in T1_PI0.items():
        for j, split in ((0, "seen"), (3, "unseen")):
            b, w = v[j][0], v[j + 1][0]
            tnr_ = (w - (1 - beta) * 2 * b) / (beta - (1 - beta))
            implied[f"{k}/{split}"] = {"TNR": round(tnr_, 3), "TPR": round(2 * b - tnr_, 3)}
    res["pi0_implied_TNR_TPR_beta_0.842"] = implied

    # 7b. wACC 정의 두 가지로 TNR 풀기. 등각 띠의 오경보율은 검출기와 상관없이 보정의 교환 가능성으로 정해지므로,
    #     본 과제(seen)에서는 어느 방법이든 TNR이 대략 1 − α(평균 0.8, 공식 코드 규칙이면 0.76–0.78) 근처여야 한다.
    #     eq11: wACC = β·TNR + (1 − β)·TPR (논문 식 11, 코드의 "wACC" = 정확도)
    #     reverse: wACC = β·TPR + (1 − β)·TNR (코드의 "wACC_reverse")
    def solve(b, w, beta, kind):
        if kind == "eq11":
            tnr_ = (w - (1 - beta) * 2 * b) / (2 * beta - 1)
        else:
            tnr_ = (w - beta * 2 * b) / (1 - 2 * beta)
        return tnr_, 2 * b - tnr_
    wdef = {}
    for name, tab, beta in (("T1_pi0", T1_PI0, .842), ("T2_pi05_VLABench", T2_PI05, .403)):
        for split, j in (("seen", 0), ("unseen", 3)):
            for kind in ("eq11", "reverse"):
                vals = {}
                for k, v in tab.items():
                    tnr_, tpr_ = solve(v[j][0], v[j + 1][0], beta, kind)
                    vals[k] = {"TNR": round(tnr_, 3), "TPR": round(tpr_, 3),
                               "feasible": bool(-0.02 <= tnr_ <= 1.02 and -0.02 <= tpr_ <= 1.02)}
                tn = np.array([x["TNR"] for x in vals.values()])
                wdef[f"{name}/{split}/{kind}"] = {
                    "beta": beta, "methods": vals, "median_TNR": round(float(np.median(tn)), 3),
                    "TNR_range": [round(float(tn.min()), 3), round(float(tn.max()), 3)],
                    "infeasible": [k for k, x in vals.items() if not x["feasible"]]}
    res["wacc_definition_check"] = wdef

    # 8. 표 13 지연과 TWA·bACC: bACC − TWA = TPR·E_TP[t/T]/2 → E_TP[t/T] ≥ 2(bACC − TWA)
    lag = {}
    keys = [("OpenVLA", 0, T1_OPENVLA, .401), ("OpenVLA", 1, T1_OPENVLA, .401), ("pi0", 2, T1_PI0, .478), ("pi0", 3, T1_PI0, .478)]
    for pol, idx, tab, onset in keys:
        j = 0 if idx % 2 == 0 else 3
        b, twa = tab["Ours"][j][0], tab["Ours"][j + 2][0]
        det_min = 2 * (b - twa)
        lagv = T13_LAG["Ours"][idx][0]
        lag[f"{pol}/{'seen' if j == 0 else 'unseen'}"] = {
            "detection_time_min_from_TWA": round(det_min, 3),
            "onset_all_failures_table10": onset, "lag_table13": lagv,
            "detection_time_if_TP_onset_equals_all": round(onset - lagv, 3),
            "TP_onset_needed_min": round(det_min + lagv, 3),
            "implied_TPR_if_same_onset": round(det_min / (onset - lagv), 3)}
    res["lag_vs_twa"] = lag

    # 9. 이항 근사 bACC 표준오차 (TPR = TNR = bACC 가정)
    se = {}
    plans = {"LIBERO OpenVLA seen (105, 51%)": (54, 51), "LIBERO OpenVLA unseen (150)": (77, 73),
             "LIBERO pi0 seen (105, 84.2%)": (88, 17), "LIBERO pi0 unseen (150)": (126, 24),
             "VLABench seen (105, 40.3%)": (42, 63), "VLABench unseen (150)": (60, 90),
             "Real CUBE seen (36, 61.2%)": (22, 14), "Real CUBE unseen (40)": (24, 16),
             "Real KITCHEN seen (36, 63.7%)": (23, 13), "Real KITCHEN unseen (40)": (25, 15)}
    for name, (ns, nf) in plans.items():
        s85 = bacc_se(ns, nf, .85, .85)
        se[name] = {"n_success": ns, "n_failure": nf, "se_bACC_at_0.85_one_seed": round(s85, 4),
                    "se_bACC_at_0.85_three_seeds_independent": round(s85 / math.sqrt(3), 4),
                    "min_detectable_diff_2se_independent_methods_one_seed": round(2 * math.sqrt(2) * s85, 3)}
    res["bacc_binomial_se"] = se
    # 실로봇 표 3의 Ours 대 SAFE-MLP: 독립 근사 z (한 시드, 세 시드 합산 두 경우)
    real = {}
    for j, (ns, nf) in zip((0, 2, 4, 6), ((22, 14), (24, 16), (23, 13), (25, 15))):
        o, s = T3["Ours"][j], T3["SAFE-MLP"][j]
        v = bacc_se(ns, nf, o, o) ** 2 + bacc_se(ns, nf, s, s) ** 2
        z1 = (o - s) / math.sqrt(v)
        z3 = (o - s) / math.sqrt(v / 3)
        real[T3_COLS[j]] = {"diff": round(o - s, 3), "z_one_seed": round(z1, 2), "p_one_seed": float(2 * stats.norm.sf(abs(z1))),
                            "z_three_seeds": round(z3, 2), "p_three_seeds": float(2 * stats.norm.sf(abs(z3)))}
    res["real_robot_ours_vs_safe_mlp_binomial"] = real

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("cells", n_cells, "ours best", n_best)
    for e in res["sota_cells"]["exceptions"]:
        print("  not best:", e["table"], e["cell"], e["ours"], "<", e["best_baseline"], e["best_baseline_value"])
    print("welch strongest: p<.05", res["welch_vs_strongest_baseline"]["p_below_0.05"], "holm", res["welch_vs_strongest_baseline"]["holm_below_0.05"])
    print("welch SAFE-MLP: p<.05", res["welch_vs_safe_mlp"]["p_below_0.05"], "holm", res["welch_vs_safe_mlp"]["holm_below_0.05"], "min p", res["welch_vs_safe_mlp"]["min_p"])
    print("max gaps", text["두 SAFE 중 큰 값 대비 최대 이득"], text["SAFE-MLP 대비 최대 이득"])
    print("table4 inconsistent", res["table4_vs_table14_inconsistent"])
    print("fig4b", res["fig4b_margin_grid"])
    print("C.4", c4)
    print("VLABench n", integer["VLABench 40.3%가 되는 n (n ≤ 600, 반올림)"])
    print("identical", same)
    print("TNR>0.8", [(x["table"], x["method"], x["cell"], x["TNR_min"]) for x in tnr])
    print("lag", lag)
    print("real", real)


if __name__ == "__main__":
    main()
