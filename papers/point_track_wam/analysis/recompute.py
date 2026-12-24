"""JOPAT (Point Tracking Improves World Action Models, arXiv:2605.23856 v1) 표·본문 수치 재계산과 검정.

V1  표 1 행 평균과 순위(RK) 재계산
V2  표 1·3·7 값이 어떤 시행 수로 나올 수 있는지(격자 검사)
V3  표 1 LIBERO 비교의 유의성 (스위트당 500회 가정, 1500회 민감도)
V4  표 3 과제별 Joint 대 Latent-only·Track-only (과제당 50회·100회 가정), 부호 검정
V5  표 2·4·5와 그림 4 실로봇 (과제당 10회, A.2): Wilson, Fisher, 층화 CMH, Holm
V6  표 6 사전학습 (스위트 500회 가정)과 표 1·3·6의 같은 값
V7  표 7 OOD (과제당 50회 가정), 열마다 50회 격자, 본문 차이
V8  그림 4·5 벡터 판독 (원문 PDF가 있으면 PyMuPDF로 다시 읽고, 없으면 저장된 값)
V9  본문 수치(차이, 평균) 대조
V10 토큰 수와 매개변수 추정 (논문에 없는 값은 가정으로 표시)
V11 검정력: 40회 대 40회, 500회 대 500회에서 80% 검출 차이

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 수 초)
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
PDF = ROOT / "paper" / "paper.pdf"
TXT = ROOT / "paper" / "paper.txt"

# ---------------------------------------------------------------- 표 값 (원문 v1)
SUITES = ["Spatial", "Object", "Goal", "Long"]
T1 = {  # 방법: (Spatial, Object, Goal, Long, Average 보고값), 순위(RK) 보고값
    "Diffusion Policy": ((78.3, 92.5, 68.3, 50.5, 72.4), (15, 10, 15, 15, 15)),
    "Octo fine-tuned": ((78.9, 85.7, 84.6, 51.1, 75.1), (14, 15, 12, 14, 14)),
    "OpenVLA": ((84.7, 88.4, 79.2, 53.7, 76.5), (11, 14, 13, 13, 13)),
    "pi0 fine-tuned": ((96.8, 98.8, 95.8, 85.2, 94.2), (5, 2, 4, 7, 7)),
    "pi0-Fast": ((96.4, 96.8, 88.6, 60.2, 85.5), (6, 7, 8, 11, 8)),
    "pi0.5-KI": ((98.0, 97.8, 95.6, 85.8, 96.0), (2, 6, 5, 6, 4)),
    "OpenVLA-OFT": ((97.6, 98.4, 97.9, 94.5, 97.1), (3, 4, 2, 3, 3)),
    "SpatialVLA": ((88.2, 89.9, 78.6, 55.5, 78.1), (9, 13, 14, 12, 12)),
    "PD-VLA (reproduced)": ((95.5, 96.7, 94.9, 91.7, 94.7), (7, 8, 7, 4, 5)),
    "STAR": ((95.5, 98.3, 95.0, 88.5, 94.3), (7, 5, 6, 5, 6)),
    "Dita": ((84.2, 96.3, 85.4, 63.8, 82.4), (12, 9, 11, 10, 11)),
    "CoT-VLA": ((87.5, 91.6, 87.6, 69.0, 83.9), (10, 12, 9, 9, 10)),
    "CogVLA": ((98.6, 98.8, 96.6, 95.4, 97.4), (1, 2, 3, 2, 2)),
    "UWM": ((82.3, 92.2, 86.8, 77.6, 84.7), (13, 11, 10, 8, 9)),
    "JOPAT": ((97.2, 98.9, 98.4, 96.4, 97.8), (4, 1, 1, 1, 1)),
}
T3_TASKS = ["Mug-Mug", "Soup-Cheese", "Moka-Moka", "Book-Candy", "Bowl-Drawer",
            "Tomato-Sauce", "Cream-Butter", "Microwave", "Chocolate-Pudding", "Moka-Stove"]
T3 = {
    "Latent-only": [58, 78, 67, 63, 95, 93, 91, 94, 73, 62],
    "Track-only": [2, 14, 26, 14, 2, 48, 66, 32, 46, 12],
    "Joint": [92, 94, 89, 100, 100, 100, 100, 100, 91, 98],
}
T3_AVG = {"Latent-only": 77.4, "Track-only": 26.2, "Joint": 96.4}
RR_TASKS = ["Cook-Soup", "Insert-Peg", "Push-Tomato", "Pick-Grocery"]
RR = {  # 실로봇 성공률(%) 과제당 10회 (A.2) → 성공 수 = 값/10
    "ACT (표 2)": [40, 0, 70, 50],
    "UWM (표 2)": [10, 0, 80, 40],
    "JOPAT (표 2, 4, 5)": [60, 10, 100, 60],
    "Latent-only (표 4)": [40, 0, 70, 30],
    "Track-only (표 4)": [10, 0, 30, 20],
    "w/o visibility (표 5)": [40, 0, 90, 60],
    "w/o pretrain (그림 4)": [0, 0, 10, 30],
}
RR_AVG = {"ACT (표 2)": 40.0, "UWM (표 2)": 32.5, "JOPAT (표 2, 4, 5)": 57.5, "Latent-only (표 4)": 35.0,
          "Track-only (표 4)": 15.0, "w/o visibility (표 5)": 47.5, "w/o pretrain (그림 4)": 10.0}
T6 = {"w/o PT": [11.9, 31.6, 66.1], "DROID PT": [64.2, 82.7, 96.4], "OpenVid-1M PT": [48.5, 84.6, 95.1]}
T6_DEMOS = [10, 25, 50]
T7_TASKS = ["Book-Candy", "Soup-Cheese", "Bowl-Drawer", "Moka-Moka", "Mug-Mug"]
T7 = {
    "Diffusion Policy": ([0.24, 0.21, 0.56, 0.44, 0.18], 0.32),
    "pi0.5 fine-tuned": ([0.95, 0.82, 0.12, 0.70, 0.08], 0.53),
    "UWM": ([0.38, 0.44, 0.52, 0.22, 0.14], 0.34),
    "JOPAT": ([0.88, 0.78, 0.68, 0.48, 0.50], 0.66),
}
FIG5_SAVED = {  # 그림 5 벡터 판독 값 (H = 16, 64, 128), 아래 read_fig5()가 PDF에서 다시 읽음
    "Cook-Soup": [60.0, 60.0, 80.0], "Insert-Peg": [10.0, 0.0, 0.0], "Push-Tomato": [100.0, 100.0, 100.0],
    "Pick-Grocery": [60.0, 70.0, 60.0], "Avg.": [57.5, 57.5, 60.0]}


# ---------------------------------------------------------------- 도구
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def cmh(tables):
    """층화 2x2 표들의 Cochran-Mantel-Haenszel 검정 (연속성 보정, 양측). tables: [(k1, n1, k2, n2), ...]"""
    num, var, used = 0.0, 0.0, 0
    for k1, n1, k2, n2 in tables:
        a, b, c, d = k1, n1 - k1, k2, n2 - k2
        n = a + b + c + d
        m1, m0 = a + c, b + d
        if m1 == 0 or m0 == 0:
            continue  # 정보 없는 층
        used += 1
        num += a - n1 * m1 / n
        var += n1 * n2 * m1 * m0 / (n * n * (n - 1))
    if var == 0:
        return {"chi2": None, "p": 1.0, "strata_used": used}
    chi2 = (abs(num) - 0.5) ** 2 / var
    return {"chi2": chi2, "p": float(stats.chi2.sf(chi2, 1)), "strata_used": used}


def possible(value_pct, n, decimals):
    """보고값(%)이 n회 정수 성공으로 반올림해 나올 수 있는지."""
    half = 0.5 * 10 ** (-decimals)
    lo, hi = (value_pct - half) / 100 * n, (value_pct + half) / 100 * n
    k = math.ceil(lo - 1e-9)
    return k <= hi + 1e-9 and k <= n


def min_n(value_pct, decimals, n_max=5000):
    for n in range(1, n_max + 1):
        if possible(value_pct, n, decimals):
            return n
    return None


def mde_two_prop(p1, n, alpha=0.05, power=0.8):
    """n 대 n에서 기준 p1보다 높은 p2를 80% 검정력으로 검출하는 최소 차이(정규 근사, 양측)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    for p2 in np.arange(p1 + 0.001, 1.0, 0.001):
        pb = (p1 + p2) / 2
        se0 = math.sqrt(2 * pb * (1 - pb) / n)
        se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
        if (p2 - p1 - za * se0) / se1 >= zb:
            return round(p2 - p1, 3)
    return None


def find_line(s):
    if not TXT.exists():
        return None
    for i, line in enumerate(TXT.read_text(encoding="utf-8").splitlines(), 1):
        if s in line:
            return i
    return None


# ---------------------------------------------------------------- V1
def v1():
    rows = {}
    for m, (v, rk) in T1.items():
        mean = sum(v[:4]) / 4
        rows[m] = {"mean_of_suites": round(mean, 3), "reported_avg": v[4], "diff": round(v[4] - mean, 3),
                   "rounds_to_reported": abs(round(mean + 1e-9, 1) - v[4]) < 1e-6}
    # 보고된 평균을 그대로 받아들일 때 JOPAT 스위트 값의 원래(반올림 전) 범위
    j = T1["JOPAT"][0]
    lo, hi = (sum(j[:4]) - 0.2) / 4, (sum(j[:4]) + 0.2) / 4
    # 순위 재계산 (높은 값이 1위, 같은 값은 같은 순위 = 최소 순위)
    ranks = {}
    names = list(T1)
    for c in range(5):
        vals = {m: T1[m][0][c] for m in names}
        rec = {m: 1 + sum(1 for o in names if vals[o] > vals[m] + 1e-9) for m in names}
        mism = {m: {"reported": T1[m][1][c], "recomputed": rec[m]} for m in names if rec[m] != T1[m][1][c]}
        ranks[(SUITES + ["Average"])[c]] = mism
    # pi0.5-KI 평균을 행 평균(94.3)으로 바꿨을 때의 평균 순위
    alt = {m: (T1[m][0][4] if m != "pi0.5-KI" else round(sum(T1[m][0][:4]) / 4, 1)) for m in names}
    alt_rank = {m: 1 + sum(1 for o in names if alt[o] > alt[m] + 1e-9) for m in names}
    # 스위트별 JOPAT 대 다른 방법 최고값
    best_other = {}
    for c, s in enumerate(SUITES + ["Average"]):
        others = {m: T1[m][0][c] for m in names if m != "JOPAT"}
        bm = max(others, key=others.get)
        best_other[s] = {"best_other": bm, "value": others[bm], "jopat": T1["JOPAT"][0][c],
                         "jopat_minus_best": round(T1["JOPAT"][0][c] - others[bm], 2),
                         "jopat_minus_uwm": round(T1["JOPAT"][0][c] - T1["UWM"][0][c], 2)}
    return {"rows": rows, "jopat_true_mean_range_if_suites_rounded": [round(lo, 4), round(hi, 4)],
            "jopat_avg_97_8_requires_true_mean_ge": 97.75, "rank_mismatches": ranks,
            "avg_rank_if_pi05ki_avg_is_row_mean_94_3": {m: alt_rank[m] for m in ("pi0.5-KI", "PD-VLA (reproduced)", "STAR", "pi0 fine-tuned")},
            "jopat_vs_best_other_and_uwm": best_other,
            "loc": {"table1": find_line("Table 1: Simulation experimental results"), "jopat_row": find_line("JOPAT                      97.2")}}


# ---------------------------------------------------------------- V2
def v2():
    out = {}
    # 표 1 스위트 값 (소수 한 자리): 500회(과제당 50) 또는 1500회(3시드)로 나올 수 있는지
    for m, (v, _) in T1.items():
        out.setdefault("table1", {})[m] = {
            "not_possible_with_500": [SUITES[i] for i in range(4) if not possible(v[i], 500, 1)],
            "not_possible_with_1500": [SUITES[i] for i in range(4) if not possible(v[i], 1500, 1)]}
    jt = T1["JOPAT"][0][:4]
    out["jopat_suite_min_n"] = {SUITES[i]: min_n(jt[i], 1) for i in range(4)}
    # 표 3 (정수 %): 과제당 50회면 짝수만 가능
    out["table3_odd_cells_impossible_with_50"] = {m: [T3_TASKS[i] for i, x in enumerate(v) if not possible(x, 50, 0)]
                                                 for m, v in T3.items()}
    # 표 7 (소수 두 자리 비율): 과제당 50회면 0.02 배수
    out["table7_cells_impossible_with_50"] = {m: [T7_TASKS[i] for i, x in enumerate(v) if not possible(100 * x, 50, 0)]
                                             for m, (v, _) in T7.items()}
    out["table7_cells_impossible_with_100"] = {m: [T7_TASKS[i] for i, x in enumerate(v) if not possible(100 * x, 100, 0)]
                                              for m, (v, _) in T7.items()}
    return out


# ---------------------------------------------------------------- V3
def v3():
    res = {}
    for n in (500, 1500):
        comps = []
        for other in ("CogVLA", "OpenVLA-OFT", "pi0.5-KI", "UWM"):
            for c, s in enumerate(SUITES):
                kj = round(T1["JOPAT"][0][c] / 100 * n)
                ko = round(T1[other][0][c] / 100 * n)
                comps.append({"vs": other, "suite": s, "jopat_k": kj, "other_k": ko, "n": n, "p": fisher(kj, n, ko, n)})
            kj = round(T1["JOPAT"][0][4] / 100 * 4 * n)
            ko = round(T1[other][0][4] / 100 * 4 * n)
            comps.append({"vs": other, "suite": "Average(합산)", "jopat_k": kj, "other_k": ko, "n": 4 * n, "p": fisher(kj, 4 * n, ko, 4 * n)})
        res[f"n_per_suite_{n}"] = comps
    # Long 순위: JOPAT 96.4 대 CogVLA 95.4 대 OFT 94.5
    return res


# ---------------------------------------------------------------- V4
def v4():
    out = {}
    for n in (50, 100):
        fam = []
        for other in ("Latent-only", "Track-only"):
            for i, t in enumerate(T3_TASKS):
                kj, ko = round(T3["Joint"][i] / 100 * n), round(T3[other][i] / 100 * n)
                fam.append({"vs": other, "task": t, "joint": T3["Joint"][i], "other": T3[other][i], "p": fisher(kj, n, ko, n)})
        adj = holm([f["p"] for f in fam if f["vs"] == "Latent-only"])
        k = 0
        for f in fam:
            if f["vs"] == "Latent-only":
                f["holm_within_latent10"] = adj[k]
                k += 1
        out[f"n_per_task_{n}"] = fam
        out[f"n_per_task_{n}_latent_sig_after_holm"] = [f["task"] for f in fam if f["vs"] == "Latent-only" and f["holm_within_latent10"] < 0.05]
    wins = sum(1 for a, b in zip(T3["Joint"], T3["Latent-only"]) if a > b)
    out["sign_test_joint_vs_latent"] = {"wins": wins, "of": 10, "p_two_sided": float(stats.binomtest(wins, 10, 0.5).pvalue)}
    gains = [a - b for a, b in zip(T3["Joint"], T3["Latent-only"])]
    out["joint_minus_latent_per_task"] = dict(zip(T3_TASKS, gains))
    out["latent_only_vs_uwm_long"] = {"latent_only_table3": 77.4, "uwm_table1_long": 77.6}
    out["averages"] = {m: {"recomputed": sum(v) / 10, "reported": T3_AVG[m]} for m, v in T3.items()}
    return out


# ---------------------------------------------------------------- V5
def v5():
    k = {m: [v // 10 for v in vals] for m, vals in RR.items()}
    per = {}
    for m, ks in k.items():
        tot = sum(ks)
        per[m] = {"successes": ks, "total": f"{tot}/40", "rate": tot / 40, "wilson95": [round(x, 3) for x in wilson(tot, 40)],
                  "avg_recomputed": sum(RR[m]) / 4, "avg_reported": RR_AVG[m]}
    J = "JOPAT (표 2, 4, 5)"
    comps = []
    for m in k:
        if m == J:
            continue
        tables = [(k[J][i], 10, k[m][i], 10) for i in range(4)]
        comps.append({"vs": m, "pooled": f"{sum(k[J])}/40 vs {sum(k[m])}/40",
                      "fisher_pooled": fisher(sum(k[J]), 40, sum(k[m]), 40), "cmh": cmh(tables),
                      "per_task_fisher": {RR_TASKS[i]: fisher(k[J][i], 10, k[m][i], 10) for i in range(4)}})
    adj = holm([c["fisher_pooled"] for c in comps])
    adj_cmh = holm([c["cmh"]["p"] for c in comps])
    for c, a, b in zip(comps, adj, adj_cmh):
        c["holm_pooled_6"] = a
        c["holm_cmh_6"] = b
    # "가장 큰 이득" 서술 확인 (표 2 본문: Push-Tomato)
    gain_vs = {m: {RR_TASKS[i]: RR[J][i] - RR[m][i] for i in range(4)} for m in ("ACT (표 2)", "UWM (표 2)")}
    return {"per_method": per, "jopat_vs": comps, "gain_by_task_vs_baselines": gain_vs,
            "loc": {"rollouts": find_line("We report success rate over 10 evaluation")}}


# ---------------------------------------------------------------- V6
def v6():
    out = {"same_value_96_4": {"table1_long_jopat": T1["JOPAT"][0][3], "table3_joint_avg": T3_AVG["Joint"],
                               "table6_droid_50": T6["DROID PT"][2]},
           "table1_protocol_text": "JOPAT is pretrained on LIBERO-90 for 100K steps (5.1)",
           "table3_protocol_text": "All variants are pretrained on DROID action-free videos (Table 3 caption)",
           "loc": {"libero90": find_line("on LIBERO-90 for 100K steps"), "droid_caption": find_line("All variants are pretrained on DROID")}}
    comps = []
    for n in (500,):
        for j, d in enumerate(T6_DEMOS):
            a = {kk: round(v[j] / 100 * n) for kk, v in T6.items()}
            comps.append({"demos": d, "droid_vs_none_p": fisher(a["DROID PT"], n, a["w/o PT"], n),
                          "openvid_vs_droid_p": fisher(a["OpenVid-1M PT"], n, a["DROID PT"], n),
                          "openvid_minus_droid": round(T6["OpenVid-1M PT"][j] - T6["DROID PT"][j], 1)})
    out["fisher_n500"] = comps
    out["granularity_500"] = {kk: [d for d, x in zip(T6_DEMOS, v) if not possible(x, 500, 1)] for kk, v in T6.items()}
    out["pt_effect_vs_track_effect_long_50demos"] = {"droid_pt_minus_none": round(96.4 - 66.1, 1),
                                                     "joint_minus_latent_only": round(96.4 - 77.4, 1)}
    return out


# ---------------------------------------------------------------- V7
def v7():
    out = {"avg": {}}
    for m, (v, rep) in T7.items():
        out["avg"][m] = {"recomputed": round(sum(v) / 5, 4), "reported": rep}
    j = T7["JOPAT"][0]
    out["text_diffs"] = {m: round(100 * (T7["JOPAT"][1] - rep), 1) for m, (v, rep) in T7.items() if m != "JOPAT"}
    out["vs_uwm_per_task_points"] = {T7_TASKS[i]: round(100 * (j[i] - T7["UWM"][0][i])) for i in range(5)}
    out["best_per_task"] = {T7_TASKS[i]: max(T7, key=lambda m: T7[m][0][i]) for i in range(5)}
    n = 50
    fam = []
    for other in ("UWM", "pi0.5 fine-tuned"):
        for i, t in enumerate(T7_TASKS):
            kj, ko = round(j[i] * n), round(T7[other][0][i] * n)
            fam.append({"vs": other, "task": t, "p": fisher(kj, n, ko, n)})
        tables = [(round(j[i] * n), n, round(T7[other][0][i] * n), n) for i in range(5)]
        kj, ko = sum(t[0] for t in tables), sum(t[2] for t in tables)
        out[f"pooled_vs_{other}"] = {"k": f"{kj}/250 vs {ko}/250", "fisher": fisher(kj, 250, ko, 250), "cmh": cmh(tables)}
    adj = holm([f["p"] for f in fam])
    for f, a in zip(fam, adj):
        f["holm10"] = a
    out["per_task_n50"] = fam
    # 표 7의 5과제는 UWM 원 논문(arXiv:2504.02792) LIBERO 교란 실험의 5과제와 같은 집합
    out["same_five_tasks_as_uwm_paper_perturbed_libero"] = True
    return out


# ---------------------------------------------------------------- V8
def read_fig5():
    """그림 5(18쪽) 선 끝점의 y 좌표를 눈금선 y(0, 20, ..., 100)에 맞춰 읽는다. 범례 색으로 과제를 고른다."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None
    if not PDF.exists():
        return None
    page = fitz.open(str(PDF))[17]
    grid = sorted({round(d["rect"].y0, 1) for d in page.get_drawings()  # 점선 눈금선만 (dashes가 "[] 0"이 아닌 것)
                   if str(d.get("dashes") or "").strip() not in ("", "[] 0") and d["rect"].height < 0.1
                   and 320 < d["rect"].y0 < 470})
    if len(grid) != 6:
        return None
    y100, y0 = grid[0], grid[-1]
    legend = {}
    for d in page.get_drawings():  # 범례: x 413.5–431.0의 짧은 선
        r = d["rect"]
        if d.get("color") and abs(r.x0 - 413.5) < 1 and r.height < 0.1:
            legend[tuple(round(c, 3) for c in d["color"])] = r.y0
    names = ["Cook-Soup", "Insert-Peg", "Push-Tomato", "Pick-Grocery", "Avg."]
    order = sorted(legend, key=legend.get)
    out = {}
    for name, col in zip(names, order):
        ys = {}
        for d in page.get_drawings():
            if d.get("color") and tuple(round(c, 3) for c in d["color"]) == col and d["rect"].x0 < 410:
                for it in d["items"]:
                    if it[0] == "l":
                        for pt in (it[1], it[2]):
                            ys[round(pt.x)] = pt.y
        xs = sorted(ys)
        out[name] = [round((y0 - ys[x]) / (y0 - y100) * 100, 1) + 0.0 for x in xs]
    return out


def v8():
    fig5 = read_fig5()
    src = "PDF 벡터 판독" if fig5 else "저장된 판독 값"
    fig5 = fig5 or FIG5_SAVED
    avg_check = [round(sum(fig5[t][i] for t in RR_TASKS) / 4, 2) for i in range(3)]
    fig4 = {"w/o pretrain": RR["w/o pretrain (그림 4)"], "w/ pretrain": RR["JOPAT (표 2, 4, 5)"], "labels_avg": [10.0, 57.5]}
    h16_equals_table2 = [fig5[t][0] for t in RR_TASKS] == RR["JOPAT (표 2, 4, 5)"]
    k = [round(sum(fig5[t][i] for t in RR_TASKS) / 10) for i in range(3)]
    return {"fig5_source": src, "fig5_H": [16, 64, 128], "fig5": fig5, "fig5_avg_recomputed": avg_check,
            "fig5_H16_equals_table2_jopat": h16_equals_table2, "fig5_successes_of_40": k,
            "fig5_H128_vs_H16_fisher": fisher(k[2], 40, k[0], 40), "fig4": fig4}


# ---------------------------------------------------------------- V9
def v9():
    t = {}
    t["5.3 joint-latent 19.0"] = round(96.4 - 77.4, 1)
    t["5.3 joint-track 70.2"] = round(96.4 - 26.2, 1)
    t["5.2 vs ACT 17.5"] = 57.5 - 40.0
    t["5.2 vs UWM 25.0"] = 57.5 - 32.5
    t["5.3 real 22.5"] = 57.5 - 35.0
    t["5.3 real 42.5"] = 57.5 - 15.0
    t["5.4 vis 57.5 vs 47.5"] = 57.5 - 47.5
    t["5.6 vs DP 34, UWM 32, pi0.5 13"] = [66 - 32, 66 - 34, 66 - 53]
    t["5.6 Mug +36, Moka +26, Book +50"] = [50 - 14, 48 - 22, 88 - 38]
    t["intro 97.8 = Table 1 avg"] = T1["JOPAT"][0][4]
    return t


# ---------------------------------------------------------------- V10
def v10():
    d, depth = 768, 12
    per_block_attn_mlp = 4 * d * d + 2 * 4 * d * d  # QKV+출력 4d^2, MLP 비 4 -> 8d^2
    per_block_adaln = d * 6 * d  # adaLN-Zero 가정: 조건 d -> 6d (논문에 없음)
    track_time_tokens_floor = (19 - 2) // 2 + 1  # 커널 2, 보폭 2, 채움 없음 가정
    track_tokens = {"floor_no_pad": track_time_tokens_floor * 5 * 5, "pad_to_20": 10 * 5 * 5}
    vis_tokens = {"patch1": 2 * 28 * 28, "patch2": 2 * 14 * 14, "patch4": 2 * 7 * 7}  # 패치 크기는 논문에 없음
    action_tokens = 19  # 한 단계 한 토큰 가정 (K = 19)
    seq = {f"vis_{pk}_track_{tk}": action_tokens + vv + tv + 8
           for pk, vv in vis_tokens.items() for tk, tv in track_tokens.items()}
    frac_action = {k: round(action_tokens / v, 4) for k, v in seq.items()}
    return {"dit_params_without_adaln_M": round(depth * per_block_attn_mlp / 1e6, 1),
            "dit_params_with_adaln_zero_M": round(depth * (per_block_attn_mlp + per_block_adaln) / 1e6, 1),
            "resnet18_backbone_M": 11.2,
            "track_grid": "2 x 19 x 25 x 25, patch (2, 5, 5)",
            "track_tokens": track_tokens, "visual_tokens_by_patch_assumption": vis_tokens,
            "sequence_length_by_assumption": seq, "action_token_fraction": frac_action,
            "note": "19 = Hp는 시간 보폭 2로 나누어지지 않음. 채움(padding)이나 마지막 프레임 처리 방식은 논문에 없음. "
                    "시각 잠재 패치 크기, 행동 토큰화, adaLN 구조도 논문에 없어 위 값은 가정에 따른 범위.",
            "eq_index_note": "식 Z의 z^p_{t:t+Hp-1}, 식 (6)의 V_{t+tau}, tau=0..Hp-1 은 t부터, 4.2절은 t+1:t+Hp 로 적음"}


# ---------------------------------------------------------------- V11
def v11():
    return {"real_40v40_base_0.35": mde_two_prop(0.35, 40), "real_40v40_base_0.475": mde_two_prop(0.475, 40),
            "real_10v10_base_0.4": mde_two_prop(0.4, 10),
            "libero_500v500_base_0.954": mde_two_prop(0.954, 500), "libero_2000v2000_base_0.974": mde_two_prop(0.974, 2000),
            "ood_250v250_base_0.53": mde_two_prop(0.53, 250)}


def main():
    res = {"paper": "arXiv:2605.23856 v1", "assumptions": {
        "LIBERO": "시행 수가 논문에 없음. 표준 프로토콜(과제당 50회, 스위트당 500회)을 기본으로, 1500회(3시드)를 민감도로 씀",
        "table3": "과제당 50회 기본, 100회 민감도",
        "table7": "과제당 50회 가정",
        "real_robot": "과제당 10회 (부록 A.2), 방법당 40회",
        "fig5": "그림 판독 값 (PDF 벡터 좌표)",
        "tests": "Fisher 정확 검정 양측, CMH는 연속성 보정 카이제곱, Holm은 표시한 묶음 안에서"},
        "seed": None, "trials": "해석적 계산, 난수 없음"}
    res["V1_table1_means_ranks"] = v1()
    res["V2_granularity"] = v2()
    res["V3_libero_tests"] = v3()
    res["V4_table3"] = v4()
    res["V5_real_robot"] = v5()
    res["V6_pretraining"] = v6()
    res["V7_ood"] = v7()
    res["V8_figures"] = v8()
    res["V9_text"] = v9()
    res["V10_tokens_params"] = v10()
    res["V11_power"] = v11()
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
