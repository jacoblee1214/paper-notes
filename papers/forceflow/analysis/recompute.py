"""ForceFlow (arXiv:2605.11048) 표·본문 수치 재계산 V1-V14.

실행: python3 analysis/recompute.py   (numpy, scipy. 수 초)
결과: analysis/recompute_results.json

- 성공률 칸은 시행 수로 성공 횟수를 되돌린다(표 1·2·5: 20회, 표 3·4·9: 10회, 표 7: 캡션 10회).
  표 5는 시행 수가 적혀 있지 않아 20회로 가정한다(값이 모두 5% 단위).
- 검정은 Fisher 정확 검정(양쪽), 과제를 층으로 둔 조건부 정확 검정, Holm 보정, Wilson 95% 구간.
  시행별 결과가 없으므로 모두 짝짓지 않은 검정이다.
- 그림 5의 평균과 표준편차는 그림 안에 글자로 적힌 값(PDF 글자 층)이다. V13은 이 값으로 분산비 F 검정과 Welch t 검정을 한다.
- V14는 공식 코드 설정의 연산량 산술(측정 전 추정)이다.
- 기존 분석의 기준선 값(ForceVLA 원 논문, FAVLA, ForceLDM)은 각 논문의 표·그림에 적힌 값을 옮긴 것이다.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"

TASKS = ["Stamp", "Plug", "Press", "Insert", "CleanWB", "CleanVase"]
SHORT = ["Stamp", "Plug", "Press", "Insert"]
N_MAIN = 20

# 표 1 성공률(%) 과 보고 평균
TABLE1 = {
    "pi0.5": ([0, 60, 30, 45, 10, 0], 24.17),
    "ACT": ([0, 30, 5, 0, 15, 0], 8.33),
    "DP": ([0, 40, 20, 50, 75, 0], 30.83),
    "ForceVLA": ([20, 70, 65, 15, 100, 0], 45.0),
    "FF_woForce": ([20, 75, 0, 40, 100, 30], 44.17),
    "ForceFlow": ([85, 90, 90, 60, 100, 65], 81.67),
}
# 표 2 힘 비용 J_force (N) 과 보고 평균
TABLE2 = {
    "pi0.5": ([31.99, 21.41, 17.39, 50.89, 11.93, 7.87], 23.58),
    "ACT": ([31.86, 25.54, 31.81, 38.71, 11.91, 30.45], 28.38),
    "DP": ([32.26, 15.79, 24.86, 23.85, 8.22, 23.56], 21.42),
    "ForceVLA": ([30.03, 9.59, 30.94, 37.82, 20.16, 11.29], 23.31),
    "FF_woForce": ([30.03, 13.36, 37.50, 34.75, 7.16, 13.24], 22.67),
    "ForceFlow": ([10.61, 3.58, 5.03, 21.79, 4.59, 3.76], 8.23),
}
# 그림 5 안에 적힌 평균 ± 표준편차 (Ours = ForceFlow, Base = ForceFlow w/o Force, 시행 20회)
FIG5 = {
    "Stamp": ((47.5, 7.3), (49.3, 47.4)),
    "Plug": ((39.0, 13.7), (51.1, 19.2)),
    "Press": ((38.0, 6.3), (30.9, 36.7)),
    "Insert": ((51.4, 12.5), (54.2, 30.8)),
    "CleanWB": ((17.4, 3.6), (20.0, 2.7)),
    "CleanVase": ((14.8, 3.0), (25.0, 8.0)),
}
# 표 3 (물리 OOD, 과제당 10회): Press, Clean WB, Clean Vase
TABLE3_TASKS = ["Press", "CleanWB", "CleanVase"]
TABLE3 = {"pi0.5": [0, 0, 0], "ACT": [0, 0, 0], "DP": [0, 0, 0], "ForceVLA": [40, 90, 0], "ForceFlow": [80, 100, 60]}
# 표 4 (공간 OOD, 10회): Press, Plug, Clean WB.  표 9 (V2F를 붙인 기준선, 10회)
TABLE4_TASKS = ["Press", "Plug", "CleanWB"]
TABLE4 = {"pi0.5": [0, 0, 0], "ACT": [0, 0, 0], "DP": [0, 0, 0], "ForceVLA": [0, 0, 0], "ForceFlow": [0, 0, 0],
          "ForceFlow+V2F": [40, 10, 50]}
TABLE9 = {"pi0.5+V2F": ([0, 0, 0], 0.0), "ACT+V2F": ([0, 0, 0], 0.0), "DP+V2F": ([0, 0, 0], 0.0),
          "ForceVLA+V2F": ([20, 0, 20], 13.33), "ForceFlow+V2F": ([40, 10, 50], 33.33)}
# 표 5 (Stamp 소거, 시행 수 미기재 -> 20회 가정)
TABLE5 = {"1-step history": (55, 15.50), "w/o force prediction": (80, 12.52),
          "w/o both": (40, 18.21), "Full": (85, 10.61)}
# 표 7 (접촉 단계 시각 가림, 캡션: 과제당 10회)
TABLE7 = {"Full": ([85, 90, 90, 60, 100, 65], 81.6), "w/o vis": ([80, 0, 15, 0, 90, 0], 30.8)}
# 표 10 (지연과 실행 걸음, 제어 30 Hz)
TABLE10 = {"ACT": (6.4, 100, 100, 3.340), "pi0.5": (81.3, 50, 25, 0.915), "DP": (109.9, 16, 8, 0.377),
           "ForceVLA": (84.1, 50, 25, 0.917), "ForceFlow": (83.3, 64, 32, 1.150)}
CONTROL_HZ = 30.0
# 데이터셋 카드(Hugging Face JokerESC/ForceFlow, 리비전 2327719, 2026-12-20 확인): 편 수, 총 걸음
DATASET = {"stamp": (100, 45867), "plug": (100, 50107), "press_button": (50, 23396), "insert": (50, 25032),
           "clean_whiteboard": (100, 56810), "clean_vase": (50, 85478), "peel": (50, 38564)}
PARQUET_ROWS = 325254
ZIP_BYTES = {"clean_vase": 5924856893, "clean_whiteboard": 3238583334, "insert": 1588899573, "peel": 3021283294,
             "plug": 3319911015, "press_button": 1665942247, "stamp": 2552839828}
PARQUET_BYTES = [8559028, 5345997, 2278961, 2268965, 4913806, 2061128, 4281754]

# 같은 이름 기준선 ForceVLA의 값 (각 논문의 표·그림에 적힌 값, 괄호는 시행 수)
FORCEVLA_ELSEWHERE = {
    "ForceVLA 원 논문 (arXiv:2505.22159 v3 그림 5, Flexiv Rizon)": {
        "USB 삽입": (25.0, 20), "플러그 삽입": (80.0, 20), "병 펌핑": (67.0, 20), "화이트보드 WB-1": (64.0, 10),
        "화이트보드 WB-2": (27.0, 10), "오이 깎기": (100.0, 15)},
    "FAVLA (arXiv:2602.23648 v3 그림 5, xArm 7)": {
        "USB 삽입": (72.0, 25), "기어 조립": (70.0, 30), "상자 뒤집기": (80.0, 20), "보드 지우기": (50.0, 20),
        "오이 깎기": (76.0, 25)},
    "ForceLDM (arXiv:2611.03294 v1 표 1, xArm 7)": {
        "USB 꽂기": (52.0, 25), "기어 조립": (66.7, 30), "상자 뒤집기": (65.0, 20), "보드 닦기": (65.0, 20),
        "VGA 꽂기": (5.0, 20)},
    "ForceFlow (이 논문 표 1, xArm 6)": {
        "Stamp": (20.0, 20), "Plug": (70.0, 20), "Press": (65.0, 20), "Insert(USB)": (15.0, 20),
        "Clean WB": (100.0, 20), "Clean Vase": (0.0, 20)},
}


def count_from_pct(p, n):
    k = int(round(p * n / 100))
    return k if abs(100 * k / n - p) <= 0.05 + 1e-9 else None


def wilson(k, n, z=1.959963984540054):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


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
    """층화 2x2 표의 조건부 정확 검정(공통 오즈비 1). strata = [(k1, n1, k2, n2), ...]."""
    dist = np.array([1.0])
    lo_total = s_obs = 0
    num = den = 0.0
    for k1, n1, k2, n2 in strata:
        t, N = k1 + k2, n1 + n2
        lo, hi = max(0, t - n2), min(n1, t)
        pmf = stats.hypergeom.pmf(np.arange(lo, hi + 1), N, t, n1)
        dist = np.convolve(dist, pmf)
        lo_total += lo
        s_obs += k1
        num += k1 * (n2 - k2) / N
        den += (n1 - k1) * k2 / N
    idx = s_obs - lo_total
    p_two = float(dist[dist <= dist[idx] * (1 + 1e-9)].sum())
    return {"p_one_sided": float(dist[idx:].sum()), "p_two_sided": min(1.0, p_two),
            "or_mh": (num / den) if den > 0 else "inf"}


def r(x, d=4):
    return round(float(x), d)


def sig(x, k=3):
    """p값처럼 작은 수는 유효숫자 k자리로 남긴다(0으로 반올림되지 않게)."""
    x = float(x)
    return 0.0 if x == 0 else float(f"{x:.{k}g}")


# ---------------------------------------------------------------- V1 표 1
def v1_table1():
    counts, rows = {}, {}
    for m, (vals, avg) in TABLE1.items():
        ks = [count_from_pct(v, N_MAIN) for v in vals]
        counts[m] = ks
        rows[m] = {"counts": dict(zip(TASKS, ks)), "all_on_20_grid": all(k is not None for k in ks),
                   "reported_avg": avg, "recomputed_avg": r(np.mean(vals), 3),
                   "pooled": f"{sum(ks)}/120", "pooled_wilson95": wilson(sum(ks), 120),
                   "wilson95": {t: wilson(k, N_MAIN) for t, k in zip(TASKS, ks)}}
    ff = counts["ForceFlow"]
    comps = {}
    for other in ["ForceVLA", "FF_woForce"]:
        ps = [fisher(a, N_MAIN, b, N_MAIN) for a, b in zip(ff, counts[other])]
        comps[other] = {"per_task": {t: {"k": f"{a}/20 vs {b}/20", "fisher_p": sig(p), "holm_p": sig(h)}
                                     for t, a, b, p, h in zip(TASKS, ff, counts[other], ps, holm(ps))},
                        "stratified": {k: (sig(v) if isinstance(v, float) else v)
                                       for k, v in stratified_exact([(a, 20, b, 20) for a, b in zip(ff, counts[other])]).items()},
                        "pooled_fisher_p": sig(fisher(sum(ff), 120, sum(counts[other]), 120))}
    # 과제마다 가장 높은 외부 기준선(pi0.5, ACT, DP, ForceVLA) 대비
    ext = ["pi0.5", "ACT", "DP", "ForceVLA"]
    best = {}
    ps = []
    for j, t in enumerate(TASKS):
        bm = max(ext, key=lambda m: counts[m][j])
        p = fisher(ff[j], 20, counts[bm][j], 20)
        ps.append(p)
        best[t] = {"best_external": bm, "k": f"{ff[j]}/20 vs {counts[bm][j]}/20", "fisher_p": sig(p)}
    for t, h in zip(TASKS, holm(ps)):
        best[t]["holm_p"] = sig(h)
    diff = TABLE1["ForceFlow"][1] - TABLE1["ForceVLA"][1]
    headline = {"pp_difference": r(diff, 2), "relative_gain_pct": r(100 * diff / TABLE1["ForceVLA"][1], 1),
                "reading": "초록·서론·결론의 '37%'는 표 1 평균의 %p 차이 36.67을 반올림한 값(상대 증가율은 81.5%)"}
    return {"rows": rows, "ForceFlow_vs": comps, "vs_best_external_per_task": best, "headline_37": headline}, counts


# ---------------------------------------------------------------- V2 표 2
def v2_table2():
    out = {"rows": {}}
    for m, (vals, avg) in TABLE2.items():
        out["rows"][m] = {"reported_avg": avg, "recomputed_avg": r(np.mean(vals), 3)}
    ff = TABLE2["ForceFlow"][0]
    ext = ["pi0.5", "ACT", "DP", "ForceVLA"]
    red = {}
    for j, t in enumerate(TASKS):
        fv = TABLE2["ForceVLA"][0][j]
        bm = min(ext, key=lambda m: TABLE2[m][0][j])
        bv = TABLE2[bm][0][j]
        red[t] = {"vs_ForceVLA_pct": r(100 * (1 - ff[j] / fv), 1), "best_external": bm,
                  "vs_best_external_pct": r(100 * (1 - ff[j] / bv), 1)}
    out["reduction"] = red
    out["claim_gt50_in_Stamp_Plug_Press"] = all(red[t]["vs_best_external_pct"] > 50 for t in ["Stamp", "Plug", "Press"])
    out["vision_dominant_avg_range"] = [min(TABLE2[m][1] for m in ["pi0.5", "ACT", "DP"]),
                                        max(TABLE2[m][1] for m in ["pi0.5", "ACT", "DP"])]
    dup = [(t, TABLE2["ForceVLA"][0][j]) for j, t in enumerate(TASKS) if TABLE2["ForceVLA"][0][j] == TABLE2["FF_woForce"][0][j]]
    out["same_value_ForceVLA_and_woForce"] = dup
    out["abstract_cost_reading"] = ("서론 2쪽은 'significantly lower contact force cost'라고 적는다. 초록의 'cost'는 표 2의 "
                                    "J_force(시행 20회의 힘 통계와 전문가 기준값의 평균 절대 차)로 읽힌다.")
    return out


# ---------------------------------------------------------------- V3 그림 5 와 표 2
def mae_feasible_c(mu, sd, mae, n=20, lb=0.0, ddof=1, grid=None):
    """값 x_i >= lb 가 n개이고 평균 mu, 표준편차 sd, 상수 기준값 c에 대한 평균 절대 차 mae 를 동시에 만족하는 c 의 집합.
    positive 편차 합 P, negative 편차 합 N 이 mu, mae, c 로 정해진다.
    분산의 최솟값은 mae^2 - d^2 (모든 |편차| = mae), 최댓값은 P 를 한 점에, N 을 (c - lb) 이하 조각에 몰 때다."""
    grid = np.arange(0.0, 130.0, 0.01) if grid is None else grid
    var_t = sd * sd * ((n - 1) / n if ddof == 1 else 1.0)
    ok = np.zeros_like(grid, dtype=bool)
    for i, c in enumerate(grid):
        d = mu - c
        if abs(d) > mae + 1e-12:
            continue
        P, Nn = n * (mae + d) / 2, n * (mae - d) / 2
        L = c - lb
        if Nn > 1e-12 and L <= 0:
            continue
        if Nn > 1e-12:
            full = math.floor(Nn / L + 1e-12)
            rem = Nn - full * L
            nsq = full * L * L + rem * rem
            pieces = full + (1 if rem > 1e-12 else 0)
        else:
            nsq, pieces = 0.0, 0
        if pieces + (1 if P > 1e-12 else 0) > n:
            continue
        vmax = (P * P + nsq) / n - d * d
        vmin = mae * mae - d * d
        ok[i] = (vmin - 1e-9 <= var_t <= vmax + 1e-9)
    return grid, ok


def intervals(grid, ok):
    out, start = [], None
    for c, f in zip(grid, ok):
        if f and start is None:
            start = c
        if not f and start is not None:
            out.append([round(start, 2), round(prev, 2)])
            start = None
        prev = c
    if start is not None:
        out.append([round(start, 2), round(prev, 2)])
    return out


def v3_fig5_vs_table2():
    res = {}
    for j, t in enumerate(TASKS):
        (mo, so), (mb, sb) = FIG5[t]
        mae_o, mae_b = TABLE2["ForceFlow"][0][j], TABLE2["FF_woForce"][0][j]
        lb = 0.0 if t in SHORT else 5.0
        best = None
        for ddof in (1, 0):
            # 반올림 폭(평균·표준편차 +-0.05, MAE +-0.005)을 양 끝까지 넓혀 가장 너그럽게 본다
            okO = okB = None
            for dm in (-0.05, 0, 0.05):
                for ds in (-0.05, 0, 0.05):
                    for dmae in (-0.005, 0, 0.005):
                        g, a = mae_feasible_c(mo + dm, so + ds, mae_o + dmae, lb=lb, ddof=ddof)
                        okO = a if okO is None else (okO | a)
                        g, b = mae_feasible_c(mb + dm, sb + ds, mae_b + dmae, lb=lb, ddof=ddof)
                        okB = b if okB is None else (okB | b)
            both = okO & okB
            entry = {"ours_c": intervals(g, okO), "base_c": intervals(g, okB), "common_c": intervals(g, both)}
            res.setdefault(t, {})[f"ddof{ddof}"] = entry
        res[t]["lower_bound_of_statistic_N"] = lb
        res[t]["inputs"] = {"ours_mean_sd": FIG5[t][0], "base_mean_sd": FIG5[t][1], "mae_ours": mae_o, "mae_base": mae_b}
    infeasible = [t for t in TASKS if not res[t]["ddof1"]["common_c"] and not res[t]["ddof0"]["common_c"]]
    return {"per_task": res, "tasks_without_common_constant_reference": infeasible,
            "note": "식 (2)는 기준값 F_expert에 시행 번호가 없다. 과제마다 상수 하나라고 읽고, 그림 5와 표 2가 같은 20회에서 나왔다고 가정했다."}


# ---------------------------------------------------------------- V4 표 3·4·9 (10회)
def v4_ood():
    n = 10
    t3 = {}
    ff = [count_from_pct(v, n) for v in TABLE3["ForceFlow"]]
    fv = [count_from_pct(v, n) for v in TABLE3["ForceVLA"]]
    ps = [fisher(a, n, b, n) for a, b in zip(ff, fv)]
    t3["ForceFlow_vs_ForceVLA"] = {t: {"k": f"{a}/10 vs {b}/10", "fisher_p": sig(p), "holm_p": sig(h)}
                                   for t, a, b, p, h in zip(TABLE3_TASKS, ff, fv, ps, holm(ps))}
    t3["stratified"] = {k: (sig(v) if isinstance(v, float) else v)
                        for k, v in stratified_exact([(a, n, b, n) for a, b in zip(ff, fv)]).items()}
    t3["all_on_10_grid"] = all(count_from_pct(v, n) is not None for m in TABLE3 for v in TABLE3[m])
    t9 = {}
    a = [count_from_pct(v, n) for v in TABLE9["ForceFlow+V2F"][0]]
    b = [count_from_pct(v, n) for v in TABLE9["ForceVLA+V2F"][0]]
    ps = [fisher(x, n, y, n) for x, y in zip(a, b)]
    t9["ForceFlowV2F_vs_ForceVLAV2F"] = {t: {"k": f"{x}/10 vs {y}/10", "fisher_p": sig(p), "holm_p": sig(h)}
                                         for t, x, y, p, h in zip(TABLE4_TASKS, a, b, ps, holm(ps))}
    t9["stratified"] = {k: (sig(v) if isinstance(v, float) else v)
                        for k, v in stratified_exact([(x, n, y, n) for x, y in zip(a, b)]).items()}
    t9["avg_check"] = {m: {"reported": avg, "recomputed": r(np.mean(v), 2)} for m, (v, avg) in TABLE9.items()}
    v2f_effect = {t: {"k": f"{x}/10 vs 0/10", "fisher_p": sig(fisher(x, n, 0, n))} for t, x in zip(TABLE4_TASKS, a)}
    # V2F 성공을 '포인팅 성공 x 접촉 성공'으로 나눌 때 가능한 범위. 논문에 포인팅 정확도가 없어 식별되지 않는다.
    id_rates = {"Press": 0.90, "Plug": 0.90, "CleanWB": 1.00}
    id_rates_fvla = {"Press": 0.65, "Plug": 0.70, "CleanWB": 1.00}
    split = {}
    for t, x, y in zip(TABLE4_TASKS, a, b):
        split[t] = {"V2F_SR_ForceFlow": x / n, "V2F_SR_ForceVLA": y / n,
                    "pointing_success_if_contact_equals_ID_ForceFlow": r((x / n) / id_rates[t], 3),
                    "pointing_success_if_contact_equals_ID_ForceVLA": r((y / n) / id_rates_fvla[t], 3),
                    "contact_success_if_pointing_perfect_ForceFlow": x / n}
    return {"table3": t3, "table9": t9, "table4_V2F_vs_without": v2f_effect, "v2f_split_bounds": split,
            "table3_n_note": "4.4절: 과제당 10회. 표 4는 시행 수를 적지 않았으나 표 9(10회)와 ForceFlow + V2F 값이 같다."}


# ---------------------------------------------------------------- V5 표 5 (Stamp 소거, 20회 가정)
def v5_ablation():
    n = 20
    full = count_from_pct(TABLE5["Full"][0], n)
    out, ps, names = {}, [], []
    for m, (sr, cost) in TABLE5.items():
        k = count_from_pct(sr, n)
        out[m] = {"k": f"{k}/20", "wilson95": wilson(k, n), "cost_N": cost}
        if m != "Full":
            ps.append(fisher(full, n, k, n))
            names.append(m)
    for m, p, h in zip(names, ps, holm(ps)):
        out[m]["fisher_vs_full"] = sig(p)
        out[m]["holm_vs_full"] = sig(h)
    out["full_matches_table1_and_2"] = (TABLE5["Full"][0] == TABLE1["ForceFlow"][0][0] and
                                        TABLE5["Full"][1] == TABLE2["ForceFlow"][0][0])
    out["note"] = "4.5절은 '과제 모음 전체'에서 세 변형을 평가했다고 적지만 표 5는 Stamp 하나다. 시행 수는 표에 없어 20회로 가정."
    return out


# ---------------------------------------------------------------- V6 표 7 (캡션 10회)
def v6_table7():
    out = {}
    for m, (vals, avg) in TABLE7.items():
        out[m] = {"cells_not_on_10_grid": [t for t, v in zip(TASKS, vals) if count_from_pct(v, 10) is None],
                  "cells_on_20_grid": all(count_from_pct(v, 20) is not None for v in vals),
                  "reported_avg": avg, "recomputed_avg": r(np.mean(vals), 3)}
    out["full_row_equals_table1"] = TABLE7["Full"][0] == TABLE1["ForceFlow"][0]
    ff = [count_from_pct(v, 20) for v in TABLE7["Full"][0]]
    wv = [count_from_pct(v, 20) for v in TABLE7["w/o vis"][0]]
    out["if_20_trials_stratified_full_vs_wovis"] = {k: (sig(v) if isinstance(v, float) else v)
                                                    for k, v in stratified_exact([(a, 20, b, 20) for a, b in zip(ff, wv)]).items()}
    return out


# ---------------------------------------------------------------- V7 표 10 (지연, 재계획 주기)
def v7_latency():
    out = {}
    for m, (lat_ms, H, ex, cyc) in TABLE10.items():
        calc = ex / CONTROL_HZ + lat_ms / 1000
        out[m] = {"reported_cycle_s": cyc, "executed_over_30Hz_plus_latency_s": r(calc, 4),
                  "match_3dp": abs(calc - cyc) < 0.0015, "force_rereads_per_s": r(1 / calc, 3)}
    out["ForceFlow_windows"] = {"force_history_s": r(10 / CONTROL_HZ, 4), "open_loop_execution_s": r(32 / CONTROL_HZ, 4),
                                "predicted_force_horizon_s": r(64 / CONTROL_HZ, 4),
                                "max_delay_contact_to_reaction_s": r(32 / CONTROL_HZ + 0.0833, 4)}
    return out


# ---------------------------------------------------------------- V8 데이터셋 카드 산술
def v8_dataset():
    out = {"per_task": {}}
    tot_ep = tot_steps = 0
    for t, (ep, st) in DATASET.items():
        out["per_task"][t] = {"episodes": ep, "steps": st, "mean_len_steps": r(st / ep, 1),
                              "mean_len_s_at_30Hz": r(st / ep / CONTROL_HZ, 1),
                              "epochs_at_100k_x_64": r(100000 * 64 / st, 1),
                              "epochs_at_100k_x_128_config": r(100000 * 128 / st, 1)}
        tot_ep += ep
        tot_steps += st
    out["total_episodes"] = tot_ep
    out["total_steps"] = tot_steps
    out["parquet_rows"] = PARQUET_ROWS
    out["steps_equal_parquet_rows"] = tot_steps == PARQUET_ROWS
    out["zip_total_GB"] = r(sum(ZIP_BYTES.values()) / 1e9, 2)
    out["parquet_total_MB"] = r(sum(PARQUET_BYTES) / 1e6, 1)
    out["paper_50_100_demos_per_task"] = all(50 <= ep <= 100 for ep, _ in DATASET.values())
    return out


# ---------------------------------------------------------------- V9 공식 코드 설정의 파라미터 수 (직접 센 값)
def linear(i, o, bias=True):
    return i * o + (o if bias else 0)


def mha(d):
    return 3 * d * d + 3 * d + d * d + d


def resnet18_gn_spatialsoftmax(emb=256):
    def gn(c):
        return 2 * c

    def block(ci, co, down):
        p = ci * co * 9 + gn(co) + co * co * 9 + gn(co)
        if down:
            p += ci * co + gn(co)
        return p
    p = 3 * 64 * 49 + gn(64)
    for ci, co, down in [(64, 64, 0), (64, 64, 0), (64, 128, 1), (128, 128, 0), (128, 256, 1), (256, 256, 0),
                         (256, 512, 1), (512, 512, 0)]:
        p += block(ci, co, down)
    p += 1  # spatial softmax 온도
    p += linear(512 * 2, emb) + linear(emb, emb)
    return p


def dit1d(x_dim=13, seq=64, vec=256, seqc=512, d=384, depth=12, n_coeff=9):
    p = linear(x_dim, d) + linear(vec, d) + linear(d, d) + linear(vec, d) + 2 * d + linear(seqc, d) + 2 * d
    p += seq * d  # 학습되는 위치 임베딩
    blk = 2 * mha(d) + linear(d, 4 * d) + linear(4 * d, d) + linear(d, n_coeff * d)
    p += depth * blk
    p += linear(d, d) + linear(d, x_dim) + linear(d, 2 * d)  # 마지막 층 (MLP 머리 + adaLN)
    return p, blk


def v9_params():
    dit, blk = dit1d()
    res = resnet18_gn_spatialsoftmax()
    low = linear(7, 64) + linear(64, 64)
    frc = linear(60, 128) + linear(128, 128)
    total = dit + 2 * res + low + frc
    return {"DiT1d": dit, "DiT_block": blk, "ResNet18_GN_spatialsoftmax_each": res, "lowdim_mlp": low, "force_mlp": frc,
            "trainable_total": total, "trainable_total_M": r(total / 1e6, 2),
            "with_ema_copy_total_M": r(2 * total / 1e6, 2),
            "force_path_share_of_vec_condition": "힘 128차원 + 자세·그리퍼 128차원 = 256차원(c_vec)",
            "note": "train.py의 DiT1d·조건 인코더 설정에서 층 모양을 옮겨 직접 센 값(코드를 실행하거나 import하지 않음). "
                    "EMA 사본은 학습되지 않는 같은 크기의 사본이다."}


# ---------------------------------------------------------------- V10 판 비교 (v1 대 v2 숫자 토큰)
def v10_versions():
    p1, p2 = ROOT / "paper" / "paper_v1.txt", ROOT / "paper" / "paper.txt"
    if not p1.exists() or not p2.exists():
        return {"skipped": "paper_v1.txt 또는 paper.txt 가 없음 (README의 curl과 pdftotext로 다시 만듦)"}
    num = re.compile(r"\d+(?:\.\d+)?")
    a = Counter(num.findall(p1.read_text(encoding="utf-8")))
    b = Counter(num.findall(p2.read_text(encoding="utf-8")))
    only1 = {k: v for k, v in (a - b).items()}
    only2 = {k: v for k, v in (b - a).items()}
    return {"numbers_only_in_v1": only1, "numbers_only_in_v2": only2,
            "reading": "차이는 arXiv 판 도장(번호·날짜)과 v2에 더한 참고문헌 한 편(Ma et al., 2025)의 숫자뿐이다. 표 1-10의 값은 두 판이 같다."}


# ---------------------------------------------------------------- V11 본문 서술과 표
def v11_text_checks(counts):
    out = {}
    out["vision_centric_Stamp_Press_range_pct"] = [min(TABLE1[m][0][j] for m in ["pi0.5", "ACT", "DP"] for j in (0, 2)),
                                                    max(TABLE1[m][0][j] for m in ["pi0.5", "ACT", "DP"] for j in (0, 2))]
    j = TASKS.index("Insert")
    out["Insert_baselines"] = {m: TABLE1[m][0][j] for m in ["pi0.5", "ACT", "DP", "ForceVLA"]}
    out["Insert_ForceFlow_vs_DP"] = {"k": f"{counts['ForceFlow'][j]}/20 vs {counts['DP'][j]}/20",
                                     "fisher_p": sig(fisher(counts["ForceFlow"][j], 20, counts["DP"][j], 20))}
    out["Insert_ForceFlow_vs_pi05"] = {"k": f"{counts['ForceFlow'][j]}/20 vs {counts['pi0.5'][j]}/20",
                                       "fisher_p": sig(fisher(counts["ForceFlow"][j], 20, counts["pi0.5"][j], 20))}
    out["paper_stack"] = {"4.2_and_D.1": "1-50장", "A.1": "1장에서 약 5 cm",
                          "50_sheets_mm_at_0.1mm_each": 5.0, "5cm_in_sheets_at_0.1mm_each": 500}
    out["CleanWB_force"] = {"D.3_text_N": 5, "fig5_ours_avg_effective_N": FIG5["CleanWB"][0][0],
                            "contact_threshold_N": 5}
    out["woForce_minus_ForceVLA_avg_pp"] = r(TABLE1["FF_woForce"][1] - TABLE1["ForceVLA"][1], 2)
    out["ForceFlow_minus_woForce_avg_pp"] = r(TABLE1["ForceFlow"][1] - TABLE1["FF_woForce"][1], 2)
    return out


# ---------------------------------------------------------------- V12 필요한 시행 수 (검정력 0.8, 양쪽 0.05)
def v12_power():
    def n_needed(p1, p2, alpha=0.05, power=0.8):
        za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
        pb = (p1 + p2) / 2
        num = (za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        return math.ceil(num / (p1 - p2) ** 2)
    return {"0.90_vs_0.70": n_needed(0.9, 0.7), "0.90_vs_0.65": n_needed(0.9, 0.65), "0.60_vs_0.50": n_needed(0.6, 0.5),
            "0.40_vs_0.20": n_needed(0.4, 0.2), "0.50_vs_0.20": n_needed(0.5, 0.2),
            "note": "정규 근사, 군당 시행 수"}


# ---------------------------------------------------------------- V13 그림 5 (글자 층 값): 분산비와 평균 차
def v13_fig5_tests(n=20):
    """그림 5 안에 글자로 적힌 평균 +- 표준편차(캡션: 표준편차, 과제당 20회)로 ForceFlow와 w/o Force를 견준다.
    시행별 값이 없으므로 정규 분포를 가정한 분산비 F 검정(양쪽)과 Welch t 검정이다."""
    out, pf, pw = {}, [], []
    for t in TASKS:
        (mo, so), (mb, sb) = FIG5[t]
        F = (sb / so) ** 2
        cdf = stats.f.cdf(F, n - 1, n - 1)
        p_f = float(min(1.0, 2 * min(cdf, 1 - cdf)))
        tt = stats.ttest_ind_from_stats(mo, so, n, mb, sb, n, equal_var=False)
        out[t] = {"ours_mean_sd": [mo, so], "base_mean_sd": [mb, sb],
                  "cv_ours_pct": r(100 * so / mo, 1), "cv_base_pct": r(100 * sb / mb, 1),
                  "var_ratio_base_over_ours": r(F, 3), "F_test_p": sig(p_f),
                  "mean_diff_ours_minus_base_N": r(mo - mb, 2), "welch_t": r(tt.statistic, 3), "welch_p": sig(tt.pvalue)}
        pf.append(p_f)
        pw.append(float(tt.pvalue))
    for t, hf, hw in zip(TASKS, holm(pf), holm(pw)):
        out[t]["F_test_holm"] = sig(hf)
        out[t]["welch_holm"] = sig(hw)
    out["base_less_variable_tasks"] = [t for t in TASKS if FIG5[t][1][1] < FIG5[t][0][1]]
    out["note"] = "Base = ForceFlow (w/o Force). 4.3절 본문: 20회 시행의 최대 접촉력(짧은 접촉) 또는 평균 유효 힘(연속 접촉)."
    return out


# ---------------------------------------------------------------- V14 학습·추론 연산량 산술 (측정 전 추정)
def v14_compute():
    """공식 설정(224 x 224 영상 2시점 x 관측 2프레임, DiT1d d=384·깊이 12·토큰 64, 오일러 20걸음)의 곱셈-덧셈 수를 층 모양으로 센다.
    학습 한 표본은 순전파의 3배, FLOPs = 2 x 곱셈-덧셈으로 둔다. GPU 시간은 RTX 4090 bf16 밀집 약 165 TFLOPS의 30-40%를 가정한다."""
    def conv(cin, cout, k, hout):
        return cin * cout * k * k * hout * hout
    res = conv(3, 64, 7, 112)
    for cin, cout, h, down in [(64, 64, 56, 0), (64, 64, 56, 0), (64, 128, 28, 1), (128, 128, 28, 0),
                               (128, 256, 14, 1), (256, 256, 14, 0), (256, 512, 7, 1), (512, 512, 7, 0)]:
        res += conv(cin, cout, 3, h) + conv(cout, cout, 3, h) + (conv(cin, cout, 1, h) if down else 0)
    res += 1024 * 256 + 256 * 256  # spatial softmax 뒤 MLP
    d, T, depth, To = 384, 64, 12, 2
    blk = T * 14 * d * d + 2 * To * d * d + 2 * T * T * d + 2 * T * To * d + 9 * d * d
    dit = depth * blk + T * 13 * d + T * (d * d + d * 13) + 2 * d * d + (256 * d + d * d) + 256 * d + To * 512 * d
    images = 2 * To
    enc = images * res + To * (7 * 64 + 64 * 64) + (60 * 128 + 128 * 128)
    train_flops = 2 * 3 * (enc + dit)
    infer_flops = 2 * (enc + 20 * dit)
    out = {"resnet18_macs_224": res, "dit1d_macs_per_forward": dit, "encoder_macs_per_sample": enc,
           "train_flops_per_sample": train_flops, "infer_flops_per_chunk": infer_flops,
           "infer_effective_TFLOPS_at_83ms": r(infer_flops / 0.0833 / 1e12, 3)}
    for bs in (64, 128):
        tot = train_flops * bs * 100_000
        out[f"train_total_flops_batch{bs}"] = float(f"{tot:.3g}")
        out[f"rtx4090_hours_batch{bs}_util30_40"] = [r(tot / (165e12 * u) / 3600, 2) for u in (0.30, 0.40)]
        out[f"cpu_hours_batch{bs}_at_1TFLOPS"] = r(tot / 1e12 / 3600, 1)
    out["paper_hours_per_task"] = "8-10 (A.2, 4x RTX 4090 노드)"
    out["note"] = "측정 전 산술 추정. 데이터 적재(JPEG 해제)와 활용률에 따라 크게 달라진다. CPU 1 TFLOPS는 가정값이다."
    return out


def main():
    v1, counts = v1_table1()
    res = {
        "V1_table1": v1,
        "V2_table2": v2_table2(),
        "V3_fig5_vs_table2": v3_fig5_vs_table2(),
        "V4_ood_tables_3_4_9": v4_ood(),
        "V5_table5_ablation": v5_ablation(),
        "V6_table7_vision_mask": v6_table7(),
        "V7_table10_latency": v7_latency(),
        "V8_dataset_card": v8_dataset(),
        "V9_param_count_from_code": v9_params(),
        "V10_v1_vs_v2_numbers": v10_versions(),
        "V11_text_vs_tables": v11_text_checks(counts),
        "V12_trials_needed": v12_power(),
        "V13_fig5_variance_and_mean": v13_fig5_tests(),
        "V14_compute_arithmetic": v14_compute(),
        "baseline_ForceVLA_across_papers": {k: {t: {"pct": p, "n": n} for t, (p, n) in v.items()}
                                            for k, v in FORCEVLA_ELSEWHERE.items()},
        "meta": {"tests": "Fisher 정확(양쪽), 층화 조건부 정확, Holm, Wilson 95%", "seed": "없음(결정적 계산)"},
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    print("37 headline:", v1["headline_37"])
    print("V3 infeasible:", res["V3_fig5_vs_table2"]["tasks_without_common_constant_reference"])
    print("params M:", res["V9_param_count_from_code"]["trainable_total_M"])


if __name__ == "__main__":
    main()
