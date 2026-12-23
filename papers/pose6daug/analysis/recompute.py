"""Pose6DAug (arXiv:2606.20118 v3) 표·본문 수치 재계산과 검정.

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 1초 안)

V1  표 1 Avg가 ID·OOD의 어떤 가중 평균인지 (반올림 구간)
V2  초록 "16.5% 상대 향상"의 출처와 절대 %p
V3  표 5 Avg 가중치와 정수 격자(200회·600회)
V4  표 1(실패 에피소드)과 표 5(전체 에피소드)를 합친 분해: 기존 성공 에피소드 유지율
V5  표 1 회전율(turnover)과 성공률의 관계, 메시 수 격자
V6  표 2 정수 복원, Wilson, Fisher, Holm, 반올림 검사
V7  표 4 절제 정수 복원과 검정 (섭동 없는 조건끼리의 비교)
V8  표 3 실로봇 Wilson, Fisher, 비율의 구간
V9  표 1 차이의 유의성 (에피소드 수 가정)
V10 표 5 차이의 유의성 (200회·600회 가정)
V11 MimicGen 유효 에피소드 수 (v1 33 → v3 44)와 생성률
V12 증강 생성 시간
V13 부록 A.4 실패 경계 수치
V14 클래스 회복 지표의 쌍체 비교와 우연 회복 확률
V15 검정력 (정규 근사)
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def interval(x, half=0.05):
    return (x - half, x + half)


def weight_interval(idv, oodv, avg):
    """avg = w*id + (1-w)*ood 를 만족하는 w의 범위 (세 값 모두 ±0.05 반올림)."""
    ws = []
    for a, b, c in product(np.linspace(*interval(idv), 41), np.linspace(*interval(oodv), 41),
                           np.linspace(*interval(avg), 41)):
        if abs(a - b) < 1e-9:
            continue
        w = (c - b) / (a - b)
        if 0 <= w <= 1:
            ws.append(w)
    return [round(min(ws), 3), round(max(ws), 3)] if ws else None


def rounds_to(k, n, val, dec=1):
    x = 100 * k / n
    return abs(x - val) <= 0.05 + 1e-9


res = {"paper": "arXiv:2606.20118 v3 (2026-11-18)", "assumptions": [], "checks": {}}
A = res["assumptions"]

# ---------------------------------------------------------------- 표 값 (v1·v2·v3 같음)
T1 = {  # 실패 에피소드: 성공률 ID, OOD, Avg / 회전율 ID, OOD, Avg (3 시드 평균)
    "Base": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "MimicGen": (14.7, 17.3, 15.8, 16.4, 18.1, 17.2),
    "VACE": (12.8, 21.2, 16.4, 14.9, 22.4, 18.2),
    "Pose6DAug": (21.2, 24.7, 22.8, 24.6, 24.2, 24.5),
}
T5 = {  # 전체 에피소드 성공률 ID, OOD, Avg (부록 A.1)
    "Base": (52.2, 36.9, 47.2),
    "MimicGen": (52.2, 33.3, 46.0),
    "VACE": (51.2, 40.4, 47.7),
    "Pose6DAug": (52.7, 42.9, 49.5),
}
T2 = {"Base": 15, "MimicGen": 9, "VACE": 24, "Pose6DAug": 34}  # /160
T2_reported = {"Base": 9.4, "MimicGen": 5.7, "VACE": 15.0, "Pose6DAug": 21.2}
T2_recovery = {  # 객체: (MimicGen, VACE, Pose6DAug)
    "Donut5": (0, 1, 1), "Jar023": (1, 1, 1), "MeasuringCup009": (0, 0, 1), "SoapDispenser010": (0, 0, 1),
    "Steak8": (0, 1, 1), "SyrupBottle005": (1, 0, 0), "Teapot6": (0, 1, 1), "Teapot7": (0, 1, 1),
}
T3 = {"Base": 10.0, "VACE": 8.3, "Pose6DAug": 25.0}  # /120
T4 = {"Base": 9.4, "Object swap only": 13.8, "Geometric aug. only": 15.6, "Pose6DAug": 21.2}  # /160

# ---------------------------------------------------------------- V1
v1 = {}
for m, (si, so, sa, ti, to, ta) in T1.items():
    if m == "Base":
        continue
    v1[m] = {"success_avg_w_ID": weight_interval(si, so, sa), "turnover_avg_w_ID": weight_interval(ti, to, ta),
             "simple_mean_success": round((si + so) / 2, 2), "simple_mean_turnover": round((ti + to) / 2, 2)}
ws = [v1[m]["success_avg_w_ID"] for m in v1]
common = [max(w[0] for w in ws), min(w[1] for w in ws)]
v1["common_success_w"] = common if common[0] <= common[1] else None
wt = [v1[m]["turnover_avg_w_ID"] for m in ("MimicGen", "VACE", "Pose6DAug")]
ct = [max(w[0] for w in wt), min(w[1] for w in wt)]
v1["common_turnover_w"] = ct if ct[0] <= ct[1] else None
res["checks"]["V1_table1_avg_weights"] = v1

# ---------------------------------------------------------------- V2
rel = {}
for name, a, b in [("T1 OOD success Pose6DAug vs VACE", 24.7, 21.2), ("T1 Avg success Pose6DAug vs VACE", 22.8, 16.4),
                   ("T1 ID success Pose6DAug vs MimicGen", 21.2, 14.7), ("T1 Avg turnover Pose6DAug vs VACE", 24.5, 18.2),
                   ("T5 OOD Pose6DAug vs VACE", 42.9, 40.4), ("T5 Avg Pose6DAug vs VACE", 49.5, 47.7),
                   ("T2 Pose6DAug vs VACE", 34 / 1.6, 24 / 1.6)]:
    lo = (a - 0.05 - (b + 0.05)) / (b + 0.05)
    hi = (a + 0.05 - (b - 0.05)) / (b - 0.05)
    rel[name] = {"abs_pp": round(a - b, 2), "rel_pct": round(100 * (a - b) / b, 2),
                 "rel_pct_rounding_range": [round(100 * lo, 2), round(100 * hi, 2)]}
res["checks"]["V2_relative_gains"] = rel

# ---------------------------------------------------------------- V3
v3 = {m: weight_interval(*vals) for m, vals in T5.items()}
c3 = [max(w[0] for w in v3.values()), min(w[1] for w in v3.values())]
v3["common_w_ID"] = c3
grid = {}
for total in (200, 600):
    ok_n = []
    for n_id in range(1, total):
        n_ood = total - n_id
        fine = True
        for m, (i, o, a) in T5.items():
            ki = [k for k in range(n_id + 1) if rounds_to(k, n_id, i)]
            ko = [k for k in range(n_ood + 1) if rounds_to(k, n_ood, o)]
            if not any(rounds_to(x + y, total, a) for x in ki for y in ko):
                fine = False
                break
        if fine:
            ok_n.append(n_id)
    grid[str(total)] = ok_n
v3["integer_grid_n_ID_feasible"] = grid
v3["avg_as_k_over_200"] = {m: [k for k in range(201) if rounds_to(k, 200, vals[2])] for m, vals in T5.items()}
res["checks"]["V3_table5_weights_grid"] = v3
A.append("V3: 표 5의 '구성당 200회'가 시드 하나의 200회인지, 3 시드 합 600회인지 본문에 없어 둘 다 격자로 확인했습니다.")

# ---------------------------------------------------------------- V4 분해
# 가정: 표 1의 실패 에피소드는 표 5의 같은 롤아웃 집합에서 기본 정책이 실패한 에피소드이고,
# 기본 정책의 표 5 성공률이 그 집합의 성공 비율이다.
A.append("V4: 표 1 '실패 에피소드'가 표 5와 같은 평가 롤아웃에서 기본 정책이 실패한 에피소드라고 가정했습니다"
         "(부록 A.1의 '이전에 성공한 것과 실패한 것을 모두 포함한 같은 200회' 서술에 근거).")
v4 = {}
wID = 402 / 600  # V3 격자에서 600회일 때 유일하게 맞는 ID 402·OOD 198 (시드당 134·66)
for m in ("MimicGen", "VACE", "Pose6DAug"):
    out = {}
    for part, bi, fi, ai in (("ID", 0, 0, 0), ("OOD", 1, 1, 1), ("Avg", 2, 2, 2)):
        b = T5["Base"][bi] / 100
        f = T1[m][fi] / 100
        a = T5[m][ai] / 100
        retain = (a - (1 - b) * f) / b
        # 반올림 구간 끝값
        vals = []
        for bb, ff, aa in product(interval(b * 100), interval(f * 100), interval(a * 100)):
            vals.append((aa / 100 - (1 - bb / 100) * ff / 100) / (bb / 100))
        out[part] = {"base_success": round(100 * b, 1), "recover_on_base_fail": round(100 * f, 1),
                     "overall": round(100 * a, 1), "implied_retain_on_base_success": round(100 * retain, 1),
                     "retain_range": [round(100 * min(vals), 1), round(100 * max(vals), 1)],
                     "lost_share_of_base_successes": round(100 * (1 - retain), 1),
                     "net_change_pp": round(100 * (a - b), 1)}
    v4[m] = out
# 방법 간 차: 기본 성공 에피소드에서의 차이
for x, y in (("Pose6DAug", "VACE"), ("Pose6DAug", "MimicGen")):
    v4[f"{x}_minus_{y}_on_base_success_pp"] = round(v4[x]["Avg"]["implied_retain_on_base_success"]
                                                    - v4[y]["Avg"]["implied_retain_on_base_success"], 1)
    v4[f"{x}_minus_{y}_on_base_fail_pp"] = round(T1[x][2] - T1[y][2], 1)
    v4[f"{x}_minus_{y}_overall_pp"] = round(T5[x][2] - T5[y][2], 1)
# 표 1 Avg 가중치가 표 5에서 나오는 실패 집합 ID 비율과 맞는지
fid = c3[0], c3[1]
fail_share = []
for w in np.linspace(c3[0], c3[1], 11):
    for bi in interval(52.2):
        for bo in interval(36.9):
            fi = w * (1 - bi / 100)
            fo = (1 - w) * (1 - bo / 100)
            fail_share.append(fi / (fi + fo))
v4["fail_set_ID_share_implied_by_T5"] = [round(min(fail_share), 3), round(max(fail_share), 3)]
v4["fail_set_ID_share_implied_by_T1_avg"] = v1["common_success_w"]
# null(재평가만, 정책 변화 없음): 유지율 r이면 실패 집합 성공률 = m(1-r)/(1-m)
m0 = T5["Base"][2] / 100
v4["null_fail_set_success_at_retain"] = {f"{r:.2f}": round(100 * m0 * (1 - r) / (1 - m0), 1)
                                          for r in (0.70, 0.75, 0.794, 0.80, 0.827, 0.85, 0.90, 0.95)}
res["checks"]["V4_decomposition"] = v4

# ---------------------------------------------------------------- V5 회전율
v5 = {"note": "회전율 = 기본 정책이 한 번도 성공하지 못한 메시 중 한 번 이상 성공한 비율. 3 시드 평균이면 값은 K/(3n) 꼴."}
cols = {"ID": [T1[m][3] for m in ("MimicGen", "VACE", "Pose6DAug")],
        "OOD": [T1[m][4] for m in ("MimicGen", "VACE", "Pose6DAug")]}
for part, vals in cols.items():
    feas1, feas3 = [], []
    for n in range(1, 301):
        if all(any(rounds_to(K, n, v) for K in range(n + 1)) for v in vals):
            feas1.append(n)
        if all(any(rounds_to(K, 3 * n, v) for K in range(3 * n + 1)) for v in vals):
            feas3.append(n)
    v5[part] = {"values": vals, "smallest_n_single": feas1[:8], "smallest_n_mean_of_3": feas3[:8]}
v5["success_minus_turnover"] = {m: {"ID": round(T1[m][0] - T1[m][3], 1), "OOD": round(T1[m][1] - T1[m][4], 1)}
                                for m in ("MimicGen", "VACE", "Pose6DAug")}
res["checks"]["V5_turnover"] = v5

# ---------------------------------------------------------------- V6 표 2
v6 = {"rounding": {}, "wilson": {}, "fisher_vs_pose6daug": {}}
for m, k in T2.items():
    x = 100 * k / 160
    v6["rounding"][m] = {"k": k, "exact_pct": x, "reported": T2_reported[m],
                         "half_up": math.floor(x * 10 + 0.5) / 10, "half_even": round(x, 1),
                         "matches_any": T2_reported[m] in (math.floor(x * 10 + 0.5) / 10, round(x, 1), math.floor(x * 10) / 10)}
    v6["wilson"][m] = wilson(k, 160)
pv = []
names = []
for m in ("Base", "MimicGen", "VACE"):
    p = fisher(34, 160, T2[m], 160)
    v6["fisher_vs_pose6daug"][m] = round(p, 5)
    pv.append(p)
    names.append(m)
v6["holm_3"] = dict(zip(names, [round(x, 5) for x in holm(pv)]))
v6["VACE_vs_Base"] = round(fisher(24, 160, 15, 160), 4)
v6["MimicGen_vs_Base"] = round(fisher(9, 160, 15, 160), 4)
v6["k_for_5.7pct_of_160"] = 5.7 * 1.6
res["checks"]["V6_table2"] = v6

# ---------------------------------------------------------------- V7 표 4
v7 = {"counts": {}, "wilson": {}}
for m, val in T4.items():
    ks = [k for k in range(161) if rounds_to(k, 160, val)]
    v7["counts"][m] = ks
    v7["wilson"][m] = wilson(ks[0], 160)
k4 = {m: v7["counts"][m][0] for m in T4}
comp = {"Pose6DAug vs Object swap only": (34, k4["Object swap only"]),
        "Pose6DAug vs Geometric aug. only": (34, k4["Geometric aug. only"]),
        "Object swap only vs Base": (k4["Object swap only"], 15),
        "Geometric aug. only vs Base": (k4["Geometric aug. only"], 15),
        "Object swap only vs VACE (T2)": (k4["Object swap only"], 24),
        "Geometric aug. only vs VACE (T2)": (k4["Geometric aug. only"], 24)}
v7["fisher"] = {k: round(fisher(a, 160, b, 160), 4) for k, (a, b) in comp.items()}
first4 = list(comp)[:4]
v7["holm_first4"] = dict(zip(first4, [round(x, 4) for x in holm([v7["fisher"][k] for k in first4])]))
v7["note"] = "Object swap only와 VACE는 둘 다 기하 섭동이 없는 조건입니다(VACE는 섭동 없이 같은 쌍·같은 수)."
res["checks"]["V7_table4"] = v7
A.append("V7: 표 4 각 변형의 증강 에피소드 수는 논문에 없습니다. 평가는 표 2와 같은 8객체 × 20회(160회)로 읽었습니다.")

# ---------------------------------------------------------------- V8 표 3
v8 = {"counts": {}, "wilson": {}}
for m, val in T3.items():
    ks = [k for k in range(121) if rounds_to(k, 120, val)]
    v8["counts"][m] = ks
    v8["wilson"][m] = wilson(ks[0], 120)
kb, kv, ko = v8["counts"]["Base"][0], v8["counts"]["VACE"][0], v8["counts"]["Pose6DAug"][0]
v8["fisher"] = {"Pose6DAug vs Base": round(fisher(ko, 120, kb, 120), 5),
                "Pose6DAug vs VACE": round(fisher(ko, 120, kv, 120), 6),
                "VACE vs Base": round(fisher(kv, 120, kb, 120), 4)}
rr = ko / kb
se = math.sqrt(1 / ko - 1 / 120 + 1 / kb - 1 / 120)
v8["ratio_Pose6DAug_over_Base"] = {"ratio": round(rr, 3),
                                   "katz95": [round(rr * math.exp(-1.96 * se), 2), round(rr * math.exp(1.96 * se), 2)]}
v8["P_ratio_gt_2_note"] = "비율 2.5배의 Katz 95% 구간 하한이 2보다 작으면 '두 배 이상'은 점추정에서만 성립"
# 객체별 최소 성공 수 (클래스 회복): Pose6DAug는 4객체 모두 ≥1, VACE는 2객체 ≥1
v8["per_object_min"] = {"Pose6DAug": "4객체 모두 1회 이상 (합 30)", "VACE": "Bref·Snack 각 1회 이상, Can·Doll 0회 (합 10)"}
v8["steps_note"] = "Base 15K 스텝, VACE·Pose6DAug는 그 뒤 6K 스텝 추가 (§4.1). 원본 데이터로 6K 스텝을 더한 대조군은 없음"
res["checks"]["V8_table3_real"] = v8

# ---------------------------------------------------------------- V9 표 1 유의성 (가정)
A.append("V9: 표 1의 에피소드 수는 논문에 없어, 표 5 기준 실패 에피소드를 시드당 200 × (1 − 기본 성공률)로 두고 "
         "3 시드를 독립 롤아웃으로 합쳤습니다(시드 사이 분산을 무시해 p값이 작게 나오는 쪽의 가정).")
v9 = {}
for part, idx, nfail in (("Avg", 2, 600 * (1 - 0.472)), ("ID", 0, 600 * wID * (1 - 0.522)),
                         ("OOD", 1, 600 * (1 - wID) * (1 - 0.369))):
    n = int(round(nfail))
    ko_ = round(T1["Pose6DAug"][idx] / 100 * n)
    kv_ = round(T1["VACE"][idx] / 100 * n)
    km_ = round(T1["MimicGen"][idx] / 100 * n)
    v9[part] = {"n_assumed": n, "k": {"Pose6DAug": ko_, "VACE": kv_, "MimicGen": km_},
                "p_vs_VACE": round(fisher(ko_, n, kv_, n), 4), "p_vs_MimicGen": round(fisher(ko_, n, km_, n), 4)}
res["checks"]["V9_table1_significance"] = v9

# ---------------------------------------------------------------- V10 표 5 유의성
v10 = {}
for total in (200, 600):
    d = {}
    n_id_total = 134 * total // 200
    for part, idx, n in (("Avg", 2, total), ("ID", 0, n_id_total), ("OOD", 1, total - n_id_total)):
        kb_ = round(T5["Base"][idx] / 100 * n)
        ko_ = round(T5["Pose6DAug"][idx] / 100 * n)
        kv_ = round(T5["VACE"][idx] / 100 * n)
        d[part] = {"n": n, "p_Pose6DAug_vs_Base": round(fisher(ko_, n, kb_, n), 4),
                   "p_Pose6DAug_vs_VACE": round(fisher(ko_, n, kv_, n), 4)}
    v10[str(total)] = d
res["checks"]["V10_table5_significance"] = v10

# ---------------------------------------------------------------- V11 MimicGen 수
pairs = 176 / 16
v11 = {"pairs_from_176_over_16": pairs, "hard_targets": 8,
       "attempts_if_11_pairs": 11 * 32, "attempts_if_8_pairs": 8 * 32,
       "v1_valid": 33, "v3_valid": 44,
       "rate_v1_11pairs": round(33 / 352, 4), "rate_v3_11pairs": round(44 / 352, 4),
       "rate_v3_8pairs": round(44 / 256, 4),
       "unchanged_rows": "표 1 MimicGen 행, 표 2 9/160, 표 5 MimicGen 행은 v1과 v3가 같음",
       "share_of_176": {"v1": round(33 / 176, 3), "v3": round(44 / 176, 3)}}
res["checks"]["V11_mimicgen_counts"] = v11

# ---------------------------------------------------------------- V12 생성 시간
res["checks"]["V12_generation_time"] = {"sec_per_episode": 117.6, "episodes": 176,
                                        "gpu_hours_total": round(117.6 * 176 / 3600, 2),
                                        "train_gpu_hours_per_run": 8,
                                        "note": "생성 시간에는 SAM3D 메시·인페인팅이 포함되는지 본문에 없음"}

# ---------------------------------------------------------------- V13 A.4
res["checks"]["V13_failure_boundary"] = {
    "translation_beyond_10mm": {"k": 24, "n": 56, "pct": round(100 * 24 / 56, 1), "wilson": wilson(24, 56)},
    "scale_0.8_0.9": {"k": 8, "n": 8, "pct": 100.0, "wilson": wilson(8, 8)},
    "note": "판정 방법(물리 시뮬레이션인지 시각 검사인지)과 56·8 사례의 구성은 본문에 없음"}

# ---------------------------------------------------------------- V14 클래스 회복
rec = np.array(list(T2_recovery.values()))
mg, va, po = rec[:, 0], rec[:, 1], rec[:, 2]
def sign_p(a, b):
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    p = float(stats.binomtest(n10, n, 0.5).pvalue) if n else 1.0
    return {"a_only": n10, "b_only": n01, "exact_p": round(p, 4)}
v14 = {"totals": {"MimicGen": int(mg.sum()), "VACE": int(va.sum()), "Pose6DAug": int(po.sum())},
       "Pose6DAug_vs_VACE": sign_p(po, va), "Pose6DAug_vs_MimicGen": sign_p(po, mg),
       "P_recover_20_episodes": {f"{p:.2f}": round(1 - (1 - p) ** 20, 3) for p in (0.01, 0.03, 0.05, 0.1, 0.2)},
       "P_recover_30_trials": {f"{p:.2f}": round(1 - (1 - p) ** 30, 3) for p in (0.01, 0.03, 0.05, 0.1)},
       "base_note": "표 2 기본 정책은 같은 8객체에서 15/160 성공인데 클래스 회복 칸은 '-'. '기본 정책에서 줄곧 실패한 객체' 정의(§4.3)와 맞추려면 객체별 기본 성공 수가 필요"}
res["checks"]["V14_class_recovery"] = v14

# ---------------------------------------------------------------- V15 검정력 (정규 근사, 양측 0.05)
def n_for_power(p1, p2, power=0.8, alpha=0.05):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pb = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)


def power_at(p1, p2, n, alpha=0.05):
    za = stats.norm.ppf(1 - alpha / 2)
    pb = (p1 + p2) / 2
    z = (abs(p1 - p2) * math.sqrt(n) - za * math.sqrt(2 * pb * (1 - pb))) / math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return round(float(stats.norm.cdf(z)), 3)


res["checks"]["V15_power"] = {
    "n_per_arm_15_vs_21.25_power0.8": n_for_power(0.15, 0.2125),
    "power_10_vs_25_n120": power_at(0.10, 0.25, 120),
    "power_10_vs_25_n30": power_at(0.10, 0.25, 30),
}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res["checks"], ensure_ascii=False, indent=1)[:6000])
