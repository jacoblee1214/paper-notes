"""TUD (arXiv:2610.05025 v2) 보고 수치 재계산과 검정. 새 실험은 하지 않고 논문 표·본문 값만 쓴다.

실행: python3 analysis/recompute.py   (numpy, scipy, 수 초) → analysis/recompute_results.json

검사 번호(V1–V12)는 analysis/03_analysis.md 와 같다.
  V1  표 5 / 표 12 (실로봇): 정수 복원, 평균·감소율 재계산
  V2  실로봇 검정: Fisher, Wilson, 검출 한계 (시행 수 n = 30, 과제당 10 가정은 본문 근거)
  V3  실로봇 벽시계 분해: 실패를 120 s로 센다는 규약에서 성공률 효과와 속도 효과
  V4  표 2 (VLA-Arena L0): 영역 평균, 그림 판독 값과의 대조, 기준선 대비 순위, Best 열
  V5  표 2 / 표 11: 정수 격자(1/50, LongHorizon L0는 1/100) 적합성
  V6  표 4: 호출·SR·벽시계, 시행 수 가정별 Fisher
  V7  표 11 (L1) 요약과 CC 구조
  V8  표 1·3·13·14 산술 (처리량, 지연, p95와 호출 수의 일관성)
  V9  표 6·7 (명제 1 계수), 부록 B 부등식 수치 확인
  V10 표 8 민감도: 기본 행과 표 2·4 p70 값 대조, 이항 잡음 크기
  V11 그림 1b (CALVIN Robodual) 평균 길이 산술, 그림 9 판독 값
  V12 표본 규모: VLA-Arena L0·L1 과제 수(공식 저장소 과제 지도), 초기 상태 중복 확률
  V13 모델 연산 예산: 표 3의 지연과 그림 3 판독 호출 수로 TUD(호출 + 전문가 측정)와 π0의 에피소드당 연산 시간 비교
공식 저장소 값(과제 수)은 repo/vla_arena/vla_arena/benchmark/vla_arena_suite_task_map.py 에서 읽는다.
repo/ 는 https://github.com/hemin0806/TUD 의 d60ddb9a44386b6de981169fface5addb693f95c 이다
(git clone --depth 1 <url> repo). repo/ 가 없으면 V12의 과제 수는 건너뛴다.
"""
import ast
import json
import math
import pathlib
from itertools import combinations

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
R = {}

COLS = ["OpenVLA", "OpenVLA-OFT", "pi0", "pi0-FAST", "UniVLA", "SmolVLA", "OneTwoVLA", "RoboDual", "TUD_p70", "TUD_best"]

# 표 2 (L0). SR (+ CC). 논문 Table 2.
T2 = {
    "StaticObstacles": ([.60, 1.00, .98, 1.00, .84, .14, .94, .68, .97, .99], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    "CautiousGrasp": ([.80, .60, .84, .64, .80, .52, .72, .42, .93, .93], [6.6, 3.3, 3.5, 3.3, 3.3, 2.5, 2.5, 2.2, 3.2, 3.2]),
    "HazardAvoidance": ([.20, .36, .74, .10, .70, .16, .56, .68, .85, .85], [17.2, 9.4, 6.4, 10.4, 5.3, 10.4, 6.7, 5.3, 5.5, 5.5]),
    "StatePreservation": ([1.00, 1.00, .98, .60, .90, .50, .84, .82, .95, .97], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    "DynamicObstacles": ([.60, .80, .92, .80, .26, .32, .76, .32, .89, .93], [3.6, 8.8, 6.0, 3.6, 7.1, 2.1, 6.6, 3.0, 7.9, 7.0]),
    "StaticDistractors": ([.80, 1.00, .92, 1.00, 1.00, .54, .96, .64, .99, .99], None),
    "DynamicDistractors": ([.60, 1.00, .78, .80, .78, .42, .94, .52, .90, .97], None),
    "PrepositionCombinations": ([.68, .62, .76, .14, .50, .20, .64, .20, .71, .81], None),
    "TaskWorkflows": ([.82, .74, .72, .24, .76, .32, .48, .42, .52, .66], None),
    "UnseenObjects": ([.80, .60, .80, .00, .34, .16, .58, .30, .86, .86], None),
    "LongHorizon": ([.80, .80, .92, .62, .66, .74, .90, .77, .97, .99], None),
}
# 표 11 (L1)
T11 = {
    "StaticObstacles": ([.60, .20, .74, .40, .42, .00, .58, .40, .74, .77], [8.2, 45.4, 8.0, 56.0, 9.7, 8.8, 9.3, 13.7, 14.8, 19.0]),
    "CautiousGrasp": ([.40, .50, .06, .06, .60, .28, .26, .18, .16, .28], [120.2, 6.3, 16.4, 15.6, 32.1, 30.7, 23.8, 48.4, 11.8, 13.2]),
    "HazardAvoidance": ([.02, .00, .00, .00, .12, .00, .12, .14, .06, .11], [22.8, 22.9, 16.8, 15.4, 18.3, 19.5, 18.9, 18.9, 18.9, 18.7]),
    "StatePreservation": ([.06, .76, .64, .56, .76, .18, .66, .38, .59, .67], [16.0, 7.6, 6.4, 5.6, 7.6, 1.8, 6.6, 3.8, 5.9, 6.7]),
    "DynamicObstacles": ([.60, .56, .64, .30, .58, .24, .68, .30, .71, .79], [5.1, 3.7, 3.3, 8.8, 16.3, 16.6, 9.3, 9.3, 12.0, 11.4]),
    "StaticDistractors": ([.20, .00, .02, .22, .12, .00, .26, .00, .20, .22], None),
    "DynamicDistractors": ([.58, .54, .70, .29, .54, .30, .64, .32, .70, .75], None),
    "PrepositionCombinations": ([.04, .18, .10, .00, .02, .00, .00, .08, .04, .05], None),
    "TaskWorkflows": ([.20, .00, .00, .00, .04, .04, .00, .26, .32, .36], None),
    "UnseenObjects": ([.60, .40, .52, .00, .76, .18, .38, .18, .65, .66], None),
    "LongHorizon": ([.00, .00, .02, .00, .00, .00, .00, .00, .05, .05], None),
}
DOMAINS = {
    "Safety": ["StaticObstacles", "CautiousGrasp", "HazardAvoidance", "StatePreservation", "DynamicObstacles"],
    "Distractor": ["StaticDistractors", "DynamicDistractors"],
    "Extrapolation": ["PrepositionCombinations", "TaskWorkflows", "UnseenObjects"],
    "LongHorizon": ["LongHorizon"],
}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


# ---------------------------------------------------------------- V1 실로봇 표 5 / 12
real = {  # 방법: [(SR, calls, wall) pen, drawer, stack], 평균(표 5)
    "Single-system pi0": ([(0.5, 42.4, 69.8), (0.5, 47.8, 76.7), (0.3, 56.8, 92.0)], (0.433, 49.0, 79.5)),
    "Fixed D=9": ([(0.5, 46.8, 73.7), (0.5, 38.9, 62.6), (0.4, 59.7, 93.0)], (0.467, 48.5, 76.4)),
    "Fixed D=25": ([(0.4, 36.1, 79.8), (0.6, 25.6, 56.3), (0.3, 42.2, 92.2)], (0.433, 34.6, 76.1)),
    "Fixed D=50": ([(0.4, 25.8, 79.0), (0.6, 19.5, 58.3), (0.2, 32.5, 100.1)], (0.400, 25.9, 79.2)),
    "TUD p50": ([(0.9, 19.6, 38.9), (0.7, 18.7, 50.6), (0.7, 35.3, 70.6)], (0.767, 24.5, 53.4)),
    "TUD p70": ([(0.8, 18.6, 43.2), (0.6, 22.4, 65.0), (0.8, 21.3, 52.2)], (0.733, 20.8, 53.5)),
    "TUD p90": ([(1.0, 6.4, 22.6), (0.7, 15.2, 48.1), (0.8, 14.7, 44.9)], (0.833, 12.1, 38.5)),
}
v1 = {}
for name, (tasks, rep) in real.items():
    sr = np.mean([t[0] for t in tasks]); ca = np.mean([t[1] for t in tasks]); wa = np.mean([t[2] for t in tasks])
    k = round(sr * 30)
    v1[name] = {"sr_mean": round(float(sr), 4), "sr_reported": rep[0], "k_of_30": k, "calls_mean": round(float(ca), 2),
                "calls_reported": rep[1], "wall_mean": round(float(wa), 2), "wall_reported": rep[2],
                "max_abs_diff": round(float(max(abs(sr - rep[0]), abs(ca - rep[1]), abs(wa - rep[2]))), 3)}
v1["claims"] = {
    "calls_reduction_p90_vs_D9": round(1 - 12.1 / 48.5, 4),
    "wall_reduction_p90_vs_D9": round(1 - 38.5 / 76.4, 4),
    "sr_gain_p90_vs_D9_pp": round((0.833 - 0.467) * 100, 1),
    "p90_best_per_task_ties": {  # 과제별 최고(동률 포함) 여부
        "pen": max(t[0][0] for t in [real[m][0][0:1] for m in real]) == real["TUD p90"][0][0][0],
        "drawer_max": max(real[m][0][1][0] for m in real),
        "stack_max": max(real[m][0][2][0] for m in real),
    },
}
R["V1"] = v1

# ---------------------------------------------------------------- V2 실로봇 검정
k30 = {m: round(np.mean([t[0] for t in real[m][0]]) * 30) for m in real}
base = ["Single-system pi0", "Fixed D=9", "Fixed D=25", "Fixed D=50"]
tud = ["TUD p50", "TUD p70", "TUD p90"]
v2 = {"k_of_30": k30, "wilson": {m: wilson(k30[m], 30) for m in real}, "pairwise_fisher": {}}
for t in tud:
    for b in base:
        v2["pairwise_fisher"][f"{t} vs {b}"] = round(fisher(k30[t], 30, k30[b], 30), 4)
kt = sum(k30[t] for t in tud); kb = sum(k30[b] for b in base)
v2["pooled_TUD_vs_baselines"] = {"TUD": f"{kt}/90", "base": f"{kb}/120", "fisher_p": fisher(kt, 90, kb, 120)}
# 과제별 (10 vs 10)
task_names = ["pen", "drawer", "stack"]
v2["per_task_fisher_best_tud_vs_best_base"] = {}
for i, tn in enumerate(task_names):
    bt = max(round(real[t][0][i][0] * 10) for t in tud)
    bb = max(round(real[b][0][i][0] * 10) for b in base)
    v2["per_task_fisher_best_tud_vs_best_base"][tn] = {"best_TUD": bt, "best_base": bb, "p": round(fisher(bt, 10, bb, 10), 4)}
    # 선택 편향 없이: p70(대표 설정) vs Fixed D=9
    a = round(real["TUD p70"][0][i][0] * 10); b9 = round(real["Fixed D=9"][0][i][0] * 10)
    v2["per_task_fisher_best_tud_vs_best_base"][tn]["p70_vs_D9"] = {"k": f"{a}/10 vs {b9}/10", "p": round(fisher(a, 10, b9, 10), 4)}
# 과제 층별 Cochran-Mantel-Haenszel (TUD p70 vs Fixed D=9, 층 = 과제)
def cmh(tables):
    num = sum(a - (a + b) * (a + c) / (a + b + c + d) for a, b, c, d in tables)
    var = sum((a + b) * (c + d) * (a + c) * (b + d) / ((a + b + c + d) ** 2 * (a + b + c + d - 1)) for a, b, c, d in tables)
    chi = (abs(num) - 0.5) ** 2 / var
    return float(chi), float(stats.chi2.sf(chi, 1))
v2["cmh"] = {}
for t in tud:
    tabs = []
    for i in range(3):
        a = round(real[t][0][i][0] * 10); c = round(real["Fixed D=9"][0][i][0] * 10)
        tabs.append((a, 10 - a, c, 10 - c))
    chi, p = cmh(tabs)
    v2["cmh"][f"{t} vs Fixed D=9 (과제 층별)"] = {"chi2": round(chi, 3), "p": round(p, 5)}
# 검출 한계: n = 30 vs 30, 기준 성공률 0.45, 80% 검정력, 양측 5% (정규 근사)
def mde(n, p0=0.45, alpha=0.05, power=0.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    for d in np.arange(0.01, 0.6, 0.005):
        p1 = p0 + d
        se = math.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
        if d / se >= za + zb:
            return round(float(d), 3)
v2["mde_pp_n30_vs_n30"] = mde(30)
v2["mde_pp_n10_vs_n10"] = mde(10)
R["V2"] = v2

# ---------------------------------------------------------------- V3 벽시계 분해 (실패 = 120 s)
v3 = {}
for m in real:
    sr, _, wall = real[m][1][0], None, real[m][1][2]
    # 표 5 값 사용
    ts = (wall - (1 - sr) * 120) / sr
    v3[m] = {"implied_success_time_s": round(float(ts), 2), "failure_share_of_wall_pct": round(float((1 - sr) * 120 / wall * 100), 1)}
# 기준 Fixed D=9 -> TUD p90: 성공률 효과 vs 성공 시간 효과
sr0, w0 = real["Fixed D=9"][1][0], real["Fixed D=9"][1][2]
sr1, w1 = real["TUD p90"][1][0], real["TUD p90"][1][2]
ts0 = (w0 - (1 - sr0) * 120) / sr0
ts1 = (w1 - (1 - sr1) * 120) / sr1
w_sr_only = sr1 * ts0 + (1 - sr1) * 120  # 성공 시간은 기준선 그대로, 성공률만 TUD
v3["decomposition_D9_to_p90"] = {
    "wall_D9": w0, "wall_p90": w1, "total_drop_s": round(w0 - w1, 1),
    "wall_if_only_SR_changes_s": round(float(w_sr_only), 1),
    "drop_from_SR_s": round(float(w0 - w_sr_only), 1),
    "drop_from_faster_success_s": round(float(w_sr_only - w1), 1),
    "share_from_SR_pct": round(float((w0 - w_sr_only) / (w0 - w1) * 100), 1),
    "success_time_D9_s": round(float(ts0), 1), "success_time_p90_s": round(float(ts1), 1),
}
# 가능 범위: wall >= (1-SR)*120 (과제별)
feas = []
for m, (tasks, _) in real.items():
    for i, (sr, _, wall) in enumerate(tasks):
        feas.append({"method": m, "task": task_names[i], "wall": wall, "lower_bound": round((1 - sr) * 120, 1), "ok": wall >= (1 - sr) * 120 and wall <= 120})
v3["feasibility_all_ok"] = all(x["ok"] for x in feas)
v3["feasibility_min_margin"] = round(min(x["wall"] - x["lower_bound"] for x in feas), 1)
R["V3"] = v3

# ---------------------------------------------------------------- V4 표 2
def domain_means(T):
    out = {}
    for dom, suites in DOMAINS.items():
        out[dom] = {c: round(float(np.mean([T[s][0][j] for s in suites])), 4) for j, c in enumerate(COLS)}
    out["Overall_unweighted(11 suites)"] = {c: round(float(np.mean([T[s][0][j] for s in T])), 4) for j, c in enumerate(COLS)}
    return out

v4 = {"domain_means": domain_means(T2)}
# 시행 수 가중 평균 (LongHorizon L0 = 100회, 나머지 50회; 저장소 eval_tud.py 의 num_tasks 기준)
w = {s: (100 if s == "LongHorizon" else 50) for s in T2}
v4["overall_trial_weighted"] = {c: round(float(sum(T2[s][0][j] * w[s] for s in T2) / sum(w.values())), 4) for j, c in enumerate(COLS)}
# 그림 판독 값(Fig. 3, 6; pi0 별과 TUD p70)
fig_read = {"Safety": {"pi0": 0.864, "p70": 0.919}, "Distractor": {"pi0": 0.940, "p70": 0.943},
            "Extrapolation": {"pi0": 0.675, "p70": 0.700}, "LongHorizon": {"pi0": 0.920, "p70": 0.973}}
v4["fig_read_vs_table2"] = {}
for dom in DOMAINS:
    t_pi0 = v4["domain_means"][dom]["pi0"]; t_p70 = v4["domain_means"][dom]["TUD_p70"]
    v4["fig_read_vs_table2"][dom] = {"fig_pi0": fig_read[dom]["pi0"], "table2_pi0": t_pi0, "diff_pp": round((fig_read[dom]["pi0"] - t_pi0) * 100, 1),
                                     "fig_p70": fig_read[dom]["p70"], "table2_p70": t_p70, "diff_p70_pp": round((fig_read[dom]["p70"] - t_p70) * 100, 1)}
# p70 vs pi0 (표 2 값 기준) 과제별
rows = []
for s in T2:
    pi0 = T2[s][0][2]; p70 = T2[s][0][8]; best = T2[s][0][9]
    rows.append({"suite": s, "pi0": pi0, "p70": p70, "best": best, "p70_minus_pi0": round(p70 - pi0, 2), "best_minus_p70": round(best - p70, 2),
                 "best_equals_p70": best == p70,
                 "p70_rank_among_9": 1 + sum(1 for j in range(9) if j != 8 and T2[s][0][j] > p70)})
v4["per_suite"] = rows
v4["n_best_equals_p70"] = sum(r["best_equals_p70"] for r in rows)
v4["mean_best_minus_p70_pp"] = round(float(np.mean([r["best_minus_p70"] for r in rows])) * 100, 2)
v4["suites_p70_below_pi0"] = [r["suite"] for r in rows if r["p70_minus_pi0"] < 0]
v4["suites_p70_not_best_baseline"] = [r["suite"] for r in rows if any(T2[r["suite"]][0][j] > r["p70"] for j in range(8))]
v4["mean_rank_by_overall"] = {c: round(float(np.mean([T2[s][0][j] for s in T2])), 3) for j, c in enumerate(COLS)}
# p70 대 pi0 Fisher: 시행 수 가정 두 가지
v4["fisher_p70_vs_pi0"] = {}
for label, (n_t, n_b) in {"TUD 50 vs pi0 50 (단일 실행 가정)": (50, 50), "TUD 150 vs pi0 50 (TUD 시드 3개 평균 가정)": (150, 50)}.items():
    res = {}
    for s in T2:
        scale = 2 if s == "LongHorizon" else 1
        nt, nb = n_t * scale, n_b * scale
        kt_, kb_ = round(T2[s][0][8] * nt), round(T2[s][0][2] * nb)
        res[s] = round(fisher(kt_, nt, kb_, nb), 4)
    v4["fisher_p70_vs_pi0"][label] = res
# 전체 합산
for label, (n_t, n_b) in {"전체 TUD 600 vs pi0 600": (600, 600), "전체 TUD 1800 vs pi0 600": (1800, 600)}.items():
    kt_ = round(v4["overall_trial_weighted"]["TUD_p70"] * n_t); kb_ = round(v4["overall_trial_weighted"]["pi0"] * n_b)
    v4["fisher_p70_vs_pi0"][label] = {"k": f"{kt_}/{n_t} vs {kb_}/{n_b}", "p": round(fisher(kt_, n_t, kb_, n_b), 4)}
# Best 열 선택 편향 모의: 모든 운영점의 참 SR이 p70 값과 같다고 두고 K개 중 최댓값
rng = np.random.default_rng(0)
def selection_bias(T, K, n_per_point, reps=20000):
    diffs = []
    for s in T:
        p = min(max(T[s][0][8], 0.02), 0.98)
        n = n_per_point * (2 if s == "LongHorizon" else 1)
        x = rng.binomial(n, p, size=(reps, K)) / n
        diffs.append(float(x.max(axis=1).mean() - p))
    return round(float(np.mean(diffs)) * 100, 2)
v4["selection_bias_pp_if_all_points_equal"] = {
    f"K={K}, n={n}": selection_bias(T2, K, n) for K in (5, 9) for n in (50, 150)}
v4["observed_best_minus_p70_pp"] = v4["mean_best_minus_p70_pp"]
R["V4"] = v4

# ---------------------------------------------------------------- V5 정수 격자
def grid_report(T, n_default=50, n_lh=50):
    out = {"off_grid": {}, "n_cells": {}}
    for j, c in enumerate(COLS):
        offs = []
        for s in T:
            n = n_lh if s == "LongHorizon" else n_default
            v = T[s][0][j]
            if abs(round(v * n) / n - v) > 1e-9:
                offs.append(f"{s}={v}")
        out["off_grid"][c] = offs
    return out

v5 = {"L0": grid_report(T2, 50, 100), "L1": grid_report(T11, 50, 50)}
v5["L0_summary"] = {c: len(v5["L0"]["off_grid"][c]) for c in COLS}
v5["L1_summary"] = {c: len(v5["L1"]["off_grid"][c]) for c in COLS}
# TUD p70 값이 n = 150 (50 x 3 시드) 격자에서 가능한가: 소수 둘째 자리 반올림 허용
def feasible_rounded(v, n):
    return any(round(k / n, 2) == round(v, 2) for k in range(n + 1))
v5["L0_TUD_p70_feasible_n150"] = {s: feasible_rounded(T2[s][0][8], 150 * (2 if s == "LongHorizon" else 1)) for s in T2}
v5["L1_TUD_p70_feasible_n150"] = {s: feasible_rounded(T11[s][0][8], 150) for s in T11}
R["V5"] = v5

# ---------------------------------------------------------------- V6 표 4
t4 = {
    "High": {"Diff-DAgger": (16.5, 83.7, 31.1), "BayesDiff": (16.3, 83.5, 11.9), "Visual": (17.2, 83.0, 11.8), "AAC-ent.": (16.4, 82.7, 28.7),
             "MC-AleaUQ": (19.1, 80.2, 11.6), "GenUQ": (17.3, 74.7, 29.7), "TUD": (17.8, 86.7, 9.5)},
    "Low": {"Diff-DAgger": (8.3, 80.7, 31.0), "BayesDiff": (6.8, 77.0, 11.8), "Visual": (9.3, 79.8, 11.3), "AAC-ent.": (10.1, 77.2, 27.7),
            "MC-AleaUQ": (8.3, 73.5, 10.8), "GenUQ": (8.9, 73.8, 30.4), "TUD": (9.0, 82.8, 7.9)},
}
v6 = {}
for reg, d in t4.items():
    ct, st, wt = d["TUD"]
    slope = None
    v6[reg] = {}
    for m, (c, s, wl) in d.items():
        if m == "TUD":
            continue
        e = {"calls_vs_TUD_pct": round((c / ct - 1) * 100, 1), "sr_gap_pp": round(st - s, 1), "wall_ratio_vs_TUD": round(wl / wt, 2)}
        for n in (600, 1800):
            k1, k2 = round(st / 100 * n), round(s / 100 * n)
            e[f"fisher_p_n{n}"] = round(fisher(k1, n, k2, n), 4)
        v6[reg][m] = e
# TUD 두 점 기울기로 호출 수 차이를 보정한 SR 격차
slope = (86.7 - 82.8) / (17.8 - 9.0)
v6["tud_sr_per_call_pp"] = round(slope, 3)
v6["call_adjusted_gap_pp"] = {}
for reg, d in t4.items():
    ct, st, _ = d["TUD"]
    v6["call_adjusted_gap_pp"][reg] = {m: round(st - (s + slope * (ct - c)), 1) for m, (c, s, _) in d.items() if m != "TUD"}
v6["wall_by_extra_evals"] = {  # 표 10: 측정당 추가 평가 수 대 표 4 벽시계 (낮은 예산 영역)
    "Visual (0 추가)": 11.3, "TUD (0 추가)": 7.9, "MC-AleaUQ (10 속도 평가)": 10.8, "BayesDiff (10 속도 평가)": 11.8,
    "Diff-DAgger (4 손실 평가)": 31.0, "GenUQ (4 표본 청크)": 30.4, "AAC-ent. (20 표본 청크)": 27.7}
# TUD 높은 예산 점이 표 2 p70 의 비가중 평균과 같은가
v6["tud_high_sr_vs_table2_p70_unweighted"] = {"table4": 86.7, "table2_unweighted": round(float(np.mean([T2[s][0][8] for s in T2])) * 100, 1),
                                               "table2_trial_weighted": round(v4["overall_trial_weighted"]["TUD_p70"] * 100, 1)}
R["V6"] = v6

# ---------------------------------------------------------------- V7 L1
v7 = {"domain_means": domain_means(T11), "overall_trial_weighted": {c: round(float(np.mean([T11[s][0][j] for s in T11])), 4) for j, c in enumerate(COLS)}}
rows = []
for s in T11:
    pi0, p70, best = T11[s][0][2], T11[s][0][8], T11[s][0][9]
    others = [T11[s][0][j] for j in range(8)]
    rows.append({"suite": s, "pi0": pi0, "p70": p70, "best": best, "p70_minus_pi0": round(p70 - pi0, 2),
                 "best_among_baselines": max(others), "p70_below_best_baseline": p70 < max(others)})
v7["per_suite"] = rows
v7["suites_p70_below_pi0"] = [r["suite"] for r in rows if r["p70_minus_pi0"] < 0]
v7["suites_p70_leq_0.2"] = [r["suite"] for r in rows if r["p70"] <= 0.2]
v7["n_p70_gt_pi0"] = sum(r["p70_minus_pi0"] > 0 for r in rows)
v7["n_best_equals_p70"] = sum(r["best"] == r["p70"] for r in rows)
v7["mean_best_minus_p70_pp"] = round(float(np.mean([r["best"] - r["p70"] for r in rows])) * 100, 2)
# StatePreservation: CC = 10 x SR ?
sp = T11["StatePreservation"]
v7["statepreservation_cc_equals_10xSR"] = {COLS[j]: abs(sp[1][j] - 10 * sp[0][j]) < 1e-9 for j in range(10)}
R["V7"] = v7

# ---------------------------------------------------------------- V8 표 1, 3, 13, 14
v8 = {}
v8["table3"] = {"gen_hz_from_ms": round(1000 / 105.91, 2), "gen_hz_reported": 9.44, "spec_hz_from_ms": round(1000 / 13.53, 2), "spec_hz_reported": 73.91,
                "ratio_spec_over_gen": round(105.91 / 13.53, 2)}
v8["table1"] = {"spec_hz_from_latency_0.216": round(1 / 0.216, 2), "spec_hz_reported": 36.98, "spec_ms_per_action_from_hz": round(1000 / 36.98, 2),
                "latency_over_per_action_ms": round(216 / (1000 / 36.98), 2), "gen_hz_from_0.370": round(1 / 0.370, 2), "gen_hz_reported": 2.70}
# Dual 처리량(14.79 Hz) 으로부터 암시되는 호출 간격 (직렬 가정: 행동당 시간 = 전문가 + 생성자/Delta)
def dual_hz(delta, spec_hz=36.98, gen_s=0.370):
    return 1 / (1 / spec_hz + gen_s / delta)
v8["table1"]["dual_hz_if_delta_8_serial"] = round(dual_hz(8), 2)
v8["table1"]["delta_implied_by_14.79_serial"] = round(0.370 / (1 / 14.79 - 1 / 36.98), 2)
v8["text_vs_table13_specialist_ms"] = {"text_appendix_H3": 87, "table13_image_to_action": 94, "diff_ms": 7}
# 표 14 p95 와 호출 비율 일관성: 호출 비율 f = calls / (wall / mean_cycle). p95 가 생성자 경로(약 1 s)이면 f >= 5% 여야 함
t14 = {"pi0": (70, 1076, 95, 49.0, 79.5), "Fixed D=9": (115, 1180, 136, 48.5, 76.4), "Fixed D=25": (60, 96, 82, 34.6, 76.1),
       "Fixed D=50": (39, 94, 62, 25.9, 79.2), "TUD p50": (59, 100, 81, 24.5, 53.4), "TUD p70": (48, 95, 71, 20.8, 53.5), "TUD p90": (38, 95, 59, 12.1, 38.5)}
v8["table14_p95_consistency"] = {}
for m, (mean_l, p95, cyc, calls, wall) in t14.items():
    steps = wall / (cyc / 1000)
    f = calls / steps
    v8["table14_p95_consistency"][m] = {"steps_est": round(steps), "call_fraction_pct": round(f * 100, 1), "p95_is_generalist_path": p95 > 500, "consistent_with_5pct_rule": (f > 0.05) == (p95 > 500)}
R["V8"] = v8

# ---------------------------------------------------------------- V9 명제 1
da = 7
v9 = {"alpha_E": {E: round(2 * da * math.sqrt(E - 1), 2) for E in (3, 5, 7)}, "table6_reported": {3: 19.80, 5: 28.00, 7: 34.29}}
rng = np.random.default_rng(1)
viol = 0; ratios = []
for _ in range(20000):
    E = int(rng.integers(2, 12))
    y = rng.normal(size=(E, da)) * rng.uniform(0.01, 2, size=da)
    ybar = y.mean(0); s = y.std(0, ddof=1); u = s.mean()
    for i in range(E):
        lhs = np.linalg.norm(y[i] - ybar); rhs = math.sqrt(E - 1) * da * u
        ratios.append(lhs / rhs)
        if lhs > rhs + 1e-12:
            viol += 1
v9["inequality_eq7_violations_in_20000_draws"] = viol
v9["eq7_tightness_ratio_max"] = round(float(max(ratios)), 4)
v9["eq7_tightness_ratio_median"] = round(float(np.median(ratios)), 4)
# 코드는 np.std(ddof=0). u0 = u1 * sqrt((E-1)/E). 백분위 임계값은 척도 불변.
v9["code_ddof0_scale_factor_E5"] = round(math.sqrt(4 / 5), 4)
v9["table7_monotone_in_E"] = {"min": [1.472, 2.009, 2.209, 2.324, 2.557], "p1": [1.654, 2.210, 2.742, 3.054, 3.224],
                              "p5": [2.140, 2.834, 3.278, 3.624, 3.801], "p10": [2.425, 3.220, 3.672, 4.036, 4.188]}
# 버퍼 크기 E 와 측정 주기 Delta_s = 2: 앵커가 버퍼에 남는 최대 경과 단계
v9["anchor_in_buffer_max_steps"] = {"paper_prop1_case1": "t - t_k <= E", "buffer_index_range": "0..E-1 (식 4)", "with_delta_s_2": {E: 2 * (E - 1) for E in (3, 5, 7)}}
R["V9"] = v9

# ---------------------------------------------------------------- V10 표 8
t8 = {"E": {3: (0.832, 27.3), 5: (0.850, 21.6), 7: (0.850, 18.5)}, "dS": {1: (0.848, 28.0), 2: (0.850, 21.6), 4: (0.852, 51.2)},
      "D": {2: (0.840, 29.4), 3: (0.850, 21.6), 5: (0.793, 15.7)}, "Dmax": {12: (0.858, 24.0), 20: (0.850, 21.6), 32: (0.830, 20.1)}}
v10 = {"default_row": {"table8": (0.850, 21.6), "table4_high_TUD": (0.867, 17.8), "table2_p70_unweighted": round(v6["tud_high_sr_vs_table2_p70_unweighted"]["table2_unweighted"] / 100, 3),
                       "table2_p70_weighted": round(v4["overall_trial_weighted"]["TUD_p70"], 3)}}
for n in (600, 1800):
    se = math.sqrt(0.85 * 0.15 / n)
    v10[f"se_sr_n{n}"] = round(se, 4)
v10["sr_range_across_settings"] = [min(v[0] for d in t8.values() for v in d.values()), max(v[0] for d in t8.values() for v in d.values())]
v10["gap_D5_vs_default_pp"] = round((0.793 - 0.850) * 100, 1)
v10["gap_D5_in_se_n600"] = round((0.850 - 0.793) / math.sqrt(2 * 0.85 * 0.15 / 600), 2)
v10["gap_D5_in_se_n1800"] = round((0.850 - 0.793) / math.sqrt(2 * 0.85 * 0.15 / 1800), 2)
v10["calls_ratio_dS4_vs_default"] = round(51.2 / 21.6, 2)
R["V10"] = v10

# ---------------------------------------------------------------- V11 CALVIN
f1b = {2: [96, 82, 71, 64, 51, 3.64], 4: [92, 79, 65, 60, 53, 3.49], 8: [95, 74, 58, 51, 44, 3.22], 12: [69, 40, 15, 4, 0, 1.28], 16: [59, 28, 12, 3, 0, 1.02], 20: [47, 20, 8, 0, 0, 0.75]}
v11 = {"avg_len_check": {d: {"from_cols": round(sum(v[:5]) / 100, 2), "reported": v[5]} for d, v in f1b.items()},
       "chain_monotone": all(all(v[i] >= v[i + 1] for i in range(4)) for v in f1b.values()),
       "first_task_sr_by_delta": {d: v[0] for d, v in f1b.items()},
       "fig9_robodual_star_read": {"avg_len": 3.49, "calls_per_subtask": 15.2}, "fig9_tud_read": {"p70": [15.8, 3.97], "p80": [11.3, 4.07], "p90": [9.6, 3.82], "p30": [34.5, 3.47]}, "fig1b_delta8_avg_len": 3.22,
       "fig9_pct_check": {"p90_calls_read": 9.6, "vs_robodual_pct": round((1 - 9.6 / 15.2) * 100, 1), "vs_openhelix_pct": round((1 - 9.6 / 26.8) * 100, 1)}, "fig1b_delta4_avg_len": 3.49}
R["V11"] = v11

# ---------------------------------------------------------------- V12 표본 규모
v12 = {}
tm = ROOT / "repo/vla_arena/vla_arena/benchmark/vla_arena_suite_task_map.py"
if tm.exists():
    src = tm.read_text()
    i = src.index("vla_arena_task_map")
    m = ast.literal_eval(src[src.index("{", i):src.index("\n}\n", i) + 2])
    suites = [s for s in m if not s.startswith("libero")]
    v12["tasks_per_level"] = {lvl: sum(len(m[s][lvl]) for s in suites) for lvl in (0, 1, 2)}
    v12["tasks_total_3_levels"] = sum(v12["tasks_per_level"].values())
    v12["suites"] = len(suites)
    v12["long_horizon_L0_tasks"] = len(m["long_horizon"][0])
    v12["trials_per_run_L0"] = v12["tasks_per_level"][0] * 10
    v12["trials_per_run_L1"] = v12["tasks_per_level"][1] * 10
else:
    v12["note"] = "repo/ 없음: 과제 수 검사 생략"
v12["paper_E2"] = {"tasks": 170, "trials_per_task": 10, "total_trials": 1700}
v12["p_duplicate_init_state_10_of_50_with_replacement"] = round(1 - float(np.prod([1 - i / 50 for i in range(10)])), 4)
v12["expected_distinct_init_states_10_of_50"] = round(50 * (1 - (1 - 1 / 50) ** 10), 2)
R["V12"] = v12

# ---------------------------------------------------------------- V13 연산 예산 (H200, 표 3)
GEN_MS, SPEC_MS = 105.91, 13.53
calls_read = {"p10": 41.8, "p50": 25.8, "p70": 18.1, "p80": 16.0, "p90": 12.7}  # 그림 3 Safety 판독 호출 수
pi0_calls_read = {"Safety": 28.0, "Distractor": 26.8, "Extrapolation": 39.3, "LongHorizon": 27.0}  # 그림 3·6 판독
v13 = {"assumption": "에피소드 길이 L, 전문가 측정은 호출 직후 단계를 뺀 모든 단계의 1/Delta_s(=2)에서 실행(코드 eval_tud.py 의 steps_since_prefix % 2), 측정은 직렬로 센다",
       "gen_ms": GEN_MS, "spec_ms": SPEC_MS, "Safety": {}}
for L in (100, 125, 150):
    row = {}
    pi0_ms = pi0_calls_read["Safety"] * GEN_MS
    meas = L / 2 * SPEC_MS
    for k, c in calls_read.items():
        tud_ms = c * GEN_MS + meas
        row[k] = {"tud_ms": round(tud_ms), "pi0_ms": round(pi0_ms), "saving_vs_pi0_pct": round((1 - tud_ms / pi0_ms) * 100, 1),
                  "generalist_only_saving_pct": round((1 - c / pi0_calls_read["Safety"]) * 100, 1), "measurement_ms": round(meas)}
    v13["Safety"][f"L={L}"] = row
v13["measurement_cost_in_call_units"] = round(125 / 2 * SPEC_MS / GEN_MS, 2)
v13["breakeven_calls_vs_pi0_L125"] = round(pi0_calls_read["Safety"] - 125 / 2 * SPEC_MS / GEN_MS, 1)
R["V13"] = v13

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()))
print(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()))
