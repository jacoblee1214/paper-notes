"""FASTER (arXiv:2603.19199 v3) 표·그림 수치 재계산과 일관성 검사 (CPU, numpy/scipy, 수 초).

실행: python3 analysis/recompute.py   -> analysis/recompute_results.json

검사 항목 (V = 수치 검사)
  V1  표 2: smin = ceil(TTFA/Δt), E[Δt_react], 배속 재계산 (논문 값과 대조)
  V2  표 7: 반응 시간 분포 U(a, b)의 구간 (표 1 식)
  V3  표 3: 두 균등분포 중 한쪽이 더 빠를 확률 (닫힌 형태)
  V4  표 6 (배치 d, s)와 식 7의 d, smin 비교, 배치 값으로 다시 쓴 E[Δt_react]
  V5  표 4: 필요 시각 대비 수신 시각의 여유와 추정 단계 시간
  V6  그림 1의 시간과 표 2의 TTFA
  V7  표 8, 9 (실로봇): 평균의 정수성, 부트스트랩 구간에서 역산한 SD, 가능한 점수 분포, 검정
  V8  표 10 (LIBERO, CALVIN): 평균 열, 평균 길이, 시행 수 가정 검정
  V9  표 12, 13 (절제): 평균 길이 합, 본문 수치
  V10 표 11 (Kinetix): 이항 표준오차와 시행 수 가정
  V11 그림 11 (X-VLA): PDF 텍스트 위치에서 읽은 값과 본문 서술

시행 수를 논문이 밝히지 않은 곳은 "가정"을 결과 키에 적었다.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")
DT = 1000.0 / 30.0  # ms, 제어 주기 33.33
R = {}


def U_less(a1, b1, a2, b2):
    """X~U(a1,b1), Y~U(a2,b2) 독립일 때 P(X<Y)를 정확히 계산한다 (조각별 적분)."""
    xs = np.linspace(a1, b1, 200001)
    cdf_y = np.clip((xs - a2) / (b2 - a2), 0, 1)
    # P(X<Y) = E_X[1 - F_Y(X)]
    return float(np.mean(1 - 0.5 * (cdf_y[:-1] + cdf_y[1:])))


# ---------------------------------------------------------------- V1, V2, V3
T2 = {
    # (gpu, model): {method: (TTFA, smin_reported, E_reported)}
    ("4090", "pi05"): {"Sync": (80.0, 3, 170.0), "Async": (80.0, 3, 130.0), "FASTER": (62.1, 3, 112.1)},
    ("4060", "pi05"): {"Sync": (303.3, 10, 621.6), "Async": (303.3, 10, 470.0), "FASTER": (238.6, 8, 371.9)},
    ("4090", "xvla"): {"Sync": (113.7, 4, 237.2), "Async": (113.7, 4, 180.4), "FASTER": (44.8, 2, 78.1)},
    ("4060", "xvla"): {"Sync": (399.5, 12, 799.2), "Async": (399.5, 12, 599.5), "FASTER": (129.2, 6, 229.2)},
}
T2_SPEEDUP = {  # 논문 표 2의 Speedup 행: (TTFA, smin, E)
    ("4090", "pi05"): (1.29, None, 1.16), ("4060", "pi05"): (1.27, 1.25, 1.26),
    ("4090", "xvla"): (2.54, 2.0, 2.31), ("4060", "xvla"): (3.09, 2.0, 2.62),
}
T7 = {  # 표 7의 Dreact = U(lo, hi)
    ("4090", "pi05"): {"Sync": (80.0, 260.0), "Async": (80.0, 180.0), "FASTER": (62.1, 162.1)},
    ("4060", "pi05"): {"Sync": (303.3, 939.9), "Async": (303.3, 636.6), "FASTER": (238.6, 505.3)},
    ("4090", "xvla"): {"Sync": (113.7, 360.7), "Async": (113.7, 247.0), "FASTER": (44.8, 111.5)},
    ("4060", "xvla"): {"Sync": (399.5, 1199.0), "Async": (399.5, 799.5), "FASTER": (129.2, 329.2)},
}
T3 = {  # 표 3: (vs Sync, vs Async)
    ("4090", "pi05"): {"Async": (0.72, None), "FASTER": (0.81, 0.66)},
    ("4060", "pi05"): {"Async": (0.74, None), "FASTER": (0.88, 0.77)},
    ("4090", "xvla"): {"Async": (0.73, None), "FASTER": (1.00, 1.00)},
    ("4060", "xvla"): {"Async": (0.75, None), "FASTER": (1.00, 1.00)},
}

v1, v2, v3 = [], [], []
for key, rows in T2.items():
    for m, (ttfa, smin_rep, e_rep) in rows.items():
        smin_f = math.ceil(ttfa / DT - 1e-9)
        s_use = smin_rep
        texec = s_use * DT
        if m == "Sync":
            e_calc = 1.5 * ttfa + 0.5 * texec
            lo, hi = ttfa, 2 * ttfa + texec
        else:
            e_calc = ttfa + 0.5 * texec
            lo, hi = ttfa, ttfa + texec
        # 식 7의 smin으로 E를 다시 계산 (Sync는 smin이 정의되지 않으므로 표의 값을 그대로 씀)
        texec_f = smin_f * DT
        e_formula_s = (1.5 * ttfa + 0.5 * texec_f) if m == "Sync" else (ttfa + 0.5 * texec_f)
        v1.append({"gpu": key[0], "model": key[1], "method": m, "TTFA": ttfa,
                   "smin_reported": smin_rep, "smin_ceil(TTFA/dt)": smin_f,
                   "smin_match": smin_rep == smin_f,
                   "E_reported": e_rep, "E_calc_with_reported_smin": round(e_calc, 1),
                   "E_calc_with_ceil_smin": round(e_formula_s, 1),
                   "E_match_reported_smin": abs(e_calc - e_rep) < 0.15})
        r7 = T7[key][m]
        v2.append({"gpu": key[0], "model": key[1], "method": m, "U_reported": r7,
                   "U_calc_with_reported_smin": (round(lo, 1), round(hi, 1)),
                   "match": abs(lo - r7[0]) < 0.15 and abs(hi - r7[1]) < 0.15})
R["V1_table2_arithmetic"] = v1
R["V2_table7_bounds"] = v2

# 배속 행
sp = []
for key, rows in T2.items():
    a, f = rows["Async"], rows["FASTER"]
    calc = (a[0] / f[0], a[1] / f[1], a[2] / f[2])
    rep = T2_SPEEDUP[key]
    f_s = math.ceil(f[0] / DT - 1e-9)
    f_e = f[0] + 0.5 * f_s * DT
    sp.append({"gpu": key[0], "model": key[1],
               "calc_TTFA": round(calc[0], 3), "rep_TTFA": rep[0],
               "calc_smin": round(calc[1], 3), "rep_smin": rep[1],
               "calc_E": round(calc[2], 3), "rep_E": rep[2],
               "E_speedup_if_FASTER_smin_were_ceil": round(a[2] / f_e, 2)})
R["V1_speedups"] = sp

# V3 표 3 확률
rows3 = []
for key, rows in T7.items():
    sync, asyn, fas = rows["Sync"], rows["Async"], rows["FASTER"]
    p_a_s = U_less(*asyn, *sync)
    p_f_s = U_less(*fas, *sync)
    p_f_a = U_less(*fas, *asyn)
    rep = T3[key]
    rows3.append({"gpu": key[0], "model": key[1],
                  "Async_vs_Sync": (round(p_a_s, 3), rep["Async"][0]),
                  "FASTER_vs_Sync": (round(p_f_s, 3), rep["FASTER"][0]),
                  "FASTER_vs_Async": (round(p_f_a, 3), rep["FASTER"][1])})
R["V3_table3_probabilities(calc, reported)"] = rows3

# ---------------------------------------------------------------- V4 표 6
T6 = {  # (gpu): {task: {method: (d, s)}}
    "4090": {"TableTennis": {"Sync": (4, 5), "Async": (4, 5), "FASTER": (3, 4)},
             "PickFold": {"Sync": (4, 50), "Async": (4, 46), "FASTER": (3, 47)}},
    "4060": {"TableTennis": {"Sync": (10, 11), "Async": (10, 11), "FASTER": (8, 10)},
             "PickFold": {"Sync": (10, 50), "Async": (10, 40), "FASTER": (8, 42)}},
}
v4 = []
for gpu, tasks in T6.items():
    ttfa = {"Async": T2[(gpu, "pi05")]["Async"][0], "FASTER": T2[(gpu, "pi05")]["FASTER"][0]}
    for task, ms in tasks.items():
        for m, (d, s) in ms.items():
            if m == "Sync":
                continue
            t = ttfa[m]
            d_f = math.floor(t / DT)
            smin_f = math.ceil(t / DT - 1e-9)
            e_deployed = t + 0.5 * s * DT if task == "TableTennis" else None
            v4.append({"gpu": gpu, "task": task, "method": m, "TTFA": t, "d_deployed": d, "d_formula": d_f,
                       "s_deployed": s, "smin_formula": smin_f,
                       "E_react_with_deployed_s": None if e_deployed is None else round(e_deployed, 1),
                       "s_equals_H_minus_d(H=50)": (s == 50 - d) if task == "PickFold" else None})
R["V4_table6_vs_formula"] = v4
# 배치 s로 다시 쓴 표 2형 비율 (탁구, π0.5)
tt = {}
for gpu in ("4090", "4060"):
    a = [x for x in v4 if x["gpu"] == gpu and x["task"] == "TableTennis" and x["method"] == "Async"][0]
    f = [x for x in v4 if x["gpu"] == gpu and x["task"] == "TableTennis" and x["method"] == "FASTER"][0]
    tt[gpu] = {"E_async": a["E_react_with_deployed_s"], "E_faster": f["E_react_with_deployed_s"],
               "ratio": round(a["E_react_with_deployed_s"] / f["E_react_with_deployed_s"], 3)}
R["V4_table_tennis_deployed_E"] = tt

# ---------------------------------------------------------------- V5 표 4
T4 = {  # (model, gpu): [(index, req, rec_mean, rec_sd)]
    ("pi05", "4090"): [(1, 66.7, 62.1, 3.1), (2, 100.0, 70.2, 3.1), (3, 133.3, 77.1, 3.2)],
    ("pi05", "4060"): [(7, 266.7, 238.6, 1.9), (8, 300.0, 253.3, 2.5), (9, 333.3, 266.9, 2.6)],
    ("xvla", "4090"): [(1, 66.7, 44.8, 0.3), (2, 100.0, 52.0, 0.1), (3, 133.3, 59.6, 0.3)],
    ("xvla", "4060"): [(3, 133.3, 129.2, 2.4), (4, 166.7, 159.0, 3.6), (5, 200.0, 186.8, 4.3)],
}
v5 = []
for (model, gpu), rows in T4.items():
    recs = [r[2] for r in rows]
    steps = np.diff(recs)
    ttfa_f = T2[(gpu, model)]["FASTER"][0]
    ttfa_a = T2[(gpu, model)]["Async"][0]
    per_step = float(np.mean(steps))
    # 표 4의 첫 필요 시각이 ceil(TTFA/dt)*dt와 같은가
    req0 = rows[0][1]
    # 표 4 첫 수신 시각이 TTFA와 같은가
    # 한 단계당 시간 s_AE를 표 4 증분에서 추정하고, 비유량 부분 = TTFA_FASTER - s_AE (1 단계 가정)
    non_ae = ttfa_f - per_step
    base_pred = non_ae + 10 * per_step  # 상수 일정, 10 단계, 단계당 시간 동일 가정
    v5.append({"model": model, "gpu": gpu, "slack_ms(req - rec)": [round(r[1] - r[2], 1) for r in rows],
               "first_req_equals_ceil_TTFA": abs(req0 - math.ceil(ttfa_f / DT - 1e-9) * DT) < 0.2,
               "step_increments_ms": [round(float(x), 1) for x in steps],
               "implied_non_AE_ms(FASTER_TTFA - one_step)": round(non_ae, 1),
               "predicted_async_TTFA_if_10_equal_steps": round(base_pred, 1),
               "table2_async_TTFA": ttfa_a,
               "ratio_pred_over_table2": round(base_pred / ttfa_a, 2)})
R["V5_table4_streaming_slack"] = v5
# 여유(필요 시각 - 수신 평균)와 표준편차로 본 정규 근사 꼬리 확률 (측정 20회 평균 ± SD 가정, 시행 간 분포는 정규 가정)
v5b = []
for (model, gpu), rows in T4.items():
    for (idx, req, rec, sd) in rows:
        slack = req - rec
        v5b.append({"model": model, "gpu": gpu, "index": idx, "slack_ms": round(slack, 1), "sd_ms": sd,
                    "z": round(slack / sd, 2), "normal_tail_P(rec>req)": float(f"{stats.norm.sf(slack / sd):.3g}")})
R["V5b_table4_tail_probability(normal_assumption)"] = v5b

# ---------------------------------------------------------------- V6 그림 1
fig1 = {"VLM_prefill_ms": 22.4, "AE_10_steps_ms": 76.7, "AE_1_step_ms": 7.8}
fig1["AE_ratio"] = round(76.7 / 7.8, 2)
fig1["TTFA_const_ms"] = round(22.4 + 76.7, 1)
fig1["TTFA_FASTER_ms"] = round(22.4 + 7.8, 1)
fig1["TTFA_ratio"] = round((22.4 + 76.7) / (22.4 + 7.8), 2)
fig1["table2_ttfa_ratio_range"] = [1.27, 3.09]
R["V6_figure1_times"] = fig1

# ---------------------------------------------------------------- V7 실로봇
Z96 = stats.norm.ppf(0.98)  # 96% 구간


def sd_range(mean, n, step):
    """점수가 step 간격 격자 {0, step, ..., 1}에 있을 때 평균 mean의 표본 SD 범위 (ddof=1)."""
    k = round(1 / step)
    total = mean * n / step
    tot_i = round(total)
    # 최소 분산: 인접한 두 값에 몰림. 최대 분산: 0과 1로 몰림.
    q = mean / step
    lo_i = math.floor(q)
    frac = q - lo_i
    var_min = frac * (1 - frac) * step ** 2
    var_max = mean * (1 - mean)
    f = n / (n - 1)
    return math.sqrt(var_min * f), math.sqrt(var_max * f)


TT = {  # 표 8, n=15, 점수 {0, .5, 1}
    "4090": {"Sync": (0.0, 0.0, 0.0), "Async": (0.200, 0.075, 0.325), "RTC": (0.533, 0.300, 0.767), "FASTER": (0.800, 0.667, 0.933)},
    "4060": {"Sync": (0.0, 0.0, 0.0), "Async": (0.200, 0.067, 0.333), "RTC": (0.300, 0.133, 0.500), "FASTER": (0.467, 0.333, 0.567)},
}
v7 = {"table_tennis_integrality(n=15)": [], "table_tennis_recovered_distributions": {}, "tests": []}
rng = np.random.default_rng(0)


def configs(n, mean, levels):
    """n회 시행에서 점수 수준(levels) 개수 조합 중 평균이 mean(±0.0006)인 것을 모두 나열 (levels 3개)."""
    out = []
    for n1 in range(n + 1):
        for nh in range(n - n1 + 1):
            n0 = n - n1 - nh
            m = (nh * 0.5 + n1) / n
            if abs(m - mean) < 6e-4:
                out.append((n0, nh, n1))
    return out


def boot_ci(sample, B=20000, lo=2.0, hi=98.0, seed=1):
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(sample), (B, len(sample)))
    means = np.asarray(sample)[idx].mean(axis=1)
    return float(np.percentile(means, lo)), float(np.percentile(means, hi))


recovered = {}
for gpu, rows in TT.items():
    for m, (mean, lo, hi) in rows.items():
        cfgs = configs(15, mean, 3)
        v7["table_tennis_integrality(n=15)"].append({"gpu": gpu, "method": m, "mean": mean,
                                                     "mean_x30": round(mean * 30, 2), "integer_ok": abs(mean * 30 - round(mean * 30)) < 0.02,
                                                     "n_configs(n0,nh,n1)": len(cfgs)})
        if m == "Sync":
            continue
        best = []
        for (n0, nh, n1) in cfgs:
            sample = [0.0] * n0 + [0.5] * nh + [1.0] * n1
            c_lo, c_hi = boot_ci(sample)
            err = max(abs(c_lo - lo), abs(c_hi - hi))
            best.append(((n0, nh, n1), round(c_lo, 3), round(c_hi, 3), round(err, 3)))
        best.sort(key=lambda x: x[3])
        recovered[(gpu, m)] = best
        v7["table_tennis_recovered_distributions"][f"{gpu}/{m}"] = {
            "reported_CI": (lo, hi), "closest(n0,n_half,n1;ciLo;ciHi;maxerr)": best[:3],
            "n_within_0.03": sum(1 for b in best if b[3] <= 0.03)}


def perm_p(a, b, B=20000, seed=3):
    r = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(B):
        r.shuffle(pool)
        if abs(pool[: len(a)].mean() - pool[len(a):].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (B + 1)


def sample_of(cfg):
    n0, nh, n1 = cfg
    return [0.0] * n0 + [0.5] * nh + [1.0] * n1


for gpu in ("4090", "4060"):
    for (x, y) in (("FASTER", "RTC"), ("FASTER", "Async"), ("RTC", "Async"), ("FASTER", "Sync")):
        if y == "Sync":
            sy_cfg = (15, 0, 0)
            sy_list = [sy_cfg]
        else:
            sy_list = [b[0] for b in recovered[(gpu, y)][:3]]
        sx_list = [b[0] for b in recovered[(gpu, x)][:3]]
        ps = []
        for cx in sx_list:
            for cy in sy_list:
                ps.append(perm_p(sample_of(cx), sample_of(cy), B=4000))
        p_best = perm_p(sample_of(sx_list[0]), sample_of(sy_list[0]), B=20000)
        v7["tests"].append({"table": "8", "gpu": gpu, "pair": f"{x} vs {y}", "n": 15,
                            "configs": (sx_list[0], sy_list[0]),
                            "perm_p_best_match_config": round(p_best, 4),
                            "perm_p_min..max_over_top3_configs": (round(min(ps), 4), round(max(ps), 4))})

# 표 9: Pick Beverage (n=35, 2 단계), Fold Towel (n=10, 4 단계)
T9 = {
    "pi05/PickBeverage": {"n": 35, "K": 2, "rows": {"Sync": (0.879, 0.786, 0.950, 13.0, 0.9), "Async": (0.957, 0.886, 1.000, 12.5, 1.2),
                                                   "RTC": (0.950, 0.879, 0.993, 11.9, 2.4), "FASTER": (0.957, 0.886, 1.000, 12.0, 0.9)}},
    "pi05/FoldTowel": {"n": 10, "K": 4, "rows": {"Sync": (0.788, 0.600, 0.925, 24.7, 0.5), "Async": (0.825, 0.613, 0.988, 24.0, 2.4),
                                                "RTC": (0.888, 0.700, 1.000, 20.7, 0.4), "FASTER": (0.963, 0.925, 1.000, 20.5, 0.4)}},
}
v7["table9"] = []
for task, spec in T9.items():
    n, K = spec["n"], spec["K"]
    step_total = 0.5 / (n * K)
    for m, (mean, lo, hi, dur, dsd) in spec["rows"].items():
        k = mean / step_total
        sd_implied = (hi - lo) / (2 * Z96) * math.sqrt(n)
        # 점수 격자: 시행당 점수 = K개 하위 단계 평균, 하위 점수 {0,.5,1} -> 격자 0.5/K
        smin, smax = sd_range(mean, n, 0.5 / K)
        v7["table9"].append({"task": task, "method": m, "mean": mean, "mean/step": round(k, 2),
                             "integer_ok(±0.1)": abs(k - round(k)) < 0.1,
                             "CI": (lo, hi), "SD_implied_by_CI": round(sd_implied, 3),
                             "SD_feasible_range": (round(smin, 3), round(smax, 3)),
                             "CI_clipped_at_1": hi >= 0.999,
                             "dur_mean": dur, "dur_sd": dsd})

# 쌍별 Welch 검정: CI에서 역산한 SD 사용 (구간이 1.0에서 잘린 칸은 SD를 과소 추정할 수 있어 가능 범위 최댓값도 함께)
v7["table9_tests"] = []
for task, spec in T9.items():
    n, K = spec["n"], spec["K"]
    rows = spec["rows"]
    for (x, y) in (("FASTER", "RTC"), ("FASTER", "Async"), ("FASTER", "Sync"), ("RTC", "Async")):
        mx, my = rows[x][0], rows[y][0]
        out = {}
        for tag in ("implied", "max_sd", "mid_sd"):
            sds = []
            for mname in (x, y):
                mean, lo, hi = rows[mname][:3]
                if tag == "implied":
                    sds.append((hi - lo) / (2 * Z96) * math.sqrt(n))
                else:
                    smin, smax = sd_range(mean, n, 0.5 / K)
                    sds.append(smax if tag == "max_sd" else 0.5 * (smin + smax))
            se = math.sqrt(sds[0] ** 2 / n + sds[1] ** 2 / n)
            t = (mx - my) / se
            dfree = 2 * n - 2
            out[tag] = round(2 * stats.t.sf(abs(t), dfree), 3)
        v7["table9_tests"].append({"task": task, "pair": f"{x} vs {y}", "mean_diff": round(mx - my, 3), "welch_p": out})

# 시간 비교: 표 9의 SD가 시행 간 SD라고 가정 (정의 없음)
v7["duration_tests(SD=trial-level, n_success=n assumed)"] = []
for task, spec in T9.items():
    n = spec["n"]
    rows = spec["rows"]
    for (x, y) in (("FASTER", "RTC"), ("RTC", "Sync"), ("FASTER", "Sync")):
        mx, sx = rows[x][3], rows[x][4]
        my, sy = rows[y][3], rows[y][4]
        se = math.sqrt(sx ** 2 / n + sy ** 2 / n)
        t = (mx - my) / se
        v7["duration_tests(SD=trial-level, n_success=n assumed)"].append(
            {"task": task, "pair": f"{x} vs {y}", "diff_s": round(mx - my, 2), "welch_p": float(f"{2 * stats.t.sf(abs(t), 2 * n - 2):.3g}")})
R["V7_real_robot"] = v7

# ---------------------------------------------------------------- V8 표 10
T10 = {
    "pi05": {"LIBERO": (98.8, 98.2, 98.0, 92.4, 96.9), "CALVIN": (94.2, 88.7, 85.7, 83.2, 79.5, 4.313)},
    "pi05+FASTER": {"LIBERO": (98.6, 97.8, 97.8, 91.6, 96.5), "CALVIN": (95.1, 89.1, 85.0, 81.9, 78.1, 4.292)},
    "xvla*": {"LIBERO": (97.8, 99.4, 97.8, 96.8, 98.0), "CALVIN": (95.7, 89.8, 82.4, 77.0, 70.2, 4.151)},
    "xvla+FASTER": {"LIBERO": (97.8, 99.4, 98.2, 93.0, 97.1), "CALVIN": (98.1, 91.4, 82.4, 72.9, 64.5, 4.093)},
}
v8 = {"rows": [], "libero_fisher(n=500/suite)": [], "calvin_len_test": []}
for k, d in T10.items():
    lib = d["LIBERO"]
    avg = sum(lib[:4]) / 4
    cal = d["CALVIN"]
    al = sum(cal[:5]) / 100
    v8["rows"].append({"method": k, "LIBERO_mean_calc": round(avg, 3), "LIBERO_mean_reported": lib[4],
                       "LIBERO_ok": abs(round(avg, 1) - lib[4]) < 0.051 or abs(avg - lib[4]) < 0.051,
                       "CALVIN_avg_len_calc": round(al, 4), "CALVIN_reported": cal[5], "CALVIN_ok": abs(al - cal[5]) < 0.0006,
                       "CALVIN_monotone": all(cal[i] >= cal[i + 1] for i in range(4)),
                       "LIBERO_counts_of_500": [round(x * 5, 1) for x in lib[:4]]})
for a, b in (("pi05", "pi05+FASTER"), ("xvla*", "xvla+FASTER")):
    for i, s in enumerate(("Spatial", "Object", "Goal", "10")):
        ka = round(T10[a]["LIBERO"][i] * 5)
        kb = round(T10[b]["LIBERO"][i] * 5)
        p = stats.fisher_exact([[ka, 500 - ka], [kb, 500 - kb]])[1]
        v8["libero_fisher(n=500/suite)"].append({"pair": f"{a} vs {b}", "suite": s, "succ": (ka, kb), "fisher_p": round(float(p), 4)})
    # 4개 스위트 합산 (n=2000)
    ka = sum(round(x * 5) for x in T10[a]["LIBERO"][:4])
    kb = sum(round(x * 5) for x in T10[b]["LIBERO"][:4])
    p = stats.fisher_exact([[ka, 2000 - ka], [kb, 2000 - kb]])[1]
    v8["libero_fisher(n=500/suite)"].append({"pair": f"{a} vs {b}", "suite": "all(2000)", "succ": (ka, kb), "fisher_p": round(float(p), 4)})


def calvin_len_sd(rates):
    """연쇄 길이 L의 분포 P(L>=k)=r_k (k=1..5)로부터 평균과 SD."""
    r = [1.0] + [x / 100 for x in rates] + [0.0]
    pk = [r[k] - r[k + 1] for k in range(6)]  # P(L=k)
    mean = sum(k * pk[k] for k in range(6))
    var = sum(((k - mean) ** 2) * pk[k] for k in range(6))
    return mean, math.sqrt(var), pk


for a, b in (("pi05", "pi05+FASTER"), ("xvla*", "xvla+FASTER")):
    ma, sa, _ = calvin_len_sd(T10[a]["CALVIN"][:5])
    mb, sb, _ = calvin_len_sd(T10[b]["CALVIN"][:5])
    n = 1000
    se = math.sqrt(sa ** 2 / n + sb ** 2 / n)
    z = (mb - ma) / se
    v8["calvin_len_test"].append({"pair": f"{a} vs {b}", "len_a": round(ma, 3), "len_b": round(mb, 3), "sd_a": round(sa, 3), "sd_b": round(sb, 3),
                                   "diff": round(mb - ma, 3), "se_unpaired(n=1000 chains)": round(se, 3), "z": round(z, 2),
                                   "p_two_sided": round(float(2 * stats.norm.sf(abs(z))), 3)})
v8["calvin_step_fisher(n=1000 chains)"] = []
for a, b in (("pi05", "pi05+FASTER"), ("xvla*", "xvla+FASTER")):
    for i in range(5):
        ka = round(T10[a]["CALVIN"][i] * 10)
        kb = round(T10[b]["CALVIN"][i] * 10)
        pv = stats.fisher_exact([[ka, 1000 - ka], [kb, 1000 - kb]])[1]
        v8["calvin_step_fisher(n=1000 chains)"].append({"pair": f"{a} vs {b}", "step": i + 1, "succ": (ka, kb), "diff_pp": round((kb - ka) / 10, 1), "fisher_p": round(float(pv), 4)})
R["V8_table10_sim"] = v8

# ---------------------------------------------------------------- V9 표 12, 13
T12 = {0.4: (96.7, 91.3, 82.5, 73.1, 63.5, 4.071), 0.5: (95.1, 88.4, 79.3, 69.6, 58.7, 3.911),
       0.6: (97.5, 89.5, 80.2, 71.2, 60.7, 3.991), 0.7: (98.1, 91.4, 82.4, 72.9, 64.5, 4.093),
       0.8: (95.9, 88.7, 79.7, 71.2, 61.5, 3.970), 0.9: (99.0, 88.1, 75.2, 70.3, 59.4, 3.921),
       1.0: (94.7, 84.0, 71.7, 61.3, 51.8, 3.635)}
T13 = {"baseline": (95.7, 89.8, 82.4, 77.0, 70.2, 4.151), 0.3: (93.7, 85.2, 76.0, 65.5, 55.2, 3.756),
       0.5: (98.1, 91.4, 82.4, 72.9, 64.5, 4.093), 0.7: (89.6, 76.7, 63.2, 50.8, 40.3, 3.206),
       1.0: (89.0, 74.7, 60.4, 49.0, 38.1, 3.112), "independent": (91.4, 82.6, 74.0, 64.6, 54.5, 3.671)}
v9 = {"table12": [], "table13": []}
for a, row in T12.items():
    s = sum(row[:5]) / 100
    v9["table12"].append({"alpha": a, "avg_len_calc": round(s, 4), "reported": row[5], "ok": abs(s - row[5]) < 0.0026,
                          "exact": abs(s - row[5]) < 0.0006,
                          "monotone": all(row[i] >= row[i + 1] for i in range(4))})
for k, row in T13.items():
    s = sum(row[:5]) / 100
    v9["table13"].append({"setting": k, "avg_len_calc": round(s, 4), "reported": row[5], "ok": abs(s - row[5]) < 0.0006,
                          "monotone": all(row[i] >= row[i + 1] for i in range(4))})
v9["alpha0.7_row_equals_p0.5_row_and_table10_xvla_FASTER"] = (T12[0.7] == T13[0.5] == T10["xvla+FASTER"]["CALVIN"])
vals = {a: r[5] for a, r in T12.items() if a != 1.0}
v9["max_diff_excluding_alpha1"] = round(max(vals.values()) - min(vals.values()), 3)
v9["alpha_best_in_table12"] = max(T12, key=lambda a: T12[a][5])
v9["text_default_alpha_for_xvla_calvin"] = 0.7
v9["baseline_minus_best_FASTER"] = round(4.151 - 4.093, 3)
# 4.093 대 α 별 값의 차 (같은 CALVIN 평가 집합 위에서 α를 고름)
sd_best = calvin_len_sd(T12[0.7][:5])[1]
v9["se_len_single_model(n=1000 chains)"] = round(sd_best / math.sqrt(1000), 3)
R["V9_ablations"] = v9

# ---------------------------------------------------------------- V10 Kinetix
T11 = {"Naive Async": 0.492, "BID": 0.553, "Inference-time RTC": 0.614, "Training-time RTC": 0.726, "REMAC": 0.779, "VLASH": 0.813, "FASTER": 0.869}
v10 = {"gaps": [], "assumptions": "2,048 rollouts 표기(F.3 E.2). 설정당(12 과제 전체 합 2048) 또는 과제당 2048 둘 다 계산"}
for k, p in T11.items():
    if k == "FASTER":
        continue
    for n_tot, tag in ((2048, "n=2048"), (2048 * 12, "n=2048x12")):
        k1 = round(T11["FASTER"] * n_tot)
        k2 = round(p * n_tot)
        pv = stats.fisher_exact([[k1, n_tot - k1], [k2, n_tot - k2]])[1]
        v10["gaps"].append({"vs": k, "diff": round(T11["FASTER"] - p, 3), "n": tag, "fisher_p": float(f"{pv:.3g}")})
v10["se_binomial_FASTER(n=2048)"] = round(math.sqrt(0.869 * 0.131 / 2048), 4)
v10["note_delay"] = "FASTER는 d=1, 기준선은 d=4 (표 11). 같은 d에서의 비교는 표에 없음."
R["V10_table11_kinetix"] = v10

# ---------------------------------------------------------------- V11 그림 11 (PDF 텍스트 좌표에서 읽은 값)
F11 = {"Pick Beverage": {"Sync": 0.293, "Async": 0.243, "RTC": 0.371, "FASTER": 0.336},
       "Fold Towel": {"Sync": 0.488, "Async": 0.313, "RTC": 0.338, "FASTER": 0.513}}
F11D = {"Pick Beverage": {"Sync": 11.4, "Async": 10.2, "RTC": 11.1, "FASTER": 9.9},
        "Fold Towel": {"Sync": 23.4, "Async": 21.7, "RTC": 22.5, "FASTER": 21.5}}
v11 = {"scores_X-VLA(read from PDF text positions)": F11, "durations_s": F11D,
       "FASTER_minus_RTC_score": {k: round(v["FASTER"] - v["RTC"], 3) for k, v in F11.items()},
       "FASTER_rank_in_score": {k: sorted(v, key=v.get, reverse=True).index("FASTER") + 1 for k, v in F11.items()}}
n_pick, n_fold = 35, 10
v11["integrality_pick(n=35,K=2)"] = {m: round(s / (0.5 / (35 * 2)), 2) for m, s in F11["Pick Beverage"].items()}
v11["integrality_fold(n=10,K=4)"] = {m: round(s / (0.5 / (10 * 4)), 2) for m, s in F11["Fold Towel"].items()}
R["V11_figure11_xvla"] = v11

# ---------------------------------------------------------------- 학습 일정 커버리지 (코드 vs 논문)
H = 50
a_ = 0.6
u0 = 0.9
cover = []
for i in (0, 1, 2, 5, 10, 20, 30, 49):
    u = (1 - (i / (H - 1)) ** a_) * u0
    cover.append({"i": i, "u_i": round(u, 4),
                  "P(tau_i>0 | HAS) rho~U(0,1)": round(1 - u, 4),
                  "P(tau_i>0 | HAS) rho~Beta(1.5,1)": round(1 - u ** 1.5, 4)})
R["V12_training_coverage"] = {"H": H, "alpha": a_, "u0": u0, "rows": cover,
                              "note": "논문 식 (1)과 알고리즘 1은 rho~U(0,1), 공개 코드(compute_loss)는 Beta(1.5,1)*0.999+0.001"}

# ---------------------------------------------------------------- V13 정확히 tau = 0인 토큰 비율과 손실 하한
def zero_tau_fraction(dist, p, dmax_exclusive, H=50, alpha=0.6, u0=0.9, n=400000, seed=0):
    """손실에 들어가는(접두 제외) 토큰 중 국소 시간이 정확히 0인 비율. 이런 토큰은 입력이 정답이고
    목표 eps - A의 eps를 입력에서 알 수 없으므로 단위 분산 노이즈 목표의 손실이 최소 1로 남는다(차원마다)."""
    r = np.random.default_rng(seed)
    d = r.integers(0, dmax_exclusive, n)
    rho = (r.beta(1.5, 1.0, n) * 0.999 + 0.001) if dist == "beta" else r.uniform(0, 1, n)
    i = np.arange(H)[None, :]
    iv = np.maximum(i - d[:, None], 0)
    u = (1 - (iv / np.maximum(H - 1 - d, 1)[:, None]) ** alpha) * u0
    tau_has = np.clip((rho[:, None] - u) / (1 - u), 0, 1)
    use = r.random(n) < p
    tau = np.where(use[:, None], tau_has, rho[:, None])
    valid = i >= d[:, None]
    return float(((tau <= 0) & valid).sum() / valid.sum())


R["V13_exact_zero_tau_fraction"] = {
    "setting": "H=50, alpha=0.6, u0=0.9, p=0.5",
    "code(Beta(1.5,1), d in 0..9)": round(zero_tau_fraction("beta", 0.5, 10), 4),
    "paper(U(0,1), d in 0..10)": round(zero_tau_fraction("uniform", 0.5, 11), 4),
    "p=1.0 code": round(zero_tau_fraction("beta", 1.0, 10), 4),
    "p=0 (RTC baseline) code": round(zero_tau_fraction("beta", 0.0, 10), 4),
    "note": "정확히 tau=0인 토큰의 손실은 eps의 분산(1) 아래로 내려갈 수 없다. 손실 하한 ~ 이 비율 (차원 평균 손실, eps ~ N(0, I))",
}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("wrote", OUT)
