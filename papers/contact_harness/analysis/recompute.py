"""Contact Harness (arXiv:2611.29377 v1) 표와 본문 수치를 다시 계산한다.

실행: python3 analysis/recompute.py   (수 초, numpy와 scipy만 씀)
출력: analysis/recompute_results.json 과 표준 출력.

검사 번호
  V1–V13  산술 재계산 (합계, 평균, 반올림 가능 구간, 표 사이 일치)
  K1–K9   통계 (Wilson 구간, Fisher 정확 검정, Holm 보정)
입력은 논문 표에서 옮긴 값이다. 시행 수는 표에 적힌 10회, 150회 등이며, 가정한 값은 이름에 assumed를 붙였다.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fisher(k1, n1, k2, n2):
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def interval_mean_ok(values, reported, decimals):
    """표 값이 소수 decimals 자리로 반올림된 값이라면, 평균이 reported로 반올림될 수 있는가."""
    half = 0.5 * 10 ** (-decimals)
    lo, hi = np.mean(values) - half, np.mean(values) + half
    rh = 0.5 * 10 ** (-decimals)
    return bool(lo <= reported + rh and hi >= reported - rh), float(np.mean(values))


# ---------------------------------------------------------------- 표 1 (Rokae 커넥터)
conn = ["TS Phone Plug", "Three-Pin Power Plug", "Two-Pin Power Plug", "IEC C13", "USB-A",
        "Ethernet", "USB-C", "Earphone Plug", "Lightning", "4-Pin Connector",
        "USB-B", "VGA", "Mini DisplayPort", "DisplayPort", "Micro USB"]
level = [1] * 5 + [2] * 5 + [3] * 5
succ = [10, 10, 10, 10, 10, 9, 10, 10, 9, 9, 8, 9, 7, 8, 7]
time1 = [291, 336, 335, 315, 365, 273, 366, 489, 502, 408, 474, 313, 301, 417, 482]
dec1 = [19.2, 18.5, 19.4, 19.3, 20.4, 17.7, 25.1, 23.8, 24.5, 25.7, 29.3, 25.3, 22.6, 24.9, 30.1]
force1 = [15.7, 22.5, 23.9, 23.5, 18.4, 15.0, 17.6, 18.6, 18.8, 19.9, 23.2, 24.0, 20.2, 20.4, 17.6]
think1 = [89.9, 91.6, 91.5, 90.5, 92.1, 91.1, 89.7, 91.6, 92.4, 91.1, 91.3, 89.6, 83.4, 91.3, 88.4]
# 표의 열 순서: 난이도 2 = Ethernet, USB-C, Earphone, Lightning, 4-Pin; 난이도 3 = USB-B, VGA, Mini DP, DP, Micro USB
# Table 1의 값 열은 위 순서이다(그림 판독으로 확인한 페이지 6의 표). 실패 횟수 14 = 부록 D.1과 대조한다.
tot = sum(succ)
R["V1"] = {"total_success": tot, "total_trials": 150, "rate": tot / 150,
           "paper": "136/150 = 90.7%", "match": tot == 136}
levels = {}
for L in (1, 2, 3):
    k = sum(s for s, l in zip(succ, level) if l == L)
    levels[L] = {"k": k, "n": 50, "rate": k / 50}
R["V1"]["levels"] = levels
R["V1"]["paper_levels"] = "100%, 94%, 78%"
fails = {c: 10 - s for c, s in zip(conn, succ) if s < 10}
d1 = {"Mini DisplayPort": 3, "Micro USB": 3, "USB-B": 2, "DisplayPort": 2, "Ethernet": 1,
      "Lightning": 1, "4-Pin Connector": 1, "VGA": 1}
R["V1"]["fail_by_connector"] = fails
R["V1"]["D1_text_match"] = fails == d1
R["V1"]["fail_total"] = sum(fails.values())

# V2: 평균 열 (연결자별 평균의 단순 평균)
rep = {"time": 378, "dec": 23.1, "force": 20.0, "think": 90.4}
w = np.array(succ, float)
V2 = {}
for name, vals, dec in (("time", time1, 0), ("dec", dec1, 1), ("force", force1, 1), ("think", think1, 1)):
    ok, m = interval_mean_ok(vals, rep[name], dec)
    wm = float(np.average(vals, weights=w))
    V2[name] = {"unweighted_mean": m, "success_weighted_mean": wm, "paper": rep[name], "feasible": ok}
R["V2"] = V2

# V3: 표 1 아래 블록
other = ["Rokae wiping", "Rokae writing", "Franka insertion", "Franka peeling", "Franka pivoting", "Franka stacking",
         "Franka PnP"]
o_time = [308, 413, 203, 227, 266, 284, 357]
o_dec = [25.5, 42.6, 15.1, 13.6, 30.0, 15.3, 18.1]
o_force = [15.5, 10.8, 18.4, 14.2, 17.1, 11.2, 7.5]
o_think = [56.2, 70.5, 82.5, 82.0, 70.9, 75.3, 75.1]
V3 = {}
for name, vals, rp, dec in (("time", o_time, (360, 267, 294), 0), ("dec", o_dec, (34.1, 18.4, 22.9), 1),
                            ("force", o_force, (13.2, 13.7, 13.5), 1), ("think", o_think, (63.4, 77.2, 73.2), 1)):
    a = interval_mean_ok(vals[:2], rp[0], dec)
    b = interval_mean_ok(vals[2:], rp[1], dec)
    c = interval_mean_ok(vals, rp[2], dec)
    V3[name] = {"rokae": [a[1], rp[0], a[0]], "franka": [b[1], rp[1], b[0]], "all7": [c[1], rp[2], c[0]]}
R["V3"] = V3
R["V3"]["success"] = "20/20 + 50/50 = 70/70"

# V4: 표 2, 표 3
t2 = {"conn": ["IEC", "Earphone", "USB-A"], "succ": [10, 9, 10], "time": [377, 269, 200],
      "dec": [26.9, 19.4, 19.0], "force": [25.4, 20.7, 24.5], "think": [87.2, 86.1, 82.5]}
rep2 = {"time": 282, "dec": 21.8, "force": 23.5, "think": 85.3}
V4 = {"succ": sum(t2["succ"])}
for k_, dec in (("time", 0), ("dec", 1), ("force", 1), ("think", 1)):
    ok, m = interval_mean_ok(t2[k_], rep2[k_], dec)
    V4[k_] = [m, rep2[k_], ok]
R["V4"] = V4
t3 = {"time": [315, 183, 96, 147], "dec": [19.3, 17.9, 10.4, 12.3], "think": [90.5, 85.8, 83.1, 79.7]}
R["V5"] = {"speed_test_mean_time_3tests": float(np.mean(t3["time"][1:])), "paper_site": 142,
           "speed_test_mean_dec_3tests": float(np.mean(t3["dec"][1:])), "paper_site_dec": 13.5,
           "IEC_E1_equals_table1_IEC": (t3["time"][0], t3["dec"][0], t3["think"][0]) == (315, 19.3, 90.5),
           "think_mean_4": float(np.mean(t3["think"]))}
R["V5"]["total_real_trials"] = 150 + 20 + 50 + 30 + 30
R["V5"]["project_page_total"] = 280

# ---------------------------------------------------------------- 시뮬 (표 4, S3, S4, S5)
tasks = ["Place", "Stack", "Insert", "Wipe", "Write", "Pivot"]
T4 = {  # 성공 횟수 (표 4)
    "CaP-X": [5, 3, 1, 4, 1, 0], "CaP-X + w.cam": [2, 1, 0, 6, 1, 0], "CaP-X + our prompt skill": [0] * 6,
    "GenCHiP (goal only)": [9, 8, 0, 1, 2, 0], "GenCHiP + our prompt skill": [5, 5, 0, 0, 0, 0],
    "pi0.5": [5, 6, 0, 3, 5, 9], "pi0.5 + force": [8, 6, 1, 4, 8, 10], "ForceVLA": [10, 8, 2, 6, 6, 9],
    "CompliantVLA": [9, 6, 0, 3, 0, 8], "Show-Harness": [9, 1, 0, 0, 0, 0],
    "Contact Harness (Astra)": [10, 10, 8, 10, 10, 10], "Contact Harness (Fable 5.1)": [10, 10, 9, 10, 10, 10],
    "Contact Harness (Fable 5.2)": [10, 10, 9, 10, 10, 10]}
T4_rep = {"CaP-X": 23.3, "CaP-X + w.cam": 16.7, "CaP-X + our prompt skill": 0.0, "GenCHiP (goal only)": 33.3,
          "GenCHiP + our prompt skill": 16.7, "pi0.5": 46.7, "pi0.5 + force": 61.7, "ForceVLA": 68.3,
          "CompliantVLA": 43.3, "Show-Harness": 16.7, "Contact Harness (Astra)": 96.7,
          "Contact Harness (Fable 5.1)": 98.3, "Contact Harness (Fable 5.2)": 98.3}
V6s = {}
for m, v in T4.items():
    pct = 100 * sum(v) / 60
    V6s[m] = {"k": sum(v), "pct": round(pct, 1), "paper": T4_rep[m], "match": abs(pct - T4_rep[m]) < 0.05}
R["V6_success"] = V6s

# 부록 표 S3(Contact Harness)와 S4(기준선): (성공, 시간, 결정, 힘)
NA = None
S = {
    "CaP-X": [(5, 375, 6.4, 58.0), (3, 722, 8.0, 48.7), (1, 380, 12.0, 56.0), (4, 1199, 7.2, 28.3), (1, 205, 6.0, 10.0),
              (0, NA, NA, 106.0)],
    "CaP-X + w.cam": [(2, 339, 11.5, 177.0), (1, 274, 8.0, 400.0), (0, NA, NA, 51.9), (6, 855, 4.3, 31.1),
                      (1, 364, 6.0, 16.1), (0, NA, NA, 146.8)],
    "CaP-X + our prompt skill": [(0, NA, NA, 22.5), (0, NA, NA, 45.6), (0, NA, NA, 11.9), (0, NA, NA, 0.0),
                                 (0, NA, NA, 7.0), (0, NA, NA, 83.1)],
    "GenCHiP (goal only)": [(9, 80, 1.0, 13.4), (8, 64, 1.0, 7.6), (0, NA, NA, 4.6), (1, 211, 1.0, 17.5),
                            (2, 1258, 1.0, 14.6), (0, NA, NA, 8.4)],
    "GenCHiP + our prompt skill": [(5, 100, 1.0, 5.9), (5, 87, 1.0, 7.4), (0, NA, NA, 1.5), (0, NA, NA, 14.9),
                                   (0, NA, NA, 10.2), (0, NA, NA, 4.0)],
    "Show-Harness": [(9, 714, 50.7, 15.6), (1, 1098, 64.0, 13.9), (0, NA, NA, 21.2), (0, NA, NA, 3.0),
                     (0, NA, NA, 2.8), (0, NA, NA, 1.1)],
    "Contact Harness (Astra)": [(10, 315, 27.1, 3.5), (10, 350, 28.7, 1.7), (8, 388, 22.6, 20.9), (10, 179, 10.4, 9.5),
                                (10, 479, 37.1, 2.0), (10, 422, 42.5, 6.4)],
    "Contact Harness (Fable 5.1)": [(10, 383, 12.9, 4.9), (10, 313, 12.0, 2.4), (9, 703, 21.6, 20.8),
                                    (10, 362, 13.2, 9.3), (10, 400, 13.9, 2.7), (10, 416, 15.2, 7.0)],
    "Contact Harness (Fable 5.2)": [(10, 337, 12.6, 3.8), (10, 326, 11.7, 2.3), (9, 676, 17.7, 20.9),
                                    (10, 266, 10.9, 9.5), (10, 451, 15.3, 2.7), (10, 557, 16.0, 6.4)],
}
T4_cols = {  # 표 4의 Time*, Dec.*, Force
    "CaP-X": (669, 8.4, 51.2), "CaP-X + w.cam": (489, 7.9, 137.2), "CaP-X + our prompt skill": (None, None, 28.4),
    "GenCHiP (goal only)": (118, 1.0, 11.0), "GenCHiP + our prompt skill": (94, 1.0, 7.3),
    "Show-Harness": (906, 57.3, 9.6), "Contact Harness (Astra)": (331, 26.3, 7.3),
    "Contact Harness (Fable 5.1)": (436, 15.0, 7.8), "Contact Harness (Fable 5.2)": (432, 13.8, 7.6)}
V6 = {}
for m, rows in S.items():
    ks = [r[0] for r in rows]
    consistent_k = ks == T4[m]
    ex = [r for r, t in zip(rows, tasks) if t != "Write" and r[0] > 0]
    tm = np.mean([r[1] for r in ex]) if ex else None
    dc = np.mean([r[2] for r in ex]) if ex else None
    fo = np.mean([r[3] for r in rows])
    rp = T4_cols[m]
    # 시간은 정수 반올림, 결정과 힘은 소수 1자리 반올림 (각 열에서 가능한 구간으로 검사)
    def feas(vals, rep, dec):
        if rep is None:
            return vals is None
        return interval_mean_ok(vals, rep, dec)[0]
    V6[m] = {"success_counts_equal_table4": consistent_k,
             "time_star": [None if tm is None else round(float(tm), 1), rp[0]],
             "time_ok": feas([r[1] for r in ex] if ex else None, rp[0], 0),
             "dec_star": [None if dc is None else round(float(dc), 2), rp[1]],
             "dec_ok": feas([r[2] for r in ex] if ex else None, rp[1], 1),
             "force": [round(float(fo), 2), rp[2]],
             "force_ok": feas([r[3] for r in rows], rp[2], 1)}
R["V6_columns"] = V6
R["V6_baseline_text"] = {
    "CaP-X contact4": sum(T4["CaP-X"][2:]) / 40 * 100, "GenCHiP contact4": sum(T4["GenCHiP (goal only)"][2:]) / 40 * 100,
    "paper": "15.0%, 7.5%"}

# 표 5와 표 S5
S5 = {
    "full": [(8, 388, 22.6, 20.9), (10, 179, 10.4, 9.5), (10, 479, 37.1, 2.0), (10, 422, 42.5, 6.4)],
    "w/o force": [(7, 491, 28.6, 14.8), (7, 194, 9.1, 9.3), (9, 446, 36.0, 2.8), (10, 338, 32.1, 7.3)],
    "w/o skills": [(0, NA, NA, 7.0), (0, NA, NA, 5.1), (9, 287, 12.8, 2.3), (8, 155, 11.8, 8.0)],
    "w/o compliance": [(0, NA, NA, 86.6), (9, 188, 12.6, 12.1), (10, 356, 34.1, 5.3), (6, 294, 36.5, 10.2)],
}
T5 = {"full": (95.0, 367, 28.2, 9.7), "w/o force": (82.5, 367, 26.5, 8.5), "w/o skills": (42.5, 221, 12.3, 5.6),
      "w/o compliance": (62.5, 279, 27.7, 28.6)}
V7 = {}
for m, rows in S5.items():
    succ_pct = 100 * sum(r[0] for r in rows) / 40
    ex = [r for r in rows if r[0] > 0]
    V7[m] = {"succ": [round(succ_pct, 1), T5[m][0]],
             "time_ok": interval_mean_ok([r[1] for r in ex], T5[m][1], 0),
             "dec_ok": interval_mean_ok([r[2] for r in ex], T5[m][2], 1),
             "force_ok": interval_mean_ok([r[3] for r in rows], T5[m][3], 1)}
R["V7"] = V7
# 표 5 full 행은 표 S3 Astra의 Write 제외가 아닌 4개 접촉 과제 평균이다 (표 4의 Time*와 정의가 다르다)
R["V8"] = {
    "S5_full_equals_S3_astra": [r for r in S5["full"]] == [S["Contact Harness (Astra)"][i] for i in (2, 3, 4, 5)],
    "table5_full_time_includes_write": True,
    "note": "표 4 Time*는 Write 제외 5과제, 표 5 Time은 Insert·Wipe·Write·Pivot 4과제"}
R["V8"]["wipe_ablation_force_text"] = {
    "paper_text": "w/o compliance: Wipe still succeeds, average peak force nearly 30 N vs 9.7 N",
    "table5_mean_over_4_tasks": 28.6, "wipe_force_only": [12.1, 9.5],
    "insert_force": 86.6}

# 표 S8 토큰
S8 = {"CaP-X": (0.19, 14), "CaP-X + w.cam": (0.20, 10), "GenCHiP (goal only)": (0.009, 20),
      "GenCHiP + our prompt skill": (0.010, 10), "Show-Harness": (0.62, 10),
      "Contact Harness (Astra)": (1.49, 58), "Contact Harness (Fable 5.1)": (1.90, 59),
      "Contact Harness (Fable 5.2)": (1.83, 59)}
S8_rep = {"CaP-X": 0.82, "CaP-X + w.cam": 1.19, "GenCHiP (goal only)": 0.027, "GenCHiP + our prompt skill": 0.059,
          "Show-Harness": 3.74, "Contact Harness (Astra)": 1.55, "Contact Harness (Fable 5.1)": 1.93,
          "Contact Harness (Fable 5.2)": 1.86}
V9 = {}
for m, (pr, k) in S8.items():
    # 표 4 성공 횟수 k와 6과제 평균 per run에서 per success = 60*per_run/k (과제별 평균과 전체 평균이 같다고 가정: 모든 과제 10회)
    calc = 60 * pr / k
    V9[m] = {"calc": round(calc, 3), "paper": S8_rep[m], "rel_diff_pct": round(100 * (calc / S8_rep[m] - 1), 1)}
R["V9"] = V9

# 부록 D.2와 G.1: 정수 가능성
fig_s3 = {"Approach": (2.0, [1.0, 1.0, 0.5, 0.5]), "Surface": (7.6, [1.0, 1.0, 0.92, 0.92]),
          "Alignment": (7.0, [1.0, 1.0, 1.0, 1.0]), "Release": (3.8, [1.0, 0.92, 0.26, 0.26])}
V10 = {}
for ph, (per_trial, shares) in fig_s3.items():
    n_dec = round(per_trial * 10)  # 10회 시행의 결정 수 합
    V10[ph] = {"decisions_total_10_trials": n_dec,
               "share_feasible": {s: [round(k / n_dec, 3) for k in range(n_dec + 1) if abs(k / n_dec - s) < 0.005][:2]
                                  for s in set(shares)}}
V10["sum_per_trial"] = 2.0 + 7.6 + 7.0 + 3.8
V10["surface_plus_alignment_share"] = (7.6 + 7.0) / 20.4
R["V10"] = V10

# 84.7% (표 1–3 Think. 평균)
c = {}
c["table1_upper_mean15"] = float(np.mean(think1))
c["table1_all22_unweighted"] = float(np.mean(think1 + o_think))
c["tables123_all_columns"] = float(np.mean(think1 + o_think + t2["think"] + t3["think"]))
c["tables123_all_without_IEC_E1_dup"] = float(np.mean(think1 + o_think + t2["think"] + t3["think"][1:]))
c["mean_of_table_means(90.4,73.2,85.3,84.8)"] = float(np.mean([90.4, 73.2, 85.3, np.mean(t3["think"])]))
c["time_weighted_table1_upper"] = float(np.average(think1, weights=np.array(time1) * np.array(succ)))
c["paper"] = 84.7
c["one_over_remaining_share"] = 1 / (1 - 0.847)
R["V11"] = c

# 본문 주장 한 줄 검사
R["V12"] = {
    "mean_decisions_per_trial_unweighted": float(np.mean(dec1)),
    "easy_100_medium_94_hard_78_ok": [levels[1]["rate"], levels[2]["rate"], levels[3]["rate"]],
    "real_total_28_0_trials": R["V5"]["total_real_trials"],
    "Fable_decisions_fewer_except_Wipe": {
        t: [S["Contact Harness (Astra)"][i][2], S["Contact Harness (Fable 5.1)"][i][2], S["Contact Harness (Fable 5.2)"][i][2]]
        for i, t in enumerate(tasks)},
    "Fable_time_shorter_than_Astra_tasks": [t for i, t in enumerate(tasks)
                                            if S["Contact Harness (Fable 5.1)"][i][1] < S["Contact Harness (Astra)"][i][1]],
    "GenCHiP_prompt_aborts_vs_failures": {"Place": (6, 10 - 5), "Stack": (5, 10 - 5), "Insert": (7, 10), "Write": (4, 10),
                                           "Pivot": (1, 10), "Wipe": (0, 10)}}
R["V13"] = {
    "sim_press_fit_N": 15, "soft_limit_search_N": 10, "soft_limit_insert_N": 20,
    "table5_force_criteria_note": "표 5의 성공은 힘 조건 포함, 표 4의 성공은 과제 조건만(부록 E.2)",
    "wipe_ablation_markers_with_force": "S5: w/o skills Wipe 0/10 under force criteria but 10/10 under task criterion (E.7)"}

# ---------------------------------------------------------------- 통계
K = {}
# K1: Wilson 구간
cases = {"real_insertion_136_150": (136, 150), "easy_50_50": (50, 50), "medium_47_50": (47, 50), "hard_39_50": (39, 50),
         "real_PC_29_30": (29, 30), "speed_30_30": (30, 30), "other_real_Rokae_20_20": (20, 20),
         "other_real_Franka_50_50": (50, 50), "four_real_contact_tasks_40_40": (40, 40),
         "all_real_70_70": (70, 70), "sim_astra_58_60": (58, 60), "sim_insert_astra_8_10": (8, 10),
         "sim_ForceVLA_41_60": (41, 60), "sim_pi_half_force_37_60": (37, 60)}
K["K1_wilson95"] = {n: {"k": k, "n": m, "rate": round(k / m, 4), "lo": round(wilson(k, m)[0], 4),
                        "hi": round(wilson(k, m)[1], 4)} for n, (k, m) in cases.items()}
K["K1_rule_of_three_upper_failure"] = {"n=20": 3 / 20, "n=40": 3 / 40, "n=70": 3 / 70}
# K2: 난이도 사이
K["K2_easy_vs_hard"] = {"fisher_p": fisher(50, 50, 39, 50)}
K["K2_easy_vs_medium"] = {"fisher_p": fisher(50, 50, 47, 50)}
K["K2_medium_vs_hard"] = {"fisher_p": fisher(47, 50, 39, 50)}
# K3: 시뮬 Contact Harness(Astra) 대 기준선 (60회 풀링, 시드 짝 정보 없음 → 비짝 Fisher)
base_names = [m for m in T4 if not m.startswith("Contact Harness")]
pooled = []
for m in base_names:
    p = fisher(58, 60, sum(T4[m]), 60)
    pooled.append(p)
adj = holm(pooled)
K["K3_astra_vs_baselines_pooled60"] = {m: {"k": sum(T4[m]), "fisher_p": p, "holm_p": a}
                                       for m, p, a in zip(base_names, pooled, adj)}
# K4: 과제별 Astra 대 최고 기준선
best = {}
for i, t in enumerate(tasks):
    bm = max(base_names, key=lambda m: T4[m][i])
    best[t] = {"astra": T4["Contact Harness (Astra)"][i], "best_baseline": bm, "best_k": T4[bm][i],
               "fisher_p": fisher(T4["Contact Harness (Astra)"][i], 10, T4[bm][i], 10)}
ps = [best[t]["fisher_p"] for t in tasks]
for t, a in zip(tasks, holm(ps)):
    best[t]["holm_p"] = a
K["K4_per_task_vs_best_baseline"] = best
# K5: 접촉 4과제(Insert, Wipe, Write, Pivot) 40회 풀링
cp = {}
for m in base_names:
    cp[m] = fisher(38, 40, sum(T4[m][2:]), 40)
K["K5_contact4_pooled40_astra_vs"] = {m: {"k": sum(T4[m][2:]), "fisher_p": p} for m, p in cp.items()}
# K6: 에이전트 모델 사이
K["K6_insert_astra8_vs_fable9"] = {"fisher_p": fisher(8, 10, 9, 10)}
# K7: 절제 (표 5, 과제당 10회)
ab = {}
k_full = [r[0] for r in S5["full"]]
for m in ("w/o force", "w/o skills", "w/o compliance"):
    k_m = [r[0] for r in S5[m]]
    ab[m] = {"pooled": {"full": sum(k_full), "ablated": sum(k_m), "fisher_p": fisher(sum(k_full), 40, sum(k_m), 40)},
             "per_task": {t: {"full": a, "ablated": b, "fisher_p": fisher(a, 10, b, 10)}
                          for t, a, b in zip(["Insert", "Wipe", "Write", "Pivot"], k_full, k_m)}}
K["K7_ablation"] = ab
# K8: 삽입 단계 기전 (본문: 전체 8회 성공 중 7회가 정렬 단계, 힘 관측 없음 7회 성공 중 0회)
K["K8_insert_phase_mechanism"] = {"full_alignment_7_of_8_vs_nofore_0_of_7": fisher(7, 8, 0, 7)}
# K9: 반복 시행 수 민감도: 실로봇 90.7%가 시도 수 150에서 어느 정도의 불확실성인지
K["K9_real_insertion_per_connector_wilson"] = {
    c: {"k": s, "n": 10, "lo": round(wilson(s, 10)[0], 3), "hi": round(wilson(s, 10)[1], 3)}
    for c, s in zip(conn, succ)}
# 난이도 3 평균 오차 (연결자 사이 이질성이 있으면 이항 구간이 좁다는 점에 주의)
R["K"] = K

# 전체 연결자 사이 이질성: 15개 연결자 성공 확률이 같다는 귀무가설의 카이제곱 (전체 p = 136/150)
from scipy.stats import chi2
p0 = 136 / 150
chi = sum((s - 10 * p0) ** 2 / (10 * p0 * (1 - p0)) for s in succ)
R["K"]["K9_heterogeneity_chi2_15conn"] = {"chi2": chi, "df": 14, "p": float(chi2.sf(chi, 14))}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def show(title, obj):
    print("==", title)
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=float))


for key in ("V1", "V2", "V3", "V4", "V5", "V6_success", "V6_columns", "V6_baseline_text", "V7", "V8", "V9", "V10", "V11",
            "V12", "V13", "K"):
    show(key, R[key])
