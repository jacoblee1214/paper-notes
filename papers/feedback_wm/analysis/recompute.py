"""Feedback World Model (arXiv:2605.15705 v2) 표·본문 수치 재계산.

원문 값은 paper/paper.txt(v2)에서 옮겼다. 실행: python analysis/recompute.py
결과: analysis/recompute_results.json
시행 수는 논문·코드에서 확인한 값만 쓰고, 가정한 값은 결과 JSON의 'assumption' 칸에 적는다.
"""
import json
import math
import os
from itertools import product

import numpy as np
from scipy.stats import fisher_exact, norm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "recompute_results.json")


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def feasible_k(rate, n, digits=2):
    """rate를 소수 digits자리로 반올림해 낼 수 있는 성공 횟수 k 목록."""
    tol = 0.5 * 10 ** (-digits) + 1e-9
    return [k for k in range(n + 1) if abs(k / n - rate) <= tol]


def cmh(tables):
    """2x2 표 목록 [[a,b],[c,d]] (행: 방법, 열: 성공/실패)에 대한 CMH 검정(연속성 보정 없음)."""
    num, var = 0.0, 0.0
    for (a, b), (c, d) in tables:
        n = a + b + c + d
        r1, c1 = a + b, a + c
        e = r1 * c1 / n
        v = r1 * (c + d) * c1 * (b + d) / (n * n * (n - 1)) if n > 1 else 0
        num += a - e
        var += v
    chi = num * num / var
    p = 2 * (1 - norm.cdf(math.sqrt(chi)))
    return chi, p


res = {}

# ---------------------------------------------------------------- 표 5 (그림 3) 잠재 예측 MSE (x1e3)
t5 = {
    "Square": (50, 16.246, 15.472, 4.333),
    "Tool-Hang": (50, 8.399, 10.295, 5.373),
    "Transport": (50, 16.248, 13.160, 10.432),
    "Kitchen-S3": (44, 15.676, 17.510, 13.400),
    "Kitchen-S6": (42, 11.999, 11.698, 8.959),
    "Kitchen-S8": (34, 10.189, 9.514, 8.553),
    "LivingRoom-S6": (42, 20.212, 18.044, 15.831),
    "Peach-P&P": (20, 2.177, None, 0.754),
    "Drawer-Open": (20, 1.309, None, 0.309),
}
red = {}
for k, (n, b, r, f) in t5.items():
    red[k] = {
        "n_episodes": n,
        "feedback_vs_base_pct": round(100 * (b - f) / b, 2),
        "rollout_vs_base_pct": None if r is None else round(100 * (b - r) / b, 2),
    }
sim = ["Square", "Tool-Hang", "Transport", "Kitchen-S3", "Kitchen-S6", "Kitchen-S8", "LivingRoom-S6"]
lib = sim[3:]
vals = [red[k]["feedback_vs_base_pct"] for k in red]
res["table5_mse_reduction"] = {
    "per_task": red,
    "max_task": max(red, key=lambda k: red[k]["feedback_vs_base_pct"]),
    "mean_all9_pct": round(float(np.mean(vals)), 2),
    "median_all9_pct": round(float(np.median(vals)), 2),
    "mean_sim7_pct": round(float(np.mean([red[k]["feedback_vs_base_pct"] for k in sim])), 2),
    "mean_libero4_pct": round(float(np.mean([red[k]["feedback_vs_base_pct"] for k in lib])), 2),
    "min_task": min(red, key=lambda k: red[k]["feedback_vs_base_pct"]),
    "note": "본문 73.3%(Square), 65.4%/76.4%(Peach/Drawer) 재현. 표 3 로봇 초기 상태 MSE 감소 19.4%는 LIBERO 4과제 감소율의 단순 평균과 같다.",
}

# ---------------------------------------------------------------- 표 1 성공률
t1_cols = ["Base", "Mixed BC", "Filtered BC", "Std. Guid.", "Rollout Guid.", "Ours"]
t1 = {
    "Square": [0.36, 0.08, 0.12, 0.40, 0.44, 0.46],
    "Tool-Hang": [0.27, 0.22, 0.22, 0.22, 0.31, 0.36],
    "Transport": [0.34, 0.26, 0.36, 0.46, 0.52, 0.60],
    "Kitchen-S3": [0.55, 0.57, 0.70, 0.61, 0.50, 0.68],
    "Kitchen-S6": [0.45, 0.48, 0.54, 0.48, 0.50, 0.55],
    "Kitchen-S8": [0.59, 0.42, 0.35, 0.62, 0.62, 0.65],
    "LR-S6": [0.26, 0.24, 0.24, 0.21, 0.24, 0.36],
}
t1_avg_reported = [0.40, 0.32, 0.36, 0.43, 0.45, 0.52]
n_task = {"Square": 50, "Tool-Hang": 50, "Transport": 50, "Kitchen-S3": 44, "Kitchen-S6": 42, "Kitchen-S8": 34, "LR-S6": 42}
avg = [round(float(np.mean([t1[t][j] for t in t1])), 4) for j in range(6)]
res["table1_average"] = {
    "recomputed": dict(zip(t1_cols, avg)),
    "reported": dict(zip(t1_cols, t1_avg_reported)),
    "ours_over_base_relative": round(avg[5] / avg[0] - 1, 4),
    "note": "v1 초록의 'OOD 성공률 30% 향상'은 평균 0.5229/0.4029-1=0.298(상대 향상)이다. v2 초록에서는 빠졌다.",
}
# 정수 가능성: Robomimic n=50 (configs/eval n_test: 50), LIBERO n=변형 수(한 변형 한 에피소드)
feas = {}
for t, row in t1.items():
    n = n_task[t]
    feas[t] = {c: (len(feasible_k(r, n)) > 0) for c, r in zip(t1_cols, row)}
bad = {t: [c for c, ok in v.items() if not ok] for t, v in feas.items() if not all(v.values())}
# Tool-Hang 값들이 가능한 n
th_ok_n = [n for n in range(20, 201) if all(feasible_k(r, n) for r in t1["Tool-Hang"] + [0.32])]
res["table1_integer_check"] = {
    "assumption": "Robomimic n=50(코드 configs/eval n_test=50, 표 5 n=50), LIBERO n=변형 수 44/42/34/42(부록 C, eval_libero_plus.py 한 변형 한 에피소드)",
    "not_attainable": bad,
    "tool_hang_compatible_n_20_200": th_ok_n[:20],
}

# Fisher: Ours 대 Base / Std. Guid. / Rollout Guid. (n=50 가정의 Tool-Hang은 가장 가까운 k)
def k_of(r, n):
    ks = feasible_k(r, n)
    return ks[0] if ks else int(round(r * n))

fis = {}
for comp in ["Base", "Std. Guid.", "Rollout Guid."]:
    j = t1_cols.index(comp)
    ps, rows, tabs = [], {}, []
    for t, row in t1.items():
        n = n_task[t]
        ko, kc = k_of(row[5], n), k_of(row[j], n)
        p = fisher_exact([[ko, n - ko], [kc, n - kc]])[1]
        ps.append(p)
        rows[t] = {"ours": f"{ko}/{n}", comp: f"{kc}/{n}", "p": round(p, 4)}
        tabs.append(((ko, n - ko), (kc, n - kc)))
    adj = holm(ps)
    for (t, r), a in zip(rows.items(), adj):
        r["p_holm7"] = round(a, 4)
    K_o = sum(a for (a, b), _ in tabs)
    K_c = sum(c for _, (c, d) in tabs)
    N = sum(a + b for (a, b), _ in tabs)
    chi, pc = cmh(tabs)
    fis[comp] = {
        "per_task": rows,
        "pooled": f"{K_o}/{N} vs {K_c}/{N}",
        "pooled_rates": [round(K_o / N, 4), round(K_c / N, 4)],
        "cmh_chi2": round(chi, 3),
        "cmh_p": round(pc, 5),
        "n_tasks_p_lt_0.05_raw": int(sum(p < 0.05 for p in ps)),
        "n_tasks_p_lt_0.05_holm": int(sum(p < 0.05 for p in adj)),
    }
res["table1_tests"] = fis

# ---------------------------------------------------------------- 표 2 절제
t2 = {"Square": [0.36, 0.40, 0.46], "Transport": [0.34, 0.54, 0.60], "Tool-Hang": [0.27, 0.32, 0.36]}
abl = {}
for t, (b, fbk, aa) in t2.items():
    n = 50
    kf, ka = k_of(fbk, n), k_of(aa, n)
    ks = k_of(t1[t][3], n)
    abl[t] = {
        "feedback_minus_stdguid_pp": round(100 * (fbk - t1[t][3]), 1),
        "actionaware_minus_feedback_pp": round(100 * (aa - fbk), 1),
        "p_fisher_actionaware_vs_feedback_n50": round(fisher_exact([[ka, n - ka], [kf, n - kf]])[1], 4),
        "p_fisher_feedback_vs_stdguid_n50": round(fisher_exact([[kf, n - kf], [ks, n - ks]])[1], 4),
    }
res["table2_ablation"] = {
    "assumption": "n=50 에피소드(코드 n_test=50)",
    "per_task": abl,
    "note": "표 1 Std. Guid.(피드백 없음)와 표 2 +Feedback WM을 견주면 Square는 0.40 대 0.40으로 같다.",
}

# ---------------------------------------------------------------- 표 6 / 표 3 LIBERO-Plus 다섯 교란
t6 = {
    "Robot initial states": ([0.55, 0.45, 0.59, 0.26], [0.68, 0.55, 0.65, 0.36], 45.7, 55.6, 19.4),
    "Lighting": ([0.50, 0.21, 0.42, 0.58], [0.40, 0.24, 0.58, 0.74], 42.2, 46.7, 47.8),
    "Background textures": ([0.97, 0.50, 0.55, 0.38], [0.94, 0.68, 0.58, 0.44], 59.5, 64.9, 42.2),
    "Object layout": ([0.81, 0.74, 0.48, 0.63], [0.85, 0.85, 0.64, 0.66], 67.2, 75.2, 12.3),
    "Sensor noise": ([0.98, 0.88, 0.80, 0.59], [0.98, 0.90, 0.87, 0.70], 81.8, 86.6, 6.8),
}
ge = sum(o >= b for v in t6.values() for b, o in zip(v[0], v[1]))
ri_n = [44, 42, 34, 42]
ri_kb = [k_of(r, n) for r, n in zip(t6["Robot initial states"][0], ri_n)]
ri_ko = [k_of(r, n) for r, n in zip(t6["Robot initial states"][1], ri_n)]
ri_tabs = [((ko, n - ko), (kb, n - kb)) for ko, kb, n in zip(ri_ko, ri_kb, ri_n)]
chi, pc = cmh(ri_tabs)


def pooled_search(base, ours, pb, po, nmin=20, nmax=100):
    """각 과제의 시행 수 n(nmin..nmax)과 성공 횟수가 표 6 반올림과 표 3 풀링 값을 함께 만족하는 조합 수."""
    opts = []
    for rb, ro in zip(base, ours):
        o = []
        for n in range(nmin, nmax + 1):
            for kb in feasible_k(rb, n):
                for ko in feasible_k(ro, n):
                    o.append((n, kb, ko))
        opts.append(np.array(o))
    a, b, c, d = opts
    A = (a[:, None, None, :] + b[None, :, None, :] + c[None, None, :, :]).reshape(-1, 3)
    cnt, ns, eq = 0, [], 0
    for row in d:
        S = A + row
        rb_ = 100 * S[:, 1] / S[:, 0]
        ro_ = 100 * S[:, 2] / S[:, 0]
        ok = (np.abs(rb_ - pb) <= 0.05 + 1e-9) & (np.abs(ro_ - po) <= 0.05 + 1e-9)
        cnt += int(ok.sum())
        if ok.any():
            ns.extend(S[ok, 0].tolist())
    return cnt, (min(ns) if ns else None), (max(ns) if ns else None)


cat = {}
for name, (b, o, pb, po, mse) in t6.items():
    cnt, nlo, nhi = pooled_search(b, o, pb, po)
    cat[name] = {
        "unweighted_mean_base_pct": round(100 * float(np.mean(b)), 2),
        "unweighted_mean_ours_pct": round(100 * float(np.mean(o)), 2),
        "reported_pooled_base_pct": pb,
        "reported_pooled_ours_pct": po,
        "reported_delta_pp": round(po - pb, 1),
        "n_count_combinations_20_100": cnt,
        "total_trials_range": [nlo, nhi],
        "reported_mse_reduction_pct": mse,
    }
res["table6_table3"] = {
    "ours_ge_base_settings": f"{ge}/20",
    "settings_ours_lt_base": [
        f"{name} {['K-S3','K-S6','K-S8','LR-S6'][i]}"
        for name, v in t6.items() for i, (bb, oo) in enumerate(zip(v[0], v[1])) if oo < bb
    ],
    "robot_init_pooled": {
        "base": f"{sum(ri_kb)}/{sum(ri_n)} = {100*sum(ri_kb)/sum(ri_n):.2f}%",
        "ours": f"{sum(ri_ko)}/{sum(ri_n)} = {100*sum(ri_ko)/sum(ri_n):.2f}%",
        "cmh_chi2": round(chi, 3),
        "cmh_p": round(pc, 4),
        "fisher_pooled_p": round(fisher_exact([[sum(ri_ko), sum(ri_n) - sum(ri_ko)], [sum(ri_kb), sum(ri_n) - sum(ri_kb)]])[1], 4),
    },
    "per_category": cat,
    "robot_init_mse_check": {
        "mean_of_4_task_reductions_from_table5": res["table5_mse_reduction"]["mean_libero4_pct"],
        "table3_reported": 19.4,
    },
    "assumption": "로봇 초기 상태 외 네 범주는 과제별 시행 수가 논문에 없어 n=20..100 범위에서 표 6 반올림과 표 3 풀링을 함께 만족하는 조합을 셌다.",
}
# 네 범주의 검정 감도: 과제당 n=40 가정
sens = {}
for name, (b, o, pb, po, mse) in t6.items():
    if name == "Robot initial states":
        continue
    n = 40
    tabs = [((k_of(ro, n), n - k_of(ro, n)), (k_of(rb, n), n - k_of(rb, n))) for rb, ro in zip(b, o)]
    c2, p2 = cmh(tabs)
    sens[name] = {"cmh_p_n40_each": round(p2, 4)}
res["table6_sensitivity_n40"] = {"assumption": "과제당 n=40 가정(논문에 없음)", "per_category": sens}

# ---------------------------------------------------------------- 실로봇 (그림 4, 20회)
real = {
    "Peach-P&P ID": (18, 19), "Peach-P&P OOD": (8, 16),
    "Drawer-Open ID": (14, 15), "Drawer-Open OOD": (4, 14),
}
rr, ps = {}, []
for k, (b, o) in real.items():
    p = fisher_exact([[o, 20 - o], [b, 20 - b]])[1]
    ps.append(p)
    rr[k] = {"base": f"{b}/20", "ours": f"{o}/20", "wilson_base": wilson(b, 20), "wilson_ours": wilson(o, 20), "fisher_p": round(p, 4)}
for (k, v), a in zip(rr.items(), holm(ps)):
    v["p_holm4"] = round(a, 4)
res["real_world"] = rr

# ---------------------------------------------------------------- Fast-WAM-Joint (그림 6, 부록 J)
fw = {"ID": (0.1772, [0.1686, 0.1658, 0.1635], [4.9, 6.4, 7.8]), "OOD": (0.3015, [0.2707, 0.2596, 0.2464], [10.2, 13.9, 18.3])}
fwr = {}
for k, (b, fs, rep) in fw.items():
    fwr[k] = {
        "gains": [0.2, 0.3, 0.5],
        "recomputed_pct": [round(100 * (b - f) / b, 2) for f in fs],
        "reported_pct": rep,
        "max_pct_within_rounding_at_0.5": round(100 * ((b + 5e-5) - (fs[-1] - 5e-5)) / (b + 5e-5), 2),
    }
ks = feasible_k(0.771, 393, 3), feasible_k(0.814, 393, 3)
kb, ko = ks[0][0], ks[1][0]
fwr["policy"] = {
    "n_assumed": 393,
    "base": f"{kb}/393", "ours": f"{ko}/393",
    "wilson_base": wilson(kb, 393), "wilson_ours": wilson(ko, 393),
    "fisher_p_unpaired": round(fisher_exact([[ko, 393 - ko], [kb, 393 - kb]])[1], 4),
    "assumption": "393 변형 각 1회(부록 J의 OOD 예측 평가가 393 에피소드). 쌍체 McNemar는 불일치 쌍 수가 논문에 없어 계산하지 못함.",
    "mcnemar_best_case_p": None,
}
# McNemar 최선의 경우: 불일치가 모두 한 방향(17쌍)일 때
d = ko - kb
fwr["policy"]["mcnemar_best_case_p"] = round(2 * 0.5 ** d, 6)
fwr["note"] = "부록 J의 피드백은 b <- 0.7b + 0.3(G-F), F_fb = F + kappa*b 형식이다. 그림 6의 gain은 kappa이며 식 (10)-(11)의 l과 다른 양이다."
fwr["fast_wam_paper_libero_long"] = "Fast-WAM 원논문 표 2의 Fast-WAM-Joint LIBERO-Long 484/500=96.8%"
res["fast_wam_joint"] = fwr

# ---------------------------------------------------------------- 표 7, 표 10, 표 12, 표 13, 그림 13
res["table7_ratio"] = {"square_shuffled_over_correct": round(0.0335 / 0.0016, 2), "transport_shuffled_over_correct": round(0.0914 / 0.0025, 2),
                       "square_persistence_over_correct": round(0.0190 / 0.0016, 2), "transport_persistence_over_correct": round(0.0324 / 0.0025, 2)}
t10 = {"Kitchen-S3": (0.04565, 0.03433, 0.03143), "Kitchen-S6": (0.04250, 0.02325, 0.01823), "LivingRoom-S6": (0.04535, 0.03021, 0.02671)}
res["table10"] = {
    k: {"ours_vs_base_pct": round(100 * (b - o) / b, 2), "ours_vs_kf_pct": round(100 * (kf - o) / kf, 2),
        "kf_vs_base_pct": round(100 * (b - kf) / b, 2),
        "table5_reduction_same_task_pct": red[k]["feedback_vs_base_pct"],
        "table10_base_over_table5_base": round(b / (t5[k][1] / 1000), 2)}
    for k, (b, kf, o) in t10.items()
}
t12 = {0.02: [7.6, 11.0, 10.8, 10.7], 0.1: [13.5, 23.0, 21.3, 19.9], 0.2: [16.0, 24.9, 18.1, 22.3],
       0.3: [17.6, 24.3, 20.5, 22.7], 0.5: [9.5, 19.9, 12.8, 18.8], 1.0: [-20.0, -9.4, -12.5, -8.6]}
tasks4 = ["Kitchen-S3", "Kitchen-S6", "Kitchen-S8", "LR-S6"]
best = {t: max(t12, key=lambda g: t12[g][i]) for i, t in enumerate(tasks4)}
paper_used = {"Kitchen-S3": 0.05, "Kitchen-S6": 0.5, "Kitchen-S8": 0.05, "LR-S6": 0.1}
code_l = {"Kitchen-S3": 0.0666667, "Kitchen-S6": 0.6666667, "Kitchen-S8": 0.0666667, "LR-S6": 0.1333333}
res["table12_gain"] = {
    "best_l_per_task": best,
    "paper_appM_used": paper_used,
    "code_config_l": code_l,
    "code_dt_times_l": {k: round(v * 0.75, 4) for k, v in code_l.items()},
    "paper_used_in_grid": {k: (v in t12) for k, v in paper_used.items()},
    "table12_at_used_gain": {k: (t12[v][tasks4.index(k)] if v in t12 else None) for k, v in paper_used.items()},
    "table5_reduction": {k: red["LivingRoom-S6" if k == "LR-S6" else k]["feedback_vs_base_pct"] for k in tasks4},
    "dt_l_at_l1": 0.75,
    "robomimic_code": {"Square": {"l": 0.5, "dt": 0.4, "dt_l": 0.2}, "Tool-Hang": {"l": 0.1, "dt": 0.75, "dt_l": 0.075},
                       "Transport": {"l": 0.5, "dt": 0.75, "dt_l": 0.375}},
    "note": "부록 M의 LIBERO 이득 0.05/0.5/0.05/0.1은 코드 설정의 dt*l과 같고, Robomimic 0.5/0.1/0.5는 코드의 l과 같다.",
}
t13 = {"Kitchen-S8": [0.656, 0.667, 0.637, 0.627], "Kitchen-S3": [0.667, 0.682, 0.697, 0.659]}
t13n = {"Kitchen-S8": 34, "Kitchen-S3": 44}
t13r = {}
for t, row in t13.items():
    n0 = t13n[t]
    t13r[t] = {
        "spread_pp": round(100 * (max(row) - min(row)), 1),
        "attainable_with_n_variants": [bool(feasible_k(r, n0, 3)) for r in row],
        "smallest_multiple_of_n_variants_fitting_all": next((m for m in range(1, 11) if all(feasible_k(r, m * n0, 3) for r in row)), None),
        "table1_ours": t1["Kitchen-S8" if t == "Kitchen-S8" else "Kitchen-S3"][5],
    }
res["table13_beta"] = {"per_task": t13r, "beta": [0.2, 0.3, 0.7, 1.0],
                       "note": "코드 configs/eval의 LIBERO 설정은 use_action_aware: false, action_aware_beta: 0.0"}
res["fig13_cost"] = {"sum_ms": 484 + 525 + 15 + 1, "pct_base": round(100 * 484 / 1024, 1), "pct_guid": round(100 * 525 / 1024, 1),
                     "pct_feedback": round(100 * 15 / 1024, 2), "pct_two_modules_upper": round(100 * 16 / 1024, 2)}
# 수렴 시간: 에피소드 안의 갱신 횟수와 (1-dt*l)^T
upd = {"LIBERO (500 step / 15)": 500 / 15, "Robomimic Square (600/8)": 600 / 8, "Robomimic Tool-Hang/Transport (700/15)": 700 / 15}
alphas = {"Kitchen-S3/S8 0.05": 0.05, "LR-S6 0.1": 0.1, "Kitchen-S6 0.5": 0.5, "Square 0.2": 0.2, "Tool-Hang 0.075": 0.075, "Transport 0.375": 0.375}
res["bias_left_after_episode"] = {
    "max_updates": {k: round(v, 1) for k, v in upd.items()},
    "remaining_fraction_of_constant_bias_after_33_updates": {k: round((1 - a) ** 33, 3) for k, a in alphas.items()},
    "remaining_after_10_updates": {k: round((1 - a) ** 10, 3) for k, a in alphas.items()},
    "note": "상수 잔차에서 보정되지 않고 남는 비율은 (1-dt*l)^t. 최대 스텝 기준 갱신 수이며 성공 에피소드는 더 짧다.",
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])
