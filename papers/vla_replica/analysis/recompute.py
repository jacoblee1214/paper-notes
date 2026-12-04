#!/usr/bin/env python3
"""VLA-REPLICA(arXiv:2605.20774 v2) 표 재계산과 일관성 검사 (numpy, scipy).

입력: analysis/paper_tables.json  (analysis/extract_tables.py가 paper/paper.txt에서 만든 장면별 이진 결과)
출력: analysis/recompute_results.json
실행: python3 analysis/extract_tables.py && python3 analysis/recompute.py
논문 부록 G의 장면별 결과(장면 5개 x 라운드 3개)가 있어서 본문 표 4-7, 부록 평균, 재현 환경 비교를 모두 다시 계산할 수 있다.
무작위 모의(몬테카를로)는 seed 고정이다.
V13(교정 스케일)만 공식 저장소의 교정 파일을 읽는다. repo/ 는 다음으로 복원한다(없으면 V13만 건너뜀):
  git clone https://github.com/IRVLUTD/VLAReplica repo && git -C repo checkout bbbc36445c4bea9dc59e577ab8689cda6ddf8ad5
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "paper_tables.json"))
OUT = HERE / "recompute_results.json"
rng = np.random.default_rng(20260205)
res = {}

POL = ["ACT", "DiT-D", "DiT-F", "SmolVLA", "X-VLA", "pi0", "pi0.5", "MolmoAct2", "GR00T"]
TASKS_ID = ["Bread on Plate", "Bowl on Coaster", "Stack Block", "N Blocks into Box", "Fold Towel",
            "Open Oven", "Erase Whiteboard", "Pepper N Times", "Lift Bowl N Times", "Press Button N Times"]
TASKS_OOD = [t for t in TASKS_ID if t not in ("Open Oven", "Erase Whiteboard")]


def arr(policy, split, task):
    """(3 라운드, 5 장면) 배열. 결측은 nan."""
    x = D["orig"][policy][split][task]
    return np.array([[np.nan if v is None else v for v in x[r::3]] for r in range(3)], float)


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


# ------------------------------------------------------------------ V1-V3 본문 표 4/5 재계산
v1_rows, v2_rows = [], []
for s, tasks, main in (("ID", TASKS_ID, D["main4"]), ("OOD", TASKS_OOD, D["main5"])):
    for p in POL:
        round_task = np.zeros((3, len(tasks)))
        for j, t in enumerate(tasks):
            a = arr(p, s, t)
            round_task[:, j] = np.nanmean(a, axis=1)
            mu, sd = round_task[:, j].mean(), round_task[:, j].std(ddof=1)
            tab = main[p][t]
            ok = abs(round(mu + 1e-9, 2) - tab[0]) < 0.0051 and abs(round(sd + 1e-9, 2) - tab[1]) < 0.0051
            avg_col = D["avg_reported"][p][s][t]
            v1_rows.append({"split": s, "policy": p, "task": t, "recomputed_mean": round(mu, 3),
                            "recomputed_sd": round(sd, 3), "table_mean": tab[0], "table_sd": tab[1],
                            "appendix_avg": avg_col, "n_trials": int(np.sum(~np.isnan(a))), "match": bool(ok)})
        rnd = round_task.mean(axis=1)                       # 라운드별 과제 평균
        mu, sd = rnd.mean(), rnd.std(ddof=1)
        tab = main[p]["Overall"]
        rep = D["overall"][p][s]
        v2_rows.append({"split": s, "policy": p, "round_means": [round(x, 4) for x in rnd],
                        "recomputed_mean": round(mu, 3), "recomputed_sd": round(sd, 3),
                        "table_mean": tab[0], "table_sd": tab[1], "appendix_runs": rep["runs"],
                        "appendix_avg": rep["avg"],
                        "match": bool(abs(round(mu + 1e-9, 2) - tab[0]) < 0.0051 and abs(round(sd + 1e-9, 2) - tab[1]) < 0.0051)})
res["V1_task_cells"] = v1_rows
res["V1_mismatch"] = [r for r in v1_rows if not r["match"]]
res["V2_overall"] = v2_rows
res["V2_mismatch"] = [r for r in v2_rows if not r["match"]]
# 부록 Avg 열과 장면 값의 일치
res["V3_appendix_avg_mismatch"] = [r for r in v1_rows if abs(r["appendix_avg"] - r["recomputed_mean"]) > 0.0051 and
                                   abs(r["appendix_avg"] - round(r["recomputed_mean"], 2)) > 0.0051]

# ------------------------------------------------------------------ V4 시행 수
n_total = 0
miss = []
for p in POL:
    for s, tasks in (("ID", TASKS_ID), ("OOD", TASKS_OOD)):
        for t in tasks:
            a = arr(p, s, t)
            n_total += int(np.sum(~np.isnan(a)))
            m = int(np.sum(np.isnan(a)))
            if m:
                miss.append({"policy": p, "split": s, "task": t, "missing": m})
res["V4_trials"] = {"expected_9x3x90": 9 * 3 * 90, "counted": n_total, "missing_cells": miss}

# ------------------------------------------------------------------ V5 재현 환경 (표 6 / 부록 G)
repro_rows = []
RP = ["ACT", "SmolVLA", "pi0", "pi0.5"]
table6_orig_avg = {"ID": {"ACT": 0.21, "SmolVLA": 0.29, "pi0": 0.32, "pi0.5": 0.53},
                   "OOD": {"ACT": 0.08, "SmolVLA": 0.27, "pi0": 0.30, "pi0.5": 0.39}}
table6_repro_avg = {"ID": {"ACT": 0.22, "SmolVLA": 0.28, "pi0": 0.32, "pi0.5": 0.54},
                    "OOD": {"ACT": 0.10, "SmolVLA": 0.25, "pi0": 0.33, "pi0.5": 0.38}}   # 표 6의 값(π0 OOD는 부록 0.325)
for s, tasks in (("ID", TASKS_ID), ("OOD", TASKS_OOD)):
    for p in RP:
        rep = D["repro"][p][s]
        task_means = np.array([np.mean(rep[t]) for t in tasks])
        orig_task_mean = np.array([np.nanmean(arr(p, s, t)) for t in tasks])
        orig_task_sd = np.array([np.std(np.nanmean(arr(p, s, t), axis=1), ddof=1) for t in tasks])
        orig_overall = float(np.mean(orig_task_mean))
        repro_overall = float(task_means.mean())
        within = int(np.sum(np.abs(task_means - orig_task_mean) <= orig_task_sd + 1e-9))
        within_1sd_or_equal = within
        # 장면 단위: 원본 3라운드 평균 p_i, 재현 이진값 y_i
        p_i, y_i = [], []
        for t in tasks:
            a = arr(p, s, t)
            p_i += list(np.nanmean(a, axis=0))
            y_i += list(rep[t])
        p_i, y_i = np.array(p_i), np.array(y_i, float)
        agree = float(np.mean((p_i >= 0.5) == (y_i >= 0.5)))
        r_task = float(stats.pearsonr(task_means, orig_task_mean)[0]) if task_means.std() > 0 and orig_task_mean.std() > 0 else None
        r_scene = float(stats.pearsonr(p_i, y_i)[0])
        # 귀무: 재현 장면의 참 성공률 = 원본 3라운드 평균 -> 재현 평균의 SD, 과제 단위 차이 분포
        se_null = float(math.sqrt(np.sum(p_i * (1 - p_i)) / len(p_i) ** 2))
        sims = rng.random((20000, len(p_i))) < p_i
        sim_overall = sims.reshape(20000, len(tasks), 5).mean(axis=2).mean(axis=1)
        sim_task = sims.reshape(20000, len(tasks), 5).mean(axis=2)
        frac_within_sim = float(np.mean(np.abs(sim_task - orig_task_mean) <= orig_task_sd + 1e-9))
        repro_rows.append({
            "split": s, "policy": p, "orig_overall": round(orig_overall, 4), "repro_overall": round(repro_overall, 4),
            "diff": round(repro_overall - orig_overall, 4), "se_if_same_scene_probs": round(se_null, 4),
            "sim_sd_overall": round(float(sim_overall.std()), 4),
            "tasks_within_orig_sd": within_1sd_or_equal, "n_tasks": len(tasks),
            "expected_frac_within_sd_under_same_probs": round(frac_within_sim, 3),
            "scene_binary_agreement": round(agree, 3), "r_task": None if r_task is None else round(r_task, 3),
            "r_scene": round(r_scene, 3),
            "table6_orig_avg": table6_orig_avg[s][p], "table6_repro_avg": table6_repro_avg[s][p],
            "appendix_repro_avg": D["overall"][p]["repro"][s],
        })
res["V5_reproducibility"] = repro_rows
d_all = np.array([r["diff"] for r in repro_rows])
res["V5_summary"] = {"max_abs_diff": float(np.abs(d_all).max()), "rms_diff": float(np.sqrt(np.mean(d_all ** 2))),
                     "mean_sim_sd": float(np.mean([r["sim_sd_overall"] for r in repro_rows])),
                     "tasks_within_total": int(sum(r["tasks_within_orig_sd"] for r in repro_rows)),
                     "tasks_total": int(sum(r["n_tasks"] for r in repro_rows)),
                     "expected_frac_within": float(np.average([r["expected_frac_within_sd_under_same_probs"] for r in repro_rows],
                                                              weights=[r["n_tasks"] for r in repro_rows]))}
# 표 6 평균(원본 열)과 재계산 비교
res["V5_table6_orig_check"] = [{"split": r["split"], "policy": r["policy"], "table6": r["table6_orig_avg"],
                                "recomputed": round(r["orig_overall"], 3)} for r in repro_rows]
# 정책 순위 일치 (재현 환경 vs 원본), 4개 정책
rank_ok = {}
for s in ("ID", "OOD"):
    o = [r["orig_overall"] for r in repro_rows if r["split"] == s]
    q = [r["repro_overall"] for r in repro_rows if r["split"] == s]
    rank_ok[s] = {"kendall_tau": float(stats.kendalltau(o, q)[0]), "orig": o, "repro": q}
res["V5_rank"] = rank_ok
# 최소 검출 효과: 두 곳 사이 평균 차이를 80% 검정력으로 잡으려면 (장면 고정, 이항 가정)
def mde(p0, n1, n2, alpha=0.05, power=0.8):
    se = math.sqrt(p0 * (1 - p0) * (1 / n1 + 1 / n2))
    return (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se
res["V5_mde"] = {"p0=0.3,n=150vs50(독립 가정)": round(mde(0.3, 150, 50), 3),
                 "p0=0.3,n=120vs40": round(mde(0.3, 120, 40), 3),
                 "p0=0.5,n=150vs50": round(mde(0.5, 150, 50), 3)}
# 전체 합산(8개 정책-분할)에서 Fisher: 재현 50(40) 시행 vs 원본 150(120) 시행 (독립 가정, 참고용)
fi = []
for r in repro_rows:
    tasks_ = TASKS_ID if r["split"] == "ID" else TASKS_OOD
    n_o = int(sum(np.sum(~np.isnan(arr(r["policy"], r["split"], t))) for t in tasks_))
    ko = int(sum(np.nansum(arr(r["policy"], r["split"], t)) for t in tasks_))
    n_r = 50 if r["split"] == "ID" else 40
    kr = int(sum(np.sum(D["repro"][r["policy"]][r["split"]][t]) for t in tasks_))
    fi.append({"split": r["split"], "policy": r["policy"], "k_orig": ko, "n_orig": n_o, "k_repro": kr, "n_repro": n_r,
               "fisher_p": round(float(stats.fisher_exact([[ko, n_o - ko], [kr, n_r - kr]])[1]), 3)})
res["V5_fisher"] = fi

# 표 6(paper.txt 560-575행)을 옮겨 부록 G 재현 환경 값과 비교
T6 = {"ID": {"Bread on Plate": [0.40, 0.60, 0.80, 0.80], "Bowl on Coaster": [0.00, 0.40, 0.60, 1.00],
             "Stack Block": [0.00, 0.00, 0.20, 0.60], "N Blocks into Box": [0.00, 0.00, 0.00, 0.40],
             "Fold Towel": [0.60, 0.80, 0.60, 0.80], "Open Oven": [0.40, 0.40, 0.20, 0.40],
             "Erase Whiteboard": [0.20, 0.20, 0.20, 0.40], "Pepper N Times": [0.40, 0.00, 0.20, 0.40],
             "Lift Bowl N Times": [0.20, 0.20, 0.20, 0.40], "Press Button N Times": [0.00, 0.20, 0.20, 0.20]},
      "OOD": {"Bread on Plate": [0.40, 0.60, 0.80, 0.80], "Bowl on Coaster": [0.40, 0.40, 0.40, 0.40],
              "Stack Block": [0.00, 0.00, 0.20, 0.20], "N Blocks into Box": [0.00, 0.20, 0.00, 0.40],
              "Fold Towel": [0.00, 0.60, 0.60, 0.80], "Pepper N Times": [0.00, 0.00, 0.20, 0.00],
              "Lift Bowl N Times": [0.00, 0.20, 0.20, 0.20], "Press Button N Times": [0.00, 0.00, 0.20, 0.20]}}
t6_diff = []
for s_ in ("ID", "OOD"):
    for t, vals in T6[s_].items():
        for p_, v in zip(RP, vals):
            g = float(np.mean(D["repro"][p_][s_][t]))
            if abs(g - v) > 0.0051:
                t6_diff.append({"split": s_, "task": t, "policy": p_, "table6": v, "appendix": round(g, 3)})
res["V5_table6_vs_appendix_diff"] = t6_diff

# 모든 정책에서 ID를 OOD와 같은 8개 과제로 제한했을 때(오븐, 화이트보드 제외) 평균
m8 = {}
for p_ in POL:
    idm8 = float(np.mean([np.nanmean(arr(p_, "ID", t)) for t in TASKS_OOD]))
    oodm8 = float(np.mean([np.nanmean(arr(p_, "OOD", t)) for t in TASKS_OOD]))
    m8[p_] = {"ID_8tasks": round(idm8, 3), "OOD_8tasks": round(oodm8, 3), "OOD_minus_ID": round(oodm8 - idm8, 3)}
res["V8_matched_8tasks"] = m8

# ------------------------------------------------------------------ V6 라운드 변동과 SD의 불확실성
rv = []
for s, tasks in (("ID", TASKS_ID), ("OOD", TASKS_OOD)):
    for p in POL:
        p_i = np.concatenate([np.nanmean(arr(p, s, t), axis=0) for t in tasks])     # 장면별 3라운드 평균
        ns = len(p_i)
        sims = (rng.random((20000, 3, ns)) < p_i[None, None, :]).reshape(20000, 3, len(tasks), 5).mean(axis=3).mean(axis=2)
        sd_sim = sims.std(axis=1, ddof=1)
        rep_sd = [r for r in v2_rows if r["policy"] == p and r["split"] == s][0]["recomputed_sd"]
        # 장면별 p̂(1-p̂)는 n=3일 때 p(1-p)의 2/3만 기대하므로 3/2로 보정한 이항 변동의 SD (라운드 평균 기준)
        sigma_corr = float(math.sqrt(np.sum(np.where(np.isnan(p_i), 0, p_i * (1 - p_i))) * 1.5) / ns)
        # 라운드 사이 장면 단위 일치(ICC 대용): 같은 장면의 라운드 간 상관
        rnd = np.array([[arr(p, s, t)[r] for t in tasks] for r in range(3)])        # (3, tasks, 5)
        flat = rnd.reshape(3, -1)
        cors = [np.corrcoef(flat[a][~np.isnan(flat[a]) & ~np.isnan(flat[b])], flat[b][~np.isnan(flat[a]) & ~np.isnan(flat[b])])[0, 1]
                for a, b in ((0, 1), (0, 2), (1, 2))]
        rv.append({"split": s, "policy": p, "reported_overall_sd": rep_sd, "binomial_sd_bias_corrected": round(sigma_corr, 3), "sim_median_sd": round(float(np.median(sd_sim)), 3),
                   "sim_p10_sd": round(float(np.percentile(sd_sim, 10)), 3), "sim_p90_sd": round(float(np.percentile(sd_sim, 90)), 3),
                   "frac_sim_sd_le_reported": round(float(np.mean(sd_sim <= rep_sd + 1e-9)), 3),
                   "round_pair_corr_mean": None if np.isnan(cors).any() else round(float(np.mean(cors)), 3)})
res["V6_round_sd"] = rv
_num = sum(r["reported_overall_sd"] ** 2 for r in rv)
_den = sum(r["binomial_sd_bias_corrected"] ** 2 for r in rv)
res["V6_pooled_variance_ratio"] = {"sum_reported_var_over_sum_binomial_var": round(_num / _den, 3), "n_cells": len(rv),
                                   "note": "1에 가까우면 라운드 간 변동이 독립 이항 변동과 비슷, 크면 라운드 간 표류 가능성"}
res["V6_sd_ci_n3"] = {"lower_factor": math.sqrt(2 / stats.chi2.ppf(0.975, 2)),
                      "upper_factor": math.sqrt(2 / stats.chi2.ppf(0.025, 2))}

# ------------------------------------------------------------------ V7 전체 성공률의 신뢰구간 (장면 군집 부트스트랩)
def scene_matrix(p, s):
    """(장면 수, 라운드 3) 이진 행렬, 결측 nan. 장면 순서: 과제 순서 x 5."""
    tasks = TASKS_ID if s == "ID" else TASKS_OOD
    rows = []
    for t in tasks:
        a = arr(p, s, t)
        rows += [a[:, i] for i in range(5)]
    return np.array(rows)


def overall_from(M):
    return np.nanmean(np.nanmean(M, axis=1))


ci_rows = []
B = 10000
SM = {(p, s): scene_matrix(p, s) for p in POL for s in ("ID", "OOD")}
for s in ("ID", "OOD"):
    for p in POL:
        M = SM[(p, s)]
        n_sc = M.shape[0]
        idx = rng.integers(0, n_sc, (B, n_sc))
        sc_mean = np.nanmean(M, axis=1)
        boots = sc_mean[idx].mean(axis=1)
        k = int(np.nansum(M))
        n = int(np.sum(~np.isnan(M)))
        ci_rows.append({"split": s, "policy": p, "mean": round(float(np.nanmean(sc_mean)), 3),
                        "k": k, "n": n, "wilson_ci": [round(x, 3) for x in wilson(k, n)],
                        "cluster_boot_ci": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]})
res["V7_overall_ci"] = ci_rows

# ------------------------------------------------------------------ V8 정책 쌍 비교 (같은 장면, 군집 부트스트랩)
pair_rows = []
for s in ("ID", "OOD"):
    means = {p: float(np.nanmean(np.nanmean(SM[(p, s)], axis=1))) for p in POL}
    order = sorted(POL, key=lambda p: -means[p])
    for a, b in itertools.combinations(order, 2):
        Ma, Mb = SM[(a, s)], SM[(b, s)]
        da = np.nanmean(Ma, axis=1) - np.nanmean(Mb, axis=1)
        n_sc = len(da)
        idx = rng.integers(0, n_sc, (B, n_sc))
        boots = da[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        # 라운드 3개 평균에 대한 Welch t (논문 방식: n=3)
        ra = np.array([np.nanmean(Ma[:, r]) for r in range(3)])
        rb = np.array([np.nanmean(Mb[:, r]) for r in range(3)])
        # 라운드 안 과제 평균이 논문 정의: 과제 평균의 평균
        ra = np.array([np.mean([np.nanmean(arr(a, s, t)[r]) for t in (TASKS_ID if s == "ID" else TASKS_OOD)]) for r in range(3)])
        rb = np.array([np.mean([np.nanmean(arr(b, s, t)[r]) for t in (TASKS_ID if s == "ID" else TASKS_OOD)]) for r in range(3)])
        w = stats.ttest_ind(ra, rb, equal_var=False)
        # 장면 단위 부호 검정(동률 제외)
        pos, neg = int(np.sum(da > 0)), int(np.sum(da < 0))
        sign_p = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg > 0 else 1.0
        sd_d = float(np.std(da, ddof=1))
        n_need = None if abs(da.mean()) < 1e-9 else int(math.ceil(((1.959964 + 0.841621) * sd_d / abs(da.mean())) ** 2))
        pair_rows.append({"split": s, "a": a, "b": b, "diff": round(float(da.mean()), 3), "scene_diff_sd": round(sd_d, 3),
                          "scenes_needed_80pct_power": n_need,
                          "cluster_boot_ci": [round(float(lo), 3), round(float(hi), 3)],
                          "excludes0": bool(lo > 0 or hi < 0), "welch_round_p": round(float(w.pvalue), 3),
                          "scene_sign_p": round(sign_p, 4), "scenes_a_better": pos, "scenes_b_better": neg})
res["V8_pairs"] = pair_rows
adj = []
for s in ("ID", "OOD"):
    order = sorted(POL, key=lambda p: -[r for r in ci_rows if r["policy"] == p and r["split"] == s][0]["mean"])
    for a, b in zip(order[:-1], order[1:]):
        r = [x for x in pair_rows if x["split"] == s and x["a"] == a and x["b"] == b][0]
        adj.append(r)
res["V8_adjacent"] = adj
res["V8_sig_count"] = {s: [int(sum(1 for r in pair_rows if r["split"] == s and r["excludes0"])), int(sum(1 for r in pair_rows if r["split"] == s))] for s in ("ID", "OOD")}
# 순위 일치: ID 대 OOD (정책 9개)
idm = [float(np.nanmean(np.nanmean(SM[(p, "ID")], axis=1))) for p in POL]
oodm = [float(np.nanmean(np.nanmean(SM[(p, "OOD")], axis=1))) for p in POL]
res["V8_id_ood_rank"] = {"spearman": float(stats.spearmanr(idm, oodm)[0]), "kendall": float(stats.kendalltau(idm, oodm)[0]),
                         "pearson": float(stats.pearsonr(idm, oodm)[0])}
# OOD - ID 차이 (정책별, 같은 정책의 과제가 달라 직접 비교는 제한적)
res["V8_ood_minus_id"] = {p: round(oodm[i] - idm[i], 3) for i, p in enumerate(POL)}

# ------------------------------------------------------------------ V9 바닥 효과와 변별력
floor = {"ID": {}, "OOD": {}}
for s, tasks, main in (("ID", TASKS_ID, D["main4"]), ("OOD", TASKS_OOD, D["main5"])):
    cells = [main[p][t][0] for p in POL for t in tasks]
    floor[s] = {"cells": len(cells), "zero_cells": int(sum(c == 0 for c in cells)),
                "cells_le_0.13": int(sum(c <= 0.134 for c in cells))}
    best = {t: max(main[p][t][0] for p in POL) for t in tasks}
    floor[s]["task_best"] = best
    floor[s]["tasks_with_zero_for_k_policies"] = {t: int(sum(main[p][t][0] == 0 for p in POL)) for t in tasks}
res["V9_floor"] = floor

# ------------------------------------------------------------------ V10 표 7 (소거) Fisher
t7 = [("ACT", "Fold Towel", 0.60, 0.07, 0.40), ("ACT", "N Blocks into Box", 0.0, 0.0, 0.0), ("ACT", "Press Button N Times", 0.0, 0.0, 0.0),
      ("pi0.5", "Fold Towel", 1.00, 0.73, 0.40), ("pi0.5", "N Blocks into Box", 0.47, 0.13, 0.0),
      ("pi0.5", "Press Button N Times", 0.27, 0.07, 0.07)]
rows7 = []
for p, t, c, l, w in t7:
    kc, kl, kw = round(c * 15), round(l * 15), round(w * 15)
    rows7.append({"policy": p, "task": t, "k_control": kc, "k_light_off": kl, "k_wrist_left": kw,
                  "fisher_p_light": round(float(stats.fisher_exact([[kc, 15 - kc], [kl, 15 - kl]])[1]), 4),
                  "fisher_p_wrist": round(float(stats.fisher_exact([[kc, 15 - kc], [kw, 15 - kw]])[1]), 4)})
res["V10_ablation"] = rows7
# 표 7 대조(control)가 표 4와 같은 값인지
ctrl_same = []
for p, t in (("ACT", "Fold Towel"), ("ACT", "N Blocks into Box"), ("ACT", "Press Button N Times"),
             ("pi0.5", "Fold Towel"), ("pi0.5", "N Blocks into Box"), ("pi0.5", "Press Button N Times")):
    ctrl_same.append({"policy": p, "task": t, "table4_mean_sd": D["main4"][p][t]})
res["V10_control_vs_table4"] = ctrl_same

# ------------------------------------------------------------------ V11 비용, 시간
bom = {"SO-101 follower": 200, "RealSense D455": 425, "webcam": 13.98, "light box": 152.99, "objects": 215.99}
b1 = [9.99, 5.99, 7.49, 34.98, 13.98, 12.99, 9.75, 15.99, 19.99, 7.99, 27.99, 7.49, 2.49, 14.99, 16.99, 3.12]
res["V11_cost"] = {"table2_sum": round(sum(bom.values()), 2), "table2_total_stated": "~1050 (본문 '<1100')",
                   "table2_sum_without_objects": round(sum(bom.values()) - 215.99, 2),
                   "tableB1_sum_recomputed": round(sum(b1), 2), "tableB1_total_stated": 212.21,
                   "objects_table2": 215.99, "diff_table2_vs_B1": round(215.99 - sum(b1), 2),
                   "with_leader_arm_note": "리더 암(≈200 USD 가정, 표 2에 없음)은 시연 수집용",
                   "table2_sum_with_leader_assumed200": round(sum(bom.values()) + 200, 2)}
# 평가 시간: 시행당 90초 상한 + 장면 세팅 시간 가정
trials_per_policy_round = 50 + 40
trials_per_policy = trials_per_policy_round * 3
res["V11_time"] = {"trials_per_policy_3rounds": trials_per_policy,
                   "policy_time_only_h_at_90s_cap": round(trials_per_policy * 90 / 3600, 2),
                   "with_60s_setup_h": round(trials_per_policy * (90 + 60) / 3600, 2),
                   "with_120s_setup_h": round(trials_per_policy * (90 + 120) / 3600, 2),
                   "assumption": "시행당 정책 90초(상한) + 장면 세팅 60-120초 가정. 논문 부록 A.8은 90초 상한만 명시"}
res["V11_training_samples"] = {"ACT_bs128x40K": 128 * 40000, "pi0_bs16x40K": 16 * 40000, "pi05_bs16x40K": 16 * 40000,
                               "GR00T_bs32x40K": 32 * 40000, "MolmoAct2_bs16x40K": 16 * 40000, "note": "배치 크기가 GPU당인지 전체인지 논문에 없음"}

# ------------------------------------------------------------------ V12 v1 -> v2 비교
v1 = D["v1"]
cmp_rows = []
chg = 0
for p, v in v1.items():
    for s in ("ID", "OOD"):
        for t, b in v["orig"][s].items():
            v2 = D["orig"][p][s][t]
            rounds = [v2[r::3] for r in range(3)]
            m = [r + 1 for r in range(3) if rounds[r] == b]
            if 1 not in m:
                chg += 1
                cmp_rows.append({"policy": p, "split": s, "task": t, "v1": b, "v2_round1": rounds[0],
                                 "v1_sum": sum(x for x in b if x is not None), "v2_round1_sum": sum(x for x in rounds[0] if x is not None),
                                 "matches_round": m})
res["V12_v1_vs_v2_round1_mismatch_cells"] = cmp_rows
res["V12_cells_total"] = int(sum(len(v["orig"][s]) for v in v1.values() for s in ("ID", "OOD")))
# v1 전체 평균 (표 4/5) 대 v2 Run 1
v1avg = {}
for p, v in v1.items():
    for s in ("ID", "OOD"):
        m1 = np.mean([np.nanmean(np.array([np.nan if y is None else y for y in x], float)) for x in v["orig"][s].values()])
        r1 = D["overall"][p][s]["runs"][0]
        v1avg[f"{p}-{s}"] = {"v1_recomputed": round(float(m1), 3), "v2_run1": r1}
res["V12_v1_avg_vs_v2_run1"] = v1avg
rep_chg = []
for p in RP:
    for s in ("ID", "OOD"):
        for t, x in v1[p]["repro"][s].items():
            y = D["repro"][p][s][t]
            if x != y:
                rep_chg.append({"policy": p, "split": s, "task": t, "v1": x, "v2": y, "sum_v1": sum(x), "sum_v2": sum(y)})
res["V12_repro_changed_cells"] = rep_chg
# v1 재현 표 6: 선택된 과제 평균 (최고 성공 과제만) 대 전체 과제 평균
sel = {}
for p in RP:
    ids = [1, 2, 5, 6, 7]  # v1 본문 과제 번호
    names_id = ["Bread on Plate", "Bowl on Coaster", "Fold Towel", "Open Oven", "Erase Whiteboard"]
    o_sel = np.mean([np.nanmean(arr(p, "ID", t)) for t in names_id])
    o_all = np.mean([np.nanmean(arr(p, "ID", t)) for t in TASKS_ID])
    sel[p] = {"orig_selected5_v2_all_rounds": round(float(o_sel), 3), "orig_all10": round(float(o_all), 3)}
res["V12_selected_vs_all"] = sel

# ------------------------------------------------------------------ V13 팔 교정 파일 (저장소) 스케일 차이
repo = Path(HERE.parent / "repo" / "calibration")
cal = {}
for n, rel in (("follower", "robots/so101_follower/so101_follower_arm.json"), ("replay", "robots/so101_replay/so101_replay_arm.json"),
               ("leader", "teleoperators/so101_leader/so101_leader_arm.json")):
    f = repo / rel
    if f.exists():
        cal[n] = json.load(open(f))
if "follower" in cal and "replay" in cal:
    rows = []
    for j in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper"]:
        rf = cal["follower"][j]["range_max"] - cal["follower"][j]["range_min"]
        rr = cal["replay"][j]["range_max"] - cal["replay"][j]["range_min"]
        # 같은 û(=90, 반범위의 절반)에 해당하는 물리 각도(도)
        ang_f = 90 / 180 * rf / 2 * 360 / 4096
        ang_r = 90 / 180 * rr / 2 * 360 / 4096
        rows.append({"joint": j, "range_follower": rf, "range_replay": rr, "rel_diff_pct": round(100 * (rr - rf) / rf, 1),
                     "deg_at_u90_follower": round(ang_f, 1), "deg_at_u90_replay": round(ang_r, 1),
                     "deg_diff": round(ang_r - ang_f, 1),
                     "deg_per_u_follower": round(rf / 2 * 360 / 4096 / 180, 3)})
    res["V13_calibration_scale"] = rows
    res["V13_note"] = "저장소의 follower와 replay 교정 파일(서로 다른 팔 또는 시점)에서 읽은 범위. û=180이 반범위에 해당한다는 식 (1)-(2)를 적용"
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)

# ------------------------------------------------------------------ 요약 출력
print("V1 불일치:", [(r['split'], r['policy'], r['task'], r['recomputed_mean'], r['recomputed_sd'], r['table_mean'], r['table_sd']) for r in res["V1_mismatch"]])
print("V2 불일치:", [(r['split'], r['policy'], r['recomputed_mean'], r['recomputed_sd'], r['table_mean'], r['table_sd']) for r in res["V2_mismatch"]])
print("V3 부록 Avg 불일치:", [(r['split'], r['policy'], r['task'], r['appendix_avg'], r['recomputed_mean']) for r in res["V3_appendix_avg_mismatch"]])
print("V4", res["V4_trials"])
print("V5 요약", res["V5_summary"], res["V5_mde"])
for r in repro_rows:
    print("  ", r["split"], r["policy"], r["orig_overall"], r["repro_overall"], r["diff"], "sim_sd", r["sim_sd_overall"],
          "within", r["tasks_within_orig_sd"], "/", r["n_tasks"], "exp", r["expected_frac_within_sd_under_same_probs"],
          "agree", r["scene_binary_agreement"], "r_task", r["r_task"], "r_scene", r["r_scene"], "t6", r["table6_orig_avg"], r["table6_repro_avg"], r["appendix_repro_avg"])
print("V5 rank", res["V5_rank"])
print("V5 fisher", [(f['split'], f['policy'], f['fisher_p']) for f in fi])
print("V6", [(r["split"], r["policy"], r["reported_overall_sd"], r["binomial_sd_bias_corrected"], r["round_pair_corr_mean"]) for r in rv], res["V6_pooled_variance_ratio"])
print("V5 T6 diff", t6_diff); print("V8 m8", m8)
print("V7", [(r["split"], r["policy"], r["mean"], r["n"], r["wilson_ci"], r["cluster_boot_ci"]) for r in ci_rows])
print("V8 adj", [(r["split"], r["a"], r["b"], r["diff"], r["cluster_boot_ci"], r["excludes0"], r["welch_round_p"], r["scene_sign_p"]) for r in adj])
print("V8 need", [(r["split"], r["a"], r["b"], r["diff"], r["scene_diff_sd"], r["scenes_needed_80pct_power"]) for r in adj])
print("V8 sig", res["V8_sig_count"], res["V8_id_ood_rank"])
print("V9", {s: {k: v for k, v in floor[s].items() if k in ("cells", "zero_cells", "cells_le_0.13")} for s in floor})
print("V10", rows7)
print("V11", res["V11_cost"], res["V11_time"])
print("V12 mismatch", res["V12_cells_total"], cmp_rows, v1avg, rep_chg, sel)
print("V13", res.get("V13_calibration_scale"))
