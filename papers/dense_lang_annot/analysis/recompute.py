"""DeMiAn (arXiv:2605.17077 v1) 표·본문 수치 재계산과 검정.

입력: paper/paper.txt (pdftotext -layout) 의 표 2·7 행을 읽고, 표 3·5·8과 본문·부록 A.3 수치는 원문 값을 옮겨 적는다.
공식 저장소(repo/, 커밋 5ab4f27) 의 라우팅·보상 표와 평가 시드 규칙, Hugging Face 주석 데이터 manifest 값도 옮겨 적어 견준다.
출력: analysis/recompute_results.json
실행: python3 analysis/recompute.py   (numpy, scipy; 1초 안)

시행 수 가정(문장에도 적음):
  - 표 2 RoboCasa 칸: 과제당 100회(부록 B.2 "5 seeds x 20 episodes", 표 6 Test 1,700회). k = round(100 p).
  - 표 7 MolmoSpaces 칸: 벤치마크당 180회(표 6 Test 180, 1,620회). k = round(180 p)라 +-1 오차가 있다.
  - 표 8(RoboCasa Dev): 표 6 Dev 340회(과제당 20회)와 1,700회 두 경우를 본다.
  - 표 5 composite: 과제 18개 x 20회 = 360회(본문). 과제별 값이 없어 합동 비교만 한다.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TXT = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8").splitlines()

TASKS = ["CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "OpenCabinet", "OpenDrawer",
         "OpenStandMixerHead", "PnPCounterToCabinet", "PnPCounterToStove", "PnPDrawerToCounter", "PnPSinkToCounter",
         "PnPToasterToCounter", "SlideDishwasherRack", "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave",
         "TurnOnSinkFaucet"]
ROWS = ["Baseline", "Physical Motion", "Scene Composition", "Arm Pose", "Reasoning", "w/ instructor", "oracle"]
FIXED = ROWS[:5]
LABEL_RE = [("Baseline", r"^\s*Baseline\b"), ("Physical Motion", r"^\s*Physical Motion\b"),
            ("Scene Composition", r"^\s*Scene Composition\b"), ("Arm Pose", r"^\s*Arm Pose\b"),
            ("Reasoning", r"^\s*Reasoning\b"), ("w/ instructor", r"^\s*w/ [Ii]nstructor\b"),
            ("oracle", r"^\s*Per-task Best \(oracle\)")]
NUM = re.compile(r"(?<![\w.])\.\d\d\b")


def parse_block(start_pat, stop_pat, n_expected):
    """표 하나를 읽어 {'VLA': {row: [values]}, 'WAM': {...}} 를 돌려준다."""
    i0 = next(i for i, l in enumerate(TXT) if re.search(start_pat, l))
    i1 = next(i for i in range(i0 + 1, len(TXT)) if re.search(stop_pat, TXT[i]))
    out, cur = {}, None
    for l in TXT[i0:i1]:
        if "DeMiAn VLA" in l and "Vision" not in l:
            cur = "VLA"; out[cur] = {}; continue
        if "DeMiAn WAM" in l and "World" not in l:
            cur = "WAM"; out[cur] = {}; continue
        if cur is None:
            continue
        for name, pat in LABEL_RE:
            if re.search(pat, l):
                vals = [float(x) for x in NUM.findall(l)]
                if len(vals) == n_expected:
                    out[cur][name] = vals
                break
    return out


T2 = parse_block(r"^Table 2: Success rate", r"^4\.1\s+RQ1", 23)
T7 = parse_block(r"^Table 7: Per-benchmark", r"^C\s+Extended Results", 12)
for b in ("VLA", "WAM"):
    assert list(T2[b]) == ROWS, (b, list(T2[b]))
    assert list(T7[b]) == ROWS, (b, list(T7[b]))

R = {"source": "arXiv:2605.17077v1 paper.txt", "assumptions": {
    "robocasa_n_per_task": 100, "molmospaces_n_per_bench": 180, "table8_n": [340, 1700], "composite_n": 360}}


def r2(x, d=4):
    return None if x is None else round(float(x), d)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [r2(c - h), r2(c + h)]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(ps):
    m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def cmh(k1, k2, n):
    """과제로 층화한 Cochran-Mantel-Haenszel (보정 없음), 층마다 두 군 n회."""
    num, var = 0.0, 0.0
    for a, c in zip(k1, k2):
        m1 = a + c; N = 2 * n
        if m1 in (0, N):
            continue
        num += a - n * m1 / N
        var += n * n * m1 * (N - m1) / (N * N * (N - 1))
    chi = num * num / var
    return {"chi2": r2(chi, 3), "p": float(stats.chi2.sf(chi, 1)), "sum_diff": int(sum(k1) - sum(k2))}


# ---------------------------------------------------------------- V1 평균 재계산
v1 = {}
for b in ("VLA", "WAM"):
    rows = {}
    for name, v in T2[b].items():
        rc, rc_avg = v[:17], v[17]
        fam, ms_avg = v[18:22], v[22]
        rows[name] = {"robocasa_mean17": r2(np.mean(rc)), "robocasa_reported": rc_avg,
                      "robocasa_diff_pp": r2(100 * (np.mean(rc) - rc_avg), 2),
                      "molmo_mean4": r2(np.mean(fam)), "molmo_reported": ms_avg,
                      "molmo_diff_pp": r2(100 * (np.mean(fam) - ms_avg), 2)}
    v1[b] = rows
R["V1_table2_averages"] = v1

# ---------------------------------------------------------------- V2 표 7 -> 표 2 가족 요약
v2 = {}
for b in ("VLA", "WAM"):
    rows = {}
    for name in ROWS:
        t7 = T7[b][name]
        pick_sh = (t7[0] + t7[1]) / 2; pnp_sh = (t7[4] + t7[5]) / 2
        derived = [pick_sh, pnp_sh, t7[8], t7[11]]
        rep = T2[b][name][18:22]
        rows[name] = {"derived_pick_pnp_nextto_color": [r2(x, 3) for x in derived], "table2": rep,
                      "max_abs_diff": r2(max(abs(x - y) for x, y in zip(derived, rep)), 3),
                      "t7_pick_avg_check": r2(np.mean(t7[0:3]) - t7[3], 3),
                      "t7_pnp_avg_check_3way": r2(np.mean(t7[4:7]) - t7[7], 3),
                      "t7_pnp_avg_check_stdhard": r2(pnp_sh - t7[7], 3),
                      "t7_nextto_avg_check": r2(np.mean(t7[8:10]) - t7[10], 3)}
    v2[b] = rows
R["V2_table7_to_table2"] = v2

# ---------------------------------------------------------------- V3 오라클 행 규칙
v3 = {}
for tab, T, cols in (("table2", T2, list(range(17)) + [18, 19, 20, 21]), ("table7", T7, [0, 1, 2, 4, 5, 6, 8, 9, 11])):
    for b in ("VLA", "WAM"):
        fixed = np.array([T[b][r] for r in FIXED]); inst = np.array(T[b]["w/ instructor"]); orc = np.array(T[b]["oracle"])
        mx5 = fixed.max(0); mx6 = np.maximum(mx5, inst)
        match5 = [c for c in cols if abs(orc[c] - mx5[c]) < 1e-9]
        match6 = [c for c in cols if abs(orc[c] - mx6[c]) < 1e-9]
        only6 = [c for c in cols if abs(orc[c] - mx6[c]) < 1e-9 and abs(orc[c] - mx5[c]) > 1e-9]
        neither = [c for c in cols if abs(orc[c] - mx5[c]) > 1e-9 and abs(orc[c] - mx6[c]) > 1e-9]
        inst_gt = [c for c in cols if inst[c] > orc[c] + 1e-9]
        v3[f"{tab}_{b}"] = {"n_cols": len(cols), "match_max_of_5_fixed": len(match5), "match_max_incl_instructor": len(match6),
                            "cols_only_incl_instructor": only6, "cols_match_neither": neither,
                            "cols_instructor_above_oracle": inst_gt,
                            "instructor_minus_oracle_pp": {str(c): r2(100 * (inst[c] - orc[c]), 1) for c in inst_gt}}
        if tab == "table2":
            v3[f"{tab}_{b}"]["oracle_robocasa_mean_of_colmax"] = r2(mx5[:17].mean())
            v3[f"{tab}_{b}"]["oracle_robocasa_reported"] = T[b]["oracle"][17]
            v3[f"{tab}_{b}"]["instructor_above_oracle_tasks"] = [TASKS[c] for c in inst_gt if c < 17]
R["V3_oracle_rule"] = v3

# ---------------------------------------------------------------- V4 본문 수치
vla, wam = T2["VLA"], T2["WAM"]
ti = {t: i for i, t in enumerate(TASKS)}
R["V4_text_claims"] = {
    "SlideDishwasherRack_base_PM": [vla["Baseline"][ti["SlideDishwasherRack"]], vla["Physical Motion"][ti["SlideDishwasherRack"]]],
    "CoffeeSetupMug_base_PM": [vla["Baseline"][ti["CoffeeSetupMug"]], vla["Physical Motion"][ti["CoffeeSetupMug"]]],
    "CloseToasterOvenDoor_base_PM": [vla["Baseline"][ti["CloseToasterOvenDoor"]], vla["Physical Motion"][ti["CloseToasterOvenDoor"]]],
    "molmo_pick_SC_minus_base_pp": r2(100 * (vla["Scene Composition"][18] - vla["Baseline"][18]), 1),
    "molmo_nextto_R_minus_base_pp": r2(100 * (vla["Reasoning"][20] - vla["Baseline"][20]), 1),
    "robocasa_vla_avgs": {r: vla[r][17] for r in ROWS},
    "molmo_vla_avgs": {r: vla[r][22] for r in ROWS},
    "robocasa_wam_avgs": {r: wam[r][17] for r in ROWS},
    "molmo_wam_avgs": {r: wam[r][22] for r in ROWS},
    "claim_inst_minus_base_robocasa_pp": r2(100 * (vla["w/ instructor"][17] - vla["Baseline"][17]), 1),
    "claim_oracle_minus_inst_robocasa_pp": r2(100 * (vla["oracle"][17] - vla["w/ instructor"][17]), 1),
    "claim_oracle_minus_inst_molmo_pp": r2(100 * (vla["oracle"][22] - vla["w/ instructor"][22]), 1),
    "wam_inst_minus_base_robocasa_pp": r2(100 * (wam["w/ instructor"][17] - wam["Baseline"][17]), 1),
}

# ---------------------------------------------------------------- V5 검정 (RoboCasa 과제당 100회)
N_RC = 100


def k_of(vals, n):
    return [int(round(v * n)) for v in vals]


v5 = {}
for b in ("VLA", "WAM"):
    T = T2[b]
    kb = k_of(T["Baseline"][:17], N_RC)
    res = {}
    for arm in ["Physical Motion", "Scene Composition", "Arm Pose", "Reasoning", "w/ instructor"]:
        ka = k_of(T[arm][:17], N_RC)
        pooled_p = fisher(sum(ka), 1700, sum(kb), 1700)
        per = [fisher(a, N_RC, c, N_RC) for a, c in zip(ka, kb)]
        adj = holm(per)
        sig = [TASKS[i] + (" +" if ka[i] > kb[i] else " -") for i in range(17) if adj[i] < 0.05]
        res[arm] = {"k_total": sum(ka), "k_base_total": sum(kb), "pooled_fisher_p": pooled_p,
                    "wilson_arm": wilson(sum(ka), 1700), "wilson_base": wilson(sum(kb), 1700),
                    "cmh_by_task": cmh(ka, kb, N_RC), "per_task_holm_sig": sig,
                    "n_tasks_up": int(sum(a > c for a, c in zip(ka, kb))), "n_tasks_down": int(sum(a < c for a, c in zip(ka, kb))),
                    "sign_test_p": float(stats.binomtest(int(sum(a > c for a, c in zip(ka, kb))),
                                                         int(sum(a != c for a, c in zip(ka, kb)))).pvalue)}
    v5[b] = res
R["V5_robocasa_tests"] = v5

# ---------------------------------------------------------------- V6 MolmoSpaces 벤치마크 9개 (180회 가정)
N_MS = 180
BENCH = ["Pick Std", "Pick Hard", "Pick OOD", "P+P Std", "P+P Hard", "P+P OOD", "NextTo ID", "NextTo OOD", "Color"]
BCOL = [0, 1, 2, 4, 5, 6, 8, 9, 11]
v6 = {}
for b in ("VLA", "WAM"):
    T = T7[b]
    kb = [int(round(T["Baseline"][c] * N_MS)) for c in BCOL]
    res = {}
    for arm in ["Physical Motion", "Scene Composition", "Arm Pose", "Reasoning", "w/ instructor"]:
        ka = [int(round(T[arm][c] * N_MS)) for c in BCOL]
        per = [fisher(a, N_MS, c, N_MS) for a, c in zip(ka, kb)]
        adj = holm(per)
        res[arm] = {"pooled_diff_pp": r2(100 * (sum(ka) - sum(kb)) / (9 * N_MS), 2),
                    "cmh_by_bench": cmh(ka, kb, N_MS),
                    "holm_sig": [BENCH[i] + (" +" if ka[i] > kb[i] else " -") for i in range(9) if adj[i] < 0.05],
                    "min_raw_p": r2(min(per), 4)}
    v6[b] = res
R["V6_molmospaces_tests"] = v6


# ---------------------------------------------------------------- V7 과제 x 측면 상호작용 (이항 GLM)
def logit_glm_deviance(K, n, design):
    """K: (cells,), design: (cells, p). IRLS 로지스틱. 이탈도(포화 모형 대비)를 돌려준다."""
    y = K / n; beta = np.zeros(design.shape[1])
    for _ in range(100):
        eta = design @ beta; mu = 1 / (1 + np.exp(-eta)); mu = np.clip(mu, 1e-9, 1 - 1e-9)
        w = n * mu * (1 - mu); z = eta + (y - mu) / (mu * (1 - mu))
        WX = design * w[:, None]
        new = np.linalg.lstsq(design.T @ WX + 1e-8 * np.eye(design.shape[1]), WX.T @ z, rcond=None)[0]
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new; break
        beta = new
    mu = np.clip(1 / (1 + np.exp(-(design @ beta))), 1e-12, 1 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(K > 0, K * np.log(K / (n * mu)), 0.0)
        t2 = np.where(n - K > 0, (n - K) * np.log((n - K) / (n * (1 - mu))), 0.0)
    return float(2 * np.sum(t1 + t2))


def interaction_test(table, n, ntask, rows):
    K = np.array([[int(round(table[r][t] * n)) for r in rows] for t in range(ntask)], float)
    cells_t = np.repeat(np.arange(ntask), len(rows)); cells_a = np.tile(np.arange(len(rows)), ntask)
    Kf = K.ravel()
    X = np.zeros((len(Kf), 1 + (ntask - 1) + (len(rows) - 1))); X[:, 0] = 1
    for i, (t, a) in enumerate(zip(cells_t, cells_a)):
        if t > 0: X[i, t] = 1
        if a > 0: X[i, ntask - 1 + a] = 1
    dev = logit_glm_deviance(Kf, n, X)
    df = (ntask - 1) * (len(rows) - 1)
    return {"deviance_additive": r2(dev, 2), "df": df, "p": float(stats.chi2.sf(dev, df)), "dispersion": r2(dev / df, 3)}


v7 = {}
for b in ("VLA", "WAM"):
    T = T2[b]
    v7[f"robocasa_{b}_5rows"] = interaction_test(T, N_RC, 17, FIXED)
    v7[f"robocasa_{b}_4aspects"] = interaction_test(T, N_RC, 17, FIXED[1:])
    T7b = {r: [T7[b][r][c] for c in BCOL] for r in FIXED}
    v7[f"molmo_{b}_5rows"] = interaction_test(T7b, N_MS, 9, FIXED)
    # 과제마다 1위 행(동점 포함)
    win = Counter()
    for t in range(17):
        best = max(T[r][t] for r in FIXED)
        for r in FIXED:
            if abs(T[r][t] - best) < 1e-9:
                win[r] += 1
    v7[f"robocasa_{b}_wins_incl_ties"] = dict(win)
    v7[f"robocasa_{b}_unique_wins"] = dict(Counter(
        [r for t in range(17) for r in FIXED if T[r][t] > max(T[q][t] for q in FIXED if q != r) + 1e-9]))
R["V7_interaction"] = v7

# ---------------------------------------------------------------- V8 표 8 (Dev) 정수 격자
T8 = {"Baseline": 44.3, "GT physical_motion": 46.1, "GT scene_composition": 48.4, "GT arm_pose": 47.4,
      "GT reasoning": 50.1, "Random per-episode": 46.6, "SFT Instructor": 50.4, "Oracle": 52.4}


def lattice_ok(pct, n):
    k = round(pct / 100 * n)
    return any(round(100 * kk / n, 1) == pct for kk in (k - 1, k, k + 1))


R["V8_table8_lattice"] = {n: {k: lattice_ok(v, n) for k, v in T8.items()} for n in (340, 1700)}
R["V8_table8_lattice"]["deltas_check"] = {k: r2(v - 44.3, 1) for k, v in T8.items()}
R["V8_table8_lattice"]["inst_minus_random"] = r2(50.4 - 46.6, 1)
t8tests = {}
for n in (340, 1700):
    k = {a: round(v / 100 * n) for a, v in T8.items()}
    t8tests[n] = {"SFT_vs_random": fisher(k["SFT Instructor"], n, k["Random per-episode"], n),
                  "SFT_vs_baseline": fisher(k["SFT Instructor"], n, k["Baseline"], n),
                  "GTreasoning_vs_baseline": fisher(k["GT reasoning"], n, k["Baseline"], n),
                  "oracle_vs_SFT": fisher(k["Oracle"], n, k["SFT Instructor"], n)}
R["V8_table8_tests"] = t8tests
# 표 8(Dev) 과 표 2(Test) VLA 의 비슷한 값
R["V8_table8_vs_table2"] = {"table8_baseline": 44.3, "table2_baseline_avg": vla["Baseline"][17] * 100,
                            "table8_oracle": 52.4, "table2_oracle_avg": vla["oracle"][17] * 100,
                            "table8_sft": 50.4, "table2_instructor_avg": vla["w/ instructor"][17] * 100,
                            "table8_GT_reasoning": 50.1, "table2_reasoning_trained_avg": vla["Reasoning"][17] * 100}

# ---------------------------------------------------------------- V9 표 3 비동기
steps, secs, horizon, chunk = 21.9, 1.87, 400, 8
R["V9_async"] = {"steps_per_s": r2(steps / secs, 2), "ms_per_step": r2(1000 * secs / steps, 1),
                 "frac_of_400_unannotated": r2(steps / horizon, 4),
                 "median_23_is_multiple_of_8": 23 % chunk == 0,
                 "sync_vs_async_fisher_p_n1700": fisher(round(.495 * 1700), 1700, round(.49 * 1700), 1700),
                 "table3_sync_time_listed": 0, "caption_says_sync_latency_delays_policy": True}

# ---------------------------------------------------------------- V10 표 5 composite (360회)
T5 = {"fix_base": 13, "fix_demian": 15, "dyn_base_gt": 19, "dyn_demian_gt": 22, "dyn_demian_instr": 18}
ph1 = {"fix_base": 50, "fix_demian": 52, "dyn_base_gt": 57, "dyn_demian_gt": 65, "dyn_demian_instr": 61}
n5 = 360
kk = {a: round(v / 100 * n5) for a, v in T5.items()}
k1 = {a: round(v / 100 * n5) for a, v in ph1.items()}
R["V10_composite"] = {
    "full_task_k": kk,
    "fix_demian_vs_base_p": fisher(kk["fix_demian"], n5, kk["fix_base"], n5),
    "dyn_demian_gt_vs_base_gt_p": fisher(kk["dyn_demian_gt"], n5, kk["dyn_base_gt"], n5),
    "dyn_instr_vs_base_gt_p": fisher(kk["dyn_demian_instr"], n5, kk["dyn_base_gt"], n5),
    "dyn_demian_gt_vs_fix_base_p": fisher(kk["dyn_demian_gt"], n5, kk["fix_base"], n5),
    "dyn_demian_gt_minus_fix_base_pp": 22 - 13,
    "phase1_instr_vs_base_gt_p": fisher(k1["dyn_demian_instr"], n5, k1["dyn_base_gt"], n5),
    "wilson_dyn_demian_gt": wilson(kk["dyn_demian_gt"], n5), "wilson_dyn_base_gt": wilson(kk["dyn_base_gt"], n5),
    "mde_80pct_power_at_19pct_pp": None,
}
# 19% 기준에서 80% 검정력(양측 0.05)으로 구분되는 차이
p0 = 0.19
for d in np.arange(0.01, 0.3, 0.001):
    p1 = p0 + d; pb = (p0 + p1) / 2
    se0 = math.sqrt(2 * pb * (1 - pb) / n5); se1 = math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n5)
    if (d - 1.959964 * se0) / se1 >= 0.8416:
        R["V10_composite"]["mde_80pct_power_at_19pct_pp"] = r2(100 * d, 1); break

# ---------------------------------------------------------------- V11 주석 비용 (부록 A.3)
P_act, X_in, X_out = 3e9, 8200, 150
F_call = 2 * P_act * (X_in + X_out)
F_cap = 1e6 * F_call
usd = 1e6 * (X_in * 0.13 / 1e6 + X_out * 0.52 / 1e6)
save, frac = 1.3e20, 0.62
C_B = save / frac; C_D = C_B - save
R["V11_cost"] = {"F_call": F_call, "F_cap_1aspect_1M": F_cap, "F_cap_4aspects_1M": 4 * F_cap,
                 "usd_1aspect": r2(usd, 1), "usd_per_call": r2(usd / 1e6, 6), "usd_4aspects": r2(4 * usd, 1),
                 "implied_baseline_compute": C_B, "implied_demian_compute": C_D,
                 "implied_demian_training_if_1aspect_charged": C_D - F_cap,
                 "annotation_share_of_demian_budget_1aspect": r2(F_cap / C_D, 3),
                 "four_aspects_exceed_demian_budget": 4 * F_cap > C_D,
                 "egoverse_50k_4aspects_if_same_tokens": 4 * 5e4 * F_call}
# pi0.5 학습 FLOPs 대략값(가정: 3.3B 파라미터, 표본당 800토큰, 6ND, 배치 256)
per_step = 6 * 3.3e9 * 800 * 256
R["V11_cost"]["pi05_train_flops_per_step_assumed"] = per_step
R["V11_cost"]["steps_equivalent_of_baseline_compute"] = r2(C_B / per_step, 0)
R["V11_cost"]["steps_equivalent_of_1aspect_annotation"] = r2(F_cap / per_step, 0)
R["V11_cost"]["assumption"] = "pi0.5: 3.3e9 params, 800 tokens/sample (2 views x 256 + text + action), 6ND, batch 256"

# ---------------------------------------------------------------- V12 저장소 라우팅 표와 표 2 비교
routing = {"CloseBlenderLid": "agent_arm_start_state", "CloseFridge": "current_action",
           "CloseToasterOvenDoor": "environment-simple", "CoffeeSetupMug": "None", "OpenCabinet": "current_action",
           "OpenDrawer": "action_for_policy", "OpenStandMixerHead": "environment-simple",
           "PnPCounterToCabinet": "current_action", "PnPCounterToStove": "environment-simple",
           "PnPDrawerToCounter": "action_for_policy", "PnPSinkToCounter": "None",
           "PnPToasterToCounter": "environment-simple", "SlideDishwasherRack": "None", "TurnOffStove": "None",
           "TurnOnElectricKettle": "None", "TurnOnMicrowave": "current_action", "TurnOnSinkFaucet": "current_action"}
KEY2ROW = {"None": "Baseline", "current_action": "Physical Motion", "environment-simple": "Scene Composition",
           "agent_arm_start_state": "Arm Pose", "reasoning-short": "Reasoning", "action_for_policy": None}
agree, rows12 = 0, []
for t, i in ti.items():
    best = max(vla[r][i] for r in FIXED)
    winners = [r for r in FIXED if abs(vla[r][i] - best) < 1e-9]
    routed = KEY2ROW[routing[t]]
    ok = routed in winners
    agree += ok
    rows12.append({"task": t, "routed": routing[t], "table2_winners": winners, "agree": ok,
                   "table2_value_of_routed": vla[routed][i] if routed else None, "table2_best": best,
                   "instructor": vla["w/ instructor"][i]})
R["V12_routing_vs_table2"] = {"agree": agree, "n": 17, "rows": rows12,
                              "routing_types": dict(Counter(routing.values())),
                              "top_weight": 0.8, "other_weights": [0.1, 0.1],
                              "reasoning_short_routed_tasks": 0}
# MolmoBot Dev 보상 표(저장소 runs/molmobot/reward_table_mix5_argmax) 격자
mb = {"pick_std": [0.8, 0.9, 0.85, 0.9, 0.85], "pnp_std": [0.55, 0.65, 0.6, 0.55, 0.7],
      "pick_hard": [0.5, 0.35, 0.45, 0.35, 0.4], "pick_ood": [0.5, 0.4, 0.35, 0.45, 0.5],
      "pnp_nextto": [0.2778, 0.3333, 0.4444, 0.1667, 0.2778], "pnp_color": [0.55, 0.6, 0.55, 0.6, 0.25]}
R["V12_molmobot_dev_table"] = {
    "n20_grid": {k: all(abs(v * 20 - round(v * 20)) < 1e-6 for v in vals) for k, vals in mb.items()},
    "n18_grid_nextto": all(abs(v * 18 - round(v * 18)) < 0.01 for v in mb["pnp_nextto"]),
    "se_at_p05_n20": r2(math.sqrt(0.25 / 20), 3),
    "pnp_std_argmax_vs_second_fisher_p": fisher(14, 20, 13, 20)}

# ---------------------------------------------------------------- V13 평가 시드 겹침 (run_robocasa_eval.py)
def env_seed_multiplicity(base_seeds, n_ep):
    c = Counter(s + e for s in base_seeds for e in range(n_ep))
    return {"n_episodes": len(base_seeds) * n_ep, "distinct_env_seeds": len(c),
            "max_multiplicity": max(c.values()), "multiplicity_hist": dict(Counter(c.values()))}


R["V13_seed_overlap"] = {"rule": "ep_seed = base_seed + task_idx*10000 + ep",
                         "test_5x20": env_seed_multiplicity(range(42, 47), 20),
                         "test_5x100_slurm_default": env_seed_multiplicity(range(42, 47), 100),
                         "dev_5x4": env_seed_multiplicity(range(123, 128), 4),
                         "dev_5x20": env_seed_multiplicity(range(123, 128), 20)}
# 같은 장면이 묶여 있을 때의 유효 표본 수: 장면 간 상관 rho, 장면 반복 m_i -> n_eff = n^2 / sum(m_i^2 rho + m_i (1-rho))
mult = Counter(s + e for s in range(42, 47) for e in range(20))
ms = np.array(list(mult.values()), float)
neff = {}
for rho in (0.0, 0.2, 0.5, 1.0):
    neff[str(rho)] = r2(ms.sum() ** 2 / np.sum(ms * ms * rho + ms * (1 - rho)), 1)
R["V13_seed_overlap"]["n_eff_by_icc_test_5x20"] = neff

# ---------------------------------------------------------------- V14 주석 데이터 규모 (HF manifest, 2026-06-10)
man = {"Pick": (501557, 359551, 359550), "PnP": (874429, 257698, 88474), "NextTo": (370709, 102825, 71112),
       "Color": (149098, 23186, 23185)}
R["V14_annotation_scale"] = {
    "released_complete_total_readme": 542321,
    "released_complete_total_manifest": sum(v[2] for v in man.values()),
    "manifest_unique_records_total": sum(v[1] for v in man.values()),
    "manifest_lines_in_total": sum(v[0] for v in man.values()),
    "pnp_arm_pose_coverage": 88475, "pnp_unique": 257698,
    "paper_claims": {"molmobot_clips": "1M", "table2_subset": 223000, "subset_fraction": 0.2},
    "subset_implied_total": 223000 / 0.2,
    "molmobot_paper_note": "MolmoBot 원 논문(arXiv:2603.16861)의 궤적 수는 이 표에 넣지 않음"}

# ---------------------------------------------------------------- V15 T=2, top-3 softmax 가중 (부록 C.2, robocasa_dataset.py)
def soft_top3(ws, T=2.0, k=3):
    e = np.exp(np.asarray(ws, float) / T)
    idx = np.argsort(-e, kind="stable")[:k]
    p = np.zeros_like(e); p[idx] = e[idx]
    return p / p.sum()


def top3_summary(name_to_ws):
    rows = {}
    for name, ws in name_to_ws.items():
        p = np.sort(soft_top3(ws))[::-1][:3]
        rows[name] = [r2(x, 3) for x in p]
    tops = [v[0] for v in rows.values()]
    return {"weights_sorted_top3": rows, "top1_weight_min": min(tops), "top1_weight_max": max(tops),
            "top1_weight_mean": r2(np.mean(tops), 3)}


v15 = {"rule": "p_k ∝ exp(w_k / 2) for the 3 largest w_k, others 0 (w = success rate in [0, 1])",
       "upper_bound_top1_if_w_1_0_0": r2(soft_top3([1.0, 0.0, 0.0])[0], 3),
       "uniform_top3": r2(1 / 3, 3)}
# 표 2 VLA RoboCasa 과제별 (기준선 + 측면 4개, 시험 성공률)
v15["table2_vla_robocasa"] = top3_summary({t: [vla[r][i] for r in FIXED] for t, i in ti.items()})
v15["table2_wam_robocasa"] = top3_summary({t: [wam[r][i] for r in FIXED] for t, i in ti.items()})
# 저장소 MolmoBot Dev 보상 표 (runs/molmobot/reward_table_mix5_argmax/reward_table.json, 0-1 비율)
v15["repo_molmobot_dev_table"] = top3_summary(mb)
# 표 8 집계 (백분율을 비율로)
v15["table8_aggregate"] = top3_summary({"dev_agg": [.443, .461, .484, .474, .501]})
# 같은 규칙에 백분율(0-100)을 그대로 넣었을 때 (대조용)
v15["if_percent_units_table2_vla"] = top3_summary({t: [100 * vla[r][i] for r in FIXED] for t, i in ti.items()})
v15["repo_robocasa_routing_table_weights"] = [0.8, 0.1, 0.1]
v15["repo_molmobot_instructor_target"] = "argmax (reward_table_mix5_argmax)"
R["V15_softmax_top3"] = v15

out = ROOT / "analysis" / "recompute_results.json"
out.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out.relative_to(ROOT))
for k in ("V1_table2_averages",):
    for b in ("VLA", "WAM"):
        print(b, {r: (v["robocasa_diff_pp"], v["molmo_diff_pp"]) for r, v in R[k][b].items()})
print("V3", json.dumps(R["V3_oracle_rule"], ensure_ascii=False)[:1500])
print("V5 VLA inst", R["V5_robocasa_tests"]["VLA"]["w/ instructor"])
print("V5 VLA PM", R["V5_robocasa_tests"]["VLA"]["Physical Motion"])
print("V5 WAM inst", R["V5_robocasa_tests"]["WAM"]["w/ instructor"])
print("V6", json.dumps(R["V6_molmospaces_tests"], ensure_ascii=False)[:1200])
print("V7", R["V7_interaction"])
print("V8", R["V8_table8_lattice"], R["V8_table8_tests"])
print("V9", R["V9_async"]); print("V10", R["V10_composite"]); print("V11", R["V11_cost"])
print("V12", R["V12_routing_vs_table2"]["agree"], [(r["task"], r["routed"], r["table2_winners"]) for r in R["V12_routing_vs_table2"]["rows"]])
print("V12mb", R["V12_molmobot_dev_table"]); print("V13", R["V13_seed_overlap"]); print("V14", R["V14_annotation_scale"])
print("V15", {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "weights_sorted_top3"})
              for k, v in R["V15_softmax_top3"].items()})
