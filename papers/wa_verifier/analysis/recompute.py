"""WAV (arXiv:2604.01985) 표·그림 수치 재계산.

입력: 논문 v2 표 1(본문에서 옮겨 적음), figure_read_results.json(그림 판독 값, figure_read.py가 만듦)
출력: recompute_results.json

시행 수: 표 1·그림 5·6·7의 오차 막대는 캡션대로 "3 seeds의 표준오차"로 보고 n=3을 가정한다.
"""
import json
import os
from itertools import combinations

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = json.load(open(os.path.join(HERE, "figure_read_results.json"), encoding="utf-8"))
TASKS = ["Can", "Lift", "Square", "PokeCube", "PullCube", "LiftPeg"]
NS = [200, 400, 600, 800, 1000]
N_SEED = 3

# 표 1 (v2 20쪽): 평균 ± 표준오차, 200 샘플 예산
TABLE1 = {
    "RND":         [(26.5, 0.7), (23.3, 0.8), (39.7, 0.8), (30.1, 0.9), (24.6, 0.8), (23.4, 0.7)],
    "Uncertainty": [(22.9, 0.6), (20.7, 0.6), (33.0, 0.7), (25.2, 0.7), (19.9, 0.5), (19.4, 0.6)],
    "Progress":    [(22.0, 0.6), (19.6, 0.6), (35.1, 0.7), (27.3, 0.7), (21.1, 0.6), (20.5, 0.8)],
    "Vanilla IDM": [(20.2, 0.2), (18.3, 0.5), (29.8, 0.7), (23.4, 0.6), (18.2, 0.5), (17.5, 0.5)],
    "Ours":        [(18.2, 0.5), (16.4, 0.4), (26.0, 0.3), (22.4, 0.5), (17.1, 0.4), (16.8, 0.5)],
}


def welch_from_se(m1, se1, m2, se2, n=N_SEED):
    t = (m1 - m2) / np.sqrt(se1 ** 2 + se2 ** 2)
    df = (se1 ** 2 + se2 ** 2) ** 2 / (se1 ** 4 / (n - 1) + se2 ** 4 / (n - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return float(t), float(df), float(p)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.zeros(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def wilcoxon_min_p(n):
    """부호 순위 검정에서 n쌍이 모두 한쪽일 때의 정확 p (양측, 단측)."""
    one = 0.5 ** n
    return 2 * one, one


def series(fig, panel_idx, name):
    res = FIG["figures"][fig][0][panel_idx]["series"][name]
    return [v for _, v in sorted(res)]


def bars(fig, panel_idx, group="figures"):
    return {b["name"]: (b["value"], b["half_err"]) for b in FIG[group][fig][0][panel_idx]["bars"]}


def n_to_reach(curve, target):
    """오차 곡선(NS에서 선형 보간)이 target 이하로 처음 내려오는 샘플 수. 1000까지 못 가면 None."""
    for i in range(len(NS)):
        if curve[i] <= target:
            if i == 0:
                return float(NS[0])
            x0, x1, y0, y1 = NS[i - 1], NS[i], curve[i - 1], curve[i]
            return float(x0 + (y0 - target) * (x1 - x0) / (y0 - y1))
    return None


def main():
    out = {"assumption": "오차 막대와 표 1의 ±는 3 seeds의 표준오차(n=3)로 가정", "n_seed": N_SEED}

    # 1. 표 1: Ours 대 Vanilla IDM, Ours 대 IDM이 아닌 기준선 가운데 둘째로 좋은 것 (Welch, Holm)
    t1 = []
    for j, task in enumerate(TASKS):
        o = TABLE1["Ours"][j]
        v = TABLE1["Vanilla IDM"][j]
        nonidm = sorted([(TABLE1[k][j], k) for k in ["RND", "Uncertainty", "Progress"]])
        best_non = nonidm[0]
        tv = welch_from_se(o[0], o[1], v[0], v[1])
        tn = welch_from_se(o[0], o[1], best_non[0][0], best_non[0][1])
        t1.append(dict(task=task, ours=o, vanilla=v, best_nonidm=best_non[1], best_nonidm_val=best_non[0],
                       diff_vs_vanilla=round(v[0] - o[0], 2), rel_vs_vanilla=round((v[0] - o[0]) / v[0], 4),
                       welch_vs_vanilla=tv, diff_vs_nonidm=round(best_non[0][0] - o[0], 2),
                       rel_vs_nonidm=round((best_non[0][0] - o[0]) / best_non[0][0], 4), welch_vs_nonidm=tn))
    pv = holm([r["welch_vs_vanilla"][2] for r in t1])
    pn = holm([r["welch_vs_nonidm"][2] for r in t1])
    for r, a, b in zip(t1, pv, pn):
        r["holm_vs_vanilla"] = a
        r["holm_vs_nonidm"] = b
    out["table1_tests"] = t1
    out["table1_rel_mean"] = dict(vs_vanilla=float(np.mean([r["rel_vs_vanilla"] for r in t1])),
                                  vs_nonidm=float(np.mean([r["rel_vs_nonidm"] for r in t1])))
    out["wilcoxon_min_p"] = {f"n={n}": wilcoxon_min_p(n) for n in (3, 6, 18)}

    # 2. 표 1 대 그림 5의 200 지점 (그림 판독 값)
    diff = []
    for j, task in enumerate(TASKS):
        for k in TABLE1:
            fv = series("fig5", j, k)[0]
            diff.append(dict(task=task, method=k, table=TABLE1[k][j][0], fig5_200=fv, diff=round(fv - TABLE1[k][j][0], 2)))
    out["table1_vs_fig5"] = diff
    d = np.array([x["diff"] for x in diff])
    out["table1_vs_fig5_summary"] = dict(mean=float(d.mean()), max_abs=float(np.abs(d).max()),
                                         n_over_0_3=int((np.abs(d) > 0.3).sum()), n=len(d))

    # 3. "2배 표본 효율": Ours가 n0에서 낸 오차에 기준선이 닿는 샘플 수 / n0 (그림 판독 값, 선형 보간)
    eff = []
    for j, task in enumerate(TASKS):
        ours = series("fig5", j, "Ours")
        for b in ["RND", "Uncertainty", "Progress", "Vanilla IDM"]:
            cb = series("fig5", j, b)
            for i0, n0 in enumerate(NS[:3]):
                nb = n_to_reach(cb, ours[i0])
                eff.append(dict(task=task, baseline=b, n0=n0, ours_err=ours[i0],
                                n_baseline=None if nb is None else round(nb, 1),
                                ratio=None if nb is None else round(nb / n0, 3)))
    out["sample_efficiency"] = eff
    summ = {}
    for b in ["RND", "Uncertainty", "Progress", "Vanilla IDM"]:
        for n0 in NS[:3]:
            rs = [e["ratio"] for e in eff if e["baseline"] == b and e["n0"] == n0]
            ok = [r for r in rs if r is not None]
            summ[f"{b}@{n0}"] = dict(ratios=rs, median=float(np.median(ok)) if ok else None,
                                     n_ge_2=sum(1 for r in rs if r is None or r >= 2.0), n=len(rs))
    out["sample_efficiency_summary"] = summ
    # 같은 n에서 오차 비 (기준선/Ours)
    err_ratio = {}
    for b in ["RND", "Uncertainty", "Progress", "Vanilla IDM"]:
        err_ratio[b] = [[round(series("fig5", j, b)[i] / series("fig5", j, "Ours")[i], 3) for i in range(5)] for j in range(6)]
    out["fig5_error_ratio_baseline_over_ours"] = err_ratio

    # 4. 그림 7 (분포 안 하류 보상) - 여러 정의의 향상률
    names = ["Random", "Uncertainty", "Progress", "Vanilla IDM"]
    f7 = [bars("fig7", j) for j in range(6)]
    ours = np.array([b["Ours"][0] for b in f7])
    per = {k: np.array([b[k][0] for b in f7]) for k in names + ["Oracle"]}
    strongest = np.array([max(b[k][0] for k in names) for b in f7])
    strongest_non = np.array([max(b[k][0] for k in names[:3]) for b in f7])
    basemean = np.array([np.mean([b[k][0] for k in names]) for b in f7])
    defs = {
        "mean_ratio_vs_strongest(incl. Vanilla IDM)": float(np.mean(ours / strongest) - 1),
        "ratio_of_means_vs_strongest": float(ours.mean() / strongest.mean() - 1),
        "mean_ratio_vs_strongest_nonIDM": float(np.mean(ours / strongest_non) - 1),
        "ratio_of_means_vs_strongest_nonIDM": float(ours.mean() / strongest_non.mean() - 1),
        "mean_ratio_vs_baseline_mean": float(np.mean(ours / basemean) - 1),
        "mean_ratio_vs_random": float(np.mean(ours / per["Random"]) - 1),
        "mean_ratio_vs_uncertainty": float(np.mean(ours / per["Uncertainty"]) - 1),
        "mean_ratio_vs_progress": float(np.mean(ours / per["Progress"]) - 1),
        "mean_ratio_vs_vanilla": float(np.mean(ours / per["Vanilla IDM"]) - 1),
    }
    out["fig7_values"] = {t: f7[j] for j, t in enumerate(TASKS)}
    out["fig7_improvement_defs"] = defs
    out["fig7_per_task_vs_strongest"] = {t: round(float(ours[j] / strongest[j] - 1), 4) for j, t in enumerate(TASKS)}
    out["fig7_per_task_vs_strongest_nonIDM"] = {t: round(float(ours[j] / strongest_non[j] - 1), 4) for j, t in enumerate(TASKS)}
    w7 = []
    for j, t in enumerate(TASKS):
        o, v = f7[j]["Ours"], f7[j]["Vanilla IDM"]
        w7.append(dict(task=t, welch=welch_from_se(o[0], o[1], v[0], v[1])))
    hp = holm([w["welch"][2] for w in w7])
    for w, h in zip(w7, hp):
        w["holm"] = h
    out["fig7_ours_vs_vanilla_welch"] = w7

    # 5. 그림 6 (OOD, Ours=1로 정규화한 값으로 읽힘)
    f6 = [bars("fig6", j) for j in range(6)]
    shifts = ["Source", "Visual", "Objects & Interactions"]
    f6o = {}
    for s_i, sname in enumerate(shifts):
        err = f6[s_i]
        rew = f6[3 + s_i]
        dd = {}
        for k in names:
            dd[k] = dict(err=err[k][0], reward=rew[k][0],
                         reward_gain_rel=round(rew["Ours"][0] / rew[k][0] - 1, 4),
                         reward_gain_pts=round(rew["Ours"][0] - rew[k][0], 4),
                         err_reduction_rel=round(1 - err["Ours"][0] / err[k][0], 4),
                         welch_reward=welch_from_se(rew["Ours"][0], rew["Ours"][1], rew[k][0], rew[k][1]))
        meanb = np.mean([rew[k][0] for k in names])
        dd["vs_baseline_mean_reward_rel"] = round(float(rew["Ours"][0] / meanb - 1), 4)
        dd["vs_nonIDM_mean_reward_rel"] = round(float(rew["Ours"][0] / np.mean([rew[k][0] for k in names[:3]]) - 1), 4)
        dd["ours"] = dict(err=err["Ours"], reward=rew["Ours"])
        dd["oracle"] = dict(err=err["Oracle"], reward=rew["Oracle"])
        f6o[sname] = dd
    out["fig6"] = f6o

    # 6. MiniGrid 그림 4: v1 대 v2
    v1_err = bars("fig4", 2, group="figures_v1")
    v2_err = bars("fig4", 1)
    out["fig4_pred_error_v1_v2"] = {k: dict(v1=v1_err.get(k), v2=v2_err.get(k)) for k in v2_err}
    out["fig4_afs_v2"] = bars("fig4", 2)
    out["fig4_idm_acc"] = FIG["figures"]["fig4"][0][0]["bars"]
    out["fig4_rank_v1"] = FIG["figures_v1"]["fig4"][0][1]["bars"]
    # 그림 4 가운데·오른쪽: Ours 대 IDM 아닌 최선 기준선 (Progress), 시드 5, 오차 막대를 표본 표준편차로 가정
    # (wav_minigrid README가 "five-seed mean ± sample SD"라고 적음)
    f4t = {}
    for name, panel in [("pred_error", v2_err), ("afs", bars("fig4", 2))]:
        o, pgs = panel["Ours"], panel["Progress"]
        se1, se2 = o[1] / np.sqrt(5), pgs[1] / np.sqrt(5)
        f4t[name] = dict(ours=o, progress=pgs, welch_sd_n5=welch_from_se(o[0], se1, pgs[0], se2, n=5),
                         welch_if_se_n5=welch_from_se(o[0], o[1], pgs[0], pgs[1], n=5))
    out["fig4_tests"] = f4t
    # 정규 근사에서 Spearman -> Kendall 기대값: tau = (2/pi) asin(2 sin(pi rho / 6))
    rk = FIG["figures_v1"]["fig4"][0][1]["bars"]
    sp = {b["name"]: b["value"] for b in rk[:3]}
    kd = {b["name"]: b["value"] for b in rk[3:]}
    out["fig4_v1_kendall_expected_from_spearman_gaussian"] = {
        k: dict(spearman=sp[k], kendall=kd[k], expected=round(float(2 / np.pi * np.arcsin(2 * np.sin(np.pi * sp[k] / 6))), 3))
        for k in sp}

    # 7. 그림 10 산점도에서 순위 상관 (그림 판독 값, 방법마다 점 17개)
    sc = FIG["figures"]["fig10"][0][0]["series"]
    r10 = {}
    for k, pts in sc.items():
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        r10[k] = dict(n=len(pts), spearman=float(stats.spearmanr(x, y)[0]), kendall=float(stats.kendalltau(x, y)[0]),
                      pearson=float(stats.pearsonr(x, y)[0]))
    out["fig10_rank_from_scatter"] = r10

    # 8. 그림 9: Spearman (n=100) 의 근사 95% 구간 (Fisher z, se = 1.06/sqrt(n-3))
    f9 = []
    for j, t in enumerate(TASKS):
        b = bars("fig9", j)
        row = {}
        for k, (v, e) in b.items():
            z = np.arctanh(v)
            se = 1.06 / np.sqrt(100 - 3)
            row[k] = dict(rho=v, half_err_bar=e, ci95=[round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)])
        f9.append(dict(task=t, **row))
    out["fig9"] = f9

    # 9. 그림 3 (MiniGrid, 그림 판독 값)
    f3 = FIG["figures"]["fig3"][0]
    out["fig3"] = [dict(panel=i, wm=[v for _, v in sorted(p["series"]["World Model"])],
                        idm=[v for _, v in sorted(p["series"]["Inverse Model"])]) for i, p in enumerate(f3)]

    # 10. 데이터 수와 계산량
    out["minigrid_counts"] = dict(pretrain_plus_pool=28000 + 28273, plus_test=28000 + 28273 + 10368,
                                  table2_total=66641, text_total=56273)
    out["gpu_hours"] = dict(wav=40, baseline=36, ratio=40 / 36)

    # 11. 명제 F.10: 식 (25)/(26)의 비가 식 (27)과 같은지 무작위 값으로 확인
    rng = np.random.default_rng(0)
    chk = []
    for _ in range(5):
        ds, da, dz = int(rng.integers(10, 60)), int(rng.integers(1, 8)), int(rng.integers(1, 6))
        n = ds + da + int(rng.integers(5, 200))
        ss, sa, lam = rng.uniform(0.1, 2), rng.uniform(0.1, 2), rng.uniform(0.5, 3)
        ef = ss ** 2 * (ds + da) / (n - ds - da - 1)
        ei = lam ** 2 * da / ds * sa ** 2 * 2 * dz / (n - 2 * dz - 1)
        r27 = (ds + da) / (2 * dz) * ds / da * (ss / (lam * sa)) ** 2 * (n - 2 * dz - 1) / (n - ds - da - 1)
        chk.append(dict(ds=ds, da=da, dz=dz, n=n, ratio=ef / ei, eq27=r27))
    out["prop_f10_algebra"] = chk

    with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 요약 출력
    print("표1 Welch (Ours vs Vanilla / vs best non-IDM):")
    for r in t1:
        print(f"  {r['task']:9s} dV={r['diff_vs_vanilla']:5.2f} t={r['welch_vs_vanilla'][0]:5.2f} p={r['welch_vs_vanilla'][2]:.3f} holm={r['holm_vs_vanilla']:.3f} | "
              f"{r['best_nonidm']:11s} dN={r['diff_vs_nonidm']:5.2f} p={r['welch_vs_nonidm'][2]:.4f} holm={r['holm_vs_nonidm']:.4f}")
    print("rel mean", out["table1_rel_mean"], "wilcoxon min p", out["wilcoxon_min_p"])
    print("표1 vs 그림5:", out["table1_vs_fig5_summary"])
    for k, v in summ.items():
        print("  eff", k, v["ratios"], "median", v["median"], "n>=2", v["n_ge_2"])
    print("그림7 정의:", {k: round(v, 4) for k, v in defs.items()})
    print("그림7 과제별(최강 기준선 대비):", out["fig7_per_task_vs_strongest"])
    for w in w7:
        print("  fig7 welch", w["task"], [round(x, 3) for x in w["welch"]], round(w["holm"], 3))
    for s, dd in f6o.items():
        print("그림6", s, {k: (dd[k]["reward_gain_rel"], dd[k]["err_reduction_rel"], round(dd[k]["welch_reward"][2], 3)) for k in names},
              dd["vs_baseline_mean_reward_rel"], dd["vs_nonIDM_mean_reward_rel"])
    print("그림4 v1/v2:", out["fig4_pred_error_v1_v2"])
    print("Kendall 기대:", out["fig4_v1_kendall_expected_from_spearman_gaussian"])
    print("그림10:", r10)
    print("그림9:", [(r["task"], r["Ours"]["ci95"], r["Progress"]["ci95"]) for r in f9])
    print("F.10:", [(round(c["ratio"], 4), round(c["eq27"], 4)) for c in chk])


if __name__ == "__main__":
    main()
