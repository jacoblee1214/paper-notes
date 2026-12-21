"""PhysTacGen (arXiv:2610.08068 v1) 표와 본문 수치 재계산.

V1  표 1: PhysTacGen 대비 차이, 상대 차이, 지표 사이 순위 상관, 본문 서술 확인
V2  표 2: 프롬프트 출처 비교, 본문 서술(0.948 -> 0.964, LPIPS 0.002 차이), 표 1 일반 문구 행과의 순서
V3  데이터 수: 4,587쌍의 70%, 9:1 분할, 증강 배수, 452쌍 벤치마크와 시험 분할의 크기
V4  모순 비율 7.6 / 3.2 / 1.3%가 나올 수 있는 분모, N = 1,200 가정의 Fisher·Holm
V5  사람 선호 16 / 27 / 57%: 22명 x 452장 읽기의 Wilson 구간, 군집(참가자) 민감도, 최소 영상 수
V6  표 3: 평균·표본 SD, 상대 감소, 2회 쌍체·Welch 검정, 반올림 민감도, 상수 예측 상한(0.16, 0.04)
V7  GTPO 보상 산술: R_sem 범위와 잘리는 곳, 최대 보상 3.15, 묶음 4의 정규화 이점 성질
V8  접촉 가중 손실: 식 (8)대로면 제곱 오차 가중 25배, 가중 몫, 최소-최대 정규화 깊이의 문턱 0.5 비율
V9  legacy nFD -> Fréchet 거리 환산(평가 수 약 1.2k 가정), 공분산 계수
V10 식 (6) 깊이 채널 초기화의 첫 층 응답

논문에 없는 값(시행 수, 분모, 참가자 사이 SD 등)은 가정으로 이름을 붙여 결과에 적는다.
실행: python3 analysis/recompute.py  -> analysis/recompute_results.json (numpy, scipy, 1초 안)
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
SEED = 0

# 표 1 (§4.2): 방법, 조건, SSIM(높을수록 좋음), LPIPS(낮을수록), legacy nFD(낮을수록), 종류
T1 = [
    ("Pix2Pix", "RGB", 0.106, 0.819, 0.829, "외부"),
    ("Pix2Pix-Turbo", "RGB + generic prompt", 0.417, 0.692, 0.628, "외부"),
    ("VisGel (adapted)", "RGB + train reference", 0.715, 0.629, 0.433, "외부"),
    ("SDXL baseline", "physical text only", 0.190, 0.859, 0.838, "변형"),
    ("Mix-Fusion", "RGB + depth, physical text", 0.938, 0.617, 0.241, "변형"),
    ("Four-channel", "RGB + depth, generic text", 0.908, 0.637, 0.349, "변형"),
    ("PhysTacGen", "RGB + depth, GTPO text", 0.964, 0.559, 0.278, "본 방법"),
]
# 표 2 (§4.2): 프롬프트 출처, SSIM, LPIPS, legacy nFD
T2 = [("7-label classifier", 0.919, 0.557, 0.305), ("SFT", 0.948, 0.570, 0.255), ("GTPO", 0.964, 0.559, 0.278)]
# 표 3 (§4.3): Run 1, Run 2, 표의 평균, 표의 표본 SD
T3 = {
    "RGB only": (0.144, 0.147, 0.1455, 0.0021),
    "RGB + generated tactile": (0.132, 0.134, 0.1330, 0.0014),
    "RGB + real tactile (oracle)": (0.130, 0.132, 0.1310, 0.0014),
}
# 표 4 (§4.4)
T4 = {
    "7-label classifier": dict(SES=0.732, BLEU=29.3, ROUGE=52.7, PPL=12.9, Judge=2.94, Human=16),
    "SFT Qwen": dict(SES=0.461, BLEU=18.4, ROUGE=32.7, PPL=14.3, Judge=3.42, Human=27),
    "GTPO Qwen": dict(SES=0.586, BLEU=26.8, ROUGE=44.5, PPL=10.8, Judge=4.65, Human=57),
}
FOLD_BOUND = 0.05  # §4.3 "differed by less than 5% in SSIM/LPIPS"


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def r(x, d=4):
    return None if x is None else float(round(x, d))


def v1_table1():
    ours = T1[-1]
    rows = []
    for name, cond, s, l, f, kind in T1[:-1]:
        d_ssim, d_lpips, d_nfd = ours[2] - s, l - ours[3], f - ours[4]  # +이면 PhysTacGen이 좋음
        rows.append(dict(
            method=name, condition=cond, kind=kind,
            ssim_gap=r(d_ssim, 3), lpips_gap=r(d_lpips, 3), nfd_gap=r(d_nfd, 3),
            ssim_rel_to_ours=r(d_ssim / ours[2]), lpips_rel_to_ours=r(d_lpips / ours[3]), nfd_rel_to_ours=r(d_nfd / ours[4]),
            ssim_gap_exceeds_5pct=bool(abs(d_ssim) > FOLD_BOUND * ours[2]),
            lpips_gap_exceeds_5pct=bool(abs(d_lpips) > FOLD_BOUND * ours[3]),
        ))
    ssim = np.array([t[2] for t in T1]); lp = np.array([t[3] for t in T1]); nfd = np.array([t[4] for t in T1])
    names = [t[0] for t in T1]
    rank = lambda v: {names[i]: int(k) for i, k in zip(np.argsort(v), range(1, 8))}
    return dict(
        rows=rows,
        claims=dict(
            highest_ssim=names[int(np.argmax(ssim))], lowest_lpips=names[int(np.argmin(lp))], lowest_nfd=names[int(np.argmin(nfd))],
        ),
        ranks=dict(ssim=rank(-ssim), lpips=rank(lp), nfd=rank(nfd)),
        spearman=dict(
            ssim_vs_neg_lpips=r(stats.spearmanr(ssim, -lp)[0]), ssim_vs_neg_nfd=r(stats.spearmanr(ssim, -nfd)[0]),
            lpips_vs_nfd=r(stats.spearmanr(lp, nfd)[0]),
        ),
        ssim_range=[float(ssim.min()), float(ssim.max())], lpips_range=[float(lp.min()), float(lp.max())],
        ssim_max_over_min=r(ssim.max() / ssim.min(), 2), lpips_max_over_min=r(lp.max() / lp.min(), 2),
        fold_bound_abs=dict(ssim=r(FOLD_BOUND * ours[2], 4), lpips=r(FOLD_BOUND * ours[3], 4), nfd=r(FOLD_BOUND * ours[4], 4)),
        note="상대 차이는 PhysTacGen 값으로 나눔. 5%는 §4.3의 '두 9:1 분할 모델의 SSIM/LPIPS 차이 5% 미만'을 같은 크기로 옮긴 비교선",
    )


def v2_table2():
    g = dict((n, (s, l, f)) for n, s, l, f in T2)
    gt, sft, cls = g["GTPO"], g["SFT"], g["7-label classifier"]
    generic = [t for t in T1 if t[0] == "Four-channel"][0]
    four = [("generic text (표 1)", generic[2], generic[3], generic[4])] + T2
    order_ssim = [n for n, *_ in sorted(four, key=lambda t: t[1])]
    order_lpips = [n for n, *_ in sorted(four, key=lambda t: -t[2])]  # 나쁜 것에서 좋은 것 순
    tau = stats.kendalltau([t[1] for t in four], [-t[2] for t in four])[0]
    tau_nfd = stats.kendalltau([t[1] for t in four], [-t[3] for t in four])[0]
    return dict(
        gtpo_minus_sft=dict(ssim=r(gt[0] - sft[0], 3), lpips=r(gt[1] - sft[1], 3), nfd=r(gt[2] - sft[2], 3),
                            ssim_rel_to_gtpo=r((gt[0] - sft[0]) / gt[0]), lpips_rel_to_gtpo=r((gt[1] - sft[1]) / gt[1]),
                            nfd_rel_to_gtpo=r((gt[2] - sft[2]) / gt[2])),
        gtpo_minus_classifier=dict(ssim=r(gt[0] - cls[0], 3), lpips=r(gt[1] - cls[1], 3), nfd=r(gt[2] - cls[2], 3),
                                   ssim_rel_to_gtpo=r((gt[0] - cls[0]) / gt[0]), lpips_rel_to_gtpo=r((gt[1] - cls[1]) / gt[1]),
                                   nfd_rel_to_gtpo=r((gt[2] - cls[2]) / gt[2])),
        text_checks=dict(
            ssim_0948_to_0964=bool(sft[0] == 0.948 and gt[0] == 0.964), lpips_0570_to_0559=bool(sft[1] == 0.570 and gt[1] == 0.559),
            sft_lower_nfd=bool(sft[2] < gt[2]), classifier_lpips_lower_by=r(gt[1] - cls[1], 3),
            gtpo_better_nfd_than_classifier=bool(gt[2] < cls[2]),
        ),
        same_as_table1_physTacGen=bool(gt == (T1[-1][2], T1[-1][3], T1[-1][4])),
        four_text_variants_order_ssim_low_to_high=order_ssim,
        four_text_variants_order_lpips_worst_to_best=order_lpips,
        kendall_tau_ssim_vs_neg_lpips=r(tau), kendall_tau_ssim_vs_neg_nfd=r(tau_nfd),
        all_table2_gaps_below_5pct=dict(
            ssim=bool(all(abs(gt[0] - o[0]) < FOLD_BOUND * gt[0] for o in (sft, cls))),
            lpips=bool(all(abs(gt[1] - o[1]) < FOLD_BOUND * gt[1] for o in (sft, cls))),
        ),
    )


def v3_counts():
    n0, keep, split = 4587, 0.70, 0.9
    kept = n0 * keep
    tr, te = kept * split, kept * (1 - split)
    tr_inst, te_inst = 13000, 1200
    lo_hi_ratio = [12500 / 1250, 13500 / 1150]
    return dict(
        original_pairs=n0, retained=r(kept, 1), discarded=r(n0 - kept, 1),
        split_9to1_train_pairs=r(tr, 1), split_9to1_test_pairs=r(te, 1),
        aug_factor_train=r(tr_inst / tr, 2), aug_factor_test=r(te_inst / te, 2),
        instance_ratio=r(tr_inst / te_inst, 2), instance_ratio_range_if_rounded=[r(x, 2) for x in lo_hi_ratio], ratio_if_equal_aug=9.0,
        benchmark_452=dict(over_test_pairs=r(452 / te, 2), over_original=r(452 / n0, 4), over_retained=r(452 / kept, 4)),
        note="9:1은 §4.3의 '두 최종 생성기의 9:1 분할'에서 가져온 가정. 증강 배수는 '약 13k', '약 1.2k'를 그대로 쓴 값.",
    )


def feasible(N, pct, tol=0.05):
    k = round(pct / 100 * N)
    for kk in (k - 1, k, k + 1):
        if 0 <= kk <= N and abs(100 * kk / N - pct) < tol - 1e-12:
            return kk
    return None


def v4_contradiction():
    rates = {"classifier": 7.6, "SFT": 3.2, "GTPO": 1.3}
    ok = [N for N in range(100, 3001) if all(feasible(N, p) is not None for p in rates.values())]
    check = {N: {k: feasible(N, p) for k, p in rates.items()} for N in (321, 452, 1200, 9944)}
    N = 1200  # 가정: 시험 인스턴스 약 1.2k마다 설명 하나
    k = {m: feasible(N, p) for m, p in rates.items()}
    pairs = [("GTPO", "SFT"), ("GTPO", "classifier"), ("SFT", "classifier")]
    ps = []
    for a, b in pairs:
        ps.append(stats.fisher_exact([[k[a], N - k[a]], [k[b], N - k[b]]])[1])
    return dict(
        rates_pct=rates,
        feasible_denominators_100_to_3000=dict(count=len(ok), smallest=ok[:12], includes_452=452 in ok, includes_321=321 in ok,
                                              includes_1200=1200 in ok),
        k_at=dict((str(n), v) for n, v in check.items()),
        assumed_N=N, counts_at_assumed_N=k,
        fisher=[dict(a=a, b=b, p=float(f"{p:.3g}")) for (a, b), p in zip(pairs, ps)],
        holm=[float(f"{x:.3g}") for x in holm(ps)],
        note="한 자리 반올림 값이 k/N으로 나오는 N만 남김. N = 1,200은 시험 인스턴스 수(약 1.2k)를 쓴 가정이고, "
             "증강 인스턴스가 같은 쌍에서 나오면 독립이 아님",
    )


def v5_human():
    shares = {"classifier": 0.16, "SFT": 0.27, "GTPO": 0.57}
    n_part, n_img = 22, 452
    n = n_part * n_img
    k = {m: round(s * n) for m, s in shares.items()}
    ci = {m: [r(x) for x in wilson(k[m], n)] for m in k}
    chi = stats.chisquare(list(k.values()))
    n_two = k["GTPO"] + k["SFT"]
    cond = k["GTPO"] / n_two
    # 참가자 군집: 설계 효과 1 + (m - 1) rho, m = 452
    deff = {}
    for rho in (0.0, 0.01, 0.05, 0.1, 0.3, 1.0):
        d = 1 + (n_img - 1) * rho
        ne = n / d
        se = math.sqrt(0.57 * 0.43 / ne)
        deff[str(rho)] = dict(design_effect=r(d, 2), n_eff=r(ne, 1), ci95=[r(0.57 - 1.96 * se), r(0.57 + 1.96 * se)])
    # 참가자 수준 t 구간: 참가자별 GTPO 비율의 SD 가정
    part = {}
    tcrit = stats.t.ppf(0.975, n_part - 1)
    for sd in (0.05, 0.10, 0.20, 0.30):
        se = sd / math.sqrt(n_part)
        tstat = (0.57 - 1 / 3) / se
        part[str(sd)] = dict(ci95=[r(0.57 - tcrit * se), r(0.57 + tcrit * se)], t_vs_chance=r(tstat, 2),
                             p_vs_chance=float(f"{2 * stats.t.sf(abs(tstat), n_part - 1):.3g}"))
    sd_needed = (0.57 - 1 / 3) / tcrit * math.sqrt(n_part)
    # 영상마다 22명이 모두 같은 답을 했다는 가장 나쁜 경우: 독립 단위 = 영상 수
    min_k = None
    for kk in range(3, 200):
        succ = math.ceil(0.57 * kk - 1e-9)
        if stats.binomtest(succ, kk, 1 / 3, alternative="greater").pvalue < 0.05:
            min_k = kk
            break
    return dict(
        reading="표 4 캡션의 '452쌍'과 '영상마다 한 번 선택', 본문의 '평가한 영상마다 22명 모두'를 함께 읽어 22 x 452 선택으로 둠(가정)",
        n_choices=n, counts=k, wilson95=ci,
        chisq_uniform=dict(stat=r(chi.statistic, 1), p=("< 1e-300" if chi.pvalue == 0 else float(f"{chi.pvalue:.3g}"))),
        gtpo_vs_sft_conditional=dict(share=r(cond), n=n_two, wilson95=[r(x) for x in wilson(k["GTPO"], n_two)]),
        participant_design_effect=deff, participant_level_t=part,
        between_participant_sd_needed_to_lose_significance=r(sd_needed, 3),
        min_images_if_each_image_one_unit=min_k,
        shares_sum=sum(shares.values()),
    )


def v6_table3():
    out = {}
    for name, (a, b, m, sd) in T3.items():
        arr = np.array([a, b])
        out[name] = dict(mean=r(arr.mean(), 5), sd=r(arr.std(ddof=1), 5), table_mean=m, table_sd=sd,
                         mean_ok=bool(abs(arr.mean() - m) < 5e-5), sd_ok=bool(abs(arr.std(ddof=1) - sd) < 5e-5))
    rgb, gen, ora = (np.array(T3[k][:2]) for k in T3)
    d = rgb - gen
    t_pair = d.mean() / (d.std(ddof=1) / math.sqrt(2))
    p_pair = 2 * stats.t.sf(abs(t_pair), 1)
    w = stats.ttest_ind(rgb, gen, equal_var=False)
    s1, s2 = rgb.var(ddof=1) / 2, gen.var(ddof=1) / 2
    df_w = (s1 + s2) ** 2 / (s1 ** 2 + s2 ** 2)
    # 반올림 민감도: 표의 각 값이 +-0.0005 안에서 움직일 때 쌍체 p의 범위(격자 11점)
    grid = np.linspace(-0.0005, 0.0005, 11)
    pmin, pmax = 1.0, 0.0
    for e1 in grid:
        for e2 in grid:
            for e3 in grid:
                for e4 in grid:
                    dd = np.array([rgb[0] + e1 - gen[0] - e2, rgb[1] + e3 - gen[1] - e4])
                    s = dd.std(ddof=1)
                    if s == 0:
                        continue
                    p = 2 * stats.t.sf(abs(dd.mean() / (s / math.sqrt(2))), 1)
                    pmin, pmax = min(pmin, p), max(pmax, p)
    # 상수 예측 상한. y는 [0.1, 0.9] (§4.3)
    var_max = (0.9 - 0.1) ** 2 / 4
    # 공개된 두 규칙(slippery +0.25, soft -0.15)만 있는 경우: 기준값 b, 두 속성 빈도 격자, [0.1, 0.9]로 자름
    best = (0.0, None)
    for b in np.arange(0.10, 0.901, 0.01):
        for ps in np.arange(0, 1.001, 0.05):
            for pq in np.arange(0, 1.001, 0.05):
                vals = np.clip(np.array([b, b + 0.25, b - 0.15, b + 0.10]), 0.1, 0.9)
                w4 = np.array([(1 - ps) * (1 - pq), ps * (1 - pq), (1 - ps) * pq, ps * pq])
                mu = (w4 * vals).sum()
                v = (w4 * (vals - mu) ** 2).sum()
                if v > best[0]:
                    best = (v, dict(base=r(b, 2), p_slippery=r(ps, 2), p_soft=r(pq, 2)))
    need = {k: dict(mse=v[2], var_needed_to_beat_constant=v[2], share_of_max_var=r(v[2] / var_max, 3),
                    endpoint_mass_needed=r(v[2] / var_max, 3)) for k, v in T3.items()}
    alt = {k: dict(if_rmse_then_mse=r(v[2] ** 2, 4), if_standardized_target_r2=r(1 - v[2], 4)) for k, v in T3.items()}
    return dict(
        rows=out,
        relative_reduction_vs_rgb=dict(generated=r((T3["RGB only"][2] - T3["RGB + generated tactile"][2]) / T3["RGB only"][2]),
                                       oracle=r((T3["RGB only"][2] - T3["RGB + real tactile (oracle)"][2]) / T3["RGB only"][2])),
        share_of_oracle_gain_recovered=r((T3["RGB only"][2] - T3["RGB + generated tactile"][2]) /
                                         (T3["RGB only"][2] - T3["RGB + real tactile (oracle)"][2]), 3),
        per_run_gap_to_oracle=[r(x, 4) for x in (gen - ora)], per_run_gain_over_rgb=[r(x, 4) for x in d],
        paired_t_rgb_vs_generated=dict(t=r(t_pair, 2), df=1, p_two_sided=r(p_pair, 4),
                                       p_range_if_table_values_rounded=[float(f"{pmin:.2g}"), r(pmax, 4)],
                                       note="표 값이 소수 셋째 자리 반올림이라 각 값을 +-0.0005 안 11점 격자로 움직여 본 범위"),
        welch_rgb_vs_generated=dict(t=r(float(w.statistic), 2), df=r(df_w, 2), p_two_sided=r(float(w.pvalue), 4)),
        constant_predictor=dict(
            target_range=[0.1, 0.9], max_variance_any_distribution=var_max,
            max_variance_two_disclosed_rules_grid=r(best[0], 4), argmax=best[1],
            max_variance_two_rules_any_joint=0.04,
            two_rules_note="두 속성이 독립인 격자에서는 최대 0.0213(빈도 각 0.5). 두 속성이 완전히 엇갈리면(soft만 반, slippery만 반) 0.04",
            needed=need,
            note="상수(표지 평균) 예측의 MSE는 Var(y)이고, [0.1, 0.9] 위 분포의 분산은 0.16(Popoviciu)을 넘지 못함. "
                 "공개된 두 규칙만 있으면 값의 폭이 0.4라 0.04 이하. 끝점 질량은 0.1과 0.9에 반씩, 나머지는 0.5에 두는 혼합 기준",
        ),
        alternative_readings=alt,
    )


def v7_gtpo():
    s = np.linspace(-1, 1, 2001)
    rsem = np.clip(1.5 * (s + 0.1), 0.0, 2.0)
    def adv(rw, delta=1e-4):
        rw = np.asarray(rw, float)
        mu, sd = rw.mean(), rw.std(ddof=0)
        return ((rw - mu) / (sd + delta)).round(3).tolist()
    ex1 = [3.00, 3.01, 3.02, 3.03]
    ex2 = [3.00, 3.00, 3.00, 3.10]
    ex3 = [1.00, 2.00, 3.00, 3.15]
    return dict(
        r_sem_range=[r(float(rsem.min()), 3), r(float(rsem.max()), 3)], upper_clip_reachable=bool((1.5 * (s + 0.1) > 2.0).any()),
        r_sem_zero_below_cos=-0.1, r_fmt_values=[0.0, 0.5, 1.0], r_vocab_range=[0.0, 0.5], r_total_max=r(1.0 + 1.65 + 0.5, 2),
        scales_match_section_4_1=dict(fmt_max=1.0, sem_slope=1.5, vocab_max=0.5, stated=[1.0, 1.5, 0.5]),
        advantage_examples=dict(small_spread=dict(rewards=ex1, adv=adv(ex1)), one_outlier=dict(rewards=ex2, adv=adv(ex2)),
                                wide=dict(rewards=ex3, adv=adv(ex3))),
        advantage_facts=dict(G=4, sum_of_squares=4, max_abs=r(math.sqrt(3), 3),
                             note="모집단 SD(1/G)로 나누면 묶음마다 이점의 제곱합이 G이고 |A| 최대는 sqrt(G - 1). 보상 폭이 0.01이어도 0.1이어도 같은 크기"),
        shift_invariance="R_sem 안의 +0.1(곱하면 +0.15)은 묶음 평균에서 빠져 이점을 바꾸지 않음. cos < -0.1에서 0으로 잘릴 때만 영향",
        missing=["한 단계의 프롬프트 수(batch)", "묶음당 정책 갱신 횟수", "LoRA rank", "SFT 데이터와 단계 수", "생성 길이와 온도", "문장 인코더 E의 이름", "V_phys 단어 목록"],
    )


def v8_contact_loss():
    lam = 5.0
    share = {}
    for f in (0.1, 0.3, 0.5, 0.7):
        share[str(f)] = dict(as_written_M_inside_square=r(lam ** 2 * f / (lam ** 2 * f + 1 - f), 3),
                             if_M_times_squared_error=r(lam * f / (lam * f + 1 - f), 3))
    rng = np.random.default_rng(SEED)
    fr = {}
    yy, xx = np.mgrid[0:64, 0:64] / 63.0
    cases = {
        "flat_noise": lambda: rng.normal(0, 1, (64, 64)),
        "tilted_plane_plus_noise": lambda: xx + rng.normal(0, 0.02, (64, 64)),
        "central_bump_r0.2": lambda: np.exp(-((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / (2 * 0.2 ** 2)) + rng.normal(0, 0.01, (64, 64)),
        "single_ridge": lambda: np.exp(-((xx - 0.5) ** 2) / (2 * 0.05 ** 2)) + rng.normal(0, 0.01, (64, 64)),
    }
    for name, fn in cases.items():
        vals = []
        for _ in range(200):
            d = fn()
            d = (d - d.min()) / (d.max() - d.min())
            vals.append(float((d > 0.5).mean()))
        fr[name] = dict(mean=r(float(np.mean(vals)), 3), sd=r(float(np.std(vals)), 3))
    return dict(weight_inside_square=lam ** 2, weight_if_outside=lam, loss_weight_share_on_boosted=share,
                boosted_fraction_after_minmax=fr, trials_per_case=200, seed=SEED,
                note="식 (8)은 M을 제곱 노름 안에 두므로 문턱 위 화소의 제곱 오차 가중은 25. 깊이는 영상마다 최소-최대로 [0, 1]에 펴므로 "
                     "평평한 면도 문턱 0.5 위가 절반 안팎")


def v9_nfd():
    n_eval = 1200
    fd = {t[0]: r(t[4] * n_eval, 1) for t in T1}
    return dict(assumed_n_eval=n_eval, frechet_distance_if_nfd_times_n=fd, covariance_rank_max=n_eval - 1, inception_dim=2048,
                note="nFD = FD / 평가 수(§4.1). 같은 N이면 순위는 FD와 같음. 특징망 이름은 논문에 없고, Inception pool3(2048차원)이면 "
                     "N = 1,200의 표본 공분산은 계수가 최대 1,199")


def v10_init():
    rng = np.random.default_rng(SEED)
    Wt = rng.normal(0, 1, (8, 3, 3, 3))  # 출력 8, 입력 3, 3x3 (가정한 모양)
    Wd = Wt.mean(axis=1, keepdims=True)
    x = rng.uniform(0, 1, (3, 32, 32))
    gray = x.mean(axis=0, keepdims=True)
    from scipy.signal import correlate
    def conv(W, inp):
        return np.stack([sum(correlate(inp[c], W[o, c], mode="valid") for c in range(inp.shape[0])) for o in range(W.shape[0])])
    base = conv(Wt, x)
    with_gray_depth = base + conv(Wd, gray)
    ratio = float(np.linalg.norm(with_gray_depth) / np.linalg.norm(base))
    return dict(response_norm_ratio_if_depth_equals_gray=r(ratio, 3),
                note="깊이 채널 가중을 RGB 가중의 평균으로 두면, 깊이가 회색조와 비슷할 때 첫 층 응답이 커짐(같은 필터면 4/3). "
                     "0으로 두는 초기화와 달리 처음부터 회색조 같은 기여가 있음")


def main():
    res = dict(
        paper="arXiv:2610.08068 v1", seed=SEED,
        V1_table1=v1_table1(), V2_table2=v2_table2(), V3_counts=v3_counts(), V4_contradiction=v4_contradiction(),
        V5_human=v5_human(), V6_table3=v6_table3(), V7_gtpo=v7_gtpo(), V8_contact_loss=v8_contact_loss(),
        V9_nfd=v9_nfd(), V10_init=v10_init(), T4=T4,
    )
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.name)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
