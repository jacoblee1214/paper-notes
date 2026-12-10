"""논문(arXiv:2605.20223 v4)의 보고 수치를 다시 계산하고 일관성을 검사한다 (numpy, scipy, 수 초).

항목 번호 V1-V10은 03_analysis.md의 검사 번호다.
  V1  그림 3(b)의 dB 차이 (그림 판독 값 4개로 본문 7.3, 1.9, 1.4 dB 확인)
  V2  표 4의 dPSNR = PSNR(o~') - PSNR(o') 산술, 95% 구간(t, n = 5), 단측 p
  V3  표 3(DCS cheetah-run)의 Welch 검정 (n = 100 에피소드, 표의 SD 사용), 정책 간 비교
  V4  표 4의 변환 NMSE: LAM 대 각 구제책 Welch (n = 5)
  V5  명제 4.7의 상수: 증명의 6L + 3 eta, 그리고 eta = 0일 때의 4L (수치 확인 포함)
  V6  명제 4.2의 비퇴화 조건: 공분산 계수 (toy_linear_lam_results.json의 pd_check)
  V7  식 (14)와 부록 B.1의 p c1 - p^2 c2 단조 구간 (독립 R 가정)
  V8  그림 6(b) 외생 영역 MSE를 누출 없는 하한(전달 가능 하한, 분산 0.25 sigma^2)과 비교 (그림 판독 값)
  V9  그림 3(c)의 p_switch = 0 값 (정의상 0이어야 하는 양이 0이 아님)
  V10 표 4의 신뢰구간이 표의 SD(반올림)와 맞는 SD 범위
  V11 명제 4.5의 가정(무상관, 백색)이 토이 모형에서 성립하는지
  V12 토이 모형에서 소음 대 행동 에너지 비
  V13 부록 B.2의 저계수 회귀 해(식 33)가 최소인지 수치 확인

버전 간 값(v1 대 v4 표 3)도 함께 비교한다. 그림에서 읽은 값은 "(그림 판독 값)"이며 +-0.05 눈금 오차가 있다.
실행: python3 analysis/recompute.py -> analysis/recompute_results.json
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
out = {}

# ---- V1: 그림 3(b) 막대 값(그림 판독 값, 막대 위 숫자 표기) ----
bars = {"recon_o": 25.7, "xi_swap_o": 18.4, "aug_recon_ot": 24.3, "xi_swap_ot": 22.4}
out["V1"] = {
    "bars_dB_figure_read": bars,
    "drop_recon_to_xi_swap_pred_o": round(bars["recon_o"] - bars["xi_swap_o"], 2),         # 본문 7.3
    "drop_augrecon_to_xi_swap_pred_ot": round(bars["aug_recon_ot"] - bars["xi_swap_ot"], 2),  # 본문 1.9
    "drop_recon_to_augrecon": round(bars["recon_o"] - bars["aug_recon_ot"], 2),             # 본문 1.4
    "text_values": {"7.3": "Recon -> xi'-swap (o' 예측)", "1.9": "Aug.Recon -> xi'-swap (o~' 예측)", "1.4": "Recon -> Aug.Recon"},
    "dPSNR_LAPA_swap_figure_read": round(bars["xi_swap_ot"] - bars["xi_swap_o"], 2),        # 표 4와 같은 정의: PSNR(swap,o~') - PSNR(swap,o')
    "note": "막대 오차선은 약 +-3 dB로 읽힌다. 표본 수와 오차선 종류(SD/SE)는 본문에 없다.",
}

# ---- V2, V10: 표 4 ----
t4 = {
    "LAM":        dict(nmse=(0.419, 0.007), p_o=(20.46, 0.22), p_ot=(21.15, 0.23), d=(0.69, 0.44), ci=(0.150, 1.230)),
    "+L_xi-robust": dict(nmse=(0.120, 0.004), p_o=(22.76, 0.11), p_ot=(18.81, 0.05), d=(-3.95, 0.12), ci=(-4.094, -3.796)),
    "+L_X-exo":   dict(nmse=(0.359, 0.019), p_o=(22.27, 0.08), p_ot=(19.09, 0.10), d=(-3.18, 0.13), ci=(-3.343, -3.008)),
    "+f_dino":    dict(nmse=(0.315, 0.014), p_o=(22.56, 0.09), p_ot=(19.20, 0.08), d=(-3.36, 0.08), ci=(-3.459, -3.262)),
}
n = 5
tcrit = stats.t.ppf(0.975, n - 1)
v2 = {}
v10 = {}
for k, r in t4.items():
    arith = round(r["p_ot"][0] - r["p_o"][0], 2)
    mean, sd = r["d"]
    hw = tcrit * sd / np.sqrt(n)
    t = mean / (sd / np.sqrt(n))
    p_one = float(stats.t.sf(t, n - 1)) if mean > 0 else float(stats.t.cdf(t, n - 1))   # 평균 부호 쪽 단측
    v2[k] = {"dPSNR_from_columns": arith, "dPSNR_reported": mean, "match": abs(arith - mean) < 0.011,
             "CI_from_mean_sd_t": [round(mean - hw, 3), round(mean + hw, 3)], "CI_reported": list(r["ci"]),
             "t": round(float(t), 2), "p_one_sided": p_one, "excludes_zero": bool(r["ci"][0] > 0 or r["ci"][1] < 0)}
    # V10: 보고된 구간 반폭에서 거꾸로 구한 SD 범위와 표의 SD(반올림 구간)
    hw_rep = (r["ci"][1] - r["ci"][0]) / 2
    sd_implied = hw_rep * np.sqrt(n) / tcrit
    sd_lo, sd_hi = (hw_rep - 0.0005) * np.sqrt(n) / tcrit, (hw_rep + 0.0005) * np.sqrt(n) / tcrit   # CI 끝값 반올림(소수 셋째 자리) 허용
    v10[k] = {"hw_reported": round(hw_rep, 3), "sd_implied": round(float(sd_implied), 4),
              "sd_implied_range_with_CI_rounding": [round(float(sd_lo), 4), round(float(sd_hi), 4)],
              "sd_table_range": [round(sd - 0.005, 3), round(sd + 0.005, 3)],
              "consistent": bool(sd_hi >= sd - 0.005 and sd_lo <= sd + 0.005)}
out["V2"] = v2
out["V10"] = v10

# ---- V4: 표 4 변환 NMSE, LAM 대 구제책 (Welch, n = 5, 양측) ----
v4 = {}
a = t4["LAM"]["nmse"]
for k in ("+L_xi-robust", "+L_X-exo", "+f_dino"):
    b = t4[k]["nmse"]
    r = stats.ttest_ind_from_stats(a[0], a[1], 5, b[0], b[1], 5, equal_var=False)
    v4[k] = {"diff": round(a[0] - b[0], 3), "t": round(float(r.statistic), 2), "p_two_sided": float(r.pvalue)}
out["V4"] = v4

# ---- V3: 표 3 (v4와 v1 값) ----
t3_v4 = {"BC": (0.18, 0.12), "LAM": (0.05, 0.04), "+f": (0.15, 0.06), "+X-exo": (0.16, 0.07), "+Action-pred": (0.15, 0.11), "+Flow-pred": (0.18, 0.10)}
t3_v1 = {"BC": (0.25, 0.14), "LAM": (0.04, 0.03), "+f": (0.18, 0.04), "+X-exo": (0.17, 0.05), "+Action-pred": (0.17, 0.15), "+Flow-pred": (0.19, 0.10)}


def welch_tab(t3, nn=100):
    res = {}
    base = t3["LAM"]
    for k, v in t3.items():
        if k in ("LAM",):
            continue
        r = stats.ttest_ind_from_stats(v[0], v[1], nn, base[0], base[1], nn, equal_var=False)
        res[f"{k}_vs_LAM"] = {"diff": round(v[0] - base[0], 3), "t": round(float(r.statistic), 2), "p_one_sided": float(r.pvalue / 2)}
    pairs = [("+f", "+Flow-pred"), ("+f", "+X-exo"), ("+X-exo", "+Flow-pred"), ("+Action-pred", "+Flow-pred"), ("+Flow-pred", "BC"), ("+f", "BC"), ("+X-exo", "BC")]
    for x, y in pairs:
        r = stats.ttest_ind_from_stats(t3[x][0], t3[x][1], nn, t3[y][0], t3[y][1], nn, equal_var=False)
        res[f"{x}_vs_{y}"] = {"diff": round(t3[x][0] - t3[y][0], 3), "t": round(float(r.statistic), 2), "p_two_sided": float(r.pvalue)}
    return res


out["V3"] = {"v4_n100": welch_tab(t3_v4), "v1_n100_same_n_assumed": welch_tab(t3_v1),
             "v1_to_v4_changes": {k: {"v1": t3_v1[k], "v4": t3_v4[k]} for k in t3_v4},
             "n_episodes_stated": 100,
             "note": "n = 100은 평가 에피소드 수다. 학습 시드 수는 표와 본문에 없다. 에피소드 간 검정은 학습된 정책 한 개(가정)의 변동만 반영한다.",
             "normalized_return_floor_check": "LAM 0.05 +- 0.04: 평균에서 0까지 1.25 SD라 정규성 가정이 거칠다(0 미만 불가)."}
# 에피소드 수 민감도: n = 5 시드로 보았을 때 (표 SD를 시드 간 SD로 해석하는 가정 시나리오)
sens = {}
for nn in (3, 5, 10):
    sens[f"n={nn}"] = {k: round(float(stats.ttest_ind_from_stats(v[0], v[1], nn, t3_v4["LAM"][0], t3_v4["LAM"][1], nn, equal_var=False).pvalue / 2), 4)
                       for k, v in t3_v4.items() if k != "LAM"}
out["V3"]["sensitivity_one_sided_p_if_n_were_seeds"] = sens

# ---- V5: 명제 4.7의 상수 ----
# 증명: ||a+b+c||^2 <= 3(...) -> 6L + 3 eta. eta = 0이면 y = y~ 이므로 두 항만 남아 4L.
rng = np.random.default_rng(0)
ds = da = 8
do = 128
nxi = 8
alpha = 1.0
H0 = rng.normal(0, 1 / np.sqrt(ds), (do, ds))
R = rng.normal(0, 1 / np.sqrt(ds), (nxi, do, ds))
H = H0[None] + alpha * R
N = 40000
s = rng.normal(0, 2, (N, ds))
a_ = rng.normal(0, 1, (N, da))
xi = rng.integers(0, nxi, N)
xi2 = (xi + rng.integers(1, nxi, N)) % nxi            # 전환(p = 1)
xit = rng.integers(0, nxi, N)                           # 반사실 xi~, xi~'는 xi~와 xi~' 독립 균등
xit2 = rng.integers(0, nxi, N)
o = np.einsum("nij,nj->ni", H[xi], s)
op = np.einsum("nij,nj->ni", H[xi2], s + a_)
ot = np.einsum("nij,nj->ni", H[xit], s)
opt = np.einsum("nij,nj->ni", H[xit2], s + a_)
X = np.c_[o, op]
# dz = da = 8: 선형 IDM z = [C D][o; o'] 를 a에 최소제곱(W = I)으로 맞춘 경우와, 불완전한 z (a 회귀에 잡음 섞음)
res5 = {}
for tag, noise in (("ls_fit", 0.0), ("perturbed_0.2", 0.2), ("perturbed_0.5", 0.5), ("perturbed_1.0", 1.0)):
    CD = np.linalg.lstsq(X, a_, rcond=None)[0].T
    CD = CD + noise * rng.normal(0, CD.std(), CD.shape)
    z = X @ CD.T
    zt = np.c_[ot, opt] @ CD.T
    L = float(np.mean(np.sum((a_ - z) ** 2, 1)))
    lhs = float(np.mean(np.sum((z - zt) ** 2, 1)))     # W = I, y = a (eta = 0)
    res5[tag] = {"L_xi_robust": float(f"{L:.4g}"), "lhs_E||W(z-z~)||^2": float(f"{lhs:.4g}"), "bound_6L": float(f"{6 * L:.4g}"),
                 "bound_4L": float(f"{4 * L:.4g}"), "lhs_over_L": round(lhs / L, 3) if L > 1e-3 else None, "holds_4L": bool(lhs <= 4 * L + 1e-12)}
out["V5"] = {"derivation": "증명 (26)-(27): 세 항 3(...)로 6L + 3 eta. eta = 0이면 y = y~라 W(z - z~) = (y - Wz~) - (y - Wz)이고 두 항뿐이라 4L이 된다.",
             "numeric_check_mult_model_alpha1": res5,
             "eta_for_q_target": "q_xi = H_xi a 는 xi에 따라 다르다: E||q_xi - q_xi~||^2 = alpha^2 E||(R_xi - R_xi~) a||^2 (유한하지만, 정의 4.6의 '모든 (s, s'), 모든 xi'는 a가 가우시안이면 상한이 없다)",
             "q_eta_numeric": round(float(np.mean(np.sum((np.einsum("nij,nj->ni", H[xi], a_) - np.einsum("nij,nj->ni", H[xit], a_)) ** 2, 1))), 3),
             "full_column_rank_condition": "dy >= dz. 선형 실험 d_a = 8: dz = 8은 가능, dz = 16(그림 3(c), 5)은 행동 예측에서 불가능. 격자 세계 d_y = 4 대 dz = 32, DCS d_a = 6 (cheetah) 대 dz = 8도 불가능."}

# ---- V6: 명제 4.2 비퇴화 ----
pd = json.loads((HERE / "toy_linear_lam_results.json").read_text())["pd_check"] if (HERE / "toy_linear_lam_results.json").exists() else None
out["V6"] = {"toy_pd_check": pd,
             "claim": "명제 4.2: eps의 xi'에 대한 공분산이 관측 공간에서 양의 정부호. 같은 (s, xi, a)에서 xi'가 n_xi개 값만 가지면 공분산 계수는 최대 n_xi - 1이므로 d_o = 128이면 n_xi >= 129가 필요하다. n_xi는 본문에 없다.",
             "weaker_sufficient": "증명이 쓰는 것은 Pi eps의 분산이 0이 아니라는 것(range(B*) 위 사영)뿐이다. PD는 그보다 강한 충분조건이다."}

# ---- V7: p c1 - p^2 c2 (독립 R 가정) ----
# xi' != xi 중 균등: E[eps] = alpha (mean_{xi'!=xi} R_xi' - R_xi) s'. R 독립이면 c1 ~ (1 + 1) |Rs|^2, c2 ~ (1 + 1/(n-1)) |Rs|^2 (등방 가정)
v7 = {}
for nx in (2, 3, 8, 32):
    c1 = 2.0
    c2 = 1.0 + 1.0 / (nx - 1)
    v7[f"nxi{nx}"] = {"c1": c1, "c2": round(c2, 3), "p_star": round(c1 / (2 * c2), 3), "monotone_up_to_p_0.6": bool(c1 / (2 * c2) >= 0.6)}
out["V7"] = {"expression": "E Var(Pi eps) = alpha^2 (p c1 - p^2 c2), 극대 p* = c1 / (2 c2)",
             "paper_claim": "c1 >= c2 (Jensen)이고 p <= 1/2에서 증가 (부록 B.1). 그림 3(c)는 p = 0.6까지 그림",
             "isotropic_independent_R_example": v7,
             "reading": "R_xi가 독립 등방이면 p*는 1 이상이라 0.6까지 단조 증가한다. 단 이 c1, c2는 학습된 Pi에 의존하므로 일반적이지 않은 가정이다."}

# ---- V8: 그림 6(b) 외생 영역 MSE (그림 판독 값) ----
fig6 = {  # sigma: (LAM, xi-robust, X-exo) 외생 영역 MSE, 그림 판독 값
    1.5: (0.34, 0.50, 0.47),
    3.0: (1.25, 1.87, 1.50),
}
v8 = {}
for sg, vals in fig6.items():
    floor = 0.25 * sg ** 2        # 픽셀 값 ~ Bernoulli(0.5) * sigma, 평균 0.5 sigma, 분산 0.25 sigma^2. 픽셀 평균 MSE 가정.
    v8[f"sigma={sg}"] = {"values_figure_read": vals, "leak_free_floor_if_pixel_mean_MSE": floor,
                         "ratio_to_floor": [round(v / floor, 2) for v in vals],
                         "explained_fraction_if_floor": [round(1 - v / floor, 2) for v in vals]}
out["V8"] = {"per_sigma": v8,
             "assumption": "MSE가 영역 픽셀 평균이고 정답이 픽셀별 독립 Bernoulli(0.5) x sigma라고 가정한 값. 합 기준이면 하한이 영역 픽셀 수만큼 커진다. 정의는 본문에 없다.",
             "scale_note": "하한이 sigma^2로 커지므로 sigma가 다른 점들의 MSE 절대값은 직접 비교하기 어렵다(sigma = 0에서 모든 곡선이 0)."}

# ---- V9: 그림 3(c) p_switch = 0 값 (그림 판독 값) ----
out["V9"] = {"normalized_var_at_p0_figure_read": {"dz=8": 0.025, "dz=16": 0.17},
             "claim": "정의상 Var_xi'(z | s, xi, a)는 p_switch = 0이면 xi' = xi로 고정되어 0이다.",
             "toy_check": "toy_linear_lam_results.json: 데이터 분포 판(nvar_dat)은 p = 0에서 0, xi'를 모두 바꾸는 개입 판(nvar_int)은 dz=8에서 약 0.06, dz=16에서 약 0.23",
             "reading": "그림의 p = 0 값이 0이 아니므로 개입 판(xi'를 모든 값으로 바꿈)으로 읽힌다. 논문 정의에는 개입이라는 말이 없다."}


# ---- V11: 명제 4.5의 가정(관측이 u, u~와 무상관, u가 백색)이 선형 실험 모형에서 성립하는가 (toy_linear_lam.py의 생성기 사용) ----
import sys
sys.path.insert(0, str(HERE))
import toy_linear_lam as tl

v11 = {}
for model in ("mult", "add"):
    rng = np.random.default_rng(5)
    par = tl.make_params(rng, 1.0, model)
    d = tl.gen(rng, par, 0.3, 2500, with_cf=True)
    o, ot = d["o"], d["ot"]
    u, ut = d["op"] - d["o"], d["opt"] - d["ot"]

    def rel(x, y):
        return float(np.linalg.norm(tl.cov(x, y)) / np.sqrt(np.linalg.norm(tl.cov(x, x)) * np.linalg.norm(tl.cov(y, y))))
    ev = np.linalg.eigvalsh(tl.cov(u, u))
    v11[model] = {"rel_cross_cov_o_u": round(rel(o, u), 3), "rel_cross_cov_o_ut": round(rel(o, ut), 3), "rel_cross_cov_ot_u": round(rel(ot, u), 3),
                  "rel_cross_cov_ot_ut": round(rel(ot, ut), 3),
                  "Sigma_uu_eig_max": round(float(ev.max()), 2), "Sigma_uu_eig_median": round(float(np.median(ev)), 4),
                  "Sigma_uu_rank_above_1e-6_max": int((ev > 1e-6 * ev.max()).sum())}
out["V11"] = {"toy_assumed_n_xi8_alpha1_p0.3": v11,
              "claim": "명제 4.5는 E[o u^T] = E[o u~^T] = E[o~ u^T] = E[o~ u~^T] = 0과 Sigma_uu = Sigma_u~u~ = I(백색)을 가정한다. v1은 이를 가정 4.4로 두었고 v2부터 명제 안으로 옮기고 부록 B.2에 일반 해를 더했다.",
              "reading": "상관계수형 수치가 0이 아니고 Sigma_uu의 고유값이 크게 퍼지므로 우리 토이 모형에서는 두 가정이 성립하지 않는다. 이 경우 L_X-exo의 해는 CCA가 아니라 부록 B.2의 저계수 회귀(RRR)이다."}

# ---- V12: 토이 모형에서 eps와 q_xi의 에너지 비 (논문 4절 서두 "eps의 에너지가 q_xi와 비슷하거나 크다") ----
v12 = {}
for model in ("mult", "add"):
    for al in (0.5, 1.0, 2.0):
        for pp in (0.05, 0.12, 0.6):
            rng = np.random.default_rng(11)
            par = tl.make_params(rng, al, model)
            d = tl.gen(rng, par, pp, 1500)
            q = np.einsum("nij,nj->ni", par["H"][d["xi"]], d["a"])       # q_xi = h(s', xi) - h(s, xi) = H_xi a
            eps = (d["op"] - d["o"]) - q
            v12[f"{model}_alpha{al}_p{pp}"] = round(float(np.mean(np.sum(eps ** 2, 1)) / np.mean(np.sum(q ** 2, 1))), 3)
out["V12"] = {"toy_ratio_E||eps||^2_over_E||q||^2": v12,
              "note": "논문은 4절 서두에서 eps 에너지가 q_xi와 비슷하거나 큰 구간을 다룬다고 하지만 실험 값(alpha, p_switch, n_xi, H_0 규모)이 없어 같은 구간인지 확인할 수 없다. 우리 가정(n_xi=8, 성분 분산 1/d_s)에서의 비."}

# ---- V13: 부록 B.2의 저계수 회귀 해(식 33)가 최소인지 수치 확인 (토이 데이터, d_z = 8) ----
rng = np.random.default_rng(3)
par = tl.make_params(rng, 1.0, "mult")
d = tl.gen(rng, par, 0.3, 2500, with_cf=True)
mx = tl.fit_xexo(d, 8)
u_p, v_p, K = mx["u_p"], mx["v_p"], mx["K"]


def lx(Kx):
    return float(np.mean(np.sum((u_p - v_p @ Kx.T) ** 2, 1)))


Kls = np.linalg.lstsq(v_p, u_p, rcond=None)[0].T
Ul, Sl, Vl = np.linalg.svd(Kls, full_matrices=False)
Ktr = (Ul[:, :8] * Sl[:8]) @ Vl[:8]                                  # 비제약 해를 단순 절단한 것 (잘못된 계량)
Ub, Sb, Vb = np.linalg.svd(K, full_matrices=False)
pert = min(lx((Ub[:, :8] * Sb[:8]) @ (Vb[:8] + 1e-3 * rng.normal(size=Vb[:8].shape))) for _ in range(20))
out["V13"] = {"loss_K_star_rank8": round(lx(K), 3), "loss_unconstrained_LS": round(lx(Kls), 3), "loss_naive_truncation_of_LS": round(lx(Ktr), 3),
              "loss_best_of_20_rank_preserving_perturbations": round(pert, 3),
              "reading": "식 33의 K*가 같은 계수의 단순 절단과 20개 섭동보다 손실이 낮고 비제약 최소제곱보다 약간 높다(계수 제약). 최소해로 일관됨."}

(HERE / "recompute_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: out[k] for k in ("V1", "V2", "V4")}, indent=1, ensure_ascii=False)[:3500])
print(json.dumps(out["V3"]["v4_n100"], indent=1, ensure_ascii=False))
print(json.dumps(out["V5"]["numeric_check_mult_model_alpha1"], indent=1), out["V5"]["q_eta_numeric"])
print(json.dumps(out["V10"], indent=1))
print(json.dumps(out["V8"], indent=1, ensure_ascii=False))
print(json.dumps(out["V3"]["sensitivity_one_sided_p_if_n_were_seeds"], indent=1))
