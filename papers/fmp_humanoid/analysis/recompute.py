"""FMP (arXiv:2611.38630 v1) 표 수치 재계산, 일관성 검사, 통계 검정.

입력: 논문 표와 본문의 값을 아래에 그대로 옮겼다(출처는 주석). 외부 데이터는 쓰지 않는다.
출력: analysis/recompute_results.json, 표준출력 요약.
실행: python3 analysis/recompute.py   (numpy, scipy, 수 초)

가정(논문에 없는 것은 표시한다)
- 표의 "mean ± std"는 시드 3개의 평균과 표준편차다(표 캡션). 표본(ddof=1)인지 모집단(ddof=0)인지는 밝히지 않으므로
  두 경우의 Welch p를 모두 적는다.
- 그림 10과 그림 9에서 읽은 값은 "그림 판독 값"이며 +-0.02 정도의 판독 오차가 있다.
- 시행 수: 평가는 1024개 환경(테니스 1000개)이고, 공 수와 에피소드 수는 밝히지 않는다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
RES = {}
NS = 3  # 시드 수


def welch(m1, s1, m2, s2, n=NS, ddof0=False):
    """두 평균 비교. ddof0=True이면 보고된 값을 모집단 표준편차로 보고 표본 표준편차로 환산한다."""
    f = math.sqrt(n / (n - 1)) if ddof0 else 1.0
    r = stats.ttest_ind_from_stats(m1, s1 * f, n, m2, s2 * f, n, equal_var=False)
    return float(r.statistic), float(r.pvalue)


def cmp(name, a, b):
    t1, p1 = welch(a[0], a[1], b[0], b[1])
    t0, p0 = welch(a[0], a[1], b[0], b[1], ddof0=True)
    return {"comparison": name, "a": a, "b": b, "diff": round(a[0] - b[0], 4),
            "welch_p_if_sample_sd": round(p1, 4), "welch_p_if_population_sd": round(p0, 4)}


def max_sd_three_values_in_unit(m):
    """[0,1] 안의 값 3개가 평균 m을 가질 때 가능한 최대 표준편차(모집단, 표본)."""
    if m <= 1 / 3:
        v = [0.0, 0.0, 3 * m]
    elif m <= 2 / 3:
        v = [0.0, 1.0, 3 * m - 1]
    else:
        v = [1.0, 1.0, 3 * m - 2]
    return float(np.std(v)), float(np.std(v, ddof=1))


# ---------------------------------------------------------------- 표 II (테니스)
# 열: strike, clean, cmd, contact_err, net, landing_err, frechet. 값은 (평균, std).
T2 = {
    "Task only":   [(.08, .08), (.03, .03), (.02, .03), (.90, .11), (.34, .20), (6.2, 1.0), (311, 160)],
    "AMP uncond":  [(.03, .00), (.02, .01), (.01, .00), (1.01, .14), (.06, .04), (6.8, .1), (9.0, 6.3)],
    "AMP cond":    [(.59, .10), (.41, .08), (.34, .11), (.39, .09), (.92, .02), (.82, .10), (5.6, 1.7)],
    "SMP uncond":  [(.02, .00), (.01, .00), (.01, .00), (.72, .02), (.00, .00), (8.3, .1), (37.7, .4)],
    "SMP cond":    [(.80, .05), (.56, .02), (.38, .13), (.24, .01), (.98, .00), (.43, .08), (17.9, 3.2)],
    "FMP uncond":  [(.07, .01), (.06, .01), (.06, .01), (.53, .02), (.01, .01), (6.9, .1), (32.3, 2.1)],
    "FMP cond":    [(.81, .08), (.59, .04), (.48, .11), (.21, .02), (.98, .02), (.44, .05), (14.5, .2)],
}
COLS = ["strike", "clean_hit", "cmd_stroke", "contact_err", "net_cleared", "landing_err", "frechet"]
UP = {"strike": 1, "clean_hit": 1, "cmd_stroke": 1, "contact_err": 0, "net_cleared": 1, "landing_err": 0, "frechet": 0}

# V1: strike >= clean hit >= commanded stroke (정의상 포함 관계)
v1 = []
for k, row in T2.items():
    s, c, m = row[0][0], row[1][0], row[2][0]
    v1.append({"row": k, "strike": s, "clean": c, "cmd": m, "ordered": bool(s >= c >= m),
               "cmd_over_clean": round(m / c, 2) if c > 0 else None})
RES["V1_table2_nesting"] = v1

# V2: 비율 열의 std가 시드 3개로 가능한 최대치 이하인가(Bhatia-Davis형 한계, 반올림 0.005 허용)
def feasibility(table, rate_cols, colnames):
    out = []
    for k, row in table.items():
        for ci in rate_cols:
            m, sd = row[ci]
            pop, smp = max_sd_three_values_in_unit(min(max(m, 0), 1))
            out.append({"row": k, "col": colnames[ci], "mean": m, "sd": sd,
                        "max_sd_population": round(pop, 3), "max_sd_sample": round(smp, 3),
                        "ok_if_sample": bool(sd <= smp + 0.005), "ok_if_population": bool(sd <= pop + 0.005)})
    return out

v2 = feasibility(T2, [0, 1, 2, 4], COLS)
T3 = {"Task only": [(.43, .39), (.34, .02), (352, 67)], "Uncond": [(.55, .13), (.71, .14), (100, 32)],
      "Cond": [(.83, .01), (.38, .03), (68.5, 13.5)]}
v2 += feasibility(T3, [0], ["place", "dist", "frechet"])
RES["V2_sd_feasibility"] = v2
RES["V2_all_ok_sample"] = all(x["ok_if_sample"] for x in v2)
RES["V2_not_ok_sample"] = [x for x in v2 if not x["ok_if_sample"]]

# 상자 task-only place 0.43 +- 0.39가 요구하는 시드 간 퍼짐
pop, smp = max_sd_three_values_in_unit(0.43)
RES["V2b_box_task_only_place"] = {"mean": 0.43, "sd": 0.39, "max_sd_population": round(pop, 3),
                                  "max_sd_sample": round(smp, 3),
                                  "note": "평균 0.43에서 모집단 SD 0.39는 최대 0.42에 가까워 시드 중 하나가 거의 0, 다른 하나가 거의 1에 가까워야 한다"}

# V3: 표 II 핵심 쌍 비교(시드 3개)
v3 = []
for ci, c in enumerate(COLS):
    v3.append(cmp(f"{c}: FMP cond vs SMP cond", T2["FMP cond"][ci], T2["SMP cond"][ci]))
for ci in [0, 2, 3, 5, 6]:
    v3.append(cmp(f"{COLS[ci]}: FMP cond vs AMP cond", T2["FMP cond"][ci], T2["AMP cond"][ci]))
v3.append(cmp("strike: FMP uncond vs Task only", T2["FMP uncond"][0], T2["Task only"][0]))
v3.append(cmp("frechet: FMP cond vs FMP uncond", T2["FMP cond"][6], T2["FMP uncond"][6]))
v3.append(cmp("frechet: SMP cond vs FMP cond", T2["SMP cond"][6], T2["FMP cond"][6]))
v3.append(cmp("frechet: AMP uncond vs FMP cond", T2["AMP uncond"][6], T2["FMP cond"][6]))
RES["V3_table2_pairs"] = v3

# V4: 평균 순위(같은 열에서 최고 두 값)와 표 캡션의 "best/second best" 규칙 점검
v4 = {}
for ci, c in enumerate(COLS):
    vals = {k: row[ci][0] for k, row in T2.items()}
    order = sorted(vals.items(), key=lambda kv: -kv[1] if UP[c] else kv[1])
    v4[c] = [(k, v) for k, v in order[:3]]
RES["V4_table2_top3_by_mean"] = v4

# ---------------------------------------------------------------- 표 III (상자)
v5 = [cmp("place: Cond vs Uncond", T3["Cond"][0], T3["Uncond"][0]),
      cmp("place: Cond vs Task only", T3["Cond"][0], T3["Task only"][0]),
      cmp("place: Uncond vs Task only", T3["Uncond"][0], T3["Task only"][0]),
      cmp("dist: Cond vs Uncond", T3["Cond"][1], T3["Uncond"][1]),
      cmp("dist: Cond vs Task only", T3["Cond"][1], T3["Task only"][1]),
      cmp("frechet: Cond vs Uncond", T3["Cond"][2], T3["Uncond"][2])]
RES["V5_table3_pairs"] = v5

# ---------------------------------------------------------------- 표 IV (재사용)
T4 = {"Task only": ((233, 39), (193, 14)), "AMP": ((1.91, .69), (2.24, .12)),
      "AMP frozen": ((316, 207), (253, 115)), "SMP": ((5.84, .83), (4.11, .19)), "FMP": ((5.42, .50), (4.04, .16))}
v6 = [cmp("goal: FMP vs SMP", T4["FMP"][0], T4["SMP"][0]),
      cmp("steer: FMP vs SMP", T4["FMP"][1], T4["SMP"][1]),
      cmp("goal: AMP vs FMP", T4["AMP"][0], T4["FMP"][0]),
      cmp("steer: AMP vs FMP", T4["AMP"][1], T4["FMP"][1]),
      cmp("goal: AMP frozen vs Task only", T4["AMP frozen"][0], T4["Task only"][0]),
      cmp("steer: AMP frozen vs Task only", T4["AMP frozen"][1], T4["Task only"][1])]
RES["V6_table4_pairs"] = v6
RES["V6b_fold_changes"] = {"goal_amp_to_frozen": round(316 / 1.91, 1), "steer_amp_to_frozen": round(253 / 2.24, 1),
                           "goal_task_only_over_fmp": round(233 / 5.42, 1), "steer_task_only_over_fmp": round(193 / 4.04, 1)}

# ---------------------------------------------------------------- 표 V (신체 부위)
T5 = {"Full": ((10.3, .2), (6.3, .1), (16.7, .6)), "Lower": ((326, 56), (9.0, 2.7), (735, 131)),
      "Upper": ((53.5, 19.9), (112, 49), (17.5, .5))}
v7 = [cmp("lower-body error: Lower reward vs Full reward", T5["Lower"][1], T5["Full"][1]),
      cmp("upper-body error: Upper reward vs Full reward", T5["Upper"][2], T5["Full"][2]),
      cmp("lower-body error: Upper reward vs Full reward (reward not read)", T5["Upper"][1], T5["Full"][1]),
      cmp("upper-body error: Lower reward vs Full reward (reward not read)", T5["Lower"][2], T5["Full"][2])]
RES["V7_table5_pairs"] = v7
RES["V7b_ratios"] = {"lower_read_vs_full": round(9.0 / 6.3, 2), "upper_read_vs_full": round(17.5 / 16.7, 2),
                     "lower_unread_vs_full": round(112 / 6.3, 1), "upper_unread_vs_full": round(735 / 16.7, 1)}

# ---------------------------------------------------------------- V8: 그림 판독 값의 일관성 (그림 10b, 10c)
# 48개 정책(4x4 격자 x 시드 3)의 stroke imbalance 평균은 tau_s별 평균과 N별 평균 어느 쪽으로 모아도 같아야 한다.
fig10b = {0.2: 0.24, 0.4: 0.38, 0.6: 0.53, 0.8: 0.73}   # 0.24, 0.73은 본문 수치, 나머지는 그림 판독
fig10c = {1: 0.65, 2: 0.55, 4: 0.38, 8: 0.30}            # 0.65, 0.30은 본문 수치, 나머지는 그림 판독
RES["V8_fig10_grand_mean"] = {"by_tau_s": round(float(np.mean(list(fig10b.values()))), 3),
                             "by_N": round(float(np.mean(list(fig10c.values()))), 3),
                             "note": "그림 판독 값(+-0.02). 두 평균이 0.47 부근에서 만난다"}

# 표 II FMP cond 정책(tau_s=0.4, N=4)과 부록 F-D 서술의 정합성
# 시드 3개 중 둘은 두 타법을 모두 치고 하나는 거의 전부 포핸드로 답한다(부록 F-D).
# 명령 타법 성공률 = (pFH + pBH) / 2 (명령은 포핸드와 백핸드가 반반).
mean_cmd, sd_cmd = 0.48, 0.11
RES["V9_table2_fmp_cond_seed_structure"] = {
    "cmd_stroke_mean": mean_cmd, "sd": sd_cmd,
    "example_two_seeds_equal": {"two_seeds": 0.54, "third_seed_solves": round(3 * mean_cmd - 2 * 0.54, 2),
                                "implied_sample_sd": round(float(np.std([0.54, 0.54, 3 * mean_cmd - 2 * 0.54], ddof=1)), 3)},
    "note": "두 시드가 같은 값이라고 가정하면 세 번째 시드의 명령 타법 성공률이 0.36이고 표본 SD는 0.10으로 보고된 0.11에 가깝다"}

# ---------------------------------------------------------------- V10: 하이퍼파라미터와 차원 산술
H, D = 10, 59
dims = {"root_pos": 3, "root_ori6d": 6, "joints": 29, "key_bodies": 15, "root_lin_vel": 3, "root_ang_vel": 3}
RES["V10_dims"] = {"D_sum": sum(dims.values()), "D_paper": D, "frechet_feature_dim": H * (6 + 29 + 15),
                   "frechet_paper": 500, "goal_reaching_feature_dim": 6 + 29 + 15, "goal_paper": 50}
# 정책 관측: 프레임 = 3+3+29+29+29 + 명령
act_frame = 3 + 3 + 29 + 29 + 29
RES["V10b_actor_obs"] = {"frame_without_command": act_frame, "tennis_command_dim": 12,
                         "history": 5, "total": 5 * (act_frame + 12),
                         "steer_command": 2 + 2 + 1, "note": "조향 명령(진행 방향 2 + 바라보는 방향 2 + 속도 1)=5는 표 E-1의 5와 같다"}
cond_tennis = 3 + 3 + 1
RES["V10c_conditions"] = {"tennis_cond": cond_tennis, "tennis_cmd_dim": 12,
                          "cmd_minus_cond_plus_vout_swap": 12 - cond_tennis,
                          "reading": "명령 12 = 조건 7 + 공 위치 3 + 착지 목표 2(수평)로 읽으면 맞는다(해석, 논문에 항목별 차원 없음)"}

# 비용 산술
envs, steps, iters = 4096, 24, 30000
per_iter = envs * steps
RES["V11_compute"] = {
    "samples_per_iter": per_iter, "total_samples": per_iter * iters,
    "scale_freeze_iters": round(5e7 / per_iter, 1), "paper_says": "약 500",
    "box_style_ramp": "반복 10,000-20,000은 전체 30,000의 33%-67%",
    "episode_steps_20s": 20 * 50, "episode_steps_5s": 5 * 50,
}

# 프라이어 매개변수 수 추정(DiT형 블록: qkv+proj, FFN 512, adaLN-Zero 6x128)
w, ff, nb = 128, 512, 2
blk = (3 * w * w + 3 * w) + (w * w + w) + (w * ff + ff) + (ff * w + w) + (w * 6 * w + 6 * w)
emb_in = D * w + w
t_mlp = (w * w + w) * 2  # 사인파 임베딩(128) -> 128 -> 128
cond_proj = 7 * w + w
final = (w * 2 * w + 2 * w) + (w * D + D)
params = nb * blk + emb_in + t_mlp + cond_proj + final
RES["V12_prior_params_estimate"] = {"per_block": blk, "total": params, "paper": "약 0.7M",
                                    "assumption": "adaLN-Zero 블록, 시간 임베딩 MLP 128, 조건 선형 7->128. 논문에 층별 표가 없어 추정"}
# 학습·추론 FLOPs 대략
tok = H
fwd_flops = 2 * params * tok
RES["V13_flops"] = {
    "prior_forward_flops_per_window": fwd_flops,
    "projection_flops_per_policy_iter_N4": fwd_flops * 4 * per_iter,
    "projection_flops_total_30k_iters": fwd_flops * 4 * per_iter * iters,
    "prior_training_flops_200k_iters_bs1024": 3 * fwd_flops * 1024 * 200_000,
    "note": "FLOPs ~ 2 x 매개변수 x 토큰(순전파), 학습은 3배. 어텐션 항과 비효율은 무시한 하한 추정"}
f = RES["V13_flops"]
for name, tf in [("M4Pro_MPS_assume_1TFLOPS_effective", 1e12), ("RTX4090_assume_20TFLOPS_effective", 2e13)]:
    f[f"projection_hours_{name}"] = round(f["projection_flops_total_30k_iters"] / tf / 3600, 1)
    f[f"prior_training_hours_{name}"] = round(f["prior_training_flops_200k_iters_bs1024"] / tf / 3600, 2)

# ---------------------------------------------------------------- V14: 데이터 시간 산술
RES["V14_data_arith"] = {
    "100style_per_style_minutes_incl_mirror": round(6.7 * 60 / 100, 2), "neutral_paper_minutes": 4,
    "tennis_mean_stroke_seconds": round(24 * 60 / 500, 2), "tennis_fh_plus_bh": 285 + 215,
    "box_mean_clip_seconds": round(5 * 60 / 56, 2), "box_clip_range_seconds": [2.4, 7.7],
    "box_init_state_percent_sum": 35 + 20 + 30 + 15,
    "note": "Table I 각주는 '재생 시간이 좌우 반전 클립을 포함한다'고 하나 부록 A는 보행 데이터만 반전했다고 적고 테니스는 반전하지 않았다(부록 D). 상자 5분의 반전 포함 여부는 논문만으로 알 수 없다"}

# ---------------------------------------------------------------- V15: 물리 상수 타당성
rho, Cd, r, m = 1.2, 0.55, 0.033, 0.057
kd = 0.5 * rho * Cd * math.pi * r * r / m
RES["V15_drag"] = {"kd_paper": 0.0212, "kd_from_Cd0.55": round(kd, 4), "Cd_implied": round(0.0212 * m / (0.5 * rho * math.pi * r * r), 3),
                   "terminal_speed_mps": round(math.sqrt(9.81 / 0.0212), 1)}

# 충돌 식 E-7이 임펄스+반발계수 모델에서 나오는가(수치)
rng = np.random.default_rng(0)
err = 0.0
cr = 0.43
for _ in range(1000):
    vin = rng.normal(size=3) * 10
    vout = rng.normal(size=3) * 10
    nstar = (vout - vin) / np.linalg.norm(vout - vin)
    vn = (vout + cr * vin) @ nstar / (1 + cr)
    # 공: v_after = vin + J n, 상대 법선 속도: (v_after - vs).n = -cr (vin - vs).n, vs = vn * n
    vs = vn * nstar
    J = np.linalg.norm(vout - vin)
    v_after = vin + J * nstar
    err = max(err, float(np.linalg.norm(v_after - vout)),
              abs(float((v_after - vs) @ nstar + cr * (vin - vs) @ nstar)))
RES["V16_impact_model_residual"] = {"max_abs_residual": err}

# 부록 C 항등식: 속도 예측 -> 잡음 예측, SMP 오차 = a/(1-a) |x_hat - x1|^2, N=1 잔차 = (1-tau)(v - (x1-eps))
errs = []
for _ in range(1000):
    d = 59 * 10
    x1 = rng.normal(size=d); eps = rng.normal(size=d)
    tau = rng.uniform(0.05, 0.95)
    xt = (1 - tau) * eps + tau * x1
    v = rng.normal(size=d)  # 임의의 (비최적) 속도장 출력
    eps_hat = xt - tau * v
    a = tau  # sqrt(a)=tau 대응이 아니라 부록 C의 치환: sqrt(abar)->tau, sqrt(1-abar)->(1-tau)
    xhat = xt + (1 - tau) * v
    # C-3에 치환(sqrt(abar_i)=tau, sqrt(1-abar_i)=1-tau): (xt - (1-tau) eps_hat)/tau
    # 부록 C는 '치환'을 인용만 하므로 다른 항등식 두 개를 직접 검사한다.
    r1 = np.linalg.norm((xt - (1 - tau) * eps_hat) / tau - xhat)
    resid = xhat - x1
    r2 = np.linalg.norm(resid - (1 - tau) * (v - (x1 - eps)))
    errs.append((r1, r2))
errs = np.array(errs)
RES["V17_appendixC_identities"] = {"eps_hat_substitution_max_residual": float(errs[:, 0].max()),
                                    "N1_residual_identity_max_residual": float(errs[:, 1].max())}
# 확산 쪽 항등식: eps_hat 오차와 x_hat 오차의 비
ratios = []
for _ in range(1000):
    d = 100
    abar = rng.uniform(0.02, 0.98)
    x1 = rng.normal(size=d); eps = rng.normal(size=d)
    xi = math.sqrt(abar) * x1 + math.sqrt(1 - abar) * eps
    eh = rng.normal(size=d)
    xhat = (xi - math.sqrt(1 - abar) * eh) / math.sqrt(abar)
    lhs = np.sum((eh - eps) ** 2)
    rhs = abar / (1 - abar) * np.sum((xhat - x1) ** 2)
    ratios.append(lhs / rhs)
RES["V18_smp_identity"] = {"ratio_min": float(min(ratios)), "ratio_max": float(max(ratios)),
                           "claim": "C-4 오차 = abar/(1-abar) |x_hat - x1|^2 (부록 C-B)"}

# ---------------------------------------------------------------- V19: 공개 보조 파일 크기 산술 (프로젝트 페이지 데모 정책)
layers = [(525, 512), (512, 256), (256, 128), (128, 29)]
n_par = sum(a * b + b for a, b in layers)
RES["V19_demo_policy_size"] = {"parameters": n_par, "float32_bytes": 4 * n_par,
                               "policy_bin_bytes_metadata": 1753308,
                               "extra_bytes": 1753308 - 4 * n_par, "extra_floats": (1753308 - 4 * n_par) / 4,
                               "obs_normalizer_mean_std_floats_if_525": 2 * 525,
                               "reading": "메타데이터의 파일 크기만 사용했다(내려받지 않음)"}

# ---------------------------------------------------------------- V20: 스타일 보상의 감도 exp(-kappa * e / e_bar)
KAP = {"locomotion/goal": 6, "stylized": 8, "box": 2, "tennis": 8}
ratios_e = [0.1, 0.25, 0.5, 1.0, 2.0]
RES["V20_style_reward_vs_error_ratio"] = {
    "e_over_ebar": ratios_e,
    "reward": {k: [round(math.exp(-kap * r), 5) for r in ratios_e] for k, kap in KAP.items()},
    "reading": "e_bar는 학습 초기(5x10^7 샘플, 약 500 반복)의 평균 오차로 고정되므로, e/e_bar=1은 학습 초기 평균 수준이다. 테니스(kappa=8)에서 초기 평균 수준의 창은 보상 3.4e-4, 오차가 4배 줄어야 0.135가 된다"}
RES["V20b_ebar_note"] = {"tennis_reward_at_mean_error": round(math.exp(-8), 6), "box_reward_at_mean_error": round(math.exp(-2), 3)}

OUT.write_text(json.dumps(RES, ensure_ascii=False, indent=1))
print("V1 nesting all ok:", all(x["ordered"] for x in v1))
print("V2 feasible (sample sd):", RES["V2_all_ok_sample"], "not ok:", [(x["row"], x["col"]) for x in RES["V2_not_ok_sample"]])
print("V2b", RES["V2b_box_task_only_place"])
for k in ["V3_table2_pairs", "V5_table3_pairs", "V6_table4_pairs", "V7_table5_pairs"]:
    print(k)
    for x in RES[k]:
        print("  ", x["comparison"], x["a"], x["b"], x["welch_p_if_sample_sd"], x["welch_p_if_population_sd"])
print("V4", json.dumps(RES["V4_table2_top3_by_mean"], ensure_ascii=False))
for k in ["V6b_fold_changes", "V7b_ratios", "V8_fig10_grand_mean", "V9_table2_fmp_cond_seed_structure", "V10_dims", "V10b_actor_obs",
          "V11_compute", "V12_prior_params_estimate", "V13_flops", "V14_data_arith", "V15_drag", "V16_impact_model_residual",
          "V17_appendixC_identities", "V18_smp_identity", "V19_demo_policy_size", "V20_style_reward_vs_error_ratio"]:
    print(k, json.dumps(RES[k], ensure_ascii=False))
