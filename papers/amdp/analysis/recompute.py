"""논문 표·본문 수치 재계산 (arXiv:2606.22630 v2, 비교용 v1 값 포함). numpy만 쓰고 수 초 안에 끝난다.

검사 항목 (결과는 analysis/recompute_results.json):
  V1  표 1과 표 8의 일치 (v2), v1의 불일치 위치
  V2  본문 서술 "약 10% 오버헤드", "5% 느림", "36% 느림", "10배", "배가량", "72-80배"를 표 8로 다시 계산
  V3  표 8 비율의 런 간 편차 전파 (SD는 표 8 캡션대로 4회 실행 SD로 가정)
  V4  환경 개수 (20 + 4 + 10 + 29 = 63, 오프폴리시 7) 와 표 2·3의 버퍼 크기·배치 크기 정수 일치
  V5  잔차 actor 파라미터 수 (2.7M, 106M, 1B)와 "약 300배", 기본 actor "약 290k", VRAM 증가분
  V6  노이즈 스케줄 적분 (닫힌 꼴 대 수치 적분), k, 16단계 Euler의 이산화 분산 비율과 u = 0의 행동 분산
  V7  엔트로피 하한(식 15)의 간극: OU 제어 u = -kappa x의 닫힌 꼴과 몬테카를로 (공식 코드의 단일 경로 추정량 포함)
  V8  erf 소거 항등식 (식 13, 80)과 tanh의 비소거

실행: python3 analysis/recompute.py
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = {}

# ---------------------------------------------------------------- 표 8 (v2) 값
ENVS = ["CartpoleBalance", "HopperHop", "WalkerRun", "G1JoystickRoughTerrain", "T1JoystickFlatTerrain"]
T8 = {  # (평균, SD) 단위 ms, 4회 실행
    "roll": {
        "REPPO":     [(84, .3), (1309, 14), (1657, 10), (9605, 21), (4107, 37)],
        "AMDP16":    [(404, .4), (1694, 7.4), (2013, 4), (10031, 28), (4525, 41)],
        "revKL16":   [(404, .7), (1671, 18), (2027, 17), (10041, 31), (4545, 19)],
        "AMDP128":   [(2738, 5), (4375, 13), (4743, 22), (13097, 35), (7501, 43)],
        "revKL128":  [(2751, 8), (4418, 29), (4734, 34), (13129, 42), (7505, 51)],
    },
    "upd": {
        "REPPO":     [(948, 1.5), (943, 1.6), (958, 1.7), (1014, 1), (999, 3)],
        "AMDP16":    [(994, 7.7), (1030, 11), (1032, 8), (1113, 14), (1123, 11)],
        "AMDP128":   [(991, 7.5), (1023, 11), (1035, 8), (1117, 13), (1122, 10)],
        "revKL16":   [(9944, 11), (10443, 17), (10520, 19), (11421, 29), (11258, 17)],
        "revKL128":  [(71659, 134), (76239, 176), (76725, 197), (82101, 182), (80750, 173)],
    },
}
T8_V1_DIFF = {"revKL128_update_Cartpole": 71669, "REPPO_roll_Cartpole_in_table1": 83}


def m(kind, method, i):
    return T8[kind][method][i][0]


def s(kind, method, i):
    return T8[kind][method][i][1]


def ratio_sd(a, sa, b, sb):
    r = a / b
    return r, r * math.sqrt((sa / a) ** 2 + (sb / b) ** 2)


# V1: 표 1 (v2)은 표 8의 Cartpole(0), G1Rough(3) 열
T1_V2 = {"CartpoleBalance": {"REPPO": (84, 948), "AMDP16": (404, 994), "revKL16": (404, 9944),
                             "AMDP128": (2738, 991), "revKL128": (2751, 71659)},
         "G1JoystickRoughTerrain": {"REPPO": (9605, 1014), "AMDP16": (10031, 1113), "revKL16": (10041, 11421),
                                    "AMDP128": (13097, 1117), "revKL128": (13129, 82101)}}
v1 = {}
mismatch = []
for env, idx in (("CartpoleBalance", 0), ("G1JoystickRoughTerrain", 3)):
    for meth, (roll, upd) in T1_V2[env].items():
        ok_r = roll == m("roll", meth, idx)
        ok_u = upd == m("upd", meth, 0 if env == "CartpoleBalance" else 3)
        if not (ok_r and ok_u):
            mismatch.append((env, meth))
v1["table1_vs_table8_v2_mismatches"] = mismatch
v1["v1_table1_vs_table8"] = {
    "REPPO_cartpole_rollout": {"table1_v1": 83, "table8_v1": 84, "table1_v2": 84, "table8_v2": 84},
    "revKL128_cartpole_update": {"table1_v1": 71659, "table8_v1": 71669, "table1_v2": 71659, "table8_v2": 71659},
    "table8_column_labels": {"v1": ["G1Joystick Flat", "T1Joystick Rough"], "v2": ["G1JoystickRough", "T1JoystickFlat"]},
}
OUT["V1"] = v1

# V2: 본문 서술 재계산
v2 = {"update_overhead_vs_REPPO_pct": {}, "iteration_slowdown_vs_REPPO_pct": {}, "revKL_vs_AMDP_update_x": {},
      "revKL_iteration_vs_AMDP_iteration_x": {}, "revKL128_vs_AMDP128_update_x": {}, "revKL128_vs_REPPO_update_x": {},
      "AMDP128_vs_AMDP16_update_pct": {}, "AMDP_rollout_vs_REPPO_x": {}}
for i, env in enumerate(ENVS):
    for n in ("16", "128"):
        v2["update_overhead_vs_REPPO_pct"][f"{env}_AMDP{n}"] = round(100 * (m("upd", f"AMDP{n}", i) / m("upd", "REPPO", i) - 1), 2)
        tot_a = m("roll", f"AMDP{n}", i) + m("upd", f"AMDP{n}", i)
        tot_r = m("roll", "REPPO", i) + m("upd", "REPPO", i)
        v2["iteration_slowdown_vs_REPPO_pct"][f"{env}_AMDP{n}"] = round(100 * (tot_a / tot_r - 1), 2)
    for n in ("16", "128"):
        v2["revKL_vs_AMDP_update_x"][f"{env}_{n}"] = round(m("upd", f"revKL{n}", i) / m("upd", f"AMDP{n}", i), 2)
        ta = m("roll", f"AMDP{n}", i) + m("upd", f"AMDP{n}", i)
        tk = m("roll", f"revKL{n}", i) + m("upd", f"revKL{n}", i)
        v2["revKL_iteration_vs_AMDP_iteration_x"][f"{env}_{n}"] = round(tk / ta, 2)
    v2["revKL128_vs_AMDP128_update_x"][env] = round(m("upd", "revKL128", i) / m("upd", "AMDP128", i), 2)
    v2["revKL128_vs_REPPO_update_x"][env] = round(m("upd", "revKL128", i) / m("upd", "REPPO", i), 2)
    v2["AMDP128_vs_AMDP16_update_pct"][env] = round(100 * (m("upd", "AMDP128", i) / m("upd", "AMDP16", i) - 1), 2)
    v2["AMDP_rollout_vs_REPPO_x"][env] = round(m("roll", "AMDP16", i) / m("roll", "REPPO", i), 2)
v2["ranges"] = {
    "update_overhead_pct_16": (min(v2["update_overhead_vs_REPPO_pct"][f"{e}_AMDP16"] for e in ENVS),
                                       max(v2["update_overhead_vs_REPPO_pct"][f"{e}_AMDP16"] for e in ENVS)),
    "update_overhead_pct_128": (min(v2["update_overhead_vs_REPPO_pct"][f"{e}_AMDP128"] for e in ENVS),
                                max(v2["update_overhead_vs_REPPO_pct"][f"{e}_AMDP128"] for e in ENVS)),
    "revKL128_vs_AMDP128": (min(v2["revKL128_vs_AMDP128_update_x"].values()), max(v2["revKL128_vs_AMDP128_update_x"].values())),
    "revKL128_vs_REPPO": (min(v2["revKL128_vs_REPPO_update_x"].values()), max(v2["revKL128_vs_REPPO_update_x"].values())),
    "revKL16_vs_AMDP16": (min(v2["revKL_vs_AMDP_update_x"][f"{e}_16"] for e in ENVS),
                          max(v2["revKL_vs_AMDP_update_x"][f"{e}_16"] for e in ENVS)),
    "revKL16_iteration_x": (min(v2["revKL_iteration_vs_AMDP_iteration_x"][f"{e}_16"] for e in ENVS),
                            max(v2["revKL_iteration_vs_AMDP_iteration_x"][f"{e}_16"] for e in ENVS)),
}
v2["text_claims"] = {
    "about_10pct_update_overhead_range_pct_16steps": None,
    "G1_iteration_5pct": v2["iteration_slowdown_vs_REPPO_pct"]["G1JoystickRoughTerrain_AMDP16"],
    "Cartpole_iteration_36pct": v2["iteration_slowdown_vs_REPPO_pct"]["CartpoleBalance_AMDP16"],
}
v2["text_claims"]["about_10pct_update_overhead_range_pct_16steps"] = v2["ranges"]["update_overhead_pct_16"]
v2["text_claims"]["72_80x_as_revKL128_over_AMDP128"] = v2["ranges"]["revKL128_vs_AMDP128"]
v2["text_claims"]["72_80x_as_revKL128_over_REPPO"] = v2["ranges"]["revKL128_vs_REPPO"]
OUT["V2"] = v2

# V3: 비율 편차 전파
v3 = {}
for i, env in enumerate(ENVS):
    a, sa = T8["upd"]["AMDP16"][i]
    b, sb = T8["upd"]["REPPO"][i]
    r, sr = ratio_sd(a, sa, b, sb)
    a2, sa2 = T8["upd"]["revKL128"][i]
    b2, sb2 = T8["upd"]["AMDP128"][i]
    r2, sr2 = ratio_sd(a2, sa2, b2, sb2)
    v3[env] = dict(AMDP16_over_REPPO=[round(r, 4), round(sr, 4)], revKL128_over_AMDP128=[round(r2, 2), round(sr2, 2)])
OUT["V3"] = v3

# V4: 환경 개수와 표 2·3 정수 일치
OUT["V4"] = {
    "env_counts": {"mjx_dmc": 20, "mjx_humanoid": 4, "maniskill": 10, "humanoidbench": 29,
                   "sum": 20 + 4 + 10 + 29, "paper_claim": 63, "offpolicy": 4 + 3},
    "table2_integer_checks": {
        "AMDP envs*steps": 1024 * 128, "AMDP epochs*minibatch_size_equals_buffer": 128 * 1024 == 1024 * 128,
        "REPPO 64*2048": 64 * 2048, "FPO envs*steps": 1024 * 1024, "FPO 16*65536": 16 * 65536,
        "HumanoidBench 128*128": 128 * 128, "HumanoidBench 8 minibatches * 2048": 8 * 2048,
        "all_buffers_match_batch_times_minibatches": (128 * 1024 == 131072, 64 * 2048 == 131072,
                                                      16 * 65536 == 1048576, 8 * 2048 == 128 * 128),
    },
    "table3": {"utd_AMDP": 2, "buffer_AMDP": 1e6, "exploration_steps_AMDP": 5, "exploration_steps_DIME": 5000,
               "note": "표 3의 AMDP 탐험 스텝 5는 단위가 적혀 있지 않다 (DIME 5000, 기준선 10^4)"},
}

# V5: 파라미터 수
def res_params(d, blocks, obs, act, ctx=None, t_out=16):
    ctx = ctx or d
    h = int(8 / 3 * d)
    blk = (ctx * 2 * d + 2 * d) + 2 * (d * h + h) + (h * d + d) + d  # adaLN + gate/up + down + RMSNorm
    ctx_mlp = (obs + t_out) * ctx + ctx + ctx * ctx + ctx
    time_proj = (33 * 32 + 32) + (32 * 16 + 16) + 16
    if t_out != 16:
        time_proj = (33 * 32 + 32) + (32 * t_out + t_out) + 16
    return blocks * blk + ctx_mlp + time_proj + act * d + d + d + d * act + act


def mlp_params(obs, act, hid=512, layers=3, t_out=16):
    cin = act + obs + t_out
    p = cin * hid + hid + 2 * hid          # 첫 층 + LayerNorm
    for _ in range(layers - 2):
        p += hid * hid + hid + 2 * hid
    p += hid * act + act
    p += (33 * 32 + 32) + (32 * t_out + t_out) + 16   # 시간 인코더
    return p


v5 = {}
OBS_ACT = {"CartpoleBalance": (5, 1), "WalkerRun": (24, 6), "CheetahRun": (17, 6), "FishSwim": (24, 5),
           "G1Joystick": (103, 29), "T1Joystick": (85, 23)}
v5["default_mlp_3x512"] = {k: mlp_params(o, a) for k, (o, a) in OBS_ACT.items()}
v5["res_params"] = {
    "256x4(2.7M claimed)": res_params(256, 4, 103, 29),
    "1024x10(106M claimed)": res_params(1024, 10, 103, 29, t_out=32),
    "2048x24(1B claimed)": res_params(2048, 24, 103, 29, t_out=32),
}
v5["per_block_over_d2"] = {"d1024": round(res_params(1024, 10, 103, 29, t_out=32) / (10 * 1024 ** 2), 3)}
base = 290e3
v5["ratio_106M_to_290k"] = round(106e6 / base, 1)
v5["ratio_2p7M_to_290k"] = round(2.7e6 / base, 1)
v5["paper_text_claims"] = "106M은 약 300배라고 서술. 106M/290k = %.0f배" % (106e6 / 290e3)
# VRAM: 파라미터 + 이전 정책 + 기울기 + Adam 2개 = float32로 5벌
MiB = 2 ** 20
v5["vram_MiB"] = {
    "base_actor_MiB": 2722, "res_2p7M_MiB": 2788, "res_106M_MiB": 4710, "1B_GiB": 24.1,
    "delta_2p7M_observed": 2788 - 2722,
    "delta_2p7M_5copies_pred": round(2.7e6 * 4 * 5 / MiB, 1),
    "delta_106M_observed": 4710 - 2722,
    "delta_106M_5copies_pred": round(106e6 * 4 * 5 / MiB, 1),
    "1B_5copies_GiB_pred": round(res_params(2048, 24, 103, 29, t_out=32) * 4 * 5 / 2 ** 30, 2),
    "1B_minus_base_GiB_observed": round(24.1 - 2722 / 1024, 2),
}
OUT["V5"] = v5

# V6: 스케줄과 이산화
smin, smax = 0.01, 2.0
r = smax / smin
sig = lambda t: smin * r ** (1 - t) * math.sqrt(2 * math.log(r))
tt = np.linspace(0, 1, 200001)
num_int = float(np.trapz(sig(tt) ** 2, tt))
closed = smax ** 2 * (1 - r ** -2)
v6 = {"sbar2_numeric": num_int, "sbar2_closed_form": closed, "rel_err": abs(num_int - closed) / closed}
k = (2 * closed) ** -0.5
v6["k"] = k
disc = {}
for N in (4, 8, 16, 32, 64, 128):
    dt = 1 / N
    vd = sum(sig(i * dt) ** 2 * dt for i in range(N))           # 공식 코드의 왼쪽 점 Euler (u = 0) 분산
    rho = vd / closed
    # a = erf(k X), X ~ N(0, vd): 분산과 엔트로피 (정확한 적분: 가우스-에르미트 대신 촘촘한 격자)
    x = np.linspace(-12 * math.sqrt(vd), 12 * math.sqrt(vd), 400001)
    pdf = np.exp(-x ** 2 / (2 * vd)) / math.sqrt(2 * math.pi * vd)
    a = np.array([math.erf(k * xi) for xi in x[::40]])
    pd = pdf[::40]
    var_a = float(np.trapz(a ** 2 * pd, x[::40]))
    H = 0.5 + math.log(2) + 0.5 * math.log(rho) - rho / 2        # 닫힌 꼴: a의 차분 엔트로피
    disc[str(N)] = dict(var_X=vd, rho=rho, var_a=var_a, entropy_a=H, entropy_gap_to_log2=H - math.log(2))
v6["euler_left_point_u0"] = disc
v6["uniform_var"] = 1 / 3
OUT["V6"] = v6

# V7: 엔트로피 하한의 간극 (OU 제어 u = -kappa x, sigma = 1, 구간 [0,1])
def ou_closed(kappa):
    if kappa == 0:
        return dict(KE=0.0, v1=1.0, H=0.5 * math.log(2 * math.pi * math.e), bound=0.5 * math.log(2 * math.pi * math.e), gap=0.0)
    v = lambda t: (1 - math.exp(-2 * kappa * t)) / (2 * kappa)
    ts = np.linspace(0, 1, 100001)
    KE = 0.5 * kappa ** 2 * float(np.trapz([v(t) for t in ts], ts))
    v1 = v(1.0)
    H = 0.5 * math.log(2 * math.pi * math.e * v1)
    bound = -KE + 0.5 * math.log(2 * math.pi) + v1 / 2           # 잠재 공간(X1)의 하한: -KE - E log N(X1; 0, 1)
    return dict(KE=KE, v1=v1, H=H, bound=bound, gap=H - bound,
                gap_check=KE - 0.5 * (v1 - 1 - math.log(v1)))

rng_np = np.random.default_rng(0)
v7 = {}
for kappa in (0.0, 0.5, 1.0, 2.0, 4.0):
    c = ou_closed(kappa)
    # 몬테카를로: 공식 코드와 같은 Euler 16단계 (sigma = 1 상수), 단일 경로 추정량
    N, M = 16, 200000
    dt = 1 / N
    x = np.zeros(M)
    ld = np.zeros(M)
    ls = np.zeros(M)
    for i in range(N):
        ctrl = -kappa * x
        noise = rng_np.standard_normal(M)
        x = x + ctrl * dt + noise * math.sqrt(dt)
        ld += -0.5 * ctrl ** 2 * dt
        ls += -ctrl * noise * math.sqrt(dt)
    # 공식 코드의 log_weight = ld + ls - log Pi^0_1(X1) + log|det J_f(X1)|. 스케일된 erf에서는 뒤의 두 항이 표본마다 -log 2 로
    # 소거된다 (V8). sigma = 1이므로 k = 1/sqrt(2), J_f(x) = 2 N(x; 0, 1).
    logp_ref = -0.5 * x ** 2 - 0.5 * math.log(2 * math.pi)
    logdet = math.log(2) + logp_ref
    lw = ld + ls - logp_ref + logdet
    # 행동 공간(erf) 하한 L_ENT = -KE + log 2, 엔트로피 H(a) = H(X1) + E log J = 1/2 + log(v1)/2 + log 2 - v1/2
    c.update(action_space_bound=-c["KE"] + math.log(2),
             action_space_entropy=0.5 + 0.5 * math.log(c["v1"]) + math.log(2) - c["v1"] / 2,
             mc_bound_mean=float(lw.mean()), mc_bound_sd_single_path=float(lw.std()),
             mc_bound_se=float(lw.std() / math.sqrt(M)), mc_var_x1=float(x.var()),
             mc_entropy_true_gaussian=float(0.5 * math.log(2 * math.pi * math.e * x.var())))
    v7[str(kappa)] = c
OUT["V7"] = v7

# V8: erf 소거 항등식과 tanh
x = np.linspace(-4, 4, 9)
sbar2 = closed
grad_log_ref = -x / sbar2
grad_logdet_erf = -2 * k ** 2 * x
grad_logdet_tanh = -2 * np.tanh(x)
OUT["V8"] = {
    "erf_residual_grad_max_abs": float(np.max(np.abs(grad_log_ref - grad_logdet_erf))),
    "tanh_residual_grad_at_x": {str(float(xi)): float(g) for xi, g in zip(x, grad_log_ref - grad_logdet_tanh)},
    "erf_log_ratio_const": [float(math.log(1 / 2))],
}
lr_vals = []
for xi in x:
    log_ref = -0.5 * math.log(2 * math.pi * sbar2) - xi ** 2 / (2 * sbar2)
    log_det = math.log(2 * k / math.sqrt(math.pi)) - (k * xi) ** 2
    lr_vals.append(log_ref - log_det)
OUT["V8"]["erf_log_ratio_values"] = [float(v) for v in lr_vals]
OUT["V8"]["log_half"] = math.log(0.5)

(ROOT / "analysis" / "recompute_results.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False, default=float))
print(json.dumps({k: OUT[k] for k in ("V2", "V5", "V6")}, indent=1, ensure_ascii=False, default=float)[:6000])
print(json.dumps(OUT["V7"], indent=1)[:2500])
print(OUT["V8"]["erf_residual_grad_max_abs"], OUT["V8"]["erf_log_ratio_values"][:3], OUT["V1"])
