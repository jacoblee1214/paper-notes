"""FMP 투영(식 5-6)의 두 가지 주장을 닫힌 형태의 최적 속도장에서 검사하는 장난감 실험.

검사하는 주장 (논문 위치)
- T1 (V-F2, 그림 9): 조건이 입력과 어긋나면 tau_s가 "조건과 입력 사이의 다이얼"로 작동하고, 적분 단계 N이 많을수록
  전이가 작은 tau_s로 이동한다.
- T2 (부록 C, IV-F): N=1 투영은 노이즈가 섞인 창과 양립하는 모든 데이터의 평균(여러 모드의 혼합)이 될 수 있고,
  N 단계 적분은 한 모드로 끝난다.

설정: 데이터가 R^d의 두 모드(평균 +mu, -mu, 모드 내 등방 표준편차 s0)의 혼합이다. 두 모드는 포핸드와 백핸드의 장난감 대응이다.
최적 속도장 v(x, tau) = E[x1 - eps | x_tau]을 가우시안 혼합의 사후분포로 닫힌 형태로 계산한다(학습 없음).
조건부 prior는 조건이 가리키는 한 모드만의 속도장이고, 무조건 prior는 두 모드 혼합의 속도장이다.
실제 학습된 신경망이 아니므로 "최적 모델 가정에서의 거동"만 보인다. 결과는 논문 그림 9의 경향과 같은 방향인지만 확인한다.

실행: python3 analysis/toy_projection.py   (numpy, 수 초)
출력: analysis/toy_projection_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_projection_results.json"
d, s0, sep = 16, 0.3, 2.0            # 차원, 모드 내 표준편차, 모드 중심 거리/2 (단위 노름)
rng_master = np.random.default_rng(0)
mu0 = np.ones(d) / np.sqrt(d) * sep  # +mu 모드(A), -mu 모드(B)
MUS = np.stack([mu0, -mu0])


def post_means(x, tau, mu, s):
    """한 가우시안 모드 N(mu, s^2 I) 안에서 E[x1|x_tau], E[eps|x_tau] (x_tau = (1-tau) eps + tau x1)."""
    var = tau ** 2 * s ** 2 + (1 - tau) ** 2
    r = x - tau * mu
    ex1 = mu + tau * s ** 2 / var * r
    eeps = (1 - tau) / var * r
    return ex1, eeps, var


def velocity(x, tau, modes, weights=None):
    """modes: 사용할 모드 인덱스 목록. 혼합 사후분포 가중으로 v = E[x1] - E[eps]."""
    comps = []
    logw = []
    for j in modes:
        ex1, eeps, var = post_means(x, tau, MUS[j], s0)
        r2 = np.sum((x - tau * MUS[j]) ** 2, axis=1)
        lw = -0.5 * r2 / var - 0.5 * d * np.log(var)
        comps.append(ex1 - eeps)
        logw.append(lw)
    logw = np.stack(logw, 1)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(1, keepdims=True)
    return sum(w[:, [i]] * comps[i] for i in range(len(modes)))


def project(x1, eps, tau_s, N, modes):
    x = (1 - tau_s) * eps + tau_s * x1
    dt = (1 - tau_s) / N
    for n in range(N):
        x = x + dt * velocity(x, tau_s + n * dt, modes)
    return x


def nearest_mode(x):
    dist = np.stack([np.linalg.norm(x - m, axis=1) for m in MUS], 1)
    return dist.argmin(1), dist.min(1)


res = {"setup": {"d": d, "s0": s0, "mode_center_norm": sep, "within_mode_sd_total_norm": s0 * np.sqrt(d)}}
taus = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
Ns = [1, 2, 4, 8, 16]
n_samp, n_seed = 4000, 3

# ---- T1: 입력은 모드 A에서 뽑고 조건은 B(조건부 prior = 모드 B만). 참조가 B로 분류되는 비율.
t1 = {str(N): [] for N in Ns}
t1_sd = {str(N): [] for N in Ns}
for N in Ns:
    for ts in taus:
        rates = []
        for sd in range(n_seed):
            rng = np.random.default_rng(100 + sd)
            x1 = MUS[0] + s0 * rng.normal(size=(n_samp, d))
            eps = rng.normal(size=(n_samp, d))
            ref = project(x1, eps, ts, N, modes=[1])
            k, _ = nearest_mode(ref)
            rates.append(float(np.mean(k == 1)))
        t1[str(N)].append(round(float(np.mean(rates)), 3))
        t1_sd[str(N)].append(round(float(np.std(rates)), 3))
# 전이점: 조건 추종률이 0.5 아래로 내려가는 tau_s (선형 보간)
def crossing(curve):
    for i in range(len(curve) - 1):
        if curve[i] >= 0.5 > curve[i + 1]:
            a, b = taus[i], taus[i + 1]
            return round(a + (curve[i] - 0.5) / (curve[i] - curve[i + 1]) * (b - a), 3)
    return None
res["T1_condition_following_rate"] = {"taus": taus, "by_N": t1, "sd_over_seeds": t1_sd,
                                      "half_crossing_tau_s": {str(N): crossing(t1[str(N)]) for N in Ns}}

# ---- T1b: 논문과의 차이 점검용 대조: 입력도 모드 B(일치)일 때 조건 추종률은 1이어야 한다.
rng = np.random.default_rng(7)
x1 = MUS[1] + s0 * rng.normal(size=(n_samp, d)); eps = rng.normal(size=(n_samp, d))
res["T1b_matched_input_following"] = {str(ts): float(np.mean(nearest_mode(project(x1, eps, ts, 4, [1]))[0] == 1)) for ts in [0.2, 0.5, 0.8]}

# ---- T2: 무조건 prior(두 모드 혼합). 입력은 두 모드의 정중앙 근처(모호한 창)에 작은 잡음.
# 지표 1: 모드 축 위치 a = ref . mu_hat / sep (한 모드 위면 +-1 근처, 두 모드의 혼합(평균)이면 0 근처). |a| < 0.5이면 "혼합"으로 센다.
# 지표 2: 모드 축에 수직인 성분의 노름 / 모드 반경(s0 sqrt(d)). 모드에서 뽑은 점은 1 근처, 평균처럼 뭉개지면 1보다 작다.
unit = s0 * np.sqrt(d)
mu_hat = mu0 / np.linalg.norm(mu0)
t2_blend = {str(N): [] for N in Ns}
t2_perp = {str(N): [] for N in Ns}
t2_axis = {str(N): [] for N in Ns}
T2_TAUS = [0.2, 0.4, 0.6, 0.8]
for N in Ns:
    for ts in T2_TAUS:
        rng = np.random.default_rng(11)
        x1 = 0.05 * rng.normal(size=(n_samp, d))   # 두 모드의 정중앙 근처
        eps = rng.normal(size=(n_samp, d))
        ref = project(x1, eps, ts, N, modes=[0, 1])
        a = ref @ mu_hat / sep
        perp = np.linalg.norm(ref - np.outer(ref @ mu_hat, mu_hat), axis=1) / unit
        t2_blend[str(N)].append(round(float(np.mean(np.abs(a) < 0.5)), 3))
        t2_axis[str(N)].append(round(float(np.mean(np.abs(a))), 3))
        t2_perp[str(N)].append(round(float(np.mean(perp)), 2))
res["T2_unconditional_ambiguous_input"] = {"taus": T2_TAUS, "blend_fraction_abs_a_lt_0.5_by_N": t2_blend,
                                           "mean_abs_axis_position_by_N": t2_axis,
                                           "perp_norm_in_mode_radii_by_N": t2_perp,
                                           "reading": "|a| 평균이 1에 가까우면 한 모드에 착지, 0.5 미만 비율이 혼합 비율"}

# ---- T3: 입력이 모드 위(정상 창)일 때 투영이 입력을 보존하는 정도: |ref - x1| / 모드 반경 (조건 일치, N=4)
t3 = {}
for ts in [0.2, 0.4, 0.6, 0.8]:
    rng = np.random.default_rng(13)
    x1 = MUS[0] + s0 * rng.normal(size=(n_samp, d)); eps = rng.normal(size=(n_samp, d))
    ref = project(x1, eps, ts, 4, [0])
    t3[str(ts)] = round(float(np.mean(np.linalg.norm(ref - x1, axis=1)) / unit), 2)
res["T3_input_preservation_matched_N4"] = {"mean_dist_ref_to_input_in_mode_radii": t3}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("T1 rates (rows N, cols tau_s", taus, ")")
for N in Ns:
    print(N, t1[str(N)])
print("half crossing", res["T1_condition_following_rate"]["half_crossing_tau_s"])
print("T1b", res["T1b_matched_input_following"])
print("T2", json.dumps(res["T2_unconditional_ambiguous_input"], ensure_ascii=False))
print("T3", res["T3_input_preservation_matched_N4"])
