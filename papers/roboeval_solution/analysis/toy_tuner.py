"""토이 2: 논문 3절의 '에피소드마다 추론 파라미터를 Thompson 표집으로 고르는' 튜너가 잡음 속에서 최적을 찾는 데 몇 회가 필요한가
(numpy + scipy, 단일 프로세스, 1분 안팎).

논문의 서술(3절, 식 아래 단락)만으로 우리가 다시 쓴 작은 모형이다. 공식 코드는 읽기만 했고 가져오거나 실행하지 않았다.
  - 파라미터 J개, 각 보상 곡선은 가우시안 봉우리 K개의 가중합(곡선 평균 0), 에피소드 보상 = 절편 + 곡선 합 + 잡음
  - 보상은 달리면서 표준화하고, 가중치에는 정규 사전분포, 갱신은 닫힌 형태(베이즈 선형회귀)
  - Thompson 한 단계: 사후에서 가중치를 한 번 뽑고 파라미터마다 격자 위의 argmax를 취함
가정(논문에 없음): 참 곡선은 각 파라미터마다 이차 함수이고 범위 끝에서 최대 delta만큼 점수를 잃는다.
  에피소드당 점수 잡음 sigma = 0.1(성공률 99% 전후의 에피소드 점수가 0과 1 근처에 있다는 가정에서 나온 값),
  삭제된 파라미터 간 상호작용은 없다. 표 2의 "±0.02 이하의 차이는 잡음" 서술에 대응하는 delta = 0.01, 0.02, 0.05를 본다.
측정: N회 뒤 사후 평균의 argmax가 기본값(u = 0.5)보다 잃는 점수를 얼마나 줄였는가(회복 비율).
실행: python3 analysis/toy_tuner.py → analysis/toy_tuner_results.json
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_tuner_results.json"

J, K = 6, 8
SIGMA = 0.1
GRID = np.linspace(0, 1, 41)
CENTRES = np.linspace(0, 1, K)
WIDTH = 1.0 / (K - 1)
UU = np.linspace(0, 1, 2001)
BUMP_MEAN = np.exp(-0.5 * ((UU[:, None] - CENTRES[None]) / WIDTH) ** 2).mean(0)
CHECK = [250, 1000, 4000, 16000]


def bumps(u):
    u = np.atleast_1d(u)[:, None]
    return np.exp(-0.5 * ((u - CENTRES[None]) / WIDTH) ** 2) - BUMP_MEAN[None]


def features(u_vec):
    phi = np.zeros(1 + J * K)
    phi[0] = 1.0
    for j in range(J):
        phi[1 + j * K: 1 + (j + 1) * K] = bumps(u_vec[j])[0]
    return phi


def curve(w, j, u):
    return bumps(u) @ w[1 + j * K: 1 + (j + 1) * K]


def run(delta, seed, tracking_prior_peak=0.3):
    rng = np.random.default_rng(seed)
    ustar = rng.uniform(0.1, 0.9, J)
    scale = np.maximum(ustar, 1 - ustar)

    def loss(u):  # 참 손실(최적에서 0)
        return float(np.sum(delta * ((u - ustar) / scale) ** 2))

    D = 1 + J * K
    prior_var = np.r_[1.0, np.full(J * K, 0.5 ** 2)]
    prec = np.diag(1.0 / prior_var)
    prior_mean = np.zeros(D)
    for j in range(J):  # 기본값(u=0.5) 근처의 약한 봉우리
        prior_mean[1 + j * K: 1 + (j + 1) * K] = tracking_prior_peak * np.exp(-0.5 * ((CENTRES - 0.5) / WIDTH) ** 2)
    h = (1.0 / prior_var) * prior_mean
    n, mean_r, m2 = 0, 0.0, 0.0
    chol = None
    stale = 16
    rec, regret_sampled = {}, []
    default_loss = loss(np.full(J, 0.5))
    for t in range(1, max(CHECK) + 1):
        if chol is None or stale >= 16:
            L = np.linalg.cholesky(prec)
            chol = (L, cho_solve((L, True), h))
            stale = 0
        L, mu = chol
        w = mu + solve_triangular(L, rng.standard_normal(D), lower=True, trans="T")
        u = np.array([GRID[int(np.argmax(curve(w, j, GRID)))] for j in range(J)])
        reward = -loss(u) + rng.normal(0, SIGMA)
        regret_sampled.append(loss(u))
        # 달리는 표준화
        n += 1
        d = reward - mean_r
        mean_r += d / n
        m2 += d * (reward - mean_r)
        sd = np.sqrt(m2 / n) if n > 1 else 0.0
        r = (reward - mean_r) / sd if sd > 1e-9 else reward - mean_r
        phi = features(u)
        prec += np.outer(phi, phi)
        h += phi * r
        stale += 1
        if t in CHECK:
            L = np.linalg.cholesky(prec)
            mu = cho_solve((L, True), h)
            ub = np.array([GRID[int(np.argmax(curve(mu, j, GRID)))] for j in range(J)])
            rec[t] = {"recovered_fraction": 1 - loss(ub) / default_loss,
                      "mean_sampled_loss_last_250": float(np.mean(regret_sampled[-250:])),
                      "default_loss": default_loss}
    return rec


t0 = time.time()
res = {"settings": {"J": J, "K": K, "sigma": SIGMA, "seeds": 8, "default_u": 0.5}, "by_delta": {}}
for delta in (0.01, 0.02, 0.05):
    runs = [run(delta, s) for s in range(8)]
    res["by_delta"][str(delta)] = {
        str(n): {"recovered_fraction_mean": round(float(np.mean([r[n]["recovered_fraction"] for r in runs])), 3),
                 "recovered_fraction_min": round(float(np.min([r[n]["recovered_fraction"] for r in runs])), 3),
                 "recovered_fraction_max": round(float(np.max([r[n]["recovered_fraction"] for r in runs])), 3),
                 "sampled_loss_last250_mean": round(float(np.mean([r[n]["mean_sampled_loss_last_250"] for r in runs])), 4),
                 "default_loss_mean": round(float(np.mean([r[n]["default_loss"] for r in runs])), 4)}
        for n in CHECK}
res["seconds"] = round(time.time() - t0, 1)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res["by_delta"], indent=1))
print("seconds", res["seconds"])
