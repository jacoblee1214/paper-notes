#!/usr/bin/env python3
"""부록 C 식 S5 (예측 토큰이 바뀔 때 어텐션 출력 변화의 상한)를 난수 실험으로 점검한다.

식 S5:  ||z' - z|| <= beta * exp(2 zeta_e) * (zeta_z + 2 zeta_e Gamma)
  beta: 예측 토큰의 어텐션 합, zeta_e: 예측 토큰 로짓의 최대 변화, zeta_z: 값 벡터의 최대 변화(노름),
  Gamma: 원래 값 벡터와 원래 출력 사이의 최대 거리.
검사: (1) 상한이 한 번이라도 깨지는가, (2) 실제 변화 / 상한 비가 얼마나 큰가(가장 나쁜 경우를 찾는 탐색 포함).
실행: python3 analysis/toy_attention_bound.py   (numpy, 수 초, 결과 toy_attention_bound_results.json)
"""
import json
import os

import numpy as np

rng = np.random.default_rng(0)
HERE = os.path.dirname(os.path.abspath(__file__))


def attention(e, v):
    w = np.exp(e - e.max())
    w /= w.sum()
    return w, w @ v


def trial(n_obs, n_fc, d, zeta_e, zeta_z, adversarial=False):
    e = rng.normal(0, 1.5, n_obs + n_fc)
    v = rng.normal(0, 1.0, (n_obs + n_fc, d))
    w, z = attention(e, v)
    beta = w[n_obs:].sum()
    gamma = np.linalg.norm(v - z, axis=1).max()
    if adversarial:
        # 예측 토큰의 로짓을 +/- zeta_e 끝점으로, 값은 (z에서 먼 방향)으로 zeta_z만큼
        s = np.where(rng.random(n_fc) < 0.5, 1.0, -1.0)
        de = np.zeros(n_obs + n_fc)
        de[n_obs:] = s * zeta_e
        u = rng.normal(0, 1, (n_fc, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        dv = np.zeros_like(v)
        dv[n_obs:] = zeta_z * u
    else:
        de = np.zeros(n_obs + n_fc)
        de[n_obs:] = rng.uniform(-zeta_e, zeta_e, n_fc)
        u = rng.normal(0, 1, (n_fc, d))
        u *= zeta_z * rng.uniform(0, 1, (n_fc, 1)) / np.linalg.norm(u, axis=1, keepdims=True)
        dv = np.zeros_like(v)
        dv[n_obs:] = u
    _, z2 = attention(e + de, v + dv)
    change = np.linalg.norm(z2 - z)
    bound = beta * np.exp(2 * zeta_e) * (zeta_z + 2 * zeta_e * gamma)
    return change, bound, beta


res = {"settings": [], "violations": 0, "trials": 0}
for zeta_e in (0.1, 0.5, 1.0, 2.0):
    for zeta_z in (0.1, 0.5, 1.0):
        ratios = []
        for adv in (False, True):
            for _ in range(4000):
                n_obs = rng.integers(5, 60)
                n_fc = rng.integers(5, 60)
                ch, bd, beta = trial(n_obs, n_fc, 16, zeta_e, zeta_z, adv)
                res["trials"] += 1
                if ch > bd + 1e-12:
                    res["violations"] += 1
                ratios.append(ch / bd)
        ratios = np.array(ratios)
        res["settings"].append({"zeta_e": zeta_e, "zeta_z": zeta_z,
                                "ratio_median": float(np.median(ratios)),
                                "ratio_max": float(ratios.max())})
res["ratio_max_overall"] = max(s["ratio_max"] for s in res["settings"])
res["ratio_median_range"] = [min(s["ratio_median"] for s in res["settings"]),
                             max(s["ratio_median"] for s in res["settings"])]

# 논문이 쓰는 두 값(zeta_e = 0 이면 상한은 beta*zeta_z): 예측 토큰 어텐션 59%이면 출력 변화 <= 0.59 zeta_z
res["beta_0.59_values_only_bound_over_zeta_z"] = 0.59

with open(os.path.join(HERE, "toy_attention_bound_results.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
