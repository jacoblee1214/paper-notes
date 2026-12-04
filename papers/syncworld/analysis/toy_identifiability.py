"""토이 2: 상호작용 이력만으로 행동-시각 대응을 정할 수 있는 조건 (numpy, 2초 미만).

논문의 핵심 주장(보정 에피소드가 이력만으로 모호한 대응을 풀어 준다, 3.1–3.2절)을 가장 단순한 선형 모형으로 본다.
  - 알 수 없는 대응 M (2x3): 3축 이동 행동 -> 화면 속 2차원 움직임. M = P R S (임의 회전 R, 축 부호·순서 S, 투영 P, 배율).
  - 이력: 24번의 (행동, 움직임) 쌍. 전문가 시연처럼 한 구간에서 k개 축만 주로 움직인다(나머지 축 잔여 크기 leak).
  - 보정: 세 축을 각각 한 번씩 움직인 짧은 기록(축당 4스텝, 부호 한 방향).
  - 추정기: 최소제곱(작은 릿지). 평가: 모든 축을 쓰는 새 행동으로 예측한 화면 움직임의 상대 오차.
이 토이는 정보량만 본다. 실제 모델은 영상 단서와 학습된 사전 지식으로 일부를 메울 수 있으므로, 결과는 '이력만으로는 식별되지 않는 경우가 있다'는 하한 설명이다.

실행: python3 analysis/toy_identifiability.py → analysis/toy_identifiability_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_identifiability_results.json"
rng = np.random.default_rng(1)
TRIALS = 4000
HIST = 24
NOISE = 0.05


def random_mapping():
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    s = np.eye(3)[rng.permutation(3)] * rng.choice([-1, 1], 3)
    return rng.uniform(0.5, 2.0) * (q @ s)[:2, :]


def fit(A, Y, lam=1e-3):
    return Y.T @ A @ np.linalg.inv(A.T @ A + lam * np.eye(3))


def rel_err(M, Mh, A_test):
    d = (Mh - M) @ A_test.T
    ref = M @ A_test.T
    return np.linalg.norm(d, axis=0) / np.linalg.norm(ref, axis=0)


res = {"settings": {"history_steps": HIST, "noise": NOISE, "leak": 0.05, "trials": TRIALS}, "rows": []}
for k in (1, 2, 3):
    e_hist, e_calib = [], []
    for _ in range(TRIALS):
        M = random_mapping()
        active = rng.choice(3, k, replace=False)
        A = rng.normal(size=(HIST, 3)) * 0.05
        A[:, active] = rng.normal(size=(HIST, k))
        Y = A @ M.T + rng.normal(size=(HIST, 2)) * NOISE
        Ac = np.repeat(np.eye(3), 4, axis=0)  # 축마다 4스텝
        Yc = Ac @ M.T + rng.normal(size=(12, 2)) * NOISE
        A_test = rng.normal(size=(16, 3))
        e_hist.append(np.median(rel_err(M, fit(A, Y), A_test)))
        e_calib.append(np.median(rel_err(M, fit(np.vstack([A, Ac]), np.vstack([Y, Yc])), A_test)))
    e_hist, e_calib = np.array(e_hist), np.array(e_calib)
    res["rows"].append({
        "active_axes_in_history": k,
        "history_only_median_rel_err": round(float(np.median(e_hist)), 3),
        "history_only_p90_rel_err": round(float(np.quantile(e_hist, 0.9)), 3),
        "with_calibration_median_rel_err": round(float(np.median(e_calib)), 3),
        "with_calibration_p90_rel_err": round(float(np.quantile(e_calib, 0.9)), 3),
    })
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for r in res["rows"]:
    print(r)
