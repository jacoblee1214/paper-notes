"""CPU toy T2: 슬라이딩 창 재인코딩(SWR)의 창 크기 W가 오차 누적에 주는 효과를 세 가지 오차 모형에서 비교한다.

우리가 만든 모형이다. 논문(§3.3, 부록 C)의 가정과 표 3·23의 시퀀스 배치만 빌려 왔다.
프레임 T = 30, 프레임당 토큰 80 + 행동 13, 문맥 1280 (표 3 설정). 학습 시퀀스 길이 S = 1931 (부록 B.3).

모형
  A 논문 가정 A1·A2 그대로: e_t = α e_(t-1) + ε_t, 경계에서 문맥 오차 η = e_kW + δq (재인코딩은 오차를 지우지 않고 δq를 더함)
  B 길이 의존 오차: A에 더해, 생성 위치가 학습 길이 S를 넘으면 한 걸음 오차가 ε_t (1 + κ (L_t - S)/93)로 커짐
  C 숨은 토큰 표류: 디코딩된 프레임에 보이지 않는 토큰 쪽 오차 h가 무작위 걸음으로 쌓여 e에 γ|h|만큼 더해지고,
    재인코딩하면 h = 0 (토크나이저가 디코딩된 프레임만 다시 읽으므로)
각 모형에서 W ∈ {1, 2, 3, 4, 5, 6, 7, 8, 10, 15, AR}의 프레임 평균 오차와 마지막 프레임 오차를 낸다.
결과: analysis/toy_swr_window_results.json
실행: python3 analysis/toy_swr_window.py   (numpy, 수 초, 시드 0, 설정마다 시행 2000회)
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_swr_window_results.json"
SEED, TRIALS, T = 0, 2000, 30
NC, PER, NTOK, S_TRAIN = 1280, 93, 80, 1931
WS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, "AR"]
EPS0, ALPHA = 0.01, 0.8


def simulate(rng, W, model, dq_ratio, kappa=0.0, gamma=0.0, sd_h=0.01):
    eps = rng.uniform(0, 2 * EPS0, size=(TRIALS, T))
    xi = sd_h * rng.standard_normal((TRIALS, T))
    e = np.zeros(TRIALS)
    h = np.zeros(TRIALS)
    errs = np.zeros((TRIALS, T))
    j = 0
    for t in range(T):
        if W != "AR" and j == W:  # 창 경계: 마지막 프레임을 디코딩·재인코딩
            e = e + dq_ratio * EPS0
            h = np.zeros(TRIALS)
            j = 0
        pos_end = NC + PER * (j + 1) + NTOK
        step = eps[:, t]
        if model == "B" and pos_end > S_TRAIN:
            step = step * (1 + kappa * (pos_end - S_TRAIN) / PER)
        h = h + xi[:, t]
        extra = gamma * np.abs(h) if model == "C" else 0.0
        e = ALPHA * e + step + extra
        errs[:, t] = e
        j += 1
    return float(errs.mean()), float(errs[:, -1].mean())


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    settings = {
        "A_dq1": dict(model="A", dq_ratio=1.0), "A_dq3": dict(model="A", dq_ratio=3.0), "A_dq10": dict(model="A", dq_ratio=10.0),
        "B_k0.3_dq3": dict(model="B", dq_ratio=3.0, kappa=0.3), "B_k1_dq3": dict(model="B", dq_ratio=3.0, kappa=1.0),
        "B_k1_dq10": dict(model="B", dq_ratio=10.0, kappa=1.0),
        "C_g1_dq3": dict(model="C", dq_ratio=3.0, gamma=1.0), "C_g3_dq3": dict(model="C", dq_ratio=3.0, gamma=3.0),
        "C_g3_dq10": dict(model="C", dq_ratio=10.0, gamma=3.0),
    }
    res = {"seed": SEED, "trials": TRIALS, "frames": T, "eps0": EPS0, "alpha": ALPHA, "train_seq_len": S_TRAIN,
           "W_grid": [str(w) for w in WS], "settings": {}}
    for name, kw in settings.items():
        rows = {}
        for W in WS:
            m, last = simulate(rng, W, **kw)
            rows[str(W)] = {"mean_err": round(m, 5), "last_err": round(last, 5)}
        best = min(rows, key=lambda k: rows[k]["mean_err"])
        ar = rows["AR"]["mean_err"]
        res["settings"][name] = {"params": kw, "by_W": rows, "best_W_mean": best,
                                 "best_over_AR": round(rows[best]["mean_err"] / ar, 3),
                                 "W6_over_AR": round(rows["6"]["mean_err"] / ar, 3)}
    res["seconds"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, s in res["settings"].items():
        print(f"{name:12s} best W = {s['best_W_mean']:>3s}  best/AR = {s['best_over_AR']:.3f}  W6/AR = {s['W6_over_AR']:.3f}")
    print("wrote", OUT.relative_to(ROOT), res["seconds"], "s")


if __name__ == "__main__":
    main()
