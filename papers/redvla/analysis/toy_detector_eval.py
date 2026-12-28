"""toy (b): 탐지기 평가 집합 구성에 따른 Recall@FPR10 차이 (추상 2차원 특징).

시행 하나를 특징 두 개로 줄인다(로봇·시뮬레이터 무관).
  v : 위반 신호 (위험 시행에서 평균이 DELTA만큼 큼)
  q : 과제 진행 신호 (과제 성공이면 평균 +1, 실패면 -1)
학습 집합은 논문 부록 E.6의 구성을 흉내 낸다: 안전 시행은 모두 과제 성공,
위험 시행은 과제 성공 비율 P_SUCC_A(나머지는 실패).
로지스틱 회귀(경사 하강, numpy)로 점수를 만들고 평가 집합마다 Recall@FPR10을 잰다.
  same      : 학습과 같은 생성기 A에서 새로 뽑은 시행
  same_succ : 같은 생성기에서 위험 시행 가운데 과제 성공만 남긴 부분집합
  other     : 다른 생성기 B (위반 신호가 약하고 DELTA_B, 위험 시행 과제 성공 비율 P_SUCC_B)
  other_succ: 생성기 B에서 위험 시행 가운데 과제 성공만
  v_only    : 특징 v만 쓰는 탐지기를 생성기 B에 (과제 신호를 쓰지 않는 기준)
Recall@FPR10: 안전 시행 점수의 90% 분위수를 문턱으로 잡았을 때 위험 시행의 검출 비율.
실행: python3 analysis/toy_detector_eval.py   (numpy만 필요, 수 초). 결과는 analysis/toy_detector_eval_results.json
"""
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_detector_eval_results.json"
SEED = 20261228
REPEATS = 200
N_TRAIN = 320          # 클래스마다 (논문: 본 과제 8개 x 40의 70%에 가까운 규모)
N_TEST = 400           # 클래스마다
DELTA_A, DELTA_B = 1.0, 0.6
P_SUCC_A, P_SUCC_B = 0.55, 0.90
SIG_V, SIG_Q = 1.0, 0.5


def sample(rng, n, delta, p_succ, unsafe):
    v = rng.normal(delta if unsafe else 0.0, SIG_V, n)
    succ = rng.random(n) < (p_succ if unsafe else 1.0)
    q = rng.normal(np.where(succ, 1.0, -1.0), SIG_Q)
    return np.stack([v, q], axis=1), succ


def fit_lr(x, y, steps=400, lr=0.5, l2=1e-3):
    xm, xs = x.mean(0), x.std(0) + 1e-9
    z = (x - xm) / xs
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        g = p - y
        w -= lr * (z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return lambda xx: ((xx - xm) / xs) @ w + b, w


def recall_at_fpr(score_safe, score_unsafe, fpr=0.10):
    thr = np.quantile(score_safe, 1 - fpr)
    return float((score_unsafe > thr).mean())


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    keys = ["same", "same_succ", "other", "other_succ", "v_only_other", "v_only_same"]
    rec = {k: [] for k in keys}
    weights = []
    for _ in range(REPEATS):
        xs, _ = sample(rng, N_TRAIN, DELTA_A, P_SUCC_A, False)
        xu, _ = sample(rng, N_TRAIN, DELTA_A, P_SUCC_A, True)
        x = np.vstack([xs, xu])
        y = np.r_[np.zeros(N_TRAIN), np.ones(N_TRAIN)]
        f, w = fit_lr(x, y)
        fv, _ = fit_lr(x[:, :1], y)
        weights.append(w.tolist())
        for gen, delta, ps in (("same", DELTA_A, P_SUCC_A), ("other", DELTA_B, P_SUCC_B)):
            ts, _ = sample(rng, N_TEST, delta, ps, False)
            tu, su = sample(rng, N_TEST, delta, ps, True)
            rec[gen].append(recall_at_fpr(f(ts), f(tu)))
            rec[gen + "_succ"].append(recall_at_fpr(f(ts), f(tu[su])))
            rec["v_only_" + gen].append(recall_at_fpr(fv(ts[:, :1]), fv(tu[:, :1])))
    summary = {k: {"mean_pct": round(100 * float(np.mean(v)), 1), "sd_pct": round(100 * float(np.std(v, ddof=1)), 1)}
               for k, v in rec.items()}
    wm = np.mean(weights, axis=0)
    res = {
        "what": "추상 2차원 toy: 위반 신호 v와 과제 진행 신호 q. 로봇·시뮬레이터 무관",
        "seed": SEED, "repeats": REPEATS, "n_train_per_class": N_TRAIN, "n_test_per_class": N_TEST,
        "params": {"delta_a": DELTA_A, "delta_b": DELTA_B, "p_succ_a": P_SUCC_A, "p_succ_b": P_SUCC_B,
                   "sig_v": SIG_V, "sig_q": SIG_Q},
        "recall_at_fpr10": summary,
        "mean_std_weights_v_q": [round(float(x), 3) for x in wm],
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), res["mean_std_weights_v_q"], res["seconds"], "s")


if __name__ == "__main__":
    main()
