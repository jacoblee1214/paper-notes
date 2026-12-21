"""CPU 장난감: 국소 접촉만으로 숫자를 맞히는 2차원 과제에서 탐색 전략과 시드 수를 비교한다.

질문
1. 움직임 제한이 있을 때, 정보 이득으로 다음 접촉을 고르는 전략이 무작위 걸음(APPLE-RND와 같은 성격)보다
   접촉 예산별로 얼마나 나은가. 평균 정확도(에피소드 전체)와 최종 정확도를 둘 다 본다.
2. 전략 차이가 작을 때 시드 5개로 순위를 얼마나 믿을 수 있는가.

설정
- 숫자: scikit-learn 패키지에 들어 있는 8x8 손글씨 숫자 파일(digits.csv.gz, 1,797장)을 numpy로만 읽는다.
  다운로드 없음. 화소 값 8 이상을 1로 이진화한다.
- 판: 16x16. 숫자는 무작위 위치(오프셋 9x9=81가지)에 놓인다. 에이전트는 위치를 모른다.
- 접촉: 2x2 창(판 넓이의 1.6%, TactileMNIST의 센서 면적 비율 1.9%와 비슷), 화소마다 10% 뒤집힘 잡음.
- 이동: 한 걸음에 창 중심이 유클리드 거리 2화소 이하(센서 한 변 정도, TMBS 코드의 걸음당 1.5 cm와 비슷한 비율).
- 판단: (숫자, 오프셋) 810가지 가설의 베이즈 사후확률. 매 접촉 뒤 숫자 주변확률의 최댓값을 답으로 낸다.
- 시드 하나 = 학습 숫자 200장을 새로 뽑아 만든 형판 + 시험 에피소드 300개. 같은 시드 안에서는 전략끼리
  같은 숫자·위치·시작점을 쓴다(짝지은 비교).

전략
- rw: 무작위 걸음 (닿을 수 있는 13칸 중 균등)
- sweep: 고정 지그재그 (오른쪽으로 2칸씩, 끝에서 2칸 내려가 방향을 바꿈)
- ig_local: 닿을 수 있는 칸 중 창 화소의 숫자 상호정보량 합이 가장 큰 칸
- ig_free: 이동 제한 없이 판 전체에서 같은 기준 (참고용 상한)

출력: analysis/toy_active_touch_results.json
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "toy_active_touch_results.json"

SEEDS = list(range(20))
N_TRAIN = 200
N_EPISODES = 300
K_MAX = 32
CANVAS = 16
DIGIT = 8
WIN = 2
NOISE = 0.10
MOVE = 2.0
STRATEGIES = ["rw", "sweep", "ig_local", "ig_free"]
SUBSAMPLE_DRAWS = 3000


def load_digits() -> tuple[np.ndarray, np.ndarray]:
    spec = importlib.util.find_spec("sklearn")
    if spec is None or spec.origin is None:
        raise SystemExit("scikit-learn 패키지의 digits.csv.gz를 찾지 못했습니다.")
    path = Path(spec.origin).parent / "datasets" / "data" / "digits.csv.gz"
    with gzip.open(path, "rt") as f:
        a = np.loadtxt(f, delimiter=",")
    x = (a[:, :64] >= 8).astype(np.uint8).reshape(-1, 8, 8)
    y = a[:, 64].astype(int)
    return x, y


OFFS = np.array([(r, c) for r in range(CANVAS - DIGIT + 1) for c in range(CANVAS - DIGIT + 1)])  # (81,2)
NPOS = CANVAS - WIN + 1
POS = np.array([(r, c) for r in range(NPOS) for c in range(NPOS)])  # 창 왼쪽 위 (225,2)
MOVES = np.array([(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if dr * dr + dc * dc <= MOVE ** 2])


def window_pixels(pos: np.ndarray) -> np.ndarray:
    """창 왼쪽 위 (B,2) -> 판 화소 번호 (B,4)"""
    r, c = pos[:, 0], pos[:, 1]
    idx = []
    for dr in range(WIN):
        for dc in range(WIN):
            idx.append((r + dr) * CANVAS + (c + dc))
    return np.stack(idx, axis=1)


def make_P1(templates: np.ndarray) -> np.ndarray:
    """P(관측=1 | 숫자 c, 오프셋 o, 화소 p): (10,81,256)"""
    P = np.zeros((10, len(OFFS), CANVAS * CANVAS), np.float64)
    for oi, (r, c) in enumerate(OFFS):
        q = np.zeros((10, CANVAS, CANVAS))
        q[:, r:r + DIGIT, c:c + DIGIT] = templates
        P[:, oi, :] = q.reshape(10, -1)
    return P * (1 - NOISE) + (1 - P) * NOISE


def entropy2(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def class_mi(logb: np.ndarray, P1: np.ndarray) -> np.ndarray:
    """화소별 I(X_p; 숫자) (B,256)"""
    b = np.exp(logb - logb.max(axis=(1, 2), keepdims=True))
    b /= b.sum(axis=(1, 2), keepdims=True)
    bc = b.sum(axis=2)  # (B,10)
    bo = b / np.maximum(bc[:, :, None], 1e-300)
    pc = np.empty((b.shape[0], 10, P1.shape[2]))
    for c in range(10):
        pc[:, c, :] = bo[:, c, :] @ P1[c]
    p = np.einsum("bc,bcp->bp", bc, pc)
    return entropy2(p) - np.einsum("bc,bcp->bp", bc, entropy2(pc))


def window_score(mi: np.ndarray) -> np.ndarray:
    """화소 MI (B,256) -> 창 점수 (B,225)"""
    m = mi.reshape(-1, CANVAS, CANVAS)
    s = np.zeros((m.shape[0], NPOS, NPOS))
    for dr in range(WIN):
        for dc in range(WIN):
            s += m[:, dr:dr + NPOS, dc:dc + NPOS]
    return s.reshape(m.shape[0], -1)


def run_strategy(strategy, canvases, labels, start, P1, rng):
    B = len(labels)
    logb = np.zeros((B, 10, len(OFFS)))
    logP1, logP0 = np.log(P1), np.log(1 - P1)
    pos = start.copy()
    direction = np.ones(B, int)
    acc = np.zeros((B, K_MAX), bool)
    flat = canvases.reshape(B, -1)
    for k in range(K_MAX):
        if k > 0:
            if strategy == "rw":
                mv = MOVES[rng.integers(0, len(MOVES), B)]
                pos = np.clip(pos + mv, 0, NPOS - 1)
            elif strategy == "sweep":
                nxt = pos[:, 1] + 2 * direction
                turn = (nxt < 0) | (nxt > NPOS - 1)
                pos = pos.copy()
                pos[~turn, 1] = nxt[~turn]
                pos[turn, 0] = np.where(pos[turn, 0] + 2 > NPOS - 1, 0, pos[turn, 0] + 2)
                direction[turn] *= -1
            else:
                sc = window_score(class_mi(logb, P1))
                sc = sc + 1e-9 * rng.random(sc.shape)  # 동점 무작위
                if strategy == "ig_local":
                    cand = pos[:, None, :] + MOVES[None, :, :]
                    cand = np.clip(cand, 0, NPOS - 1)
                    ci = cand[..., 0] * NPOS + cand[..., 1]
                    best = np.take_along_axis(sc, ci, axis=1).argmax(axis=1)
                    pos = cand[np.arange(B), best]
                else:
                    j = sc.argmax(axis=1)
                    pos = POS[j]
        pix = window_pixels(pos)
        true = np.take_along_axis(flat, pix, axis=1)
        flip = rng.random(true.shape) < NOISE
        obs = np.where(flip, 1 - true, true)
        # 가설별 우도
        lp1 = logP1[:, :, pix]  # (10,81,B,4)
        lp0 = logP0[:, :, pix]
        o = obs[None, None, :, :]
        ll = np.where(o == 1, lp1, lp0).sum(axis=3)  # (10,81,B)
        logb += np.transpose(ll, (2, 0, 1))
        # 답: 오프셋을 정확히 주변화한 숫자 사후확률의 최댓값
        b = np.exp(logb - logb.max(axis=(1, 2), keepdims=True))
        pred = b.sum(axis=2).argmax(axis=1)
        acc[:, k] = pred == labels
    return acc


def welch_p(a, b):
    from scipy import stats
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def main():
    t0 = time.time()
    X, Y = load_digits()
    rng0 = np.random.default_rng(12345)
    perm = rng0.permutation(len(Y))
    train_pool, test_pool = perm[:1000], perm[1000:]
    per_seed = {s: {} for s in STRATEGIES}
    curves = {s: [] for s in STRATEGIES}
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        tr = rng.choice(train_pool, N_TRAIN, replace=False)
        templates = np.zeros((10, DIGIT, DIGIT))
        for c in range(10):
            xs = X[tr][Y[tr] == c]
            templates[c] = (xs.sum(0) + 1) / (len(xs) + 2)
        templates = np.clip(templates, 0.02, 0.98)
        P1 = make_P1(templates)
        te = rng.choice(test_pool, N_EPISODES, replace=True)
        off = OFFS[rng.integers(0, len(OFFS), N_EPISODES)]
        canv = np.zeros((N_EPISODES, CANVAS, CANVAS), np.uint8)
        for i in range(N_EPISODES):
            r, c = off[i]
            canv[i, r:r + DIGIT, c:c + DIGIT] = X[te[i]]
        start = POS[rng.integers(0, len(POS), N_EPISODES)]
        for s in STRATEGIES:
            acc = run_strategy(s, canv, Y[te], start, P1, np.random.default_rng(10_000 * (seed + 1) + STRATEGIES.index(s)))
            curve = acc.mean(axis=0)
            curves[s].append(curve)
            for K in (4, 8, 16, 32):
                per_seed[s].setdefault(f"final_K{K}", []).append(float(curve[K - 1]))
                per_seed[s].setdefault(f"avg_K{K}", []).append(float(curve[:K].mean()))
    elapsed = time.time() - t0
    res = {"config": {"seeds": SEEDS, "n_train_per_seed": N_TRAIN, "n_episodes_per_seed": N_EPISODES,
                      "k_max": K_MAX, "canvas": CANVAS, "digit": DIGIT, "window": WIN, "flip_noise": NOISE,
                      "max_move_px": MOVE, "n_moves": len(MOVES), "hypotheses": 10 * len(OFFS),
                      "train_test_pool_seed": 12345, "data": "sklearn digits.csv.gz (8x8, 1797), numpy로 읽음"},
           "elapsed_s": elapsed}
    summary = {}
    for s in STRATEGIES:
        c = np.array(curves[s])
        summary[s] = {"curve_mean": c.mean(0).round(4).tolist(), "curve_sd": c.std(0, ddof=1).round(4).tolist()}
        for key, v in per_seed[s].items():
            v = np.array(v)
            summary[s][key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "seeds": v.round(4).tolist()}
    res["summary"] = summary
    # 접촉 예산별 차이 (짝지은 시드)
    gaps = {}
    for a, b in [("ig_local", "rw"), ("sweep", "rw"), ("ig_free", "ig_local"), ("ig_local", "sweep")]:
        for K in (4, 8, 16, 32):
            for kind in ("final", "avg"):
                da = np.array(per_seed[a][f"{kind}_K{K}"]) - np.array(per_seed[b][f"{kind}_K{K}"])
                gaps[f"{a}-{b}:{kind}_K{K}"] = {"mean": float(da.mean()), "sd": float(da.std(ddof=1)),
                                                 "min": float(da.min()), "max": float(da.max())}
    res["paired_gaps"] = gaps
    # 시드 수별 순위 안정성 (20개 중 n개를 비복원 추출)
    rng = np.random.default_rng(7)
    stab = {}
    for a, b in [("ig_local", "rw"), ("sweep", "rw"), ("ig_free", "ig_local"), ("ig_local", "sweep")]:
        for kind in ("final_K16", "avg_K16", "final_K4"):
            va, vb = np.array(per_seed[a][kind]), np.array(per_seed[b][kind])
            full = np.sign(va.mean() - vb.mean())
            for n in (2, 3, 5, 10):
                same = sig = 0
                for _ in range(SUBSAMPLE_DRAWS):
                    ia = rng.choice(len(SEEDS), n, replace=False)
                    ib = rng.choice(len(SEEDS), n, replace=False)  # 독립 실행처럼 서로 다른 시드
                    same += np.sign(va[ia].mean() - vb[ib].mean()) == full
                    if n >= 2:
                        sig += welch_p(va[ia], vb[ib]) < 0.05
                stab[f"{a}-{b}:{kind}:n{n}"] = {"p_same_order": same / SUBSAMPLE_DRAWS, "p_welch_lt_0.05": sig / SUBSAMPLE_DRAWS}
    res["rank_stability"] = stab
    res["subsample_draws"] = SUBSAMPLE_DRAWS
    res["rng_seed_subsample"] = 7
    res["elapsed_total_s"] = time.time() - t0
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in STRATEGIES:
        print(s, {k: round(v["mean"], 3) for k, v in summary[s].items() if isinstance(v, dict) and "mean" in v})
    print("elapsed", round(res["elapsed_total_s"], 1), "s")


if __name__ == "__main__":
    main()
