"""CPU toy 2: 손끝 궤적을 잔차 양자화(RQ)로 토큰화할 때 코드북 크기·단계 수·토큰 묶는 방식과 복원 오차.

METIS 부록 B와 공식 코드(motion_tokenizer.py)의 설정을 아주 작게 흉내 낸다.
- 궤적: 16프레임 x 30차원(손 2 x 손끝 5 x 좌표 3). 손마다 손끝 시너지 4개의 부드러운 시간 계수로 만든다.
- 토큰: 시간 창을 M개(기본 2, 코드의 microaction 8프레임 x 2)로 나누고, 손끝 하나(좌표 3 x 8프레임 = 24차원)를
  토큰 하나로 묶는다. 토큰 수 = M x 10 x L(RQ 단계 수). 코드의 기본값은 M=2, L=2, K=512, 토큰 40개.
- 양자화: 모든 토큰이 코드북 하나를 같이 쓰는 RQ(shared_codebook=True와 같음), 각 단계는 k-means(numpy).
  학습된 인코더 없이 원좌표를 바로 양자화하므로 '인코더가 섞어 줄 수 없는' 경우의 하한 비교다.
- 묶는 방식: (a) 실제 손끝별 묶음, (b) 공식 코드 vq_encode의 reshape(5,3,2) 해석을 따른 묶음.
  데이터 변환(transforms.py)은 30차원을 [왼손 15, 오른손 15](손, 손끝, 좌표 순)으로 이어 붙이는데,
  vq_encode는 같은 30차원을 (손끝, 좌표, 손) 순으로 읽는다. (b)에서는 토큰 하나에 서로 다른 손끝·손의 좌표가 섞인다.
- 지표: 시험 자료의 상대 MSE(= MSE / 자료 분산), 코드 사용률.
numpy만 사용, 한 프로세스.
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np  # noqa: E402

OUT = Path(__file__).with_name("toy_rq_tokens_results.json")
SEEDS = [0, 1, 2]
N_TR, N_TE, T = 1200, 400, 16
KMEANS_IT = 15


def make_data(rng, n):
    rest = rng.normal(scale=0.03, size=(2, 5, 3))
    basis = rng.normal(scale=0.02, size=(2, 4, 5, 3))  # 손별 시너지 4개
    t = np.linspace(0, 1, T)
    freqs = rng.uniform(0.3, 1.5, size=(n, 2, 4))
    phase = rng.uniform(0, 2 * np.pi, size=(n, 2, 4))
    amp = rng.normal(size=(n, 2, 4))
    coef = amp[..., None] * np.sin(2 * np.pi * freqs[..., None] * t + phase[..., None])  # (n,2,4,T)
    pos = rest[None, :, None] + np.einsum("nhkt,hkfc->nhtfc", coef, basis)  # (n,2,T,5,3)
    pos = pos + rng.normal(scale=0.0005, size=pos.shape)
    # 실제 저장 순서: 프레임마다 [왼손 손끝5 x xyz, 오른손 손끝5 x xyz] -> (n, T, 30), 인덱스 = h*15 + f*3 + c
    return pos.transpose(0, 2, 1, 3, 4).reshape(n, T, 30)


def groups(layout):
    """토큰(손끝 하나)에 들어갈 30차원 인덱스 3개씩, 10묶음."""
    if layout == "physical":
        return [[h * 15 + f * 3 + c for c in range(3)] for h in range(2) for f in range(5)]
    # 공식 코드: finger_action.reshape(B, T, 5, 3, 2) -> 인덱스 = f*6 + c*2 + h 로 해석
    return [[f * 6 + c * 2 + h for c in range(3)] for h in range(2) for f in range(5)]


def tokenize(Y, M, layout):
    n = len(Y)
    w = T // M
    toks = []
    for g in groups(layout):
        seg = Y[:, :, g]  # (n, T, 3)
        seg = seg.reshape(n, M, w, 3).transpose(0, 1, 3, 2).reshape(n, M, 3 * w)
        toks.append(seg)
    return np.stack(toks, axis=2)  # (n, M, 10, 3w)


def kmeans(X, K, rng):
    C = X[rng.choice(len(X), K, replace=len(X) < K)].copy()
    x2 = (X ** 2).sum(1)[:, None]
    for _ in range(KMEANS_IT):
        d = x2 - 2 * X @ C.T + (C ** 2).sum(1)[None]
        a = d.argmin(1)
        cnt = np.bincount(a, minlength=K)
        S = np.zeros_like(C)
        np.add.at(S, a, X)
        alive = cnt > 0
        C[alive] = S[alive] / cnt[alive, None]
        dead = np.where(~alive)[0]
        if len(dead):  # 죽은 코드는 오차가 큰 점으로 다시 놓는다(코드의 dead-code 재시작과 같은 취지)
            err = d[np.arange(len(X)), a]
            C[dead] = X[np.argsort(-err)[: len(dead)]]
    return C


def assign(X, C):
    d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
    return d.argmin(1)


def rq_fit_eval(Xtr, Xte, K, L, rng):
    rtr, rte = Xtr.copy(), Xte.copy()
    used = []
    for _ in range(L):
        C = kmeans(rtr, K, rng)
        atr, ate = assign(rtr, C), assign(rte, C)
        used.append(float(len(np.unique(ate)) / K))
        rtr = rtr - C[atr]
        rte = rte - C[ate]
    return rte, used


def run(seed, K, L, M, layout):
    rng = np.random.default_rng(seed)
    Y = make_data(rng, N_TR + N_TE)
    mu, sd = Y[:N_TR].mean((0, 1)), Y[:N_TR].std((0, 1)) + 1e-8
    Yn = (Y - mu) / sd  # 코드의 차원별 정규화 흉내(BOUNDS 대신 z-score)
    tok = tokenize(Yn, M, layout)
    d = tok.shape[-1]
    Xtr, Xte = tok[:N_TR].reshape(-1, d), tok[N_TR:].reshape(-1, d)
    res, used = rq_fit_eval(Xtr, Xte, K, L, rng)
    rel = float((res ** 2).mean() / (Xte ** 2).mean())
    return rel, used


t0 = time.time()
configs = []
for K in (16, 64, 256, 512):
    for L in (1, 2, 3):
        configs.append((K, L, 2, "physical"))
for M in (1, 4):
    configs.append((512, 2, M, "physical"))
for K in (64, 512):
    for L in (1, 2):
        configs.append((K, L, 2, "repo_reshape"))
rows = []
for K, L, M, lay in configs:
    vals, us = [], []
    for s in SEEDS:
        r, u = run(s, K, L, M, lay)
        vals.append(r)
        us.append(u)
    v = np.array(vals)
    rows.append({"K": K, "L": L, "M": M, "layout": lay, "tokens": M * 10 * L,
                 "rel_mse_mean": float(v.mean()), "rel_mse_sd": float(v.std(ddof=1)),
                 "code_usage_by_level": [round(float(np.mean([u[i] for u in us])), 3) for i in range(L)]})
    print(K, L, M, lay, M * 10 * L, round(float(v.mean()), 5), round(time.time() - t0, 1), flush=True)
res = {"meta": {"seeds": SEEDS, "n_train_traj": N_TR, "n_test_traj": N_TE, "frames": T, "kmeans_iters": KMEANS_IT,
                "runtime_s": round(time.time() - t0, 1),
                "paper_setting": "M=2 microaction, 10 fingertip token, L=2 RQ, K=512 shared -> 40 tokens"},
       "rows": rows}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("done", res["meta"]["runtime_s"])
