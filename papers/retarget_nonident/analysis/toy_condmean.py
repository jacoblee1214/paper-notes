"""토이 T5–T6: 동작 이름으로만 짝지은 제곱 오차 학습의 조건부 평균 퇴화 (명제 1.1을 작게 시험).

세계: 칸(cell, 원본 골격·목표 골격·동작 조합) C = 48개. 칸 c의 원본 클립은 x = mu_c + U_c u (u ~ N(0, I_3)),
p = 12차원. 참 목표는 T*(x) = W x + b_c (모든 칸이 같은 W를 씀, 목표 12차원). 칸마다 학습 원본 M개.

짝짓기 세 가지
  uniform : 학습 단계마다 같은 칸의 원본 M개 가운데 하나(자기 포함)의 참 목표를 고름 (명제 1.1의 가정)
  exclude : 자기를 뺀 M-1개 가운데 하나 (공식 저장소의 합성 사다리와 G1 '평균화 목적'의 구현)
  true    : 자기 참 목표 (대조군)

T5  닫힌 해: 선형 회귀(칸 one-hot + x, 기울기 공유)를 각 짝짓기의 기대 목표에 맞춤(무한 단계 SGD의 극한).
    베이즈 해 예측: uniform은 칸 평균(분산 비 0), exclude는 남은 것 평균 (M mean - T*(x_i))/(M-1)
    -> 기울기 -W/(M-1), 분산 비 1/(M-1)^2, 부호는 반대지만 거리는 비례라 SIF는 참 사상과 같음.
T6  작은 MLP(은닉 128, ReLU 2층)를 Adam 1,500단계(배치 64)로 학습, 단계마다 짝을 새로 뽑음.
    M = 2, 4, 8, 16, 32, 50, 시드 2개. 보류 원본(칸마다 8개)과 학습 원본에서 분산 비, SIF, 부호 코사인을 잰다.

SIF: 보류 원본 세 개씩 triple을 만들어 원본 거리와 출력 거리의 피어슨 상관(상수면 0)의 평균.
분산 비: 칸 안 출력 분산 / 칸 안 참 목표 분산(공식 conditional_mean_ladder.py의 variance_ratio와 같은 정의).
부호 코사인: 칸 평균을 뺀 출력과 칸 평균을 뺀 참 목표의 코사인 평균(+1 같은 방향, -1 반대).
실행: python3 analysis/toy_condmean.py   (torch CPU, 약 60초)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_condmean_results.json"
C, P, Q, R_INST = 48, 12, 12, 3
SEEDS = (0, 1)
MS = (2, 4, 8, 16, 32, 50)
STEPS, BATCH = 1500, 64
torch.set_num_threads(2)


def world(rng):
    mu = rng.standard_normal((C, P)) * 2.0
    U = rng.standard_normal((C, P, R_INST)) * 0.5
    W = rng.standard_normal((Q, P)) / np.sqrt(P)
    b = rng.standard_normal((C, Q))
    return mu, U, W, b


def sample(rng, mu, U, n):
    u = rng.standard_normal((C, n, R_INST))
    return mu[:, None, :] + np.einsum("cpr,cnr->cnp", U, u)  # (C, n, P)


def target(x, W, b):
    return np.einsum("qp,cnp->cnq", W, x) + b[:, None, :]


def sif_cells(x, y, rng, n_tri=6):
    """칸마다 원본 세 개씩 triple n_tri개, 원본 거리와 출력 거리의 피어슨 상관 평균."""
    vals = []
    n = x.shape[1]
    for c in range(x.shape[0]):
        for _ in range(n_tri):
            t = rng.choice(n, 3, replace=False)
            a, o = x[c, t], y[c, t]
            ds = np.array([np.linalg.norm(a[i] - a[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
            do = np.array([np.linalg.norm(o[i] - o[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
            vals.append(0.0 if ds.std() < 1e-10 or do.std() < 1e-10 else np.corrcoef(ds, do)[0, 1])
    return float(np.mean(vals))


def measures(x, pred, true, rng):
    pv = pred.var(axis=1).mean()
    tv = true.var(axis=1).mean()
    pc = pred - pred.mean(1, keepdims=True)
    tc = true - true.mean(1, keepdims=True)
    cos = np.sum(pc * tc, -1) / (np.linalg.norm(pc, axis=-1) * np.linalg.norm(tc, axis=-1) + 1e-12)
    if pv / tv < 1e-10:
        # 닫힌 해에서 칸 안 출력이 수치 오차 수준으로만 다르면 '상수 출력'으로 보고 SIF = 0(공식 규칙), 코사인은 정의하지 않는다.
        # 이 처리를 안 하면 1e-15 크기의 수치 찌꺼기에서도 SIF가 0.7대로 나온다(SIF는 크기에 무관하므로).
        return {"var_ratio": float(pv / tv), "sif": 0.0, "sign_cos": None, "numerically_constant": True,
                "sif_true_map": sif_cells(x, true, rng) if x.shape[1] >= 3 else None}
    return {"var_ratio": float(pv / tv), "sif": sif_cells(x, pred, rng) if x.shape[1] >= 3 else None,
            "sign_cos": float(cos.mean()), "sif_true_map": sif_cells(x, true, rng) if x.shape[1] >= 3 else None}


def expected_targets(y, pairing):
    M = y.shape[1]
    if pairing == "true":
        return y
    mean = y.mean(1, keepdims=True)
    if pairing == "uniform":
        return np.repeat(mean, M, 1)
    return (M * mean - y) / (M - 1)  # exclude-self: 남은 M-1개의 평균


def design(x):
    n = x.shape[1]
    onehot = np.repeat(np.eye(C)[:, None, :], n, 1)
    return np.concatenate([x, onehot], -1).reshape(C * n, -1)


def t5_closed_form(seed):
    rng = np.random.default_rng(seed)
    mu, U, W, b = world(rng)
    x_ho = sample(rng, mu, U, 8)
    y_ho = target(x_ho, W, b)
    out = {}
    for M in MS:
        x = sample(rng, mu, U, M)
        y = target(x, W, b)
        row = {}
        for pairing in ("uniform", "exclude", "true"):
            t = expected_targets(y, pairing).reshape(C * M, Q)
            X = design(x)
            beta = np.linalg.lstsq(X.T @ X + 1e-8 * np.eye(X.shape[1]), X.T @ t, rcond=None)[0]
            pred_ho = (design(x_ho) @ beta).reshape(C, 8, Q)
            pred_tr = (X @ beta).reshape(C, M, Q)
            slope = beta[:P].T  # Q x P
            row[pairing] = {"held_out": measures(x_ho, pred_ho, y_ho, rng),
                            "train": measures(x, pred_tr, y, rng) if M >= 3 else measures(x, pred_tr, y, rng),
                            "slope_over_W": float(np.sum(slope * W) / np.sum(W * W))}
        row["bayes_exclude_ratio"] = 1.0 / (M - 1) ** 2
        row["bayes_exclude_slope"] = -1.0 / (M - 1)
        out[str(M)] = row
    return out


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(C, 16)
        self.net = nn.Sequential(nn.Linear(P + 16, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, Q))

    def forward(self, x, c):
        return self.net(torch.cat([x, self.emb(c)], -1))


def t6_mlp(seed):
    rng = np.random.default_rng(100 + seed)
    mu, U, W, b = world(np.random.default_rng(seed))
    x_ho = sample(rng, mu, U, 8)
    y_ho = target(x_ho, W, b)
    res = {}
    for M in MS:
        x = sample(rng, mu, U, M)
        y = target(x, W, b)
        X = torch.tensor(x.reshape(C * M, P), dtype=torch.float32)
        Y = torch.tensor(y.reshape(C * M, Q), dtype=torch.float32)
        cell = torch.arange(C).repeat_interleave(M)
        row = {}
        for pairing in ("uniform", "exclude", "true"):
            torch.manual_seed(seed)
            model = MLP()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            prng = np.random.default_rng(1000 + seed)
            for _ in range(STEPS):
                idx = prng.choice(C * M, BATCH, replace=C * M < BATCH)
                within = idx % M
                if pairing == "true":
                    tgt = idx
                elif pairing == "uniform":
                    tgt = idx - within + prng.integers(0, M, len(idx))
                else:
                    tgt = idx - within + (within + prng.integers(1, M, len(idx))) % M
                loss = ((model(X[idx], cell[idx]) - Y[tgt]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                ph = model(torch.tensor(x_ho.reshape(-1, P), dtype=torch.float32),
                           torch.arange(C).repeat_interleave(8)).numpy().reshape(C, 8, Q)
                pt = model(X, cell).numpy().reshape(C, M, Q)
            mse_ho = float(np.mean((ph - y_ho) ** 2) / y_ho.var(axis=1).mean())
            row[pairing] = {"held_out": measures(x_ho, ph, y_ho, rng), "train": measures(x, pt, y, rng),
                            "mse_over_oracle_var_held_out": mse_ho}
        res[str(M)] = row
    return res


def main():
    t0 = time.time()
    t5 = {str(s): t5_closed_form(s) for s in SEEDS}
    t1 = time.time()
    t6 = {str(s): t6_mlp(s) for s in SEEDS}
    res = {"seeds": list(SEEDS), "cells": C, "dims": [P, Q, R_INST], "M_values": list(MS),
           "mlp": {"hidden": 128, "layers": 2, "steps": STEPS, "batch": BATCH, "lr": 1e-3, "optimizer": "Adam"},
           "T5_closed_form": t5, "T6_mlp": t6, "runtime_s": {"T5": t1 - t0, "T6": time.time() - t1}}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for M in MS:
        m = str(M)
        cf = t5["0"][m]
        print(f"T5 M={M:2d}", {p: (round(cf[p]['held_out']['var_ratio'], 4), cf[p]['held_out']['sign_cos'] and round(cf[p]['held_out']['sign_cos'], 2),
                                   cf[p]['held_out']['sif'] and round(cf[p]['held_out']['sif'], 3),
                                   round(cf[p]['slope_over_W'], 3)) for p in ("uniform", "exclude", "true")},
              "bayes_ex", round(cf["bayes_exclude_ratio"], 4))
    for M in MS:
        m = str(M)
        agg = {}
        for p in ("uniform", "exclude", "true"):
            ho = [t6[s][m][p]["held_out"] for s in t6]
            tr = [t6[s][m][p]["train"] for s in t6]
            agg[p] = (round(np.mean([h["var_ratio"] for h in ho]), 4), round(np.mean([h["sign_cos"] for h in ho]), 2),
                      round(np.mean([h["sif"] for h in ho]), 3),
                      round(np.mean([t["var_ratio"] for t in tr]), 4), round(np.mean([t["sign_cos"] for t in tr]), 2))
        print(f"T6 M={M:2d} (ho ratio, ho cos, ho sif, train ratio, train cos)", agg)
    print("runtime", {k: round(v, 1) for k, v in res["runtime_s"].items()})


if __name__ == "__main__":
    main()
