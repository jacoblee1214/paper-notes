"""토이: 브리지 식(식 2)의 범위와, 값 수준 증류 대 특징 수준 매칭의 근사 오차.

토이 1 (정확한 항등식): 무작위 표 형식 MDP(선형 구조 없음, 전부 임의)에 결정적 디코더 Phi(s, w)를 얹고,
  잠재 MDP의 Q 값(Q~)이 원래 MDP의 Q(s, Phi(s, w))와 정확히 같은지 확인한다.
  논문 명제 1·식 (2)는 가정 1(선형 MDP)을 쓰지만, 이 항등식 자체는 Phi가 결정적이기만 하면 성립함을 보인다.
토이 2 (근사): 같은 Phi 질의 M개로 잠재 값 함수 Q~(w) = Q(Phi(w))를 신경망으로 맞춘다.
  (가) 스칼라 값 Q 하나를 회귀(DSRL의 별도 노이즈 비평가에 해당하는 값 수준 증류)
  (나) d차원 특징 phi(Phi(w))를 회귀한 뒤 고정된 선형 머리 theta로 Q를 읽음(LARBRID의 특징 수준 매칭에 해당)
  두 경우 모두 정답 값을 잡음 없이 쓰므로 함수 근사 능력만 비교한다. 실제 RL 학습의 비교가 아니다.

실행: python3 analysis/toy_bridge.py   (numpy, torch; CPU 약 1분)
결과: analysis/toy_bridge_results.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).resolve().parent / "toy_bridge_results.json"


def toy1(seed=0):
    rng = np.random.default_rng(seed)
    S, A, W, H, gamma = 6, 4, 8, 5, 1.0
    P = rng.dirichlet(np.ones(S), size=(S, A))          # P[s, a, s'] 임의(선형 구조 없음)
    R = rng.uniform(0, 1, size=(S, A))
    Phi = rng.integers(0, A, size=(S, W))               # 결정적 디코더: 서로 다른 w가 같은 a로 가는 경우 포함
    mu = rng.dirichlet(np.ones(W), size=S)              # 잠재 정책 mu(w | s)
    pi = np.zeros((S, A))                               # 밀어낸 정책 pi(a | s) = sum_w mu(w|s) 1[Phi(s,w)=a]
    for s in range(S):
        for w in range(W):
            pi[s, Phi[s, w]] += mu[s, w]
    # 원래 MDP 후진 귀납
    V = np.zeros(S)
    Qs = []
    for _ in range(H):
        Q = R + gamma * P @ V
        V = (pi * Q).sum(1)
        Qs.append(Q)
    Qs = Qs[::-1]
    # 잠재 MDP 후진 귀납
    Vt = np.zeros(S)
    Qts = []
    for _ in range(H):
        Qt = np.zeros((S, W))
        for s in range(S):
            for w in range(W):
                a = Phi[s, w]
                Qt[s, w] = R[s, a] + gamma * P[s, a] @ Vt
        Vt = (mu * Qt).sum(1)
        Qts.append(Qt)
    Qts = Qts[::-1]
    max_err = 0.0
    alias_pairs = 0
    for h in range(H):
        for s in range(S):
            for w in range(W):
                max_err = max(max_err, abs(Qts[h][s, w] - Qs[h][s, Phi[s, w]]))
    for s in range(S):
        for w1 in range(W):
            for w2 in range(w1 + 1, W):
                if Phi[s, w1] == Phi[s, w2]:
                    alias_pairs += 1
                    assert abs(Qts[0][s, w1] - Qts[0][s, w2]) < 1e-12
    return {"S": S, "A": A, "W": W, "H": H, "max_abs_err_bridge": max_err, "aliased_noise_pairs_checked": alias_pairs}


class MLP(nn.Module):
    def __init__(self, i, o, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


def toy2(Ms=(100, 300, 1000, 3000), seeds=5, k=2, d=64, steps=1500):
    out = {}
    for M in Ms:
        errs = {"value": [], "feature": []}
        for sd in range(seeds):
            g = torch.Generator().manual_seed(1000 + sd)
            torch.manual_seed(2000 + sd)
            # 결정적 디코더 Phi: 무작위 2층 tanh 신경망(접힘이 있어 w -> a가 다대일에 가깝다)
            W1 = torch.randn(k, 32, generator=g) * 2.0
            b1 = torch.randn(32, generator=g)
            W2 = torch.randn(32, k, generator=g) / 5.0

            def Phi(w):
                return torch.tanh(torch.tanh(w @ W1 + b1) @ W2)

            # 행동 특징 phi(a) = 무작위 푸리에 특징(d차원), Q(a) = theta . phi(a) (선형 구조)
            Wf = torch.randn(k, d, generator=g) * 2.5
            bf = torch.rand(d, generator=g) * 6.28
            theta = torch.randn(d, generator=g)

            def phi(a):
                return torch.cos(a @ Wf + bf) * (2.0 / d) ** 0.5

            def Q(a):
                return phi(a) @ theta

            wtr = torch.randn(M, k, generator=g)
            wte = torch.randn(20000, k, generator=g)
            ytr_Q = Q(Phi(wtr)).unsqueeze(1)
            ytr_phi = phi(Phi(wtr))
            yte = Q(Phi(wte))
            scale = yte.std()
            for mode in ("value", "feature"):
                net = MLP(k, 1 if mode == "value" else d)
                opt = torch.optim.Adam(net.parameters(), 2e-3)
                for _ in range(steps):
                    opt.zero_grad()
                    if mode == "value":
                        loss = ((net(wtr) - ytr_Q) ** 2).mean()
                    else:
                        loss = ((net(wtr) - ytr_phi) ** 2).sum(1).mean()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    pred = net(wte).squeeze(1) if mode == "value" else net(wte) @ theta
                    rmse = ((pred - yte) ** 2).mean().sqrt() / scale
                errs[mode].append(float(rmse))
        out[str(M)] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "runs": v} for m, v in errs.items()}
    return out


if __name__ == "__main__":
    t0 = time.time()
    r1 = toy1()
    print("토이 1:", r1)
    r2 = toy2()
    for M, v in r2.items():
        print(f"M={M:>5}  값 수준 정규화 RMSE {v['value']['mean']:.3f}±{v['value']['std']:.3f}   특징 수준 {v['feature']['mean']:.3f}±{v['feature']['std']:.3f}")
    OUT.write_text(json.dumps({"toy1_identity": r1, "toy2_value_vs_feature": r2,
                               "note": "정답 값을 잡음 없이 쓴 함수 근사 비교. RL 학습 비교가 아님."}, indent=2, ensure_ascii=False))
    print("wrote", OUT, f"({time.time()-t0:.0f}s)")
