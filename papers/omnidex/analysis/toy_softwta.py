"""Soft Winner-Takes-All(식 1)를 작게 시험하는 CPU toy. 2차원 4봉 분포(원 위 네 점, 무게 0.4/0.3/0.2/0.1)를 "한 장면의 파지 모드"로 본다.

T1 (직접 회귀) : 조건 없이 가설 M개를 바로 학습한다. 손실은
                 MSE(가설마다 모든 표본에 MSE → 평균으로 모임), hard WTA(가장 가까운 가설만), Soft WTA(-τ log Σ exp(-d/τ)).
                 모드를 덮은 수, 모드 위(반지름 0.15 안)에 있는 가설 비율, 한 번도 이기지 못한 가설 수를 잰다.
T2 (확산, 식 1 그대로) : ε 예측 MLP를 학습한다. 기본 손실은 표준 DDPM(표본 하나). Soft WTA는 논문 4.3절대로
                 같은 조건의 표본 M개에 같은 잡음 ε를 넣고 L = -τ log Σ_i exp(-||ε - ε̂_i||² / τ)로 학습한다.
                 표본 4,000개를 DDPM 조상 표집(100단계)으로 뽑아 모드 무게의 TV 거리, 모드 밖(0.2보다 먼) 비율을 잰다.
                 τ → ∞이면 Soft WTA의 기울기는 표준 손실과 같아진다(상수 -τ log M만 남음).

실행: python3 analysis/toy_softwta.py t1          (약 30초)
      python3 analysis/toy_softwta.py t2 <그룹>    (그룹 A: 표준·M=4, 그룹 B: M=16, 그룹 C: M=64 τ=0.1, 그룹 D: M=64 τ=1. 각 2분 이하)
      (torch가 있는 Python으로 실행)
결과: analysis/toy_softwta_results.json (그룹별로 합쳐 씀). torch, CPU 4스레드, 프로세스 하나.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_softwta_results.json"
ANG = np.deg2rad([0, 90, 180, 270])
MODES = np.stack([np.cos(ANG), np.sin(ANG)], 1)
W = np.array([0.4, 0.3, 0.2, 0.1])
SIG = 0.05
SEEDS = [0, 1, 2]


def sample(n, rng):
    k = rng.choice(4, size=n, p=W)
    return MODES[k] + SIG * rng.standard_normal((n, 2)), k


def soft_min(d, tau):
    # d: (..., M) 제곱 거리. -τ log Σ exp(-d/τ)
    return -tau * torch.logsumexp(-d / tau, dim=-1)


# ------------------------------------------------------------------ T1
def t1_run(loss, M, tau, seed, steps=1500, batch=512):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    h = torch.nn.Parameter(0.3 * torch.randn(M, 2))
    opt = torch.optim.Adam([h], lr=0.02)
    wins = torch.zeros(M)
    for _ in range(steps):
        y = torch.tensor(sample(batch, rng)[0], dtype=torch.float32)
        d = ((y[:, None, :] - h[None]) ** 2).sum(-1)  # (B, M)
        if loss == "mse":
            L = d.mean()
        elif loss == "wta":
            L = d.min(1).values.mean()
        else:
            L = soft_min(d, tau).mean()
        opt.zero_grad()
        L.backward()
        opt.step()
        wins += torch.bincount(d.argmin(1), minlength=M).float()
    hh = h.detach().numpy()
    dist = np.linalg.norm(hh[:, None] - MODES[None], axis=-1)  # (M, 4)
    on = dist.min(1) < 0.15
    covered = int((dist.min(0) < 0.15).sum())
    return dict(covered_modes=covered, on_mode_frac=float(on.mean()), dead=int((wins == 0).sum()),
                mean_dist_to_nearest_mode=float(dist.min(1).mean()))


def t1():
    res = {}
    configs = [("mse", None)] + [("wta", None)] + [("soft", t) for t in (0.001, 0.01, 0.1, 1.0, 10.0)]
    for M in (1, 4, 16, 64):
        for loss, tau in configs:
            key = f"M{M}_{loss}" + (f"_tau{tau:g}" if tau else "")
            runs = [t1_run(loss, M, tau, s) for s in SEEDS]
            res[key] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]} | {"per_seed": runs}
    return res


# ------------------------------------------------------------------ T2
T_STEPS = 100
BETAS = torch.linspace(1e-4, 0.05, T_STEPS)
ALPHA_BAR = torch.cumprod(1 - BETAS, 0)


class Eps(torch.nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2 + 16, h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                       torch.nn.Linear(h, h), torch.nn.SiLU(), torch.nn.Linear(h, 2))

    def forward(self, x, t):
        f = torch.arange(8, dtype=torch.float32)
        ang = t[:, None].float() / T_STEPS * (2.0 ** f)[None] * math.pi
        return self.net(torch.cat([x, torch.sin(ang), torch.cos(ang)], 1))


def t2_run(M, tau, seed, steps=2500, batch=256):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Eps()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(steps):
        t = torch.randint(0, T_STEPS, (batch,))
        ab = ALPHA_BAR[t][:, None]
        eps = torch.randn(batch, 2)
        if M is None:
            x0 = torch.tensor(sample(batch, rng)[0], dtype=torch.float32)
            L = ((net(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, t) - eps) ** 2).sum(1).mean()
        else:
            x0 = torch.tensor(sample(batch * M, rng)[0], dtype=torch.float32).view(batch, M, 2)
            xt = ab.sqrt()[:, None] * x0 + (1 - ab).sqrt()[:, None] * eps[:, None]  # 같은 ε를 M개 모두에
            pred = net(xt.view(-1, 2), t.repeat_interleave(M)).view(batch, M, 2)
            d = ((pred - eps[:, None]) ** 2).sum(-1)
            L = soft_min(d, tau).mean()
        opt.zero_grad()
        L.backward()
        opt.step()
    # DDPM 조상 표집
    g = torch.Generator().manual_seed(1000 + seed)
    x = torch.randn(4000, 2, generator=g)
    with torch.no_grad():
        for i in reversed(range(T_STEPS)):
            t = torch.full((4000,), i)
            e = net(x, t)
            a, ab, b = 1 - BETAS[i], ALPHA_BAR[i], BETAS[i]
            x = (x - b / (1 - ab).sqrt() * e) / a.sqrt()
            if i > 0:
                x = x + b.sqrt() * torch.randn(4000, 2, generator=g)
    xs = x.numpy()
    dist = np.linalg.norm(xs[:, None] - MODES[None], axis=-1)
    near = dist.argmin(1)
    off = dist.min(1) > 0.2
    w_hat = np.bincount(near[~off], minlength=4) / max(1, (~off).sum())
    return dict(off_mode_frac=float(off.mean()), mode_weights=w_hat.round(4).tolist(), tv_to_true=float(0.5 * np.abs(w_hat - W).sum()),
                covered_modes=int(sum((near[~off] == k).sum() >= 40 for k in range(4))),
                mean_dist_to_nearest_mode=float(dist.min(1).mean()))


GROUPS = {"A": [(None, None), (4, 0.01), (4, 0.1), (4, 1.0), (4, 10.0)], "B": [(16, 0.01), (16, 0.1), (16, 1.0)],
          "C": [(64, 0.1)], "D": [(64, 1.0)]}


def t2(group):
    res = {}
    for M, tau in GROUPS[group]:
        key = "standard" if M is None else f"softwta_M{M}_tau{tau:g}"
        t0 = time.time()
        runs = [t2_run(M, tau, s) for s in SEEDS]
        res[key] = dict(off_mode_frac=float(np.mean([r["off_mode_frac"] for r in runs])),
                        tv_to_true=float(np.mean([r["tv_to_true"] for r in runs])),
                        tv_sd=float(np.std([r["tv_to_true"] for r in runs])),
                        mode_weights_mean=np.mean([r["mode_weights"] for r in runs], 0).round(4).tolist(),
                        per_seed=runs, seconds=round(time.time() - t0, 1))
        print(key, res[key]["off_mode_frac"], res[key]["tv_to_true"], res[key]["mode_weights_mean"], res[key]["seconds"], flush=True)
    return res


def main():
    part = sys.argv[1]
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    old.setdefault("setup", dict(modes_deg=[0, 90, 180, 270], weights=W.tolist(), sigma=SIG, seeds=SEEDS, torch=torch.__version__, threads=4,
                                 t1=dict(steps=1500, batch=512, lr=0.02, on_mode_radius=0.15),
                                 t2=dict(steps=2500, batch=256, lr=2e-3, T=T_STEPS, beta=[1e-4, 0.05], mlp="3x128 SiLU", samples=4000,
                                         off_mode_radius=0.2)))
    t0 = time.time()
    if part == "t1":
        old["T1_regression"] = t1()
    else:
        old.setdefault("T2_diffusion", {}).update(t2(sys.argv[2]))
    old.setdefault("seconds", {})[part + ("" if part == "t1" else sys.argv[2])] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", part, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
