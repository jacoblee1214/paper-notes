"""토이 T1: 1차원 밴딧에서 reciprocal adjoint matching(RAM) 고정점 반복이 목표 분포를 만드는지 본다.

논문 식 (14)의 손실을 그대로 쓴다. 상태가 없는 1차원 행동, 목표 pi*(a) ∝ exp(Q(a)/alpha) (alpha = 1)는 [-1, 1] 위의
두 봉우리 혼합 분포다 (Q = log 혼합 밀도; 봉우리 N(-0.45, 0.22), N(0.5, 0.18), 가중 0.6/0.4). 확산 정책은 X_0 = 0, 기하 노이즈 스케줄(sigma_min 0.01, sigma_max 2, 16 단계 Euler-Maruyama),
제어 u = sigma(t) * net(x, t) 이고 net은 마지막 층을 0에 가깝게 초기화한 작은 MLP다.

반복: (1) 현재 정책으로 X_1을 뽑는다 (2) 브리지 Pi^0_{t|1}에서 X_t를 뽑는다 (3) u를 목표 sigma(t) * d/dx [Q(f(X_1))/alpha]에 회귀한다
(1/sigma 가중, 공식 코드와 같음). 신뢰 영역은 쓰지 않는다 (목표가 고정이라 필요 없다).

비교 변형 (논문 §4.1, §5 절제와 대응하는 소거 실험, 같은 시드):
  erf       : 식 (14). f = erf(kx), k = (2 * int sigma^2)^(-1/2)
  tanh_corr : f = tanh, 식 (12)의 야코비안 보정을 모두 넣음
  tanh_nocorr: f = tanh, 보정 항을 빼고 식 (14) 꼴만 씀 (논문이 말하는 "단순화"를 잘못 가져온 경우)
  erf_clip  : erf + 공식 코드의 Q-score 클리핑 (배치 80 백분위수와 최대 노름 5 중 작은 값으로 노름을 줄임; 논문 본문에 없음)

지표: a = f(X_1) 표본(N = 20000)과 목표 밀도의 총변동거리(TV, 60 구간 히스토그램)와 KL(표본 || 목표)의 구간 근사.
실행: python3 analysis/toy_ram_1d.py   (torch CPU, 실행당 약 15초, 6회 합계 약 1분 30초)
결과: analysis/toy_ram_1d_results.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)

SIG_MIN, SIG_MAX = 0.01, 2.0
R = SIG_MAX / SIG_MIN
LOGR = math.log(R)
SIG_BAR2 = SIG_MAX ** 2 * (1 - R ** -2)          # int_0^1 sigma^2 dtau (닫힌 꼴)
STEPS = 16


def sigma_t(t):
    return SIG_MIN * R ** (1 - t) * math.sqrt(2 * LOGR)


def sbar2(t):
    return SIG_MAX ** 2 * (1 - R ** (-2 * t))


def target_logq(a):
    """Q(a)/alpha = log 혼합 밀도 (정규화 안 된 목표의 로그, alpha = 1)."""
    m1 = torch.exp(-0.5 * ((a + 0.45) / 0.22) ** 2) / 0.22
    m2 = torch.exp(-0.5 * ((a - 0.5) / 0.18) ** 2) / 0.18
    return torch.log(0.6 * m1 + 0.4 * m2 + 1e-12)


def target_density(grid):
    d = torch.exp(target_logq(grid))
    z = torch.trapz(d, grid)
    return d / z


class Net(torch.nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(1 + 8, hid), torch.nn.GELU(),
                                     torch.nn.Linear(hid, hid), torch.nn.GELU(),
                                     torch.nn.Linear(hid, 1))
        with torch.no_grad():
            self.f[-1].weight.mul_(1e-3)
            self.f[-1].bias.zero_()
        self.register_buffer("freq", torch.tensor([1., 2., 4., 8., 16., 32., 64., 100.]))

    def forward(self, x, t):
        tf = torch.sin(t * self.freq) * 1.0
        return self.f(torch.cat([x / 2.0, tf], -1))


def squash(kind, x):
    if kind.startswith("erf"):
        k = (2 * SIG_BAR2) ** -0.5
        return torch.erf(k * x)
    return torch.tanh(x)


def logdet(kind, x):
    if kind.startswith("erf"):
        k = (2 * SIG_BAR2) ** -0.5
        return math.log(2 * k / math.sqrt(math.pi)) - (k * x) ** 2
    return torch.log(1 - torch.tanh(x) ** 2 + 1e-12)


def sample_x1(net, n, gen):
    x = torch.zeros(n, 1)
    dt = 1.0 / STEPS
    with torch.no_grad():
        for i in range(STEPS):
            t = torch.full((n, 1), i * dt)
            s = sigma_t(t)
            u = s * net(x, t)
            x = x + s * u * dt + s * torch.randn(n, 1, generator=gen) * math.sqrt(dt)
    return x


def q_score(kind, x1, clip):
    x = x1.clone().requires_grad_(True)
    term = target_logq(squash(kind, x))
    if kind == "tanh_corr":
        # 식 (12): + log|det J| - log Pi^0_1  (Pi^0_1 = N(0, sbar2))
        term = term + logdet(kind, x) - (-0.5 * x ** 2 / SIG_BAR2)
    g = torch.autograd.grad(term.sum(), x)[0]
    if clip:
        norms = g.abs()
        thr = torch.minimum(torch.quantile(norms, 0.80), torch.tensor(5.0))
        g = g * torch.where(norms > thr, thr / (norms + 1e-6), torch.ones_like(norms))
    return g


def run(kind, clip=False, seed=0, outer=100, inner=40, n_buf=8192, bs=2048):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t0 = time.time()
    for it in range(outer):
        x1 = sample_x1(net, n_buf, gen)
        g = q_score(kind, x1, clip)
        for _ in range(inner):
            idx = torch.randint(0, n_buf, (bs,), generator=gen)
            x1b, gb = x1[idx], g[idx]
            t = torch.rand(bs, 1, generator=gen)
            s2 = sbar2(t)
            mu = s2 / SIG_BAR2 * x1b
            sd = torch.sqrt(s2 * (1 - s2 / SIG_BAR2))
            xt = mu + sd * torch.randn(bs, 1, generator=gen)
            s = sigma_t(t)
            ctrl = s * net(xt, t)
            target = s * gb
            loss = (0.5 * (ctrl - target) ** 2 / s).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
    x1 = sample_x1(net, 20000, gen)
    a = squash(kind, x1).squeeze(-1)
    edges = torch.linspace(-1, 1, 61)
    hist = torch.histc(a, bins=60, min=-1, max=1) / a.numel() / (2 / 60)
    grid = (edges[:-1] + edges[1:]) / 2
    tgt = target_density(torch.linspace(-1, 1, 6001))
    # 구간 평균 목표 밀도
    fine = torch.linspace(-1, 1, 6001)
    tgt_bins = torch.stack([tgt[(fine >= edges[i]) & (fine <= edges[i + 1])].mean() for i in range(60)])
    w = 2 / 60
    tv = 0.5 * torch.sum(torch.abs(hist - tgt_bins)) * w
    eps = 1e-6
    kl = torch.sum(hist * w * torch.log((hist + eps) / (tgt_bins + eps)))
    mass_hi = float((a > 0.2).float().mean())
    mass_lo = float((a < -0.2).float().mean())
    return dict(kind=kind, clip=clip, hist=[round(float(h), 4) for h in hist], target_bins=[round(float(h), 4) for h in tgt_bins],
                tv=float(tv), kl=float(kl), mass_a_gt_0p2=mass_hi, mass_a_lt_m0p2=mass_lo,
                seconds=round(time.time() - t0, 1))


def main():
    out = {}
    gen = torch.Generator().manual_seed(0)
    net0 = Net()
    a0 = squash("erf", sample_x1(net0, 20000, gen)).squeeze(-1)
    out["u0_uniform_check"] = dict(
        mean_a=float(a0.mean()), var_a=float(a0.var()), uniform_var=1 / 3,
        hist_max_over_min=float(torch.histc(a0, 20, -1, 1).max() / torch.histc(a0, 20, -1, 1).min()))
    # 참고: 목표의 두 봉우리 질량
    fine = torch.linspace(-1, 1, 6001)
    tgt = target_density(fine)
    out["target_mass"] = dict(a_gt_0p2=float(torch.trapz(tgt[fine > 0.2], fine[fine > 0.2])),
                              a_lt_m0p2=float(torch.trapz(tgt[fine < -0.2], fine[fine < -0.2])))
    # u = 0 정책의 TV (기준선: 균등분포 대 목표)
    unif = torch.full_like(fine, 0.5)
    out["tv_uniform_vs_target"] = float(0.5 * torch.trapz(torch.abs(unif - tgt), fine))
    runs = []
    for kind, clip, seed in [("erf", False, 0), ("erf", False, 1), ("tanh_corr", False, 0), ("tanh_nocorr", False, 0),
                             ("erf", True, 0), ("erf", True, 1)]:
        r = run(kind, clip, seed=seed)
        r["seed"] = seed
        print(r)
        runs.append(r)
    out["runs"] = runs
    out["settings"] = dict(outer=100, inner=40, n_buf=8192, bs=2048, steps=STEPS, seeds='erf와 erf_clip은 0,1, tanh 둘은 0', alpha=1.0,
                           sigma_min=SIG_MIN, sigma_max=SIG_MAX, sbar2=SIG_BAR2)
    (ROOT / "analysis" / "toy_ram_1d_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
