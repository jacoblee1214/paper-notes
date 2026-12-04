"""토이 K1: Horizon-Aware Schedule(HAS)의 핵심 가정을 작은 흐름 정책으로 검사한다 (torch CPU, 약 1분).

실행: python3 analysis/toy_has.py   -> analysis/toy_has_results.json
(torch가 있는 환경에서 실행한다. 새로 설치하지 않는다.)

무엇을 보는가 (논문 §3.2의 가정과 §3.3·부록 F.4의 주장을 합성 데이터에서 검사)
  1. 앞쪽 행동이 더 곧은 경로를 갖는가 (식 3의 곧음 S(A)를 행동 위치별로)
  2. HAS로 첫 행동을 1 단계에 뽑아도 정확한가 (상수 일정의 10 단계와 비교)
  3. 상수 일정을 1 단계로 줄이면 뒤쪽 행동의 다봉성이 무너지는가
  4. 혼합 확률 p = 0, 0.5, 1에서 뒤쪽 품질이 어떻게 변하는가 (표 13의 방향)
  5. 학습 시 ρ 분포 U(0,1) 대 Beta(1.5, 1)(공개 코드)가 앞쪽 행동 정확도에 주는 영향

데이터는 우리가 만든 합성 분포이고 "앞쪽 행동이 관측으로 거의 정해지고 뒤쪽은 다봉"이라는 전제를
직접 넣었다. 따라서 이것은 실제 VLA에서 그 전제가 성립한다는 증거가 아니라, 전제가 성립할 때
HAS 식(식 5, 6)과 혼합 학습이 의도대로 동작하는지 보는 메커니즘 검사다.

데이터: 관측 o in R^2, 청크 길이 H = 16, 행동 1차원.
  a_i = 0.5 sin(w.o + 0.3 i) + g_i * m + 0.02 z,   m in {-1,+1} 동확률(관측으로 알 수 없음)
  g_i = clip((i - 2) / 8, 0, 1)  (i < 3은 단봉, 뒤로 갈수록 두 모드 사이가 벌어짐)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4)
OUT = Path(__file__).with_name("toy_has_results.json")
H, N = 16, 10
ALPHA, U0 = 0.6, 0.9
W = torch.tensor([1.3, -0.7])
G = torch.clamp((torch.arange(H, dtype=torch.float32) - 2) / 8, 0, 1)


def make_data(n, gen):
    o = torch.randn(n, 2, generator=gen)
    m = (torch.randint(0, 2, (n, 1), generator=gen) * 2 - 1).float()
    base = 0.5 * torch.sin((o @ W)[:, None] + 0.3 * torch.arange(H)[None, :])
    a = base + G[None, :] * m + 0.02 * torch.randn(n, H, generator=gen)
    return o, a, base


def hit_times(alpha=ALPHA, u0=U0):
    i = torch.arange(H, dtype=torch.float32)
    return (1 - (i / (H - 1)) ** alpha) * u0


class VNet(nn.Module):
    def __init__(self, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 2 * H, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, H))

    def forward(self, o, x, tau):
        return self.net(torch.cat([o, x, tau], dim=-1))


def local_tau(rho, u):
    """식 6: tau_i = max(0, (rho - u_i)/(1 - u_i)). rho: (B,1) 또는 (B,), u: (H,)."""
    rho = rho.reshape(-1, 1)
    return torch.clamp((rho - u[None, :]) / (1 - u[None, :]), min=0.0, max=1.0)


def train(p_has, rho_dist="uniform", steps=4000, seed=0, batch=512):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = VNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    u = hit_times()
    for _ in range(steps):
        o, a, _ = make_data(batch, gen)
        eps = torch.randn(batch, H, generator=gen)
        if rho_dist == "uniform":
            rho = torch.rand(batch, 1, generator=gen)
        else:  # 공개 코드: Beta(1.5, 1) * 0.999 + 0.001
            rho = torch.distributions.Beta(1.5, 1.0).sample((batch, 1)) * 0.999 + 0.001
        tau_const = rho.expand(batch, H)
        tau_has = local_tau(rho, u)
        use_has = (torch.rand(batch, 1, generator=gen) < p_has)
        tau = torch.where(use_has, tau_has, tau_const)
        x = tau * eps + (1 - tau) * a
        v = net(o, x, tau)
        loss = ((v - (eps - a)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net


@torch.no_grad()
def sample(net, o, schedule, steps=N, seed=123):
    """schedule: 'const' 또는 'has'. 상수 일정 steps=1이면 전체 청크를 1 단계로 뽑는다."""
    gen = torch.Generator().manual_seed(seed)
    B = o.shape[0]
    x = torch.randn(B, H, generator=gen)
    u = hit_times()
    rhos = torch.linspace(1.0, 0.0, steps + 1)
    first_ready = None
    for j in range(steps):
        if schedule == "const":
            t0 = rhos[j].expand(B, H)
            t1 = rhos[j + 1].expand(B, H)
        else:
            t0 = local_tau(rhos[j].expand(B), u)
            t1 = local_tau(rhos[j + 1].expand(B), u)
        v = net(o, x, t0)
        x = x + (t1 - t0) * v
        if j == 0 and schedule == "has":
            first_ready = x[:, 0].clone()  # 1 단계 뒤 첫 행동 (tau_0 -> 0)
    return x, first_ready


def metrics(x, a_true_base, o):
    """위치 군별 지표. 가장 가까운 모드까지의 제곱거리와 모드 균형."""
    modes = torch.stack([a_true_base + G[None, :], a_true_base - G[None, :]], dim=0)  # (2,B,H)
    d = ((x[None] - modes) ** 2)
    nearest = d.min(dim=0).values  # (B,H)
    out = {}
    for name, sl in (("early(0-2)", slice(0, 3)), ("mid(3-8)", slice(3, 9)), ("late(9-15)", slice(9, 16))):
        out[f"nearest_mode_mse_{name}"] = float(nearest[:, sl].mean())
    # 뒤쪽의 모드 균형: 가장 가까운 모드가 +인 비율 (0.5가 이상적), 두 모드 사이 평균 위치에 있는 표본 비율
    last = slice(12, 16)
    pos = (d[0][:, last].mean(dim=1) < d[1][:, last].mean(dim=1)).float().mean()
    out["late_mode_plus_fraction"] = float(pos)
    # 뒤쪽 4개 위치에서 두 모드 어느 쪽에서도 0.5 이상 떨어진(제곱거리 평균 > 0.25) 표본 비율: 모드 평균화의 지표
    far_frac = (nearest[:, last].mean(dim=1) > 0.25).float().mean()
    out["late_far_from_both_modes_fraction"] = float(far_frac)
    return out


@torch.no_grad()
def straightness(net, o, a, steps=N, seed=5):
    """식 3: S_i = sum_steps E[(eps - a)_i - v_i]^2 * dtau (상수 일정, 첫 오일러 경로 위에서)."""
    gen = torch.Generator().manual_seed(seed)
    B = o.shape[0]
    eps = torch.randn(B, H, generator=gen)
    x = eps.clone()
    S = torch.zeros(H)
    # 경로는 모델이 만든 경로: 노이즈에서 시작해 학습된 속도로 적분. 끝점(최종 행동)을 먼저 구한다.
    x_path = [x.clone()]
    rhos = torch.linspace(1.0, 0.0, steps + 1)
    vs = []
    for j in range(steps):
        t = rhos[j].expand(B, H)
        v = net(o, x, t)
        vs.append(v)
        x = x + (rhos[j + 1] - rhos[j]) * v
    a0 = x
    for j in range(steps):
        S += (((eps - a0) - vs[j]) ** 2).mean(dim=0) * (1.0 / steps)
    return S


def main():
    t0 = time.time()
    seeds = [0, 1, 2]
    res = {"config": {"H": H, "N": N, "alpha": ALPHA, "u0": U0, "train_steps": 4000, "batch": 512, "seeds": seeds,
                      "data": "합성(관측 의존 사인 + 뒤로 갈수록 벌어지는 두 모드)"}}
    gen = torch.Generator().manual_seed(999)
    o, a, base = make_data(4000, gen)
    cases = [
        ("const_p0", "const", N, "상수 일정 10 단계 (기준)"),
        ("const_p0", "const", 1, "상수 일정 1 단계"),
        ("const_p0", "const", 2, "상수 일정 2 단계"),
        ("mixed_p0.5", "const", N, "혼합 학습 모델, 상수 일정 10 단계"),
        ("mixed_p0.5", "has", N, "혼합 학습 모델, HAS 10 단계 (FASTER)"),
        ("has_only_p1", "has", N, "HAS만 학습(p = 1), HAS 10 단계"),
        ("mixed_p0.5_beta", "has", N, "혼합 학습(rho ~ Beta(1.5,1)), HAS 10 단계"),
    ]
    per_seed = {i: [] for i in range(len(cases))}
    S_all = []
    for sd in seeds:
        nets = {
            "const_p0": train(0.0, seed=sd),
            "mixed_p0.5": train(0.5, seed=sd),
            "has_only_p1": train(1.0, seed=sd),
            "mixed_p0.5_beta": train(0.5, rho_dist="beta", seed=sd),
        }
        S_all.append(straightness(nets["const_p0"], o, a).numpy())
        for ci, (name, sch, steps, desc) in enumerate(cases):
            x, first = sample(nets[name], o, sch, steps)
            m = metrics(x, base, o)
            m["first_action_abs_err_final"] = float((x[:, 0] - base[:, 0]).abs().mean())
            if first is not None:
                m["first_action_abs_err_after_1_step"] = float((first - base[:, 0]).abs().mean())
            per_seed[ci].append(m)
    S = np.mean(S_all, axis=0)
    res["straightness_const_model(mean_of_seeds)"] = [round(float(x), 4) for x in S]
    res["straightness_mean_by_group"] = {
        "early(0-2)": round(float(S[:3].mean()), 4), "mid(3-8)": round(float(S[3:9].mean()), 4),
        "late(9-15)": round(float(S[9:].mean()), 4)}
    res["samples"] = []
    for ci, (name, sch, steps, desc) in enumerate(cases):
        row = {"model": name, "schedule": sch, "steps": steps, "desc": desc}
        keys = per_seed[ci][0].keys()
        for k in keys:
            vals = np.array([m[k] for m in per_seed[ci]])
            row[k] = [round(float(vals.mean()), 5), round(float(vals.std(ddof=1)), 5)]
        res["samples"].append(row)
    res["note"] = "각 지표는 [시드 3개 평균, 표준편차]. 시험 표본 4000개."
    res["first_action_noise_floor_abs"] = round(float((0.02 * torch.randn(100000)).abs().mean()), 5)
    res["total_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, "in", res["total_seconds"], "s")


if __name__ == "__main__":
    main()
