"""토이 T4: 튀는 공. 같은 공을 세 가지 접촉 모형으로 적분했을 때 FoBG가 언제 편향되는가 (torch float64 CPU, 1분 안팎).

공을 높이 h에서 놓고(초기 속도 0) 시간 T·dt = 1.0초 뒤의 높이 y_T(h)를 목적 함수 f(h)로 본다. 중력 g = 9.81, 반발 계수 e = 0.8.
  exact    : 연속 시간의 정확한 해(사건 시각을 닫힌 식으로 계산). h에 대해 연속.
  reflect  : 고정 간격 dt = 0.01 반 암시적 오일러 + "y < 0이면 y <- -e·y, v <- -e·v" 반사 규칙. 충돌 단계가 바뀌는 h에서 f가 뛴다.
  penalty  : 같은 적분기 + 침투량에 비례하는 스프링·감쇠 힘 F = δ(k - c·v), δ = max(-y, 0) (Hunt–Crossley 꼴, 힘이 상태에 연속).
             f는 연속이고 꺾임만 있다. k = 2000, c = 40.
논문 §3.1 그림 1의 서술("높이를 조금 바꾸면 충돌이 다음 단계로 밀려도 최종 상태는 연속")이 어느 적분 규칙에서 성립하는지,
그리고 FoBG(자동미분 기울기의 평균)의 편향이 이 연속성에 따라 어떻게 달라지는지 본다.
참값: ∇f_p(h) = ∫ f(h + ω) ω/σ² φ_σ(ω) dω 를 ±8σ 구간 400,001점 사다리꼴로 계산(불연속에도 성립하는 식).
추정량: ZoBG(반대 표본), FoBG(반대 표본, torch 자동미분), CFoBG, 반복 R = 4000번, N = 4, 16.
  CFoBG_c : 논문에 없는 변형. CFoBG의 제어 변량 (1 - u²)ĝ_{-k}에 계수 c를 곱한다(c = 1이면 CFoBG, c = 0이면 ZoBG).
            c는 따로 뽑은 예비 표본 2000번으로 분산이 가장 작아지게 정하고, 본 표본과 독립이라 어떤 c에서도 편향이 없다.
분산 분해 검사(03 §4의 식): Var(CFoBG) = [E β² + ((n+1)·Var(a) + τ)/(N-1)] / N, n = 1.
  a = 반대 표본 기울기 평균, z = 반대 표본 0차 항, μ = E a, β = z - ∇f_p + (1 - u²)μ, τ = (E[(a - μ)u²])².
  M = 200,000 쌍으로 각 항을 추정해 N = 4, 16의 예측 분산을 실제 반복 분산과 견준다.
시드: torch.Generator().manual_seed(20261218). 실행: python3 analysis/toy_bounce.py -> analysis/toy_bounce_results.json
"""
import json
import math
import time
from pathlib import Path

import torch

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
HERE = Path(__file__).resolve().parent
G, E, DT, STEPS = 9.81, 0.8, 0.01, 100
K_PEN, C_PEN = 2000.0, 40.0
SEED = 20261218


def sim_exact(h):
    t = torch.full_like(h, STEPS * DT)
    t1 = torch.sqrt(2 * h / G)
    y = h - 0.5 * G * t ** 2
    v = E * G * t1                       # 첫 충돌 직후 위로 향하는 속력
    tau = t - t1
    done = t < t1
    for _ in range(12):
        dur = 2 * v / G
        inside = (~done) & (tau < dur)
        y = torch.where(inside, v * tau - 0.5 * G * tau ** 2, y)
        done = done | inside
        tau = torch.where(done, tau, tau - dur)
        v = torch.where(done, v, E * v)
    return torch.where(done, y, torch.zeros_like(y))


def sim_reflect(h):
    y, v = h.clone(), torch.zeros_like(h)
    for _ in range(STEPS):
        v = v - G * DT
        y = y + v * DT
        hit = y < 0
        y = torch.where(hit, -E * y, y)
        v = torch.where(hit, -E * v, v)
    return y


def sim_penalty(h):
    y, v = h.clone(), torch.zeros_like(h)
    for _ in range(STEPS):
        d = torch.clamp(-y, min=0.0)
        a = -G + d * (K_PEN - C_PEN * v)
        v = v + a * DT
        y = y + v * DT
    return y


SIMS = {"exact": sim_exact, "reflect": sim_reflect, "penalty": sim_penalty}


def reflect_dt(dt):
    steps = int(round(1.0 / dt))

    def sim(h):
        y, v = h.clone(), torch.zeros_like(h)
        for _ in range(steps):
            v = v - G * dt
            y = y + v * dt
            hit = y < 0
            y = torch.where(hit, -E * y, y)
            v = torch.where(hit, -E * v, v)
        return y
    return sim


def value_and_grad(sim, h):
    h = h.detach().clone().requires_grad_(True)
    y = sim(h)
    (g,) = torch.autograd.grad(y.sum(), h)          # 표본끼리 독립이라 합의 기울기 = 표본별 기울기
    return y.detach(), g.detach()


def truth(sim, h0, sig, M=400001):
    w = torch.linspace(-8 * sig, 8 * sig, M)
    pdf = torch.exp(-0.5 * (w / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
    with torch.no_grad():
        f = torch.cat([sim(h0 + w[i:i + 100000]) for i in range(0, M, 100000)])
    dw = float(w[1] - w[0])
    zo = float(torch.trapezoid(f * w / sig ** 2 * pdf, dx=dw))
    _, g = value_and_grad(sim, h0 + w)
    fo = float(torch.trapezoid(g * pdf, dx=dw))      # FoBG의 기댓값 E[∇f(h+ω)] (참값과 다르면 FoBG가 편향)
    return zo, fo


def jumps(sim, lo=0.7, hi=1.3, n=300001):
    """격자 Δh에서 기울기로 설명되지 않는 값의 차이를 '뛰는 점'으로 센다."""
    h = torch.linspace(lo, hi, n)
    y, g = value_and_grad(sim, h)
    dy = y[1:] - y[:-1]
    dh = float(h[1] - h[0])
    resid = dy - 0.5 * (g[1:] + g[:-1]) * dh
    idx = torch.nonzero(resid.abs() > 1e-4).flatten()
    return {"grid_dh": dh, "n_jumps": int(len(idx)), "jump_locations": [round(float(h[i]), 5) for i in idx[:40]],
            "jump_sizes": [round(float(resid[i]), 5) for i in idx[:40]],
            "mean_abs_jump": float(resid[idx].abs().mean()) if len(idx) else 0.0,
            "piece_slope_median": float(g.median()), "f_range": [float(y.min()), float(y.max())]}


def curve(sim, lo=0.7, hi=1.3, n=1201):
    h = torch.linspace(lo, hi, n)
    y, g = value_and_grad(sim, h)
    return {"h": [round(float(v), 5) for v in h], "f": [float(v) for v in y], "df": [float(v) for v in g]}


def pieces(sim, h0, sig, N, R, gen):
    u = torch.randn(R, N, generator=gen)
    w = sig * u
    hp, hm = (h0 + w).reshape(-1), (h0 - w).reshape(-1)
    fp, gp = value_and_grad(sim, hp)
    fm, gm = value_and_grad(sim, hm)
    fp, gp, fm, gm = fp.view(R, N), gp.view(R, N), fm.view(R, N), gm.view(R, N)
    z = w * (fp - fm) / (2 * sig ** 2)                 # 식 (22)의 z
    a = (gp + gm) / 2                                  # 식 (22)의 a
    gl = (a.sum(1, keepdim=True) - a) / (N - 1)         # ĝ_{-k}
    d = (1 - u ** 2) * gl                              # 식 (24)의 (I - u u^T) ĝ_{-k}, 1차원
    return u, z, a, d


def estimate(sim, h0, sig, N, R, gen, c_star):
    u, z, a, d = pieces(sim, h0, sig, N, R, gen)
    return {"ZoBG": z.mean(1), "FoBG": a.mean(1), "CFoBG": (z + d).mean(1), "CFoBG_c": (z + c_star * d).mean(1)}


def pilot_c(sim, h0, sig, N, gen, R=2000):
    """CFoBG_c의 계수: 예비 표본에서 Var(mean(z + c d))를 최소로 하는 c (본 표본과 독립)."""
    _, z, _, d = pieces(sim, h0, sig, N, R, gen)
    zm, dm = z.mean(1), d.mean(1)
    return -float(((zm - zm.mean()) * (dm - dm.mean())).mean() / dm.var())


def decomposition(sim, h0, sig, tz, gen, M=200000):
    u = torch.randn(M, generator=gen)
    w = sig * u
    fp, gp = value_and_grad(sim, h0 + w)
    fm, gm = value_and_grad(sim, h0 - w)
    z = w * (fp - fm) / (2 * sig ** 2)
    a = (gp + gm) / 2
    mu = a.mean()
    beta = z - tz + (1 - u ** 2) * mu
    e = a - mu
    Eb2, var_a, tau = float((beta ** 2).mean()), float(a.var()), float((e * u ** 2).mean()) ** 2
    out = {"E_beta2": Eb2, "var_a": var_a, "tau": tau, "var_z": float(z.var())}
    for N in (4, 16):
        out[f"pred_var_CFoBG_N{N}"] = (Eb2 + (2 * var_a + tau) / (N - 1)) / N
        out[f"pred_var_ZoBG_N{N}"] = float(z.var()) / N
        out[f"pred_var_FoBG_N{N}"] = var_a / N
    return out


def main():
    t0 = time.time()
    gen = torch.Generator().manual_seed(SEED)
    res = {"setup": {"g": G, "e": E, "dt": DT, "steps": STEPS, "T_sec": STEPS * DT, "k": K_PEN, "c": C_PEN, "seed": SEED,
                     "R": 4000, "R_pilot_c": 2000, "M_decomposition": 200000, "N": [4, 16], "truth_quadrature_points": 400001,
                     "objective": "y_T(h), 1초 뒤 높이"},
           "jumps": {}, "curves": {}, "cases": []}
    for name, sim in SIMS.items():
        res["jumps"][name] = jumps(sim)
        res["curves"][name] = curve(sim)
    res["reflect_dt_scaling"] = {}
    for dt in (0.02, 0.01, 0.005, 0.0025):
        j = jumps(reflect_dt(dt))
        res["reflect_dt_scaling"][str(dt)] = {"n_jumps": j["n_jumps"], "mean_abs_jump": j["mean_abs_jump"],
                                              "jumps_per_unit_h": j["n_jumps"] / 0.6,
                                              "jump_density_x_mean": j["n_jumps"] / 0.6 * j["mean_abs_jump"]}
    for name, sim in SIMS.items():
        for h0 in (0.9, 1.0, 1.1):
            for sig in (0.1, 0.03, 0.01):
                tz, tf = truth(sim, h0, sig)
                dec = decomposition(sim, h0, sig, tz, gen)
                for N in (4, 16):
                    c_star = pilot_c(sim, h0, sig, N, gen)
                    est = estimate(sim, h0, sig, N, 4000, gen, c_star)
                    rec = {"model": name, "h": h0, "sigma": sig, "N": N, "truth": tz, "E_FoBG_quadrature": tf,
                           "FoBG_bias_quadrature": tf - tz, "c_star": c_star,
                           "pred_var": {k: dec[f"pred_var_{k}_N{N}"] for k in ("ZoBG", "FoBG", "CFoBG")}, "decomposition": dec}
                    for k, v in est.items():
                        m, sd = float(v.mean()), float(v.std())
                        rec[k] = {"mean": m, "bias": m - tz, "se": sd / math.sqrt(len(v)), "var": sd ** 2}
                    res["cases"].append(rec)
    res["runtime_sec"] = round(time.time() - t0, 1)
    (HERE / "toy_bounce_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("runtime", res["runtime_sec"])
    for k, v in res["jumps"].items():
        print(k, {kk: v[kk] for kk in ("n_jumps", "mean_abs_jump", "piece_slope_median", "f_range")}, v["jump_locations"][:6], v["jump_sizes"][:6])
    print("reflect dt scaling", res["reflect_dt_scaling"])
    for c in res["cases"]:
        print(f'{c["model"]:8s} h={c["h"]} σ={c["sigma"]:<5} N={c["N"]:2d} truth={c["truth"]:+.4f} E[Fo]-t={c["FoBG_bias_quadrature"]:+.4f} '
              f'| Zo {c["ZoBG"]["bias"]:+.4f}±{c["ZoBG"]["se"]:.4f} v={c["ZoBG"]["var"]:.3g}/{c["pred_var"]["ZoBG"]:.3g} '
              f'| Fo v={c["FoBG"]["var"]:.3g} '
              f'| CF {c["CFoBG"]["bias"]:+.4f}±{c["CFoBG"]["se"]:.4f} v={c["CFoBG"]["var"]:.3g}/{c["pred_var"]["CFoBG"]:.3g} '
              f'| c*={c["c_star"]:+.2f} v={c["CFoBG_c"]["var"]:.3g} b={c["CFoBG_c"]["bias"]:+.4f}±{c["CFoBG_c"]["se"]:.4f}')


if __name__ == "__main__":
    main()
