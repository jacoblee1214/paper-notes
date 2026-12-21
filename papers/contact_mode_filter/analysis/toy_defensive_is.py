"""T1: 정리 1(방어 혼합의 한 단계 IW 증분)을 1차원 닫힌 식과 Monte Carlo로 확인한다.

설정 (우리가 정함, 논문에 없는 값):
  전이 법칙 P = 0.7 N(-1, 0.3^2) [접촉 없음 가지] + 0.3 N(1.5, 0.3^2) [접촉 가지]
  관측 우도 g(x) = N(y; x, r^2), r = 0.2. y = 1.4 (관측이 접촉 가지를 가리킴) 와 관측 없음(g = 1, 가림)
  제안 Q 세 가지:
    miss  = N(-1, 0.15^2)        접촉 가지를 지운 날카로운 제안 (지지 불일치)
    good  = N(1.45, 0.15^2)      관측에 맞춘 좋은 제안이지만 사후보다 좁음
    trunc = miss를 x < 0.25로 자른 것 (접촉 가지에 질량 0, P << Q가 깨짐)
  Q_λ = (1-λ) Q + λ P. 같은 λ로 뽑고 같은 혼합 밀도로 가중한다.
확인하는 것:
  (a) χ²(Π||Q_λ) ≤ ρ/λ - 1 (식 3)과 ESS/N → 1/(1+χ²) ≥ λ/ρ (식 4)
  (b) N = 64에서 Var(Ẑ)/Z² = χ²/N (식 53)과 상한 (ρ/λ - 1)/N (식 4)
  (c) 우리가 더한 하한 쪽 관계: q_λ ≥ (1-λ) q 이므로 1 + χ²(Π||Q_λ) ≤ (1 + χ²(Π||Q))/(1-λ)
  (d) λ = 0, trunc 제안에서 E[Ẑ] < Z (편향, 접촉 가지 질량만큼)와 "가지 소실"(x > 0.25 입자 가중치 0) 빈도
  (e) 예산 규칙 λ_min = ρ̄/(1+Nτ²) (τ = 0.5, 0.25)
실행: python3 analysis/toy_defensive_is.py  → analysis/toy_defensive_is_results.json (numpy, 약 5초)
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_defensive_is_results.json"
SEED = 20260512
N = 64
REPS = 20000
R_OBS = 0.2
P_COMP = [(0.7, -1.0, 0.3), (0.3, 1.5, 0.3)]
Q_SPECS = {"miss": (-1.0, 0.15, None), "good": (1.45, 0.15, None), "trunc": (-1.0, 0.15, 0.25)}
LAMBDAS = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
GRID = np.linspace(-6, 6, 240001)
DX = GRID[1] - GRID[0]


def npdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def p_dens(x):
    return sum(w * npdf(x, m, s) for w, m, s in P_COMP)


def q_dens(x, spec):
    m, s, cut = Q_SPECS[spec]
    d = npdf(x, m, s)
    if cut is not None:
        from math import erf, sqrt
        mass = 0.5 * (1 + erf((cut - m) / (s * sqrt(2))))
        d = np.where(x < cut, d / mass, 0.0)
    return d


def sample_p(rng, n):
    comp = rng.random(n) < P_COMP[0][0]
    return np.where(comp, rng.normal(P_COMP[0][1], P_COMP[0][2], n), rng.normal(P_COMP[1][1], P_COMP[1][2], n))


def sample_q(rng, n, spec):
    m, s, cut = Q_SPECS[spec]
    if cut is None:
        return rng.normal(m, s, n)
    out = rng.normal(m, s, n)
    bad = out >= cut
    while bad.any():
        out[bad] = rng.normal(m, s, bad.sum())
        bad = out >= cut
    return out


def g_fun(x, y):
    return np.ones_like(x) if y is None else npdf(x, y, R_OBS)


def exact(y, spec, lam):
    x = GRID
    p, q, g = p_dens(x), q_dens(x, spec), g_fun(x, y)
    Z = np.sum(g * p) * DX
    M2 = np.sum(g ** 2 * p) * DX
    rho = M2 / Z ** 2
    ql = (1 - lam) * q + lam * p
    pi = g * p / Z
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ql > 0, pi ** 2 / ql, np.where(pi > 0, np.inf, 0.0))
    chi2 = np.sum(ratio) * DX - 1
    # Π 질량 중 Q_λ의 지지 밖(ql = 0)에 있는 몫
    out_mass = float(np.sum(np.where(ql > 0, 0.0, pi)) * DX)
    # 하한 쪽 관계 (c): 1 + χ²(Π||Q_λ) ≤ (1 + χ²(Π||Q)) / (1-λ)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_q = np.sum(np.where(q > 0, pi ** 2 / q, np.where(pi > 0, np.inf, 0.0))) * DX - 1
    return {"Z": float(Z), "rho": float(rho), "chi2": float(chi2), "bound_chi2": float(rho / lam - 1) if lam > 0 else None,
            "ess_inf": float(1 / (1 + chi2)) if np.isfinite(chi2) else 0.0, "ess_lower": float(lam / rho),
            "chi2_Q": float(chi2_q), "upper_from_Q": float((1 + chi2_q) / (1 - lam) - 1) if lam < 1 and np.isfinite(chi2_q) else None,
            "pi_mass_outside_support": out_mass}


def mc(rng, y, spec, lam, Z):
    """N = 64 입자로 REPS번 반복. Ẑ/Z의 평균·분산·중앙값, 유한 표본 ESS/N, 접촉 가지 가중치 비율."""
    nP = rng.binomial(N, lam, size=REPS) if lam > 0 else np.zeros(REPS, int)
    xs = np.empty((REPS, N))
    for r in range(REPS):
        k = nP[r]
        xs[r, :k] = sample_p(rng, k)
        xs[r, k:] = sample_q(rng, N - k, spec)
    p, q, g = p_dens(xs), q_dens(xs, spec), g_fun(xs, y)
    ql = (1 - lam) * q + lam * p
    W = g * p / ql
    Zh = W.mean(axis=1) / Z
    ess = W.sum(1) ** 2 / np.maximum((W ** 2).sum(1), 1e-300) / N
    contact_w = (W * (xs > 0.25)).sum(1) / np.maximum(W.sum(1), 1e-300)
    return {"mean_Zhat_over_Z": float(Zh.mean()), "relvar_Zhat": float(Zh.var()), "median_Zhat_over_Z": float(np.median(Zh)),
            "frac_Zhat_below_0.1Z": float(np.mean(Zh < 0.1)), "mean_ess_over_N": float(ess.mean()),
            "branch_weight_mean": float(contact_w.mean()), "branch_lost_frac": float(np.mean(contact_w < 0.01))}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"meta": {"seed": SEED, "N": N, "reps": REPS, "r_obs": R_OBS, "P": P_COMP, "Q": {k: list(v) for k, v in Q_SPECS.items()},
                    "lambdas": LAMBDAS, "grid_points": len(GRID)}, "cases": []}
    for y in (1.4, None):
        for spec in Q_SPECS:
            for lam in LAMBDAS:
                ex = exact(y, spec, lam)
                row = {"y": y, "Q": spec, "lambda": lam, **ex}
                row["mc"] = mc(rng, y, spec, lam, ex["Z"])
                row["var_bound_over_N"] = (ex["rho"] / lam - 1) / N if lam > 0 else None
                row["var_exact_over_N"] = ex["chi2"] / N if np.isfinite(ex["chi2"]) else None
                res["cases"].append(row)
    # (e) 예산 규칙
    rules = []
    for y in (1.4, None):
        rho = exact(y, "miss", 0.5)["rho"]
        for tau in (0.5, 0.25, 0.1):
            lam_min = rho / (1 + N * tau ** 2)
            rules.append({"y": y, "rho": rho, "tau": tau, "lambda_min": lam_min, "certifiable": lam_min <= 1,
                          "best_bound_at_lambda1": (rho - 1) / N})
    res["budget_rule"] = rules
    # 확인 요약
    viol = [c for c in res["cases"] if c["bound_chi2"] is not None and c["chi2"] > c["bound_chi2"] * (1 + 1e-6) + 1e-9]
    ess_viol = [c for c in res["cases"] if c["lambda"] > 0 and c["ess_inf"] < c["ess_lower"] * (1 - 1e-6)]
    up_viol = [c for c in res["cases"] if c["upper_from_Q"] is not None and np.isfinite(c["chi2"]) and c["chi2"] > c["upper_from_Q"] * (1 + 1e-6) + 1e-9]
    mc_ratio = [c["mc"]["relvar_Zhat"] / c["var_exact_over_N"] for c in res["cases"]
                if c["var_exact_over_N"] and 1e-6 < c["var_exact_over_N"] < 1 and c["lambda"] >= 0.05]
    # 가지 소실 확률의 닫힌 식: 접촉 가지(x > 0.25)에 떨어지는 P 표본이 하나도 없을 확률 (1 - λ P(x > 0.25))^N
    p_branch = float(np.sum(p_dens(GRID) * (GRID > 0.25)) * DX)
    for c in res["cases"]:
        if c["Q"] in ("miss", "trunc"):
            c["branch_lost_pred"] = (1 - c["lambda"] * p_branch) ** N
    res["p_branch_mass_P"] = p_branch
    loss_err = [abs(c["mc"]["branch_lost_frac"] - c["branch_lost_pred"]) for c in res["cases"] if "branch_lost_pred" in c and c["lambda"] > 0]
    res["summary"] = {"chi2_bound_violations": len(viol), "ess_bound_violations": len(ess_viol), "upper_from_Q_violations": len(up_viol),
                      "mc_relvar_over_theory_range_lambda_ge_0.05": [float(min(mc_ratio)), float(max(mc_ratio))],
                      "branch_loss_pred_vs_mc_max_abs_diff": float(max(loss_err)),
                      "tight_cases_chi2_over_bound_ge_0.99": [(c["y"], c["Q"], c["lambda"]) for c in res["cases"]
                                                              if c["bound_chi2"] and np.isfinite(c["chi2"]) and c["bound_chi2"] > 0.01 and c["chi2"] / c["bound_chi2"] >= 0.99],
                      "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in res["cases"]:
        m = c["mc"]
        print(f"y={c['y']} Q={c['Q']:5s} λ={c['lambda']:<5} ρ={c['rho']:.2f} χ²={c['chi2']:.3g} 상한={c['bound_chi2']} "
              f"ESS∞={c['ess_inf']:.3f} λ/ρ={c['ess_lower']:.3f} | MC E[Ẑ/Z]={m['mean_Zhat_over_Z']:.3f} med={m['median_Zhat_over_Z']:.3f} "
              f"relvar={m['relvar_Zhat']:.3g} (이론 {c['var_exact_over_N']}) ESS={m['mean_ess_over_N']:.3f} 소실={m['branch_lost_frac']:.3f}")
    print(res["budget_rule"])
    print(res["summary"])


if __name__ == "__main__":
    main()
