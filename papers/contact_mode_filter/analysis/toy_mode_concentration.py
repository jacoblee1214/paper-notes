"""T4: 정리 2(예측 모드의 지수 집중)의 식 (8)을 가우스 AR 모드 세 개로 확인한다.

설정 (우리가 정함): M = 3, 모드 s의 예측 법칙 O_{l+1} | O_l ~ N(a O_l + c_s, σ²), a = 0.9, σ = 0.1,
  c = (0, d, 2d). 참 모드 m = 0, 구간 길이 L, 사전 균등(B_s = 0).
  이때 R_{l,s} = log p_m / p_s 는 조건부 평균 Δ_s = (c_m - c_s)²/(2σ²), 분산 2Δ_s인 가우스라
  Γ_{L,s} = L Δ_s (결정적), V_s = 2 L Δ_s 로 정리 2의 가정을 정확히 만족한다.
확인: 식 (8)의 A♯/(1 + A♯)를 넘는 사후 오류 Π_L(S ≠ m)의 빈도가 δ 이하인지, 상한이 실제 사후 오류보다 얼마나 큰지,
      사후 오류 0.05 아래로 보장하는 데 필요한 L.
실행: python3 analysis/toy_mode_concentration.py → analysis/toy_mode_concentration_results.json (numpy, 수 초)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_mode_concentration_results.json"
SEED = 20260514
REPS = 20000
A_AR, SIG, M = 0.9, 0.1, 3
DELTA = 0.05
DS = [0.02, 0.05, 0.1]
LS = [1, 2, 5, 10, 20, 40, 80]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = []
    for d in DS:
        c = np.array([0.0, d, 2 * d])
        Dl = (c[0] - c[1:]) ** 2 / (2 * SIG ** 2)  # Δ_s, s = 1, 2
        for L in LS:
            O = np.zeros((REPS, L + 1))
            for l in range(L):
                O[:, l + 1] = A_AR * O[:, l] + c[0] + SIG * rng.standard_normal(REPS)
            pred = A_AR * O[:, :-1]
            ll = np.stack([(-0.5 * ((O[:, 1:] - pred - cs) / SIG) ** 2).sum(1) for cs in c], 1)
            post = np.exp(ll - logsumexp(ll, 1, keepdims=True))
            err = 1 - post[:, 0]
            Gam = L * Dl
            V = 2 * L * Dl
            u = np.sqrt(2 * V * np.log((M - 1) / DELTA))
            Ash = np.sum(np.exp(-Gam + u))
            bound = Ash / (1 + Ash)
            rows.append({"d": d, "L": L, "Delta": Dl.tolist(), "bound_eq8": float(bound), "viol_freq": float(np.mean(err > bound)),
                         "err_median": float(np.median(err)), "err_q95": float(np.quantile(err, 0.95)), "err_mean": float(err.mean()),
                         "bound_over_q95": float(bound / max(np.quantile(err, 0.95), 1e-300))})
    # 식 (9)형: 사후 오류 상한 0.05를 보장하는 최소 L (B = 0, 가장 가까운 모드 Δ로)
    need = {}
    for d in DS:
        Dmin = d ** 2 / (2 * SIG ** 2)
        for L in range(1, 5000):
            Ash = 2 * np.exp(-L * Dmin + np.sqrt(2 * 2 * L * Dmin * np.log((M - 1) / DELTA)))
            if Ash / (1 + Ash) < 0.05:
                need[str(d)] = {"L_needed_bound": L, "Delta_min": Dmin}
                break
    for r in rows:
        if str(r["d"]) in need and "L_needed_q95_on_grid" not in need[str(r["d"])] and r["err_q95"] < 0.05:
            need[str(r["d"])]["L_needed_q95_on_grid"] = r["L"]
    res = {"meta": {"seed": SEED, "reps": REPS, "a": A_AR, "sigma": SIG, "M": M, "delta": DELTA, "d": DS, "L": LS}, "rows": rows,
           "L_needed": need, "max_viol_freq": max(r["viol_freq"] for r in rows), "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(r["d"], r["L"], f"bound={r['bound_eq8']:.3g} viol={r['viol_freq']:.4f} q95={r['err_q95']:.3g} med={r['err_median']:.3g}")
    print(need, res["max_viol_freq"], res["seconds"])


if __name__ == "__main__":
    main()
