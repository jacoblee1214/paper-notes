"""토이 T1–T3: 계단이 있는 1차원·n차원 함수에서 ZoBG, FoBG, CFoBG, 불연속 보정 FoBG의 편향과 분산 (numpy만, 수십 초).

함수 (가우스 평활, p = N(0, σ² I))
  1차원:  f(x) = A sin(2x) + J·1{x > 0}     (A = 1, J = 1; A = 0이면 순수 계단)
          f_p'(x) = 2A cos(2x) exp(-2σ²) + J φ(x/σ)/σ    (닫힌 식, 참값)
  n차원:  f(x) = Σ_i sin(x_i) + J·1{x_1 > 0}
          ∇f_p(x)_i = cos(x_i) exp(-σ²/2) + J φ(x_1/σ)/σ · [i = 1]
추정량 (N = 반대(antithetic) 표본 쌍 수, 논문 식 번호)
  ZoBG_cv   식 (4)  (1/N) Σ ω (f(x+ω) - f(x)) / σ²                 함수값 N+1번
  ZoBG_anti 식 (5)  (1/N) Σ ω (f(x+ω) - f(x-ω)) / (2σ²)            함수값 2N번
  FoBG_anti 식 (7)  (1/N) Σ (∇f(x+ω) + ∇f(x-ω)) / 2                기울기 2N번 (자동미분과 같은 값: 계단의 기울기는 0)
  CFoBG     식 (12)-(14), 한 개 뺀(leave-one-out) 평균               함수값·기울기 2N번
  KnownJump 식 (11)   FoBG_anti + Σ_i J_i p(z_i - x) n_i            (1차원에서 불연속 '면'은 점 하나라 보정 항이 결정적)
검사
  T1 편향: 반복 R번의 평균 - 참값, 표준오차와 함께. FoBG는 J φ(x/σ)/σ만큼 모자라야 한다.
  T2 분산 상수: 명제 3 (불연속 위) N σ² Var → κ_n J², κ_n = n/4 - 1/(2π)
                명제 2 (떨어진 곳) Var(ZoBG_anti) ≈ (n+1)‖∇f‖²/N, Var(CFoBG) = O(σ⁴/N)
                1차원 선행 상수(03 문서 §4에서 유도): Var(CFoBG) ≈ σ⁴ f'''² (7/6 + 2/(N-1)) / N, Var(FoBG_anti) ≈ σ⁴ f'''²/(2N)
  T3 N 의존성: CFoBG/FoBG 분산비 = 7/3 + 4/(N-1) (1차원 선행 차수), 그림 9의 a + b/(N-1) 모양과 비교
시드: numpy default_rng(20261218 + k). 반복 수 R과 표본 수 N은 결과 JSON에 남긴다.
실행: python3 analysis/toy_step.py   -> analysis/toy_step_results.json
"""
import json
import os
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")          # 같은 맥의 다른 작업과 CPU를 나눠 쓴다

import numpy as np
from math import erf, exp, pi, sqrt

HERE = Path(__file__).resolve().parent
SEED = 20261218
KAPPA = lambda n: n / 4 - 1 / (2 * pi)


def phi(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


# ------------------------------------------------------------------ 1차원
def f1(x, A, J):
    return A * np.sin(2 * x) + J * (x > 0)


def df1(x, A, J):
    return 2 * A * np.cos(2 * x)                   # 계단 부분의 고전 기울기는 0 (거의 모든 곳)


def true1(x, sig, A, J):
    return 2 * A * np.cos(2 * x) * np.exp(-2 * sig ** 2) + J * phi(x / sig) / sig


def estimators_1d(x, sig, N, R, A, J, rng):
    """R번 반복한 추정값 배열들 (각 길이 R)."""
    w = sig * rng.standard_normal((R, N))
    fp, fm, f0 = f1(x + w, A, J), f1(x - w, A, J), f1(np.array(x), A, J)
    gp, gm = df1(x + w, A, J), df1(x - w, A, J)
    zo_cv = np.mean(w * (fp - f0) / sig ** 2, axis=1)
    z = w * (fp - fm) / (2 * sig ** 2)            # 식 (22)의 z(ω)
    zo_anti = z.mean(axis=1)
    a = (gp + gm) / 2                              # 식 (22)의 a(ω)
    fo = a.mean(axis=1)
    g_loo = (a.sum(axis=1, keepdims=True) - a) / (N - 1)     # 한 개 뺀 평균 ĝ_{-k}
    g_jump = np.mean(w * (fp - fm - 2 * w * g_loo) / (2 * sig ** 2), axis=1)
    cf = fo + g_jump                               # 식 (14)
    known = fo + J * phi((0 - x) / sig) / sig      # 식 (11): 점 z = 0에서 p(z - x)·J (단위 법선 +1)
    return {"ZoBG_cv": zo_cv, "ZoBG_anti": zo_anti, "FoBG_anti": fo, "CFoBG": cf, "KnownJump": known}


def stats(est, truth):
    out = {}
    for k, v in est.items():
        m, sd = float(v.mean()), float(v.std(ddof=1))
        out[k] = {"mean": m, "bias": m - truth, "bias_se": sd / sqrt(len(v)), "var": sd ** 2}
    return out


def t1_t2_1d(R=20000):
    rng = np.random.default_rng(SEED)
    res = {"R": R, "cases": []}
    for A, J, label in ((1.0, 1.0, "sin(2x)+H(x)"), (0.0, 1.0, "H(x)")):
        for sig in (0.3, 0.1, 0.03, 0.01):
            for xs in (0.0, 0.5, 1.0, 2.0, 3.0):
                x = xs * sig
                for N in (4, 16):
                    est = estimators_1d(x, sig, N, R, A, J, rng)
                    tr = float(true1(x, sig, A, J))
                    st = stats(est, tr)
                    res["cases"].append({"f": label, "sigma": sig, "x_over_sigma": xs, "x": x, "N": N, "truth": tr, "stats": st,
                                         "N_sig2_var_ZoBG_anti": N * sig ** 2 * st["ZoBG_anti"]["var"],
                                         "N_sig2_var_CFoBG": N * sig ** 2 * st["CFoBG"]["var"],
                                         "CFoBG_equals_ZoBG_anti": bool(np.allclose(est["CFoBG"], est["ZoBG_anti"], rtol=0, atol=1e-12))})
    # 떨어진 곳 (x = 1): ZoBG 상수 2 f'^2/N, CFoBG 상수 σ⁴ f'''² (7/6 + 2/(N-1))/N
    far = []
    x = 1.0
    fpr, fppp = 2 * np.cos(2 * x), -8 * np.cos(2 * x)
    for sig in (0.1, 0.05, 0.02):
        for N in (2, 4, 8, 16, 32):
            est = estimators_1d(x, sig, N, R, 1.0, 0.0, rng)        # 계단은 x = 0에 있어 x = 1에서 실질적으로 보이지 않게 J = 0
            st = stats(est, float(true1(x, sig, 1.0, 0.0)))
            far.append({"sigma": sig, "N": N,
                        "var_ZoBG_anti": st["ZoBG_anti"]["var"], "pred_ZoBG_anti": 2 * fpr ** 2 / N,
                        "var_ZoBG_cv": st["ZoBG_cv"]["var"],
                        "var_FoBG_anti": st["FoBG_anti"]["var"], "pred_FoBG_anti": sig ** 4 * fppp ** 2 / (2 * N),
                        "var_CFoBG": st["CFoBG"]["var"], "pred_CFoBG": sig ** 4 * fppp ** 2 * (7 / 6 + 2 / (N - 1)) / N,
                        "ratio_CFoBG_over_FoBG": st["CFoBG"]["var"] / st["FoBG_anti"]["var"],
                        "pred_ratio": 7 / 3 + 4 / (N - 1),
                        "bias_CFoBG": st["CFoBG"]["bias"], "bias_se_CFoBG": st["CFoBG"]["bias_se"]})
    res["far_x1"] = far
    res["far_note"] = "x = 1에서 f = sin(2x) (계단 J = 0). f'(1) = 2cos 2, f'''(1) = -8cos 2"
    return res


# ------------------------------------------------------------------ n차원
def t2_nd(R=20000):
    rng = np.random.default_rng(SEED + 1)
    out = []
    J = 1.0
    for n in (1, 2, 3, 5):
        for where in ("on_surface", "away"):
            for sig in (0.1, 0.02):
                N = 8
                x = np.zeros(n) if where == "on_surface" else np.full(n, 1.0)
                if where == "on_surface":
                    x[1:] = 0.7
                u = rng.standard_normal((R, N, n))
                w = sig * u
                f = lambda y: np.sin(y).sum(-1) + J * (y[..., 0] > 0)
                g = lambda y: np.cos(y)
                fp, fm = f(x + w), f(x - w)
                z = w * ((fp - fm) / (2 * sig ** 2))[..., None]
                zo = z.mean(1)
                a = (g(x + w) + g(x - w)) / 2
                fo = a.mean(1)
                gl = (a.sum(1, keepdims=True) - a) / (N - 1)
                jump = np.mean(w * ((fp - fm - 2 * np.einsum("rnd,rnd->rn", w, gl)) / (2 * sig ** 2))[..., None], axis=1)
                cf = fo + jump
                truth = np.cos(x) * np.exp(-sig ** 2 / 2)
                truth[0] += J * phi(x[0] / sig) / sig
                tvar = lambda e: float(np.sum(e.var(0, ddof=1)))         # 공분산의 대각합 = E‖e - Ee‖²
                rec = {"n": n, "where": where, "sigma": sig, "N": N, "R": R,
                       "bias_norm_ZoBG": float(np.linalg.norm(zo.mean(0) - truth)), "bias_norm_FoBG": float(np.linalg.norm(fo.mean(0) - truth)),
                       "bias_norm_CFoBG": float(np.linalg.norm(cf.mean(0) - truth)),
                       "se_norm_CFoBG": float(np.sqrt(tvar(cf) / R)),
                       "var_ZoBG_anti": tvar(zo), "var_FoBG_anti": tvar(fo), "var_CFoBG": tvar(cf)}
                if where == "on_surface":
                    rec["N_sig2_var_ZoBG"] = N * sig ** 2 * rec["var_ZoBG_anti"]
                    rec["N_sig2_var_CFoBG"] = N * sig ** 2 * rec["var_CFoBG"]
                    rec["kappa_n_J2"] = KAPPA(n) * J ** 2
                else:
                    rec["pred_ZoBG_(n+1)|grad|^2/N"] = (n + 1) * float(np.sum(np.cos(x) ** 2)) / N
                out.append(rec)
    return out


def identity_23(R=400000):
    """식 (23): E‖(I - uu^T) w‖² = (n+1)‖w‖² (u ~ N(0, I), w 고정)."""
    rng = np.random.default_rng(SEED + 2)
    res = []
    for n in (1, 2, 3, 6):
        w = rng.standard_normal(n)
        u = rng.standard_normal((R, n))
        v = w[None] - u * (u @ w)[:, None]
        res.append({"n": n, "mc": float(np.mean(np.sum(v ** 2, 1)) / np.sum(w ** 2)), "theory": n + 1})
    return res


def main():
    t0 = time.time()
    res = {"seed": SEED, "kappa": {str(n): KAPPA(n) for n in (1, 2, 3, 5)},
           "t1_t2_1d": t1_t2_1d(), "t2_nd": t2_nd(), "identity_23": identity_23()}
    res["runtime_sec"] = round(time.time() - t0, 1)
    (HERE / "toy_step_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("runtime", res["runtime_sec"], "s")
    for c in res["t1_t2_1d"]["cases"]:
        if c["N"] == 4 and c["sigma"] in (0.1, 0.01):
            s = c["stats"]
            print(f'{c["f"]:13s} σ={c["sigma"]:<5} x/σ={c["x_over_sigma"]:<4} truth={c["truth"]:9.4f} '
                  f'bias Zo={s["ZoBG_anti"]["bias"]:+.4f}±{s["ZoBG_anti"]["bias_se"]:.4f} Fo={s["FoBG_anti"]["bias"]:+.4f} '
                  f'CF={s["CFoBG"]["bias"]:+.4f}±{s["CFoBG"]["bias_se"]:.4f} KJ={s["KnownJump"]["bias"]:+.5f} '
                  f'var Zo={s["ZoBG_anti"]["var"]:.4g} CF={s["CFoBG"]["var"]:.4g} KJ={s["KnownJump"]["var"]:.3g} '
                  f'Nσ²V={c["N_sig2_var_CFoBG"]:.4f} same={c["CFoBG_equals_ZoBG_anti"]}')
    for r in res["t1_t2_1d"]["far_x1"]:
        print(f'far σ={r["sigma"]} N={r["N"]:2d} Zo {r["var_ZoBG_anti"]:.4g}/{r["pred_ZoBG_anti"]:.4g}  '
              f'Fo {r["var_FoBG_anti"]:.4g}/{r["pred_FoBG_anti"]:.4g}  CF {r["var_CFoBG"]:.4g}/{r["pred_CFoBG"]:.4g}  '
              f'CF/Fo {r["ratio_CFoBG_over_FoBG"]:.3f}/{r["pred_ratio"]:.3f}')
    for r in res["t2_nd"]:
        print(r)
    print(res["identity_23"])


if __name__ == "__main__":
    main()
