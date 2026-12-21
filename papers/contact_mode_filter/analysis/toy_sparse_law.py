"""T3: 모드별 SINDy식 희소 회귀(Lasso)로 T2 블록의 항을 복원하고, 정리 3의 점수 항을 단계별로 잰다.

T2(toy_hybrid_pf.py)의 계와 필터를 그대로 쓰고 궤적만 600걸음으로 늘린다(가림 비율 0.5, 시드 20개).
후보 항 p = 12: [1, x, v, u, sign(v), x², v², x v, v|v|, x u, v u, u²]
참 법칙(가속도): 자유 a = u - 2x (항 2개), 미끄럼 a = u - 2x - 1.5 sign(v) (항 3개). 고착 걸음(|v| < v_eps)과 충돌 걸음은 뺀다.
단계:
  S0  참 상태, 참 가속도((v_{t+1} - v_t)/dt), 참 모드                       → 과정 잡음만 남은 기준
  S1  λ = 0.1 필터의 사후 평균 (x̂, v̂)로 설계를, (v̂_{t+1} - v̂_t)/dt로 목표를 만들고 참 모드로 행을 나눔 → 필터링·미분 오차
  S2  S1 + 필터의 모드 사후 argmax로 행을 나눔                              → + 모드 불순도
  S3  S2와 같되 λ = 0 필터                                                  → 가지를 잃은 필터
  S4  참 상태, 두 모드를 합쳐 한 번에 회귀 (no-mode)
  S5  참 상태, 최소제곱 후 같은 문턱 (no-sparsity)
지표: 지지 F1(|ξ| > 0.3, 참 계수 절댓값의 최솟값은 1), 상대 계수 오차, 정리 3의 점수 ||Â^T ζ||_∞ / n (ζ = b̂ - Â ξ*), Gram 최소 고유값 κ(표준화 열),
      그리고 λ_m = 2 × 점수로 둔 식 (15) 상한 4√k λ_m / κ 와 실제 오차.
실행: python3 analysis/toy_sparse_law.py → analysis/toy_sparse_law_results.json (numpy, 약 30초)
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_sparse_law_results.json"
spec = importlib.util.spec_from_file_location("pf", ROOT / "analysis" / "toy_hybrid_pf.py")
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)
pf.T_STEPS = 600
OCC = 0.5
SEEDS = list(range(20))
BASE = 20260513
NAMES = ["1", "x", "v", "u", "sign(v)", "x^2", "v^2", "xv", "v|v|", "xu", "vu", "u^2"]
TRUE = {0: np.array([0, -2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], float),
        2: np.array([0, -2, 0, 1, -1.5, 0, 0, 0, 0, 0, 0, 0], float)}
THR = 0.3
ALPHAS = np.logspace(-3, 0, 16)


def library(x, v, u):
    return np.stack([np.ones_like(x), x, v, u, np.sign(v), x ** 2, v ** 2, x * v, v * np.abs(v), x * u, v * u, u ** 2], 1)


def lasso_cd(A, b, alpha, iters=200):
    """(1/2n)||b - Aξ||² + α||ξ||₁, 열을 표준화한 뒤 좌표 하강. 원래 단위 계수를 돌려준다(절편 열은 표준화하지 않음)."""
    n, p = A.shape
    mu = A.mean(0)
    sd = A.std(0)
    const = sd < 1e-12
    Z = np.where(const, A, (A - mu) / np.where(const, 1, sd))
    xi = np.zeros(p)
    col2 = (Z ** 2).sum(0) / n
    r = b - Z @ xi
    for _ in range(iters):
        old = xi.copy()
        for j in range(p):
            r += Z[:, j] * xi[j]
            rho = Z[:, j] @ r / n
            pen = 0.0 if const[j] else alpha
            xi[j] = np.sign(rho) * max(abs(rho) - pen, 0) / col2[j]
            r -= Z[:, j] * xi[j]
        if np.max(np.abs(xi - old)) < 1e-8:
            break
    coef = np.where(const, 0, xi / np.where(const, 1, sd))
    coef[const] = xi[const] - np.sum(np.where(const, 0, xi * mu / np.where(const, 1, sd)))
    return coef


def fit_select(A, b):
    n = len(b)
    cut = int(n * 0.75)
    best = None
    for a in ALPHAS:
        c = lasso_cd(A[:cut], b[:cut], a)
        err = np.mean((b[cut:] - A[cut:] @ c) ** 2)
        if best is None or err < best[0]:
            best = (err, a)
    return lasso_cd(A, b, best[1]), best[1]


def metrics(coef, true):
    s_hat, s_true = np.abs(coef) > THR, np.abs(true) > 0
    tp = np.sum(s_hat & s_true)
    f1 = 2 * tp / (2 * tp + np.sum(s_hat & ~s_true) + np.sum(~s_hat & s_true))
    return {"support_f1": float(f1), "rel_coef_err": float(np.linalg.norm(coef - true) / np.linalg.norm(true)),
            "selected": [NAMES[j] for j in np.where(s_hat)[0]]}


def score_kappa(A, b, true):
    n = len(b)
    zeta = b - A @ true
    score = float(np.max(np.abs(A.T @ zeta)) / n)
    G = A.T @ A / n
    kappa = float(np.linalg.eigvalsh(G).min())
    return score, kappa


def build_rows(x, v, u, mode_next, vmask):
    """t → t+1 전이 행. mode_next: t+1의 모드(0 자유, 1 충돌, 2 미끄럼)."""
    A = library(x[:-1], v[:-1], u[:-1])
    b = (v[1:] - v[:-1]) / pf.DT
    return A, b, mode_next[1:], vmask[:-1]


def main():
    t0 = time.time()
    stages = {k: {0: [], 2: []} for k in ("S0", "S1", "S2", "S3", "S5")}
    nomode = []
    bound_rows = []
    for seed in SEEDS:
        data = pf.simulate(np.random.default_rng([BASE, seed]), OCC)
        X, V, U, S = data["X"], data["V"], data["U"], data["S"]
        filt = {}
        for lam in (0.1, 0.0):
            f = pf.run_filter(np.random.default_rng([BASE, seed, int(lam * 100) + 1]), data, lam, pf.N_PART)
            filt[lam] = f
        moving = np.abs(V) >= pf.V_EPS
        # S0
        A0, b0, mn0, mv0 = build_rows(X, V, U, S, moving)
        for m in (0, 2):
            rows = (mn0 == m) & mv0 & (S[:-1] != 1)
            A, b = A0[rows], b0[rows]
            coef, a = fit_select(A, b)
            sc, ka = score_kappa(A, b, TRUE[m])
            stages["S0"][m].append({**metrics(coef, TRUE[m]), "score": sc, "kappa": ka, "n": int(rows.sum()), "alpha": float(a)})
            # S5: 최소제곱 + 같은 문턱
            ls = np.linalg.lstsq(A, b, rcond=None)[0]
            stages["S5"][m].append({**metrics(ls, TRUE[m]), "n": int(rows.sum())})
            # 식 (15) 상한 대 실제 오차. 표준화한 설계 Zs(절편 열 1 + 평균 0·분산 1 열)에서 정리 3의 양을 계산한다.
            # b = A ξ* + e = Zs ξ*_std + e, ξ*_std = (절편 + Σ mean_j ξ*_j, ξ*_j sd_j)
            sd = np.where(A.std(0) < 1e-12, 1, A.std(0))
            Zs = (A - A.mean(0)) / sd
            Zs[:, A.std(0) < 1e-12] = 1.0
            true_std = TRUE[m] * sd
            true_std[0] = TRUE[m][0] + np.sum(TRUE[m][1:] * A.mean(0)[1:])
            scs, kas = score_kappa(Zs, b, true_std)  # κ는 Gram 최소 고유값: 원뿔 위 RSC 상수의 하한
            k = int(np.sum(TRUE[m] != 0))
            lam_m = 2 * scs                           # 식 (13) 점수 조건을 만족하는 가장 작은 λ_m
            bound = 4 * np.sqrt(k) * lam_m / max(kas, 1e-12)
            coef_s = lasso_cd(Zs, b, lam_m)           # Zs는 이미 표준화돼 있어 lasso_cd 안의 재표준화가 계수를 바꾸지 않음
            err = float(np.linalg.norm(coef_s - true_std))
            bound_rows.append({"seed": seed, "mode": m, "k": k, "score_std": scs, "kappa_std": kas, "lambda_m": lam_m,
                               "bound_l2": float(bound), "actual_l2": err, "beta_min_std": float(np.min(np.abs(true_std[1:][TRUE[m][1:] != 0]))),
                               "support_condition_beta_gt_2bound": bool(np.min(np.abs(true_std[1:][TRUE[m][1:] != 0])) > 2 * bound)})
        # S4 no-mode: 두 모드 행을 합침
        rows = np.isin(mn0, (0, 2)) & mv0 & (S[:-1] != 1)
        coef, _ = fit_select(A0[rows], b0[rows])
        nomode.append({"vs_free": metrics(coef, TRUE[0]), "vs_slip": metrics(coef, TRUE[2]), "coef": coef.round(3).tolist()})
        # S1-S3: 필터 기반
        for stage, lam, use_true_mode in (("S1", 0.1, True), ("S2", 0.1, False), ("S3", 0.0, False)):
            f = filt[lam]
            xh = f["xmean"]
            vh = f["vmean"]  # 숨은 속도는 필터 사후 평균, 가속도 목표는 그 전진 차분
            pm = f["pmode"].argmax(1)
            mode_seq = S if use_true_mode else pm
            mov = np.abs(vh) >= pf.V_EPS
            A1, b1, mn1, mv1 = build_rows(xh, vh, U, mode_seq, mov)
            for m in (0, 2):
                rows = (mn1 == m) & mv1 & (mode_seq[:-1] != 1)
                if rows.sum() < 20:
                    stages[stage][m].append({"support_f1": None, "rel_coef_err": None, "score": None, "kappa": None, "n": int(rows.sum())})
                    continue
                A, b = A1[rows], b1[rows]
                coef, a = fit_select(A, b)
                sc, ka = score_kappa(A, b, TRUE[m])
                purity = float(np.mean(S[1:][rows] == m))
                stages[stage][m].append({**metrics(coef, TRUE[m]), "score": sc, "kappa": ka, "n": int(rows.sum()), "alpha": float(a),
                                         "row_purity": purity})

    def agg(lst, key):
        vals = [r[key] for r in lst if r.get(key) is not None]
        if not vals:
            return None
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "n": len(vals)}

    summary = {}
    for st, d in stages.items():
        for m in (0, 2):
            summary[f"{st}_mode{m}"] = {k: agg(d[m], k) for k in ("support_f1", "rel_coef_err", "score", "kappa", "n", "row_purity")}
    summary["S4_nomode"] = {"support_f1_vs_slip": agg([r["vs_slip"] for r in nomode], "support_f1"),
                            "support_f1_vs_free": agg([r["vs_free"] for r in nomode], "support_f1"),
                            "rel_err_vs_slip": agg([r["vs_slip"] for r in nomode], "rel_coef_err"),
                            "mean_coef": np.mean([r["coef"] for r in nomode], 0).round(3).tolist()}
    br = bound_rows
    summary["thm3_bound"] = {"ratio_bound_over_actual_median": float(np.median([r["bound_l2"] / max(r["actual_l2"], 1e-12) for r in br])),
                             "bound_l2_median": float(np.median([r["bound_l2"] for r in br])),
                             "actual_l2_median": float(np.median([r["actual_l2"] for r in br])),
                             "kappa_std_median": float(np.median([r["kappa_std"] for r in br])),
                             "support_condition_holds_frac": float(np.mean([r["support_condition_beta_gt_2bound"] for r in br]))}
    res = {"meta": {"occ": OCC, "T": pf.T_STEPS, "seeds": SEEDS, "base_seed": BASE, "library": NAMES, "true": {k: v.tolist() for k, v in TRUE.items()},
                    "threshold": THR, "alpha_grid": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)], "filters": "T2 run_filter, N = 64"},
           "summary": summary, "stages": {k: {str(m): v for m, v in d.items()} for k, d in stages.items()}, "nomode": nomode,
           "thm3_bound_rows": bound_rows, "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(k, json.dumps(v, ensure_ascii=False)[:400])
    print("sec", res["seconds"])


if __name__ == "__main__":
    main()
