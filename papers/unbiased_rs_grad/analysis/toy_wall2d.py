"""토이 T5: 2차원 매개변수에서 굽은 불연속 곡선이 있는 접촉 문제. 정리 1의 면적분(여기서는 선적분)과 식 (11)을 직접 확인한다 (numpy, 수 초).

공을 원점에서 속도 θ = (v_x, v_y)로 던진다(지면 없음, 중력 g = 9.81). x = d = 1에 높이 H = 0.5인 얇은 벽이 있다.
벽에 닿는 시각 t_d = d / v_x, 그때 높이 y_d = v_y t_d - g t_d²/2.
  y_d >= H 이거나 t_d >= T 이면 넘어감:  f(θ) = x(T) = v_x T
  y_d < H 이고 t_d < T 이면 부딪힘:      f(θ) = d - e_w v_x (T - t_d)   (e_w = 0.5, 사건 시각을 닫힌 식으로 계산)
T = 1초. 불연속 곡선 Σ = {θ : y_d(θ) = H, v_x > d/T},  v_y = H v_x/d + g d/(2 v_x).
뛰는 크기(넘어가는 쪽 - 부딪히는 쪽) J = (1 + e_w)(v_x T - d), 법선 n = ∇φ/‖∇φ‖, φ = y_d - H.
고전 기울기 ∇f는 조각마다 상수: 넘어감 (T, 0), 부딪힘 (-e_w T, 0). v_y 성분은 거의 모든 곳에서 0이다.
참값 두 가지를 견준다: (a) 정리 1 = E[∇f(θ+ω)] (큰 표본) + ∫_Σ p(z-θ) J(z) n(z) dξ(z) (곡선을 v_x로 매개해 사다리꼴)
                    (b) 반대 표본 ZoBG를 M = 4,000,000으로 평균.
추정량 (N = 4, 16, 반복 R = 20000): ZoBG(반대), FoBG(반대), CFoBG, KnownSurface(식 (11): FoBG + 곡선 위 표본 M_Σ = 4개의 중요도 표집).
명제 3의 n = 2 상수 κ_2 = 1/2 - 1/(2π)도 곡선 위 점에서 확인한다.
시드: numpy default_rng(20261218). 실행: python3 analysis/toy_wall2d.py -> analysis/toy_wall2d_results.json
"""
import json
import os
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np

HERE = Path(__file__).resolve().parent
G, D, H, T, EW = 9.81, 1.0, 0.5, 1.0, 0.5
SEED = 20261218
KAPPA2 = 0.5 - 1 / (2 * np.pi)


def f(th):
    vx, vy = th[..., 0], th[..., 1]
    vx_safe = np.where(vx > 1e-9, vx, 1e-9)
    td = D / vx_safe
    yd = vy * td - 0.5 * G * td ** 2
    hit = (td < T) & (yd < H) & (vx > 0)
    return np.where(hit, D - EW * vx * (T - td), vx * T)


def grad_f(th):
    vx, vy = th[..., 0], th[..., 1]
    vx_safe = np.where(vx > 1e-9, vx, 1e-9)
    td = D / vx_safe
    yd = vy * td - 0.5 * G * td ** 2
    hit = (td < T) & (yd < H) & (vx > 0)
    gx = np.where(hit, -EW * T, T)
    return np.stack([gx, np.zeros_like(gx)], -1)


def curve(s):
    """Σ를 v_x = s로 매개: z(s), z'(s), 법선 n(s), 뛰는 크기 J(s)."""
    z = np.stack([s, H * s / D + G * D / (2 * s)], -1)
    dz = np.stack([np.ones_like(s), H / D - G * D / (2 * s ** 2)], -1)
    vy = z[..., 1]
    gphi = np.stack([-vy * D / s ** 2 + G * D ** 2 / s ** 3, D / s], -1)
    n = gphi / np.linalg.norm(gphi, axis=-1, keepdims=True)
    J = (1 + EW) * (s * T - D)
    return z, dz, n, J


def p_sigma(r, sig):
    return np.exp(-0.5 * np.sum(r ** 2, -1) / sig ** 2) / (2 * np.pi * sig ** 2)


def line_integral(th, sig, n_pts=400001):
    s = np.linspace(D / T + 1e-9, 12.0, n_pts)
    z, dz, n, J = curve(s)
    w = p_sigma(z - th, sig) * J * np.linalg.norm(dz, axis=-1)
    return np.trapz(w[:, None] * n, s, axis=0)


def project_s(th):
    s = np.linspace(D / T + 1e-6, 12.0, 200001)
    z, *_ = curve(s)
    return s[np.argmin(np.sum((z - th) ** 2, -1))]


def truths(th, sig, rng, M=4_000_000):
    u = rng.standard_normal((M, 2))
    w = sig * u
    smooth = ((grad_f(th + w) + grad_f(th - w)) / 2).mean(0)
    corr = line_integral(th, sig)
    zo = (w * ((f(th + w) - f(th - w)) / (2 * sig ** 2))[:, None]).mean(0)
    zo_se = (w * ((f(th + w) - f(th - w)) / (2 * sig ** 2))[:, None]).std(0) / np.sqrt(M)
    return smooth, corr, zo, zo_se


def estimators(th, sig, N, R, rng, s0):
    u = rng.standard_normal((R, N, 2))
    w = sig * u
    fp, fm = f(th + w), f(th - w)
    z = w * ((fp - fm) / (2 * sig ** 2))[..., None]
    a = (grad_f(th + w) + grad_f(th - w)) / 2
    gl = (a.sum(1, keepdims=True) - a) / (N - 1)
    jump = (w * ((fp - fm - 2 * np.einsum("rnd,rnd->rn", w, gl)) / (2 * sig ** 2))[..., None]).mean(1)
    fo = a.mean(1)
    # 식 (11): 곡선 위 표본 4개. 제안 분포는 v_x ~ N(s0, (2σ)²)를 (d/T, ∞)로 자른 것(재표집으로 근사), 곡선 측도로 바꿔 가중
    ms = 4
    sd = 2 * sig
    s = s0 + sd * rng.standard_normal((R, ms))
    s = np.where(s > D / T + 1e-9, s, D / T + 1e-9 + np.abs(s - D / T))     # 경계 밖은 접어 넣음(밀도도 같이 접어 계산)
    q = (np.exp(-0.5 * ((s - s0) / sd) ** 2) + np.exp(-0.5 * ((2 * D / T - s - s0) / sd) ** 2)) / (sd * np.sqrt(2 * np.pi))
    zc, dz, n, J = curve(s)
    wts = p_sigma(zc - th, sig) * J * np.linalg.norm(dz, axis=-1) / q
    known = fo + (wts[..., None] * n).mean(1)
    quad = fo + line_integral(th, sig, n_pts=20001)[None, :]
    return {"ZoBG": z.mean(1), "FoBG": fo, "CFoBG": fo + jump, "KnownSurface": known, "KnownSurfaceQuad": quad}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    vx0 = 2.0
    vy_on = H * vx0 / D + G * D / (2 * vx0)
    pts = {"on_curve": np.array([vx0, vy_on]), "near_1sigma": None, "away": np.array([vx0, vy_on + 1.5])}
    res = {"setup": {"g": G, "d": D, "H": H, "T": T, "e_w": EW, "seed": SEED, "R": 20000, "M_truth": 4_000_000,
                     "M_surface_samples": 4, "theta_on_curve": pts["on_curve"].tolist()}, "cases": []}
    for sig in (0.1, 0.03, 0.01):
        for name in ("on_curve", "near_1sigma", "away"):
            th = pts[name] if name != "near_1sigma" else pts["on_curve"] + np.array([0.0, sig])
            smooth, corr, zo, zo_se = truths(th, sig, rng)
            truth = smooth + corr
            s0 = project_s(th)
            _, _, n0, J0 = curve(np.array([s0]))
            for N in (4, 16):
                est = estimators(th, sig, N, 20000, rng, s0)
                rec = {"sigma": sig, "point": name, "theta": th.tolist(), "N": N, "truth_theorem1": truth.tolist(),
                       "truth_smooth_part": smooth.tolist(), "truth_jump_part": corr.tolist(),
                       "truth_zobg_big": zo.tolist(), "truth_zobg_big_se": zo_se.tolist(),
                       "J_at_projection": float(J0[0]), "normal_at_projection": n0[0].tolist()}
                for k, v in est.items():
                    m = v.mean(0)
                    rec[k] = {"mean": m.tolist(), "bias": (m - truth).tolist(), "bias_se": (v.std(0, ddof=1) / np.sqrt(len(v))).tolist(),
                              "var_trace": float(np.sum(v.var(0, ddof=1)))}
                if name == "on_curve":
                    rec["N_sig2_var_ZoBG"] = N * sig ** 2 * rec["ZoBG"]["var_trace"]
                    rec["N_sig2_var_CFoBG"] = N * sig ** 2 * rec["CFoBG"]["var_trace"]
                    rec["kappa2_J2"] = KAPPA2 * J0[0] ** 2
                res["cases"].append(rec)
    res["runtime_sec"] = round(time.time() - t0, 1)
    (HERE / "toy_wall2d_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("runtime", res["runtime_sec"])
    for c in res["cases"]:
        tr = np.array(c["truth_theorem1"])
        print(f'σ={c["sigma"]:<5} {c["point"]:11s} N={c["N"]:2d} truth(thm1)={np.round(tr, 3)} big-ZoBG={np.round(c["truth_zobg_big"], 3)}±{np.round(c["truth_zobg_big_se"], 3)} '
              + " ".join(f'{k}: b={np.round(c[k]["bias"], 3)} v={c[k]["var_trace"]:.3g}' for k in ("ZoBG", "FoBG", "CFoBG", "KnownSurface", "KnownSurfaceQuad"))
              + (f' Nσ²V Zo={c["N_sig2_var_ZoBG"]:.3f} CF={c["N_sig2_var_CFoBG"]:.3f} κ2J²={c["kappa2_J2"]:.3f}' if "kappa2_J2" in c else ""))


if __name__ == "__main__":
    main()
