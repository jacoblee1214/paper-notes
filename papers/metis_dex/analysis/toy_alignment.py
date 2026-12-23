"""CPU toy 1: 사람 손 행동을 로봇 손 행동 공간에 맞출 때 좌표계 오차가 하류(로봇 소량 미세조정) 성능에 주는 영향.

설계(METIS 4.1·A.3·A.4의 '통일 행동 공간'을 아주 작게 흉내 냄)
- 관측 특징 x(32차원)는 8차원 잠재 상태 z의 비선형 사상(tanh)이다.
- 로봇 정답 행동: 손 2개 x 손끝 5개 x 3차원 = 30차원, y_r = W* x + 잡음.
- 사람 행동: 같은 장면에서 손끝 좌표를 손목 좌표계 z축 기준으로 theta만큼 돌리고(손목 좌표계 정의 차이),
  손 크기 비율 s를 곱한 것(리타게팅 오차). y_h = s * R(theta) (W* x) + 잡음.
- 사전학습: 사람 N_h개와 로봇 비율 rho만큼 섞은 자료로 리지 회귀 -> W_pre.
- 미세조정: 로봇 n_ft개로 W_pre 쪽으로 당기는 리지(prior ridge), lambda는 로봇 검증 자료로 고른다.
- 기준: 사전학습 없음(0 쪽으로 당기는 리지, lambda 같은 방식으로 고름).
- 지표: 로봇 시험 자료의 MSE / 기준 MSE (1보다 작으면 사전학습이 도움).
numpy만 사용, 한 프로세스, 약 10초.
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np  # noqa: E402

OUT = Path(__file__).with_name("toy_alignment_results.json")
SEEDS = list(range(20))
D_Z, D_X, D_Y = 8, 32, 30
N_H, N_VAL, N_TEST = 4000, 200, 2000
THETAS = [0, 5, 10, 20, 30, 45, 60, 75, 90, 120]
SCALES = [1.0, 1.2]
RHOS = [0.0, 0.134]          # 0.134 = 표 9의 ActionNet(로봇) 비율
N_FT = [10, 30, 100]
LAMS = np.logspace(-3, 3, 25)
NOISE = 0.05


def rot_z(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def apply_frame(Y, th, sc):
    """Y: (n, 30) = 2손 x 5손끝 x 3좌표(손, 손끝, 좌표 순). 각 손끝 3D를 손목 z축으로 회전하고 크기 배율."""
    R = rot_z(np.deg2rad(th))
    Y3 = Y.reshape(len(Y), 10, 3)
    return (sc * Y3 @ R.T).reshape(len(Y), D_Y)


def ridge_prior(X, Y, W0, lam):
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    B = X.T @ Y + lam * W0
    return np.linalg.solve(A, B)


def run(seed):
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(D_Z, D_X)) / np.sqrt(D_Z)
    Wstar = rng.normal(size=(D_X, D_Y)) / np.sqrt(D_X)
    mk = lambda n: np.tanh(rng.normal(size=(n, D_Z)) @ G * 1.5)
    clean = lambda X: X @ Wstar

    Xh = mk(N_H)
    Xv, Xt = mk(N_VAL), mk(N_TEST)
    Yv = clean(Xv) + NOISE * rng.normal(size=(N_VAL, D_Y))
    Yt = clean(Xt)
    Xft_all = mk(max(N_FT))
    Yft_all = clean(Xft_all) + NOISE * rng.normal(size=Xft_all.shape[:1] + (D_Y,))
    eh = NOISE * rng.normal(size=(N_H, D_Y))

    out = {}
    base = {}
    for n in N_FT:
        X, Y = Xft_all[:n], Yft_all[:n]
        vs = [np.mean((Xv @ ridge_prior(X, Y, np.zeros((D_X, D_Y)), l) - Yv) ** 2) for l in LAMS]
        lb = LAMS[int(np.argmin(vs))]
        Wb = ridge_prior(X, Y, np.zeros((D_X, D_Y)), lb)
        base[n] = float(np.mean((Xt @ Wb - Yt) ** 2))
    for rho in RHOS:
        n_r = int(round(rho / (1 - rho) * N_H)) if rho > 0 else 0
        Xr = mk(n_r) if n_r else np.zeros((0, D_X))
        Yr = clean(Xr) + NOISE * rng.normal(size=(n_r, D_Y)) if n_r else np.zeros((0, D_Y))
        for sc in SCALES:
            for th in THETAS:
                Yh = apply_frame(clean(Xh), th, sc) + eh
                Xp, Yp = np.vstack([Xh, Xr]), np.vstack([Yh, Yr])
                Wpre = ridge_prior(Xp, Yp, np.zeros((D_X, D_Y)), 1e-2)
                zero_shot = float(np.mean((Xt @ Wpre - Yt) ** 2))
                for n in N_FT:
                    X, Y = Xft_all[:n], Yft_all[:n]
                    vs = [np.mean((Xv @ ridge_prior(X, Y, Wpre, l) - Yv) ** 2) for l in LAMS]
                    lb = LAMS[int(np.argmin(vs))]
                    W = ridge_prior(X, Y, Wpre, lb)
                    mse = float(np.mean((Xt @ W - Yt) ** 2))
                    out[(rho, sc, th, n)] = (mse / base[n], zero_shot, float(lb))
    return out, base


t0 = time.time()
allres = [run(s) for s in SEEDS]
keys = allres[0][0].keys()
summary = []
for k in keys:
    r = np.array([a[0][k][0] for a in allres])
    z = np.array([a[0][k][1] for a in allres])
    lam = np.array([a[0][k][2] for a in allres])
    m, s = float(r.mean()), float(r.std(ddof=1))
    summary.append({"rho_robot_in_pretrain": k[0], "scale": k[1], "theta_deg": k[2], "n_ft": k[3],
                    "rel_mse_mean": round(m, 4), "rel_mse_ci95": [round(m - 1.96 * s / np.sqrt(len(r)), 4), round(m + 1.96 * s / np.sqrt(len(r)), 4)],
                    "frac_seeds_worse_than_no_pretrain": round(float((r > 1).mean()), 3),
                    "zero_shot_mse_mean": round(float(z.mean()), 5), "lambda_median": round(float(np.median(lam)), 4)})
base_mse = {n: round(float(np.mean([a[1][n] for a in allres])), 5) for n in N_FT}
# 회전만 있을 때 사전 W_pre와 W*의 거리 / W*의 거리(0)의 비 = 2 sin(theta/2) * (회전면 성분 비율)
inplane = 2 / 3
analytic = {th: round(float(np.sqrt(inplane) * 2 * np.sin(np.deg2rad(th) / 2)), 3) for th in THETAS}
res = {"meta": {"seeds": SEEDS, "n_seeds": len(SEEDS), "N_h": N_H, "N_val": N_VAL, "N_test": N_TEST, "noise": NOISE,
                "dims": {"z": D_Z, "x": D_X, "y": D_Y}, "thetas_deg": THETAS, "scales": SCALES, "rhos": RHOS, "n_ft": N_FT,
                "lambda_grid": [float(LAMS[0]), float(LAMS[-1]), len(LAMS)], "runtime_s": round(time.time() - t0, 1)},
       "no_pretrain_test_mse": base_mse,
       "analytic_prior_distance_ratio_rotation_only": analytic,
       "note_analytic": "회전 오차만 있으면 ||R W* - W*|| / ||W*|| 는 약 sqrt(2/3) * 2 sin(theta/2). 1을 넘는 theta(약 75.5도)부터 사전이 0보다 멀다.",
       "summary": summary}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("runtime", res["meta"]["runtime_s"], "s; base", base_mse)
for r in summary:
    if r["scale"] == 1.0 and r["n_ft"] in (10, 100):
        print(r["rho_robot_in_pretrain"], r["theta_deg"], r["n_ft"], r["rel_mse_mean"], r["frac_seeds_worse_than_no_pretrain"])
