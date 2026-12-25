"""CPU toy: 피드백 월드 모델(식 10-11)의 보정이 언제 예측 오차를 줄이고 언제 늘리는지.

설계
- 잠재 차원 D=8. 참 동역학 z_{t+1} = A z_t + B a_t + d(z_t, a_t, t) + w_t, 관측 y_t = z_t + n_t.
- 학습된 모델 f(y, a) = A y + B a (d를 모른다). 논문처럼 모델은 관측 잠재 y_t에서 평가한다.
- 피드백: e_t = y_t - zbar_t, 보정 예측 y^fb_{t+1} = f(y_t, a) + alpha * e_t, zbar_{t+1} = zbar_t + (f(y_t,a) - y_t) + alpha * e_t.
  alpha = dt * l (논문 부록 M의 "effective gain").
- 잔차 d의 종류: S1 상수 편향, S2 상태 선형(E z), S3 상태 비선형(sin), S4 행동 의존((g-1) B a), S5 시간에 따라 천천히 바뀌는 편향.
- 지표: 논문 그림 3과 같은 한 청크 앞 MSE (보정 예측 대 관측 y_{t+1}), alpha=0(개루프) 대비 비율.
- 에피소드 길이 T=33(LIBERO 500 스텝 / 15 청크)과 T=1000(점근).
- 부분 B: 보정 예측으로 목표 z*에 다가가는 행동을 고르는 폐루프(유도의 단순판)에서 행동 이득 오차 g가 있을 때의 스펙트럼 반경.

실행: python analysis/toy_feedback_observer.py  (수 초, numpy만)
결과: analysis/toy_feedback_observer_results.json
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "toy_feedback_observer_results.json")
SEED = 20261224
D = 8
ALPHAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 1.9]


def make_system(rng):
    # 쌍마다 회전하는 안정한 A (궤적이 계속 움직여 상태 의존 잔차가 시간에 따라 변한다)
    A = np.zeros((D, D))
    for i in range(0, D, 2):
        th = rng.uniform(0.15, 0.4)
        A[i:i + 2, i:i + 2] = 0.97 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    B = 0.3 * np.eye(D)
    E = 0.08 * rng.standard_normal((D, D))
    W = rng.standard_normal((D, D))
    b = 0.3 * np.ones(D)
    return A, B, E, W, b


def residual(kind, z, a, t, T, B, E, W, b):
    if kind == "S1_const":
        return b
    if kind == "S2_state_linear":
        return E @ z
    if kind == "S3_state_nonlinear":
        return 0.3 * np.sin(W @ z)
    if kind == "S4_action_gain":
        return 0.5 * (B @ a)  # 참 B가 모델보다 1.5배
    if kind == "S5_drifting_bias":
        return b * np.cos(2 * np.pi * t / 33.0)  # 한 에피소드(33 갱신)에 한 주기
    raise ValueError(kind)


def run_prediction(kind, alpha, T, n_ep, sig_w, sig_n, rng, sys_):
    A, B, E, W, b = sys_
    se_fb, se_ol, n = 0.0, 0.0, 0
    ident_err = 0.0
    e_last = []
    for _ in range(n_ep):
        z = rng.standard_normal(D)
        y = z + sig_n * rng.standard_normal(D)
        zbar = y.copy()
        c_ema = np.zeros(D)
        for t in range(T):
            a = -0.2 * y + rng.standard_normal(D)
            f = A @ y + B @ a
            e = y - zbar
            pred_fb = f + alpha * e
            z = A @ z + B @ a + residual(kind, z, a, t, T, B, E, W, b) + sig_w * rng.standard_normal(D)
            y_next = z + sig_n * rng.standard_normal(D)
            se_fb += float(((pred_fb - y_next) ** 2).mean())
            se_ol += float(((f - y_next) ** 2).mean())
            n += 1
            # 식 (11)과 지수 이동 평균 표현이 같은지 확인
            ident_err = max(ident_err, float(np.abs(alpha * e - c_ema).max()))
            r = y_next - f
            c_ema = (1 - alpha) * c_ema + alpha * r
            zbar = zbar + (f - y) + alpha * e
            y = y_next
            if not np.isfinite(y).all() or np.abs(y).max() > 1e6:
                return {"diverged": True}
        e_last.append(float(np.linalg.norm(y - zbar)))
    return {"mse_fb": se_fb / n, "mse_ol": se_ol / n, "ratio": se_fb / se_ol,
            "ema_identity_max_abs_err": ident_err, "mean_norm_e_T": float(np.mean(e_last))}


def closed_loop_radius(Aeig, g, k, alpha):
    """스칼라 폐루프 (z, c)의 스펙트럼 반경. 행동 a = k (z* - A z - c)/B_m, 참 행동 이득 g*B_m."""
    M = np.array([[Aeig * (1 - g * k), -g * k],
                  [-alpha * (g - 1) * k * Aeig, (1 - alpha) - alpha * (g - 1) * k]])
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def run_closed_loop(alpha, g, bias, T, k=0.5, Aeig=0.97):
    z, c, zs = 0.0, 0.0, 1.0
    traj = []
    for _ in range(T):
        a = k * (zs - Aeig * z - c)            # B_m = 1
        z_next = Aeig * z + g * a + bias
        r = z_next - (Aeig * z + a)
        c = (1 - alpha) * c + alpha * r
        z = z_next
        traj.append(z)
        if abs(z) > 1e6:
            return float("inf")
    return float(np.mean(np.abs(np.array(traj[-10:]) - zs)))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sys_ = make_system(rng)
    kinds = ["S1_const", "S2_state_linear", "S3_state_nonlinear", "S4_action_gain", "S5_drifting_bias"]
    res = {"seed": SEED, "D": D, "alphas": ALPHAS, "design": __doc__.strip().splitlines()[0]}

    # T1. 짧은 에피소드(T=33), 관측 잡음 3단계
    grid = {}
    for sig_n in [0.0, 0.05, 0.15]:
        for kind in kinds:
            row = {}
            for al in ALPHAS:
                r = run_prediction(kind, al, T=33, n_ep=200, sig_w=0.05, sig_n=sig_n, rng=rng, sys_=sys_)
                row[str(al)] = r
            grid[f"{kind}|sig_n={sig_n}"] = row
    res["T1_T33_n_ep200_sig_w0.05"] = {
        k: {a: (round(v["ratio"], 4) if "ratio" in v else "diverged") for a, v in row.items()} for k, row in grid.items()
    }
    res["T1_best_alpha"] = {
        k: min((a for a in row if "ratio" in row[a]), key=lambda a: row[a]["ratio"]) for k, row in grid.items()
    }
    res["T1_ema_identity_max_abs_err"] = max(
        v.get("ema_identity_max_abs_err", 0.0) for row in grid.values() for v in row.values())

    # T2. 상수 편향, 긴 에피소드: 정리(식 39) e_inf = b/alpha 와 정상 상태 MSE 비율 2 s^2 / ((2-alpha)(b^2+s^2))
    T2 = {}
    b2, s2 = 0.3 ** 2, 0.05 ** 2
    for al in [0.05, 0.2, 0.5, 1.0, 1.5]:
        r = run_prediction("S1_const", al, T=1000, n_ep=20, sig_w=0.05, sig_n=0.0, rng=rng, sys_=sys_)
        T2[str(al)] = {"ratio_sim": round(r["ratio"], 4),
                       "ratio_theory_steady": round(2 * s2 / ((2 - al) * (b2 + s2)), 4),
                       "norm_e_T_sim": round(r["mean_norm_e_T"], 4),
                       "norm_e_inf_theory_b_over_alpha": round(float(np.linalg.norm(sys_[4])) / al, 4)}
    res["T2_const_bias_T1000"] = T2
    # 관측 잡음만 있을 때 보정이 이득인 alpha 상한(백색 잡음 근사): b^2 > s^2 alpha/(2-alpha)  <=> alpha < 2 b^2/(b^2+s^2)
    res["T2_note"] = "과정 잡음 w가 백색이면 정상 상태 보정 예측 MSE = 2 s^2/(2-alpha). 개루프는 b^2+s^2."

    # T2b. 불안정 경계: alpha=2.1
    r = run_prediction("S1_const", 2.1, T=200, n_ep=5, sig_w=0.05, sig_n=0.0, rng=rng, sys_=sys_)
    res["T2_alpha2.1"] = "diverged" if r.get("diverged") else round(r["ratio"], 4)

    # T3. 폐루프(유도의 단순판): 행동 이득 오차 g와 alpha에 따른 스펙트럼 반경과 끝 추적 오차
    T3 = {}
    for g in [0.5, 1.0, 1.5, 2.5, 3.5]:
        row = {}
        for al in [0.0, 0.05, 0.2, 0.5, 1.0, 1.5]:
            row[str(al)] = {"rho": round(closed_loop_radius(0.97, g, 0.5, al), 4),
                            "final_err_bias0": round(run_closed_loop(al, g, 0.0, 200), 4),
                            "final_err_bias0.2": round(run_closed_loop(al, g, 0.2, 200), 4)}
        T3[f"g={g}"] = row
    res["T3_closed_loop_k0.5"] = T3
    res["runtime_s"] = round(time.time() - t0, 2)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ["T1_best_alpha", "T1_ema_identity_max_abs_err", "T2_const_bias_T1000", "T2_alpha2.1", "runtime_s"]}, indent=1))


if __name__ == "__main__":
    main()
