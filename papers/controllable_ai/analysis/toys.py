"""논문(arXiv:2611.35180)의 식과 명제를 작은 수치 실험으로 확인한다. numpy만 쓰고 CPU에서 1분 안에 끝난다.

실행: python3 analysis/toys.py   -> analysis/toys_results.json
각 절 K1-K7은 analysis/03_derivations.md 의 같은 번호 절과 대응한다.
  K1 토큰 축: 식 22-23(충격 응답 = 혼합 연산자), 소프트맥스 특수 경우, b_t 스케일, 시변 전이의 고유값 반례,
     SSM 야코비안 상한, 어텐션 야코비안 하한
  K2 깊이 축 (훈련): 스킵 이득 λ에 따른 rank collapse, 조건 (S15)의 대수
  K3 깊이 축 (추론): 투영 법칙 (S28)이 유클리드 투영인지, 모든 층 제어 대 한 층 제어
  K4 로짓 쫓기: 식 16의 항등식
  K5 생성 축: DDPM 역과정, 흐름 오일러, 노출 편향 증폭
  K6 상호작용 축: 도달 가능성 추정량 (S34)의 덮개 확률
  K7 생성 축 (S31): 완전 구동 계의 LQ 폐루프 해, 충격적 개루프와 비용 비교
"""
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toys_results.json"
R = {}


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


# ---------------------------------------------------------------- K1
def k1():
    rng = np.random.default_rng(0)
    out = {}
    # (a) 식 22-23: 재귀로 푼 충격 응답과 닫힌 곱 형태 일치 (시변 A_t, 비대칭 b_t)
    T, m = 12, 5
    A = [rng.normal(size=(m, m)) * 0.4 for _ in range(T)]
    b = rng.normal(size=T)
    k = rng.normal(size=(T, m))
    q = rng.normal(size=(T, m))
    rho = np.tanh
    err = 0.0
    for t in range(T):
        for tau in range(t + 1):
            xi = np.zeros(m)
            for s in range(tau, t + 1):  # 충격은 s = tau 에서만 들어간다
                xi = A[s] @ xi + (b[s] * k[s] if s == tau else 0.0)
            alpha_rec = rho(q[t] @ xi)
            P = np.eye(m)
            for j in range(tau + 1, t + 1):
                P = A[j] @ P
            alpha_closed = rho(q[t] @ P @ (b[tau] * k[tau]))
            err = max(err, abs(alpha_rec - alpha_closed))
    out["a_recursion_vs_closed_form_max_abs_err"] = err
    # (b) 소프트맥스 어텐션 = (A=I, b=1, rho=exp, nu=행합)
    T, m = 9, 4
    q = rng.normal(size=(T, m)); k = rng.normal(size=(T, m))
    S = q @ k.T
    mask = np.tril(np.ones((T, T), bool))
    att = np.where(mask, np.exp(S - np.where(mask, S, -1e9).max(1, keepdims=True)), 0)
    att = att / att.sum(1, keepdims=True)
    ref = softmax(np.where(mask, S, -1e9))
    M = np.zeros((T, T))
    for t in range(T):
        for tau in range(t + 1):
            xi = k[tau].copy()  # A=I, b=1 이면 상태는 k_tau 로 유지된다
            M[t, tau] = np.exp(q[t] @ xi - np.where(mask, S, -1e9).max(1)[t])
    M = M / M.sum(1, keepdims=True)
    out["b_softmax_special_case_max_abs_err"] = float(np.abs(M - ref).max())
    # (c) b_t = 1/sqrt(m) 이면 q^T xi 의 분산이 m 에 상관없이 1 (q, k 성분이 독립 표준정규일 때)
    var = {}
    for mm in (4, 16, 64, 256):
        q = rng.normal(size=(20000, mm)); k = rng.normal(size=(20000, mm))
        var[mm] = {"b=1": float(((q * k).sum(1)).var()), "b=1/sqrt(m)": float(((q * k).sum(1) / np.sqrt(mm)).var())}
    out["c_variance_vs_state_size"] = var
    # (d) 테일러 차수 Q 다항 읽기로 exp 근사: 상태 차원 m^Q 대 오차
    x = np.linspace(-3, 3, 601)
    d = {}
    for Q in (1, 2, 4, 8, 12):
        fact = 1.0; approx = np.zeros_like(x)
        for n in range(Q + 1):
            if n > 0:
                fact *= n
            approx += x ** n / fact
        d[Q] = float(np.abs(approx - np.exp(x)).max())
    out["d_taylor_poly_readout_max_err_on_[-3,3]"] = d
    # (e) 고유값이 단위원 안이어도 시변 곱은 커진다 (논문: 고유값을 단위원 안에 두면 안정적 전파 보장)
    M1 = np.array([[0.9, 5.0], [0.0, 0.9]]); M2 = M1.T.copy()
    out["e_spectral_radius_M1_M2"] = [float(max(abs(np.linalg.eigvals(M1)))), float(max(abs(np.linalg.eigvals(M2))))]
    P = np.eye(2); norms = []
    for t in range(1, 41):
        P = (M1 if t % 2 else M2) @ P
        norms.append(float(np.linalg.norm(P, 2)))
    out["e_alternating_product_norm_at_t=2,10,20,40"] = [norms[1], norms[9], norms[19], norms[39]]
    out["e_max_norm_over_40_steps"] = max(norms)
    # 같은 두 행렬이 대각이면 (S6 같은 대각 전이) 노름 상한이 성립한다
    D = [np.diag([0.9, 0.5]), np.diag([0.3, 0.95])]
    P = np.eye(2); mx = 0
    for t in range(1, 41):
        P = D[t % 2] @ P; mx = max(mx, np.linalg.norm(P, 2))
    out["e_diagonal_product_max_norm"] = float(mx)
    # (f) SSM 야코비안 상한: ||A_j|| <= rho < 1 이면 ||J|| <= ||C|| ||B|| rho^(t-tau)
    rhoc = 0.8; m = 6
    worst = 0.0
    for _ in range(200):
        L = 25
        As = []
        for _ in range(L):
            Z = rng.normal(size=(m, m)); Z = Z / np.linalg.norm(Z, 2) * rhoc * rng.uniform(0.5, 1)
            As.append(Z)
        B = rng.normal(size=(m, 3)); C = rng.normal(size=(2, m))
        P = np.eye(m)
        for j in range(L):
            P = As[j] @ P
        J = C @ P @ B
        bound = np.linalg.norm(C, 2) * np.linalg.norm(B, 2) * rhoc ** L
        worst = max(worst, np.linalg.norm(J, 2) / bound)
    out["f_ssm_jacobian_over_bound_max_ratio(<=1)"] = float(worst)
    # (g) 어텐션 야코비안 dy_t/dx_tau 의 노름이 로짓 규모 s 가 커질 때 ||W_V|| 로 접근하는가
    d = 8; T = 40
    WV = rng.normal(size=(d, d)) / np.sqrt(d)
    WQ = rng.normal(size=(d, d)); WK = rng.normal(size=(d, d))
    x = rng.normal(size=(T, d))
    t_idx, tau = T - 1, 0
    # tau 위치 토큰이 쿼리와 맞는 입력을 만든다: x_tau 를 쿼리 방향으로 키가 정렬되게 둔다
    qv = x[t_idx] @ WQ
    kdir = np.linalg.lstsq(WK.T, qv, rcond=None)[0]  # WK^T x = qv
    res = {}
    for s in (0.0, 0.5, 1.0, 2.0, 4.0):
        xx = x.copy(); xx[tau] = s * kdir / np.linalg.norm(kdir) * 3.0
        def y_t(xm):
            Q = xm @ WQ; K = xm @ WK; V = xm @ WV
            sc = (Q[t_idx] @ K[: t_idx + 1].T) / np.sqrt(d)
            return softmax(sc) @ V[: t_idx + 1]
        eps = 1e-5; J = np.zeros((d, d)); y0 = y_t(xx)
        for i in range(d):
            e = np.zeros(d); e[i] = eps
            xp = xx.copy(); xp[tau] += e
            J[:, i] = (y_t(xp) - y0) / eps
        w = softmax(((xx @ WQ)[t_idx] @ (xx @ WK)[: t_idx + 1].T) / np.sqrt(d))
        res[s] = {"attn_weight_on_tau": float(w[tau]), "jacobian_norm": float(np.linalg.norm(J, 2))}
    out["g_attention_jacobian_vs_alignment"] = res
    out["g_norm_WV"] = float(np.linalg.norm(WV, 2))
    R["K1"] = out


# ---------------------------------------------------------------- K2
def k2():
    rng = np.random.default_rng(1)
    out = {}
    T, d, L = 16, 32, 24

    def mu_ratio(lam, seeds=8):
        vals = []
        for s in range(seeds):
            r = np.random.default_rng(100 + s)
            h = r.normal(size=(T, d))
            for _ in range(L):
                WQ = r.normal(size=(d, d)) / np.sqrt(d); WK = r.normal(size=(d, d)) / np.sqrt(d); WV = r.normal(size=(d, d)) / np.sqrt(d)
                sc = (h @ WQ) @ (h @ WK).T / np.sqrt(d)
                M = softmax(sc, axis=-1)  # 비인과 평균화(합 1 인 행): 논문의 rank collapse 설정
                h = lam * h + M @ (h @ WV)
            mu = np.linalg.norm(h - h.mean(0, keepdims=True))
            vals.append(mu / np.linalg.norm(h))
        return float(np.mean(vals))
    lams = [-3, -2, -1, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    out["mu_over_norm_at_layer_24_by_lambda"] = {str(l): mu_ratio(l) for l in lams}
    # (S15) 대수: lam^2 > a (S*C + |lam|)^2  <=>  sqrt(a) < |lam| / (S*C + |lam|)  (lam != 0)
    sc_c = 2.0
    out["S15_max_feasible_a_by_|lambda|"] = {str(l): (l / (sc_c + l)) ** 2 for l in (0.5, 1, 2, 5, 10, 100)}
    # 확인: 임의 (a, lam) 쌍에서 부등식 두 형태가 같은 판정을 내린다
    agree = 0; n = 5000
    for _ in range(n):
        a = rng.uniform(0, 1.2); lam = rng.uniform(0.01, 20)
        agree += ((lam ** 2 > a * (sc_c + lam) ** 2) == (np.sqrt(a) < lam / (sc_c + lam)))
    out["S15_equivalent_forms_agree_fraction"] = agree / n
    R["K2"] = out


# ---------------------------------------------------------------- K3
def proj_slab(h, W, b, lo, hi):
    z = W @ h + b
    if z > hi:
        return (hi - z) * W / (W @ W)
    if z < lo:
        return (lo - z) * W / (W @ W)
    return np.zeros_like(h)


def k3():
    from scipy.optimize import minimize
    rng = np.random.default_rng(2)
    out = {}
    # (a) (S28)이 (S27)의 해인가: 수치 최적화와 비교, 최소 노름, 멱등, 불감대
    maxdiff = 0; viol = 0; dead_ok = True
    for _ in range(200):
        d = 10
        W = rng.normal(size=d); b = rng.normal(); h = rng.normal(size=d) * 2
        lo, hi = -0.5, 0.5
        u = proj_slab(h, W, b, lo, hi)
        z = W @ h + b
        cons = [{"type": "ineq", "fun": lambda uu: (hi - (W @ (h + uu) + b))},
                {"type": "ineq", "fun": lambda uu: ((W @ (h + uu) + b) - lo)}]
        sol = minimize(lambda uu: uu @ uu, np.zeros(d), constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 200})
        maxdiff = max(maxdiff, np.linalg.norm(sol.x - u))
        z2 = W @ (h + u) + b
        viol += (z2 > hi + 1e-9) or (z2 < lo - 1e-9)
        if lo <= z <= hi and np.linalg.norm(u) > 0:
            dead_ok = False
    out["a_closed_form_vs_slsqp_max_l2_diff"] = float(maxdiff)
    out["a_violations_after_projection"] = int(viol)
    out["a_deadzone_zero_when_in_band"] = bool(dead_ok)
    # (b) 깊이 전체 제어: 작은 잔차 신경망, 최종 층 특징을 [lo, hi] 안에 넣는다
    d, L = 24, 12
    Ws = [rng.normal(size=(d, d)) / np.sqrt(d) * 0.9 for _ in range(L)]
    w_out = rng.normal(size=d); w_out /= np.linalg.norm(w_out)

    def forward(h0, ctrl=None):
        """ctrl: 층 번호 -> (W, b, lo, hi) 센서 (각 층이 최종 특징을 선형 센서로 읽는다). 반환: 최종 특징, 최종 h."""
        h = h0.copy(); used = 0.0
        for l in range(L):
            if ctrl is not None and l in ctrl:
                Wl, bl, lo, hi = ctrl[l]
                u = proj_slab(h, Wl, bl, lo, hi); h = h + u; used += np.linalg.norm(u)
            h = h + np.tanh(Ws[l] @ h) * 0.5
        return float(w_out @ h), h, used
    N = 3000
    H0 = rng.normal(size=(N, d))
    # 센서 적합: 각 층 입력 활동에서 최종 특징을 선형 회귀(능형)
    acts = [[] for _ in range(L)]; target = []
    for h0 in H0[:2000]:
        h = h0.copy()
        for l in range(L):
            acts[l].append(h.copy()); h = h + np.tanh(Ws[l] @ h) * 0.5
        target.append(w_out @ h)
    target = np.array(target)
    sensors = []
    for l in range(L):
        X = np.hstack([np.array(acts[l]), np.ones((2000, 1))])
        beta = np.linalg.solve(X.T @ X + 1e-3 * np.eye(d + 1), X.T @ target)
        pred = X @ beta
        sensors.append((beta[:d], beta[d], 1 - ((target - pred) ** 2).sum() / ((target - target.mean()) ** 2).sum()))
    out["b_sensor_r2_by_layer"] = [float(s[2]) for s in sensors]
    lo, hi = -0.5, 0.5
    test = H0[2000:]
    base = np.array([forward(h)[0] for h in test])
    out["b_baseline_in_band_fraction"] = float(((base >= lo) & (base <= hi)).mean())
    res = {}
    for name, layers in [("first_layer_only", [0]), ("middle_layer_only", [L // 2]), ("last_layer_only", [L - 1]), ("all_layers", list(range(L)))]:
        ctrl = {l: (sensors[l][0], sensors[l][1], lo, hi) for l in layers}
        fin = []; eff = []; dh = []
        for h0, bz in zip(test, base):
            z, h, used = forward(h0, ctrl)
            fin.append(z); eff.append(used)
        fin = np.array(fin)
        res[name] = {"in_band_fraction": float(((fin >= lo - 1e-9) & (fin <= hi + 1e-9)).mean()),
                     "mean_total_intervention_norm": float(np.mean(eff)),
                     "mean_abs_feature_change": float(np.abs(fin - base).mean())}
    out["b_depth_control_comparison"] = res
    R["K3"] = out


# ---------------------------------------------------------------- K4
def k4():
    rng = np.random.default_rng(3)
    out = {}
    d, V = 16, 10
    U = rng.normal(size=(V, d)) * 0.5
    maxerr_identity = 0.0; pos_margin_cases = 0; neg_drift_when_pos = 0; margin_neg_cases = 0
    for _ in range(500):
        h = rng.normal(size=d); y = rng.integers(V)
        z = U @ h; p = softmax(z)
        grad = U.T @ (p - np.eye(V)[y])
        lhs = grad @ h
        margin = z[y] - p @ z
        maxerr_identity = max(maxerr_identity, abs(lhs + margin))
        if margin > 0:
            pos_margin_cases += 1; neg_drift_when_pos += (lhs < 0)
        else:
            margin_neg_cases += 1
    out["a_identity_<grad,h>=-margin_max_abs_err"] = maxerr_identity
    out["a_positive_margin_cases"] = pos_margin_cases
    out["a_positive_margin_and_negative_inner_product"] = int(neg_drift_when_pos)
    out["a_nonpositive_margin_cases"] = margin_neg_cases
    # 식 16: r_dot = -(1/d) <grad, h>/r 를 기울기 흐름(작은 Euler 스텝)에서 확인, h 는 자유 변수
    h = rng.normal(size=d) * 0.5; y = 3; eps = 1e-6; dt = 1e-3
    rs = []; rdot_pred = []; rdot_num = []
    for step in range(3000):
        z = U @ h; p = softmax(z); grad = U.T @ (p - np.eye(V)[y])
        r = np.sqrt(h @ h / d + eps)
        rdot_pred.append(-(grad @ h) / (d * r))
        h2 = h - dt * grad
        r2 = np.sqrt(h2 @ h2 / d + eps)
        rdot_num.append((r2 - r) / dt)
        h = h2; rs.append(r)
    rdot_pred = np.array(rdot_pred); rdot_num = np.array(rdot_num)
    out["b_gradient_flow_rdot_pred_vs_numeric_max_rel_err"] = float(np.max(np.abs(rdot_pred - rdot_num) / (np.abs(rdot_num) + 1e-12)))
    out["b_r_start_end"] = [float(rs[0]), float(rs[-1])]
    out["b_margin_end"] = float((U @ h)[y] - softmax(U @ h) @ (U @ h))
    # 편향 b 가 있으면 <grad, h> = -margin + (바이어스 항)이므로 항등식이 깨진다
    bvec = rng.normal(size=V)
    h = rng.normal(size=d); z = U @ h + bvec; p = softmax(z); grad = U.T @ (p - np.eye(V)[y])
    out["c_with_bias_inner_product_minus_(-margin_of_logits_without_bias)"] = float(grad @ h + ((U @ h)[y] - p @ (U @ h)))
    R["K4"] = out


# ---------------------------------------------------------------- K5
def k5():
    rng = np.random.default_rng(4)
    out = {}
    # (a) DDPM 역과정 (논문의 생성 축 식), 1차원 가우스 데이터 N(m0, v0)에서 정확한 eps 예측기
    K = 200
    beta = np.linspace(1e-4, 0.05, K)
    alpha = 1 - beta; abar = np.cumprod(alpha)
    m0, v0 = 2.0, 0.25
    N = 200000

    def eps_star(x, t):  # t: 0..K-1 = 순방향 단계 번호, x_t = sqrt(abar) x0 + sqrt(1-abar) eps
        mt = np.sqrt(abar[t]) * m0; vt = abar[t] * v0 + (1 - abar[t])
        return np.sqrt(1 - abar[t]) * (x - mt) / vt
    s = rng.normal(size=N)
    for t in range(K - 1, -1, -1):  # 역방향 단계 k = K-1-t, 논문 표기의 ᾱ_k 를 순방향 번호 t 로 읽는다
        z = rng.normal(size=N) if t > 0 else 0.0
        s = (s - (1 - alpha[t]) / np.sqrt(1 - abar[t]) * eps_star(s, t)) / np.sqrt(alpha[t]) + np.sqrt(beta[t]) * z
    out["a_ddpm_final_mean_var_vs_data"] = {"mean": float(s.mean()), "var": float(s.var()), "target_mean": m0, "target_var": v0}
    # (b) 흐름 정합: N(0,1) -> N(m0, v0) 선형 경로의 정확한 속도장, 오일러 K 단계의 분포 오차
    sd0 = np.sqrt(v0)
    errs = {}
    for K2 in (1, 2, 4, 8, 16, 64, 256):
        x = rng.normal(size=N)
        for k in range(K2):
            t = k / K2
            # 경로 x_t = (1-t) x_0 + t x_1, x_1 ~ N(m0, sd0^2): 주변분포 N(t m0, (1-t)^2 + t^2 v0)
            mt = t * m0; vt = (1 - t) ** 2 + t ** 2 * v0
            # 정확한 주변 속도: E[x_1 - x_0 | x_t]
            cov_x_x1 = t * v0; cov_x_x0 = (1 - t)
            e_x1 = m0 + cov_x_x1 / vt * (x - mt)
            e_x0 = 0 + cov_x_x0 / vt * (x - mt)
            x = x + (e_x1 - e_x0) / K2
        errs[K2] = {"mean_err": float(abs(x.mean() - m0)), "var_err": float(abs(x.var() - v0))}
    out["b_flow_euler_error_by_steps"] = errs
    # (c) 노출 편향의 증폭: x_{k+1} = a x_k + w. 학습된 a_hat = a + e. 한 스텝 오차는 작아도 K 스텝 롤아웃 오차는 증폭
    res = {}
    for a in (0.5, 0.9, 1.0, 1.05):
        e = 0.02; sig = 0.1; K = 30; n = 20000
        x = np.zeros((n, K + 1)); x[:, 0] = rng.normal(size=n)
        for k in range(K):
            x[:, k + 1] = a * x[:, k] + sig * rng.normal(size=n)
        # 교사 강제: 매 스텝 정답 x_k 로 예측
        one = np.mean(((a + e) * x[:, :-1] - a * x[:, :-1]) ** 2)
        # 자유 실행: 같은 초기값에서 노이즈 없이 a_hat 로 롤아웃, 참 평균 궤적 a^k x_0 와 비교
        xh = x[:, 0].copy(); err_k = []
        for k in range(1, K + 1):
            xh = (a + e) * xh
            err_k.append(np.mean((xh - a ** k * x[:, 0]) ** 2))
        res[str(a)] = {"one_step_mse": float(one), "free_run_mse_at_K=30": float(err_k[-1]), "ratio": float(err_k[-1] / one)}
    out["c_exposure_bias_amplification"] = res
    R["K5"] = out


# ---------------------------------------------------------------- K6
def k6():
    rng = np.random.default_rng(5)
    out = {}

    def J_bound(Q, eps, delta):
        return max(Q, np.log(delta / Q) / np.log(1 - eps))
    tab = {}
    for Q in (10, 50):
        for eps in (0.1, 0.02):
            for delta in (0.05,):
                tab[f"Q={Q},eps={eps},delta={delta}"] = {"max(Q,.)": float(J_bound(Q, eps, delta)),
                                                         "log term": float(np.log(delta / Q) / np.log(1 - eps)),
                                                         "max picks Q?": bool(Q > np.log(delta / Q) / np.log(1 - eps))}
    out["a_S34_numbers"] = tab
    # 모든 셀의 질량 >= eps 이면 Q eps <= 1 이다. 그때 로그 항이 항상 Q 보다 큰가
    bad_all = 0; bad_small = 0; n_small = 0
    for _ in range(20000):
        Q = int(rng.integers(2, 200)); eps = rng.uniform(1e-4, 1.0 / Q); delta = rng.uniform(1e-4, 0.9)
        below = np.log(delta / Q) / np.log(1 - eps) < Q
        bad_all += below
        if delta <= 0.1:
            n_small += 1; bad_small += below
    out["a_log_term_below_Q_count_delta_in(1e-4,0.9)"] = int(bad_all)
    out["a_log_term_below_Q_count_delta<=0.1"] = [int(bad_small), n_small]
    # 몬테카를로: 셀 질량이 모두 >= eps 인 분포에서 J 개 표본이 모든 셀을 덮을 확률 >= 1 - delta ?
    Q, eps, delta = 20, 0.02, 0.05
    J = int(np.ceil(J_bound(Q, eps, delta)))
    base = np.full(Q, eps); rest = 1 - base.sum(); base += rest * rng.dirichlet(np.ones(Q))
    trials = 4000; cover = 0
    for _ in range(trials):
        cover += len(set(rng.choice(Q, size=J, p=base))) == Q
    out["b_cover_probability_all_cells_massge_eps"] = {"Q": Q, "eps": eps, "delta": delta, "J": J, "empirical_cover": cover / trials, "required": 1 - delta}
    # 질량이 eps 보다 작은 셀이 있으면 같은 J 에서 놓칠 확률이 delta 를 넘는다 ("도달 불가능" 판정의 의미)
    p = base.copy(); p[0] = eps / 10; p = p / p.sum()
    miss0 = 0
    for _ in range(trials):
        miss0 += 0 not in set(rng.choice(Q, size=J, p=p))
    out["c_rare_cell_missed_probability"] = {"cell_mass": float(p[0]), "J": J, "P(cell never sampled)": miss0 / trials, "delta": delta}
    # 개입 표본 분포가 도달 가능 집합의 일부만 지지하면 (질량 0) 추정은 영원히 그 셀을 못 본다
    p2 = base.copy(); p2[0] = 0.0; p2 /= p2.sum()
    out["d_zero_mass_cell_never_sampled_with_J=10000"] = bool(0 not in set(rng.choice(Q, size=10000, p=p2)))
    # (S36) 형태 확인: 질량 lam 인 컨텍스트 집합이 J0 개 표본에 한 번이라도 걸릴 확률 1 - (1-lam)^J0
    lam, omega, delta = 0.1, 0.5, 0.05
    J0 = np.log(omega * delta) / np.log(1 - lam)
    out["e_S36_J0_for_lam=0.1,omega=0.5,delta=0.05"] = float(J0)
    out["e_S36_hit_probability_at_J0"] = float(1 - (1 - lam) ** np.ceil(J0))
    out["e_S36_1-omega*delta"] = float(1 - omega * delta)
    R["K6"] = out


# ---------------------------------------------------------------- K7
def k7():
    """생성 축 (S31): 상태 s_{k+1} = s_k + u_k (완전 구동), 비용 1/2 sum u^2 + 1/2 (s_K - x*)^2 의 폐루프 해와 비교."""
    out = {}
    K = 10; x_star = 3.0; s0 = 0.0
    # 동적계획법 (스칼라 LQ): V_k(s) = 0.5 c_k (s - x*)^2
    c = np.zeros(K + 1); c[K] = 1.0
    gains = np.zeros(K)
    for k in range(K - 1, -1, -1):
        c[k] = c[k + 1] / (1 + c[k + 1])
        gains[k] = c[k + 1] / (1 + c[k + 1])
    closed = np.array([1.0 / (1 + K - k) for k in range(K)])
    out["a_dp_gain_vs_closed_form_1/(1+K-k)_max_abs_err"] = float(np.abs(gains - closed).max())
    # 폐루프 궤적과 u* = -grad V 부호 확인
    s = s0; us = []
    for k in range(K):
        u = gains[k] * (x_star - s); us.append(u); s += u
    cost_closed = 0.5 * sum(u * u for u in us) + 0.5 * (s - x_star) ** 2
    # 한 번에 보정하는 충격적 개루프(k = 0 에서 전부), 마지막에 전부, 균등 분할과 비교 (보정 총량을 최적화)
    def cost_impulse(frac):
        d = frac * (x_star - s0)
        return 0.5 * d * d + 0.5 * (x_star - s0 - d) ** 2
    from scipy.optimize import minimize_scalar
    best = minimize_scalar(cost_impulse, bounds=(0, 1), method="bounded")
    out["b_closed_loop_cost"] = float(cost_closed)
    out["b_best_single_impulse_cost"] = float(best.fun)
    out["b_terminal_only_no_control_cost"] = float(0.5 * (x_star - s0) ** 2)
    out["b_final_state_closed_loop"] = float(s)
    # 잡음이 있을 때 폐루프(상태 피드백) 대 개루프(계획된 u 열 그대로)의 종단 오차
    rng = np.random.default_rng(6)
    n = 20000; sig = 0.3
    sc = np.full(n, s0); so = np.full(n, s0)
    plan = []; sp = s0
    for k in range(K):
        u = gains[k] * (x_star - sp); plan.append(u); sp += u
    for k in range(K):
        w = rng.normal(size=n) * sig
        sc = sc + gains[k] * (x_star - sc) + w
        so = so + plan[k] + w
    out["c_noisy_terminal_rmse_closed_loop"] = float(np.sqrt(np.mean((sc - x_star) ** 2)))
    out["c_noisy_terminal_rmse_open_loop"] = float(np.sqrt(np.mean((so - x_star) ** 2)))
    R["K7"] = out


if __name__ == "__main__":
    for name, fn in [("K1", k1), ("K2", k2), ("K3", k3), ("K4", k4), ("K5", k5), ("K6", k6), ("K7", k7)]:
        t0 = time.time(); fn(); R[name]["_seconds"] = round(time.time() - t0, 1)
        print(name, R[name]["_seconds"], "s")
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("wrote", OUT)
