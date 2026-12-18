"""토이 2: 명시적 시간 적분의 안정 한계, 암시적 한 걸음의 수반(adjoint) 기울기, 시간에 걸친 역전파 비용.

논문의 세 가지 주장을 작은 2D Allen-Cahn(유한차분, 가장자리 복제 경계)으로 확인한다. JAX는 쓰지 않는다.
  A) 명시적 Euler의 안정 시간 간격은 h^2에 비례한다 (Sec. 2.2, 3.2). 격자를 두 배로 세밀하게 하면 걸음 수가 4배.
  B) 암시적(backward Euler, Newton) 한 걸음의 수반 기울기를 손으로 쓰고(Supp. Note 2의 식 II.5-II.6 형태),
     중심차분(FDM)과 비교한다 (Table 1과 같은 설정: 5 단계, dt = 1, 목적 = 노드 값의 합, theta = (M 배수, kappa 배수) = (1, 2)).
     FDM 간격 h를 바꿔 FDM 자체의 오차가 어떻게 변하는지 본다.
  C) 명시적 Euler 전체를 torch 자동미분(역전파)으로 미분할 때 시간과 저장 공간이 걸음 수에 비례해 늘어난다 (Sec. 1, 3.2).

실행: python3 analysis/toy_stability_adjoint.py   (약 1분, 결과는 analysis/toy_stability_adjoint_results.json)
"""
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
M0, KAPPA, L = 1.0, 2.0, 100.0


def initial_condition(n):
    centers = np.array([[0.1, 0.3], [0.8, 0.7], [0.5, 0.2], [0.4, 0.4], [0.3, 0.9], [0.8, 0.1],
                        [0.9, 0.5], [0.0, 0.1], [0.1, 0.6], [0.5, 0.6], [1.0, 1.0], [0.7, 0.95]]) * L
    rads = np.array([12., 14., 19., 16., 11., 12., 17., 15., 20., 10., 11., 14.])
    x = np.linspace(0, L, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    tot = np.zeros((n, n))
    for c, r in zip(centers, rads):
        tot += 0.5 * (1 - np.tanh((np.hypot(X - c[0], Y - c[1]) - r) / 1.5))
    return np.minimum(tot, 1.0)


def laplacian_matrix(n):
    """n x n 노드, 가장자리 복제(Neumann) 5점 라플라시안 (희소 행렬)."""
    h = L / (n - 1)
    d = np.full(n, -2.0)
    d[0] = d[-1] = -1.0
    T = sp.diags([np.ones(n - 1), d, np.ones(n - 1)], [-1, 0, 1])
    I = sp.identity(n)
    return (sp.kron(T, I) + sp.kron(I, T)).tocsc() / (h * h)


def fprime(u):
    return 4 * u * (u - 1) * (u - 0.5)


def fsecond(u):
    return 12 * u * u - 12 * u + 2


# ---------------------------------------------------------------- A) 안정 한계
def explicit_unstable(u0, lap, dt, steps=3000):
    u = u0.copy() + 0.05 * np.random.default_rng(0).standard_normal(u0.shape)
    for _ in range(steps):
        u = u - dt * M0 * (fprime(u) - KAPPA * (lap @ u))
        if not np.isfinite(u).all() or np.abs(u).max() > 10:
            return True
    return False


def part_a():
    out = {}
    for n in (32, 64, 128):
        lap = laplacian_matrix(n)
        u0 = initial_condition(n).ravel()
        h = L / (n - 1)
        lo, hi = 1e-6, 10.0
        for _ in range(30):
            mid = np.sqrt(lo * hi)
            if explicit_unstable(u0, lap, mid):
                hi = mid
            else:
                lo = mid
        pred = h * h / (4 * M0 * KAPPA)
        out[str(n)] = {"h": h, "dt_max_measured": lo, "dt_pred_h2_over_4Mk": pred, "ratio": lo / pred}
    # 외삽: 2048 x 2048 (논문 Fig. 3a의 가장 큰 격자), 총 시간 T = 50 (공식 코드 암시적 기본값 t_OFF=5.0 * ... 가 아니라 가정값)
    h = L / 2047
    out["extrapolation_2048"] = {"h": h, "dt_max_pred": h * h / (4 * M0 * KAPPA),
                                 "steps_for_T50": 50 / (h * h / (4 * M0 * KAPPA)),
                                 "note": "T = 50은 암시적 dt=1, 50 단계와 같은 물리 시간이라는 가정(논문에 없음)"}
    return out


# ---------------------------------------------------------------- B) 수반 기울기
class ImplicitAC:
    def __init__(self, n, dt, nsteps):
        self.n, self.dt, self.nsteps = n, dt, nsteps
        self.lap = laplacian_matrix(n)
        self.u0 = initial_condition(n).ravel()

    def residual(self, u, uold, th):
        return (u - uold) / self.dt + M0 * th[0] * (fprime(u) - KAPPA * th[1] * (self.lap @ u))

    def jac(self, u, th):
        N = u.size
        return (sp.identity(N) / self.dt + M0 * th[0] * (sp.diags(fsecond(u)) - KAPPA * th[1] * self.lap)).tocsc()

    def newton(self, uold, th, tol=1e-12):
        u = uold.copy()
        for it in range(30):
            r = self.residual(u, uold, th)
            if np.linalg.norm(r) < tol:
                break
            u = u - spla.spsolve(self.jac(u, th), r)
        return u

    def forward(self, th):
        traj = [self.u0]
        u = self.u0
        for _ in range(self.nsteps):
            u = self.newton(u, th)
            traj.append(u)
        return traj

    def objective(self, th):
        return float(self.forward(th)[-1].sum())

    def adjoint_grad(self, th):
        traj = self.forward(th)
        g = np.zeros(2)
        v = np.ones_like(traj[-1])  # d(sum u_N)/du_N
        for k in range(self.nsteps, 0, -1):
            u, uold = traj[k], traj[k - 1]
            J = self.jac(u, th)
            lam = spla.spsolve(J.T.tocsc(), v)  # J^T lam = v
            dR_dth1 = M0 * (fprime(u) - KAPPA * th[1] * (self.lap @ u))
            dR_dth2 = -M0 * th[0] * KAPPA * (self.lap @ u)
            g += -np.array([lam @ dR_dth1, lam @ dR_dth2])
            v = lam / self.dt  # dR/duold = -I/dt  ->  -lam^T (-I/dt)
        return g


def part_b():
    prob = ImplicitAC(64, dt=1.0, nsteps=5)
    th = np.array([1.0, 2.0])
    t0 = time.time()
    g_ad = prob.adjoint_grad(th)
    t_ad = time.time() - t0
    out = {"theta": th.tolist(), "adjoint_grad": g_ad.tolist(), "adjoint_time_s": t_ad, "fd": {}}
    for hh in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        g_fd = np.zeros(2)
        for i in range(2):
            e = np.zeros(2)
            e[i] = hh
            g_fd[i] = (prob.objective(th + e) - prob.objective(th - e)) / (2 * hh)
        rel = np.abs(g_fd - g_ad) / np.abs(g_ad)
        out["fd"][f"{hh:g}"] = {"grad": g_fd.tolist(), "rel_diff": rel.tolist(), "rel_diff_permille": (1e3 * rel).tolist()}
    return out


# ---------------------------------------------------------------- C) 역전파 비용
def part_c():
    import torch
    torch.set_num_threads(2)
    n = 64
    h = L / (n - 1)
    dt = 0.4 * h * h / (4 * M0 * KAPPA * 2.0)  # theta2 = 2 이므로 kappa 유효값은 2배
    u0 = torch.tensor(initial_condition(n), dtype=torch.float64)

    def run(K, th):
        u = u0
        for _ in range(K):
            p = torch.nn.functional.pad(u[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * u) / (h * h)
            u = u - dt * M0 * th[0] * (4 * u * (u - 1) * (u - 0.5) - KAPPA * th[1] * lap)
        return u.sum()

    out = {"n": n, "dt": dt, "rows": {}}
    for K in (100, 200, 400, 800):
        th = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
        saved = {"bytes": 0, "n": 0}

        def pack(t):
            saved["bytes"] += t.element_size() * t.nelement()
            saved["n"] += 1
            return t

        t0 = time.time()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            obj = run(K, th)
        t_fwd = time.time() - t0
        t0 = time.time()
        obj.backward()
        t_bwd = time.time() - t0
        # FD 검사 (중심차분 h=1e-5)
        fd = []
        for i in range(2):
            e = torch.zeros(2, dtype=torch.float64)
            e[i] = 1e-5
            with torch.no_grad():
                fd.append(float((run(K, th.detach() + e) - run(K, th.detach() - e)) / 2e-5))
        ad = th.grad.numpy()
        out["rows"][str(K)] = {"fwd_s": t_fwd, "bwd_s": t_bwd,
                               "saved_tensors_MB": saved["bytes"] / 1e6, "saved_tensor_count": saved["n"],
                               "saved_bytes_per_step": saved["bytes"] / K,
                               "ad": ad.tolist(), "fd": fd,
                               "rel_diff_ad_fd": (np.abs(np.array(fd) - ad) / np.abs(ad)).tolist()}
    # 외삽: 2048^2 노드, 500,000 걸음. 측정된 걸음당 저장 텐서(상태 크기의 약 7배)를 그대로 가정한 값
    per_state = 8 * 2048 * 2048
    ratio = out["rows"]["800"]["saved_bytes_per_step"] / (8 * n * n)
    out["extrapolation"] = {"saved_tensors_per_step_in_state_units_measured": ratio,
                            "bytes_per_state_2048": per_state, "steps": 500000,
                            "tape_TB_if_same_ratio": ratio * per_state * 500000 / 1e12,
                            "tape_TB_if_one_state_per_step": per_state * 500000 / 1e12,
                            "note": "토이(torch 자동미분)의 저장량을 그대로 외삽한 값이다. JAX의 XLA 컴파일은 저장 텐서를 줄일 수 있고, "
                                    "체크포인팅(재계산)이나 암시적 수반을 쓰면 크게 줄어든다. 논문의 요점(긴 명시적 궤적은 역전파에 부담)의 크기 감각용."}
    return out


def main():
    t0 = time.time()
    res = {"A_stability": part_a(), "B_adjoint_vs_fd": part_b(), "C_reverse_mode_cost": part_c()}
    res["elapsed_s"] = time.time() - t0
    (HERE / "toy_stability_adjoint_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
