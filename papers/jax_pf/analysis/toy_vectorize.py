"""토이 1: 명시적 Allen-Cahn 한 걸음을 "파이썬 반복문"과 "배열 연산"으로 쓸 때의 속도 차이.

논문(Sec. 2.4, 3.2)은 JAX-PF가 요소·적분점·위상장 변수를 한꺼번에 배열로 처리해(jax.vmap) GPU를 채운다고 말한다.
JAX는 설치하지 않았으므로 같은 아이디어를 numpy와 torch(CPU, 가능하면 MPS)로 보인다. 유한차분 5점 라플라시안(논문은 유한요소).

  1) 반복문 대 배열 연산 (N = 32, 64)
  2) 격자 크기에 따른 한 걸음 시간 (numpy, torch CPU, torch MPS float32). 작은 격자에서는 호출 비용이 지배한다.
  3) 위상장 변수 개수 n (6, 20)에 대한 반복문 대 배열 연산 (grain growth형 결합 Allen-Cahn, numpy와 MPS)

실행: python3 analysis/toy_vectorize.py   (약 1분, 결과는 analysis/toy_vectorize_results.json)
"""
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M0, KAPPA, L = 1.0, 2.0, 100.0


def initial_condition(n):
    """공식 코드의 12개 핵 초기 조건(중심과 반지름)을 n x n 격자에 놓는다."""
    centers = np.array([[0.1, 0.3], [0.8, 0.7], [0.5, 0.2], [0.4, 0.4], [0.3, 0.9], [0.8, 0.1],
                        [0.9, 0.5], [0.0, 0.1], [0.1, 0.6], [0.5, 0.6], [1.0, 1.0], [0.7, 0.95]]) * L
    rads = np.array([12., 14., 19., 16., 11., 12., 17., 15., 20., 10., 11., 14.])
    x = np.linspace(0, L, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    tot = np.zeros((n, n))
    for c, r in zip(centers, rads):
        d = np.hypot(X - c[0], Y - c[1])
        tot += 0.5 * (1 - np.tanh((d - r) / 1.5))
    return np.minimum(tot, 1.0)


def dt_stable(n):
    h = L / (n - 1)
    return 0.8 * h * h / (4 * M0 * KAPPA)  # 5점 라플라시안의 안정 한계 h^2/(4 M kappa)의 80%


def step_loop(u, dt, h):
    """이중 for 반복문 (Neumann: 가장자리 복제)."""
    n = u.shape[0]
    out = np.empty_like(u)
    for i in range(n):
        for j in range(n):
            c = u[i, j]
            up = u[max(i - 1, 0), j]
            dn = u[min(i + 1, n - 1), j]
            lf = u[i, max(j - 1, 0)]
            rt = u[i, min(j + 1, n - 1)]
            lap = (up + dn + lf + rt - 4 * c) / (h * h)
            out[i, j] = c - dt * M0 * (4 * c * (c - 1) * (c - 0.5) - KAPPA * lap)
    return out


def step_vec(u, dt, h):
    p = np.pad(u, 1, mode="edge")
    lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * u) / (h * h)
    return u - dt * M0 * (4 * u * (u - 1) * (u - 0.5) - KAPPA * lap)


def timeit(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def part1():
    res = {}
    for n in (32, 64):
        u0 = initial_condition(n)
        h = L / (n - 1)
        dt = dt_stable(n)
        a = step_loop(u0, dt, h)
        b = step_vec(u0, dt, h)
        t_loop = timeit(lambda: step_loop(u0, dt, h), 5)
        t_vec = timeit(lambda: step_vec(u0, dt, h), 200)
        res[str(n)] = {"loop_ms": 1e3 * t_loop, "vec_ms": 1e3 * t_vec, "ratio": t_loop / t_vec,
                       "max_abs_diff": float(np.abs(a - b).max())}
    return res


def part2():
    import torch
    torch.set_num_threads(2)
    out = {}
    has_mps = torch.backends.mps.is_available()
    sizes = [64, 128, 256, 512, 1024, 2048]
    for n in sizes:
        u0 = initial_condition(n)
        h = L / (n - 1)
        dt = dt_stable(n)
        row = {}
        reps = 200 if n <= 256 else 40
        row["numpy_ms"] = 1e3 * timeit(lambda: step_vec(u0, dt, h), reps)

        ut = torch.tensor(u0, dtype=torch.float64)

        def tstep(u):
            p = torch.nn.functional.pad(u[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * u) / (h * h)
            return u - dt * M0 * (4 * u * (u - 1) * (u - 0.5) - KAPPA * lap)

        row["torch_cpu_f64_ms"] = 1e3 * timeit(lambda: tstep(ut), reps)
        if has_mps:
            um = torch.tensor(u0, dtype=torch.float32, device="mps")

            def mstep():
                nonlocal um
                um = tstep(um)

            for _ in range(5):
                mstep()
            torch.mps.synchronize()
            t0 = time.perf_counter()
            r = 100 if n <= 1024 else 40
            for _ in range(r):
                mstep()
            torch.mps.synchronize()
            row["torch_mps_f32_ms"] = 1e3 * (time.perf_counter() - t0) / r
        row["ns_per_dof_step_numpy"] = row["numpy_ms"] * 1e6 / (n * n)
        out[str(n)] = row
    out["mps_available"] = bool(has_mps)
    return out


def grain_step_loop(eta, dt, h, gamma=1.5):
    n = eta.shape[0]
    s2 = (eta ** 2).sum(axis=0)
    new = np.empty_like(eta)
    for i in range(n):
        u = eta[i]
        p = np.pad(u, 1, mode="edge")
        lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * u) / (h * h)
        others = s2 - u * u
        new[i] = u - dt * M0 * (-u + u ** 3 + 2 * gamma * u * others - KAPPA * lap)
    return new


def grain_step_vec(eta, dt, h, gamma=1.5):
    s2 = (eta ** 2).sum(axis=0)
    p = np.pad(eta, ((0, 0), (1, 1), (1, 1)), mode="edge")
    lap = (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4 * eta) / (h * h)
    others = s2[None] - eta ** 2
    return eta - dt * M0 * (-eta + eta ** 3 + 2 * gamma * eta * others - KAPPA * lap)


def torch_grain_loop(eta, dt, h, gamma=1.5):
    import torch
    s2 = (eta ** 2).sum(dim=0)
    outs = []
    for i in range(eta.shape[0]):
        u = eta[i]
        p = torch.nn.functional.pad(u[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * u) / (h * h)
        outs.append(u - dt * M0 * (-u + u ** 3 + 2 * gamma * u * (s2 - u * u) - KAPPA * lap))
    return torch.stack(outs)


def torch_grain_vec(eta, dt, h, gamma=1.5):
    import torch
    s2 = (eta ** 2).sum(dim=0)
    p = torch.nn.functional.pad(eta[None], (1, 1, 1, 1), mode="replicate")[0]
    lap = (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4 * eta) / (h * h)
    return eta - dt * M0 * (-eta + eta ** 3 + 2 * gamma * eta * (s2[None] - eta ** 2) - KAPPA * lap)


def part3():
    import torch
    torch.set_num_threads(2)
    out = {}
    rng = np.random.default_rng(0)
    for n in (32, 128):
        h = L / (n - 1)
        dt = 0.5 * h * h / (4 * M0 * KAPPA)
        for ng in (6, 20):
            eta = rng.random((ng, n, n)) * 0.1
            a = grain_step_loop(eta, dt, h)
            b = grain_step_vec(eta, dt, h)
            t_loop = timeit(lambda: grain_step_loop(eta, dt, h), 30)
            t_vec = timeit(lambda: grain_step_vec(eta, dt, h), 30)
            row = {"numpy_loop_ms": 1e3 * t_loop, "numpy_vec_ms": 1e3 * t_vec, "numpy_ratio": t_loop / t_vec,
                   "max_abs_diff": float(np.abs(a - b).max())}
            if torch.backends.mps.is_available():
                em = torch.tensor(eta, dtype=torch.float32, device="mps")
                for fn, key in ((torch_grain_loop, "mps_loop_ms"), (torch_grain_vec, "mps_vec_ms")):
                    for _ in range(5):
                        fn(em, dt, h)
                    torch.mps.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(100):
                        fn(em, dt, h)
                    torch.mps.synchronize()
                    row[key] = 1e3 * (time.perf_counter() - t0) / 100
                row["mps_ratio"] = row["mps_loop_ms"] / row["mps_vec_ms"]
            out[f"N{n}_n{ng}"] = row
    return out


def main():
    t0 = time.time()
    res = {"part1_loop_vs_vec": part1()}
    res["part2_step_time_vs_size"] = part2()
    res["part3_order_parameters"] = part3()
    res["elapsed_s"] = time.time() - t0
    (HERE / "toy_vectorize_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
