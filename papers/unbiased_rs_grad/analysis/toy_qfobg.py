"""토이 T6: 볼록 다면체 지지 함수의 평활 헤시안. 식 (15), (20), (21)로 만든 QFoBG를 ZoBG와 견준다 (numpy, scipy, 1분 안팎).

σ_A(x) = max_i <v_i, x>,  ∇σ_A = 최대인 꼭짓점(조각마다 상수) -> 고전 헤시안은 0 (FoBG는 항상 0).
식 (15): H(x) = Σ_{모서리 (i,j)} (v_i - v_j)(v_i - v_j)^T/‖v_i - v_j‖ · I_ij(x),  I_ij(x) = ∫_{Σ_ij} p_σ(z - x) dξ(z)
보조정리 2: Σ_ij = cone(m1, m2) (모서리를 낀 두 면의 바깥 법선). 식 (20)의 극좌표, 식 (21)의 반지름 방향 닫힌 식,
각도 방향은 가우스–르장드르 q점. 같은 평면에 있는 삼각형 사이의 모서리는 보조정리 1(ii)에 따라 뺀다.
ZoBG: H ≈ (1/M) Σ (∇σ_A(x+ω) - ∇σ_A(x-ω)) ω^T / (2σ²)  (반대 표본).
다면체: 정육면체(K = 8), 단위 구 위 무작위 점 64개와 700개의 볼록 껍질. x는 무작위 단위 벡터. σ = 0.05, 0.2
(논문 §4.1은 σ 값을 적지 않아 우리가 정함).
검사: (21) 대 수치 적분, q에 따른 수렴(기준 q = 64), ZoBG 오차의 M 의존성, 상대 오차 1e-2에 필요한 표본 수, 대칭·양의 준정부호.
시간은 numpy 구현의 참고값이고 논문의 C++ 계열 구현과 견주지 않는다.
시드: numpy default_rng(20261218). 실행: python3 analysis/toy_qfobg.py -> analysis/toy_qfobg_results.json
"""
import json
import os
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
from scipy.integrate import quad
from scipy.spatial import ConvexHull
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
SEED = 20261218


def edges_with_normals(V):
    hull = ConvexHull(V)
    em = {}
    for t, tri in enumerate(hull.simplices):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            em.setdefault((min(a, b), max(a, b)), []).append(t)
    E = []
    skipped = 0
    for (i, j), ts in em.items():
        m1, m2 = hull.equations[ts[0], :3], hull.equations[ts[1], :3]
        if np.dot(m1, m2) > 1 - 1e-10:          # 같은 평면의 두 삼각형 -> A의 모서리가 아님
            skipped += 1
            continue
        E.append((i, j, m1, m2))
    return hull, E, skipped


def radial_closed(u, x, sig):
    """식 (21): ∫_0^∞ p_σ(s u - x) s ds."""
    a = u @ x
    r2 = x @ x - a ** 2
    return (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r2 / (2 * sig ** 2)) * (sig ** 2 * np.exp(-a ** 2 / (2 * sig ** 2))
                                                                            + a * sig * np.sqrt(2 * np.pi) * ndtr(a / sig))


def radial_numeric(u, x, sig):
    g = lambda s: (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-np.sum((s * u - x) ** 2) / (2 * sig ** 2)) * s
    return quad(g, 0, np.inf, epsabs=0, epsrel=1e-12, limit=200)[0]


def qfobg(V, E, x, sig, q):
    nodes, wts = np.polynomial.legendre.leggauss(q)
    H = np.zeros((3, 3))
    for i, j, m1, m2 in E:
        e1 = m1
        e2 = m2 - (m2 @ m1) * m1
        e2 /= np.linalg.norm(e2)
        th = np.arccos(np.clip(m1 @ m2, -1, 1))
        t = 0.5 * th * (nodes + 1)
        U = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
        a = U @ x
        r2 = x @ x - a ** 2
        R = (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r2 / (2 * sig ** 2)) * (sig ** 2 * np.exp(-a ** 2 / (2 * sig ** 2))
                                                                             + a * sig * np.sqrt(2 * np.pi) * ndtr(a / sig))
        I = 0.5 * th * np.sum(wts * R)
        dv = V[i] - V[j]
        H += np.outer(dv, dv) / np.linalg.norm(dv) * I
    return H


def zobg(V, x, sig, M, rng, chunk=50000):
    H = np.zeros((3, 3))
    done = 0
    while done < M:
        m = min(chunk, M - done)
        w = sig * rng.standard_normal((m, 3))
        gp = V[np.argmax((x + w) @ V.T, axis=1)]
        gm = V[np.argmax((x - w) @ V.T, axis=1)]
        H += ((gp - gm)[:, :, None] * w[:, None, :]).sum(0) / (2 * sig ** 2)
        done += m
    return H / M


def sphere_points(n, rng):
    p = rng.standard_normal((n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    shapes = {"cube_K8": np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float),
              "sphere_K64": sphere_points(64, rng), "sphere_K700": sphere_points(700, rng)}
    res = {"seed": SEED, "sigmas": [0.05, 0.2], "shapes": {}}
    # (21) 확인
    chk = []
    for _ in range(20):
        u = sphere_points(1, rng)[0]
        x = sphere_points(1, rng)[0]
        for sig in (0.05, 0.2, 1.0):
            c, n = radial_closed(u, x, sig), radial_numeric(u, x, sig)
            chk.append(abs(c - n) / max(abs(n), 1e-300))
    res["eq21_max_rel_err"] = float(max(chk))
    for name, V in shapes.items():
        hull, E, skipped = edges_with_normals(V)
        out = {"n_vertices_hull": int(len(hull.vertices)), "n_edges_used": len(E), "n_coplanar_edges_skipped": skipped,
               "n_facets_triangles": int(len(hull.simplices)), "cases": []}
        Vh = V
        for sig in (0.05, 0.2):
            x = sphere_points(1, rng)[0]
            Href = qfobg(Vh, E, x, sig, 64)
            nref = np.linalg.norm(Href)
            conv = {}
            for q in (1, 2, 4, 8, 16, 32):
                conv[str(q)] = float(np.linalg.norm(qfobg(Vh, E, x, sig, q) - Href) / nref)
            ts = time.perf_counter()
            reps = 20
            for _ in range(reps):
                qfobg(Vh, E, x, sig, 8)
            t_q = (time.perf_counter() - ts) / reps
            zo = {}
            for M in (10 ** 4, 10 ** 5, 10 ** 6):
                ts = time.perf_counter()
                Hz = zobg(Vh, x, sig, M, rng)
                zo[str(M)] = {"rel_err": float(np.linalg.norm(Hz - Href) / nref), "sec": time.perf_counter() - ts}
            e6 = zo[str(10 ** 6)]["rel_err"]
            ev = np.linalg.eigvalsh((Href + Href.T) / 2)
            out["cases"].append({"sigma": sig, "x": x.tolist(), "H_ref_frob": float(nref), "H_ref_eigs": ev.tolist(),
                                 "H_ref_asym": float(np.linalg.norm(Href - Href.T) / nref),
                                 "qfobg_rel_err_vs_q": conv, "qfobg_numpy_sec_q8": t_q, "zobg": zo,
                                 "zobg_M_needed_for_1e-2_from_M1e6": float(1e6 * (e6 / 1e-2) ** 2)})
        res["shapes"][name] = out
    res["runtime_sec"] = round(time.time() - t0, 1)
    (HERE / "toy_qfobg_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("runtime", res["runtime_sec"], "eq21 max rel err", res["eq21_max_rel_err"])
    for name, o in res["shapes"].items():
        print(name, "hull verts", o["n_vertices_hull"], "edges", o["n_edges_used"], "skipped coplanar", o["n_coplanar_edges_skipped"])
        for c in o["cases"]:
            print("  σ", c["sigma"], "|H|", round(c["H_ref_frob"], 4), "eigs", np.round(c["H_ref_eigs"], 4), "asym", c["H_ref_asym"])
            print("   q conv", {k: f"{v:.2e}" for k, v in c["qfobg_rel_err_vs_q"].items()}, "numpy q8 sec", f'{c["qfobg_numpy_sec_q8"]:.2e}')
            print("   zobg", {k: (f'{v["rel_err"]:.2e}', f'{v["sec"]:.2f}s') for k, v in c["zobg"].items()}, "M for 1e-2", f'{c["zobg_M_needed_for_1e-2_from_M1e6"]:.3g}')


if __name__ == "__main__":
    main()
