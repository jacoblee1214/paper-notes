"""토이 T1–T4: 짝 없는 분포 맞추기의 게이지 자유도 (정리 1, 따름정리 1.2를 작게 시험).

두 "골격" A, B가 같은 2차원 잠재 z ~ N(0, I)에서 나온 동작을 만든다고 둔다.
  x_A = M_A z (+ 잡음),  x_B = M_B z (+ 잡음)   (선형),   또는 tanh 항을 더한 비선형판.
같은 z가 참 대응이므로 참 리타게팅 사상은 T* = (x_B의 생성) o (x_A의 역)이다.
짝 없는 목적(골격별 재구성 + 골격별 잠재 주변분포를 N(0, I)에 맞추는 항)의 해는 E_s = R_s W_s
(W_s는 화이트닝)이고, 사상은 T_R = W_B^-1 R W_A가 된다.

T1  목적 함수 값이 회전각에 따라 바뀌는가 (등방 사전분포) / 사상 오차와 SIF는 어떻게 바뀌는가
T2  비등방 사전분포 N(0, diag(1, 0.25))에서 남는 게이지 (이산 원소만 남는지)
T3  O(d)보다 큰 게이지: 반경에 따라 도는 '소용돌이' 사상 g(z) = R(alpha |z|^2) z도 N(0, I)를 보존한다.
    이런 원소는 거리를 바꾸므로 SIF가 일부를 잡는다.
T4  참 짝 k개로 상대 회전을 고르면(직교 프로크루스테스) 사상 오차가 어떻게 줄어드는가 (d = 2, 32)

SIF는 논문 식 (4)의 정의대로 원본 쌍 거리와 출력 쌍 거리의 피어슨 상관(세 점 triple)을 쓰고,
한쪽 거리가 상수면 0으로 둔다(공식 sif/score.py와 같은 규칙). 거리는 유클리드 거리다.
실행: python3 analysis/toy_gauge.py   (numpy, 약 5초)
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_gauge_results.json"
SEED = 0


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def sqrtm_psd(c):
    w, v = np.linalg.eigh(c)
    return v @ np.diag(np.sqrt(w)) @ v.T


def inv_sqrtm_psd(c):
    w, v = np.linalg.eigh(c)
    return v @ np.diag(1 / np.sqrt(w)) @ v.T


def gauss_kl_to(cov, prior):
    """KL(N(0, cov) || N(0, prior))."""
    d = cov.shape[0]
    pi = np.linalg.inv(prior)
    return 0.5 * (np.trace(pi @ cov) - d + np.log(np.linalg.det(prior) / np.linalg.det(cov)))


def sif_triples(src, out, triples):
    """triple마다 세 쌍 거리의 피어슨 상관, 평균. 한쪽이 상수면 0."""
    vals = []
    for t in triples:
        a, b = src[t], out[t]
        ds = np.array([np.linalg.norm(a[i] - a[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
        do = np.array([np.linalg.norm(b[i] - b[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
        if ds.std() < 1e-12 or do.std() < 1e-12:
            vals.append(0.0)
        else:
            vals.append(np.corrcoef(ds, do)[0, 1])
    return float(np.mean(vals))


def make_triples(rng, z, n, spread=0.35):
    """잠재 공간에서 가까운 세 점을 triple로: 같은 동작 안의 서로 다른 클립 세 개를 흉내 낸다."""
    centers = rng.standard_normal((n, 2))
    pts = centers[:, None, :] + spread * rng.standard_normal((n, 3, 2))
    return pts.reshape(-1, 2), np.arange(3 * n).reshape(n, 3)


def t1_isotropic(rng):
    M_A = np.array([[1.4, 0.3], [-0.2, 0.7]])
    M_B = np.array([[0.6, -0.5], [0.4, 1.2]])
    gen = {
        "linear": (lambda z: z @ M_A.T, lambda z: z @ M_B.T),
        "nonlinear": (lambda z: z @ M_A.T + 0.3 * np.tanh(z @ M_A.T) ** 3,
                      lambda z: z @ M_B.T + 0.3 * np.tanh(z[:, ::-1] * 1.5)),
        "isometric": (lambda z: 1.3 * z @ rot(0.4).T, lambda z: 0.8 * z @ rot(-1.1).T),
    }
    out = {}
    z_train = rng.standard_normal((20000, 2))
    z_eval, triples = make_triples(rng, None, 600)
    for name, (fa, fb) in gen.items():
        xa, xb = fa(z_train), fb(z_train)
        # 짝 없는 학습: A와 B를 서로 다른 표본으로(같은 z를 쓰지 않음)
        xb_unpaired = fb(rng.standard_normal((20000, 2)))
        Wa = inv_sqrtm_psd(np.cov(xa.T))
        Wb = inv_sqrtm_psd(np.cov(xb_unpaired.T))
        Db = sqrtm_psd(np.cov(xb_unpaired.T))
        thetas = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        losses, errs, sifs = [], [], []
        src_eval = fa(z_eval)
        true_out = fb(z_eval)
        for refl in (False, True):
            for t in thetas:
                R = rot(t) @ (np.diag([1, -1]) if refl else np.eye(2))
                # 목적: 골격별 재구성(선형 화이트닝은 역이 있어 0) + KL(잠재 주변분포 || N(0, I))
                la = gauss_kl_to(np.cov((xa @ Wa.T).T), np.eye(2))
                lb = gauss_kl_to(np.cov((xb_unpaired @ Wb.T @ R.T).T), np.eye(2))
                losses.append(la + lb)
                pred = (src_eval @ Wa.T) @ R.T @ Db.T  # T_R = D_B R W_A (선형 디코더)
                errs.append(float(np.mean(np.sum((pred - true_out) ** 2, 1)) / np.mean(np.sum(true_out ** 2, 1))))
                sifs.append(sif_triples(src_eval, pred, triples))
        errs, sifs, losses = np.array(errs), np.array(sifs), np.array(losses)
        best = int(np.argmin(errs))
        worst = int(np.argmax(errs))
        out[name] = {
            "loss_range": [float(losses.min()), float(losses.max())],
            "loss_spread": float(losses.max() - losses.min()),
            "map_rel_err_min": float(errs.min()), "map_rel_err_max": float(errs.max()),
            "map_rel_err_median": float(np.median(errs)),
            "sif_true_map": sif_triples(src_eval, true_out, triples),
            "sif_best_gauge": float(sifs[best]), "sif_worst_gauge": float(sifs[worst]),
            "sif_min": float(sifs.min()), "sif_max": float(sifs.max()),
            "corr_sif_vs_err_over_gauges": float(np.corrcoef(sifs, errs)[0, 1]) if sifs.std() > 1e-12 else 0.0,
            "n_gauges": len(errs),
            "curve_theta_deg": [float(x) for x in np.degrees(thetas[::10])],
            "curve_err_rotation": [float(x) for x in errs[:360][::10]],
            "curve_sif_rotation": [float(x) for x in sifs[:360][::10]],
        }
    return out


def t2_anisotropic():
    lam = np.diag([1.0, 0.25])
    thetas = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
    rows = []
    for refl in (False, True):
        for t in thetas:
            R = rot(t) @ (np.diag([1, -1]) if refl else np.eye(2))
            rows.append(gauss_kl_to(R @ lam @ R.T, lam))
    rows = np.array(rows)
    zero = np.where(rows < 1e-9)[0]
    ang = [(float(np.degrees(thetas[i % 3600])), bool(i >= 3600)) for i in zero]
    return {"n_zero_loss_elements": int(len(zero)), "elements_deg_reflect": ang,
            "kl_at_45deg": float(rows[450]), "kl_at_90deg": float(rows[900]),
            "note": "비등방 사전분포에서는 연속 회전이 사라지고 부호 뒤집기 네 개(이산)만 남는다"}


def swirl(z, alpha):
    r2 = np.sum(z ** 2, 1)
    c, s = np.cos(alpha * r2), np.sin(alpha * r2)
    return np.stack([c * z[:, 0] - s * z[:, 1], s * z[:, 0] + c * z[:, 1]], 1)


def t3_swirl(rng):
    z = rng.standard_normal((200000, 2))
    z_eval, triples = make_triples(rng, None, 600)
    rows = {}
    for alpha in (0.0, 0.1, 0.3, 0.6, 1.0, 2.0):
        g = swirl(z, alpha)
        # 주변분포 보존 확인: 평균, 공분산, 반경 분포, 각도 분포(사분면 비율)
        cov = np.cov(g.T)
        quad = np.histogram(np.arctan2(g[:, 1], g[:, 0]), bins=8, range=(-np.pi, np.pi))[0] / len(g)
        out = swirl(z_eval, alpha)
        rows[str(alpha)] = {"cov": cov.round(4).tolist(), "mean": g.mean(0).round(4).tolist(),
                            "angle_octant_share_range": [float(quad.min()), float(quad.max())],
                            "radius_change_max": float(np.max(np.abs(np.linalg.norm(g, axis=1)
                                                                     - np.linalg.norm(z, axis=1)))),
                            "sif_vs_identity_map": sif_triples(z_eval, out, triples),
                            "map_rel_err": float(np.mean(np.sum((out - z_eval) ** 2, 1)) / np.mean(np.sum(z_eval ** 2, 1)))}
    return rows


def random_orth(rng, d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def t4_anchor_pairs(rng):
    out = {}
    for d in (2, 32):
        ks = [0, 1, 2, 3, 5, 10, 20] if d == 2 else [0, 4, 8, 16, 24, 32, 48, 64, 128]
        rows = {}
        for k in ks:
            errs = []
            for _ in range(20):
                Q = random_orth(rng, d)                    # 참 상대 게이지
                if k == 0:
                    Qhat = random_orth(rng, d)             # 증거가 없으면 아무 원소나 고른 셈
                else:
                    za = rng.standard_normal((k, d))
                    zb = za @ Q.T + 0.1 * rng.standard_normal((k, d))
                    u, _, vt = np.linalg.svd(zb.T @ za)    # 직교 프로크루스테스
                    Qhat = u @ vt
                zt = rng.standard_normal((2000, d))
                errs.append(float(np.mean(np.sum((zt @ Qhat.T - zt @ Q.T) ** 2, 1)) / d))
            rows[str(k)] = {"rel_err_mean": float(np.mean(errs)), "rel_err_sd": float(np.std(errs))}
        out[f"d{d}"] = rows
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "T1_isotropic": t1_isotropic(rng), "T2_anisotropic": t2_anisotropic(),
           "T3_swirl": t3_swirl(rng), "T4_anchor_pairs": t4_anchor_pairs(rng)}
    res["runtime_s"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res["T1_isotropic"].items():
        print("T1", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if not kk.startswith("curve")})
    print("T2", {k: v for k, v in res["T2_anisotropic"].items()})
    print("T3", {a: (r["cov"], r["radius_change_max"], round(r["sif_vs_identity_map"], 3), round(r["map_rel_err"], 3))
                 for a, r in res["T3_swirl"].items()})
    print("T4", res["T4_anchor_pairs"])
    print("runtime", round(res["runtime_s"], 1), "s")


if __name__ == "__main__":
    main()
