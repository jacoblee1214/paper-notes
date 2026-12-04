"""1차원 토이: NDPP-Grasp의 최적 제어식(식 6)과 몬테카를로·Tweedie·재사용(amortized) 근사를 정확한 해와 비교한다.

설정: 데이터 분포 0.5 N(-2, 0.25^2) + 0.5 N(+2, 0.25^2)의 VP 확산(해석적 score), 100스텝 Euler-Maruyama 샘플러.
제약 f(x) = c * 1[x < 0] (왼쪽 봉우리가 "위반", 미분 불가 이진 비용). 목표 분포는 p(x) exp(-f(x)) / Z (식 2).

  (A) 격자 정확해: 이산 시간 체인에서 u*를 Doob h-변환 P^u(g'|g) = P0(g'|g) phi(g') / phi(g)로 정확히 계산하고,
      초기 분포 N(0,1)에서 출발한 종단 분포가 목표 분포와 같은지(정리 1) 확인한다.
  (B) 표본 기반: 기준선(안내 없음), 식 55의 몬테카를로(M=8, 전체 lookahead), Tweedie H-step lookahead,
      재사용+보정 가중치 rho(식 52, 57), 보정 없는 재사용, 후보 중 최선 선택(논문 변형 G와 같은 꼴)을 비교한다.

DexGYS 같은 실제 모델과 무관한 장난감이다. 논문의 구현을 옮긴 것이 아니라 논문 식(6, 44, 52, 55, 57)을 그대로 쓴 독립 구현이다.
실행: python3 analysis/toy_ndpp_1d.py   (numpy만 필요, 약 1분)  → analysis/toy_ndpp_1d_results.json
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_ndpp_1d_results.json"

T = 100
DT = 1.0 / T
MU = np.array([-2.0, 2.0])
SIG = np.array([0.25, 0.25])
W0 = np.array([0.5, 0.5])


def beta_fn(s, bmax):
    return 0.1 + (bmax - 0.1) * s


def abar_fn(s, bmax):
    return np.exp(-(0.1 * s + (bmax - 0.1) / 2 * s * s))


def score_fn(y, s, bmax):
    ab = abar_fn(s, bmax)
    m = np.sqrt(ab) * MU
    v = ab * SIG ** 2 + (1 - ab)
    y = np.asarray(y)[..., None]
    logp = np.log(W0) - 0.5 * (y - m) ** 2 / v - 0.5 * np.log(v)
    logp -= logp.max(-1, keepdims=True)
    r = np.exp(logp)
    r /= r.sum(-1, keepdims=True)
    return (r * (-(y - m) / v)).sum(-1)


def tweedie(y, s, bmax):
    ab = abar_fn(s, bmax)
    return (y + (1 - ab) * score_fn(y, s, bmax)) / np.sqrt(ab)


class Chain:
    """k번째 스텝: s_k = 1 - k/T. g_{k+1} = g_k + F(g_k,k) dt + sigma_k sqrt(dt) xi, F = beta (g/2 + score) (식 4의 uncontrolled 항)."""

    def __init__(self, bmax):
        self.bmax = bmax

    def s(self, k):
        return 1.0 - k / T

    def F(self, g, k):
        s = self.s(k)
        return beta_fn(s, self.bmax) * (0.5 * g + score_fn(g, s, self.bmax))

    def sig(self, k):
        return np.sqrt(beta_fn(self.s(k), self.bmax))

    def step(self, g, k, xi):
        return g + self.F(g, k) * DT + self.sig(k) * np.sqrt(DT) * xi

    def tweedie_at(self, g, k):
        """상태 g_k (k스텝 진행, 잡음 수준 s_k)에서 종단 예측 (Tweedie)."""
        s = self.s(k)
        return tweedie(g, max(s, 1e-3), self.bmax) if k < T else g


def cost(x, c):
    return c * (np.asarray(x) < 0).astype(float)


# ---------------- (A) 격자 정확해 ----------------
def exact_grid(bmax, c, ngrid=700, lo=-6.0, hi=6.0):
    ch = Chain(bmax)
    x = np.linspace(lo, hi, ngrid)
    dx = x[1] - x[0]
    mats = []
    for k in range(T):
        mean = x + ch.F(x, k) * DT
        sd = ch.sig(k) * np.sqrt(DT)
        P = np.exp(-0.5 * ((x[None, :] - mean[:, None]) / sd) ** 2)
        P /= P.sum(1, keepdims=True)
        mats.append(P.astype(np.float32))
    pi0 = np.exp(-0.5 * x ** 2)
    pi0 /= pi0.sum()
    # uncontrolled 종단 분포
    p = pi0.copy()
    for P in mats:
        p = p @ P.astype(np.float64)
    # 후진: phi_T = exp(-f), phi_k = P_k phi_{k+1}
    phi = [None] * (T + 1)
    phi[T] = np.exp(-cost(x, c))
    for k in range(T - 1, -1, -1):
        phi[k] = mats[k].astype(np.float64) @ phi[k + 1]
    # 제어된 체인 (Doob h-변환)
    q = pi0.copy()
    for k in range(T):
        Pu = mats[k].astype(np.float64) * phi[k + 1][None, :] / phi[k][:, None]
        q = q @ Pu
    target = p * np.exp(-cost(x, c))
    target /= target.sum()
    # 초기 분포를 phi_0로 기울이면(정확한 조건) 목표와 같아지는지
    q2 = pi0 * phi[0]
    q2 /= q2.sum()
    for k in range(T):
        Pu = mats[k].astype(np.float64) * phi[k + 1][None, :] / phi[k][:, None]
        q2 = q2 @ Pu
    tv = lambda a, b: 0.5 * np.abs(a - b).sum()
    lphi0 = np.log(phi[0])
    mean0 = (pi0 * lphi0).sum()
    return {
        "bmax": bmax, "c": c,
        "feasible_baseline": float(p[x >= 0].sum()),
        "feasible_target_posterior": float(target[x >= 0].sum()),
        "feasible_controlled_u_star": float(q[x >= 0].sum()),
        "TV_controlled_vs_target": float(tv(q, target)),
        "TV_baseline_vs_target": float(tv(p, target)),
        "TV_tilted_init_vs_target": float(tv(q2, target)),
        "phi0_std_of_log_under_init": float(np.sqrt((pi0 * (lphi0 - mean0) ** 2).sum())),
        "phi0_log_range": [float(lphi0.min()), float(lphi0.max())],
    }


# ---------------- (B) 표본 기반 ----------------
def run_samples(method, bmax, c, N=4000, M=8, H=20, seed=0):
    rng = np.random.default_rng(seed)
    ch = Chain(bmax)
    g = rng.standard_normal(N)

    def rollout(start, k0, steps, rng):
        """start (N,M) 상태가 스텝 k0에 있을 때 steps만큼 uncontrolled로 진행."""
        z = start
        traj = []
        for j in range(steps):
            k = k0 + j
            if k >= T:
                break
            z = ch.step(z, k, rng.standard_normal(z.shape))
            traj.append(z)
        return z, traj

    def weight_from_endpoint(z, k):
        # k: z의 스텝 인덱스. Tweedie로 종단 예측 후 비용 평가
        xhat = ch.tweedie_at(z, k) if k < T else z
        return np.exp(-cost(xhat, c))

    store = None  # (N, M, H) 저장된 lookahead 상태들
    for k in range(T):
        sg = ch.sig(k) * np.sqrt(DT)
        mean = g + ch.F(g, k) * DT
        if method == "baseline":
            g = ch.step(g, k, rng.standard_normal(N))
            continue
        if method in ("mc_full", "mc_tweedie", "best_of_M_full", "best_of_M_tweedie"):
            xi = rng.standard_normal((N, M))
            cand = mean[:, None] + sg * xi
            if method.endswith("full"):
                z, _ = rollout(cand, k + 1, T - k - 1, rng)
                W = np.exp(-cost(z, c))
            else:
                h = min(H, T - k)
                z, _ = rollout(cand, k + 1, h - 1, rng)
                W = weight_from_endpoint(z, k + h)
            dw = sg * xi
            if method.startswith("mc"):
                u = (W * dw).sum(1) / np.maximum(W.sum(1), 1e-300)
                g = mean + u + sg * rng.standard_normal(N)
            else:  # 후보 중 최선(비용 최소) 선택, 동률이면 무작위
                jitter = rng.random((N, M)) * 1e-6
                best = np.argmax(W + jitter, axis=1)
                g = cand[np.arange(N), best]
            continue
        if method in ("amortized", "amortized_nocorr"):
            h = min(H, T - k)
            if store is None or k == 0:
                xi = rng.standard_normal((N, M))
                cand = mean[:, None] + sg * xi
                z, traj = rollout(cand, k + 1, h - 1, rng)
                store = np.stack([cand] + traj, axis=2)  # (N,M,h): g_{k+1..k+h}
                W = weight_from_endpoint(store[:, :, -1], k + h)
                rho = np.ones((N, M))
                dwk = sg * xi
            else:
                # 저장된 궤적: store[:,:,0]은 직전 스텝의 후보 g^(m)_{k}, [1]=g^(m)_{k+1} ...
                prev_cand = store[:, :, 0]  # 직전 결정 스텝 k-1에서의 후보(= 스텝 k의 상태 후보)
                nxt = store[:, :, 1]  # g^(m)_{k+1}
                # 확장: 마지막에서 한 스텝 더 (스텝 k+h-1 -> k+h)
                last = store[:, :, -1]
                kl = k + store.shape[2] - 1  # last의 스텝 인덱스
                if kl < T:
                    new = ch.step(last, kl, rng.standard_normal(last.shape))
                    store = np.concatenate([store, new[:, :, None]], axis=2)
                store = store[:, :, 1:]  # 이제 store[:,:,0] = g^(m)_{k+1}: 현재 스텝 k의 후보 다음 상태
                cand = store[:, :, 0]
                # 보정 가중치: p(cand | g_k) / p(cand | prev_cand at step k)
                sgm = sg
                num = -0.5 * ((cand - mean[:, None]) / sgm) ** 2
                mean_prev = prev_cand + ch.F(prev_cand, k) * DT
                den = -0.5 * ((cand - mean_prev) / sgm) ** 2
                rho = np.exp(num - den) if method == "amortized" else np.ones((N, M))
                # 주의: 위 cand는 g_{k+1} 후보로 쓰이므로, 현재 상태 g_k에서의 증분 dw는 cand - mean
                dwk = cand - mean[:, None]
                W = weight_from_endpoint(store[:, :, -1], k + store.shape[2])
            wt = rho * W
            u = (wt * dwk).sum(1) / np.maximum(wt.sum(1), 1e-300)
            g = mean + u + sg * rng.standard_normal(N)
            if k == 0:
                pass
            continue
    return g


def summarize(x, bins, target_pdf, c):
    hist, _ = np.histogram(x, bins=bins)
    hist = hist / hist.sum()
    tv = 0.5 * np.abs(hist - target_pdf).sum()
    right = x[x >= 0]
    return {"feasible_frac": float((x >= 0).mean()), "TV_vs_target_posterior": float(tv),
            "right_mode_mean": float(right.mean()), "right_mode_std": float(right.std())}


def main():
    t0 = time.time()
    out = {}
    # (A) 정확해
    gridres = []
    for bmax in (20.0, 2.0):
        for c in (1.0, 3.0, 6.0):
            gridres.append(exact_grid(bmax, c))
    out["A_exact_grid"] = gridres
    # (B) 표본
    bins = np.linspace(-6, 6, 61)
    res = []
    for bmax in (20.0,):
        for c in (1.0, 3.0, 6.0):
            # 목표 분포: 기준선 대표본을 exp(-f)로 재가중 (정확 격자해와 같은 목표)
            big = run_samples("baseline", bmax, c, N=400000, seed=7)
            w = np.exp(-cost(big, c))
            tgt_hist, _ = np.histogram(big, bins=bins, weights=w)
            tgt_hist = tgt_hist / tgt_hist.sum()
            row = {"bmax": bmax, "c": c, "target_feasible": float((w * (big >= 0)).sum() / w.sum()),
                   "methods": {}}
            for m in ("baseline", "mc_full", "mc_tweedie", "amortized", "amortized_nocorr",
                      "best_of_M_full", "best_of_M_tweedie"):
                vals = [summarize(run_samples(m, bmax, c, N=4000, seed=s), bins, tgt_hist, c) for s in range(3)]
                row["methods"][m] = {k: round(float(np.mean([v[k] for v in vals])), 4) for k in vals[0]}
                row["methods"][m]["feasible_frac_sd_over_seeds"] = round(float(np.std([v["feasible_frac"] for v in vals])), 4)
            res.append(row)
            print("c", c, "done", round(time.time() - t0, 1), "s", flush=True)
    out["B_sampling"] = res
    out["settings"] = {"T": T, "M": 8, "H": 20, "N_per_run": 4000, "seeds": 3, "cost": "c * 1[x<0]",
                       "beta": "0.1 + (bmax-0.1) s"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
