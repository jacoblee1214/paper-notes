"""CPU toy: WAV의 순환 일관성 점수가 순방향 모델 오차를 얼마나 잘 순위 매기는지.

두 부분으로 나뉜다.

A. 명제 3.1(부록 F.10)의 선형-가우스 계산 확인
   - 백색화한 입력에서 OLS 순방향·역모델의 초과 위험을 몬테카를로로 재고 식 (25), (26)과 견준다.
   - 잡음이 상태 전체에 같은 크기로 들어가면(식 (19)의 등방 잡음) 역모델의 모호성 sigma_a가
     sigma_s와 함께 커진다는 것을 사후분산으로 계산한다. 잡음이 방해 차원에만 들어가면 sigma_a는 그대로다.

B. 접촉이 있는 2차원 밀기 세계에서 능동 학습 점수의 순위 품질(AUROC)
   상태 s = [z(에이전트 2), o(물체 2), u(방해 차원 du)], 행동 a(2).
   z' = z + a + 잡음, 접촉(|z + a - o| < r)이면 o' = o + a, 아니면 o' = o, u' = 0.9 u + sigma_u * 잡음.
   행동 라벨 데이터는 접촉 전이를 98% 걸러 낸 행동 정책에서 모은다(덜 탐색된 영역 = 접촉).
   부목표 생성기는 행동 없는 영상 데이터를 완벽히 배운 경우로 두고 참 전이 분포 p(s'|s)에서 뽑는다.
   순방향 모델: 무작위 푸리에 특징 + 선형 특징 ridge, 붓스트랩 앙상블 5개.
   점수:
     wav_sparse   : |s~ - f(s, h_sparse(z, z~))|^2  (상태 전체 거리)
     wav_sparse_m : 같은 점수를 방해 차원 u를 빼고 계산
     wav_dense    : 상태 전체를 쓰는 역모델(vanilla IDM)로 같은 순환
     ensemble     : 앙상블 예측의 분산 합 (불확실성 기준선)
     random       : 무작위
   참 오차: 앙상블 평균 예측과 참 평균 동역학의 제곱 거리. 상위 20%를 양성으로 두고 AUROC를 잰다.

실행: python analysis/toy_wav_ranking.py  (numpy만 씀, 한 번 1분 안팎)
결과: analysis/toy_wav_ranking_results.json
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- A. 선형-가우스 계산
def ols_excess(D, n, noise, trials, rng):
    """y = <w, x> + noise*eps, x ~ N(0, I_D). OLS 초과 위험의 몬테카를로 평균."""
    vals = []
    for _ in range(trials):
        X = rng.standard_normal((n, D))
        w = rng.standard_normal(D)
        y = X @ w + noise * rng.standard_normal(n)
        wh = np.linalg.lstsq(X, y, rcond=None)[0]
        vals.append(np.sum((wh - w) ** 2))  # x ~ N(0, I) 이면 E[<wh-w, x>^2] = |wh-w|^2
    return float(np.mean(vals)), float(np.std(vals) / np.sqrt(trials))


def part_a(rng):
    out = {"lemma_check": [], "sigma_a_posterior": []}
    for D, n in [(10, 30), (40, 60), (40, 400), (8, 20)]:
        mc, se = ols_excess(D, n, 1.0, 400, rng)
        out["lemma_check"].append(dict(D=D, n=n, mc=mc, mc_se=se, formula=D / (n - D - 1)))
    # 사후분산: z' = z + beta * a + xi_z, a ~ N(0, I), xi_z ~ N(0, sigma^2 I) (da = dz, B_z = beta I)
    beta = 1.0
    for sig in [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]:
        iso = 1.0 / (1.0 + beta ** 2 / sig ** 2)          # 등방 잡음: 에이전트 차원에도 sigma_s
        dis = 1.0 / (1.0 + beta ** 2 / 0.05 ** 2)          # 방해 차원에만 잡음: 에이전트 잡음 0.05 고정
        out["sigma_a_posterior"].append(dict(
            sigma_s=sig, iso_sigma_a2=iso, iso_stoch_factor=sig ** 2 / (beta ** 2 * iso),
            iso_total_action_err_per_dim=iso, distractor_only_sigma_a2=dis,
            distractor_only_stoch_factor=sig ** 2 / (beta ** 2 * dis)))
    return out


# ---------------------------------------------------------------- B. 밀기 세계
R_CONTACT = 0.6
SIG_Z = 0.02
RHO_U = 0.9


def sample_states(m, du, rng, near_frac):
    o = rng.uniform(-2, 2, (m, 2))
    z = rng.uniform(-2, 2, (m, 2))
    near = rng.random(m) < near_frac
    z[near] = o[near] + rng.normal(0, 0.6, (near.sum(), 2))
    u = rng.normal(0, 1, (m, du))
    return z, o, u


def mean_step(z, o, u, a):
    zn = z + a
    contact = np.linalg.norm(zn - o, axis=1) < R_CONTACT
    on = o + a * contact[:, None]
    un = RHO_U * u
    return zn, on, un, contact


def noisy_step(z, o, u, a, sig_u, rng):
    zn, on, un, c = mean_step(z, o, u, a)
    zn = zn + SIG_Z * rng.standard_normal(zn.shape)
    un = un + sig_u * rng.standard_normal(un.shape)
    return zn, on, un, c


def labeled_data(n, du, sig_u, rng, reject=0.98):
    zs, os_, us, as_, zn_, on_, un_ = [], [], [], [], [], [], []
    got = 0
    while got < n:
        m = 4 * (n - got) + 16
        z, o, u = sample_states(m, du, rng, near_frac=0.5)
        a = rng.normal(0, 0.5, (m, 2))
        zn, on, un, c = noisy_step(z, o, u, a, sig_u, rng)
        keep = ~c | (rng.random(m) > reject)
        idx = np.where(keep)[0][: n - got]
        for arr, src in [(zs, z), (os_, o), (us, u), (as_, a), (zn_, zn), (on_, on), (un_, un)]:
            arr.append(src[idx])
        got += len(idx)
    cat = lambda L: np.concatenate(L, 0)
    return tuple(cat(L) for L in (zs, os_, us, as_, zn_, on_, un_))


class RFFRidge:
    def __init__(self, n_feat, rng, ell=0.7, lam=10.0):
        self.W = rng.normal(0, 1 / ell, (6, n_feat))
        self.b = rng.uniform(0, 2 * np.pi, n_feat)
        self.lam = lam
        self.F = n_feat

    def feats(self, z, o, u, a):
        x = np.concatenate([z, o, a], 1)
        phi = np.sqrt(2.0 / self.F) * np.cos(x @ self.W + self.b)
        return np.concatenate([phi, z, o, u, a, np.ones((len(z), 1))], 1)

    def fit(self, z, o, u, a, zn, on, un):
        P = self.feats(z, o, u, a)
        Y = np.concatenate([zn - z, on - o, un - u], 1)
        A = P.T @ P + self.lam * np.eye(P.shape[1])
        self.coef = np.linalg.solve(A, P.T @ Y)
        return self

    def predict(self, z, o, u, a):
        d = self.feats(z, o, u, a) @ self.coef
        return np.concatenate([z, o, u], 1) + d


def ridge(X, Y, lam):
    X1 = np.concatenate([X, np.ones((len(X), 1))], 1)
    c = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Y)
    return lambda Xn: np.concatenate([Xn, np.ones((len(Xn), 1))], 1) @ c


def auroc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def run_once(n, du, sig_u, seed, m_cand=2000, n_ens=5, n_feat=150):
    rng = np.random.default_rng(seed)
    z, o, u, a, zn, on, un = labeled_data(n, du, sig_u, rng)
    ens = []
    for k in range(n_ens):
        idx = rng.integers(0, n, n)
        ens.append(RFFRidge(n_feat, rng).fit(z[idx], o[idx], u[idx], a[idx], zn[idx], on[idx], un[idx]))
    s_lab = np.concatenate([z, o, u], 1)
    sn_lab = np.concatenate([zn, on, un], 1)
    h_sparse = ridge(np.concatenate([z, zn - z], 1), a, 1e-3)
    h_dense = ridge(np.concatenate([s_lab, sn_lab - s_lab], 1), a, 1e-1)

    # 후보: 상태 + 영상 사전(참 p(s'|s))에서 뽑은 부목표
    cz, co, cu = sample_states(m_cand, du, rng, near_frac=0.5)
    a_beh = rng.normal(0, 0.5, (m_cand, 2))
    gz, go, gu, _ = noisy_step(cz, co, cu, a_beh, sig_u, rng)
    s_c = np.concatenate([cz, co, cu], 1)
    s_g = np.concatenate([gz, go, gu], 1)

    res = {}
    for name, h in [("sparse", lambda: h_sparse(np.concatenate([cz, gz - cz], 1))),
                    ("dense", lambda: h_dense(np.concatenate([s_c, s_g - s_c], 1)))]:
        a_hat = h()
        preds = np.stack([e.predict(cz, co, cu, a_hat) for e in ens])
        mean_pred = preds.mean(0)
        mz, mo, mu_, contact = mean_step(cz, co, cu, a_hat)
        truth = np.concatenate([mz, mo, mu_], 1)
        err = np.sum((mean_pred - truth) ** 2, 1)
        err_real = np.sum((mean_pred - np.concatenate(noisy_step(cz, co, cu, a_hat, sig_u, rng)[:3], 1)) ** 2, 1)
        lab = err >= np.quantile(err, 0.8)
        scores = {
            f"wav_{name}": np.sum((s_g - mean_pred) ** 2, 1),
            f"wav_{name}_m": np.sum((s_g[:, :4] - mean_pred[:, :4]) ** 2, 1),
        }
        if name == "sparse":
            scores["ensemble"] = preds.var(0).sum(1)
            scores["random"] = rng.random(m_cand)
        nc = ~contact
        lab_nc = err[nc] >= np.quantile(err[nc], 0.8)
        for k, sc in scores.items():
            top = sc >= np.quantile(sc, 0.8)
            res[k] = dict(auroc=auroc(sc, lab), spearman=spearman(sc, err), spearman_real=spearman(sc, err_real),
                          auroc_noncontact=auroc(sc[nc], lab_nc),
                          contact_frac_top20=float(contact[top].mean()))
        res[f"meta_{name}"] = dict(action_mse=float(np.mean(np.sum((a_hat - a_beh) ** 2, 1))),
                                   contact_rate=float(contact.mean()),
                                   contact_frac_true_top20=float(contact[lab].mean()),
                                   err_mean=float(err.mean()))
    res["meta"] = dict(labeled_contact_rate=float(np.mean(np.linalg.norm(z + a - o, axis=1) < R_CONTACT)))
    return res


def part_b():
    grid_du = [0, 16, 64, 256]
    grid_sig = [0.1, 0.5]
    grid_n = [100, 1600, 6400]
    seeds = list(range(5))
    rows = []
    for du in grid_du:
        for sig in grid_sig:
            for n in grid_n:
                per = [run_once(n, du, sig, 1000 * du + 10 * n + s + int(sig * 7)) for s in seeds]
                agg = {}
                for k in per[0]:
                    agg[k] = {m: dict(mean=float(np.nanmean([p[k][m] for p in per])),
                                      sd=float(np.nanstd([p[k][m] for p in per])))
                              for m in per[0][k]}
                rows.append(dict(du=du, sigma_u=sig, n=n, n_seeds=len(seeds), res=agg))
                print(f"du={du:3d} sig={sig} n={n:4d} | "
                      + " ".join(f"{k}={agg[k]['auroc']['mean']:.2f}" for k in
                                 ["wav_sparse", "wav_sparse_m", "wav_dense", "ensemble", "random"])
                      + f" | contactTop wav={agg['wav_sparse']['contact_frac_top20']['mean']:.2f}"
                      + f" ens={agg['ensemble']['contact_frac_top20']['mean']:.2f}"
                      + f" true={agg['meta_sparse']['contact_frac_true_top20']['mean']:.2f}"
                      + f" | aMSE s={agg['meta_sparse']['action_mse']['mean']:.3f} d={agg['meta_dense']['action_mse']['mean']:.3f}"
                      + f" | nc wav={agg['wav_sparse']['auroc_noncontact']['mean']:.2f} ens={agg['ensemble']['auroc_noncontact']['mean']:.2f}"
                      + f" | err={agg['meta_sparse']['err_mean']['mean']:.3f}")
    return dict(grid=dict(du=grid_du, sigma_u=grid_sig, n=grid_n, seeds=seeds), rows=rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(12345)
    out = {"part_a": part_a(rng)}
    for r in out["part_a"]["lemma_check"]:
        print("lemma", r)
    for r in out["part_a"]["sigma_a_posterior"]:
        print("sigma_a", {k: round(v, 4) for k, v in r.items()})
    out["part_b"] = part_b()
    out["config"] = dict(forward_ridge_lambda=10.0, R_CONTACT=R_CONTACT, SIG_Z=SIG_Z, RHO_U=RHO_U, m_cand=2000, n_ens=5, n_feat=150,
                         labeled_reject_contact=0.98, near_frac=0.5, top_frac=0.2, seed_part_a=12345)
    out["runtime_sec"] = time.time() - t0
    with open(os.path.join(HERE, "toy_wav_ranking_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("runtime", round(out["runtime_sec"], 1), "s")


if __name__ == "__main__":
    main()
