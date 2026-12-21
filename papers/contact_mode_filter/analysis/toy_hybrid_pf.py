"""T2: 1차원 블록(자유, 충돌, 고착-미끄럼)에서 방어 혼합 비율 λ에 따른 입자 필터의 가지 소실과 모드 사후 정확도.

계(우리가 정한 값, 논문에 없음):
  상태 z = (x, v), 표면 모드 c ∈ {자유 0, 고착-미끄럼 2}, 기록 모드 s ∈ {자유 0, 충돌 1, 고착-미끄럼 2}
  자유:          a = u - k x
  고착-미끄럼:   F = u - k x. |v| < v_eps 이고 |F| ≤ μg 이면 고착(v = 0), 아니면 a = F - μg sign(v)
  충돌:          반암시적 오일러 다음 위치 x_n이 벽 x_w = 1을 넘으면 확률 Φ((x_n - x_w)/w)로 반사
                 x' = x_w - e (x_n - x_w), v' = -e v_n  (e = 0.8)
  표면 모드는 걸음마다 확률 0.02로 바뀜(들어 올림/내려놓음). 과정 잡음 N(0, diag(qx², qv²)).
  관측 y = x + N(0, r²). 가림은 평균 길이 10걸음의 묶음으로 오고 정상 상태 비율이 occ.
필터: N = 64 입자, 매 걸음 계통 재표집. 이산 상태 (c', b) (b = 충돌 여부)와 연속 상태 z'의 결합 밀도로 가중한다.
  P (실행 가능한 전이 법칙) = 참 모형 그대로 (모형 상대적 지지 = 참 지지)
  Q (상각 제안의 대역): 벽을 모르는 날카로운 제안. 충돌 가지에 질량 0, 공분산 κ² 배(κ = 0.7), 관측이 있으면 x만 가우스 융합
  Q_λ = (1-λ) Q + λ P. 같은 λ로 뽑고 같은 혼합 밀도로 가중 (논문 그림 1 알고리즘 2-3단계)
  adaptive: 입자마다 ρ = E_P[g²]/E_P[g]² (닫힌 식, 즉 ρ̄ = ρ인 이상적 인증) → λ = ρ/(1+Nτ²), τ = 0.5. 1을 넘으면 λ_fb = 0.5
기준 NLL: 같은 자료에 λ = 1, N = 2048 필터(참 모형의 부트스트랩)로 구한 -log p(y_t | y_<t)
실행: python3 analysis/toy_hybrid_pf.py → analysis/toy_hybrid_pf_results.json (numpy, CPU 약 1분)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_hybrid_pf_results.json"

DT, T_STEPS = 0.05, 200
X_W, K_SPR, MU_G, E_REST, V_EPS = 1.0, 2.0, 1.5, 0.8, 0.02
P_SW, W_GATE = 0.02, 0.02
QX, QV, R_OBS = 0.01, 0.05, 0.02
KAPPA, TAU, LAM_FB = 0.7, 0.5, 0.5
N_PART, N_REF = 64, 2048
BURST = 10
SEEDS = list(range(20))
OCCS = [0.0, 0.5, 0.75, 0.9]
LAMS = [0.0, 0.01, 0.05, 0.1, 0.3, 1.0, "adaptive"]
BASE_SEED = 20260512


def control(t):
    return 4.0 * np.sin(2 * np.pi * t * DT / 3.0) + 1.5


def surface_step(c, x, v, u):
    """표면 모드 c(0 자유, 2 고착-미끄럼)의 결정적 사상. 배열 입력."""
    F = u - K_SPR * x
    v_free = v + F * DT
    moving = np.abs(v) >= V_EPS
    sgn = np.where(moving, np.sign(v), np.sign(F))
    v_slip = v + (F - MU_G * sgn) * DT
    stick = (~moving & (np.abs(F) <= MU_G)) | (moving & (np.sign(v_slip) != np.sign(v)) & (np.abs(F) <= MU_G))
    v_slip = np.where(stick, 0.0, v_slip)
    vn = np.where(c == 0, v_free, v_slip)
    xn = x + vn * DT
    return xn, vn


def impact_map(xn, vn):
    gate = ndtr((xn - X_W) / W_GATE)
    xi = X_W - E_REST * (xn - X_W)
    vi = -E_REST * np.abs(vn)
    return gate, xi, vi


def simulate(rng, occ):
    x, v, c = 0.0, 0.0, 2
    X, V, S, C, Y, VIS, U = [], [], [], [], [], [], []
    vis = True
    b_rate = 1.0 / BURST
    a_rate = occ * b_rate / (1 - occ) if occ < 1 else 1.0
    for t in range(T_STEPS):
        u = control(t)
        if rng.random() < P_SW:
            c = 2 - c
        xn, vn = surface_step(np.array([c]), np.array([x]), np.array([v]), u)
        xn, vn = float(xn[0]), float(vn[0])
        gate, xi, vi = impact_map(xn, vn)
        if rng.random() < gate:
            s, xn, vn = 1, float(xi), float(vi)
        else:
            s = c
        x = xn + rng.normal(0, QX)
        v = vn + rng.normal(0, QV)
        if t > 0:
            vis = (rng.random() < b_rate) if not vis else (rng.random() >= a_rate)
        else:
            vis = True
        X.append(x); V.append(v); S.append(s); C.append(c); U.append(u); VIS.append(vis)
        Y.append(x + rng.normal(0, R_OBS))
    return {k: np.array(val) for k, val in zip("X V S C Y VIS U".split(), (X, V, S, C, Y, VIS, U))}


def log_n(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)


def run_filter(rng, data, lam, n):
    """lam: float 또는 "adaptive". 매 걸음 계통 재표집하는 혼합 제안 입자 필터."""
    x = np.zeros(n) + rng.normal(0, QX, n)
    v = np.zeros(n) + rng.normal(0, QV, n)
    c = np.full(n, 2)
    out = {k: [] for k in ("ess", "cv2", "logZ", "pmode", "xmean", "vmean", "mass_vsign", "lam_mean", "uncert", "mass_c_true")}
    sqrt2pi_r = 2 * np.sqrt(np.pi) * R_OBS
    for t in range(T_STEPS):
        u, y, vis = data["U"][t], data["Y"][t], bool(data["VIS"][t])
        # 성분: (c' = 0, b = 0), (0, 1), (2, 0), (2, 1)
        stay = np.where(c == 0, 1 - P_SW, P_SW)  # π(c' = 0 | c)
        comps = []
        for cp, pc in ((0, stay), (2, 1 - stay)):
            xn, vn = surface_step(np.full(n, cp), x, v, u)
            gate, xi, vi = impact_map(xn, vn)
            comps.append((cp, 0, pc * (1 - gate), xn, vn))
            comps.append((cp, 1, pc * gate, xi, vi))
        wP = np.stack([cpt[2] for cpt in comps], 1)            # (n, 4)
        mxP = np.stack([cpt[3] for cpt in comps], 1)
        mvP = np.stack([cpt[4] for cpt in comps], 1)
        # Q: 충돌 없는 성분만, 날카로운 공분산, 관측이 있으면 x 융합
        wQ = np.stack([stay, np.zeros(n), 1 - stay, np.zeros(n)], 1)
        sxq, svq = KAPPA * QX, KAPPA * QV
        mxQ, mvQ = mxP.copy(), mvP.copy()
        mxQ[:, 1] = mxQ[:, 0]; mvQ[:, 1] = mvQ[:, 0]
        mxQ[:, 3] = mxQ[:, 2]; mvQ[:, 3] = mvQ[:, 2]
        if vis:
            Kx = sxq ** 2 / (sxq ** 2 + R_OBS ** 2)
            mxQ = mxQ + Kx * (y - mxQ)
            sxq_post = math.sqrt((1 - Kx) * sxq ** 2)
        else:
            sxq_post = sxq
        # λ 정하기 (뽑기 전에)
        if lam == "adaptive":
            if vis:
                with np.errstate(divide="ignore"):
                    lw = np.log(wP)
                logZg = logsumexp(lw + log_n(y, mxP, math.sqrt(R_OBS ** 2 + QX ** 2)), axis=1)
                logM2 = logsumexp(lw + log_n(y, mxP, math.sqrt(R_OBS ** 2 / 2 + QX ** 2)), axis=1) - np.log(sqrt2pi_r)
                rho = np.exp(np.minimum(logM2 - 2 * logZg, 700.0))  # 관측이 모든 성분에서 멀면 ρ가 매우 커져 인증 불가 → λ_fb
            else:
                rho = np.ones(n)
            lam_i = rho / (1 + n * TAU ** 2)
            unc = lam_i > 1
            lam_i = np.where(unc, LAM_FB, lam_i)
        else:
            lam_i = np.full(n, float(lam))
            unc = np.zeros(n, bool)
        # 뽑기
        fromP = rng.random(n) < lam_i
        cumP = np.cumsum(wP / wP.sum(1, keepdims=True), 1)
        cumQ = np.cumsum(wQ / wQ.sum(1, keepdims=True), 1)
        r = rng.random(n)
        kP = np.minimum((r[:, None] > cumP).sum(1), 3)
        kQ = np.minimum((r[:, None] > cumQ).sum(1), 3)
        k = np.where(fromP, kP, kQ)
        idx = np.arange(n)
        mx = np.where(fromP, mxP[idx, k], mxQ[idx, k])
        mv = np.where(fromP, mvP[idx, k], mvQ[idx, k])
        sx = np.where(fromP, QX, sxq_post)
        sv = np.where(fromP, QV, svq)
        xs = mx + sx * rng.standard_normal(n)
        vs = mv + sv * rng.standard_normal(n)
        # 결합 밀도 (c', b, z'): 뽑힌 이산 성분 k에서만 값이 있다
        with np.errstate(divide="ignore"):
            logp = np.log(wP[idx, k]) + log_n(xs, mxP[idx, k], QX) + log_n(vs, mvP[idx, k], QV)
            logq = np.log(wQ[idx, k]) + log_n(xs, mxQ[idx, k], sxq_post) + log_n(vs, mvQ[idx, k], svq)
            terms = []
            terms.append(np.where(lam_i < 1, np.log(np.maximum(1 - lam_i, 1e-300)) + logq, -np.inf))
            terms.append(np.where(lam_i > 0, np.log(np.maximum(lam_i, 1e-300)) + logp, -np.inf))
            logql = np.logaddexp(terms[0], terms[1])
        logg = log_n(y, xs, R_OBS) if vis else np.zeros(n)
        logW = logg + logp - logql
        logW = np.where(np.isfinite(logW), logW, -np.inf)
        if not np.isfinite(logW).any():
            logW = np.zeros(n) - 1e4  # 모든 가중치가 0: 붕괴. 균등으로 두고 기록
        lse = logsumexp(logW)
        logZ = lse - np.log(n)
        wn = np.exp(logW - lse)
        ess = 1.0 / np.sum(wn ** 2) / n
        cv2 = n * np.sum(wn ** 2) - 1
        cp = np.array([comps[j][0] for j in range(4)])[k]
        bp = k % 2
        label = np.where(bp == 1, 1, cp)
        pmode = np.array([wn[label == m].sum() for m in (0, 1, 2)])
        out["ess"].append(ess); out["cv2"].append(cv2); out["logZ"].append(logZ); out["pmode"].append(pmode)
        out["xmean"].append(float(np.sum(wn * xs)))
        out["vmean"].append(float(np.sum(wn * vs)))
        out["mass_vsign"].append(float(wn[np.sign(vs) == np.sign(data["V"][t])].sum()))
        out["mass_c_true"].append(float(wn[cp == data["C"][t]].sum()))
        out["lam_mean"].append(float(lam_i.mean())); out["uncert"].append(float(unc.mean()))
        # 계통 재표집
        pos = (rng.random() + np.arange(n)) / n
        anc = np.minimum(np.searchsorted(np.cumsum(wn), pos), n - 1)
        x, v, c = xs[anc], vs[anc], cp[anc]
    return {k: np.array(val) for k, val in out.items()}


def summarize(data, f, ref_logZ):
    vis = data["VIS"].astype(bool)
    vis[0] = False  # 첫 걸음은 초기화 영향이라 뺀다
    S = data["S"]
    nll = -f["logZ"][vis]
    ref = -ref_logZ[vis]
    pred = f["pmode"].argmax(1)
    imp = S == 1
    imp_idx = np.where(imp)[0]
    lost0 = [f["mass_vsign"][t] < 0.01 for t in imp_idx]
    lost5 = [f["mass_vsign"][min(t + 5, T_STEPS - 1)] < 0.01 for t in imp_idx]
    return {
        "ess_mean": float(f["ess"].mean()), "cv2_mean": float(f["cv2"].mean()),
        "nll_mean": float(nll.mean()) if vis.any() else None, "nll_ref_mean": float(ref.mean()) if vis.any() else None,
        "excess_nll_mean": float((nll - ref).mean()) if vis.any() else None,
        "collapse_frac": float(np.mean((nll - ref) > 5)) if vis.any() else None,
        "mode_acc": float(np.mean(pred == S)), "surface_mode_acc": float(np.mean(f["mass_c_true"] > 0.5)),
        "impact_recall": float(np.mean(f["pmode"][imp, 1] >= 0.5)) if imp.any() else None,
        "n_impacts": int(imp.sum()), "branch_lost_at_impact": float(np.mean(lost0)) if len(lost0) else None,
        "branch_lost_after5": float(np.mean(lost5)) if len(lost5) else None,
        "x_rmse": float(np.sqrt(np.mean((f["xmean"] - data["X"]) ** 2))),
        "lam_mean": float(f["lam_mean"].mean()), "uncertified_frac": float(f["uncert"].mean()),
        "lam_mean_visible": float(f["lam_mean"][data["VIS"].astype(bool)].mean()) if data["VIS"].any() else None,
        "lam_mean_occluded": float(f["lam_mean"][~data["VIS"].astype(bool)].mean()) if (~data["VIS"].astype(bool)).any() else None,
    }


def agg(rows, key):
    vals = np.array([r[key] for r in rows if r[key] is not None], float)
    if len(vals) == 0:
        return None
    return {"mean": float(vals.mean()), "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0, "n": int(len(vals))}


def main():
    t0 = time.time()
    res = {"meta": {"dt": DT, "T": T_STEPS, "x_wall": X_W, "k": K_SPR, "mu_g": MU_G, "e": E_REST, "v_eps": V_EPS, "p_switch": P_SW,
                    "w_gate": W_GATE, "qx": QX, "qv": QV, "r_obs": R_OBS, "kappa": KAPPA, "tau": TAU, "lambda_fb": LAM_FB,
                    "N": N_PART, "N_ref": N_REF, "burst_len": BURST, "seeds": SEEDS, "occlusions": OCCS, "lambdas": LAMS,
                    "base_seed": BASE_SEED, "control": "u_t = 4 sin(2π t dt / 3) + 1.5"}, "cells": []}
    keys = ["ess_mean", "cv2_mean", "nll_mean", "excess_nll_mean", "collapse_frac", "mode_acc", "surface_mode_acc", "impact_recall",
            "branch_lost_at_impact", "branch_lost_after5", "x_rmse", "lam_mean", "uncertified_frac", "lam_mean_visible", "lam_mean_occluded"]
    per_run = []
    for oi, occ in enumerate(OCCS):
        for seed in SEEDS:
            rng_d = np.random.default_rng([BASE_SEED, oi, seed, 0])
            data = simulate(rng_d, occ)
            ref = run_filter(np.random.default_rng([BASE_SEED, oi, seed, 99]), data, 1.0, N_REF)
            for li, lam in enumerate(LAMS):
                f = run_filter(np.random.default_rng([BASE_SEED, oi, seed, li + 1]), data, lam, N_PART)
                s = summarize(data, f, ref["logZ"])
                s.update({"occ": occ, "seed": seed, "lambda": lam, "vis_frac": float(data["VIS"].mean())})
                per_run.append(s)
    for occ in OCCS:
        for lam in LAMS:
            rows = [r for r in per_run if r["occ"] == occ and r["lambda"] == lam]
            res["cells"].append({"occ": occ, "lambda": lam, **{k: agg(rows, k) for k in keys}})
    res["impacts_per_run"] = agg([{"n": r["n_impacts"]} for r in per_run if r["lambda"] == 0.0], "n")
    res["vis_frac_by_occ"] = {str(o): float(np.mean([r["vis_frac"] for r in per_run if r["occ"] == o and r["lambda"] == 0.0])) for o in OCCS}
    res["per_run"] = per_run
    res["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("impacts/run", res["impacts_per_run"], "vis", res["vis_frac_by_occ"], "sec", res["seconds"])
    for cell in res["cells"]:
        g = lambda k: (None if cell[k] is None else round(cell[k]["mean"], 3))
        print(f"occ={cell['occ']:<4} λ={str(cell['lambda']):8s} ESS={g('ess_mean')} CV2={g('cv2_mean')} exNLL={g('excess_nll_mean')} "
              f"collapse={g('collapse_frac')} modeAcc={g('mode_acc')} surf={g('surface_mode_acc')} impRec={g('impact_recall')} "
              f"lost0={g('branch_lost_at_impact')} lost5={g('branch_lost_after5')} xRMSE={g('x_rmse')} λ̄={g('lam_mean')} unc={g('uncertified_frac')}")


if __name__ == "__main__":
    main()
