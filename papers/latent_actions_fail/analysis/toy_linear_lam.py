"""토이: 선형 LAM(논문 3.3절, 4절)의 닫힌 해로 두 가지 통찰을 직접 시험한다 (numpy만, 수십 초).

논문은 선형 LAM을 SGD(20k 스텝)로 학습한다(부록 C 표 1). 여기서는 같은 모형의 L_LAM 최소해를 닫힌 형태로 구한다.
  o' = A o + B (C o + D o')  ->  A' = A + BC 는 자유, P = BD 는 계수 d_z 이하.
  고정한 P에서 A'를 최적화하면 잔차는 (I - P) r 이고, r = o' - Sigma_{o'o} Sigma_oo^+ o (o로 회귀한 뒤 잔차).
  따라서 최적 P는 Sigma_r의 상위 d_z 고유벡터로 만든 사영이고, 잠재 행동은 z = U^T r 이다 (PCA, 논문 4.3절 서두의 설명과 같음).
  L_X-exo만 최소화하는 해는 부록 B.2의 식 (29)-(33)(저계수 회귀)으로 구한다. 논문은 L_LAM + lambda L_X-exo를 SGD로 학습하므로
  여기의 해는 lambda -> 무한대 극한이며 같은 실험이 아니다.

논문에 없는 설정(가정): n_xi = 8, 궤적 길이 T = 10, s_0 = 0, H_0과 R_xi의 성분 ~ N(0, 1/d_s), 궤적 수 2500(학습)+2500(평가),
  d_s = d_a = 8, d_o = 128 (표 1), d_z는 8과 16, 시드 4개(논문 4.0절). 논문에 없는 값은 결과 JSON의 assumptions에도 적는다.
두 관측 모형:
  mult : 논문의 o = H_xi s, H_xi = H_0 + alpha R_xi (행동 효과 q_xi = H_xi a 도 xi에 따라 달라짐)
  add  : o = H_0 s + alpha g_xi (g_xi ~ N(0, I)). q_xi = H_0 a 는 xi와 무관하고 eps = alpha (g_xi' - g_xi) 뿐이다.
        식 (14)의 "소음 에너지 = 전환 빈도 x 감도" 메커니즘만 따로 보려는 대조 모형이다 (논문에는 없음).
측정:
  nmse     : 얼린 z에서 선형 탐침(최소제곱)으로 a를 맞춘 평가 NMSE (논문 4.0절).
  nvar_int : xi'를 모든 값에 대해 균등하게 바꿨을 때의 Var(z)/E||z||^2 (개입 판).
  nvar_dat : 데이터 분포의 전환 확률(1-p, p/(n_xi-1))로 가중한 같은 양. p = 0 이면 정의상 0이다.

실행: python3 analysis/toy_linear_lam.py   -> analysis/toy_linear_lam_results.json
"""
import json
import os
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")          # 다른 작업과 CPU를 나눠 쓰므로 스레드를 제한한다

import numpy as np

HERE = Path(__file__).resolve().parent
DS, DA, DO = 8, 8, 128
NXI, T = 8, 10
NTRAJ = 2500
SEEDS = [0, 1, 2, 3]


def set_nxi(n):
    global NXI
    NXI = n


def make_params(rng, alpha, model):
    H0 = rng.normal(0, 1 / np.sqrt(DS), (DO, DS))
    if model == "mult":
        R = rng.normal(0, 1 / np.sqrt(DS), (NXI, DO, DS))
        H = H0[None] + alpha * R                      # (nxi, do, ds)
        return {"H": H, "off": np.zeros((NXI, DO))}
    g = rng.normal(0, 1.0, (NXI, DO))
    return {"H": np.repeat(H0[None], NXI, 0), "off": alpha * g}


def step_xi(rng, xi, p):
    sw = rng.random(xi.shape) < p
    other = (xi + rng.integers(1, NXI, xi.shape)) % NXI    # 다른 nxi-1 값 중 균등
    return np.where(sw, other, xi)


def gen(rng, par, p, n_traj, with_cf=False):
    """연속 관측 쌍 (o, o'), 행동 a, 상태 s, xi, (선택) 반사실 쌍 (o~, o~')."""
    H, off = par["H"], par["off"]
    s = np.zeros((n_traj, DS))
    xi = rng.integers(0, NXI, n_traj)
    xt = (xi + rng.integers(1, NXI, n_traj)) % NXI
    rows = {k: [] for k in ["o", "op", "a", "s", "xi", "ot", "opt", "xit"]}
    for _ in range(T):
        a = rng.normal(0, 1, (n_traj, DA))
        s2 = s + a
        xi2 = step_xi(rng, xi, p)
        xt2 = step_xi(rng, xt, p)
        o = np.einsum("nij,nj->ni", H[xi], s) + off[xi]
        op = np.einsum("nij,nj->ni", H[xi2], s2) + off[xi2]
        rows["o"].append(o); rows["op"].append(op); rows["a"].append(a)
        rows["s"].append(s); rows["xi"].append(xi)
        if with_cf:
            rows["ot"].append(np.einsum("nij,nj->ni", H[xt], s) + off[xt])
            rows["opt"].append(np.einsum("nij,nj->ni", H[xt2], s2) + off[xt2])
        s, xi, xt = s2, xi2, xt2
    out = {k: np.concatenate(v) for k, v in rows.items() if v}
    return out


def cov(x, y):
    xc, yc = x - x.mean(0), y - y.mean(0)
    return xc.T @ yc / len(x)


def fit_lam(d, dz):
    """L_LAM 최소해: z = U^T (o' - W o), U = 잔차 공분산의 상위 d_z 고유벡터."""
    o, op = d["o"], d["op"]
    Soo = cov(o, o)
    W = cov(op, o) @ np.linalg.pinv(Soo, rcond=1e-8)
    r = (op - op.mean(0)) - (o - o.mean(0)) @ W.T
    ev, evec = np.linalg.eigh(cov(r, r))
    U = evec[:, ::-1][:, :dz]
    return {"U": U, "W": W, "mo": o.mean(0), "mop": op.mean(0), "kind": "lam"}


def fit_xexo(d, dz):
    """L_X-exo 단독 최소해 (부록 B.2, 식 29-33). u = o'-o, v = [o~, u~], o로 직교화한 뒤 저계수 회귀."""
    o, op, ot, opt = d["o"], d["op"], d["ot"], d["opt"]
    u = op - o
    ut = opt - ot
    v = np.concatenate([ot, ut], 1)
    so = cov(o, o)
    pinv = np.linalg.pinv(so, rcond=1e-8)
    gu = cov(u, o) @ pinv
    gv = cov(v, o) @ pinv
    u_p = (u - u.mean(0)) - (o - o.mean(0)) @ gu.T
    v_p = (v - v.mean(0)) - (o - o.mean(0)) @ gv.T
    Svv = cov(v_p, v_p)
    ev, evec = np.linalg.eigh(Svv)
    keep = ev > 1e-8 * ev.max()
    Sih = evec[:, keep] @ np.diag(ev[keep] ** -0.5) @ evec[:, keep].T       # Svv^{-1/2}
    Sh = evec[:, keep] @ np.diag(ev[keep] ** 0.5) @ evec[:, keep].T
    M = cov(u_p, v_p) @ Sih
    Uu, Ss, Vt = np.linalg.svd(M, full_matrices=False)
    Mk = (Uu[:, :dz] * Ss[:dz]) @ Vt[:dz]
    K = Mk @ Sih                                                           # do x 2do, 계수 <= dz
    # K = B [C + D, D] 에서 B = 왼쪽 특이벡터, [Z1, Z2] = 나머지
    Ub, Sb, Vb = np.linalg.svd(K, full_matrices=False)
    Z = (Sb[:dz, None] * Vb[:dz])                                          # dz x 2do
    Z1, Z2 = Z[:, :DO], Z[:, DO:]
    D, C = Z2, Z1 - Z2
    loss = float(np.mean(np.sum((u_p - v_p @ K.T) ** 2, 1)))
    return {"C": C, "D": D, "kind": "xexo", "loss": loss, "K": K, "u_p": u_p, "v_p": v_p}


def encode(m, o, op):
    if m["kind"] == "lam":
        return (op - m["mop"] - (o - m["mo"]) @ m["W"].T) @ m["U"]
    return o @ m["C"].T + op @ m["D"].T


def nmse(m, dtr, dte):
    ztr, zte = encode(m, dtr["o"], dtr["op"]), encode(m, dte["o"], dte["op"])
    X = np.c_[ztr, np.ones(len(ztr))]
    Mw = np.linalg.lstsq(X, dtr["a"], rcond=None)[0]
    pred = np.c_[zte, np.ones(len(zte))] @ Mw
    return float(np.mean(np.sum((pred - dte["a"]) ** 2, 1)) / np.mean(np.sum((dte["a"] - dte["a"].mean(0)) ** 2, 1)))


def leak(m, par, dte, p, n=3000):
    """Var_xi'(z | s, xi, a) / E||z||^2 (개입 판과 데이터 분포 판)."""
    H, off = par["H"], par["off"]
    idx = np.arange(min(n, len(dte["s"])))
    s, a, xi, o = dte["s"][idx], dte["a"][idx], dte["xi"][idx], dte["o"][idx]
    s2 = s + a
    zs = []
    for k in range(NXI):
        opk = s2 @ H[k].T + off[k]
        zs.append(encode(m, o, opk))
    zs = np.stack(zs)                                           # (nxi, n, dz)
    wu = np.full(NXI, 1.0 / NXI)
    wd = np.full((NXI, len(idx)), p / (NXI - 1))
    wd[xi, np.arange(len(idx))] = 1 - p
    zbar_u = np.tensordot(wu, zs, 1)
    var_u = np.einsum("k,knd->n", wu, (zs - zbar_u) ** 2)
    zbar_d = np.einsum("kn,knd->nd", wd, zs)
    var_d = np.einsum("kn,knd->n", wd, (zs - zbar_d) ** 2)
    nz = np.mean(np.sum(encode(m, o, dte["op"][idx]) ** 2, 1))
    return float(var_u.mean() / nz), float(var_d.mean() / nz)


def run_cell(model, alpha, p, dz, seed, remedy=False):
    rng = np.random.default_rng(1000 * seed + 7)
    par = make_params(rng, alpha, model)
    dtr = gen(rng, par, p, NTRAJ, with_cf=remedy)
    dte = gen(rng, par, p, NTRAJ, with_cf=False)
    out = {}
    m = fit_lam(dtr, dz)
    out["lam_nmse"] = nmse(m, dtr, dte)
    out["lam_nvar_int"], out["lam_nvar_dat"] = leak(m, par, dte, p)
    if remedy:
        mx = fit_xexo(dtr, dz)
        out["xexo_nmse"] = nmse(mx, dtr, dte)
        out["xexo_nvar_int"], out["xexo_nvar_dat"] = leak(mx, par, dte, p)
        out["xexo_loss"] = mx["loss"]
    return out


def agg(rows):
    keys = rows[0].keys()
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))] for k in keys}


def cov_rank_check():
    """명제 4.2의 비퇴화 조건: 같은 (s, xi, a)에서 xi'만 바뀔 때 o'의 공분산 계수."""
    rng = np.random.default_rng(0)
    par = make_params(rng, 1.0, "mult")
    s2 = rng.normal(0, 1, DS)
    Y = np.stack([par["H"][k] @ s2 for k in range(NXI)])          # xi'를 균등하게 바꾼 o'
    sv = np.linalg.svd(Y - Y.mean(0), compute_uv=False)
    return {"rank_of_Cov_over_xi_prime": int((sv > 1e-9 * sv.max()).sum()), "d_o": DO, "n_xi": NXI,
            "needed_n_xi_for_PD": DO + 1}


def main():
    t0 = time.time()
    res = {"assumptions": {"n_xi": NXI, "T": T, "n_traj_train": NTRAJ, "n_traj_test": NTRAJ, "d_s": DS, "d_a": DA, "d_o": DO,
                           "H0_R_entry_std": "1/sqrt(d_s)", "s0": 0, "seeds": SEEDS,
                           "note": "논문 표 1에 n_xi, T, alpha, p_switch 격자, H_0의 규모가 없어 가정한 값"},
           "pd_check": cov_rank_check()}
    # 통찰 1: p_switch 스윕 (mult, alpha = 1.0), d_z = 8, 16
    ps = [0.0, 0.05, 0.12, 0.3, 0.6]
    res["sweep_p"] = {}
    for dz in (8, 16):
        for p in ps:
            res["sweep_p"][f"dz{dz}_p{p}"] = agg([run_cell("mult", 1.0, p, dz, sd) for sd in SEEDS])
    # 통찰 2: alpha 스윕 (mult, add) x p in {0, 0.12, 0.6}, d_z = 8
    als = [0.5, 1.0, 1.5, 2.0]
    res["sweep_alpha"] = {}
    for model in ("mult", "add"):
        for p in (0.0, 0.12, 0.6):
            for al in als:
                res["sweep_alpha"][f"{model}_p{p}_a{al}"] = agg([run_cell(model, al, p, 8, sd) for sd in SEEDS])
    # 교차 외생 재구성(L_X-exo 단독 최소해) 대 L_LAM 최소해, mult, alpha = 1.0, d_z = 8
    res["xexo"] = {}
    for p in (0.05, 0.3, 0.6):
        res["xexo"][f"p{p}"] = agg([run_cell("mult", 1.0, p, 8, sd, remedy=True) for sd in SEEDS])
    # 외생 상태 수 n_xi 민감도 (논문에 n_xi가 없음). mult, alpha = 1.0, p = 0.3, d_z = 8
    res["sweep_nxi"] = {}
    for n in (4, 8, 16, 32):
        set_nxi(n)
        res["sweep_nxi"][f"nxi{n}"] = agg([run_cell("mult", 1.0, 0.3, 8, sd, remedy=True) for sd in SEEDS[:2]])
    set_nxi(8)
    res["runtime_sec"] = round(time.time() - t0, 1)
    (HERE / "toy_linear_lam_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("runtime", res["runtime_sec"], "s")
    print("pd_check", res["pd_check"])
    for k, v in res["sweep_p"].items():
        print(k, "nmse %.3f  nvar_int %.3f  nvar_dat %.3f" % (v["lam_nmse"][0], v["lam_nvar_int"][0], v["lam_nvar_dat"][0]))
    for k, v in res["sweep_alpha"].items():
        print(k, "nmse %.3f" % v["lam_nmse"][0])
    for k, v in res["sweep_nxi"].items():
        print(k, "lam %.3f  xexo %.3f" % (v["lam_nmse"][0], v["xexo_nmse"][0]), "nvar_int lam %.3f xexo %.3f" % (v["lam_nvar_int"][0], v["xexo_nvar_int"][0]))
    for k, v in res["xexo"].items():
        print(k, "lam %.3f  xexo %.3f" % (v["lam_nmse"][0], v["xexo_nmse"][0]), "nvar_int lam %.3f xexo %.3f" % (v["lam_nvar_int"][0], v["xexo_nvar_int"][0]))


if __name__ == "__main__":
    main()
