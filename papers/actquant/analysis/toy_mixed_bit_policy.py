"""CPU 토이: 작은 MLP 행동 정책에서 텐서별 혼합 비트와 행동 인지 척도 최적화를 같은 평균 bpw로 비교한다.

ActQuant(arXiv:2605.24011)의 두 단계를 작게 옮긴다.
  - 1단계(텐서 간 비트 할당): 행렬마다 형식 하나를 고르고 평균 bpw 예산 안에서 탐욕 할당
    (논문 식 (6): Σ_ℓ E_ℓ², E_ℓ = S·2^(-2b), 이득/비트 최대 업그레이드).
    점수 S는 (a) 행동 손실의 경험적 Fisher 대각 합, (b) 논문 식 (5)의 HSIC(RBF 커널),
    (c) 공개 코드식 HSIC 점수(sens = F_out - F_in, 행동 Y는 선형 커널), (d) 보정 세트에서 잰 단독 손상(참고용),
    (e) 같은 예산의 무작위 할당.
  - 2단계(텐서 안 척도): 블록 32개 원소마다 비대칭 척도·최솟값을 (i) 최소·최대값 그대로(RTN),
    (ii) 가중치 없는 MSE 탐색, (iii) 크기 가중 sqrt(σ²+w²), (iv) Fisher × sqrt(σ²+w²)(논문 식 (10))로 고른다.
형식 Kn: n비트 부호 + 블록(32)마다 6비트 척도·6비트 최솟값 + 256개 묶음마다 fp16 두 개
  → bpw = n + 12/32 + 32/256 = n + 0.5 (llama.cpp Q4_K와 같은 구조를 n비트로 일반화).
과제: 2차원 점 질량을 장애물을 돌아 목표로 보내는 폐루프 제어(60걸음). 전문가는 퍼텐셜장 제어기,
정책은 DART식 잡음 시연으로 행동 회귀 학습. 행동 헤드(마지막 64→2)와 편향은 양자화하지 않는다.
실행: python3 analysis/toy_mixed_bit_policy.py → analysis/toy_mixed_bit_policy_results.json (약 1분, numpy·scipy)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("toy_mixed_bit_policy_results.json")
CFG = dict(seeds=[0, 1, 2], n_demo_eps=1500, T=60, dt=0.1, dart_noise=0.3, distractor_dims=20,
           layers=[32, 128, 128, 128, 128, 128, 128, 64, 64, 2], train_steps=2500, batch=256, lr=1e-3,
           n_calib_eps=30, n_hsic=512, n_test_eps=300, n_test_states=4096, block=32, superblock=256,
           types=[2, 3, 4, 5, 6], budgets=[3.0, 3.5, 4.0], n_random=20, obstacle_r=0.15, goal_tol=0.1)
OVERHEAD = 12 / CFG["block"] + 32 / CFG["superblock"]  # 0.5 bpw


def bpw(n):
    return n + OVERHEAD


# ---------------------------------------------------------------- 환경과 전문가
def reset(rng, n):
    p = rng.uniform(-0.9, 0.9, (n, 2))
    g = rng.uniform(-0.9, 0.9, (n, 2))
    far = np.linalg.norm(g - p, axis=1) < 0.8
    while far.any():
        g[far] = rng.uniform(-0.9, 0.9, (far.sum(), 2))
        far = np.linalg.norm(g - p, axis=1) < 0.8
    o = 0.5 * (p + g) + rng.normal(0, 0.08, (n, 2))
    return p, np.zeros((n, 2)), g, o


def observe(p, v, g, o, rng):
    base = np.concatenate([p, v, g, o, g - p, o - p], 1)
    return np.concatenate([base, rng.normal(0, 1, (len(p), CFG["distractor_dims"]))], 1)


def expert(p, v, g, o):
    a = 2.0 * (g - p) - 1.2 * v
    d = p - o
    dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    dh = d / dist
    perp = np.stack([-dh[:, 1], dh[:, 0]], 1)
    s = np.sign(np.sum(perp * (g - p), 1, keepdims=True))
    s[s == 0] = 1
    w = np.clip((0.55 - dist) / 0.40, 0, 1) ** 2
    a = a + 5.0 * w * (dh + 1.5 * s * perp)
    return np.clip(a, -1, 1)


def step(p, v, a):
    v = v + CFG["dt"] * 2.0 * a
    return p + CFG["dt"] * v, v


def rollout(policy, rng, n, noise=0.0, record=False):
    p, v, g, o = reset(rng, n)
    mind = np.full(n, np.inf)
    O, A = [], []
    for _ in range(CFG["T"]):
        ob = observe(p, v, g, o, rng)
        ae = expert(p, v, g, o)
        if record:
            O.append(ob)
            A.append(ae)
        a = ae if policy is None else np.clip(policy(ob), -1, 1)
        if noise > 0:
            a = np.clip(a + rng.normal(0, noise, a.shape), -1, 1)
        p, v = step(p, v, a)
        mind = np.minimum(mind, np.linalg.norm(p - o, axis=1))
    fd = np.linalg.norm(p - g, axis=1)
    succ = (fd < CFG["goal_tol"]) & (mind > CFG["obstacle_r"])
    if record:
        return succ, fd, np.concatenate(O), np.concatenate(A)
    return succ, fd


# ---------------------------------------------------------------- MLP
def init(rng):
    L = CFG["layers"]
    return [(rng.normal(0, math.sqrt(1.0 / L[i]), (L[i + 1], L[i])), np.zeros(L[i + 1])) for i in range(len(L) - 1)]


def forward(params, x, keep=False):
    hs, h = [x], x
    for i, (W, b) in enumerate(params):
        z = h @ W.T + b
        h = z if i == len(params) - 1 else np.tanh(z)
        hs.append(h)
    return (h, hs) if keep else h


def train(params, X, Y, rng):
    m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, CFG["train_steps"] + 1):
        idx = rng.integers(0, len(X), CFG["batch"])
        out, hs = forward(params, X[idx], keep=True)
        delta = 2 * (out - Y[idx]) / len(idx)
        lr = CFG["lr"] * (0.1 if t > 0.8 * CFG["train_steps"] else 1.0)
        for i in range(len(params) - 1, -1, -1):
            W, b = params[i]
            gW, gb = delta.T @ hs[i], delta.sum(0)
            if i > 0:
                delta = (delta @ W) * (1 - hs[i] ** 2)
            for j, g in enumerate((gW, gb)):
                mm = b1 * m[i][j] + (1 - b1) * g
                vv = b2 * v[i][j] + (1 - b2) * g * g
                m[i] = (mm, m[i][1]) if j == 0 else (m[i][0], mm)
                v[i] = (vv, v[i][1]) if j == 0 else (v[i][0], vv)
                upd = lr * (mm / (1 - b1 ** t)) / (np.sqrt(vv / (1 - b2 ** t)) + eps)
                params[i] = (params[i][0] - upd, params[i][1]) if j == 0 else (params[i][0], params[i][1] - upd)
    return params


def fisher_diag(params, X, Y):
    """표본별 손실 L_d = ||π(o_d) - a*_d||² 의 경험적 Fisher 대각: mean_d (δ_d²)(h_d²)ᵀ (표본별 정확)."""
    out, hs = forward(params, X, keep=True)
    delta = 2 * (out - Y)
    F = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        F[i] = (delta ** 2).T @ (hs[i] ** 2) / len(X)
        if i > 0:
            delta = (delta @ params[i][0]) * (1 - hs[i] ** 2)
    return F, hs


# ---------------------------------------------------------------- HSIC
def rbf(Z):
    sq = np.sum(Z * Z, 1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
    med = np.median(D[np.triu_indices(len(Z), 1)])
    return np.exp(-D / max(med, 1e-12))


def hsic(K, L):
    n = len(K)
    H = np.eye(n) - 1.0 / n
    return float(np.sum((H @ K) * (H @ L).T) / (n - 1) ** 2)


# ---------------------------------------------------------------- 블록 양자화 (Kn 형식)
def quantize(W, n, omega=None, mode="fisher"):
    B, SB = CFG["block"], CFG["superblock"]
    w = W.reshape(-1, B)
    Lv = 2 ** n - 1
    mn, mx = w.min(1, keepdims=True), w.max(1, keepdims=True)
    rg = np.maximum(mx - mn, 1e-12)
    if mode == "rtn":
        s, m = rg / Lv, mn
    else:
        if mode == "mse":
            om = np.ones_like(w)
        else:
            sig2 = np.repeat((W.reshape(-1, SB) ** 2).mean(1), SB // B)[:, None]
            om = np.sqrt(sig2 + w ** 2)
            if mode == "fisher":
                f = omega.reshape(-1, B)
                om = om * (f + 1e-6 * f.mean())
        best_err = np.full((len(w), 1), np.inf)
        s, m = rg / Lv, mn.copy()
        for fr in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
            ss, mm = fr * rg / Lv, mn + (1 - fr) * rg / 2
            for _ in range(4):
                q = np.clip(np.rint((w - mm) / ss), 0, Lv)
                Sw, Sq, Sqq = om.sum(1, keepdims=True), (om * q).sum(1, keepdims=True), (om * q * q).sum(1, keepdims=True)
                Sx, Sqx = (om * w).sum(1, keepdims=True), (om * q * w).sum(1, keepdims=True)
                det = Sw * Sqq - Sq ** 2
                ok = det > 1e-20 * np.maximum(Sw * Sqq, 1e-30)
                s_new = np.where(ok, (Sw * Sqx - Sq * Sx) / np.where(ok, det, 1), ss)
                m_new = np.where(ok, (Sqq * Sx - Sq * Sqx) / np.where(ok, det, 1), mm)
                good = ok & (s_new > 1e-12)
                ss, mm = np.where(good, s_new, ss), np.where(good, m_new, mm)
            q = np.clip(np.rint((w - mm) / ss), 0, Lv)
            err = (om * (w - (ss * q + mm)) ** 2).sum(1, keepdims=True)
            better = err < best_err
            s, m, best_err = np.where(better, ss, s), np.where(better, mm, m), np.where(better, err, best_err)
    # 척도·최솟값을 256개 묶음(블록 8개)마다 6비트로 양자화, 묶음 척도는 fp16
    nb = SB // B
    s8, m8 = s.reshape(-1, nb), m.reshape(-1, nb)
    d = np.float16(s8.max(1, keepdims=True) / 63).astype(np.float64)
    d = np.where(d > 0, d, 1e-12)
    sq_ = np.clip(np.rint(s8 / d), 1, 63) * d
    dm = np.float16(np.abs(m8).max(1, keepdims=True) / 31).astype(np.float64)
    dm = np.where(dm > 0, dm, 1e-12)
    mq = np.clip(np.rint(m8 / dm), -31, 31) * dm
    sq_, mq = sq_.reshape(-1, 1), mq.reshape(-1, 1)
    q = np.clip(np.rint((w - mq) / sq_), 0, Lv)
    return (sq_ * q + mq).reshape(W.shape)


# ---------------------------------------------------------------- 할당
def greedy(sizes, err_fn, budget, objective="sq"):
    """모든 행렬을 가장 싼 형식에서 시작해 (목적 감소)/추가 비트가 가장 큰 업그레이드를 예산 안에서 반복."""
    types = CFG["types"]
    idx = [0] * len(sizes)
    total = sum(sizes)
    bits = sum(bpw(types[0]) * s for s in sizes)

    def obj(j, k):
        e = err_fn(j, types[k])
        return e * e if objective == "sq" else e
    while True:
        best, bj = -np.inf, None
        for j, s in enumerate(sizes):
            if idx[j] + 1 >= len(types):
                continue
            db = (bpw(types[idx[j] + 1]) - bpw(types[idx[j]])) * s
            if bits + db > budget * total + 1e-9:
                continue
            gain = (obj(j, idx[j]) - obj(j, idx[j] + 1)) / db
            if gain > best:
                best, bj = gain, j
        if bj is None or best <= 0:
            break
        bits += (bpw(types[idx[bj] + 1]) - bpw(types[idx[bj]])) * sizes[bj]
        idx[bj] += 1
    return [types[k] for k in idx], bits / total


def random_alloc(sizes, budget, rng):
    types = CFG["types"]
    idx = [0] * len(sizes)
    total = sum(sizes)
    bits = sum(bpw(types[0]) * s for s in sizes)
    while True:
        cand = [j for j in range(len(sizes)) if idx[j] + 1 < len(types)
                and bits + (bpw(types[idx[j] + 1]) - bpw(types[idx[j]])) * sizes[j] <= budget * total + 1e-9]
        if not cand:
            break
        j = cand[rng.integers(len(cand))]
        bits += (bpw(types[idx[j] + 1]) - bpw(types[idx[j]])) * sizes[j]
        idx[j] += 1
    return [types[k] for k in idx], bits / total


# ---------------------------------------------------------------- 한 시드
def run_seed(seed):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    _, _, X, Y = rollout(None, rng, CFG["n_demo_eps"], noise=CFG["dart_noise"], record=True)
    params = train(init(rng), X, Y, rng)
    nq = len(params) - 1  # 마지막 행동 헤드는 양자화하지 않음
    sizes = [params[i][0].size for i in range(nq)]

    # 보정 세트(학습과 다른 에피소드) / 시험 세트
    rc = np.random.default_rng(1000 + seed)
    _, _, Xc, Yc = rollout(None, rc, CFG["n_calib_eps"], noise=CFG["dart_noise"], record=True)
    rt = np.random.default_rng(2000 + seed)
    _, _, Xt, _ = rollout(None, rt, 80, noise=CFG["dart_noise"], record=True)
    Xt = Xt[np.random.default_rng(3000 + seed).choice(len(Xt), CFG["n_test_states"], replace=False)]
    ref_t = forward(params, Xt)
    ref_c = forward(params, Xc)

    def policy_of(ps):
        return lambda ob: forward(ps, ob)

    def evaluate(ps):
        ol = float(np.mean((forward(ps, Xt) - ref_t) ** 2))
        succ, fd = rollout(policy_of(ps), np.random.default_rng(5000 + seed), CFG["n_test_eps"])
        return {"openloop_mse": ol, "succ": int(succ.sum()), "n": CFG["n_test_eps"], "final_dist": float(fd.mean())}

    exp_succ, _ = rollout(None, np.random.default_rng(5000 + seed), CFG["n_test_eps"])
    fp = evaluate(params)
    F, hs = fisher_diag(params, Xc, Yc)

    # 2단계 절제: 균등 K2, K3에서 척도 선택 방식만 바꾼다
    stage2 = {}
    for n in (2, 3):
        for mode in ("rtn", "mse", "magnitude", "fisher"):
            ps = [(quantize(params[i][0], n, F[i], mode), params[i][1]) if i < nq else params[i] for i in range(len(params))]
            stage2[f"K{n}_{mode}"] = evaluate(ps)

    # 형식별 양자화 행렬 캐시(2단계는 Fisher 가중으로 고정, 논문 부록 I와 같은 통제)
    cache = {(i, n): quantize(params[i][0], n, F[i], "fisher") for i in range(nq) for n in CFG["types"]}

    def assemble(alloc):
        return [(cache[(i, alloc[i])], params[i][1]) if i < nq else params[i] for i in range(len(params))]

    # 점수
    sub = np.random.default_rng(4000 + seed).choice(len(Xc), CFG["n_hsic"], replace=False)
    KX, KY, LY = rbf(Xc[sub]), rbf(Yc[sub]), Yc[sub] @ Yc[sub].T
    s_fisher, s_hsic, s_code, s_meas = [], [], [], []
    for i in range(nq):
        W = params[i][0]
        rng_b = (W.reshape(-1, 32).max(1) - W.reshape(-1, 32).min(1))
        s_fisher.append(float((F[i].reshape(-1, 32) * (rng_b[:, None] ** 2)).sum()))
        Zout = (hs[i] @ W.T + params[i][1])[sub]
        Kz = rbf(Zout)
        s_hsic.append(-hsic(KX, Kz) + hsic(Kz, KY))
        Kin = rbf(hs[i][sub])
        f_out = -hsic(KX, Kz) + hsic(Kz, LY)
        f_in = -hsic(KX, Kin) + hsic(Kin, LY)
        s_code.append(f_out - f_in)
    meas = {}
    for i in range(nq):
        for n in CFG["types"]:
            ps = [(cache[(i, n)], params[i][1]) if j == i else params[j] for j in range(len(params))]
            meas[(i, n)] = float(np.mean((forward(ps, Xc) - ref_c) ** 2))
    s_meas = [meas[(i, 2)] for i in range(nq)]
    # 시험 세트에서 잰 단독 손상(점수 평가용 정답)
    truth = []
    for i in range(nq):
        ps = [(cache[(i, 2)], params[i][1]) if j == i else params[j] for j in range(len(params))]
        truth.append(float(np.mean((forward(ps, Xt) - ref_t) ** 2)))

    def rho(a):
        return float(stats.spearmanr(a, truth)[0])
    score_rank = {"spearman_vs_test_damage": {"fisher": rho(s_fisher), "hsic_paper": rho(s_hsic),
                                              "hsic_code_sens": rho(s_code), "measured_calib": rho(s_meas)},
                  "scores": {"fisher": s_fisher, "hsic_paper": s_hsic, "hsic_code_sens": s_code,
                             "measured_calib_K2": s_meas, "test_damage_K2": truth},
                  "per_element_damage_K2": [t / s for t, s in zip(truth, sizes)]}

    uniform = {f"K{n}": evaluate(assemble([n] * nq)) | {"bpw": bpw(n)} for n in (2, 3, 4)}
    alloc_res = {}
    for b in CFG["budgets"]:
        res_b = {}
        allocators = {
            "fisher": (lambda j, n: s_fisher[j] * 2.0 ** (-2 * n), "sq"),
            "hsic_paper": (lambda j, n: max(s_hsic[j], 0) * 2.0 ** (-2 * n), "sq"),
            "hsic_code_sens": (lambda j, n: max(s_code[j], 0) * 2.0 ** (-2 * n), "sq"),
            "measured_calib": (lambda j, n: meas[(j, n)], "lin"),
        }
        for name, (fn, obj) in allocators.items():
            alloc, ab = greedy(sizes, fn, b, obj)
            res_b[name] = evaluate(assemble(alloc)) | {"alloc": alloc, "bpw": ab}
        rr = np.random.default_rng(6000 + seed)
        rnd = []
        for _ in range(CFG["n_random"]):
            alloc, ab = random_alloc(sizes, b, rr)
            rnd.append(evaluate(assemble(alloc)) | {"alloc": alloc, "bpw": ab})
        res_b["random"] = {"openloop_mse_mean": float(np.mean([x["openloop_mse"] for x in rnd])),
                           "openloop_mse_min": float(np.min([x["openloop_mse"] for x in rnd])),
                           "succ_mean": float(np.mean([x["succ"] for x in rnd])),
                           "bpw_mean": float(np.mean([x["bpw"] for x in rnd])), "n_draws": len(rnd)}
        alloc_res[str(b)] = res_b
    n_quant = sum(sizes)
    n_rest = sum(params[i][1].size for i in range(len(params))) + params[-1][0].size
    return {"seed": seed, "train_seconds": round(time.time() - t0, 1), "expert_succ": int(exp_succ.sum()),
            "fp32": fp, "sizes": sizes, "stage2": stage2, "uniform": uniform, "alloc": alloc_res,
            "score_rank": score_rank,
            "full_policy_bpw_if_rest_fp16": {k: (bpw(n) * n_quant + 16 * n_rest) / (n_quant + n_rest)
                                             for k, n in (("K2", 2), ("K3", 3), ("K4", 4))},
            "quantized_fraction": n_quant / (n_quant + n_rest)}


def wilson(k, n):
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def main():
    t0 = time.time()
    runs = [run_seed(s) for s in CFG["seeds"]]
    S = len(runs)
    N = CFG["n_test_eps"] * S
    summ = {"fp32_succ": sum(r_["fp32"]["succ"] for r_ in runs), "expert_succ": sum(r_["expert_succ"] for r_ in runs), "n": N}
    summ["stage2"] = {k: {"openloop_mse_mean": float(np.mean([r_["stage2"][k]["openloop_mse"] for r_ in runs])),
                          "succ": sum(r_["stage2"][k]["succ"] for r_ in runs)} for k in runs[0]["stage2"]}
    summ["uniform"] = {k: {"openloop_mse_mean": float(np.mean([r_["uniform"][k]["openloop_mse"] for r_ in runs])),
                           "succ": sum(r_["uniform"][k]["succ"] for r_ in runs)} for k in runs[0]["uniform"]}
    summ["alloc"] = {}
    for b in map(str, CFG["budgets"]):
        d = {}
        for name in ("fisher", "hsic_paper", "hsic_code_sens", "measured_calib"):
            k = sum(r_["alloc"][b][name]["succ"] for r_ in runs)
            d[name] = {"openloop_mse_mean": float(np.mean([r_["alloc"][b][name]["openloop_mse"] for r_ in runs])),
                       "succ": k, "wilson": wilson(k, N),
                       "bpw": [round(r_["alloc"][b][name]["bpw"], 4) for r_ in runs],
                       "allocs": [r_["alloc"][b][name]["alloc"] for r_ in runs]}
        d["random"] = {"openloop_mse_mean": float(np.mean([r_["alloc"][b]["random"]["openloop_mse_mean"] for r_ in runs])),
                       "succ_mean": float(np.sum([r_["alloc"][b]["random"]["succ_mean"] for r_ in runs]))}
        kf, kh = d["fisher"]["succ"], d["hsic_paper"]["succ"]
        d["fisher_vs_hsic_paper_p"] = float(stats.fisher_exact([[kf, N - kf], [kh, N - kh]])[1])
        summ["alloc"][b] = d
    summ["spearman_mean"] = {k: float(np.mean([r_["score_rank"]["spearman_vs_test_damage"][k] for r_ in runs]))
                             for k in runs[0]["score_rank"]["spearman_vs_test_damage"]}
    out = {"config": CFG, "overhead_bpw": OVERHEAD, "type_bpw": {f"K{n}": bpw(n) for n in CFG["types"]},
           "seconds": round(time.time() - t0, 1), "summary": summ, "runs": runs}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
