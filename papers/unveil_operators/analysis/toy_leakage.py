"""평가 설계가 운영자 정보 누출 수치를 얼마나 바꾸는지 보는 합성 토이 (numpy만, 수 초).

공식 코드와 데이터를 쓰지 않는다. 생성 분포는 우리가 정한 것이라 비율보다 방향과 크기 순서를 보는 실험이다.

T1  같은 운영자 시험 시연이 학습에 그대로(또는 좌우 거울 사본으로) 들어갈 때 재식별 정확도가 얼마나 오르는가
T2  처음 보는 운영자 99명으로 체크포인트를 고르면 그 99명에서 잰 정확도가 새 99명보다 얼마나 높게 나오는가
T3  익명화 뒤 공격자가 다시 학습하지 않는 경우(비적응)와 다시 학습하는 경우(적응)의 차이
T4  저역 통과(평활)만으로 속도 특징 기반 재식별과 가속도·저크가 함께 줄어드는 정도
T5  뿌리 이동을 사람 키 비율로 축척하면, 고정된 과제 거리에서 '키가 클수록 이동 범위가 작다'는 상관이 생기는가

실행: python3 analysis/toy_leakage.py   → analysis/toy_leakage_results.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
OUT = ANA / "toy_leakage_results.json"
DIG = json.loads((ANA / "digitize_results.json").read_text(encoding="utf-8"))


def softmax_ridge_fit(X, y, n_class, lam=1.0):
    """원-핫 목표에 대한 릿지 회귀(선형 분류기). 닫힌 해."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    Y = np.eye(n_class)[y]
    W = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y)
    return W


def ridge_predict(W, X):
    return (np.hstack([X, np.ones((len(X), 1))]) @ W).argmax(1)


def nn1_predict(Xtr, ytr, Xte):
    d = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ Xtr.T + (Xtr ** 2).sum(1)[None, :]
    return ytr[d.argmin(1)]


def ncm_predict(Xtr, ytr, Xte, n_class):
    C = np.stack([Xtr[ytr == c].mean(0) for c in range(n_class)])
    d = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ C.T + (C ** 2).sum(1)[None, :]
    return d.argmin(1)


# ------------------------------------------------------------------ T1
def t1(seed=1, n_op=120, n_demo=30, d=24, n_action=8, s_style=1.0, s_clip=1.0, crops=(0.3, 0.6, 1.0)):
    rng = np.random.default_rng(seed)
    style = rng.normal(0, s_style, (n_op, d))
    action = rng.normal(0, 1.5, (n_action, d))
    perm = np.r_[d // 2:d, 0:d // 2]                      # 좌우 맞바꿈
    sign = np.where(np.arange(d) % 3 == 0, -1.0, 1.0)     # 일부 축 부호 반전
    mirror = lambda X: X[:, perm] * sign                  # noqa: E731
    clips, ops = [], []
    for i in range(n_op):
        a = rng.integers(0, n_action, n_demo)
        clips.append(action[a] + style[i] + rng.normal(0, s_clip, (n_demo, d)))
        ops.append(np.full(n_demo, i))
    clips, ops = np.vstack(clips), np.concatenate(ops)
    is_eval = np.zeros(len(ops), bool)
    for i in range(n_op):
        idx = np.where(ops == i)[0]
        is_eval[rng.choice(idx, int(round(0.2 * len(idx))), replace=False)] = True
    res = {}
    for s_crop in crops:
        crop = lambda X: X + rng.normal(0, s_crop, X.shape)   # noqa: E731  같은 시연의 다른 구간(자르기) 흉내
        Xte, yte = crop(clips[is_eval]), ops[is_eval]
        settings = {
            "clean_holdout": (clips[~is_eval], ops[~is_eval]),
            "holdout_and_mirror_in_train": (np.vstack([clips, mirror(clips)]), np.concatenate([ops, ops])),
        }
        for name, (Xtr, ytr) in settings.items():
            Xtr_c = crop(Xtr)
            W = softmax_ridge_fit(Xtr_c, ytr, n_op, lam=10.0)
            res[f"crop{s_crop}_{name}"] = {
                "1nn": round(float((nn1_predict(Xtr_c, ytr, Xte) == yte).mean()), 3),
                "linear": round(float((ridge_predict(W, Xte) == yte).mean()), 3),
                "class_mean": round(float((ncm_predict(Xtr_c, ytr, Xte, n_op) == yte).mean()), 3),
            }
    return {"params": dict(n_op=n_op, n_demo=n_demo, d=d, s_style=s_style, s_clip=s_clip, crops=list(crops)), "reid_top1": res,
            "chance": round(1 / n_op, 4)}


# ------------------------------------------------------------------ T2
def t2(seed=2, n_test=99, R=400, mu=0.80, sd_op=1.5, taus=(0.25, 0.5, 1.0), epochs=(20, 100, 400)):
    rng = np.random.default_rng(seed)
    logit = lambda p: np.log(p / (1 - p))                 # noqa: E731
    sig = lambda z: 1 / (1 + np.exp(-z))                  # noqa: E731
    # 운영자별 난이도: 운영자 평균 정확도가 mu가 되도록 중심을 맞춘다
    base = logit(mu) + 0.0
    zgrid = rng.normal(0, sd_op, 200000)
    shift = 0.0
    for _ in range(30):                                   # 평균 sig(base+shift+z) = mu 가 되게 보정
        m = sig(base + shift + zgrid).mean()
        shift += (mu - m) * 4
    out = {}
    for tau in taus:
        for E in epochs:
            sel, fresh = [], []
            for _ in range(R):
                z_test = rng.normal(0, sd_op, n_test)
                z_new = rng.normal(0, sd_op, n_test)
                eta = rng.normal(0, tau, (E, n_test))
                acc = sig(base + shift + z_test[None, :] + eta).mean(1)   # 운영자마다 시퀀스가 많아 기대값으로 봄
                e_star = int(acc.argmax())
                sel.append(acc[e_star])
                eta_new = rng.normal(0, tau, n_test)
                fresh.append(sig(base + shift + z_new + eta_new).mean())
            out[f"tau{tau}_E{E}"] = {"selected_on_test": round(100 * float(np.mean(sel)), 2),
                                     "same_checkpoint_new_99": round(100 * float(np.mean(fresh)), 2),
                                     "optimism_pp": round(100 * float(np.mean(sel) - np.mean(fresh)), 2)}
    return {"params": dict(n_test=n_test, R=R, mu=mu, sd_op=sd_op), "results": out}


# ------------------------------------------------------------------ T3
def t3(seed=3, n_op=60, n_demo=40, d=24, alphas=(0.0, 0.3, 0.5, 0.7, 0.9), n_dummy=3, s_style=0.8, s_clip=1.0):
    rng = np.random.default_rng(seed)
    style = rng.normal(0, s_style, (n_op, d))
    gender = rng.integers(0, 2, n_op)
    style[:, 0] += np.where(gender == 1, 1.0, -1.0)       # 성별과 연결된 축
    action = rng.normal(0, 1.5, (6, d))
    X, y = [], []
    for i in range(n_op):
        a = rng.integers(0, 6, n_demo)
        X.append(action[a] + style[i] + rng.normal(0, s_clip, (n_demo, d)))
        y.append(np.full(n_demo, i))
    X, y = np.vstack(X), np.concatenate(y)
    dummies = style[rng.choice(n_op, n_dummy, replace=False)]
    is_te = np.zeros(len(y), bool)
    for i in range(n_op):
        idx = np.where(y == i)[0]
        is_te[rng.choice(idx, n_demo // 4, replace=False)] = True
    Xtr, ytr, Xte, yte = X[~is_te], y[~is_te], X[is_te], y[is_te]
    g_tr, g_te = gender[ytr], gender[yte]
    Wr = softmax_ridge_fit(Xtr, ytr, n_op, lam=10.0)
    Wg = softmax_ridge_fit(Xtr, g_tr, 2, lam=10.0)
    out = {"params": dict(n_op=n_op, n_dummy=n_dummy, s_style=s_style), "chance_reid": round(1 / n_op, 4),
           "original": {"reid": round(float((ridge_predict(Wr, Xte) == yte).mean()), 3),
                        "gender": round(float((ridge_predict(Wg, Xte) == g_te).mean()), 3)}, "by_alpha": {}}
    for alpha in alphas:
        def anonymize(Xin, yin):
            # 운영자 성분을 alpha만큼 지우고, 창마다 고른 더미 운영자 성분을 더한다 (공개 코드의 '더미 풀' 방식을 흉내)
            pick = dummies[rng.integers(0, n_dummy, len(Xin))]
            return Xin - alpha * style[yin] + pick
        Atr, Ate = anonymize(Xtr, ytr), anonymize(Xte, yte)
        Wr_a = softmax_ridge_fit(Atr, ytr, n_op, lam=10.0)
        Wg_a = softmax_ridge_fit(Atr, g_tr, 2, lam=10.0)
        out["by_alpha"][f"a{alpha}"] = {
            "reid_nonadaptive": round(float((ridge_predict(Wr, Ate) == yte).mean()), 3),
            "reid_adaptive": round(float((ridge_predict(Wr_a, Ate) == yte).mean()), 3),
            "gender_nonadaptive": round(float((ridge_predict(Wg, Ate) == g_te).mean()), 3),
            "gender_adaptive": round(float((ridge_predict(Wg_a, Ate) == g_te).mean()), 3),
        }
    return out


# ------------------------------------------------------------------ T4
def t4(seed=4, n_op=20, n_demo=24, T=256, fps=30.0, n_ch=6, windows=(1, 3, 5, 9, 13, 17)):
    """서명이 느린 템포에 있는 경우(a)와 빠른 떨림에 있는 경우(b)를 따로 만들고, 같은 이동 평균을 건다."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps

    def make(regime):
        tempo = rng.uniform(0.5, 2.0, n_op) if regime == "slow_tempo" else np.full(n_op, 1.0)
        jit = rng.uniform(0.05, 0.4, n_op) if regime == "fast_jitter" else np.full(n_op, 0.15)
        jit_f = rng.uniform(5.0, 8.0, n_op) if regime == "fast_jitter" else np.full(n_op, 6.5)

        def demo(i):
            ph = rng.uniform(0, 2 * np.pi, n_ch)
            amp = rng.uniform(0.6, 1.2, n_ch)                                 # 진폭은 시연마다 무작위(운영자 정보 아님)
            f = tempo[i] * rng.uniform(0.99, 1.01)
            x = amp[:, None] * np.sin(2 * np.pi * f * t[None, :] + ph[:, None])
            x += jit[i] * np.sin(2 * np.pi * jit_f[i] * rng.uniform(0.99, 1.01) * t[None, :] + rng.uniform(0, 2 * np.pi, (n_ch, 1)))
            return x + rng.normal(0, 0.02, x.shape)
        return [(demo(i), i) for i in range(n_op) for _ in range(n_demo)]

    def smooth(x, w):
        if w <= 1:
            return x
        k = np.ones(w) / w
        pad = np.pad(x, ((0, 0), (w // 2, w // 2)), mode="edge")
        return np.stack([np.convolve(r, k, mode="valid") for r in pad])

    def feats(x):
        # 모수형 특징: 느린 대역(0.3–3 Hz) 봉우리 주파수, 빠른 대역(4–10 Hz) 봉우리 주파수, 빠른 대역 에너지 비율(로그)
        xc = x - x.mean(1, keepdims=True)
        nfft = 4096
        spec = (np.abs(np.fft.rfft(xc, n=nfft, axis=1)) ** 2).mean(0)
        f = np.fft.rfftfreq(nfft, 1 / fps)
        lo, hi = (f > 0.3) & (f < 3.0), (f > 4.0) & (f < 10.0)
        f_lo = f[lo][np.argmax(spec[lo])]
        f_hi = f[hi][np.argmax(spec[hi])]
        p_hi = np.log(spec[hi].sum() / spec[lo].sum() + 1e-9)
        return np.array([f_lo, f_hi, p_hi])

    def kin(x):
        v = np.diff(x, axis=1) * fps
        a = np.diff(v, axis=1) * fps
        j = np.diff(a, axis=1) * fps
        return np.abs(a).mean(), np.abs(j).mean()

    out = {}
    for regime in ("slow_tempo", "fast_jitter"):
        data = make(regime)
        ys = np.array([i for _, i in data])
        is_te = np.zeros(len(data), bool)
        for i in range(n_op):
            idx = np.where(ys == i)[0]
            is_te[idx[: n_demo // 4]] = True
        base = None
        out[regime] = {}
        for w in windows:
            sm = [smooth(x, w) for x, _ in data]
            F = np.stack([feats(x) for x in sm])
            Ftr, ytr_ = F[~is_te], ys[~is_te]
            cm = np.stack([Ftr[ytr_ == c].mean(0) for c in range(n_op)])
            within = np.mean([Ftr[ytr_ == c].var(0) for c in range(n_op)], axis=0) + 1e-12
            fisher = cm.var(0) / within                    # 공격자가 학습 시연으로 특징마다 정한 가중(대각 LDA + Fisher 비)
            Fw = F * np.sqrt(fisher / within)
            acc = float((ncm_predict(Fw[~is_te], ytr_, Fw[is_te], n_op) == ys[is_te]).mean())
            ka = np.mean([kin(x) for x in sm[:240]], axis=0)
            rmse = float(np.mean([np.sqrt(np.mean((s - x) ** 2)) for s, (x, _) in zip(sm[:240], data[:240])]))
            if base is None:
                base = ka
            out[regime][f"w{w}"] = {"window_s": round(w / fps, 3), "reid_top1": round(acc, 3),
                                    "acc_ratio": round(float(ka[0] / base[0]), 3), "jerk_ratio": round(float(ka[1] / base[1]), 3),
                                    "rmse_to_original": round(rmse, 3)}
    return {"params": dict(n_op=n_op, n_demo=n_demo, fps=fps, n_ch=n_ch), "chance": round(1 / n_op, 3), "by_regime": out}


# ------------------------------------------------------------------ T5
def t5(seed=5, R=200, cvs=(0.05, 0.1, 0.19, 0.3, 0.5), n_per_activity=60):
    rng = np.random.default_rng(seed)
    a = DIG["figA1"]["height"]
    heights = np.repeat(np.array(a["bin_lower_edges"], float) + 0.5, a["counts"])
    h_robot = 132.0
    out = {}
    for cv in cvs:
        rs_scaled, rs_raw, rs_stride = [], [], []
        for _ in range(R):
            h = rng.choice(heights, n_per_activity, replace=False)
            d_task = 1.0 * (1 + cv * rng.standard_normal(n_per_activity))          # 환경이 정한 거리(키와 무관)
            rom_scaled = (h_robot / h) * d_task                                       # 키 비율로 축척한 뿌리 이동
            rom_raw = d_task                                                          # 축척 없음
            d_stride = (h / 175.0) * (1 + cv * rng.standard_normal(n_per_activity))   # 보폭처럼 키에 비례하는 거리
            rs_scaled.append(np.corrcoef(rom_scaled, h)[0, 1])
            rs_raw.append(np.corrcoef(rom_raw, h)[0, 1])
            rs_stride.append(np.corrcoef((h_robot / h) * d_stride, h)[0, 1])
        out[f"cv{cv}"] = {"r_fixed_distance_scaled": round(float(np.mean(rs_scaled)), 3),
                          "r_fixed_distance_unscaled": round(float(np.mean(rs_raw)), 3),
                          "r_stride_distance_scaled": round(float(np.mean(rs_stride)), 3)}
    sd_logh = float(np.std(np.log(heights)))
    return {"params": dict(h_robot_cm=h_robot, n_per_activity=n_per_activity, R=R), "sd_log_height": round(sd_logh, 4),
            "cv_for_r_minus_0.25_analytic": round(sd_logh * np.sqrt(1 / 0.25 ** 2 - 1), 3), "results": out}


def main():
    res = {"T1": t1(), "T2": t2(), "T3": t3(), "T4": t4(), "T5": t5()}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("T1", json.dumps(res["T1"]["reid_top1"]))
    print("T2", json.dumps(res["T2"]["results"]))
    print("T3", json.dumps({k: res["T3"][k] for k in ("original", "by_alpha")}))
    print("T4", json.dumps(res["T4"]["by_regime"]))
    print("T5", json.dumps(res["T5"]))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
