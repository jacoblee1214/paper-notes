"""EgoTac 합성 토이 T1·T3 (numpy, scipy). 실행: python3 analysis/toy_metrics_split.py  -> analysis/toy_metrics_split_results.json

T1: OpenTouch 힘 동역학 지표(부록 E.3-E.4의 식 28-38)가 '아무 관계 없는 예측'에도 얼마를 주는지 잰다.
    합성 손 전체 힘 궤적(누르기 사건 + 센서 잡음)을 만들고, 정답을 아는 예측부터 상수·다른 편의 궤적·잡음까지
    여러 예측기에 논문 정의대로 force-cosine, rise/fall F1(문턱 eta = 1e-4), DFT-Pearson, 스펙트럼 수렴, 주 주파수 오차를 계산한다.
T3: 코드처럼 녹화를 150프레임 조각으로 자른 뒤 조각 단위로 9:1을 나누면, 시험 조각의 이웃이 학습에 들어가
    '도메인 안' 오차가 녹화 단위 분할보다 낮아지는지, 그리고 데이터 양(use_ratio) 곡선의 기울기가 달라지는지 잰다.
    녹화마다 고유한 힘 치우침(사람·장갑 착용·물체 차이)과 겉모습 단서(장면)가 있는 합성 데이터에 kNN 회귀(외우기 가능)와
    선형 회귀(외우기 어려움)를 맞춘다.

생성 분포와 모든 상수는 우리가 정했다. 논문 수치를 재현하는 실험이 아니라 지표와 분할 규칙의 성질을 보는 실험이다.
한 번 실행은 수십 초, 프로세스 하나.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_metrics_split_results.json"
FPS = 30.0


# =============================================================== T1: 힘 동역학 지표
def f1_events(pred, gt):
    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    if tp == 0:
        return 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return 2 * p * r / (p + r)


def dyn_metrics(sp, sg, eta=1e-4):
    """논문 식 28-38. sp, sg: 정규화한 손 전체 힘 궤적(같은 길이)."""
    eps = 1e-8
    cos = float(np.dot(sp, sg) / (np.linalg.norm(sp) * np.linalg.norm(sg) + eps))
    dp, dg = np.diff(sp), np.diff(sg)
    rise = f1_events(dp > eta, dg > eta)
    fall = f1_events(dp < -eta, dg < -eta)
    w = np.hanning(len(sp))
    Fp = np.fft.rfft(w * (sp - sp.mean()))
    Fg = np.fft.rfft(w * (sg - sg.mean()))
    Ap, Ag = np.log1p(np.abs(Fp)), np.log1p(np.abs(Fg))
    if np.std(Ap) < 1e-12 or np.std(Ag) < 1e-12:
        dftp = 0.0
    else:
        dftp = float(np.corrcoef(Ap, Ag)[0, 1])
    spec = float(np.linalg.norm(np.abs(Fp) - np.abs(Fg)) / (np.linalg.norm(np.abs(Fg)) + eps))
    freqs = np.fft.rfftfreq(len(sp), d=1.0 / FPS)
    dom_p = freqs[1:][np.argmax(np.abs(Fp[1:]))]
    dom_g = freqs[1:][np.argmax(np.abs(Fg[1:]))]
    return {"cos": cos, "rise": rise, "fall": fall, "dft": dftp, "spec": spec, "dom": float(abs(dom_p - dom_g)),
            "rate_rise_gt": float(np.mean(dg > eta)), "rate_fall_gt": float(np.mean(dg < -eta))}


def make_episode(rng, T, noise):
    """누르기 사건 1-4개(오름 4-20프레임, 유지 15-90프레임, 내림 4-20프레임) + 유지 중 떨림 + 센서 잡음."""
    clean = np.zeros(T)
    n_ev = rng.integers(1, 5)
    for _ in range(n_ev):
        a = rng.uniform(0.25, 1.0)
        t0 = rng.integers(0, T - 30)
        r_, h, f = rng.integers(4, 21), rng.integers(15, 91), rng.integers(4, 21)
        t = np.arange(T)
        prof = np.clip((t - t0) / r_, 0, 1) * np.clip((t0 + r_ + h + f - t) / f, 0, 1)
        trem = 1 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * t / FPS + rng.uniform(0, 6.3))
        clean = np.maximum(clean, a * prof * trem)
    obs = np.maximum(clean + noise * rng.standard_normal(T), 0.0)
    return clean, obs


def t1_metrics(seeds=(0, 1, 2, 3, 4), n_ep=120, noises=(0.0, 0.005, 0.02, 0.05), etas=(1e-4, 1e-3, 1e-2)):
    preds = ["oracle_clean", "oracle_noisy", "smooth_lag_gain", "constant", "other_episode", "ramp_up", "uniform_noise",
             "contact_onoff"]
    res = {"predictors": preds, "noises": list(noises), "etas": list(etas), "n_episodes_per_seed": n_ep,
           "seeds": list(seeds), "results": {}}
    for noise in noises:
        for eta in etas:
            acc = {p: {k: [] for k in ("cos", "rise", "fall", "dft", "spec", "dom")} for p in preds}
            rate = []
            for seed in seeds:
                rng = np.random.default_rng(1000 * seed + int(noise * 1000) + int(-np.log10(eta)))
                eps_ = []
                for _ in range(n_ep):
                    T = int(rng.integers(240, 601))  # 8-20초
                    eps_.append(make_episode(rng, T, noise))
                # 보정 분할: 앞 20% 편의 99백분위로 [0, 1] 정규화 (논문의 calibration-split 통계 자리)
                cal = np.concatenate([o for _, o in eps_[: n_ep // 5]])
                scale = np.percentile(cal, 99) + 1e-8
                const = float(np.clip(cal / scale, 0, 1).mean())
                for i, (clean, obs) in enumerate(eps_[n_ep // 5:]):
                    T = len(obs)
                    g = np.clip(obs / scale, 0, 1)
                    c = np.clip(clean / scale, 0, 1)
                    other_clean, other_obs = eps_[n_ep // 5 + (i + 1) % (n_ep - n_ep // 5)]
                    o = np.clip(np.resize(other_obs, T) / scale, 0, 1)
                    k = np.ones(9) / 9
                    sm = np.convolve(np.pad(c, (4, 4), mode="edge"), k, mode="valid")
                    lag = np.concatenate([np.full(5, sm[0]), sm[:-5]]) * 0.7
                    onoff = (c > 0.05).astype(float) * 0.5
                    onoff = np.convolve(np.pad(onoff, (4, 4), mode="edge"), k, mode="valid")
                    cand = {
                        "oracle_clean": c,
                        "oracle_noisy": np.clip(np.maximum(clean + noise * rng.standard_normal(T), 0) / scale, 0, 1),
                        "smooth_lag_gain": lag,
                        "constant": np.full(T, const),
                        "other_episode": o,
                        "ramp_up": np.linspace(0, 1, T),
                        "uniform_noise": rng.uniform(0, 1, T),
                        "contact_onoff": onoff,
                    }
                    for p, sp in cand.items():
                        m = dyn_metrics(sp, g, eta)
                        for kk in acc[p]:
                            acc[p][kk].append(m[kk])
                    rate.append((m["rate_rise_gt"], m["rate_fall_gt"]))
            key = f"noise={noise}|eta={eta:g}"
            res["results"][key] = {
                "gt_event_rate_rise_fall": [float(np.mean([a for a, _ in rate])), float(np.mean([b for _, b in rate]))],
                "mean": {p: {kk: float(np.mean(v)) for kk, v in acc[p].items()} for p in preds},
                "sd_over_episodes": {p: {kk: float(np.std(v)) for kk, v in acc[p].items()} for p in preds},
                "n_episodes": len(acc[preds[0]]["cos"]),
            }
    res["paper_values_opentouch_egotac"] = {"cos": 0.777, "rise": 0.403, "fall": 0.403, "dft": 0.756, "spec": 0.693,
                                            "dom": 0.127, "source": "표 X5·X6 (EgoTac, OpenTouch)"}
    return res


# =============================================================== T3: 조각 단위 분할과 데이터 양 곡선
def make_recordings(rng, n_rec=100, n_chunk=30, frames_per_chunk=15, d_z=4, d_app=4, sd_rec=0.6, sd_app=1.0):
    """녹화마다 천천히 변하는 손 상태 z, 녹화 고유 힘 치우침 b_rec, 녹화 겉모습 단서 a_rec.
    프레임은 조각마다 15개만 쓴다(150프레임 조각을 10프레임 간격으로 본 것)."""
    W = rng.standard_normal(d_z)
    M = rng.standard_normal((d_z, d_z))
    X, Y, rec_id, chunk_id = [], [], [], []
    for r_ in range(n_rec):
        b = sd_rec * rng.standard_normal()
        a = sd_app * rng.standard_normal(d_app)
        n = n_chunk * frames_per_chunk
        z = np.zeros((n, d_z))
        z[0] = rng.standard_normal(d_z)
        for t in range(1, n):  # AR(1), 프레임 간격 10프레임 기준 상관 0.9
            z[t] = 0.9 * z[t - 1] + np.sqrt(1 - 0.81) * rng.standard_normal(d_z)
        y = np.log1p(np.exp(z @ W * 0.6 + b))  # 양수 힘
        x_state = z @ M.T + 0.3 * rng.standard_normal((n, d_z))
        x_app = a + 0.2 * rng.standard_normal((n, d_app))
        X.append(np.hstack([x_state, x_app]))
        Y.append(y)
        rec_id.append(np.full(n, r_))
        chunk_id.append(np.repeat(np.arange(n_chunk), frames_per_chunk))
    return np.vstack(X), np.concatenate(Y), np.concatenate(rec_id), np.concatenate(chunk_id)


def knn_predict(Xtr, ytr, Xte, k=10):
    tree = cKDTree(Xtr)
    _, idx = tree.query(Xte, k=k)
    return ytr[idx].mean(axis=1)


def ridge_predict(Xtr, ytr, Xte, lam=1.0):
    A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return np.hstack([Xte, np.ones((len(Xte), 1))]) @ w


def t3_split(seeds=(0, 1, 2, 3, 4), ratios=(0.1, 0.2, 0.5, 1.0), n_rec=100, n_chunk=30):
    out = {"seeds": list(seeds), "ratios": list(ratios), "n_recordings": n_rec, "chunks_per_recording": n_chunk,
           "frames_per_chunk_used": 15, "val_ratio": 0.1, "models": ["knn10", "ridge"], "runs": []}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        X, Y, rid, cid = make_recordings(rng, n_rec=n_rec, n_chunk=n_chunk)
        mu, sd = X.mean(0), X.std(0) + 1e-8
        X = (X - mu) / sd
        chunk_key = rid * n_chunk + cid
        n_ch = n_rec * n_chunk
        # (a) 조각 단위 9:1 (코드 방식)
        perm = rng.permutation(n_ch)
        val_chunks = set(perm[: int(round(0.1 * n_ch))].tolist())
        is_val_c = np.array([k in val_chunks for k in chunk_key])
        # (b) 녹화 단위 9:1
        val_rec = set(rng.permutation(n_rec)[: int(round(0.1 * n_rec))].tolist())
        is_val_r = np.array([k in val_rec for k in rid])
        # 시험 조각의 이웃(같은 녹화의 앞뒤 조각)이 학습에 있는지
        for ratio in ratios:
            row = {"seed": seed, "ratio": ratio}
            rng_keep = np.random.default_rng(100 + seed)
            # 조각 단위 분할에서 학습 조각의 일부만 쓴다(use_ratio, 코드처럼 조각을 고름)
            tr_chunks_c = np.array(sorted(set(range(n_ch)) - val_chunks))
            keep_c = set(rng_keep.choice(tr_chunks_c, size=max(1, int(round(ratio * len(tr_chunks_c)))), replace=False).tolist())
            tr_c = np.array([k in keep_c for k in chunk_key])
            tr_chunks_r = np.array(sorted(set(np.unique(chunk_key[~is_val_r]).tolist())))
            keep_r = set(rng_keep.choice(tr_chunks_r, size=max(1, int(round(ratio * len(tr_chunks_r)))), replace=False).tolist())
            tr_r = np.array([k in keep_r for k in chunk_key])
            for model, fn in (("knn10", knn_predict), ("ridge", ridge_predict)):
                pc = fn(X[tr_c], Y[tr_c], X[is_val_c])
                pr = fn(X[tr_r], Y[tr_r], X[is_val_r])
                # 조각 분할로 학습한 모델을 처음 보는 녹화로 시험
                pcr = fn(X[tr_c & ~is_val_r], Y[tr_c & ~is_val_r], X[is_val_r])
                row[f"{model}_mae_chunk_split"] = float(np.mean(np.abs(pc - Y[is_val_c])))
                row[f"{model}_mae_recording_split"] = float(np.mean(np.abs(pr - Y[is_val_r])))
                row[f"{model}_mae_chunktrain_on_new_recordings"] = float(np.mean(np.abs(pcr - Y[is_val_r])))
                if model == "knn10":
                    # 이웃 조각이 학습에 있는 시험 조각과 없는 시험 조각으로 나눠 오차를 본다
                    vc = chunk_key[is_val_c]
                    nb = np.array([((k - 1) in keep_c and (k - 1) // n_chunk == k // n_chunk) or
                                   ((k + 1) in keep_c and (k + 1) // n_chunk == k // n_chunk) for k in vc])
                    err = np.abs(pc - Y[is_val_c])
                    row["knn10_mae_val_with_adjacent_train"] = float(err[nb].mean()) if nb.any() else None
                    row["knn10_mae_val_without_adjacent_train"] = float(err[~nb].mean()) if (~nb).any() else None
                    row["share_val_frames_with_adjacent_train"] = float(nb.mean())
            out["runs"].append(row)
    # 요약: 시드 평균
    summ = {}
    for ratio in ratios:
        rows = [x for x in out["runs"] if x["ratio"] == ratio]
        summ[str(ratio)] = {k: float(np.mean([x[k] for x in rows if x[k] is not None]))
                            for k in rows[0] if k not in ("seed", "ratio") and rows[0][k] is not None}
    out["summary_mean_over_seeds"] = summ
    return out


def main():
    t0 = time.time()
    res = {"T1_force_dynamics_metrics": t1_metrics()}
    t1 = time.time()
    res["T3_split_leakage"] = t3_split()
    t3 = time.time()
    res["timing_s"] = {"T1": round(t1 - t0, 1), "T3": round(t3 - t1, 1)}
    res["note"] = "합성 분포와 상수는 우리가 정했다. 방향과 크기 비교용이며 논문 수치의 재현이 아니다."
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    k = "noise=0.02|eta=0.0001"
    m = res["T1_force_dynamics_metrics"]["results"][k]["mean"]
    print("T1", k, "gt rates", res["T1_force_dynamics_metrics"]["results"][k]["gt_event_rate_rise_fall"])
    for p, v in m.items():
        print(f"   {p:16s} cos {v['cos']:.3f} rise {v['rise']:.3f} fall {v['fall']:.3f} dft {v['dft']:.3f} spec {v['spec']:.3f} dom {v['dom']:.3f}")
    for ratio, v in res["T3_split_leakage"]["summary_mean_over_seeds"].items():
        print("T3", ratio, {kk: round(vv, 3) for kk, vv in v.items()})
    print("timing", res["timing_s"], "wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
