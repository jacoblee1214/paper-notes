"""궤적 표지만으로 시점별 실패 점수를 배우는 다섯 방식 비교 toy (torch CPU, 약 1분).

실행: python3 analysis/toy_coarse_supervision.py -> analysis/toy_coarse_supervision_results.json
      (torch가 필요. 이 저장소에서는 루트 가상환경의 python으로 돌렸다)

합성 자료
- 과제 10개(본 과제 7, 새 과제 3), 과제당 롤아웃 50개, 길이 T = 40(창 단위), 특징 8차원.
- 특징 = 과제별 고정 오프셋 + AR(1) 잡음. 과제마다 실패율이 0.25–0.75로 다르다.
- 실패 궤적은 시점 τ(0.3T–0.8T에서 균등)부터 실패 방향 u로 4걸음에 걸쳐 크기 δ만큼 이동한다. τ 앞은 성공 궤적과 분포가 같다.
- 성공 궤적의 40%는 u 방향으로 3걸음짜리 일시적 혹(머뭇거림 뒤 회복)을 가진다. 논문이 말하는 "가장 어려운 오탐"에 해당.
- 분할은 공식 코드와 같다: 본 과제마다 60% 학습, 10% 보정, 30% 평가. 새 과제 3개는 모두 평가.

방식(모두 같은 1층 LSTM, 은닉 16, 같은 학습 단계 수, 같은 균형 미니배치)
- uniform: 궤적 표지를 모든 시점에 퍼뜨린 BCE (SAFE-LSTM과 같은 형태)
- mil_max: 시점 점수의 최댓값에 궤적 표지 BCE (최댓값 풀링 MIL)
- inter: 논문 식 2 (실패 궤적 최댓값 − 성공 궤적 최댓값 hinge, m_r = 1)
- inter_intra: 식 2 + λ·식 3 (λ = 0.1, m_o = 0.2, 앞 1/6 단계는 식 2만, onset은 stop-gradient)
- oracle_step: 참 onset으로 만든 시점 표지 BCE (참고용 상한, 논문 설정에는 없는 정보)

평가
- 궤적 AUROC(최대 점수), 공식 코드와 같은 함수형 등각 띠(α = 0.15, 0.20, 0.25)의 bACC·TWA·오경보율,
- 국소화: onset 추정(argmax_t (s_t − s_{t−1}))과 참 τ의 차이, 참 양성의 검출 지연 (τ − t_det)/T(양수 = 이른 경보),
- 표지 잡음: 실패 궤적의 τ 앞 시점 점수와 성공 궤적 시점 점수의 AUROC(0.5면 τ 앞을 정상으로 봄).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

OUT = Path(__file__).with_name("toy_coarse_supervision_results.json")
SEEDS = [0, 1, 2, 3, 4]
T, D, H = 40, 8, 16
DELTA, BUMP = 2.0, 1.2
EPOCHS, BATCH = 120, 64
ALPHAS = [0.15, 0.20, 0.25]
METHODS = ["uniform", "mil_max", "inter", "inter_intra", "oracle_step"]
torch.set_num_threads(4)


def make_data(rng):
    tasks = []
    for k in range(10):
        offset = rng.normal(0, 0.6, D)
        offset[0] = rng.normal(0, 0.3)
        p_fail = rng.uniform(0.25, 0.75)
        eps = []
        for _ in range(50):
            fail = rng.random() < p_fail
            z = np.zeros((T, D))
            e = rng.normal(0, 0.5, (T, D))
            for t in range(T):
                z[t] = (0.6 * z[t - 1] if t else 0) + e[t]
            x = offset + z
            tau = -1
            if fail:
                tau = int(rng.integers(int(0.3 * T), int(0.8 * T) + 1))
                ramp = np.clip((np.arange(T) - tau + 1) / 4.0, 0, 1)
                x[:, 0] += DELTA * ramp
            elif rng.random() < 0.4:
                loc = int(rng.integers(5, T - 5))
                x[loc:loc + 3, 0] += BUMP
            eps.append((x.astype(np.float32), fail, tau, k))
        tasks.append(eps)
    order = rng.permutation(10)
    seen, unseen = order[:7], order[7:]
    split = {"train": [], "calibration": [], "seen": [], "unseen": []}
    for k in seen:
        idx = rng.permutation(50)
        split["train"] += [tasks[k][i] for i in idx[:30]]
        split["calibration"] += [tasks[k][i] for i in idx[30:35]]
        split["seen"] += [tasks[k][i] for i in idx[35:]]
    for k in unseen:
        split["unseen"] += tasks[k]
    return split


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(D, H, batch_first=True)
        self.fc = nn.Linear(H, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out).sigmoid().squeeze(-1)


def loss_fn(method, s, fail, tau, use_intra):
    eps = 1e-6
    if method == "uniform":
        y = fail[:, None].float().expand_as(s)
        return nn.functional.binary_cross_entropy(s.clamp(eps, 1 - eps), y)
    if method == "oracle_step":
        steps = torch.arange(T)[None]
        y = (fail[:, None] & (steps >= tau[:, None])).float()
        return nn.functional.binary_cross_entropy(s.clamp(eps, 1 - eps), y)
    peak = s.max(1).values
    if method == "mil_max":
        return nn.functional.binary_cross_entropy(peak.clamp(eps, 1 - eps), fail.float())
    inter = torch.relu(1.0 - peak[fail][:, None] + peak[~fail][None]).mean()
    if method == "inter" or not use_intra:
        return inter
    terms = []
    for v in s[fail]:
        onset = int((v[1:] - v[:-1]).detach().argmax()) + 1
        terms.append(torch.relu(0.2 - v[onset:].mean() + v[:onset].mean()))
    return inter + 0.1 * torch.stack(terms).mean()


def fit(method, train, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    x = torch.tensor(np.stack([e[0] for e in train]))
    fail = torch.tensor([e[1] for e in train])
    tau = torch.tensor([e[2] for e in train])
    f_ids, s_ids = np.where(fail.numpy())[0], np.where(~fail.numpy())[0]
    model = Detector()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    batches = math.ceil(len(train) / BATCH)
    total = EPOCHS * batches
    step = 0
    for _ in range(EPOCHS):
        for _ in range(batches):
            ids = np.concatenate([rng.choice(f_ids, BATCH // 2), rng.choice(s_ids, BATCH // 2)])
            opt.zero_grad()
            s = model(x[ids])
            loss = loss_fn(method, s, fail[ids], tau[ids], step >= total // 6)
            loss.backward()
            opt.step()
            step += 1
    return model


@torch.no_grad()
def scores(model, eps):
    model.eval()
    return model(torch.tensor(np.stack([e[0] for e in eps]))).numpy()


def auroc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # 동점 평균 순위
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def band(success, alpha, rule="code"):
    n_fit = int(len(success) * 0.3)
    fitting, calib = success[:n_fit], success[n_fit:]
    center = fitting.mean(0)
    resid = np.abs(fitting - center)
    maximum = resid.max(1)
    rank = min(int(np.ceil((n_fit + 1) * (1 - alpha))), n_fit)
    cutoff = np.sort(maximum)[rank - 1]
    scale = resid[maximum <= cutoff].max(0) + 1e-8
    nonconf = ((calib - center) / scale).max(1)
    if rule == "code":
        width = np.quantile(nonconf, 1 - alpha)
    else:
        n2 = len(nonconf)
        k = int(np.ceil((n2 + 1) * (1 - alpha)))
        width = np.inf if k > n2 else np.sort(nonconf)[k - 1]
    return center + width * scale


def evaluate(test_s, test_eps, cal_s, cal_eps, rng):
    fail = np.array([e[1] for e in test_eps])
    tau = np.array([e[2] for e in test_eps])
    cal_succ = cal_s[~np.array([e[1] for e in cal_eps])]
    cal_succ = cal_succ[rng.permutation(len(cal_succ))]
    out = {"n_cal_success": int(len(cal_succ)), "n_test_success": int((~fail).sum()), "n_test_failure": int(fail.sum())}
    out["AUROC"] = auroc(test_s[fail].max(1), test_s[~fail].max(1))
    rows = []
    for alpha in ALPHAS:
        r = {"alpha": alpha}
        for rule in ("code", "conformal"):
            b = band(cal_succ, alpha, rule)
            cross = test_s >= b
            det = cross.any(1)
            tdet = np.where(det, cross.argmax(1), T)
            tpr, tnr = det[fail].mean(), (~det[~fail]).mean()
            r[rule] = {"bACC": float((tpr + tnr) / 2), "FA": float(1 - tnr), "TPR": float(tpr),
                       "TWA": float(((1 - tdet[fail] / T) * det[fail]).mean() / 2 + tnr / 2)}
            if rule == "code":
                tp = fail & det
                r["lag_mean"] = float(((tau[tp] - tdet[tp]) / T).mean()) if tp.any() else None
                r["alarm_before_onset_frac"] = float((tdet[tp] < tau[tp]).mean()) if tp.any() else None
        rows.append(r)
    for key in ("bACC", "FA", "TWA"):
        for rule in ("code", "conformal"):
            out[f"{rule}_{key}"] = float(np.mean([r[rule][key] for r in rows]))
    lags = [r["lag_mean"] for r in rows if r["lag_mean"] is not None]
    out["lag_mean"] = float(np.mean(lags)) if lags else None
    out["alarm_before_onset_frac"] = float(np.mean([r["alarm_before_onset_frac"] for r in rows if r["alarm_before_onset_frac"] is not None]))
    fs = test_s[fail]
    onset_hat = (fs[:, 1:] - fs[:, :-1]).argmax(1) + 1
    out["onset_abs_err"] = float(np.abs(onset_hat - tau[fail]).mean() / T)
    out["onset_signed_err"] = float((onset_hat - tau[fail]).mean() / T)
    out["peak_minus_tau"] = float((fs.argmax(1) - tau[fail]).mean() / T)
    pre = np.concatenate([fs[i, :tau[fail][i]] for i in range(len(fs))])
    post = np.concatenate([fs[i, tau[fail][i] + 4:] for i in range(len(fs))])
    succ_steps = test_s[~fail].ravel()
    out["pre_onset_vs_success_step_AUROC"] = auroc(pre, succ_steps)
    out["post_onset_vs_success_step_AUROC"] = auroc(post, succ_steps)
    out["mean_score_success"] = float(succ_steps.mean())
    out["mean_score_pre_onset"] = float(pre.mean())
    out["mean_score_post_onset"] = float(post.mean())
    return out


def main():
    t0 = time.time()
    per_seed = []
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        split = make_data(rng)
        row = {"seed": seed, "counts": {k: len(v) for k, v in split.items()},
               "train_failures": int(sum(e[1] for e in split["train"]))}
        for m in METHODS:
            model = fit(m, split["train"], seed)
            sc = {k: scores(model, v) for k, v in split.items() if k != "train"}
            erng = np.random.default_rng(seed)
            row[m] = {"seen": evaluate(sc["seen"], split["seen"], sc["calibration"], split["calibration"], erng),
                      "unseen": evaluate(sc["unseen"], split["unseen"], sc["seen"], split["seen"], erng)}
        per_seed.append(row)
        print(f"seed {seed} done {time.time() - t0:.1f}s", flush=True)
    keys = ["AUROC", "code_bACC", "code_TWA", "code_FA", "conformal_FA", "conformal_bACC", "lag_mean",
            "alarm_before_onset_frac", "onset_abs_err", "onset_signed_err", "peak_minus_tau",
            "pre_onset_vs_success_step_AUROC", "post_onset_vs_success_step_AUROC",
            "mean_score_success", "mean_score_pre_onset", "mean_score_post_onset", "n_cal_success"]
    summary = {}
    for m in METHODS:
        summary[m] = {}
        for split in ("seen", "unseen"):
            summary[m][split] = {}
            for k in keys:
                v = np.array([r[m][split][k] for r in per_seed if r[m][split][k] is not None], float)
                summary[m][split][k] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4)}
    res = {"seeds": SEEDS, "config": {"T": T, "D": D, "hidden": H, "delta": DELTA, "bump": BUMP, "epochs": EPOCHS,
                                      "batch": BATCH, "alphas": ALPHAS, "lambda": 0.1, "m_r": 1.0, "m_o": 0.2,
                                      "rollouts_per_task": 50, "tasks_seen_unseen": [7, 3]},
           "runtime_s": round(time.time() - t0, 1), "summary": summary, "per_seed": per_seed}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for m in METHODS:
        for split in ("seen", "unseen"):
            s = summary[m][split]
            print(f"{m:12s} {split:6s} AUROC {s['AUROC']['mean']:.3f}±{s['AUROC']['sd']:.3f} bACC {s['code_bACC']['mean']:.3f} "
                  f"TWA {s['code_TWA']['mean']:.3f} FA {s['code_FA']['mean']:.3f}/{s['conformal_FA']['mean']:.3f} "
                  f"lag {s['lag_mean']['mean']:+.3f} onsetErr {s['onset_abs_err']['mean']:.3f} "
                  f"preAUC {s['pre_onset_vs_success_step_AUROC']['mean']:.3f} postAUC {s['post_onset_vs_success_step_AUROC']['mean']:.3f}")
    print("runtime", res["runtime_s"])


if __name__ == "__main__":
    main()
