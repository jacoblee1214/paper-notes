"""CPU toy: 재구성 잠재와 불변(의미) 잠재에서 학습한 순방향 모델의 픽셀 지표와 행동 지표 순위가 뒤집히는가.

합성 영상(16×16): 행동으로 움직이는 가우시안 점(행동 관련 저차원 요인, 위치 2개) + 행동과 무관한 고주파 질감.
질감은 고주파 코사인 패턴 8개의 계수로 만들고, 계수는 에피소드마다 뽑아 AR(1)(rho=0.9)로 천천히 바뀐다.
  - REC-8  : 원 프레임의 PCA 8차원 (분산이 큰 방향을 먼저 담는 재구성 잠재), 디코더는 PCA 역변환
  - SEM-8  : 흐리게 한 프레임(가우시안 sigma=1.5, 고주파 질감 제거)의 PCA 8차원 (질감에 불변인 잠재),
             디코더는 잠재 → 원 픽셀 능형 회귀 (질감을 그릴 수 없음)
  - REC-32 : 원 프레임 PCA 32차원 (잠재 용량을 늘린 재구성 잠재)
순방향 모델: MLP [z_t, a_t] → z_{t+1} - z_t (은닉 64 또는 512, 두 층). 지표(시험 집합, 한 걸음):
  - PSNR_ceiling: decode(encode(o_{t+1})) 대 o_{t+1}  (재구성 상한)
  - PSNR_wm     : decode(f(z_t, a_t)) 대 o_{t+1}
  - pos_err_wm  : 참 잠재로 학습한 위치 탐침(MLP)을 예측 잠재에 적용한 위치 오차 (행동 관련 요인 예측)
  - act_err     : 격자 탐색(21×21 뒤 11×11 세분)으로 ||f(z_t, a) - z_{t+1}||를 최소화한 a와 참 a의 거리 (CEM 대응)
설정: 질감 세기 tau 4단계 × 은닉 2 × 시드 3. 실행: python3 analysis/toy_latent_choice.py (torch 필요, CPU 4스레드, 약 96초)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_latent_choice_results.json"

S = 16
TAUS = [0.0, 0.1, 0.2, 0.3]
HIDDEN = [32, 256]
SEEDS = [0, 1, 2]
N_TRAIN_EP, N_TEST_EP, T = 300, 80, 8
STEPS = 400
N_ACT_EVAL = 256
RHO = 0.9
BLOB_SIGMA = 1.2
BLUR_SIGMA = 1.5

yy, xx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
FREQS = [(6, 7), (7, 6), (7, 7), (8, 5), (5, 8), (8, 8), (6, 8), (8, 6)]
BASIS = []
for i, (fx, fy) in enumerate(FREQS):
    ph = 0.7 * i
    b = np.cos(2 * np.pi * (fx * xx + fy * yy) / S + ph)
    BASIS.append(b / b.std())
BASIS = np.stack(BASIS).reshape(len(FREQS), -1)  # (8, 256), 픽셀당 RMS 1


def blob(p):
    return np.exp(-((xx[None] - p[:, 0, None, None]) ** 2 + (yy[None] - p[:, 1, None, None]) ** 2) / (2 * BLOB_SIGMA ** 2))


def make_data(n_ep, tau, rng):
    p = rng.uniform(4, 11, size=(n_ep, 2))
    c = rng.normal(0, 1, size=(n_ep, len(FREQS)))
    frames, pos, acts = [], [], []
    for t in range(T + 1):
        img = blob(p).reshape(n_ep, -1) + tau * c @ BASIS + rng.normal(0, 0.02, size=(n_ep, S * S))
        frames.append(img)
        pos.append(p.copy())
        a = rng.uniform(-1, 1, size=(n_ep, 2))
        acts.append(a)
        p = np.clip(p + 1.5 * a, 2, 13)
        c = RHO * c + math.sqrt(1 - RHO ** 2) * rng.normal(0, 1, size=c.shape)
    return np.stack(frames, 1), np.stack(pos, 1), np.stack(acts, 1)[:, :T]  # (E,T+1,256), (E,T+1,2), (E,T,2)


def gauss_kernel(sig):
    r = int(3 * sig) + 1
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sig ** 2))
    return k / k.sum()


GK = gauss_kernel(BLUR_SIGMA)


def blur(x):
    img = x.reshape(-1, S, S)
    pad = len(GK) // 2
    img = np.pad(img, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    img = np.apply_along_axis(lambda v: np.convolve(v, GK, mode="valid"), 2, img)
    img = np.apply_along_axis(lambda v: np.convolve(v, GK, mode="valid"), 1, img)
    return img.reshape(x.shape[0], -1)


class PCAEnc:
    def __init__(self, X, k, pre=None):
        self.pre = pre
        Xp = pre(X) if pre else X
        self.mu = Xp.mean(0)
        _, _, vt = np.linalg.svd(Xp - self.mu, full_matrices=False)
        self.V = vt[:k].T
        Z = (Xp - self.mu) @ self.V
        self.zs = Z.std(0) + 1e-8
        # 디코더: 잠재 → 원 픽셀 능형 회귀 (pre가 없으면 PCA 역변환과 같음)
        Zn = Z / self.zs
        A = np.c_[Zn, np.ones(len(Zn))]
        self.W = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ X)

    def enc(self, X):
        Xp = self.pre(X) if self.pre else X
        return ((Xp - self.mu) @ self.V) / self.zs

    def dec(self, Z):
        return np.c_[Z, np.ones(len(Z))] @ self.W


def mlp(din, dout, h):
    return torch.nn.Sequential(torch.nn.Linear(din, h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(),
                               torch.nn.Linear(h, dout))


def train(model, X, Y, steps, lr=2e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(Xt) - Yt) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
    return float(loss.item())


def psnr(a, b, rng_val):
    mse = ((a - b) ** 2).mean()
    return float(10 * np.log10(rng_val ** 2 / mse))


def action_search(f, z0, z1):
    """격자 21×21 → 가장 좋은 점 주변 11×11 세분. f: torch 모델 (Δz 예측)."""
    with torch.no_grad():
        z0t, z1t = torch.tensor(z0, dtype=torch.float32), torch.tensor(z1, dtype=torch.float32)
        best = None
        g1 = torch.linspace(-1, 1, 21)
        cand = torch.stack(torch.meshgrid(g1, g1, indexing="ij"), -1).reshape(-1, 2)
        for stage in range(2):
            if stage == 1:
                off = torch.linspace(-0.1, 0.1, 11)
                o = torch.stack(torch.meshgrid(off, off, indexing="ij"), -1).reshape(-1, 2)
                cand_b = (best[:, None, :] + o[None]).clamp(-1, 1)  # (N, 121, 2)
            else:
                cand_b = cand[None].expand(len(z0t), -1, -1)
            Nc = cand_b.shape[1]
            zin = z0t[:, None, :].expand(-1, Nc, -1)
            pred = zin + f(torch.cat([zin, cand_b], -1))
            err = ((pred - z1t[:, None, :]) ** 2).sum(-1)
            best = cand_b[torch.arange(len(z0t)), err.argmin(1)]
        return best.numpy()


def run(tau, hidden, seed):
    rng = np.random.default_rng(1000 * seed + int(100 * tau))
    torch.manual_seed(seed)
    Otr, Ptr, Atr = make_data(N_TRAIN_EP, tau, rng)
    Ote, Pte, Ate = make_data(N_TEST_EP, tau, rng)
    flat = lambda O: O.reshape(-1, S * S)  # noqa: E731
    rng_val = float(Ote.max() - Ote.min())
    encs = {"REC-8": PCAEnc(flat(Otr), 8), "SEM-8": PCAEnc(flat(Otr), 8, pre=blur), "REC-32": PCAEnc(flat(Otr), 32)}
    res = {}
    for name, E in encs.items():
        Ztr = E.enc(flat(Otr)).reshape(N_TRAIN_EP, T + 1, -1)
        Zte = E.enc(flat(Ote)).reshape(N_TEST_EP, T + 1, -1)
        k = Ztr.shape[-1]
        X = np.concatenate([Ztr[:, :-1], Atr], -1).reshape(-1, k + 2)
        Y = (Ztr[:, 1:] - Ztr[:, :-1]).reshape(-1, k)
        f = mlp(k + 2, k, hidden)
        train(f, X, Y, STEPS)
        probe = mlp(k, 2, 128)
        train(probe, Ztr.reshape(-1, k), (Ptr.reshape(-1, 2) - 7.5) / 3, 300)
        z0 = Zte[:, :-1].reshape(-1, k)
        z1 = Zte[:, 1:].reshape(-1, k)
        a = Ate.reshape(-1, 2)
        o1 = flat(Ote[:, 1:])
        p1 = Pte[:, 1:].reshape(-1, 2)
        with torch.no_grad():
            zp = z0 + f(torch.tensor(np.c_[z0, a], dtype=torch.float32)).numpy()
            pos_wm = probe(torch.tensor(zp, dtype=torch.float32)).numpy() * 3 + 7.5
            pos_true = probe(torch.tensor(z1, dtype=torch.float32)).numpy() * 3 + 7.5
        idx = np.arange(0, len(z0), max(1, len(z0) // N_ACT_EVAL))[:N_ACT_EVAL]
        ahat = action_search(f, z0[idx], z1[idx])
        # 경계에 닿은 전이는 행동이 식별되지 않으므로 따로 센다
        p0 = Pte[:, :-1].reshape(-1, 2)[idx]
        interior = np.all((p0 + 1.5 * a[idx] > 2) & (p0 + 1.5 * a[idx] < 13), axis=1)
        aerr = np.linalg.norm(ahat - a[idx], axis=1)
        res[name] = dict(psnr_ceiling=round(psnr(E.dec(z1), o1, rng_val), 3), psnr_wm=round(psnr(E.dec(zp), o1, rng_val), 3),
                         pos_err_probe_true=round(float(np.linalg.norm(pos_true - p1, axis=1).mean()), 4),
                         pos_err_wm=round(float(np.linalg.norm(pos_wm - p1, axis=1).mean()), 4),
                         act_err=round(float(aerr.mean()), 4), act_err_interior=round(float(aerr[interior].mean()), 4),
                         n_act=int(len(idx)), n_interior=int(interior.sum()))
    return res


def main():
    t0 = time.time()
    rows = []
    for tau in TAUS:
        for h in HIDDEN:
            for s in SEEDS:
                rows.append(dict(tau=tau, hidden=h, seed=s, res=run(tau, h, s)))
        print(f"tau={tau} done {time.time() - t0:.1f}s", flush=True)
    summ = []
    for tau in TAUS:
        for h in HIDDEN:
            rs = [r["res"] for r in rows if r["tau"] == tau and r["hidden"] == h]
            agg = {}
            for enc in rs[0]:
                agg[enc] = {m: dict(mean=round(float(np.mean([r[enc][m] for r in rs])), 4),
                                    sd=round(float(np.std([r[enc][m] for r in rs], ddof=1)), 4))
                            for m in ("psnr_ceiling", "psnr_wm", "pos_err_wm", "pos_err_probe_true", "act_err", "act_err_interior")}
            # 뒤집힘: REC-8이 SEM-8보다 PSNR_wm이 높고(좋고) 행동 지표가 나쁜 시드 수
            flips = sum(1 for r in rs if r["REC-8"]["psnr_wm"] > r["SEM-8"]["psnr_wm"] and
                        r["REC-8"]["act_err_interior"] > r["SEM-8"]["act_err_interior"] and
                        r["REC-8"]["pos_err_wm"] > r["SEM-8"]["pos_err_wm"])
            summ.append(dict(tau=tau, hidden=h, agg=agg, flip_seeds=f"{flips}/{len(rs)}"))
    meta = dict(seeds=SEEDS, taus=TAUS, hidden=HIDDEN, n_train_episodes=N_TRAIN_EP, n_test_episodes=N_TEST_EP, T=T,
                steps=STEPS, n_action_eval=N_ACT_EVAL, rho=RHO, blob_sigma=BLOB_SIGMA, blur_sigma=BLUR_SIGMA,
                texture_freqs=FREQS, runtime_s=round(time.time() - t0, 1), torch=torch.__version__, threads=4)
    OUT.write_text(json.dumps(dict(meta=meta, summary=summ, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    for s in summ:
        a = s["agg"]
        print(f"tau={s['tau']:<5} h={s['hidden']:<4} flip={s['flip_seeds']} | " + " | ".join(
            f"{e}: psnr_c {a[e]['psnr_ceiling']['mean']:.2f} psnr_wm {a[e]['psnr_wm']['mean']:.2f} "
            f"pos {a[e]['pos_err_wm']['mean']:.3f} act {a[e]['act_err_interior']['mean']:.3f}" for e in a))
    print("runtime", meta["runtime_s"])


if __name__ == "__main__":
    main()
