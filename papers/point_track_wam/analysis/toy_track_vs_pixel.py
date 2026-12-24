"""CPU 토이 T1: 픽셀 미래 예측과 점 궤적 예측 중 무엇으로 학습한 표현이 물체 위치·속도를 더 담는가.

JOPAT의 출발 주장("픽셀 예측은 조명·질감 같은 방해 요인과 동역학을 엉키게 하고, 궤적은 운동을 드러낸다")을
16 x 16 흑백 장면 하나로 작게 시험한다. 논문의 모델이나 데이터가 아니라 직접 짠 MLP다.

장면: 밝은 물체(가우시안 덩어리, 시그마 1 px)가 일정 속도로 움직이며 벽에서 튕김. 세로 막대(열 7-9)가 가림막이라
      지나가면 보이지 않음. 방해 요인: 전역 밝기 g(조명), 표본마다 다른 정적 배경 질감(진폭 a). 끄면 g = 1, a = 0.
입력: 두 프레임 (t-1, t). JOPAT처럼 2프레임 조건.
목표(변형별):
  pixel       : t+4 프레임 픽셀 MSE (픽셀 잠재 WAM의 미래 관측 가지에 해당)
  track       : 물체 위 질의점의 t+1..t+6 좌표 MSE + 가시성 BCE (JOPAT의 궤적 가지. 가려진 시점도 좌표를 감독)
  track_novis : 좌표 MSE만
  joint       : pixel + track (가중치 1, 논문 표 8의 λ = 1과 같게)
  random      : 학습하지 않은 인코더 (기준)
평가: 인코더를 고정하고 잠재 z에 선형 탐침(릿지)을 학습해 현재 위치 (x, y), 속도 (vx, vy), 밝기 g를 예측.
      위치·속도는 RMSE(px, px/스텝)와 R^2, 밝기는 R^2(방해 요인을 켠 조건에서만).
      ID: 학습과 같은 방해 분포. OOD: 더 어두운 조명(g 0.25-0.5)과 더 센 질감(a 0.45). 가려진 표본(t에서 가림막 뒤) 따로.
주의: 궤적 목표는 미래 위치를 직접 담으므로 위치 탐침이 좋은 것은 설계상 예상되는 결과다. 이 토이가 보는 것은
      (1) 픽셀 목표에서 방해 요인이 위치·속도 정보를 얼마나 밀어내는지, (2) 조명이 바뀔 때 탐침이 얼마나 버티는지,
      (3) 가시성 감독과 픽셀 + 궤적 결합이 무엇을 바꾸는지다. JOPAT의 성공률 차이 크기를 말해 주지 않는다.

실행: python3 analysis/toy_track_vs_pixel.py (torch가 있는 Python)  → analysis/toy_track_vs_pixel_results.json
      (torch 2.15, CPU 4스레드, 프로세스 하나, 약 1–2분)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_track_vs_pixel_results.json"
S = 16
OCC = (7, 10)  # 가림막 열 [7, 10)
K, H = 6, 4
STEPS, BATCH, LR = 2000, 256, 2e-3
N_TRAIN, N_PROBE, N_TEST = 16000, 4000, 4000
SEEDS = [0, 1, 2]
ZDIMS = [8, 32]
VARIANTS = ["pixel", "track", "track_novis", "joint"]
NAMES = ["x", "y", "vx", "vy", "g"]
torch.set_num_threads(4)


def make_data(rng, n, nuis, ood=False):
    pos = rng.uniform(2, 14, size=(n, 2))
    vel = rng.uniform(-1.5, 1.5, size=(n, 2))
    T = 1 + K + 1
    P = np.zeros((n, T + 1, 2))
    p, v = pos.copy(), vel.copy()
    for s in range(T + 1):
        P[:, s] = p
        p = p + v
        for d in range(2):
            lo, hi = p[:, d] < 1.0, p[:, d] > 15.0
            p[lo, d] = 2.0 - p[lo, d]
            p[hi, d] = 30.0 - p[hi, d]
            v[lo | hi, d] *= -1
    vel_t = P[:, 1] - P[:, 0]  # t 시점 속도 (t-1 -> t)
    if nuis == "off":
        g = np.ones(n)
        tex = np.zeros((n, S, S))
    else:
        g = rng.uniform(0.25, 0.5, n) if ood else rng.uniform(0.5, 1.0, n)
        tex = (0.45 if ood else 0.3) * np.kron(rng.uniform(-1, 1, size=(n, 4, 4)), np.ones((4, 4)))
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)

    def render(idx):
        px, py = P[:, idx, 0][:, None, None], P[:, idx, 1][:, None, None]
        blob = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / 2.0)
        img = 0.2 + tex + 0.8 * blob
        img[:, :, OCC[0]:OCC[1]] = 0.55  # 가림막이 물체 위에 그려짐
        return (g[:, None, None] * img).astype(np.float32)

    x = np.stack([render(0), render(1)], 1).reshape(n, -1)
    fut = render(1 + H).reshape(n, -1)
    tr = P[:, 2:2 + K] / S - 0.5
    hidden = lambda c: (c >= OCC[0] - 0.5) & (c < OCC[1] - 0.5)
    vis = ~hidden(P[:, 2:2 + K, 0])
    return {"x": x, "fut": fut, "tr": tr.reshape(n, -1).astype(np.float32), "vis": vis.astype(np.float32),
            "probe": np.column_stack([P[:, 1, 0], P[:, 1, 1], vel_t[:, 0], vel_t[:, 1], g]), "occ_t": hidden(P[:, 1, 0])}


class Net(nn.Module):
    def __init__(self, zdim):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(2 * S * S, 256), nn.ReLU(), nn.Linear(256, zdim))
        self.pix = nn.Sequential(nn.Linear(zdim, 256), nn.ReLU(), nn.Linear(256, S * S))
        self.trk = nn.Sequential(nn.Linear(zdim, 128), nn.ReLU(), nn.Linear(128, 3 * K))


def train(variant, zdim, data, seed):
    torch.manual_seed(seed)
    net = Net(zdim)
    if variant == "random":
        return net, None
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    X, F, TR, V = (torch.from_numpy(data[k]) for k in ("x", "fut", "tr", "vis"))
    gen = torch.Generator().manual_seed(seed)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(STEPS):
        idx = torch.randint(0, X.shape[0], (BATCH,), generator=gen)
        z = net.enc(X[idx])
        loss = 0.0
        if variant in ("pixel", "joint"):
            loss = loss + ((net.pix(z) - F[idx]) ** 2).mean()
        if variant in ("track", "track_novis", "joint"):
            o = net.trk(z)
            loss = loss + ((o[:, :2 * K] - TR[idx]) ** 2).mean()
            if variant != "track_novis":
                loss = loss + bce(o[:, 2 * K:], V[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, float(loss.detach())


def embed(net, x):
    with torch.no_grad():
        return net.enc(torch.from_numpy(x)).numpy().astype(np.float64)


def probe(ztr, ytr, zte, yte, lam=1e-3):
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-8
    A = np.column_stack([(ztr - mu) / sd, np.ones(len(ztr))])
    B = np.column_stack([(zte - mu) / sd, np.ones(len(zte))])
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ ytr)
    err = yte - B @ W
    rmse = np.sqrt((err ** 2).mean(0))
    var = yte.var(0)
    r2 = np.where(var > 1e-9, 1 - (err ** 2).mean(0) / np.maximum(var, 1e-12), np.nan)
    return rmse, r2


def pack(rmse, r2, nuis):
    d = {"pos_rmse_px": round(float(np.sqrt((rmse[0] ** 2 + rmse[1] ** 2) / 2)), 3),
         "vel_rmse": round(float(np.sqrt((rmse[2] ** 2 + rmse[3] ** 2) / 2)), 3),
         "r2": {k: (None if np.isnan(v) else round(float(v), 3)) for k, v in zip(NAMES, r2)}}
    if nuis == "off":
        d["r2"]["g"] = None
    return d


def main():
    t0 = time.time()
    runs = []
    for nuis in ("off", "on"):
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * seed + (0 if nuis == "off" else 1))
            dtr, dpr, dte = make_data(rng, N_TRAIN, nuis), make_data(rng, N_PROBE, nuis), make_data(rng, N_TEST, nuis)
            dood = make_data(rng, N_TEST, nuis, ood=True) if nuis == "on" else None
            for zdim in ZDIMS:
                for variant in ["random"] + VARIANTS:
                    net, last = train(variant, zdim, dtr, seed)
                    zp, zt = embed(net, dpr["x"]), embed(net, dte["x"])
                    occ = dte["occ_t"]
                    rec = {"nuisance": nuis, "seed": seed, "zdim": zdim, "variant": variant, "final_train_loss": last,
                           "id": pack(*probe(zp, dpr["probe"], zt, dte["probe"]), nuis),
                           "occluded_at_t": pack(*probe(zp, dpr["probe"], zt[occ], dte["probe"][occ]), nuis),
                           "n_occluded_test": int(occ.sum())}
                    if dood is not None:
                        rec["ood"] = pack(*probe(zp, dpr["probe"], embed(net, dood["x"]), dood["probe"]), nuis)
                    runs.append(rec)
            print(f"nuisance={nuis} seed={seed} done, {time.time() - t0:.1f}s", flush=True)

    # 요약: 시드 3개의 평균과 [최소, 최대]
    summary = {}
    for nuis in ("off", "on"):
        for zdim in ZDIMS:
            for variant in ["random"] + VARIANTS:
                rs = [r for r in runs if r["nuisance"] == nuis and r["zdim"] == zdim and r["variant"] == variant]
                row = {}
                for key in ("id", "occluded_at_t", "ood"):
                    if key not in rs[0]:
                        continue
                    pr = [r[key]["pos_rmse_px"] for r in rs]
                    vr = [r[key]["vel_rmse"] for r in rs]
                    gr = [r[key]["r2"]["g"] for r in rs]
                    row[key] = {"pos_rmse_px": round(float(np.mean(pr)), 3), "pos_rmse_range": [min(pr), max(pr)],
                                "vel_rmse": round(float(np.mean(vr)), 3), "vel_rmse_range": [min(vr), max(vr)],
                                "g_r2": None if gr[0] is None else round(float(np.mean(gr)), 3)}
                summary[f"nuis_{nuis}_z{zdim}_{variant}"] = row
    ref = make_data(np.random.default_rng(99), N_TEST, "on")["probe"]
    res = {"design": {"image": S, "occluder_cols": list(OCC), "K_track": K, "H_pixel": H, "steps": STEPS, "batch": BATCH,
                      "lr": LR, "n_train": N_TRAIN, "n_probe": N_PROBE, "n_test": N_TEST, "seeds": SEEDS, "zdims": ZDIMS,
                      "velocity": "U[-1.5, 1.5] px/step", "nuisance_on": "g ~ U[0.5, 1.0], texture amp 0.3",
                      "ood": "g ~ U[0.25, 0.5], texture amp 0.45",
                      "probe": "ridge (lambda = 1e-3 * n) on standardized z, held-out RMSE and R^2", "threads": 4},
           "reference_std": {"pos_px": round(float(ref[:, :2].std(0).mean()), 3), "vel": round(float(ref[:, 2:4].std(0).mean()), 3)},
           "summary": summary, "runs": runs, "seconds": round(time.time() - t0, 1), "torch": torch.__version__}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
