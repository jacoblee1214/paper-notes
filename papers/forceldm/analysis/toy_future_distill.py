"""1차원 접촉 삽입 토이: 미래 특징 증류와 질의 잡음 주입이 '미래 특징 과의존'에 주는 효과 (CPU, torch).

과제(우리가 정한 합성 분포). 시연은 에피소드 단위이고, 한 에피소드의 프레임은 어긋남 s와 외관을 공유한다.
  s ~ U(-1, 1)            : 구멍과 핀의 가로 어긋남(에피소드마다 하나, 행동에 필요한 잠재 변수)
  외관 서명 u_ep ~ N(0, I) : 12차원, 에피소드마다 하나(조명·물체 배치 같은 무관한 세부). 프레임마다 0.1 흔들림
  프레임 t = 0..15        : 앞 절반은 접근(비접촉), 뒤 절반은 접촉(c = 1)
  현재 관측 x (15차원)    : 시각 v = s + 0.35e, 힘 이력 h = c(s + 0.25e) (비접촉이면 0.05e), 접촉 표시 c, 외관 u
  미래 관측 o_fut (28차원): 미래 힘 f = s·w + 0.05e (4차원, s를 거의 정확히 알려 줌)와
                            미래 세부 d = u·B + 0.3e (24차원, 행동과 무관한 외관 세부)
  시연 행동 a = -s + 0.25e (시연 잡음), 성공 = |a_hat + s| < 0.15
  학습: 에피소드 160개 × 16프레임(묶음 128, 600걸음). 외관 서명으로 학습 에피소드를 알아볼 수 있어서 '에피소드 외우기' 지름길이 있다.
  시험(새 에피소드 250개 × 16프레임): ID(같은 분포), 외관 변화(u 전체 +1.5 이동), 가림(시각 잡음 0.35 -> 1.0)

비교하는 학습 방식 (같은 몸통 MLP와 같은 행동 머리 크기)
  bc             : 현재 관측만으로 행동 회귀 (π0 w/ Force에 해당)
  joint_pred     : bc + 몸통에서 미래 관측 28차원 전체를 직접 예측하는 보조 손실(가중 1)
  distill        : ForceLDM식 교사-학생. 학습 질의 4개가 현재 관측 토큰에 교차 주의하여 미래 특징 z_S를 만들고,
                   교사는 o_fut를 부호화한 z_T로 행동을 예측. 손실 L_S + L_T + 0.5·(1 - cos(g(z_S), sg(z_T)))
  distill_qnoise : distill + 질의 입력에 RMS 척도 가우스 잡음(시간표 0 -> 0.3, p = 0.3–0.7). 공식 코드의 주입 위치와 같음
  distill_fnoise : distill + 같은 잡음을 질의 출력 특징 z_S에 직접 줌(더 강한 주입, 비교용)
  wo_distill     : distill에서 증류 손실을 뺌
  wo_LT          : distill에서 교사 행동 손실을 뺌(교사 부호기가 학습되지 않음)

측정: 성공률(ID, 외관 변화, 가림), 행동 MSE, '의존도' = z_S를 시험 평균으로 바꿨을 때 성공률이 떨어지는 폭,
      증류 정렬 cos의 학습–시험 차이, z_S의 s 선형 탐침 R^2(학습·시험).
실행: python3 analysis/toy_future_distill.py --part main    (torch 필요, 약 1분 30초)
      python3 analysis/toy_future_distill.py --part sweep   (약 1분 40초, 에피소드 수 48·480과 잡음 크기 1.0·3.0, 시드별 쌍체 비교 포함)
결과: analysis/toy_future_distill_results.json (부분마다 합친다). 시드와 시행 수를 함께 적는다.
잡음 크기 비교의 기준은 main의 distill 시드 0–4다(같은 학습 설정). 그래서 sweep은 main 뒤에 돌린다.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_future_distill_results.json"
torch.set_num_threads(4)

K_U, D_DET, N_F, T_EP = 12, 24, 4, 16
FW = np.array([1.0, 0.8, -0.6, 0.4])
WORLD = np.random.default_rng(12345)
B_DET = WORLD.normal(size=(K_U, D_DET)) / np.sqrt(K_U)
TOL = 0.15
N_TEST_EP = 250
E_TRAIN = 160
STEPS = 600
BATCH = 128
LR = 3e-3
WD = 1e-2
LAMBDA = 0.5
SIG_MAX, P_START, P_END = 0.3, 0.3, 0.7


def make_episodes(n_ep, rng, mode="id"):
    s_ep = rng.uniform(-1, 1, n_ep)
    u_ep = rng.normal(size=(n_ep, K_U))
    if mode == "app":
        u_ep = u_ep + 1.5
    n = n_ep * T_EP
    s = np.repeat(s_ep, T_EP)
    u = np.repeat(u_ep, T_EP, axis=0) + 0.1 * rng.normal(size=(n, K_U))
    c = (np.tile(np.arange(T_EP), n_ep) >= T_EP // 2).astype(float)
    sv = 1.0 if mode == "occl" else 0.35
    v = s + sv * rng.normal(size=n)
    h = c * (s + 0.25 * rng.normal(size=n)) + (1 - c) * 0.05 * rng.normal(size=n)
    x = np.column_stack([v, h, c, u])
    f = s[:, None] * FW[None, :] + 0.05 * rng.normal(size=(n, N_F))
    d = u @ B_DET + 0.3 * rng.normal(size=(n, D_DET))
    ofut = np.column_stack([f, d])
    a = -s + 0.25 * rng.normal(size=n)
    t = lambda z: torch.tensor(z, dtype=torch.float32)  # noqa: E731
    return t(x), t(ofut), t(a), t(s), t(c)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class Model(nn.Module):
    def __init__(self, kind, n_in=15, n_fut=N_F + D_DET, hid=64, m_q=4, dq=16, emb=32):
        super().__init__()
        self.kind = kind
        self.trunk = mlp(n_in, hid, hid)
        self.uses_q = kind.startswith("distill") or kind in ("wo_distill", "wo_LT")
        if self.uses_q:
            self.tok_val = nn.Parameter(torch.randn(n_in, emb) * 0.3)
            self.tok_pos = nn.Parameter(torch.randn(n_in, emb) * 0.3)
            self.q = nn.Parameter(torch.randn(m_q, emb) * 0.3)
            self.wq, self.wk, self.wv = (nn.Linear(emb, emb) for _ in range(3))
            self.q_out = nn.Sequential(nn.Linear(emb, 32), nn.SiLU(), nn.Linear(32, dq))
            self.head = mlp(hid + m_q * dq, hid, 1)
            self.t_enc = nn.Sequential(nn.Linear(n_fut, 64), nn.SiLU(), nn.Linear(64, m_q * dq))
            self.t_head = mlp(hid + m_q * dq, hid, 1)
            self.proj = nn.Sequential(nn.Linear(dq, 32), nn.SiLU(), nn.Linear(32, dq))
            self.m_q, self.dq = m_q, dq
        else:
            self.head = mlp(hid, hid, 1)
        if kind == "joint_pred":
            self.aux = nn.Linear(hid, n_fut)

    def student_z(self, x, qnoise=0.0):
        e = x[:, :, None] * self.tok_val[None] + self.tok_pos[None]  # (b, T, emb): 관측 성분마다 토큰 하나
        q = self.q[None].expand(x.shape[0], -1, -1)
        if qnoise > 0:
            rms = torch.sqrt((q ** 2).mean(-1, keepdim=True) + 1e-6)
            q = q + qnoise * rms * torch.randn_like(q)
        att = torch.softmax(self.wq(q) @ self.wk(e).transpose(1, 2) / np.sqrt(e.shape[-1]), dim=-1)
        return self.q_out(att @ self.wv(e))  # (b, m_q, dq)

    def forward_student(self, x, qnoise=0.0, fnoise=0.0, z_override=None):
        r = self.trunk(x)
        if not self.uses_q:
            return self.head(r).squeeze(-1), r, None
        z = self.student_z(x, qnoise) if z_override is None else z_override
        if fnoise > 0:
            rms = torch.sqrt((z ** 2).mean(-1, keepdim=True) + 1e-6)
            z = z + fnoise * rms * torch.randn_like(z)
        a = self.head(torch.cat([r, z.flatten(1)], -1)).squeeze(-1)
        return a, r, z

    def teacher(self, r, ofut):
        zt = self.t_enc(ofut).view(-1, self.m_q, self.dq)
        a = self.t_head(torch.cat([r, zt.flatten(1)], -1)).squeeze(-1)
        return a, zt


def sigma(p, smax):
    return smax * min(max((p - P_START) / (P_END - P_START), 0.0), 1.0)


def r2_probe(z, s):
    Z = torch.cat([z.flatten(1), torch.ones(len(z), 1)], 1)
    coef = torch.linalg.lstsq(Z, s[:, None]).solution
    pred = (Z @ coef).squeeze(-1)
    return float(1 - ((pred - s) ** 2).mean() / s.var()), coef


def train_eval(kind, seed, n_ep=E_TRAIN, smax=SIG_MAX, steps=STEPS):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, of, a, s, c = make_episodes(n_ep, rng, "id")
    mu, sd = of.mean(0), of.std(0) + 1e-6
    ofn = (of - mu) / sd
    m = Model(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed)
    n = len(x)
    for step in range(steps):
        p = step / (steps - 1)
        idx = torch.randint(0, n, (min(BATCH, n),), generator=gen)
        xb, ob, ab = x[idx], ofn[idx], a[idx]
        qn = sigma(p, smax) if kind == "distill_qnoise" else 0.0
        fn = sigma(p, smax) if kind == "distill_fnoise" else 0.0
        a_s, r, z = m.forward_student(xb, qnoise=qn, fnoise=fn)
        loss = F.mse_loss(a_s, ab)
        if kind == "joint_pred":
            loss = loss + F.mse_loss(m.aux(r), ob)
        if m.uses_q:
            a_t, zt = m.teacher(r, ob)
            if kind != "wo_LT":
                loss = loss + F.mse_loss(a_t, ab)
            if kind != "wo_distill":
                cos = F.cosine_similarity(m.proj(z), zt.detach(), dim=-1)
                loss = loss + LAMBDA * (1 - cos).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    res = {}
    with torch.no_grad():
        a_tr, _, z_tr = m.forward_student(x)
        res["train_success"] = float(((a_tr + s).abs() < TOL).float().mean())
        if m.uses_q:
            _, zt_tr = m.teacher(m.trunk(x), ofn)
            res["align_cos_train"] = float(F.cosine_similarity(m.proj(z_tr), zt_tr, dim=-1).mean())
            res["train_zS_r2_s"], coef_tr = r2_probe(z_tr, s)
        trng = np.random.default_rng(10_000 + seed)
        for mode in ("id", "app", "occl"):
            xt, oft, at, st, ct = make_episodes(N_TEST_EP, trng, mode)
            ah, _, zs = m.forward_student(xt)
            ok = ((ah + st).abs() < TOL).float()
            res[f"{mode}_success"] = float(ok.mean())
            res[f"{mode}_success_contact"] = float(ok[ct > 0.5].mean())
            res[f"{mode}_success_approach"] = float(ok[ct < 0.5].mean())
            res[f"{mode}_mse"] = float(((ah + st) ** 2).mean())
            if m.uses_q:
                zbar = zs.mean(0, keepdim=True).expand_as(zs)
                ab_, _, _ = m.forward_student(xt, z_override=zbar)
                res[f"{mode}_success_zmean"] = float(((ab_ + st).abs() < TOL).float().mean())
                res[f"{mode}_reliance"] = res[f"{mode}_success"] - res[f"{mode}_success_zmean"]
                _, ztt = m.teacher(m.trunk(xt), (oft - mu) / sd)
                res[f"{mode}_align_cos"] = float(F.cosine_similarity(m.proj(zs), ztt, dim=-1).mean())
                # 학습에서 맞춘 탐침 계수를 그대로 쓴 s 예측 R^2 (학습 때 z_S가 s를 담던 방식이 시험에서도 유지되는지)
                Z = torch.cat([zs.flatten(1), torch.ones(len(zs), 1)], 1)
                pred = (Z @ coef_tr).squeeze(-1)
                res[f"{mode}_zS_r2_s_trainprobe"] = float(1 - ((pred - st) ** 2).mean() / st.var())
    return res


def bayes_reference(n_ep=20_000, seed=7):
    """참고 기준: 새 에피소드에서는 외관 u가 s에 대해 아무것도 알려 주지 않는다. v, h, c만 쓰는 최적 선형 정책의 성공률."""
    rng = np.random.default_rng(seed)
    out = {}
    coef = None
    for mode in ("id", "app", "occl"):
        x, of, a, s, c = make_episodes(n_ep if mode == "id" else n_ep // 4, rng, mode)
        x, s = x.numpy(), s.numpy()
        Xd = np.column_stack([x[:, 0], x[:, 1], x[:, 0] * x[:, 2], x[:, 2], np.ones(len(x))])
        if coef is None:
            coef = np.linalg.lstsq(Xd, -s, rcond=None)[0]
            out["coef_v_h_vc_c_1"] = coef.tolist()
        ah = Xd @ coef
        out[f"{mode}_success_linear_v_h"] = float((np.abs(ah + s) < TOL).mean())
    return out


def summarize(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: {"mean": float(np.mean([r[k] for r in rows if k in r])), "sd": float(np.std([r[k] for r in rows if k in r], ddof=1)),
                "n": int(sum(1 for r in rows if k in r))} for k in keys}


def paired(rows_a, rows_b, key):
    from scipy import stats
    d = np.array([ra[key] - rb[key] for ra, rb in zip(rows_a, rows_b)])
    t = stats.ttest_1samp(d, 0.0)
    return {"mean_diff": float(d.mean()), "sd": float(d.std(ddof=1)), "n_seeds": len(d), "p_paired_t": float(t.pvalue),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["main", "sweep"], default="main")
    args = ap.parse_args()
    t0 = time.time()
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    res["config"] = {"episodes_train": E_TRAIN, "frames_per_episode": T_EP, "test_episodes_per_mode": N_TEST_EP, "steps": STEPS,
                     "batch": BATCH, "lr": LR, "weight_decay": WD, "lambda": LAMBDA, "sigma_max": SIG_MAX, "p_start": P_START,
                     "p_end": P_END, "tol": TOL, "world_seed": 12345, "torch_threads": 4, "torch": torch.__version__,
                     "numpy": np.__version__, "data_seed": "seed (학습), 10000 + seed (시험)"}
    if args.part == "main":
        seeds = list(range(10))
        kinds = ["bc", "joint_pred", "distill", "distill_qnoise", "distill_fnoise", "wo_distill", "wo_LT"]
        runs = {k: [train_eval(k, s) for s in seeds] for k in kinds}
        res["main"] = {"seeds": seeds, "summary": {k: summarize(v) for k, v in runs.items()}, "runs": runs}
        comp = {}
        for a_, b_ in [("distill", "bc"), ("distill", "joint_pred"), ("joint_pred", "bc"), ("distill_qnoise", "distill"),
                       ("distill_fnoise", "distill"), ("distill", "wo_distill"), ("distill", "wo_LT")]:
            comp[f"{a_} - {b_}"] = {m: paired(runs[a_], runs[b_], f"{m}_success") for m in ("id", "app", "occl")}
        for a_ in ("distill_qnoise", "distill_fnoise"):
            comp[f"{a_} - distill (reliance)"] = {m: paired(runs[a_], runs["distill"], f"{m}_reliance") for m in ("id", "app", "occl")}
        res["main"]["paired"] = comp
        res["bayes_reference"] = bayes_reference()
    else:
        seeds = list(range(5))
        modes = ("id", "app", "occl")
        sweep_n, runs_n, paired_n = {}, {}, {}
        for n_ep in (48, 480):
            runs = {k: [train_eval(k, s, n_ep=n_ep) for s in seeds] for k in ("bc", "distill", "distill_qnoise", "distill_fnoise")}
            sweep_n[str(n_ep)] = {k: summarize(v) for k, v in runs.items()}
            runs_n[str(n_ep)] = runs
            paired_n[str(n_ep)] = {f"{a_} - {b_}": {m: paired(runs[a_], runs[b_], f"{m}_success") for m in modes}
                                   for a_, b_ in [("distill", "bc"), ("distill_qnoise", "distill"), ("distill_fnoise", "distill")]}
        # 잡음 크기 비교의 기준: main의 distill 시드 0–4 (학습 에피소드 160개, 같은 학습 설정)
        base = res.get("main", {}).get("runs", {}).get("distill", [])[: len(seeds)]
        sweep_sigma, runs_sigma, paired_sigma = {}, {}, {}
        for smax in (1.0, 3.0):
            for k in ("distill_qnoise", "distill_fnoise"):
                name = f"{k}_smax{smax}"
                runs = [train_eval(k, s, smax=smax) for s in seeds]
                sweep_sigma[name] = summarize(runs)
                runs_sigma[name] = runs
                if len(base) == len(seeds):
                    paired_sigma[f"{name} - distill"] = {m: paired(runs, base, f"{m}_success") for m in modes}
                    paired_sigma[f"{name} - distill (reliance)"] = {m: paired(runs, base, f"{m}_reliance") for m in modes}
        res["sweep"] = {"seeds": seeds, "by_train_episodes": sweep_n, "by_sigma_max_160ep": sweep_sigma,
                        "paired_by_train_episodes": paired_n, "paired_sigma_vs_main_distill_seeds0_4": paired_sigma,
                        "runs_by_train_episodes": runs_n, "runs_by_sigma_max_160ep": runs_sigma}
    res.setdefault("elapsed_s", {})[args.part] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), "elapsed", res["elapsed_s"])
    fmt = lambda v, m: f"{v[m + '_success']['mean']:.3f}±{v[m + '_success']['sd']:.3f}"  # noqa: E731
    if args.part == "main":
        for k, v in res["main"]["summary"].items():
            extra = ""
            if "id_reliance" in v:
                extra = (f" rel={v['id_reliance']['mean']:.3f}/{v['app_reliance']['mean']:.3f}/{v['occl_reliance']['mean']:.3f}"
                         f" cos tr/id/app={v['align_cos_train']['mean']:.3f}/{v['id_align_cos']['mean']:.3f}/{v['app_align_cos']['mean']:.3f}"
                         f" r2 tr/id={v['train_zS_r2_s']['mean']:.3f}/{v['id_zS_r2_s_trainprobe']['mean']:.3f}")
            print(f"{k:15s} id={fmt(v, 'id')} app={fmt(v, 'app')} occl={fmt(v, 'occl')} tr={v['train_success']['mean']:.3f}{extra}")
        for k, v in res["main"]["paired"].items():
            print(k, {m: (round(x["mean_diff"], 3), round(x["p_paired_t"], 3), x["wins"], x["losses"]) for m, x in v.items()})
        print("bayes", res["bayes_reference"])
    else:
        for n_ep, d in res["sweep"]["by_train_episodes"].items():
            print("E", n_ep, {k: tuple(round(v[m + "_success"]["mean"], 3) for m in ("id", "app", "occl")) for k, v in d.items()})
        for k, v in res["sweep"]["by_sigma_max_160ep"].items():
            print(k, tuple(round(v[m + "_success"]["mean"], 3) for m in ("id", "app", "occl")), "rel",
                  tuple(round(v[m + "_reliance"]["mean"], 3) for m in ("id", "app", "occl")))
        for group in ("paired_by_train_episodes", "paired_sigma_vs_main_distill_seeds0_4"):
            for k, v in res["sweep"][group].items():
                if isinstance(next(iter(v.values())), dict) and "mean_diff" not in next(iter(v.values())):
                    for kk, vv in v.items():
                        print(group, k, kk, {m: (round(x["mean_diff"], 3), round(x["p_paired_t"], 3), x["wins"], x["losses"]) for m, x in vv.items()})
                else:
                    print(group, k, {m: (round(x["mean_diff"], 3), round(x["p_paired_t"], 3), x["wins"], x["losses"]) for m, x in v.items()})


if __name__ == "__main__":
    main()
