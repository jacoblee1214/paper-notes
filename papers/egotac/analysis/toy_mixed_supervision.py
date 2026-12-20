"""EgoTac 합성 토이 T2 (torch CPU). 실행: python3 analysis/toy_mixed_supervision.py (torch 필요) -> analysis/toy_mixed_supervision_results.json

질문: 힘을 잰 '장갑' 데이터(힘 + 힘 문턱 접촉)와 접촉만 있는 '맨손' 데이터(거리 문턱 접촉)를 한 모델에 섞을 때,
      섞는 방식(혼합 여부, 일관성 손실 Lcons의 세기, 거리 문턱의 폭)이 도메인 안 힘 오차, 맨손 OOD 접촉 판정,
      맨손 OOD 힘 궤적, 그리고 '힘이 없는데 힘을 예측하는' 비율에 어떻게 영향을 주는가.

구성 (모두 우리가 정한 합성 분포):
- 한 손을 꼭짓점 64개(띠 모양 조각 8개 x 8)로 둔다. 조각마다 상태는 자유, 근접(물체에서 문턱 거리 안이지만 힘 없음), 접촉 셋이고
  녹화 안에서 마르코프 사슬로 바뀐다. 접촉일 때 힘은 조각 안 가우스 모양(폭 1.2 꼭짓점), 크기는 로그정규.
- 장갑 표지: 힘 F와 접촉 1[F > 0.05] (EgoTac-SC 방식, 식 6).
- 맨손 표지: 거리 문턱 접촉 1[|v - 중심| <= kappa] (근접 상태도 접촉으로 표시, 식 8 방식). 힘 표지는 없다.
- 관측 특징 48차원: 상태를 섞은 선형 사상 + 도메인 겉모습. 장갑은 힘 단서를 절반으로 가리고 장갑 겉모습을 더한다.
  맨손은 사상이 조금 다르다(도메인 차이 gamma). 근접과 접촉은 겉모습이 비슷하게 만든다.
- 모델: 공유 MLP + 힘 머리 + 접촉 머리. 손실은 논문 식 14-20과 공식 코드의 기본값(log1p, z 정규화, 가중 1, 0.2, 1, 0.05,
  pos_weight 2, theta 0.05, tau_c 0.03)을 따른다.
시드 5개 x 조건 7개, 학습 700걸음(배치 256). 한 번 실행 약 1분 35초, 프로세스 하나, torch 스레드 4.
힘 정규화 통계(꼭짓점별 log1p 평균·표준편차)는 모든 조건에서 장갑 학습 표본으로 계산한다(조건 B도 같음).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_mixed_supervision_results.json"
torch.set_num_threads(4)

NP, NV = 8, 8          # 조각 수, 조각당 꼭짓점
V = NP * NV
DX = 48
THETA, TAU_C = 0.05, 0.03
W_F, W_A, W_C, W_CONS = 1.0, 0.2, 1.0, 0.05
POS_W = 2.0
STEPS, BATCH = 700, 256


def gen_domain(rng, A_map, n_rec, T, domain, kappa, q_hover, gamma, glove_u, bare_u, delta):
    """한 도메인의 녹화 n_rec개. 반환: x (N, DX), 힘 F (N, V), 힘 접촉 Cf, 거리 접촉 Cp, 녹화 번호."""
    N = n_rec * T
    # 조각 상태 마르코프 사슬: 0 자유, 1 근접, 2 접촉
    p_stay = 0.97
    state = np.zeros((N, NP), dtype=int)
    centers = np.zeros((N, NP))
    amp = np.zeros((N, NP))
    rec = np.repeat(np.arange(n_rec), T)
    stat = np.array([1 - q_hover - 0.25, q_hover, 0.25])
    for r_ in range(n_rec):
        s = rng.choice(3, size=NP, p=stat)
        c = rng.uniform(1.5, 6.5, NP)
        a = np.exp(rng.normal(-0.5, 0.6, NP))
        for t in range(T):
            i = r_ * T + t
            sw = rng.random(NP) > p_stay
            s = np.where(sw, rng.choice(3, size=NP, p=stat), s)
            c = np.where(sw, rng.uniform(1.5, 6.5, NP), np.clip(c + 0.05 * rng.standard_normal(NP), 1.0, 7.0))
            a = np.where(sw, np.exp(rng.normal(-0.5, 0.6, NP)), a * np.exp(0.03 * rng.standard_normal(NP)))
            state[i], centers[i], amp[i] = s, c, a
    v_idx = np.arange(NV)[None, None, :]
    dist = np.abs(v_idx - centers[:, :, None])
    contact = (state == 2)[:, :, None]
    near = (state >= 1)[:, :, None]
    Fv = (amp[:, :, None] * np.exp(-dist ** 2 / (2 * 1.2 ** 2))) * contact
    Fv = Fv.reshape(N, V)
    Cf = (Fv > THETA).astype(np.float32)
    Cp = ((dist <= kappa) & near).reshape(N, V).astype(np.float32)
    # 잠재 z: 조각마다 [접촉, 근접, 중심/8, log1p(힘 크기) * 접촉]
    z = np.concatenate([(state == 2).astype(float), (state == 1).astype(float), centers / 8.0,
                        np.log1p(amp) * (state == 2)], axis=1)  # (N, 32)
    if domain == "glove":
        zz = z.copy()
        zz[:, 3 * NP:] *= 0.5  # 장갑이 힘 단서(피부 변형 등)를 가림
        x = zz @ A_map.T + glove_u
    else:
        x = z @ (A_map + gamma * delta).T + bare_u
    x = x + 0.3 * rng.standard_normal(x.shape)
    return x.astype(np.float32), Fv.astype(np.float32), Cf, Cp, rec


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(DX, 128), nn.Mish(), nn.Linear(128, 128), nn.Mish())
        self.force = nn.Sequential(nn.Linear(128, 128), nn.Mish(), nn.Linear(128, V))
        self.contact = nn.Sequential(nn.Linear(128, 128), nn.Mish(), nn.Linear(128, V))

    def forward(self, x):
        h = self.trunk(x)
        return self.force(h), self.contact(h)


def masked_mean(v, m):
    d = m.sum()
    return (v * m).sum() / d.clamp_min(1e-6) if d > 0 else v.sum() * 0.0


def f1_auroc(prob, y):
    pred = prob > 0.5
    yb = y > 0.5
    tp = np.sum(pred & yb)
    fp = np.sum(pred & ~yb)
    fn = np.sum(~pred & yb)
    f1 = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    # AUROC (순위 통계)
    s = prob.ravel()
    t = yb.ravel()
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = t.sum(), (~t).sum()
    auroc = float((ranks[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 > 0 and n0 > 0 else float("nan")
    return float(f1), auroc


def run(seed, cond, data, steps=STEPS, batch=BATCH):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 77)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    g, b = data["glove_train"], data["bare_train"][cond["bare_key"]]
    # 힘 정규화: 장갑 학습 표본의 log1p 힘으로 꼭짓점별 z 정규화(표준편차에 0.05 더함, 코드와 같음)
    lf = np.log1p(g["F"])
    mu, sd = lf.mean(0), lf.std(0) + 0.05
    mu_t, sd_t = torch.tensor(mu), torch.tensor(sd)
    use_g, use_b = cond["use_glove"], cond["use_bare"]
    p_g = 0.5 if (use_g and use_b) else (1.0 if use_g else 0.0)  # 같은 크기 두 원천, 온도 0.5면 반반
    w_cons = cond["w_cons"]
    for step in range(steps):
        n_g = int(rng.binomial(batch, p_g))
        n_b = batch - n_g
        xs, Ft, Fm, Ct = [], [], [], []
        if n_g > 0:
            i = rng.integers(0, len(g["x"]), n_g)
            xs.append(g["x"][i]); Ft.append(g["F"][i]); Fm.append(np.ones((n_g, V), np.float32)); Ct.append(g["Cf"][i])
        if n_b > 0:
            i = rng.integers(0, len(b["x"]), n_b)
            xs.append(b["x"][i]); Ft.append(np.zeros((n_b, V), np.float32)); Fm.append(np.zeros((n_b, V), np.float32))
            Ct.append(b["Cp"][i])
        x = torch.tensor(np.concatenate(xs))
        Fraw = torch.tensor(np.concatenate(Ft))
        Fmask = torch.tensor(np.concatenate(Fm))
        Cy = torch.tensor(np.concatenate(Ct))
        tgt = (torch.log1p(Fraw) - mu_t) / sd_t
        pf, pc = net(x)
        LF = masked_mean((pf - tgt) ** 2, Fmask)
        act = (torch.log1p(Fraw) > THETA).float() * Fmask  # 코드처럼 log1p 값에 문턱 0.05
        LA = masked_mean(F.smooth_l1_loss(pf, tgt, reduction="none"), act)
        LC = F.binary_cross_entropy_with_logits(pc, Cy, pos_weight=torch.tensor(POS_W), reduction="mean")
        pr = pf * sd_t + mu_t  # log1p 공간의 힘 예측
        zf = (pr - THETA) / (TAU_C + 1e-6)
        Lcons = F.binary_cross_entropy_with_logits(zf, torch.sigmoid(pc.detach()), reduction="mean")
        loss = W_C * LC + w_cons * Lcons
        if use_g:
            loss = loss + W_F * LF + W_A * LA
        opt.zero_grad()
        loss.backward()
        opt.step()

    def predict(x):
        with torch.no_grad():
            pf, pc = net(torch.tensor(x))
            Fhat = torch.expm1(pf * sd_t + mu_t).numpy()
            return Fhat, torch.sigmoid(pc).numpy()

    out = {}
    gt = data["glove_test"]
    Fh, Ph = predict(gt["x"])
    act = gt["F"] > THETA
    out["in_mae"] = float(np.mean(np.abs(Fh - gt["F"])))
    out["in_mae_act"] = float(np.mean(np.abs(Fh - gt["F"])[act]))
    out["in_contact_f1"] = f1_auroc(Ph, gt["Cf"])[0]
    bt = data["bare_test"][cond["bare_key"]]
    Fh, Ph = predict(bt["x"])
    f1, au = f1_auroc(Ph, bt["Cp"])
    out["ood_contact_f1"], out["ood_contact_auroc"] = f1, au
    # OOD 힘 궤적: 녹화마다 손 전체 힘의 피어슨 상관과 force-cosine (다른 센서 이득 1.7을 곱한 뒤 [0, 1] 정규화)
    pears, coss = [], []
    for r_ in np.unique(bt["rec"]):
        m = bt["rec"] == r_
        sg = (1.7 * bt["F"][m]).sum(1)
        sp = np.maximum(Fh[m], 0).sum(1)
        sg = sg / (sg.max() + 1e-8)
        sp = sp / (sp.max() + 1e-8)
        if sg.std() > 1e-8 and sp.std() > 1e-8:
            pears.append(np.corrcoef(sp, sg)[0, 1])
        coss.append(np.dot(sp, sg) / (np.linalg.norm(sp) * np.linalg.norm(sg) + 1e-8))
    out["ood_force_pearson"] = float(np.mean(pears))
    out["ood_force_cosine"] = float(np.mean(coss))
    # 힘이 없는데(정답 힘 0) 거리 접촉 표지는 1인 꼭짓점에서 힘을 문턱 위로 예측하는 비율
    ph = (bt["F"] <= 1e-6) & (bt["Cp"] > 0.5)
    out["ood_phantom_force_rate"] = float(np.mean(Fh[ph] > THETA)) if ph.any() else None
    noc = (bt["F"] <= 1e-6) & (bt["Cp"] < 0.5)
    out["ood_false_force_rate_free"] = float(np.mean(Fh[noc] > THETA))
    return out


def build_data(seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((DX, 4 * NP)) / np.sqrt(4 * NP) * 2.0
    A[:, NP:2 * NP] = 0.8 * A[:, :NP] + 0.6 * A[:, NP:2 * NP]  # 근접은 접촉과 겉모습이 비슷
    delta = rng.standard_normal(A.shape) / np.sqrt(4 * NP) * 2.0
    glove_u = rng.standard_normal(DX) * 1.0
    bare_u = rng.standard_normal(DX) * 0.3
    common = dict(A_map=A, gamma=0.35, glove_u=glove_u, bare_u=bare_u, delta=delta)
    data = {}
    x, Fv, Cf, Cp, rec = gen_domain(rng, T=300, n_rec=40, domain="glove", kappa=2.0, q_hover=0.15, **common)
    data["glove_train"] = {"x": x, "F": Fv, "Cf": Cf}
    x, Fv, Cf, Cp, rec = gen_domain(rng, T=300, n_rec=10, domain="glove", kappa=2.0, q_hover=0.15, **common)
    data["glove_test"] = {"x": x, "F": Fv, "Cf": Cf}
    data["bare_train"], data["bare_test"] = {}, {}
    for key, kappa, qh in (("k2_h15", 2.0, 0.15), ("k3_h30", 3.0, 0.30)):
        x, Fv, Cf, Cp, rec = gen_domain(rng, T=300, n_rec=40, domain="bare", kappa=kappa, q_hover=qh, **common)
        data["bare_train"][key] = {"x": x, "Cp": Cp}
        x, Fv, Cf, Cp, rec = gen_domain(rng, T=300, n_rec=10, domain="bare", kappa=kappa, q_hover=qh, **common)
        data["bare_test"][key] = {"x": x, "F": Fv, "Cp": Cp, "rec": rec}
    stats = {"glove_active_vertex_share": float((data["glove_train"]["F"] > THETA).mean()),
             "glove_mean_active_force": float(data["glove_train"]["F"][data["glove_train"]["F"] > THETA].mean()),
             "bare_prox_contact_share": {k: float(v["Cp"].mean()) for k, v in data["bare_train"].items()}}
    return data, stats


CONDS = {
    "A_glove_only": dict(use_glove=True, use_bare=False, w_cons=W_CONS, bare_key="k2_h15"),
    "B_bare_contact_only": dict(use_glove=False, use_bare=True, w_cons=W_CONS, bare_key="k2_h15"),
    "C_mixed": dict(use_glove=True, use_bare=True, w_cons=W_CONS, bare_key="k2_h15"),
    "D_mixed_no_Lcons": dict(use_glove=True, use_bare=True, w_cons=0.0, bare_key="k2_h15"),
    "E_mixed_Lcons_x10": dict(use_glove=True, use_bare=True, w_cons=0.5, bare_key="k2_h15"),
    "F_mixed_wide_prox": dict(use_glove=True, use_bare=True, w_cons=W_CONS, bare_key="k3_h30"),
    "G_mixed_wide_prox_Lcons_x10": dict(use_glove=True, use_bare=True, w_cons=0.5, bare_key="k3_h30"),
}


def main():
    t0 = time.time()
    seeds = [0, 1, 2, 3, 4]
    runs, data_stats = [], []
    for seed in seeds:
        data, st = build_data(seed)
        data_stats.append(st)
        for name, cond in CONDS.items():
            o = run(seed, cond, data)
            o.update({"seed": seed, "cond": name})
            runs.append(o)
            print(seed, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k not in ("seed", "cond")})
    keys = [k for k in runs[0] if k not in ("seed", "cond")]
    summ = {}
    for name in CONDS:
        rows = [x for x in runs if x["cond"] == name]
        summ[name] = {k: {"mean": float(np.mean([x[k] for x in rows if x[k] is not None])),
                          "sd": float(np.std([x[k] for x in rows if x[k] is not None], ddof=1))} for k in keys}
    # 짝 비교 (같은 시드): C 대 A, D 대 C, E 대 C, G 대 F
    pairs = {}
    for a, bnm in (("C_mixed", "A_glove_only"), ("C_mixed", "D_mixed_no_Lcons"), ("E_mixed_Lcons_x10", "C_mixed"),
                   ("G_mixed_wide_prox_Lcons_x10", "F_mixed_wide_prox"), ("F_mixed_wide_prox", "C_mixed")):
        d = {}
        for k in keys:
            va = [x[k] for x in runs if x["cond"] == a]
            vb = [x[k] for x in runs if x["cond"] == bnm]
            if None in va or None in vb:
                continue
            diff = np.array(va) - np.array(vb)
            d[k] = {"mean_diff": float(diff.mean()), "n_seeds_positive": int((diff > 0).sum()), "n": len(diff)}
        pairs[f"{a} - {bnm}"] = d
    res = {"seeds": seeds, "conditions": CONDS, "steps": STEPS, "batch": BATCH,
           "loss_weights": {"F": W_F, "A": W_A, "C": W_C, "cons_default": W_CONS}, "theta": THETA, "tau_c": TAU_C,
           "pos_weight": POS_W, "data_stats": data_stats, "runs": runs, "summary": summ, "paired": pairs,
           "timing_s": round(time.time() - t0, 1),
           "note": "합성 분포와 상수는 우리가 정했다. 방향을 보는 실험이며 논문 수치의 재현이 아니다."}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("timing", res["timing_s"], "s; wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
