"""1축 누르기 합성 토이 T1-T3 (ForceFlow, arXiv:2605.11048). torch CPU, 프로세스 하나.

목표 힘 20 N까지 눌러 유지하는 1축 과제(Stamp를 줄인 것). 종이 더미 높이 h와 강성 k는 에피소드마다 다르고,
영상 특징은 도구 높이 z(와 T2에서는 h의 약한 단서)를 128차원에 흩어 담는다. 힘 센서에는 잡음과 가끔 튀는 값이 있다.

  T1 (--part nocue): 영상에 h 정보가 없음. 힘 융합 방식 셋(이어 붙이기, 토큰, AdaLN)과 미래 힘 공동 예측 유무,
                     영상만 쓰는 정책을 같은 시연으로 학습해 닫힌 루프 성공률을 비교한다.
  T2 (--part cue):   지름길이 생기기 쉬운 조건. 학습 분포에서는 영상에 h의 강한 단서(표준편차 0.05)가 있고 힘 잡음이 크다
                     (1.5 N, 튐 5%·8 N). OOD에서는 단서가 h와 무관하고 강성 범위가 넓다.
  T2b (--part cue_size): T2와 같은 시연·시험 에피소드에서 모델 크기만 바꾼 대조(넓은 이어 붙이기, d = 64 토큰, d = 32 AdaLN).
                     T2 결과가 있어야 돈다.
  T3 (--part chunk): 학습 없이, 행동 청크를 Ta걸음 열린 루프로 실행할 때 접촉 뒤 힘을 다시 보기까지의 걸음 수와
                     최대 힘 초과를 계산한다(공식 추론 코드: 64걸음 예측, 32걸음 실행, 30 Hz).

결과: analysis/toy_force_fusion_results.json (부분마다 키가 따로 저장되고, 다른 부분의 결과는 지우지 않는다)
실행 (torch 2.15 CPU, 한 부분 2분 이하. 아래 순서로 돌린다):
  python3 analysis/toy_force_fusion.py --part nocue
  python3 analysis/toy_force_fusion.py --part cue
  python3 analysis/toy_force_fusion.py --part cue_size
  python3 analysis/toy_force_fusion.py --part chunk
생성 분포와 모델 크기는 우리가 정했다. 비율보다 방향을 보는 토이다. 회귀(결정적 BC)로 학습해 흐름 매칭의 생성 과정은 빠져 있다.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_force_fusion_results.json"

Z0, H_LO, H_HI = 60.0, 5.0, 50.0          # 시작 높이, 더미 높이 범위 (mm)
F_STAR, F_TOL, F_MAX = 20.0, 4.0, 45.0     # 목표 힘, 성공 허용폭, 최대 허용 힘 (N)
K_TRAIN, K_OOD = (2.0, 6.0), (1.0, 9.0)    # 강성 (N/mm)
SIG_F, SPIKE_P, SPIKE_A = 0.6, 0.03, 4.0   # 힘 센서 잡음 (N), 튐 확률, 튐 크기 (T1 값. T2는 main에서 바꿈)
CUE_SD = 0.2                               # 학습 분포에서 영상 단서의 잡음 (T2는 0.05)
V_MAX, BETA = 1.0, 0.1                     # 전문가 최대 속도 (mm/걸음), 힘 비례 이득 (mm/N)
T_EP, HIST, D_VIS, N_TOK = 100, 10, 128, 8
N_DEMO, N_EVAL, N_PROBE = 60, 200, 2000
TRAIN_STEPS, BATCH, LR = 700, 128, 1e-3
SEEDS = [0, 1, 2, 3, 4]
WORLD_SEED = 1234                          # 영상 사영 행렬(카메라)은 모든 시드에서 같다
torch.set_num_threads(3)


# ------------------------------------------------------------------ 환경
class World:
    def __init__(self):
        g = np.random.default_rng(WORLD_SEED)
        self.A = g.normal(0, 1.5, size=(D_VIS, 2))
        self.b = g.normal(0, 0.5, size=D_VIS)

    def vision(self, z, cue, rng):
        s = np.stack([z / Z0 - 0.5, cue], axis=-1)
        return np.tanh(s @ self.A.T + self.b) + rng.normal(0, 0.05, size=(len(z), D_VIS))


def expert(f_true):
    return -np.clip(BETA * (F_STAR - f_true), -V_MAX, V_MAX)


def measure(f_true, rng):
    spike = (rng.random(f_true.shape) < SPIKE_P) * rng.choice([-1.0, 1.0], size=f_true.shape) * SPIKE_A
    return f_true + rng.normal(0, SIG_F, size=f_true.shape) + spike


def sample_tasks(n, kr, rng, cue_mode, ood):
    h = rng.uniform(H_LO, H_HI, n)
    k = rng.uniform(kr[0], kr[1], n)
    if cue_mode == "none":
        cue = np.zeros(n)
    elif ood:
        cue = rng.uniform(-1, 1, n)
    else:
        cue = (h - 27.5) / 22.5 + rng.normal(0, CUE_SD, n)
    return h, k, cue


def rollout(world, policy_fn, h, k, cue, rng, act_noise=0.0, record=False):
    """policy_fn(obs) -> dz(mm). policy_fn=None 이면 전문가(참 힘). 여러 에피소드를 한꺼번에 돈다."""
    n = len(h)
    z = np.full(n, Z0)
    fh = np.zeros((n, HIST))
    peak = np.zeros(n)
    last = []
    rec = {"vis": [], "z": [], "fh": [], "a": [], "fnext": [], "cue": []}
    f_true = np.zeros(n)
    for t in range(T_EP):
        f_true = k * np.maximum(0.0, h - z)
        fm = measure(f_true, rng)
        fh = np.concatenate([fh[:, 1:], fm[:, None]], axis=1) if t > 0 else np.repeat(fm[:, None], HIST, axis=1)
        zo = z + rng.normal(0, 0.2, n)
        vis = world.vision(zo, cue, rng)
        a_exp = expert(f_true)
        if policy_fn is None:
            a = a_exp
        else:
            a = policy_fn(vis, zo, fh)
        if record:
            rec["vis"].append(vis); rec["z"].append(zo); rec["fh"].append(fh.copy()); rec["a"].append(a_exp)
            rec["cue"].append(cue.copy())
        a_exec = np.clip(a + (rng.normal(0, act_noise, n) if act_noise > 0 else 0.0), -1.5, 1.5)
        z = np.clip(z + a_exec, 0.0, Z0 + 10)
        f_next = k * np.maximum(0.0, h - z)
        if record:
            rec["fnext"].append(measure(f_next, rng))
        peak = np.maximum(peak, f_next)
        if t >= T_EP - 10:
            last.append(f_next)
    final = np.mean(np.stack(last), axis=0)
    ok = (np.abs(final - F_STAR) <= F_TOL) & (peak <= F_MAX)
    out = {"success": ok, "final": final, "peak": peak}
    if record:
        out["data"] = {key: np.concatenate(v, axis=0) for key, v in rec.items()}
    return out


# ------------------------------------------------------------------ 모델
class MLP(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


class VisionOnly(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.mlp = MLP(D_VIS + 1, 96, out)

    def forward(self, vis, z, fh):
        return self.mlp(torch.cat([vis, z], -1))


class Concat(nn.Module):
    """영상·자세·힘 이력을 한 벡터로 이어 붙인다(힘은 139차원 가운데 10차원)."""

    def __init__(self, out):
        super().__init__()
        self.mlp = MLP(D_VIS + 1 + HIST, 96, out)

    def forward(self, vis, z, fh):
        return self.mlp(torch.cat([vis, z, fh], -1))


class TokenFusion(nn.Module):
    """영상 토큰 8개, 자세 토큰, 힘 이력 토큰 하나, 읽기 토큰을 한 트랜스포머에 함께 넣는다."""

    def __init__(self, out, d=48):
        super().__init__()
        self.vis = nn.Linear(D_VIS // N_TOK, d)
        self.zt = nn.Linear(1, d)
        self.ft = nn.Linear(HIST, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, N_TOK + 3, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out))

    def forward(self, vis, z, fh):
        b = vis.shape[0]
        tok = torch.cat([self.cls.expand(b, -1, -1), self.vis(vis.view(b, N_TOK, -1)),
                         self.zt(z)[:, None], self.ft(fh)[:, None]], 1) + self.pos
        return self.head(self.enc(tok)[:, 0])


class AdaLNFusion(nn.Module):
    """ForceFlow식: 자세+힘 이력 -> c_vec 가 모든 블록의 LayerNorm을 조절(AdaLN-Zero), 영상 토큰은 교차 주의의 K, V."""

    def __init__(self, out, d=48, depth=2):
        super().__init__()
        self.c = nn.Sequential(nn.Linear(1 + HIST, d), nn.SiLU(), nn.Linear(d, d))
        self.vis = nn.Sequential(nn.Linear(D_VIS // N_TOK, d), nn.LayerNorm(d))
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mods = nn.ModuleList([nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d)) for _ in range(depth)])
        self.cas = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(depth)])
        self.ffs = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.fmod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.head = nn.Linear(d, out)
        for m in list(self.mods) + [self.fmod]:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

    def forward(self, vis, z, fh):
        b = vis.shape[0]
        c = self.c(torch.cat([z, fh], -1))
        kv = self.vis(vis.view(b, N_TOK, -1))
        x = self.q.expand(b, -1, -1)
        for mod, ca, ff in zip(self.mods, self.cas, self.ffs):
            sh1, sc1, g1, sh2, sc2, g2 = mod(c)[:, None].chunk(6, -1)
            h = self.norm(x) * (1 + sc1) + sh1
            x = x + g1 * ca(h, kv, kv)[0]
            h = self.norm(x) * (1 + sc2) + sh2
            x = x + g2 * ff(h)
        sh, sc = self.fmod(c)[:, None].chunk(2, -1)
        return self.head(self.norm(x) * (1 + sc) + sh)[:, 0]


VARIANTS = [("vision_only", VisionOnly, False), ("concat", Concat, False), ("concat+pred", Concat, True),
            ("token", TokenFusion, False), ("token+pred", TokenFusion, True),
            ("adaln", AdaLNFusion, False), ("adaln+pred", AdaLNFusion, True)]


class ConcatWide(Concat):
    """크기 대조용: 이어 붙이기 MLP의 너비를 192로 늘려 AdaLN(d=48)과 파라미터 수를 비슷하게 맞춘다."""

    def __init__(self, out):
        nn.Module.__init__(self)
        self.mlp = MLP(D_VIS + 1 + HIST, 192, out)


# T2b (--part cue_size): T2와 같은 시연·시험 에피소드에서 모델 크기만 바꾼 대조
VARIANTS_SIZE = [("concat_wide", ConcatWide, False), ("token_d64", lambda o: TokenFusion(o, d=64), False),
                 ("adaln_d32", lambda o: AdaLNFusion(o, d=32), False)]


def to_t(x):
    return torch.as_tensor(x, dtype=torch.float32)


def prep(vis, z, fh):
    return to_t(vis), to_t(z / Z0)[:, None], to_t(fh / 30.0)


def train(model, data, aux, seed):
    torch.manual_seed(seed)
    vis, z, fh = prep(data["vis"], data["z"], data["fh"])
    a = to_t(data["a"] / V_MAX)
    fn = to_t(data["fnext"] / 30.0)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    n = len(a)
    for step in range(TRAIN_STEPS):
        idx = torch.randint(0, n, (BATCH,), generator=g)
        out = model(vis[idx], z[idx], fh[idx])
        loss = ((out[:, 0] - a[idx]) ** 2).mean()
        if aux:
            loss = loss + ((out[:, 1] - fn[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.item())


def policy_fn_of(model):
    def fn(vis, z, fh):
        with torch.no_grad():
            return model(*prep(vis, z, fh))[:, 0].numpy() * V_MAX
    return fn


def reliance(model, probe, rng, world):
    """시험 상태에서 힘 이력, 영상 전체, 영상 속 단서만을 배치 안에서 섞었을 때 행동이 얼마나 바뀌는지(행동 표준편차 단위)."""
    vis, z, fh = prep(probe["vis"], probe["z"], probe["fh"])
    perm_np = rng.permutation(len(probe["z"]))
    vis_cue = to_t(world.vision(probe["z"], probe["cue"][perm_np], rng))
    with torch.no_grad():
        base = model(vis, z, fh)[:, 0]
        perm = torch.as_tensor(perm_np)
        df = (model(vis, z, fh[perm])[:, 0] - base).abs().mean()
        dv = (model(vis[perm], z, fh)[:, 0] - base).abs().mean()
        dc = (model(vis_cue, z, fh)[:, 0] - base).abs().mean()
        sd = base.std() + 1e-8
    return float(df / sd), float(dv / sd), float(dc / sd)


def paired_diffs(per_a, per_b, a_name, b_name):
    """같은 시드(같은 시연·시험 에피소드)에서 두 모델의 성공률·최종 힘 오차 차이. 시드 5개에 대한 짝지은 t 검정."""
    out = {}
    for split in ("ID", "OOD"):
        d = np.array([ra["models"][a_name][split]["success"] - rb["models"][b_name][split]["success"]
                      for ra, rb in zip(per_a, per_b)])
        e = np.array([ra["models"][a_name][split]["final_abs_err_N"] - rb["models"][b_name][split]["final_abs_err_N"]
                      for ra, rb in zip(per_a, per_b)])
        t_p = float(stats.ttest_1samp(d, 0.0).pvalue) if np.std(d) > 0 else 1.0
        e_p = float(stats.ttest_1samp(e, 0.0).pvalue) if np.std(e) > 0 else 1.0
        out[f"{a_name} - {b_name} ({split})"] = {"mean_diff_pp": round(100 * float(d.mean()), 2),
                                                 "per_seed_pp": [round(100 * float(x), 1) for x in d],
                                                 "paired_t_p": round(t_p, 4),
                                                 "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
                                                 "final_err_diff_N": round(float(e.mean()), 3),
                                                 "final_err_paired_t_p": round(e_p, 4)}
    return out


def run_fusion(cue_mode, label, variants=None, pair_list=None):
    variants = VARIANTS if variants is None else variants
    pair_list = ([("adaln", "concat"), ("adaln", "token"), ("token", "concat"), ("adaln+pred", "adaln"),
                  ("concat+pred", "concat"), ("token+pred", "token")] if pair_list is None else pair_list)
    world = World()
    t0 = time.time()
    per_seed = []
    for seed in SEEDS:
        rng = np.random.default_rng(100 + seed)
        h, k, cue = sample_tasks(N_DEMO, K_TRAIN, rng, cue_mode, ood=False)
        demo = rollout(world, None, h, k, cue, rng, act_noise=0.2, record=True)
        data = demo["data"]
        rng_e = np.random.default_rng(10_000 + seed)
        ev = {"ID": sample_tasks(N_EVAL, K_TRAIN, rng_e, cue_mode, ood=False),
              "OOD": sample_tasks(N_EVAL, K_OOD, rng_e, cue_mode, ood=True)}
        hp, kp, cp = sample_tasks(N_PROBE // T_EP, K_TRAIN, rng_e, cue_mode, ood=False)
        probe = rollout(world, None, hp, kp, cp, rng_e, act_noise=0.2, record=True)["data"]
        expert_res = {name: float(rollout(world, None, *ev[name], np.random.default_rng(7 + seed))["success"].mean())
                      for name in ev}
        row = {"seed": seed, "demo_success": float(demo["success"].mean()), "expert_eval": expert_res, "models": {}}
        for name, cls, aux in variants:
            model = cls(2 if aux else 1)
            loss = train(model, data, aux, seed)
            model.eval()
            res = {"train_loss": round(loss, 5), "params": sum(p.numel() for p in model.parameters())}
            for split in ev:
                rr = rollout(world, policy_fn_of(model), *ev[split], np.random.default_rng(20_000 + seed))
                res[split] = {"success": float(rr["success"].mean()),
                              "final_abs_err_N": float(np.mean(np.abs(rr["final"] - F_STAR))),
                              "peak_N": float(np.mean(rr["peak"])),
                              "over_limit": float(np.mean(rr["peak"] > F_MAX))}
            res["reliance_force"], res["reliance_vision"], res["reliance_cue"] = reliance(
                model, probe, np.random.default_rng(seed), world)
            row["models"][name] = res
        per_seed.append(row)
        print(f"[{label}] seed {seed} done {time.time() - t0:.1f}s", flush=True)
    summary = {}
    for name, _, _ in variants:
        s = {}
        for split in ("ID", "OOD"):
            xs = [r["models"][name][split]["success"] for r in per_seed]
            s[split + "_success_mean"] = round(float(np.mean(xs)), 4)
            s[split + "_success_sd"] = round(float(np.std(xs, ddof=1)), 4) if len(xs) > 1 else None
            s[split + "_final_err_N"] = round(float(np.mean([r["models"][name][split]["final_abs_err_N"] for r in per_seed])), 3)
            s[split + "_over_limit"] = round(float(np.mean([r["models"][name][split]["over_limit"] for r in per_seed])), 4)
        s["reliance_force"] = round(float(np.mean([r["models"][name]["reliance_force"] for r in per_seed])), 3)
        s["reliance_vision"] = round(float(np.mean([r["models"][name]["reliance_vision"] for r in per_seed])), 3)
        s["reliance_cue"] = round(float(np.mean([r["models"][name]["reliance_cue"] for r in per_seed])), 3)
        s["params"] = per_seed[0]["models"][name]["params"]
        summary[name] = s
    pairs = {}
    for a_name, b_name in pair_list:
        pairs.update(paired_diffs(per_seed, per_seed, a_name, b_name))
    return {"summary": summary, "paired": pairs, "per_seed": per_seed, "elapsed_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ T3: 청크 실행과 힘을 다시 보는 간격
def run_chunk():
    t0 = time.time()
    rng = np.random.default_rng(0)
    n_mc = 20000
    out = {"assumption": ("재계획 때만 힘을 본다. 접촉 전이면 Ta걸음 내내 속도 v로 내려가고, 접촉한 걸음부터 청크 끝까지 "
                          "침투가 걸음마다 v씩 커진다. 접촉 시점은 청크 안에서 균등. 최대 힘 = k x v x (청크 끝까지 남은 걸음). "
                          "추론 지연 동안 로봇은 멈춰 있다고 둔다(공식 코드는 wait=False로 목표 자세를 보낸 뒤 추론)."),
           "grid": []}
    for Ta in (1, 2, 4, 8, 16, 32):
        for v in (0.1, 0.25, 0.5, 1.0):
            for k in (2.0, 4.0, 6.0, 9.0):
                j = rng.integers(0, Ta, n_mc)            # 청크 안에서 접촉이 시작된 걸음 (0..Ta-1)
                remain = Ta - j                          # 그 걸음부터 청크 끝까지 열린 루프로 내려가는 걸음
                f_end = k * v * remain                   # 다음 재계획 때 보이는 힘(목표 힘 조절 전)
                out["grid"].append({"Ta": Ta, "v_mm_per_step": v, "k_N_per_mm": k,
                                    "mean_force_at_first_reread_N": round(float(f_end.mean()), 2),
                                    "p95_N": round(float(np.percentile(f_end, 95)), 2),
                                    "max_N": round(float(f_end.max()), 2),
                                    "p_exceed_45N": round(float((f_end > F_MAX).mean()), 4),
                                    "p_exceed_target_20N": round(float((f_end > F_STAR).mean()), 4)})
    out["code_setting"] = {"Ta": 32, "control_Hz": 30, "blind_window_s": round(32 / 30, 4), "latency_s": 0.0833,
                           "approach_time_for_55mm_s": {str(v): round(55 / v / 30, 1) for v in (0.1, 0.25, 0.5, 1.0)}}
    out["elapsed_s"] = round(time.time() - t0, 2)
    out["seed"] = 0
    out["n_mc"] = n_mc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["nocue", "cue", "cue_size", "chunk"], required=True)
    ap.add_argument("--quick", action="store_true", help="시드 1개, 학습 300걸음으로 시간만 잰다(결과 파일에 쓰지 않음)")
    args = ap.parse_args()
    global SEEDS, TRAIN_STEPS, SIG_F, SPIKE_P, SPIKE_A, CUE_SD
    if args.quick:
        SEEDS, TRAIN_STEPS = [0], 300
    if args.part in ("cue", "cue_size"):
        SIG_F, SPIKE_P, SPIKE_A, CUE_SD = 1.5, 0.05, 8.0, 0.05
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    t0 = time.time()
    if args.part == "nocue":
        part = run_fusion("none", "T1")
        key = "T1_nocue"
    elif args.part == "cue":
        part = run_fusion("cue", "T2")
        key = "T2_cue_shortcut"
    elif args.part == "cue_size":
        if "T2_cue_shortcut" not in res:
            raise SystemExit("--part cue 를 먼저 돌릴 것 (같은 시드의 T2 결과와 짝지어 비교함)")
        part = run_fusion("cue", "T2b", variants=VARIANTS_SIZE, pair_list=[("token_d64", "concat_wide")])
        t2 = res["T2_cue_shortcut"]["per_seed"]
        for a_name, src_a, b_name, src_b in [("adaln", t2, "concat_wide", part["per_seed"]),
                                             ("adaln", t2, "token_d64", part["per_seed"]),
                                             ("adaln_d32", part["per_seed"], "concat", t2),
                                             ("adaln_d32", part["per_seed"], "token", t2)]:
            part["paired"].update(paired_diffs(src_a, src_b, a_name, b_name))
        key = "T2b_size_control"
    else:
        part = run_chunk()
        key = "T3_chunk_blind_window"
    part["config"] = {"seeds": SEEDS, "train_steps": TRAIN_STEPS, "batch": BATCH, "lr": LR, "n_demo_episodes": N_DEMO,
                      "episode_steps": T_EP, "n_eval_episodes_per_split": N_EVAL, "force_history": HIST,
                      "vision_dim": D_VIS, "vision_tokens": N_TOK, "target_N": F_STAR, "success_tol_N": F_TOL,
                      "max_force_N": F_MAX, "k_train": K_TRAIN, "k_ood": K_OOD, "sensor_noise_N": SIG_F,
                      "spike_prob": SPIKE_P, "spike_N": SPIKE_A, "cue_sd_train": CUE_SD, "world_seed": WORLD_SEED,
                      "torch": torch.__version__, "threads": torch.get_num_threads()}
    part["wall_s"] = round(time.time() - t0, 1)
    if args.quick:
        print(json.dumps(part.get("summary", {}), indent=1)[:3000])
        print("quick wall", part["wall_s"])
        return
    res[key] = part
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), key, "wall", part["wall_s"], "s")


if __name__ == "__main__":
    main()
