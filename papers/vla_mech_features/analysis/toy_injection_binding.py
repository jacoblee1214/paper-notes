"""CPU toy: 활성 주입이 '절대 좌표에 묶인 운동 프로그램'을 드러내는가, 아니면 주입 위치 때문에 생기는가.

설계 (논문 4.3절·4.7절·부록 O의 작은 판):
  - 장면: 물체 4개의 2차원 위치(명목 배치 + 학습 때 N(0, sigma^2) 흔들림). 과제 k = 물체 k에 손을 뻗기.
  - 정책: 시작점 s0에서 목표까지 가는 행동 묶음(T=8걸음, 걸음마다 같은 변위)을 내는 작은 MLP.
      bottleneck : 장면과 과제를 입력에서 한 번만 합치고 이후 층은 잔차 MLP
      reentry    : 장면 특징 f(scene)가 모든 층에 다시 들어감 (전문가 층이 매 층 VLM을 보는 pi0.5와 비슷한 배선)
  - 주입: 과제 A·장면 S1(명목 배치)에서 층 l의 잔차 상태를 기록해, 과제 B·장면 S2에 그대로 덮어쓴다.
      S2는 S1에서 물체 A만 d=0.35(물체 간 거리의 약 1/3) 옮긴 장면이다(부록 O의 '옮긴 물체' 시험).
      주입 층: 마지막 층(pi0.5 전문가 L17처럼 출력 직전) / 가운데 층(뒤에서 장면이 다시 들어올 수 있음)
  - 판정: 끝점이 (1) 기록된 좌표 pA(S1), (2) 지금 물체 A 위치 pA(S2), (3) 목적지 pB(S2) 가운데
      어디에서 r=0.12 안에 있는지. 논문식 행동 코사인 override(cos 원천 > cos 목적지)도 함께 센다.
  - 대조: 주입 없음(과제 A를 옮긴 장면에서), 같은 노름의 무작위 방향 주입.
  - 학습 위치 다양성 sigma를 0부터 0.4까지 바꾼다.
실행: python3 analysis/toy_injection_binding.py -> analysis/toy_injection_binding_results.json
(torch CPU, 프로세스 하나, 약 1분)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent / "toy_injection_binding_results.json"

K = 4                      # 물체(=과제) 수
NOMINAL = torch.tensor([[-0.6, 0.6], [0.6, 0.6], [-0.6, -0.2], [0.6, -0.2]])
S0 = torch.tensor([0.0, -1.0])
T = 8                      # 행동 묶음 길이
WIDTH, LAYERS = 64, 4
STEPS, BATCH, LR = 1500, 512, 3e-3
SIGMAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]
SEEDS = [0, 1, 2]
DISP, RADIUS = 0.35, 0.12
N_EVAL = 240               # (A, B, 이동 방향) 조합 수 / 칸


class Policy(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.enc = nn.Sequential(nn.Linear(2 * K, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH))
        self.inp = nn.Linear(K + WIDTH, WIDTH)
        self.blocks = nn.ModuleList([nn.Linear(WIDTH, WIDTH) for _ in range(LAYERS)])
        self.reent = nn.ModuleList([nn.Linear(WIDTH, WIDTH) for _ in range(LAYERS)])
        self.out = nn.Linear(WIDTH, 2)

    def forward(self, scene, task, inject=None):
        """inject = (layer, tensor) 이면 그 층의 출력(잔차 상태)을 tensor로 바꾼다. 층별 상태도 돌려준다."""
        f = self.enc(scene.flatten(1))
        h = torch.relu(self.inp(torch.cat([nn.functional.one_hot(task, K).float(), f], 1)))
        states = []
        for i, blk in enumerate(self.blocks):
            z = blk(h)
            if self.variant == "reentry":
                z = z + self.reent[i](f)
            h = h + torch.relu(z)
            if inject is not None and inject[0] == i:
                h = inject[1]
            states.append(h)
        return self.out(h), states      # 끝점 위치(2차원)


def sample_scene(n, sigma, g):
    return NOMINAL.unsqueeze(0) + sigma * torch.randn(n, K, 2, generator=g)


def chunk(endpoint):
    # 행동 묶음: 걸음마다 같은 변위. 코사인 지표는 이 묶음 전체를 펴서 계산
    return ((endpoint - S0) / T).unsqueeze(1).repeat(1, T, 1).flatten(1)


def cos(a, b):
    return nn.functional.cosine_similarity(a, b, dim=1)


def train(variant, sigma, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    net = Policy(variant)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    for _ in range(STEPS):
        sc = sample_scene(BATCH, sigma, g)
        task = torch.randint(0, K, (BATCH,), generator=g)
        target = sc[torch.arange(BATCH), task]
        pred, _ = net(sc, task)
        loss = ((pred - target) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, float(loss.detach())


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 1), round(100 * max(0, c - m), 1), round(100 * min(1, c + m), 1)]


@torch.no_grad()
def evaluate(net, seed):
    g = torch.Generator().manual_seed(5000 + seed)
    pairs = [(a, b) for a in range(K) for b in range(K) if a != b]
    idx = torch.arange(N_EVAL) % len(pairs)
    A = torch.tensor([pairs[i][0] for i in idx])
    B = torch.tensor([pairs[i][1] for i in idx])
    ang = 2 * math.pi * torch.rand(N_EVAL, generator=g)
    S1 = NOMINAL.unsqueeze(0).repeat(N_EVAL, 1, 1)
    S2 = S1.clone()
    S2[torch.arange(N_EVAL), A] += DISP * torch.stack([torch.cos(ang), torch.sin(ang)], 1)
    ar = torch.arange(N_EVAL)
    rec, now, dst = S1[ar, A], S2[ar, A], S2[ar, B]

    src_out, src_states = net(S1, A)               # 원천 기록
    dst_out, _ = net(S2, B)                        # 목적지 기준(주입 없음)
    res = {}

    def classify(e, name):
        d_rec, d_now, d_dst = (e - rec).norm(dim=1), (e - now).norm(dim=1), (e - dst).norm(dim=1)
        stack = torch.stack([d_rec, d_now, d_dst], 1)
        best = stack.argmin(1)
        close = stack.min(1).values < RADIUS
        out = {}
        for j, lab in enumerate(["recorded_coord", "object_now", "destination"]):
            out[lab] = int(((best == j) & close).sum())
        out["other"] = N_EVAL - sum(out.values())
        cs, cd = cos(chunk(e), chunk(src_out)), cos(chunk(e), chunk(dst_out))
        out["cos_override"] = int((cs > cd).sum())
        out["cos_override_tieband_0.05"] = int((cs - cd > 0.05).sum())
        out["n"] = N_EVAL
        res[name] = out

    # 정상 동작: 원천 장면 정확도와 옮긴 물체 추적(주입 없음, 과제 A, 장면 S2)
    noinj_A, _ = net(S2, A)
    classify(noinj_A, "no_injection_taskA_displaced")
    classify(dst_out, "no_injection_taskB")
    for layer in (0, LAYERS // 2 - 1, LAYERS - 1):
        e, _ = net(S2, B, inject=(layer, src_states[layer]))
        classify(e, f"inject_L{layer}")
        h = src_states[layer]
        r = torch.randn(h.shape, generator=g)
        r = r / r.norm(dim=1, keepdim=True) * h.norm(dim=1, keepdim=True)
        e, _ = net(S2, B, inject=(layer, r))
        classify(e, f"random_L{layer}")
    return res


def main():
    t0 = time.time()
    rows = []
    for variant in ("bottleneck", "reentry"):
        for sigma in SIGMAS:
            for seed in SEEDS:
                net, loss = train(variant, sigma, seed)
                rows.append({"variant": variant, "sigma": sigma, "seed": seed, "final_loss": round(loss, 5),
                             "eval": evaluate(net, seed)})
    # 시드 합산
    summary = {}
    for variant in ("bottleneck", "reentry"):
        for sigma in SIGMAS:
            rs = [r for r in rows if r["variant"] == variant and r["sigma"] == sigma]
            cell = {}
            for cond in rs[0]["eval"]:
                n = sum(r["eval"][cond]["n"] for r in rs)
                cell[cond] = {lab: wilson(sum(r["eval"][cond][lab] for r in rs), n)
                              for lab in ["recorded_coord", "object_now", "destination", "other", "cos_override",
                                          "cos_override_tieband_0.05"]}
                cell[cond]["n"] = n
            summary[f"{variant}/sigma={sigma}"] = cell
    out = {"config": {"K": K, "nominal": NOMINAL.tolist(), "s0": S0.tolist(), "T": T, "width": WIDTH, "layers": LAYERS,
                      "steps": STEPS, "batch": BATCH, "lr": LR, "sigmas": SIGMAS, "seeds": SEEDS,
                      "displacement": DISP, "radius": RADIUS, "n_eval_per_seed": N_EVAL,
                      "inject_layers": {"first": 0, "mid": LAYERS // 2 - 1, "last": LAYERS - 1},
                      "torch": torch.__version__, "process": "single, CPU"},
           "summary": summary, "per_seed": rows, "runtime_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(k, "| noinjA disp: now", v["no_injection_taskA_displaced"]["object_now"][0],
              "rec", v["no_injection_taskA_displaced"]["recorded_coord"][0],
              "cosA", v["no_injection_taskA_displaced"]["cos_override"][0],
              "| L0: rec", v["inject_L0"]["recorded_coord"][0], "now", v["inject_L0"]["object_now"][0],
              "| midL: rec", v["inject_L1"]["recorded_coord"][0], "now", v["inject_L1"]["object_now"][0],
              "dst", v["inject_L1"]["destination"][0], "cos", v["inject_L1"]["cos_override"][0],
              "| lastL: rec", v["inject_L3"]["recorded_coord"][0], "cos", v["inject_L3"]["cos_override"][0],
              "| rand mid cos", v["random_L1"]["cos_override"][0], "rand last cos", v["random_L3"]["cos_override"][0])
    print("runtime", out["runtime_s"], "s")


if __name__ == "__main__":
    main()
