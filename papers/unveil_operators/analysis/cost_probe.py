"""UNVEIL 크기의 모델을 이 맥 CPU에서 학습하면 얼마나 걸릴지 재는 탐침 (torch, CPU, 1분 안팎).

공식 코드를 import하거나 실행하지 않는다. 논문 3절·부록 A.2·표 A.2의 서술(관절 15개, 기본 채널 96, 층 10개,
부분 그래프 9개, 다중 팽창 시간 합성곱, 원형 100개)과 저장소를 읽고 확인한 층 구성(5·8층에서 채널 두 배와 시간 보폭 2,
부분 그래프마다 출력 채널의 1/8, 시간 가지 6개)으로 우리가 다시 짠 같은 크기의 망이다. 세부 연산은 공식 구현과 다를 수 있다.

K1  파라미터 수 (재식별 393명 머리, 성별 2명 머리)
K2  CPU 학습 한 걸음(앞·뒤 전파) 시간 → 한 에폭(124,043 클립, 배치 32) 시간 추정
K3  메모리에 올리는 학습 데이터 크기 추정 (공개 코드는 모든 클립을 3×35×T float32로 미리 올림)

실행: python3 analysis/cost_probe.py  (torch 필요)  → analysis/cost_probe_results.json
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "cost_probe_results.json"
torch.set_num_threads(4)          # 같은 맥의 다른 작업을 위해 스레드 4개로 제한
torch.manual_seed(0)

J, D, S = 15, 3, 3                # 관절, 관절당 자유도(0 채움), 흐름(위치·속도·가속도)
GROUPS = {"T": [0, 1, 2], "LL": [3, 4, 5], "RL": [6, 7, 8], "LA": [9, 10, 11], "RA": [12, 13, 14]}
CHAIN = {"T": [(0, 1), (1, 2)], "LL": [(3, 4), (4, 5)], "RL": [(6, 7), (7, 8)], "LA": [(9, 10), (10, 11)], "RA": [(12, 13), (13, 14)]}
HUB = {"LL": (1, 3), "RL": (1, 6), "LA": (2, 9), "RA": (2, 12)}


def subgraphs():
    mats, masks = [], []

    def add(members, edges):
        A = torch.zeros(J, J)
        for m in members:
            A[m, m] = 1
        for a, b in edges:
            A[a, b] = A[b, a] = 1
        d = A.sum(1)
        dinv = torch.where(d > 0, d.pow(-0.5), torch.zeros_like(d))
        mats.append(dinv[:, None] * A * dinv[None, :])
        m = torch.zeros(J)
        m[members] = 1
        masks.append(m[:, None] * m[None, :])
    for g in GROUPS:
        add(GROUPS[g], CHAIN[g])
    for g in ("LA", "RA", "LL", "RL"):
        add(GROUPS[g] + GROUPS["T"], CHAIN[g] + CHAIN["T"] + [HUB[g]])
    return torch.stack(mats), torch.stack(masks)


class SubgraphConv(nn.Module):
    def __init__(self, cin, cout, A, M):
        super().__init__()
        self.K, self.mid = A.shape[0], cout // 8
        self.register_buffer("A", A)
        self.register_buffer("M", M)
        km = self.K * self.mid
        self.feat = nn.Sequential(nn.Conv2d(cin, km, 1), nn.BatchNorm2d(km), nn.ReLU())
        self.q, self.k = nn.Conv2d(cin, km, 1), nn.Conv2d(cin, km, 1)
        self.alpha, self.beta = nn.Parameter(torch.zeros(self.K)), nn.Parameter(torch.zeros(self.K))
        self.out = nn.Conv2d(km, cout, 1)
        self.skip = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):                       # x: (N, C, T, V)
        n, _, t, v = x.shape
        h = self.feat(x).view(n, self.K, self.mid, t, v)
        q = self.q(x).view(n, self.K, self.mid, t, v).mean(3)
        k = self.k(x).view(n, self.K, self.mid, t, v).mean(3)
        cor = torch.softmax(torch.einsum("nkcv,nkcw->nkvw", q, k).masked_fill(self.M[None] == 0, -1e9), dim=-2) * self.M[None]
        con = torch.tanh(q.unsqueeze(-1) - k.unsqueeze(-2)) * self.M[None, :, None]
        learned = self.alpha.view(1, -1, 1, 1, 1) * cor.unsqueeze(2) + self.beta.view(1, -1, 1, 1, 1) * con
        y = torch.einsum("nkctv,nkcvw->nkctw", h, self.A[None, :, None] + learned).reshape(n, -1, t, v)
        return torch.relu(self.bn(self.out(y)) + self.skip(x)), learned.reshape(n, -1, v, v)


class MultiDilationTCN(nn.Module):
    def __init__(self, c, stride):
        super().__init__()
        b = c // 6
        br = [nn.Sequential(nn.Conv2d(c, b, 1), nn.BatchNorm2d(b), nn.ReLU(),
                            nn.Conv2d(b, b, (3, 1), (stride, 1), (d, 0), (d, 1)), nn.BatchNorm2d(b)) for d in (1, 2, 3, 4)]
        br.append(nn.Sequential(nn.Conv2d(c, b, 1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d((3, 1), (stride, 1), (1, 0)), nn.BatchNorm2d(b)))
        br.append(nn.Sequential(nn.Conv2d(c, b, 1, (stride, 1)), nn.BatchNorm2d(b)))
        self.br = nn.ModuleList(br)
        self.fuse = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 1), nn.BatchNorm2d(c))

    def forward(self, x):
        return self.fuse(torch.cat([b(x) for b in self.br], 1))


class Block(nn.Module):
    def __init__(self, cin, cout, stride, A, M):
        super().__init__()
        self.g = SubgraphConv(cin, cout, A, M)
        self.t = MultiDilationTCN(cout, stride)
        self.res = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x):
        y, topo = self.g(x)
        return torch.relu(self.t(y) + self.res(x)), topo


class UnveilLike(nn.Module):
    def __init__(self, n_out, base=96, layers=10, n_proto=100, emb=256):
        super().__init__()
        A, M = subgraphs()
        self.data_bn = nn.BatchNorm1d(S * J * D)
        self.enc_w = nn.Parameter(torch.randn(S, J, D, base) * 0.3)
        self.enc_b = nn.Parameter(torch.zeros(J, base))
        self.enc_bn = nn.BatchNorm2d(base)
        blocks, c, inflate = [], base, 0
        for i in range(2, layers + 1):
            if i in (5, 8):
                inflate += 1
            co = base * 2 ** inflate
            blocks.append(Block(c, co, 2 if i in (5, 8) else 1, A, M))
            c = co
        self.blocks = nn.ModuleList(blocks)
        topo_c = 9 * (c // 8)
        self.bank_q, self.bank_m = nn.Linear(topo_c, n_proto, bias=False), nn.Linear(n_proto, topo_c, bias=False)
        self.bank_post = nn.Sequential(nn.Conv2d(topo_c, topo_c, 1), nn.BatchNorm2d(topo_c), nn.ReLU())
        self.head = nn.Linear(c, n_out)
        self.z = nn.Sequential(nn.Linear(c, emb), nn.LayerNorm(emb))
        self.drop = nn.Dropout(0.5)

    def forward(self, x):                       # x: (N, S, J, D, T)
        n, s, j, d, t = x.shape
        x = self.data_bn(x.reshape(n, s * j * d, t)).reshape(n, s, j, d, t)
        h = torch.relu(self.enc_bn(torch.einsum("nsjdt,sjdc->nctj", x, self.enc_w) + self.enc_b.t()[None, :, None, :]))
        topo = None
        for b in self.blocks:
            h, topo = b(h)
        feat = self.drop(h.mean((2, 3)))
        g = topo.reshape(n, topo.shape[1], -1).transpose(1, 2)
        sig = self.bank_post(self.bank_m(torch.softmax(self.bank_q(g), -1)).transpose(1, 2).reshape(topo.shape)).mean(1)
        return self.head(feat), nn.functional.normalize(self.z(feat), dim=-1), sig


def main():
    res = {"threads": torch.get_num_threads(), "torch": torch.__version__}
    m_reid, m_gender = UnveilLike(393), UnveilLike(2)
    res["K1_params"] = {"reid_head_393": sum(p.numel() for p in m_reid.parameters()),
                        "gender_head_2": sum(p.numel() for p in m_gender.parameters())}
    model, opt = m_reid, torch.optim.AdamW(m_reid.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    B, T = 8, 256
    x = torch.randn(B, S, J, D, T)
    y = torch.randint(0, 393, (B,))
    times = []
    for it in range(4):
        t0 = time.perf_counter()
        logits, z, sig = model(x)
        loss = lossf(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t0)
    step_b8 = sum(times[1:]) / len(times[1:])          # 첫 걸음(준비)은 뺀다
    clips_per_epoch = 111_857 + round(0.8 * 15_233)      # 공개 코드의 학습 목록 + 검증 목록 80%
    step_b32 = step_b8 * 32 / B                          # 배치에 비례한다고 가정
    iters = clips_per_epoch // 32
    res["K2_cpu_timing"] = {"batch": B, "T": T, "step_seconds_b8": round(step_b8, 3), "all_steps_s": [round(t, 3) for t in times],
                            "assumed_linear_in_batch_step_b32_s": round(step_b32, 3), "clips_per_epoch": clips_per_epoch,
                            "iters_per_epoch_b32": iters, "epoch_hours_cpu_est": round(step_b32 * iters / 3600, 2),
                            "paper_epoch_seconds_rtx4090": 2000,
                            "slowdown_vs_4090": round(step_b32 * iters / 2000, 1),
                            "days_for_100_epochs_cpu_est": round(step_b32 * iters * 100 / 86400, 1)}
    # K3: 공개 코드는 학습 클립을 30 fps로 줄인 뒤 (3, 35, T) float32로 모두 메모리에 올린다
    hours_total = 288.0                                  # BONES-SEED 설명에 적힌 총 길이(시간). 이 논문에는 총 길이가 없음
    frac_train = clips_per_epoch / 142_220
    frames30 = hours_total * 3600 * 30 * frac_train
    res["K3_memory"] = {"assumed_total_hours": hours_total, "train_fraction_of_clips": round(frac_train, 3),
                        "train_frames_30fps": int(frames30), "preloaded_streams_GB": round(frames30 * 3 * 35 * 4 / 1e9, 1),
                        "g1_cache_120fps_float32_GB_all_clips": round(hours_total * 3600 * 120 * 35 * 4 / 1e9, 1),
                        "g1_tar_gz_GB": 23.5}
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
