"""§IV-D의 1D U-Net 채널 (64, 127, 256) 확인과 저차원 Diffusion Policy의 CPU 학습·추론 시간 측정.

공식 코드가 아니라, Chi et al.(Diffusion Policy)이 설명한 조건부 1D U-Net 구조(Conv1d → GroupNorm → Mish 블록,
FiLM 조건, 두 번 내려가고 두 번 올라가는 구성)를 이 파일에서 직접 짠 모듈이다.

T1  표준 블록의 GroupNorm(8그룹)에서 채널 127로 모듈을 만들 수 있는지, 127을 나누는 그룹 수
T2  채널 (64, 128, 256), 관측 32차원 × 2단계, 행동 16 × 16의 정책으로 CPU 학습 한 단계(배치 256)와
    DDIM 10단계 추론 시간을 재고, 논문 설정(시연 10개, 100 Hz, 600 epoch)의 학습 시간을 추정한다
    (배치 크기, 확산 단계 임베딩 256, 관측 인코더 은닉 256은 논문에 없어 가정)

실행: python3 analysis/check_unet.py   (torch 필요, CPU, 약 10–30초)
결과: analysis/check_unet_results.json
"""
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "check_unet_results.json"
SEED, THREADS = 0, 4
BATCH, T_OBS, OBS_DIM, T_PRED, ACT_DIM = 256, 2, 32, 16, 16
T_DIFF, DDIM_STEPS, EPOCHS, HZ, N_DEMOS = 100, 10, 600, 100, 10
DEMO_SECONDS = {"FG Teleoperation": 26.24, "Contact Teleoperation": 33.47, "Teleoperation": 33.35}  # 표 I 평균 성공 시간
WARMUP, REPEAT = 3, 20


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
        e = x[:, None].float() * f[None, :]
        return torch.cat([e.sin(), e.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, cin, cout, k, n_groups):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(n_groups, cout), nn.Mish())

    def forward(self, x):
        return self.block(x)


class CondResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, k, n_groups):
        super().__init__()
        self.b1, self.b2 = Conv1dBlock(cin, cout, k, n_groups), Conv1dBlock(cout, cout, k, n_groups)
        self.cond = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))  # FiLM: 배율과 치우침
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.cout = cout

    def forward(self, x, c):
        h = self.b1(x)
        sb = self.cond(c).unsqueeze(-1)
        h = sb[:, : self.cout] * h + sb[:, self.cout:]
        return self.b2(h) + self.res(x)


class Unet1D(nn.Module):
    def __init__(self, act_dim, gcond_dim, down_dims, k=3, n_groups=8, dsed=256):
        super().__init__()
        self.step = nn.Sequential(SinusoidalPosEmb(dsed), nn.Linear(dsed, 4 * dsed), nn.Mish(), nn.Linear(4 * dsed, dsed))
        cd = dsed + gcond_dim
        dims = [act_dim] + list(down_dims)
        io = list(zip(dims[:-1], dims[1:]))
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(io):
            last = i >= len(io) - 1
            self.down.append(nn.ModuleList([CondResBlock(a, b, cd, k, n_groups), CondResBlock(b, b, cd, k, n_groups),
                                            nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        m = dims[-1]
        self.mid = nn.ModuleList([CondResBlock(m, m, cd, k, n_groups), CondResBlock(m, m, cd, k, n_groups)])
        self.up = nn.ModuleList()
        for i, (a, b) in enumerate(reversed(io[1:])):
            last = i >= len(io) - 1
            self.up.append(nn.ModuleList([CondResBlock(2 * b, a, cd, k, n_groups), CondResBlock(a, a, cd, k, n_groups),
                                          nn.ConvTranspose1d(a, a, 4, 2, 1) if not last else nn.Identity()]))
        s = down_dims[0]
        self.final = nn.Sequential(Conv1dBlock(s, s, k, n_groups), nn.Conv1d(s, act_dim, 1))

    def forward(self, x, k, gcond):
        x = x.transpose(1, 2)
        c = torch.cat([self.step(k), gcond], -1)
        h = []
        for r1, r2, ds in self.down:
            x = r2(r1(x, c), c)
            h.append(x)
            x = ds(x)
        for blk in self.mid:
            x = blk(x, c)
        for r1, r2, us in self.up:
            x = torch.cat([x, h.pop()], 1)
            x = us(r2(r1(x, c), c))
        return self.final(x).transpose(1, 2)


def obs_encoder():
    return nn.Sequential(nn.Linear(T_OBS * OBS_DIM, 256), nn.LayerNorm(256), nn.Mish(), nn.Linear(256, 256))


def cosine_alphas_cumprod(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def t1():
    out = {}
    try:
        nn.GroupNorm(8, 127)
        out["groupnorm_8_127"] = "만들어짐"
    except ValueError as e:
        out["groupnorm_8_127"] = f"ValueError: {e}"
    try:
        Unet1D(ACT_DIM, 256, (64, 127, 256), n_groups=8)
        out["unet_64_127_256_groups8"] = "만들어짐"
    except ValueError as e:
        out["unet_64_127_256_groups8"] = f"ValueError: {e}"
    m1 = Unet1D(ACT_DIM, 256, (64, 127, 256), n_groups=1)
    m8 = Unet1D(ACT_DIM, 256, (64, 128, 256), n_groups=8)
    x = torch.randn(2, T_PRED, ACT_DIM)
    k = torch.tensor([3, 50])
    c = torch.randn(2, 256)
    out["unet_64_127_256_groups1_params"] = n_params(m1)
    out["unet_64_127_256_groups1_output_shape"] = list(m1(x, k, c).shape)
    out["unet_64_128_256_groups8_params"] = n_params(m8)
    out["unet_64_128_256_groups8_output_shape"] = list(m8(x, k, c).shape)
    out["divisors_of_127"] = [d for d in range(1, 128) if 127 % d == 0]
    out["divisors_of_64_128_256_common"] = [d for d in (1, 2, 4, 8, 16, 32) if all(v % d == 0 for v in (64, 128, 256))]
    return out


def t2():
    torch.manual_seed(SEED)
    enc, net = obs_encoder(), Unet1D(ACT_DIM, 256, (64, 128, 256), n_groups=8)
    ac = cosine_alphas_cumprod(T_DIFF)
    opt = torch.optim.Adam(list(enc.parameters()) + list(net.parameters()), lr=1e-4)
    x0 = torch.randn(BATCH, T_PRED, ACT_DIM)
    obs = torch.randn(BATCH, T_OBS * OBS_DIM)
    times = []
    for i in range(WARMUP + REPEAT):
        t0 = time.perf_counter()
        k = torch.randint(0, T_DIFF, (BATCH,))
        eps = torch.randn_like(x0)
        a = ac[k].view(-1, 1, 1)
        xk = a.sqrt() * x0 + (1 - a).sqrt() * eps
        loss = nn.functional.mse_loss(net(xk, k, enc(obs)), eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i >= WARMUP:
            times.append(time.perf_counter() - t0)
    step_s = statistics.median(times)
    enc.eval()
    net.eval()
    ts = torch.linspace(T_DIFF - 1, 0, DDIM_STEPS).round().long().tolist()
    inf = []
    with torch.no_grad():
        o1 = torch.randn(1, T_OBS * OBS_DIM)
        for i in range(WARMUP + REPEAT):
            t0 = time.perf_counter()
            c = enc(o1)
            x = torch.randn(1, T_PRED, ACT_DIM)
            for j, t in enumerate(ts):
                a_t = ac[t]
                a_p = ac[ts[j + 1]] if j + 1 < len(ts) else torch.tensor(1.0)
                e = net(x, torch.tensor([t]), c)
                x0p = (x - (1 - a_t).sqrt() * e) / a_t.sqrt()
                x = a_p.sqrt() * x0p + (1 - a_p).sqrt() * e
            if i >= WARMUP:
                inf.append(time.perf_counter() - t0)
    inf_ms = 1000 * statistics.median(inf)
    est = {}
    for cond, sec in DEMO_SECONDS.items():
        samples = int(round(N_DEMOS * sec * HZ))
        steps = EPOCHS * math.ceil(samples / BATCH)
        est[cond] = {"samples": samples, "steps": steps, "hours": round(steps * step_s / 3600, 2)}
    return {"params_obs_encoder": n_params(enc), "params_unet": n_params(net), "final_loss": round(float(loss), 4),
            "train_step_s_median": round(step_s, 4), "train_step_s_min_max": [round(min(times), 4), round(max(times), 4)],
            "ddim10_inference_ms_median": round(inf_ms, 2),
            "chunk_budget_ms_if_100Hz_and_Texec8": 80.0, "training_estimate": est,
            "assumptions": "배치 256, 확산 단계 임베딩 256, 관측 인코더 은닉 256(논문에 없음). 시연 길이는 표 I 평균 성공 시간 × 100 Hz. "
                           "한 단계 시간은 측정값이고 전체 학습 시간은 그 값으로 낸 추정(데이터가 없어 실제 학습은 하지 않음)"}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    try:
        import mujoco
        mj = mujoco.__version__
    except Exception as e:  # 설치 여부만 기록
        mj = f"import 실패: {type(e).__name__}"
    res = {"seed": SEED, "threads": torch.get_num_threads(), "torch": torch.__version__, "python": platform.python_version(),
           "machine": platform.machine(), "device": "cpu", "warmup": WARMUP, "repeat": REPEAT, "mujoco_in_venv": mj,
           "T1_groupnorm": t1(), "T2_cpu_timing": t2(),
           "note": "직접 짠 모듈(공식 코드 아님). Diffusion Policy 공개 구현의 기본값은 GroupNorm 8그룹"}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
