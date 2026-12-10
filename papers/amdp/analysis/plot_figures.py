"""우리가 그리는 그래프 세 장 (report/figures/own_*.png).

  own_runtime.png : 표 8 재계산 (AMDP와 reverse-KL의 갱신 시간과 한 반복 시간을 REPPO와 비교)
  own_squash.png  : 이산화 분산 비율과 u = 0의 행동 엔트로피, erf 소거 잔차, 엔트로피 하한의 간극
  own_toy_ram.png : 토이 T1의 최종 행동 분포 (erf, tanh 변형, 클리핑) 대 목표

입력: analysis/recompute_results.json, analysis/toy_ram_1d_results.json
실행: python3 analysis/plot_figures.py   (matplotlib)
한글 글꼴은 Linux Noto CJK, macOS Apple SD Gothic Neo 순서로 찾는다.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for cand in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == cand for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False

C = {"AMDP16": "#1f5fae", "AMDP128": "#6aa0d8", "rev16": "#c0392b", "rev128": "#7b241c", "grey": "#55544f"}

rec = json.loads((ROOT / "analysis" / "recompute_results.json").read_text())
toy = json.loads((ROOT / "analysis" / "toy_ram_1d_results.json").read_text())

# ---------------------------------------------------------------- own_runtime
envs = ["CartpoleBalance", "HopperHop", "WalkerRun", "G1JoystickRoughTerrain", "T1JoystickFlatTerrain"]
short = ["Cartpole\nBalance", "Hopper\nHop", "Walker\nRun", "G1 Rough", "T1 Flat"]
v2 = rec["V2"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
x = np.arange(len(envs))
w = 0.2
upd16 = [1 + v2["update_overhead_vs_REPPO_pct"][f"{e}_AMDP16"] / 100 for e in envs]
upd128 = [1 + v2["update_overhead_vs_REPPO_pct"][f"{e}_AMDP128"] / 100 for e in envs]
ax[0].bar(x - w, upd16, w, color=C["AMDP16"], label="AMDP 16단계")
ax[0].bar(x, upd128, w, color=C["AMDP128"], label="AMDP 128단계")
ax[0].axhline(1.0, color=C["grey"], lw=0.8)
ax[0].set_xticks(x)
ax[0].set_xticklabels(short, fontsize=8)
ax[0].set_ylim(0.9, 1.2)
ax[0].set_ylabel("갱신 시간 / REPPO 갱신 시간")
ax[0].set_title("(a) 네트워크 갱신 시간: AMDP는 REPPO의 1.05–1.12배", fontsize=9.5)
ax[0].legend(fontsize=8, frameon=False, loc="upper left")
it16 = [1 + v2["iteration_slowdown_vs_REPPO_pct"][f"{e}_AMDP16"] / 100 for e in envs]
it128 = [1 + v2["iteration_slowdown_vs_REPPO_pct"][f"{e}_AMDP128"] / 100 for e in envs]
ax[1].bar(x - w, it16, w, color=C["AMDP16"], label="AMDP 16단계")
ax[1].bar(x, it128, w, color=C["AMDP128"], label="AMDP 128단계")
rk16 = [v2["revKL_iteration_vs_AMDP_iteration_x"][f"{e}_16"] * i for e, i in zip(envs, it16)]
ax[1].bar(x + w, rk16, w, color=C["rev16"], label="reverse-KL 16단계")
ax[1].axhline(1.0, color=C["grey"], lw=0.8)
ax[1].set_yscale("log")
ax[1].set_xticks(x)
ax[1].set_xticklabels(short, fontsize=8)
ax[1].set_ylabel("한 반복 시간 / REPPO (로그)")
ax[1].set_title("(b) 롤아웃 + 갱신 한 반복: 환경이 빠를수록 차이가 큼", fontsize=9.5)
ax[1].legend(fontsize=8, frameon=False, loc="upper right")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.005, "논문 표 8의 평균값(ms)으로 다시 계산. 4회 실행 평균, 막대에 오차 막대 없음(런 간 SD는 평균의 1% 안팎).", fontsize=7, color=C["grey"])
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "own_runtime.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- own_squash
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.7))
Ns = [4, 8, 16, 32, 64, 128]
d6 = rec["V6"]["euler_left_point_u0"]
ax[0].plot(Ns, [d6[str(n)]["rho"] for n in Ns], "o-", color=C["AMDP16"], label="이산 분산 / 연속 분산")
ax[0].axhline(1.0, color=C["grey"], lw=0.8, ls="--")
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("확산 단계 수 N")
ax[0].set_ylabel("Var(X1) 비율 (u = 0)")
ax2 = ax[0].twinx()
ax2.plot(Ns, [d6[str(n)]["entropy_gap_to_log2"] for n in Ns], "s-", color=C["rev16"], label="H(a) - log 2")
ax2.set_ylabel("행동 엔트로피 - log 2 (nat/차원)", color=C["rev16"])
ax[0].set_title("(a) 왼쪽 점 Euler로 u = 0을 돌릴 때", fontsize=9.5)
h1, l1 = ax[0].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax[0].legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="center right")
xs = np.linspace(-4, 4, 400)
k = rec["V6"]["k"]
sbar2 = rec["V6"]["sbar2_closed_form"]
resid_erf = (-xs / sbar2) - (-2 * k ** 2 * xs)
resid_tanh = (-xs / sbar2) - (-2 * np.tanh(xs))
ax[1].plot(xs, resid_erf, color=C["AMDP16"], lw=2, label="erf (k 스케일)")
ax[1].plot(xs, resid_tanh, color=C["rev16"], lw=2, label="tanh")
ax[1].set_xlabel("x")
ax[1].set_ylabel("∇log Π01(x) - ∇log|det J_f(x)|")
ax[1].set_title("(b) 식 (12)의 보정 항 기울기: erf만 0", fontsize=9.5)
ax[1].legend(fontsize=8, frameon=False)
kap = [0.0, 0.5, 1.0, 2.0, 4.0]
gap = [rec["V7"][str(kk)]["gap"] for kk in kap]
ke = [rec["V7"][str(kk)]["KE"] for kk in kap]
ax[2].plot(ke, gap, "o-", color=C["AMDP16"])
for kk, a_, b_ in zip(kap, ke, gap):
    ax[2].annotate(f"κ={kk:g}", (a_, b_), textcoords="offset points", xytext=(5, -10), fontsize=7.5)
ax[2].set_xlabel("운동에너지 E∫½|u|²dτ (1차원, σ = 1)")
ax[2].set_ylabel("H(π) - L_ENT (nat)")
ax[2].set_title("(c) 엔트로피 하한의 간극: u = -κx", fontsize=9.5)
for a in (ax[0], ax2, ax[1], ax[2]):
    a.spines[["top"]].set_visible(False)
ax[1].spines[["right"]].set_visible(False)
ax[2].spines[["right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "own_squash.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- own_toy_ram
edges = np.linspace(-1, 1, 61)
mid = (edges[:-1] + edges[1:]) / 2
runs = toy["runs"]
pick = [("erf", False, 0, "erf (식 14)"), ("tanh_corr", False, 0, "tanh + 야코비안 보정 (식 12)"),
        ("tanh_nocorr", False, 0, "tanh, 보정 항 생략"), ("erf", True, 0, "erf + Q-score 클리핑")]
fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True)
for a, (kind, clip, seed, title) in zip(ax, pick):
    r = next(q for q in runs if q["kind"] == kind and q["clip"] == clip and q["seed"] == seed)
    a.bar(mid, r["hist"], width=2 / 60, color="#9db9de", label="학습된 정책")
    a.plot(mid, r["target_bins"], color="#c0392b", lw=1.8, label="목표 π*")
    a.set_title(f"{title}\nTV = {r['tv']:.2f}", fontsize=9)
    a.set_xlabel("행동 a")
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("밀도")
ax[0].legend(fontsize=7.5, frameon=False, loc="upper left")
fig.text(0.01, 0.005, "1차원 밴딧, 16단계 Euler, 100회 고정점 반복(시드 0, 한 번 실행). TV: 60구간 히스토그램의 총변동거리.", fontsize=7, color=C["grey"])
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FIG / "own_toy_ram.png", dpi=170)
plt.close(fig)
print("wrote own_runtime.png, own_squash.png, own_toy_ram.png")
