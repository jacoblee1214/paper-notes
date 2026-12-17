"""그래프 네 장을 그린다 (우리가 그린 것, 논문 그림은 쓰지 않는다).

  report/figures/own_real_ci.png   실로봇 커넥터 15종 성공률과 Wilson 95% 구간 (표 1)
  report/figures/own_sim_ci.png    시뮬 방법별 성공률(60회 풀링, Wilson 95%)과 과제별 성공 횟수 (표 4)
  report/figures/own_ablation.png  절제 4구성의 과제별 성공 횟수와 풀링 구간 (표 5)
  report/figures/own_toy_force.png 토이 T1: 소프트 한계 절단 켬/끔에서 접촉력 시계열

먼저 python3 analysis/recompute.py 와 python3 analysis/toy_soft_limit.py 를 실행해 JSON을 만들어 둘 것.
실행: python3 analysis/plot_figures.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/AppleSDGothicNeo.ttc",
             "/Library/Fonts/AppleSDGothicNeo.ttc"):
    if Path(cand).exists():
        fm.fontManager.addfont(cand)
        plt.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

R = json.loads((HERE / "recompute_results.json").read_text())
TOY = json.loads((HERE / "toy_soft_limit_results.json").read_text())

BLUE, GREY, ORANGE, RED, GREEN = "#1f5fae", "#8a8984", "#d9822b", "#b6402f", "#3b8d5a"


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, min(p, c - h)), max(p, min(1.0, c + h))


# ---------------------------------------------------------------- 1. 실로봇
conn = ["TS Phone", "Three-Pin", "Two-Pin", "IEC C13", "USB-A", "Ethernet", "USB-C", "Earphone", "Lightning",
        "4-Pin", "USB-B", "VGA", "Mini DP", "DisplayPort", "Micro USB"]
succ = [10, 10, 10, 10, 10, 9, 10, 10, 9, 9, 8, 9, 7, 8, 7]
col = [GREEN] * 5 + [BLUE] * 5 + [RED] * 5
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 1.2]})
for i, (c, s) in enumerate(zip(conn, succ)):
    lo, hi = wilson(s, 10)
    ax[0].errorbar(i, s / 10, yerr=[[s / 10 - lo], [hi - s / 10]], fmt="o", color=col[i], capsize=3)
ax[0].set_xticks(range(15))
ax[0].set_xticklabels(conn, rotation=60, ha="right", fontsize=8)
ax[0].set_ylim(0, 1.03)
ax[0].set_ylabel("성공률 (10회, Wilson 95%)")
ax[0].set_title("연결자별 (표 1)  초록=난이도 1, 파랑=2, 빨강=3", fontsize=10)
ax[0].grid(axis="y", alpha=0.3)
lv = [(50, 50, "난이도 1", GREEN), (47, 50, "난이도 2", BLUE), (39, 50, "난이도 3", RED), (136, 150, "전체", GREY)]
for i, (k, n, name, c) in enumerate(lv):
    lo, hi = wilson(k, n)
    ax[1].errorbar(i, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt="s", color=c, capsize=4)
    ax[1].text(i, 0.52, f"{k}/{n}", ha="center", fontsize=8)
ax[1].set_xticks(range(4))
ax[1].set_xticklabels([x[2] for x in lv], fontsize=8)
ax[1].set_ylim(0.5, 1.03)
ax[1].set_title("난이도별 (50회) 합계", fontsize=10)
ax[1].grid(axis="y", alpha=0.3)
fig.suptitle("Rokae 실로봇 커넥터 삽입 (논문 표 1을 다시 그림)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "own_real_ci.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 2. 시뮬
tasks = ["Place", "Stack", "Insert", "Wipe", "Write", "Pivot"]
T4 = {
    "CaP-X": [5, 3, 1, 4, 1, 0], "CaP-X + w.cam": [2, 1, 0, 6, 1, 0], "CaP-X + prompt skill": [0] * 6,
    "GenCHiP (goal only)": [9, 8, 0, 1, 2, 0], "GenCHiP + prompt skill": [5, 5, 0, 0, 0, 0],
    "pi0.5": [5, 6, 0, 3, 5, 9], "pi0.5 + force": [8, 6, 1, 4, 8, 10], "ForceVLA": [10, 8, 2, 6, 6, 9],
    "CompliantVLA": [9, 6, 0, 3, 0, 8], "Show-Harness": [9, 1, 0, 0, 0, 0],
    "Contact Harness (Astra)": [10, 10, 8, 10, 10, 10], "Contact Harness (Fable 5.1)": [10, 10, 9, 10, 10, 10],
    "Contact Harness (Fable 5.2)": [10, 10, 9, 10, 10, 10]}
names = list(T4)
colors = []
for n in names:
    if n.startswith("Contact"):
        colors.append(BLUE)
    elif n in ("pi0.5", "pi0.5 + force", "ForceVLA", "CompliantVLA"):
        colors.append(ORANGE)
    else:
        colors.append(GREY)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
for i, n in enumerate(names):
    k = sum(T4[n])
    lo, hi = wilson(k, 60)
    ax[0].errorbar(k / 60, len(names) - 1 - i, xerr=[[k / 60 - lo], [hi - k / 60]], fmt="o", color=colors[i], capsize=3)
    ax[0].text(1.02, len(names) - 1 - i, f"{k}/60", va="center", fontsize=8)
ax[0].set_yticks(range(len(names)))
ax[0].set_yticklabels(names[::-1], fontsize=8)
ax[0].set_xlim(-0.02, 1.12)
ax[0].set_xlabel("성공률 (6과제 x 10 시드 = 60회, Wilson 95%)")
ax[0].set_title("방법별 성공률 (표 4)  파랑=Contact Harness, 주황=학습 기반, 회색=에이전트 기준선", fontsize=9)
ax[0].grid(axis="x", alpha=0.3)
import numpy as np

mat = np.array([T4[n] for n in names])
im = ax[1].imshow(mat, cmap="Blues", vmin=0, vmax=10, aspect="auto")
ax[1].set_xticks(range(6))
ax[1].set_xticklabels(tasks, fontsize=8)
ax[1].set_yticks(range(len(names)))
ax[1].set_yticklabels([])
for i in range(len(names)):
    for j in range(6):
        ax[1].text(j, i, mat[i, j], ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 5 else "black")
ax[1].set_title("과제별 성공 횟수 (10회 중)", fontsize=9)
fig.suptitle("Contact-4 시뮬 비교 (논문 표 4를 다시 그림). 시드는 방법 사이에 공유되지만 시드별 결과는 공개되지 않아 비짝 구간입니다", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_sim_ci.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3. 절제
ab = {"full": [8, 10, 10, 10], "w/o force obs.": [7, 7, 9, 10], "w/o skills": [0, 0, 9, 8],
      "w/o compliance & soft limit": [0, 9, 10, 6]}
ab_tasks = ["Insert", "Wipe", "Write", "Pivot"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
width = 0.2
for i, (n, v) in enumerate(ab.items()):
    xs = [j + (i - 1.5) * width for j in range(4)]
    ax[0].bar(xs, v, width=width, label=n, color=[BLUE, ORANGE, RED, GREY][i])
ax[0].set_xticks(range(4))
ax[0].set_xticklabels(ab_tasks)
ax[0].set_ylabel("성공 횟수 (10회 중, 힘 조건 포함)")
ax[0].legend(fontsize=8, loc="lower left")
ax[0].set_title("과제별 (표 5의 부록 표 S5)", fontsize=10)
for i, (n, v) in enumerate(ab.items()):
    k = sum(v)
    lo, hi = wilson(k, 40)
    ax[1].errorbar(i, k / 40, yerr=[[k / 40 - lo], [hi - k / 40]], fmt="o", color=[BLUE, ORANGE, RED, GREY][i], capsize=4)
    ax[1].text(i, 0.02, f"{k}/40", ha="center", fontsize=8)
ax[1].set_xticks(range(4))
ax[1].set_xticklabels(["full", "w/o force", "w/o skills", "w/o comp."], fontsize=8, rotation=20)
ax[1].set_ylim(0, 1.03)
ax[1].set_title("4과제 풀링 (40회, Wilson 95%)", fontsize=10)
ax[1].grid(axis="y", alpha=0.3)
fig.suptitle("절제 실험 (논문 표 5와 부록 표 S5를 다시 그림)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "own_ablation.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 4. 토이
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
labels = {"sim_rokae_like": "K = 400 N/m, 20 Hz (논문 시뮬)", "franka_real": "K = 2000 N/m, 50 Hz (실 Franka 스크립트 기본값)",
          "sim_stiff": "K = 3000 N/m (코드의 stiff 절제값)"}
for ax_, (name, lab) in zip(axes, labels.items()):
    for mode, color, style in (("clip", BLUE, "-"), ("noclip", RED, "--")):
        s = TOY["series"][f"{name}|{mode}"]
        ax_.plot([a for a, _ in s], [b for _, b in s], style, color=color,
                 label="소프트 한계 절단 켬" if mode == "clip" else "절단 없음 (하드 한계 50 N만)")
    ax_.axhline(10, color="black", lw=0.8, ls=":")
    ax_.axhline(50, color=GREY, lw=0.8, ls=":")
    ax_.set_title(lab, fontsize=8.5)
    ax_.set_xlabel("시간 (s)")
    ax_.grid(alpha=0.3)
    ax_.set_ylim(0, 60)
axes[0].set_ylabel("표면 접촉력 (N)")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("토이 T1: 소프트 한계 Fs = 10 N (점선), 표면 속으로 12 cm 명령. 1축 모델이며 논문 실험의 재현이 아닙니다", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG / "own_toy_force.png", dpi=150)
plt.close(fig)
print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
