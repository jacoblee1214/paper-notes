"""우리가 만든 그래프 세 장을 report/figures/ 에 저장한다. 논문 그림 조각은 여기서 만들지 않는다.

  own_scores.png       표 4(보류 시드 500회)와 표 5(공식 시드 50회)의 과제별 점수와 성공률 구간
  own_rank_seeds.png   과제당 시드 수에 따라 세 팀의 순서를 맞히는 확률(토이 1)
  own_tuner_toy.png    튜너 토이(토이 2): 에피소드 수에 따른 최적 설정 회복 비율

입력: analysis/recompute_results.json, toy_eval_noise_results.json, toy_tuner_results.json
실행: python3 analysis/plot_figures.py   (matplotlib, CPU, 수 초)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
E = json.loads((ROOT / "analysis" / "toy_eval_noise_results.json").read_text(encoding="utf-8"))
T = json.loads((ROOT / "analysis" / "toy_tuner_results.json").read_text(encoding="utf-8"))

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]
for cand in FONT_CANDIDATES:
    if Path(cand).exists():
        font_manager.fontManager.addfont(cand)
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
matplotlib.rcParams["axes.unicode_minus"] = False
INK, MUTED, ACC, ACC2, WARN = "#1b1b1a", "#6b6a64", "#1f5fae", "#d9822b", "#a33a3a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

TASKS = ["LiftPot", "LiftTray", "StackTwo\nBlocks", "StackSingle\nBookShelf", "Cube\nHandover", "PackBox", "PickSingle\nBook", "Rotate\nValve"]
KEYS = ["LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox", "PickSingleBookFromTable", "RotateValve"]

# ---------------------------------------------- 그래프 1: 표 4 대 표 5 과제별 점수와 성공률 구간
sc4 = R["V1_score_formula"]["table4"]
sc5 = R["V1_score_formula"]["table5"]
w12 = R["V12_success_intervals"]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
ax = axes[0]
x = np.arange(8)
ax.bar(x - 0.2, [sc4[k]["reported"] for k in KEYS], 0.4, color=ACC, label="표 4 보류 시드 (500회/과제)")
ax.bar(x + 0.2, [sc5[k]["reported"] for k in KEYS], 0.4, color=ACC2, label="표 5 공식 시드 (50회/과제)")
ax.set_ylim(0.94, 1.002)
ax.set_xticks(x)
ax.set_xticklabels(TASKS, fontsize=6.5)
ax.set_ylabel("과제 점수 (RDS)")
ax.set_title("과제별 점수 (표에 적힌 값)", fontsize=9.5, color=INK)
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax = axes[1]
for i, k in enumerate(KEYS):
    lo, hi = w12[k]["wilson95"]
    p = w12[k]["heldout_k_of_500"] / 500
    ax.plot([lo, hi], [i - 0.15] * 2, color=ACC, lw=3, solid_capstyle="butt")
    ax.plot([p], [i - 0.15], "o", color=ACC, ms=4)
    lo, hi = w12[k]["official_wilson95"]
    p = w12[k]["official_k_of_50"] / 50
    ax.plot([lo, hi], [i + 0.15] * 2, color=ACC2, lw=3, solid_capstyle="butt")
    ax.plot([p], [i + 0.15], "o", color=ACC2, ms=4)
ax.set_yticks(range(8))
ax.set_yticklabels([t.replace("\n", "") for t in TASKS], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0.88, 1.003)
ax.set_xlabel("성공률과 Wilson 95% 구간")
ax.set_title("과제별 성공률 구간 (우리가 계산)", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(FIG / "own_scores.png")
plt.close(fig)

# ---------------------------------------------- 그래프 2: 시드 수와 순위 확률
sw = E["rank_probability_by_seeds_per_task"]
seeds = [int(k) for k in sw]
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
ax.plot(seeds, [sw[str(s)]["P(order 1>2>3 exactly)"] for s in seeds], "o-", color=ACC, label="세 팀의 순서를 모두 맞힐 확률")
ax.plot(seeds, [sw[str(s)]["P(1>2)"] for s in seeds], "s--", color=ACC2, label="1위가 2위보다 높게 나올 확률")
ax.plot(seeds, [sw[str(s)]["P(2>3)"] for s in seeds], "^:", color=MUTED, label="2위가 3위보다 높게 나올 확률")
ax.axvline(50, color=WARN, lw=0.8, ls=":")
ax.text(53, 0.38, "공식 시드 50", color=WARN, fontsize=7.5)
ax.axvline(1000, color=WARN, lw=0.8, ls=":")
ax.text(560, 0.38, "비공개 1000", color=WARN, fontsize=7.5)
ax.set_xscale("log")
ax.set_xticks(seeds)
ax.set_xticklabels([str(s) for s in seeds])
ax.set_ylim(0.35, 1.02)
ax.set_xlabel("과제당 시드 수 (8과제)")
ax.set_ylabel("확률 (시뮬레이션 10만–20만 회)")
ax.set_title("시드 수와 순위 판별 (실패 여부만 흔들린다는 모형, 하한)", fontsize=9.5, color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="center right")
fig.tight_layout()
fig.savefig(FIG / "own_rank_seeds.png")
plt.close(fig)

# ---------------------------------------------- 그래프 3: 튜너 토이
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
for d, col in (("0.01", MUTED), ("0.02", ACC2), ("0.05", ACC)):
    ns = [250, 1000, 4000, 16000]
    ax.plot(ns, [T["by_delta"][d][str(n)]["recovered_fraction_mean"] for n in ns], "o-", color=col,
            label=f"범위 끝에서 잃는 점수 {d}")
ax.axhline(0, color=INK, lw=0.6)
ax.axhline(1, color=MUTED, lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xticks([250, 1000, 4000, 16000])
ax.set_xticklabels(["250", "1000", "4000", "16000"])
ax.set_ylim(-1.9, 1.05)
ax.set_xlabel("튜너가 본 에피소드 수 (한 과제, 에피소드당 점수 잡음 0.1 가정)")
ax.set_ylabel("기본 설정 대비 손실 회복 비율")
ax.set_title("튜너 토이: 잡음 속에서 최적 설정을 찾으려면 몇 회가 필요한가", fontsize=9.5, color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_tuner_toy.png")
plt.close(fig)
print("wrote figures")
