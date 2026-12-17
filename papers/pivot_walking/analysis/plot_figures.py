"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_swings_vs_travel.png : 표 I, II와 본문 값의 스윙 수 대 누적 이동 거리 (스윙 = 이동 / 0.10 m 직선과 시계 기준)
own_speed_chain.png      : 모의 평가에서 하드웨어까지의 전진 속도 (논문 값을 20 s, 시간으로 나눈 것)
own_intervals.png        : 관측 횟수(0/128, 4/512, 하드웨어 5회)의 Clopper-Pearson 95% 구간
own_toy_geometry.png     : 토이: 기울임 안정성(복원 토크)과 이상적인 모서리 회전의 전진량
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 선행: recompute.py, toy_geometry.py)
한글 글꼴은 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서로 찾는다.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, ORG, GRN = "#1b1b1a", "#1f5fae", "#9a9890", "#c8641e", "#2e7d4f"

rec = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
geo = json.loads((ANA / "toy_geometry_results.json").read_text(encoding="utf-8"))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


# ---------------------------------------------------------------- 1
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=170)
xs = np.linspace(0, 6.5, 50)
ax.plot(xs, xs / 0.10, color=GREY, lw=1.3, label="스윙 = 이동 / 0.10 m (식 4, L/2)")
ax.scatter([5.88, 5.45, 4.12], [58.8, 54.5, 41.2], color=ACC, s=55, zorder=3, label="표 I: path (4, 8, 14.9 kg)")
ax.add_patch(plt.Rectangle((4.12, 41), 0.20, 2, fill=False, ec=ACC, lw=1.4))
ax.annotate("시드 3개\n4.12-4.32 m, 41-43", (4.34, 42), xytext=(3.0, 50), fontsize=8, color=ACC,
            arrowprops=dict(arrowstyle="-", color=ACC, lw=0.8))
ax.scatter([0.84, 1.51, 4.83], [10.4, 36.0, 35.9], color=ORG, s=55, marker="s", zorder=3, label="표 II: 시계 참조 (4 s, 1.1 s, 1.1 s)")
ax.hlines([10.0, 36.36], 0, 6.5, color=ORG, lw=0.8, ls=":")
ax.text(6.45, 10.8, "시계 4 s: 10", fontsize=7.5, color=ORG, ha="right")
ax.text(6.45, 37.2, "시계 1.1 s: 36.4", fontsize=7.5, color=ORG, ha="right")
ax.add_patch(plt.Rectangle((0.76, 10), 0.05, 3, fill=False, ec=GRN, lw=1.4))
ax.scatter([4.67, 4.44], [28.6, 26], color=GRN, s=55, marker="^", zorder=3,
           label="pi_clock, pi_hw 시뮬 (시계 1.4 s: 28.6, 본문 약 26 스윙)")
ax.annotate("24 kg 적응\n0.76-0.81 m, 10-13", (0.8, 11.5), xytext=(1.4, 3), fontsize=8, color=GRN,
            arrowprops=dict(arrowstyle="-", color=GRN, lw=0.8))
ax.set_xlabel("누적 전진 이동 거리 20 s [m] (표·본문 값)")
ax.set_ylabel("스윙 수 / 에피소드")
ax.set_xlim(0, 6.5)
ax.set_ylim(0, 66)
style(ax)
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
ax.set_title("공간 참조 경로의 스윙 수는 이동 거리로 결정됩니다", fontsize=10.5, loc="left")
fig.tight_layout()
fig.savefig(FIG / "own_swings_vs_travel.png")
plt.close(fig)

# ---------------------------------------------------------------- 2
labels = [d["what"] for d in rec["V5_speed_chain"]]
vals = [d["m_per_s"] for d in rec["V5_speed_chain"]]
short = ["표 I path 14.9 kg\n(학습 시뮬, 20 s)", "pi_post\n(학습 시뮬)", "pi_clock\n(학습 시뮬)", "pi_hw\n(학습 시뮬)",
         "pi_path\n(MuJoCo C++ 스택, 55 s)", "pi_clock\n(C++ 스택, 73.8 s)", "하드웨어 표식 속도\n(표 III)", "하드웨어 줄자/관측 시간\n(1.93 m / 16.2 s)"]
cols = [ACC] * 4 + [ORG] * 2 + [GRN] * 2
fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=170)
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=cols, height=0.62)
for yi, v in zip(y, vals):
    ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels(short, fontsize=7.8)
ax.set_xlabel("전진 속도 [m/s] (논문 값을 시간으로 나눔)")
ax.set_xlim(0, 0.28)
style(ax)
ax.set_title("같은 정책 계열의 전진 속도가 환경마다 달라집니다", fontsize=10.5, loc="left")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.text(0.98, 0.012, "학습 시뮬은 '누적 양의 이동', 하드웨어는 줄자·표식 추정이라 정의가 다릅니다.", fontsize=7.2, ha="right", color=GREY)
fig.savefig(FIG / "own_speed_chain.png")
plt.close(fig)

# ---------------------------------------------------------------- 3
keys = [
    ("path 14.9 kg 종료 0/128", "path 14.9kg 종료 0/128"),
    ("표 I 4, 8 kg 종료 0/256", "표 I 4,8kg 종료 0/256"),
    ("pi_hw 시뮬 상자 낙하 4/512", "pi_hw 시뮬 상자 낙하 4/512"),
    ("하드웨어 교대 보행 5/5", "하드웨어 교대 보행 재현 5/5"),
    ("하드웨어 상자 전도 2/5", "하드웨어 상자 전도 2/5"),
    ("하드웨어 지속 운반 0/5", "하드웨어 지속 운반(5회 중 0회)"),
]
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=170)
for i, (lab, k) in enumerate(keys[::-1]):
    d = rec["V3_intervals"][k]
    lo, hi = d["clopper_pearson95"]
    p = d["k"] / d["n"]
    ax.plot([lo * 100, hi * 100], [i, i], color=ACC, lw=2.4)
    ax.plot([p * 100], [i], "o", color=INK, ms=5)
ax.set_yticks(range(len(keys)))
ax.set_yticklabels([k[0] for k in keys[::-1]], fontsize=8.5)
ax.set_xlabel("비율 [%] (점 = 관측, 선 = Clopper-Pearson 95%)")
ax.set_xlim(-3, 105)
style(ax)
ax.set_title("관측이 적은 곳은 구간이 넓습니다", fontsize=10.5, loc="left")
fig.tight_layout()
fig.savefig(FIG / "own_intervals.png")
plt.close(fig)

# ---------------------------------------------------------------- 4
W, H = 0.475, 0.82
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9), dpi=170)
ax = axs[0]
th = np.linspace(0, 40, 200)
t = np.radians(th)
tor = (W / 2 * np.cos(t) - H / 2 * np.sin(t)) / (W / 2)
ax.plot(th, tor, color=ACC, lw=2)
ax.axhline(0, color=GREY, lw=0.8)
ax.axvspan(12, 30, color=ACC, alpha=0.10, label="기울임 보상 창 12-30도 (식 3)")
ax.axvline(35, color=ORG, ls="--", lw=1.2, label="종료 35도")
ax.axvline(geo["T1_tip_angle_deg"], color=GRN, ls=":", lw=1.4, label=f"atan(w/h) = {geo['T1_tip_angle_deg']:.1f}도")
ax.set_xlabel("기울임 각 [도]")
ax.set_ylabel("복원 토크 (평평할 때로 정규화)")
ax.legend(fontsize=7.5, frameon=False)
style(ax)
ax.set_title("T1: 균일 상자의 중력 복원 토크", fontsize=10, loc="left")
ax = axs[1]
d = np.linspace(0, 40, 200)
for thd, c in ((12, ACC), (20, ORG), (28, GRN)):
    ax.plot(d, W * math.cos(math.radians(thd)) * np.sin(np.radians(d)), color=c, label=f"기울임 {thd}도")
ax.axhline(0.05, color=GREY, ls=":", lw=1)
ax.axhline(0.10, color=GREY, ls="--", lw=1)
ax.text(0.5, 0.055, "0.05 m (L/4)", fontsize=7.5, color=GREY)
ax.text(0.5, 0.105, "0.10 m (L/2)", fontsize=7.5, color=GREY)
ax.axvline(18, color=INK, lw=0.8)
ax.text(18.4, 0.01, "A = 18도", fontsize=7.5)
ax.set_xlabel("지지 모서리 둘레 회전각 [도]")
ax.set_ylabel("반대편 모서리의 이상 전진 [m]")
ax.legend(fontsize=7.5, frameon=False, loc="upper left")
style(ax)
ax.set_title("T2: 이상 모서리 회전의 전진량 (미끄럼 없음)", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(FIG / "own_toy_geometry.png")
plt.close(fig)
print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
