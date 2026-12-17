"""분석 그래프 세 장 (우리가 그림). 입력은 논문 표 1–3·5 수치(recompute.py와 같은 값)와 recompute_results.json.

실행: python3 analysis/plot_figures.py
  -> report/figures/own_reduction.png, own_ablation.png, own_detectability.png
한글 폰트: macOS Apple SD Gothic Neo, 없으면 Linux Noto CJK 순서로 찾는다.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for cand in ["/System/Library/Fonts/AppleSDGothicNeo.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(cand).exists():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

BLUE, ORANGE, GREY, RED = "#1f5fae", "#c0522a", "#9a9a94", "#b3261e"

# ------------------------------------------------------------ 그림 1: CARI4D 대비 감소율 (표 1, 2)
ARCTIC = {"사람 CD": (6.74, 4.72), "물체 CD": (14.55, 6.40), "사람 가속도": (0.336, 0.074),
          "물체 가속도": (0.748, 0.104), "침투": (15.77, 3.80), "부유": (2.90, 1.43), "MJ2O": (22.69, 10.13)}
BEHAVE = {"사람 CD": (5.37, 4.74), "물체 CD": (10.51, 9.57), "사람 가속도": (1.385, 0.585),
          "물체 가속도": (1.024, 0.471), "침투": (28.80, 18.38), "부유": (2.09, 3.07), "MJ2O": (53.15, 49.86)}
labels = list(ARCTIC)
a_red = [100 * (b - o) / b for b, o in ARCTIC.values()]
b_red = [100 * (b - o) / b for b, o in BEHAVE.values()]
fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=160)
x = range(len(labels))
w = 0.38
ax.bar([i - w / 2 for i in x], a_red, w, color=BLUE, label="ARCTIC (254개 비디오, 표 1)")
ax.bar([i + w / 2 for i in x], b_red, w, color=ORANGE, label="BEHAVE (62개 비디오, 표 2)")
for i, (u, v) in enumerate(zip(a_red, b_red)):
    ax.text(i - w / 2, u + (2 if u >= 0 else -7), f"{u:.0f}", ha="center", fontsize=7.5)
    ax.text(i + w / 2, v + (2 if v >= 0 else -7), f"{v:.0f}", ha="center", fontsize=7.5)
ax.axhline(0, color="#444", lw=0.8)
ax.set_xticks(list(x))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("CARI4D 대비 감소율 (%)  (음수는 증가)")
ax.set_ylim(-60, 100)
ax.set_title("같은 방법, 두 데이터셋: ARCTIC에서는 큰 폭, BEHAVE에서는 작은 폭", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.text(0.01, 0.02, "접촉 F1: ARCTIC 0.866 → 0.921, BEHAVE 0.948 → 0.942 (논문 표 1·2 값)",
        transform=ax.transAxes, fontsize=7.5, color="#444")
fig.tight_layout()
fig.savefig(FIG / "own_reduction.png")
plt.close(fig)

# ------------------------------------------------------------ 그림 2: 절제 경로 (표 3, 표 5)
t5_labels = ["a\nFoundationPose", "b\n미세조정\n(역사 없음)", "c\nFoundationPose++\n(Kalman)", "d\nc + 미세조정\n(역사 없음)",
             "e\n역사 조건\n(안전장치 끔)", "f\n전체 추적기"]
t5_obj = [18.52, 14.92, 11.70, 12.99, 8.96, 6.77]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=160, gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
cols = [GREY, GREY, GREY, GREY, BLUE, BLUE]
ax.bar(range(6), t5_obj, color=cols)
for i, v in enumerate(t5_obj):
    ax.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(6))
ax.set_xticklabels(t5_labels, fontsize=6.8)
ax.set_ylabel("물체 Chamfer 거리 (cm)")
ax.set_title("추적기 절제 (표 5): 역사 가지 -4.03, 안전장치 -2.19", fontsize=9.5)
ax.set_ylim(0, 21)

ax = axes[1]
rows = ["c\n비정련", "g\nReachNet", "h\n+TouchNet\n(Lsurf 없음)", "i\n전체"]
pen = [6.76, 8.25, 5.79, 3.80]
flt = [7.08, 1.60, 1.60, 1.43]
xs = range(4)
ax.bar([i - 0.2 for i in xs], pen, 0.4, color=RED, label="침투 (mm)")
ax.bar([i + 0.2 for i in xs], flt, 0.4, color=BLUE, label="부유 (mm)")
for i, (p, f) in enumerate(zip(pen, flt)):
    ax.text(i - 0.2, p + 0.15, f"{p:.2f}", ha="center", fontsize=7.5)
    ax.text(i + 0.2, f + 0.15, f"{f:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(list(xs))
ax.set_xticklabels(rows, fontsize=7.5)
ax.set_ylim(0, 10)
ax.set_title("사람 정련 단계별 침투·부유 (표 3 행 c, g, h, i)", fontsize=9.5)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_ablation.png")
plt.close(fig)

# ------------------------------------------------------------ 그림 3: 검출 가능 한계
ns = list(range(6, 270))
fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=160)
ax.plot(ns, [math.sqrt(n) / stats.t.ppf(0.975, n - 1) for n in ns], color=BLUE, lw=1.8)
marks = [(11, "물체 11종"), (62, "BEHAVE 62개"), (127, "ARCTIC 구간 127개"), (254, "ARCTIC 비디오 254개")]
for n, name in marks:
    y = math.sqrt(n) / stats.t.ppf(0.975, n - 1)
    ax.scatter([n], [y], color=ORANGE, zorder=3)
    ax.annotate(f"{name}\n{y:.1f}", (n, y), textcoords="offset points", xytext=(-8, -26) if n > 200 else (-6, 8), fontsize=7.5, ha="right" if n > 100 else "left")
ax.set_ylim(0, 9.6)
ax.set_xlabel("독립 단위 수 n (가정)")
ax.set_ylabel("p < 0.05가 되는 쌍별 차이 SD의 상한\n(평균 차이의 배수)")
ax.set_title("클립 단위 값이 없을 때: 평균 차이 대비 허용 SD", fontsize=10)
ax.text(0.98, 0.06, "예: ARCTIC F1 차이 0.055, n = 127이면 SD ≤ 0.31\nBEHAVE combined CD 차이 0.87 cm, n = 62이면 SD ≤ 3.4 cm",
        transform=ax.transAxes, fontsize=7.3, ha="right", color="#333")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "own_detectability.png")
plt.close(fig)
print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
