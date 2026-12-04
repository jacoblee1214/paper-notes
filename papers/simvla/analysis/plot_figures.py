"""우리가 만든 그래프 세 장을 report/figures/ 에 저장한다. 논문 그림은 여기서 만들지 않는다.

  own_tiers.png      벤치마크별 티어(훈련 동역학, 과제 구성, 구조)의 최대 하락폭 (표 7, 11–13)
  own_seedgap.png    표 7(최고 체크포인트) 대 표 24(세 시드 평균)의 평균 열 차이와 토이의 부풀림 곡선
  own_headgap.png    작은 헤드의 학습률 한 칸이 큰 헤드와의 차이를 메우는 정도 (표 11·12·16·17)

입력: analysis/recompute_results.json, analysis/toy_selection_results.json
실행: python3 analysis/plot_figures.py   (matplotlib, 수 초)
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
RC = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
TS = json.loads((ROOT / "analysis" / "toy_selection_results.json").read_text(encoding="utf-8"))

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

# ------------------------------------------------ 그래프 1: 티어별 최대 하락폭
S = RC["V5_tiers"]["summary"]
order = [("LIBERO_main", "LIBERO"), ("WidowX_main", "WidowX"), ("CALVIN_main", "CALVIN\n(길이 점수 ×20)"), ("Google_main", "Google Robot")]
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
x = np.arange(len(order))
w = 0.26
series = [("TD_max", "훈련 동역학(셔플 끔, 정규화 끔, VLM 학습률 1.0)", ACC), ("TC_max", "과제 구성(행동 청크 길이)", ACC2), ("AR_max", "구조(헤드 크기, 주입 방식, 백본, 목적함수)", "#9aa3ad")]
for k, (key, lab, col) in enumerate(series):
    vals = [S[b][key] for b, _ in order]
    ax.bar(x + (k - 1) * w, vals, w, color=col, label=lab, edgecolor="white")
    for i, v in enumerate(vals):
        ax.text(x[i] + (k - 1) * w, v + 1.2, f"{v:.1f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([n for _, n in order], fontsize=8)
ax.set_ylabel("기본 설정 대비 최대 하락 (pp)")
ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=7.2, loc="upper right")
ax.annotate("Google Robot: 청크 길이(42.8)가\n훈련 동역학(24.0)보다 큼", xy=(3 - w * 0.0, 42.8), xytext=(1.9, 62), fontsize=7.4, color=WARN,
            arrowprops=dict(arrowstyle="->", color=WARN, lw=0.8))
ax.set_title("표 7·11–13에서 다시 계산한 티어별 최대 하락폭 (큰 헤드 기준)", fontsize=8.8, loc="left", color=INK)
fig.tight_layout()
fig.savefig(FIG / "own_tiers.png")
plt.close(fig)

# ------------------------------------------------ 그래프 2: 표 7 대 세 시드, 선택 부풀림 곡선
diffs = RC["V6"]["table7_minus_3seed_mean_avg"]
names = list(diffs.keys())
vals = [diffs[k] for k in names]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
ypos = np.arange(len(names))[::-1]
a1.barh(ypos, vals, color=ACC, height=0.65)
a1.set_yticks(ypos)
a1.set_yticklabels(names, fontsize=6.6)
a1.axvline(0, color=INK, lw=0.6)
a1.axvline(RC["V6"]["mean_diff_over_rows"], color=WARN, lw=0.9, ls="--")
a1.text(RC["V6"]["mean_diff_over_rows"] + 0.02, len(names) - 0.4, f"평균 +{RC['V6']['mean_diff_over_rows']:.2f}", fontsize=7, color=WARN)
a1.set_xlabel("표 7 평균 열과 표 24 세 시드 평균의 차이 (pp)")
a1.set_title("17행 모두 표 7이 높음", fontsize=8.2, loc="left")
rows = [r for r in TS["rows"] if r["p_true"] == 0.981]
Ks = [r["K"] for r in rows]
a2.plot(Ks, [r["mean_inflation_pp"] for r in rows], color=ACC, marker="o", ms=3.5, lw=1.4)
a2.axhline(0.5, color=WARN, lw=0.9, ls="--")
a2.text(1.5, 0.52, "관측 평균 +0.5", fontsize=7, color=WARN)
a2.set_xscale("log")
a2.set_xticks([1, 2, 5, 10, 20, 40])
a2.set_xticklabels(["1", "2", "5", "10", "20", "40"])
a2.set_xlabel("독립 평가 횟수 K (가정)")
a2.set_ylabel("최댓값 보고의 기대 부풀림 (pp)")
a2.set_title("토이: p = 98.1%, 평가당 2,000회", fontsize=8.2, loc="left")
fig.tight_layout()
fig.savefig(FIG / "own_seedgap.png")
plt.close(fig)

# ------------------------------------------------ 그래프 3: 작은 헤드 + 학습률 한 칸
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=200)
cal = RC["V5_head_gap_calvin"]
labs = ["큰 헤드\n(기본)", "작은 헤드\n(기본)", "작은 헤드\nlr 5e-5", "작은 헤드\n코사인 끔"]
v = [cal["large_default"], cal["small_default"], cal["small_lr5e-5"], cal["small_no_cosine"]]
a1.bar(range(4), v, color=[ACC, "#9aa3ad", ACC2, ACC2], width=0.6)
for i, x_ in enumerate(v):
    a1.text(i, x_ + 0.04, f"{x_:.2f}", ha="center", fontsize=7.5)
a1.set_ylim(3.0, 4.8)
a1.set_xticks(range(4))
a1.set_xticklabels(labs, fontsize=7)
a1.set_ylabel("CALVIN 평균 길이")
a1.set_title("CALVIN (표 11·17)", fontsize=8.2, loc="left")
wx = RC["V5_head_gap_widowx"]
labs2 = ["큰 헤드\n(기본)", "작은 헤드\n(기본)", "작은 헤드\nlr 5e-5"]
v2 = [wx["large_default"], wx["small_default"], wx["small_lr5e-5"]]
a2.bar(range(3), v2, color=[ACC, "#9aa3ad", ACC2], width=0.55)
for i, x_ in enumerate(v2):
    a2.text(i, x_ + 1.2, f"{x_:.1f}", ha="center", fontsize=7.5)
a2.set_ylim(60, 100)
a2.set_xticks(range(3))
a2.set_xticklabels(labs2, fontsize=7)
a2.set_ylabel("WidowX 평균 성공률 (%)")
a2.set_title("WidowX (표 12·16)", fontsize=8.2, loc="left")
fig.tight_layout()
fig.savefig(FIG / "own_headgap.png")
plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("own_*.png")))
