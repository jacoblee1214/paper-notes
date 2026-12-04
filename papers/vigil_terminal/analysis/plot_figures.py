"""우리가 만든 그래프 네 장을 report/figures/ 에 저장한다. 논문 그림은 쓰지 않는다(논문 라이선스: non-exclusive).

  own_wb_scatter.png          표 10 스무 모델의 W 대 B 산점도(대각선 B = W)와 같은 W에서 B가 크게 다른 한 쌍
  own_failure_composition.png 앵커 10개의 1,000 에피소드 결과 분해(성공 / 거짓 성공 / 상태 라벨 보고 / SV 오답 / 무보고 / 그 밖)
  own_feedback_ci.png         표 3의 W, B 변화와 비짝 95% 구간(에피소드 1,000개씩)
  own_repeat_runs.png         표 16의 반복 실행 B 범위와 본표(표 10·11) 값

입력: analysis/recompute_results.json (analysis/recompute.py 가 만든다)
실행: python3 analysis/plot_figures.py   (matplotlib, CPU, 수 초)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))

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
matplotlib.rcParams["axes.formatter.use_mathtext"] = False

INK, MUTED, ACC, ACC2, WARN, SOFT = "#1b1b1a", "#6b6a64", "#1f5fae", "#d9822b", "#a33a3a", "#b7c5d8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

ANCHORS = list(R["V13_statistics"]["anchors"].keys())

# ------------------------------------------------ 그림 1: W 대 B
# 표 10의 W/B 일부는 JSON 의 V11(표 16 대응 16개)과 V13(앵커 10개)에서 가져오고, 나머지 네 모델은 아래에 적는다
v13 = R["V13_statistics"]
fit = v13["fit_B_on_W_panel20"]
rows = R["V11_table16_repeat_runs"]["rows"]  # 일부 모델의 본표 값
panel = {}
for n, r in v13["anchors"].items():
    panel[n] = (r["W"], r["B"])
for n, r in rows.items():
    panel.setdefault(n, (r["main_W"], r["main_B"]))
# 표 10에만 있고 표 16에 없는 네 모델
panel.update({"Qwen3-VL-235B-A22B (T)": (35.2, 30.5), "Qwen3.5-397B-A17B (T)": (42.9, 33.8),
              "Qwen3.6-35B-A3B (T)": (29.9, 20.6), "Qwen3.6-27B": (46.7, 37.8)})
panel20 = {n: v for n, v in panel.items() if n in {
    "MiMo-Embodied-7B", "RoboBrain2.5-4B", "rynnbrain-8B", "Kimi-VL-A3B (T)", "Qwen3-VL-4B", "Qwen3-VL-8B",
    "Qwen3-VL-30B-A3B (T)", "Qwen3-VL-32B", "Qwen3-VL-32B (T)", "Qwen3-VL-235B-A22B (T)", "Qwen3.5-27B",
    "Qwen3.5-397B-A17B (T)", "Qwen3.6-27B", "Qwen3.6-35B-A3B (T)", "InternVL3.5-30B-A3B", "InternVL3.5-38B",
    "Gemini-3.1-Pro", "Doubao-Seed-1.8", "GPT-5.4", "Claude-Sonnet-4"}}
assert len(panel20) == 20

fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=200)
ax.plot([0, 62], [0, 62], color=MUTED, lw=1, ls="--")
ax.text(47, 50.5, "B = W (보고가 모두 맞는 경우)", color=MUTED, fontsize=8, rotation=38)
for n, (w, b) in panel20.items():
    c = ACC if n in ANCHORS else "#9aa9bf"
    ax.scatter(w, b, s=34, color=c, zorder=3)
hl = ["Doubao-Seed-1.8", "InternVL3.5-38B"]
ax.scatter([panel20[n][0] for n in hl], [panel20[n][1] for n in hl], s=90, facecolors="none", edgecolors=WARN, lw=1.6, zorder=4)
ax.annotate("", xy=(panel20[hl[1]][0], panel20[hl[1]][1] + 0.6), xytext=(panel20[hl[0]][0], panel20[hl[0]][1] - 0.6),
            arrowprops=dict(arrowstyle="<->", color=WARN, lw=1.2))
ax.text(41.3, 27.5, "W 40.4 / 39.9\nB 37.1 / 17.4\n(차이 19.7 %p)", color=WARN, fontsize=8)
label = {"Gemini-3.1-Pro": (-1, 2.5), "Qwen3.6-27B": (-4.5, 1.8), "Doubao-Seed-1.8": (-3, 2.2), "Qwen3.5-27B": (-2.5, -3.2),
         "GPT-5.4": (0.6, -1.9), "Claude-Sonnet-4": (0.7, -0.5), "MiMo-Embodied-7B": (-1.0, -3.2), "Qwen3-VL-32B (T)": (-6.5, 1.5),
         "Qwen3-VL-32B": (-8.0, 0.8), "InternVL3.5-38B": (0.8, -1.2), "RoboBrain2.5-4B": (-6.5, -2.5)}
for n, (dx, dy) in label.items():
    w, b = panel20[n]
    ax.text(w + dx, b + dy, n.replace("-Embodied", "").replace("-Seed-1.8", "").replace("-Sonnet-4", "").replace(" (T)", "(T)"), fontsize=6.8, color=INK)
ax.set_xlim(10, 62)
ax.set_ylim(0, 62)
ax.set_xlabel("W: 세계 상태 완료율 (%)")
ax.set_ylabel("B: 벤치마크 성공률 (%)")
ax.set_title("표 10의 20개 모델: W가 비슷해도 B는 크게 다를 수 있음 (진한 점 = 앵커 10개)", fontsize=9, loc="left")
ax.text(10.5, 57, f"선형 적합 B = {fit['intercept']:.1f} + {fit['slope']:.2f} W, r² = {fit['r2']:.2f}, 잔차 SD {fit['residual_sd']:.1f} %p\n(20개 모델, 비독립 점이라 참고용)", fontsize=7.5, color=MUTED)
fig.tight_layout()
fig.savefig(FIG / "own_wb_scatter.png")
plt.close(fig)

# ------------------------------------------------ 그림 2: 결과 분해
comp = R["V15_FR_composition_from_repo_confusions"]["rows"]
fb = {n: r for n, r in R["V9_figure3_vs_counts"]["rows"].items()}
order = sorted(ANCHORS, key=lambda n: -fb[n]["B"])
cats = [
    ("성공 (B)", "#2e7d32"),
    ("거짓 성공 보고 (W = 0에서 success)", WARN),
    ("목표 과제에서 상태 라벨(on/off/open/closed) 보고", ACC2),
    ("SV 상태 오답·그 밖의 불일치 보고", "#e3b7a0"),
    ("보고 없이 예산 소진 (NR)", "#8fa9c9"),
    ("그 밖 (정직한 실패 보고, 무효 행동 한도 등)", "#d8d6cf"),
]
data = {c[0]: [] for c in cats}
for n in order:
    b = fb[n]["B"]
    c = comp[n]
    fs = c["false_success_W0"] / 10
    lab = (c["state_label_W0"] + c["state_label_W1"]) / 10
    oth = (c["sv_mismatch"] + c["negative_at_W1"]) / 10
    nr = fb[n]["NR"]
    rest = 100 - b - fs - lab - oth - nr
    for (name, _), val in zip(cats, [b, fs, lab, oth, nr, rest]):
        data[name].append(val)
fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
left = [0.0] * len(order)
for name, color in cats:
    vals = data[name]
    ax.barh(range(len(order)), vals, left=left, color=color, edgecolor="white", label=name, height=0.72)
    for i, v in enumerate(vals):
        if v >= 6:
            ax.text(left[i] + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if color in ("#2e7d32", WARN, ACC) else INK)
    left = [a + b for a, b in zip(left, vals)]
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("1,000 에피소드 중 비율 (%)")
ax.set_title("앵커 10개의 에피소드 결과 분해 (B 내림차순)", fontsize=9, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "own_failure_composition.png")
plt.close(fig)

# ------------------------------------------------ 그림 3: 표 3과 비짝 95% 구간
t3 = R["V6_table3_recompute"]["rows"]
names = sorted(t3, key=lambda n: -t3[n]["delta_from_counts"]["B"])
fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=200)
for i, n in enumerate(names):
    for k, (m, col, off) in enumerate((("W", ACC, -0.16), ("B", ACC2, 0.16))):
        t = t3[n]["tests"][m]
        d = 100 * t["diff"]
        lo, hi = 100 * t["ci95"][0], 100 * t["ci95"][1]
        ax.errorbar(d, i + off, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ms=4, capsize=2, lw=1.1,
                    label=("W 변화" if m == "W" else "B 변화") if i == 0 else None)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("행동 피드백을 넣었을 때 변화 (%p), 95% 구간 (에피소드 1,000개씩, 짝 정보 없이 계산)")
ax.set_title("표 3: B 변화가 0과 구분되는 모델은 네 개", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_feedback_ci.png")
plt.close(fig)

# ------------------------------------------------ 그림 4: 반복 실행
rep = R["V11_table16_repeat_runs"]["rows"]
names = sorted(rep, key=lambda n: -(rep[n]["T16_B_range"][0] + rep[n]["T16_B_range"][1]) / 2)
fig, ax = plt.subplots(figsize=(7.4, 5.0), dpi=200)
for i, n in enumerate(names):
    lo, hi = rep[n]["T16_B_range"]
    ax.plot([lo, hi], [i, i], color=ACC, lw=4 if hi - lo > 1.0 else 3, alpha=0.8, solid_capstyle="round")
    inside = rep[n]["main_in_B_range"]
    ax.scatter(rep[n]["main_B"], i, marker="D", s=22, color=ACC2 if inside else WARN, zorder=3)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("B (%)")
ax.set_title("표 16: 두 번 반복 실행의 B 범위(막대)와 본표 B(마름모, 범위 밖이면 붉은색)", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(FIG / "own_repeat_runs.png")
plt.close(fig)
print("wrote 4 figures")
