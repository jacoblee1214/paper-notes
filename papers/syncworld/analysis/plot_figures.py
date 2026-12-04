"""우리가 만든 그래프 네 장을 report/figures/ 에 저장한다. 논문 그림은 여기서 만들지 않는다.

  own_policy_ci.png       표 3·8의 성공률과 Wilson 95% 구간(과제당 50회 가정)
  own_calib_effect.png    표 1: 최고 기준선 대비 이득과 평가 시 보정 유무의 차이(상대 %)
  own_selection_toy.png   토이 1: 오라클 이득으로 과제를 고를 때 관측 이득의 부풀림
  own_identifiability_toy.png  토이 2: 이력에서 움직인 축 수에 따른 대응 추정 오차

입력: analysis/recompute_results.json, toy_selection_results.json, toy_identifiability_results.json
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
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
S = json.loads((ROOT / "analysis" / "toy_selection_results.json").read_text(encoding="utf-8"))
I = json.loads((ROOT / "analysis" / "toy_identifiability_results.json").read_text(encoding="utf-8"))

for cand in ["/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/AppleSDGothicNeo.ttc"]:
    if Path(cand).exists():
        font_manager.fontManager.addfont(cand)
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
matplotlib.rcParams["axes.unicode_minus"] = False
INK, MUTED, ACC, ACC2, WARN, GREEN = "#1b1b1a", "#6b6a64", "#1f5fae", "#d9822b", "#a33a3a", "#3f8a5a"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)


# 1. 정책 개선 성공률과 Wilson 구간
fig, ax = plt.subplots(figsize=(9.6, 4.4))
tasks = list(R["V7_policy_improvement"]["table3"].keys()) + list(R["V7_policy_improvement"]["table8"].keys())
series = [("직접 정책", "baseline", MUTED), ("세계모델(w/o 보정 또는 표 8)", "wo", ACC2),
          ("세계모델 w/ 보정", "w", ACC), ("오라클(LIBERO 시뮬레이터)", "oracle", GREEN)]
w = 0.2
for si, (lab, key, col) in enumerate(series):
    xs, ys, lo, hi = [], [], [], []
    for ti, t in enumerate(tasks):
        d3 = R["V7_policy_improvement"]["table3"].get(t)
        d8 = R["V7_policy_improvement"]["table8"].get(t)
        if d3:
            k = d3["k"][key]; ci = d3["wilson95"][key]
        else:
            kk = {"baseline": "baseline", "wo": "syncworld", "oracle": "oracle"}.get(key)
            if kk is None:
                continue
            k = d8["k"][kk]; ci = d8["wilson95"][kk]
        xs.append(ti + (si - 1.5) * w); ys.append(k / 50); lo.append(k / 50 - ci[0]); hi.append(ci[1] - k / 50)
    ax.bar(xs, ys, w * 0.92, color=col, label=lab, alpha=0.9)
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
ax.set_xticks(range(len(tasks)))
ax.set_xticklabels(tasks, rotation=0, fontsize=9)
ax.axvline(2.5, color=MUTED, lw=0.8, ls="--")
ax.text(1.0, 0.97, "표 3 (오라클 이득으로 고른 과제)", ha="center", fontsize=9, color=MUTED)
ax.text(4.0, 0.97, "표 8 (이득 없는 과제)", ha="center", fontsize=9, color=MUTED)
ax.set_ylim(0, 1.02)
ax.set_ylabel("성공률 (과제당 50회 가정, Wilson 95%)")
ax.legend(fontsize=8, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.32))
style(ax)
fig.tight_layout()
fig.savefig(FIG / "own_policy_ci.png", dpi=170)
plt.close(fig)

# 2. 표 1 이득과 보정 효과
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
doms = ["LIBERO", "ManiSkill", "Real"]
mets = ["PSNR", "SSIM", "LPIPS", "FID"]
V3 = R["V3_table1_gains"]
x = np.arange(len(mets))
for di, d in enumerate(doms):
    vals = [abs(V3["gain_vs_best_baseline(Ctrl-World)"][d][m]["wo_calib_rel_pct"]) for m in mets]
    axs[0].bar(x + (di - 1) * 0.26, vals, 0.24, label=d, color=[ACC, ACC2, GREEN][di])
    vals2 = [abs(V3["calib_effect_w_vs_wo"][d][m]["rel_pct_of_wo"]) for m in mets]
    axs[1].bar(x + (di - 1) * 0.26, vals2, 0.24, label=d, color=[ACC, ACC2, GREEN][di])
for a, t in zip(axs, ["Ctrl-World 대비 SyncWorld(w/o 보정) 개선, 상대 %", "평가 시 보정을 넣었을 때의 추가 개선, 상대 %"]):
    a.set_xticks(x)
    a.set_xticklabels(mets)
    a.set_title(t, fontsize=10, color=INK)
    style(a)
axs[0].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "own_calib_effect.png", dpi=170)
plt.close(fig)

# 3. 선택 편향 토이
fig, ax = plt.subplots(figsize=(7.2, 4.2))
g = [r["true_oracle_gain"] for r in S["rows"]]
ax.plot(g, [r["true_sw_gain"] for r in S["rows"]], "k--", lw=1, label="진짜 세계모델 이득 (가정: 오라클의 75%)")
ax.plot(g, [r["A_observed_sw_gain_in_selected"] for r in S["rows"]], "o-", color=WARN, label="선택한 과제의 관측 이득 (A: 같은 기준 실행 보고)")
ax.plot(g, [r["B_observed_sw_gain_in_selected"] for r in S["rows"]], "s-", color=ACC, label="선택한 과제의 관측 이득 (B: 기준 실행 새로)")
ax.axhline(0.113, color=MUTED, lw=0.8, ls=":")
ax.text(0.0, 0.1155, "표 3의 w/ 보정 평균 이득 +0.113 (점선)", fontsize=8, color=MUTED)
ax.set_xlabel("진짜 오라클 이득")
ax.set_ylabel("세계모델 순위의 성공률 이득")
ax.legend(fontsize=8, frameon=False, loc="lower right")
style(ax)
fig.tight_layout()
fig.savefig(FIG / "own_selection_toy.png", dpi=170)
plt.close(fig)

# 4. 식별 가능성 토이
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ks = [r["active_axes_in_history"] for r in I["rows"]]
ax.plot(ks, [r["history_only_median_rel_err"] for r in I["rows"]], "o-", color=ACC2, label="이력만 (중앙값)")
ax.plot(ks, [r["history_only_p90_rel_err"] for r in I["rows"]], "o--", color=ACC2, alpha=0.6, label="이력만 (90분위)")
ax.plot(ks, [r["with_calibration_median_rel_err"] for r in I["rows"]], "s-", color=ACC, label="이력 + 보정 (중앙값)")
ax.plot(ks, [r["with_calibration_p90_rel_err"] for r in I["rows"]], "s--", color=ACC, alpha=0.6, label="이력 + 보정 (90분위)")
ax.set_xticks(ks)
ax.set_xlabel("이력 구간에서 주로 움직인 축의 수")
ax.set_ylabel("예측 화면 움직임의 상대 오차")
ax.legend(fontsize=8, frameon=False)
style(ax)
fig.tight_layout()
fig.savefig(FIG / "own_identifiability_toy.png", dpi=170)
plt.close(fig)
print("wrote 4 figures to", FIG)
