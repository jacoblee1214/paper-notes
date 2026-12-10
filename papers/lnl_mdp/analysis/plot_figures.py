"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림과 별개).

own_online_gain.png : 그림 2·3 판독 끝값 기준 LARBRID의 최고 비교 대상 대비 상대 차이 (7개 온라인 과제)
own_ogbench_best.png: 표 1, 과제별 LARBRID-I와 표 안 최고 기준선의 평균 ± (표의 ± 그대로)
own_sc_share.png    : 분리 비평가(SC) 소거 판독값, 이득 중 브리지 몫
own_toy_bridge.png  : 토이 2, 값 수준 증류와 특징 수준 매칭의 정규화 RMSE
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
"""
import json
import sys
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
sys.path.insert(0, str(ANA))
from recompute import T1, T1_COLS  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b"


def plot_online_gain():
    rec = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))["V8_figure_read"]
    order = ["Halfcheetah", "Walker", "Hopper", "Lift", "Can", "Square", "Transport"]
    vals = [rec[k]["gain_vs_best_other_end_pct"] for k in order]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    colors = [ACC if v > 0 else WARM for v in vals]
    ax.bar(order, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + (2 if v >= 0 else -6), f"{v:+.0f}%" if abs(v) >= 1 else f"{v:+.1f}%", ha="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("마지막 점, 최고 비교 대상 대비 (%)")
    ax.set_title("그림 2·3 판독: LARBRID의 상대 차이 (그림 판독 값, 눈금 오차 1–2%)", fontsize=10)
    ax.set_ylim(-12, 72)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_online_gain.png", dpi=170)
    plt.close(fig)


def plot_ogbench():
    names = T1_COLS[:10]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(names))[::-1]
    for i, j in enumerate(range(10)):
        lar = T1["LARBRID-I"][j]
        others = [(T1[m][j][0], T1[m][j][1], m) for m in T1 if m != "LARBRID-I" and T1[m][j]]
        best = max(others)
        ax.errorbar(lar[0], y[i] + 0.12, xerr=lar[1], fmt="o", color=ACC, capsize=3, label="LARBRID-I" if i == 0 else None)
        ax.errorbar(best[0], y[i] - 0.12, xerr=best[1], fmt="s", color=GREY, capsize=3, label="표 안 최고 기준선" if i == 0 else None)
        ax.text(103, y[i] - 0.12, best[2], va="center", fontsize=8, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(-5, 122)
    ax.set_xlabel("성공률 (%, 평균 ± 표의 ±)")
    ax.set_title("표 1: 과제별 LARBRID-I와 표 안 최고 기준선 (구간이 겹치는 과제가 많음)", fontsize=10)
    ax.legend(loc="upper center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.14), ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_ogbench_best.png", dpi=170)
    plt.close(fig)


def plot_sc():
    rec = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))["V9_sc_ablation_figure_read"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for ax, key, title in ((axes[0], "Halfcheetah_SC", "Halfcheetah (×10³)"), (axes[1], "Walker_SC", "Walker (×10³)")):
        r = rec[key]
        labels = ["DSRL", "LARBRID-SC", "LARBRID"]
        vals = [r["dsrl"] / 1e3, r["larbrid_sc"] / 1e3, r["larbrid"] / 1e3]
        ax.bar(labels, vals, color=[GREY, WARM, ACC])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_title(f"{title}\n브리지 몫 {r['bridge_share_of_gain_pct']:.0f}%", fontsize=9.5)
        ax.set_ylim(min(vals) * 0.8, max(vals) * 1.08)
        ax.tick_params(axis="x", labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("분리 비평가(SC) 소거: 마지막 10% 구간 평균 (그림 4(d), 9(b) 판독 값)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "own_sc_share.png", dpi=170)
    plt.close(fig)


def plot_toy():
    tb = json.loads((ANA / "toy_bridge_results.json").read_text(encoding="utf-8"))["toy2_value_vs_feature"]
    Ms = sorted(int(m) for m in tb)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for mode, color, label in (("value", ACC, "값 수준 증류 (스칼라 Q 회귀)"), ("feature", WARM, "특징 수준 매칭 (64차원 특징 회귀)")):
        mean = [tb[str(m)][mode]["mean"] for m in Ms]
        sd = [tb[str(m)][mode]["std"] for m in Ms]
        ax.errorbar(Ms, mean, yerr=sd, marker="o", color=color, capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("디코더 질의 수 M")
    ax.set_ylabel("정규화 RMSE (5 시드 평균 ± SD)")
    ax.set_title("토이 2: 잡음 없는 정답으로 맞춘 Q~(w)의 오차", fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_bridge.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_online_gain()
    plot_ogbench()
    plot_sc()
    plot_toy()
    print("wrote 4 figures to", FIG)
