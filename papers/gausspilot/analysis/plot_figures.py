"""우리가 만든 그래프 세 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_v1_components.png : 표 1(NAVSIM v1) 열별 차이. GaussPilot - GaussianFusion, GaussPilot - RAP-DINO
own_navsafe.png       : 표 2(NavSafe-∞) GaussPilot과 열별 최고 기준선, 시드 3개 평균 ± SD
own_fig3_loss.png     : 그림 3 값(프로젝트 페이지와 같은 값)으로 다시 그린, 가장 심한 수준에서 잃은 PDMS
입력: analysis/recompute_results.json
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
"""
import json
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
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c4651b"
R = json.load(open(ANA / "recompute_results.json"))


def fig_components():
    gf = R["V2_vs_GaussianFusion"]
    rap = R["V2_vs_RAP-DINO"]
    cols = ["NC", "DAC", "TTC", "EP", "PDMS"]
    x = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    a = [gf[c] for c in cols]
    b = [rap[c] for c in cols]
    ax.bar(x - 0.19, a, 0.36, color=ACC, label="GaussPilot - GaussianFusion (같은 인코더)")
    ax.bar(x + 0.19, b, 0.36, color=ORG, label="GaussPilot - RAP-DINO (PDMS 2위)")
    for xi, v in zip(x - 0.19, a):
        ax.text(xi, v + (0.15 if v >= 0 else -0.45), f"{v:+.1f}", ha="center", fontsize=8, color=INK)
    for xi, v in zip(x + 0.19, b):
        ax.text(xi, v + (0.15 if v >= 0 else -0.45), f"{v:+.1f}", ha="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-3.2, 6.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cols)
    ax.set_ylabel("표 1 점수 차이 (점)")
    ax.set_title("NAVSIM v1: PDMS 차이는 EP(진행)에서 나오고 NC·TTC는 낮음", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_v1_components.png")
    plt.close(fig)


def fig_navsafe():
    v = R["V8_table2_welch_n3"]
    cols = ["DS", "SR", "TC", "VRUC", "TV", "TI"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    x = np.arange(len(cols))
    for i, c in enumerate(cols):
        gp = v[c]["gausspilot"]
        bn, bm, bs = v[c]["best_baseline"]
        ax.errorbar(i - 0.12, gp[0], yerr=gp[1], fmt="o", color=ACC, capsize=3, label="GaussPilot" if i == 0 else None)
        ax.errorbar(i + 0.12, bm, yerr=bs, fmt="s", color=ORG, capsize=3, label="열별 최고 기준선" if i == 0 else None)
        ax.text(i, 31, f"p={v[c]['welch_p']:.3g}", ha="center", fontsize=7.5, color=GREY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(대 {v[c]['best_baseline'][0]})" for c in cols], fontsize=7.5)
    ax.set_ylim(28, 80)
    ax.set_ylabel("점수 (시드 3개 평균 ± SD)")
    ax.set_title("NavSafe-∞ (표 2): 열별 최고 기준선과의 Welch 검정 (n=3)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_navsafe.png")
    plt.close(fig)


def fig_loss():
    d = R["V10_fig3_drop_clean_to_max"]
    names = {"localization": "위치 오차 2 m", "representation": "표현 잡음 1σ", "missed": "검출 누락 75%", "phantom": "허위 양성 3대"}
    ser = [("Full", "Gaussian 미래 + 이력 (전체)", ACC), ("FutBEV+Hist", "BEV 미래 + 이력", "#6a994e"),
           ("OnlyFutGauss", "Gaussian 미래만", GREY), ("OnlyFutBEV", "BEV 미래만", ORG)]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 3.3), dpi=200, sharey=True)
    for ax, (k, nm) in zip(axes, names.items()):
        vals = [d[k][s] for s, _, _ in ser]
        ax.bar(range(4), vals, color=[c for _, _, c in ser])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_title(nm, fontsize=8.5)
        ax.set_xticks([])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("깨끗한 입력 대비 잃은 PDMS")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in ser]
    fig.legend(handles, [n for _, n, _ in ser], ncol=4, fontsize=7.5, frameon=False, loc="lower center")
    fig.suptitle("그림 3 값으로 다시 그림: 이력을 더해도 허위 양성에서 BEV 계열은 더 많이 잃음", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(FIG / "own_fig3_loss.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_components()
    fig_navsafe()
    fig_loss()
    print("wrote 3 figures to", FIG)
