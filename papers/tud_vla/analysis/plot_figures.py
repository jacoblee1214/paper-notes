"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_real.png     : 표 5·12 실로봇 성공률(Wilson 95% 구간, 방법당 30회 가정)과 호출 수
own_wall.png     : 표 5 벽시계를 "실패 120 s"와 "성공 에피소드 시간"으로 가른 막대 (표 5의 규약에서 역산)
own_domains.png  : 표 2 영역 평균(p70, Best, pi0)과 그림 3·6에서 읽은 pi0 값의 대조
own_null_calls.png: 토이 T1 정보 없는 신호의 호출 수 곡선과 논문 그림 3(Safety) 판독값
먼저 python3 analysis/recompute.py 와 toy_null_calls.py 를 실행해 결과 JSON을 만들어 둘 것.
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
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
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c2571a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_null_calls_results.json").read_text(encoding="utf-8"))

METHODS = ["Single-system pi0", "Fixed D=9", "Fixed D=25", "Fixed D=50", "TUD p50", "TUD p70", "TUD p90"]
LABELS = ["π0\n(단일)", "고정\nΔ=9", "고정\nΔ=25", "고정\nΔ=50", "TUD\np50", "TUD\np70", "TUD\np90"]
COLORS = [GREY] * 4 + [ORG] * 3
CALLS = [49.0, 48.5, 34.6, 25.9, 24.5, 20.8, 12.1]


def plot_real():
    v2 = REC["V2"]
    ks = [v2["k_of_30"][m] for m in METHODS]
    sr = np.array(ks) / 30
    lo = np.array([v2["wilson"][m][0] for m in METHODS])
    hi = np.array([v2["wilson"][m][1] for m in METHODS])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(METHODS))
    ax.bar(x, sr, color=COLORS, alpha=0.85)
    ax.errorbar(x, sr, yerr=[sr - lo, hi - sr], fmt="none", ecolor=INK, capsize=3, lw=1)
    for xi, k in zip(x, ks):
        ax.text(xi, 0.02, f"{k}/30", ha="center", fontsize=8, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("성공률 (방법당 30회 가정, Wilson 95%)", fontsize=8)
    ax.set_title("표 5 성공률과 구간", fontsize=9)
    ax = axes[1]
    ax.bar(x, CALLS, color=COLORS, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=7)
    ax.set_ylabel("에피소드당 생성자 호출", fontsize=8)
    ax.set_title("표 5 호출 수", fontsize=9)
    for a in axes:
        a.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_real.png", dpi=170)
    plt.close(fig)


def plot_wall():
    v3 = REC["V3"]
    walls = [79.5, 76.4, 76.1, 79.2, 53.4, 53.5, 38.5]
    srs = [13 / 30, 14 / 30, 13 / 30, 12 / 30, 23 / 30, 22 / 30, 25 / 30]
    fail = [(1 - s) * 120 for s in srs]
    succ = [w - f for w, f in zip(walls, fail)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(METHODS))
    ax.bar(x, fail, color="#b7b5ad", label="실패 에피소드 몫 (실패는 120 s로 계산)")
    ax.bar(x, succ, bottom=fail, color=ACC, alpha=0.85, label="성공 에피소드 시간 몫")
    for xi, w in zip(x, walls):
        ax.text(xi, w + 1.2, f"{w:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylabel("에피소드당 벽시계 (s), 표 5", fontsize=8)
    ax.set_ylim(0, 95)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    d = v3["decomposition_D9_to_p90"]
    ax.set_title(f"고정 Δ=9 → TUD p90: {d['total_drop_s']} s 감소 중 {d['drop_from_SR_s']} s가 성공률 몫(규약 역산)", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_wall.png", dpi=170)
    plt.close(fig)


def plot_domains():
    v4 = REC["V4"]
    doms = ["Safety", "Distractor", "Extrapolation", "LongHorizon"]
    pi0 = [v4["domain_means"][d]["pi0"] for d in doms]
    p70 = [v4["domain_means"][d]["TUD_p70"] for d in doms]
    best = [v4["domain_means"][d]["TUD_best"] for d in doms]
    figpi0 = [v4["fig_read_vs_table2"][d]["fig_pi0"] for d in doms]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(len(doms))
    w = 0.26
    ax.bar(x - w, pi0, w, color=GREY, label="π0 (표 2 평균)")
    ax.bar(x, p70, w, color=ORG, label="TUD p70 (표 2 평균)")
    ax.bar(x + w, best, w, color="#e9b48f", label="TUD Best (표 2 평균, 과제별 최고)")
    ax.scatter(x - w, figpi0, marker="D", color=INK, zorder=5, s=34, label="π0 (그림 3·6 판독값)")
    for xi, a, b in zip(x - w, pi0, figpi0):
        ax.plot([xi, xi], [a, b], color=INK, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["Safety\n(5과제)", "Distractor\n(2)", "Extrapolation\n(3)", "LongHorizon\n(1)"], fontsize=8)
    ax.set_ylim(0.5, 1.12)
    ax.set_ylabel("성공률 (VLA-Arena L0)", fontsize=8)
    ax.set_title("π0 값이 표 2 평균과 그림 판독값에서 다릅니다 (Distractor +9.0, Extrapolation -8.5 %p)", fontsize=8.5)
    ax.legend(fontsize=7.2, frameon=False, loc="upper center", ncol=2)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_domains.png", dpi=170)
    plt.close(fig)


def plot_null():
    ps = list(range(10, 100, 10))
    paper = [TOY["paper_safety_calls_fig3_read"][str(p)] for p in ps]
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.plot(ps, paper, "o-", color=ORG, lw=2, label="논문 그림 3 Safety (판독값)")
    styles = {"code/ar1": (ACC, "-"), "code/iid": (ACC, "--"), "alg1/ar1": (GREY, "-"), "alg1/iid": (GREY, "--")}
    names = {"code/ar1": "공식 코드 규칙, 매끄러운 무정보 신호", "code/iid": "공식 코드 규칙, i.i.d. 무정보 신호",
             "alg1/ar1": "논문 알고리즘 1 규칙, 매끄러운 신호", "alg1/iid": "논문 알고리즘 1 규칙, i.i.d. 신호"}
    for k, (c, ls) in styles.items():
        ax.plot(ps, [TOY["curves"][k][str(p)] for p in ps], ls, color=c, lw=1.5, label=names[k])
    ax.axhline(TOY["floor_calls"]["code_L/18"], color=GREY, lw=0.8, ls=":")
    ax.text(12, TOY["floor_calls"]["code_L/18"] + 0.8, "코드 하한 L/18", fontsize=7, color=GREY)
    ax.set_xlabel("백분위 p", fontsize=8)
    ax.set_ylabel("에피소드당 생성자 호출 (L = 125 가정)", fontsize=8)
    ax.set_title("호출 수 곡선은 정보 없는 신호로도 비슷하게 나옵니다 (토이 T1)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_null_calls.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_real()
    plot_wall()
    plot_domains()
    plot_null()
    print("wrote 4 figures to", FIG)
