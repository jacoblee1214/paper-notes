"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_real_ci.png : 표 5 실로봇 성공률과 Wilson 95% 구간 (시행 수 n = 200 가정)
own_ablation.png: 표 11(목적 혼합)과 표 12(추론 구성)의 ID, OOD 성공률 (오차 막대는 시행 수 가정)
own_speed.png   : 표 14 질의 지연의 분해(평가 횟수 x 평가당 시간)와 표 8 처리량
own_bins.png    : 표 13 행동 MAE와 양자화 바닥, 성공률
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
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
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, ORG, GRN = "#1b1b1a", "#1f5fae", "#9a9890", "#c8531a", "#16795a"


def wilson(p_pct, n, z=1.959964):
    p = p_pct / 100
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def real_world():
    conds = ["Fruit PnP", "Cube Sort", "Cube Stack", "Color-Ordered\nStack"]
    data = {
        "π0.5": [96.5, 83.5, 63.5, 64.0],
        "GR00T-N1.6": [91.0, 78.0, 59.5, 63.5],
        "Cosmos Policy": [98.0, 87.0, 67.5, 42.0],
        "Mimic-Video": [96.5, 84.5, 64.0, 39.5],
        "Dynin-Robotics": [97.5, 85.5, 62.0, 68.5],
    }
    colors = [GREY, "#6b8fb8", "#b99a6b", "#8f6bb8", ORG]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.16
    for i, (name, v) in enumerate(data.items()):
        x = np.arange(4) + (i - 2) * w
        lo = [wilson(p, 200)[0] for p in v]
        hi = [wilson(p, 200)[1] for p in v]
        ax.errorbar(x, v, yerr=[np.array(v) - lo, np.array(hi) - np.array(v)], fmt="o", ms=5, lw=1.2,
                    color=colors[i], label=name, capsize=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(conds)
    ax.set_ylabel("성공률 (%)")
    ax.set_ylim(25, 102)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=5, fontsize=8, loc="lower left", frameon=False)
    ax.set_title("표 5 실로봇 성공률과 Wilson 95% 구간 (조건당 시행 수 200 가정)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "own_real_ci.png", dpi=170)
    plt.close(fig)


def ablation():
    t11 = {"Policy Only": (47.15, 33.88), "+ WM": (46.01, 39.54), "+ TU": (49.38, 45.29), "All": (49.61, 47.28)}
    t12 = {"(a)": (45.8, 41.4), "(b)": (46.4, 40.5), "(c)": (45.6, 38.2), "(d)": (46.3, 42.0), "(e)": (49.6, 47.3), "(f)": (48.9, 47.7)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [4, 6]})
    n_id, n_ood = 500, 1000          # 가정
    for ax, data, title in ((axes[0], t11, "표 11 Stage-2 목적 혼합 (평가 (e))"), (axes[1], t12, "표 12 추론 구성 (같은 체크포인트)")):
        names = list(data)
        x = np.arange(len(names))
        for j, (lab, col, n) in enumerate((("ID (Track 1)", ACC, n_id), ("OOD (Track 3, 4 평균)", ORG, n_ood))):
            v = [data[k][j] for k in names]
            lo = [p - wilson(p, n)[0] for p in v]
            hi = [wilson(p, n)[1] - p for p in v]
            ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=col, alpha=0.85, label=lab)
            ax.errorbar(x + (j - 0.5) * 0.38, v, yerr=[lo, hi], fmt="none", ecolor=INK, lw=1, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(20, 58)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(title, fontsize=10, color=INK)
    axes[0].set_ylabel("성공률 (%)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("오차 막대는 시행 수 가정(ID 500, OOD 1,000)의 Wilson 95% 구간 (논문은 시행 수를 적지 않음)", fontsize=9, color=GREY, y=0.015)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "own_ablation.png", dpi=170)
    plt.close(fig)


def speed():
    names = ["base\n(BL1)", "dInfer\nBL7", "dInfer\nBL35"]
    evals = [35.00, 5.14, 1.73]
    lat = [3795.7, 383.6, 130.2]
    per = [l / e for l, e in zip(lat, evals)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    ax = axes[0]
    ax.bar(names, evals, color=[GREY, ACC, ORG])
    for i, v in enumerate(evals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("청크당 백본 평가 횟수", fontsize=10)
    ax = axes[1]
    ax.bar(names, per, color=[GREY, ACC, ORG])
    for i, v in enumerate(per):
        ax.text(i, v, f"{v:.0f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_title("평가 1회당 시간 (질의 지연 / 평가 횟수)", fontsize=10)
    ax.set_ylim(0, 130)
    ax = axes[2]
    tps = {"π0.5": 7.351, "OpenVLA-OFT": 19.114, "LLaDA-VLA": 2.079, "MMaDA-VLA": 1.827, "Dynin base": 9.221, "Dynin BL7": 91.236, "Dynin BL35": 268.834}
    ax.barh(list(tps)[::-1], list(tps.values())[::-1], color=[ORG, ACC, GREY, GREY, GREY, GREY, GREY])
    ax.set_xscale("log")
    for i, v in enumerate(list(tps.values())[::-1]):
        ax.text(v * 1.08, i, f"{v:g}", va="center", fontsize=8)
    ax.set_xlim(1, 900)
    ax.set_title("표 8 유효 TPS (로그 축, B200)", fontsize=10)
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "own_speed.png", dpi=170)
    plt.close(fig)


def bins():
    B = [16, 32, 64]
    mae = [0.09, 0.02, 0.05]
    floor = [1 / (2 * b) for b in B]
    idr = [27.84, 49.61, 32.90]
    ood = [25.05, 47.28, 29.86]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    ax = axes[0]
    x = np.arange(3)
    ax.bar(x - 0.18, mae, 0.34, color=ORG, label="보고된 행동 MAE")
    ax.bar(x + 0.18, floor, 0.34, color=GREY, label="양자화 바닥 1/(2B) (균등 분포)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"BA = {b}" for b in B])
    ax.set_title("표 13 행동 MAE와 양자화 바닥", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ax.plot(B, idr, "o-", color=ACC, label="ID")
    ax.plot(B, ood, "s-", color=ORG, label="OOD")
    ax.set_xscale("log", base=2)
    ax.set_xticks(B)
    ax.set_xticklabels([str(b) for b in B])
    ax.set_ylim(0, 60)
    ax.set_title("표 13 성공률 (%) (Stage-1은 256 구간)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "own_bins.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    real_world()
    ablation()
    speed()
    bins()
    print("wrote 4 figures to", FIG)
