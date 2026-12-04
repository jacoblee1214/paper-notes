"""우리가 만든 그래프를 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_succ_gain.png : 표 1 성공률(표준·open-set 분할)의 기준선 대 Ours, 가정한 n = 8000의 Wilson 95% 구간
own_time_fit.png  : 표 11(H별 시간)과 표 9(M별 시간)의 선형 적합, 완전 궤적 시간 261.4 ms의 H 환산
own_toy_1d.png    : 1차원 토이(toy_ndpp_1d.py)의 정확해 비교와 표본 기반 비교

실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
앞서 recompute.py와 toy_ndpp_1d.py를 실행해 JSON을 만들어 둘 것.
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
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c4651a"


def wilson(p, n, z=1.959964):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def plot_succ():
    n = 8000
    pairs = [("Text2Grasp", 60.43, 63.27, 55.36, 58.18), ("DexTOG", 62.67, 65.94, 57.82, 61.08),
             ("DexGYS", 63.31, 67.05, 58.42, 61.89)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, (title, ib, io) in zip(axes, [("표준 분할", 1, 2), ("open-set 분할", 3, 4)]):
        x = np.arange(len(pairs))
        for k, (name, *v) in enumerate(pairs):
            b, o = v[ib - 1], v[io - 1]
            for dx, val, col, lab in ((-0.17, b, GREY, "기준선"), (0.17, o, ACC, "Ours")):
                lo, hi = wilson(val / 100, n)
                ax.bar(k + dx, val, width=0.32, color=col, label=lab if k == 0 else None)
                ax.errorbar(k + dx, val, yerr=[[val - lo], [hi - val]], fmt="none", ecolor=INK, capsize=3, lw=1)
                ax.text(k + dx, 51.2, f"{val:.2f}", ha="center", fontsize=8, color="white" if col == ACC else INK)
        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in pairs], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(50, 70)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("성공률 (%)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("표 1 성공률 (논문 값). 막대 위 구간은 시행 수 n = 8000을 가정한 Wilson 95%", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_succ_gain.png", dpi=170)
    plt.close(fig)


def plot_time():
    H = np.array([1, 10, 20, 30, 50])
    tH = np.array([10.7, 58.5, 109.8, 164.7, 274.5])
    M = np.array([1, 4, 8, 16, 32])
    tM = np.array([8.9, 10.1, 11.6, 14.7, 21.0])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    b = np.polyfit(H, tH, 1)
    xs = np.linspace(0, 55, 50)
    ax.plot(xs, np.polyval(b, xs), color=GREY, lw=1, label=f"선형 적합 {b[0]:.2f} ms/H + {b[1]:.1f}")
    ax.scatter(H, tH, color=ACC, zorder=3, label="H스텝 재샘플링 (표 11)")
    ax.axhline(261.4, color=ORG, lw=1, ls="--")
    ax.text(1, 268, "완전 궤적 261.4 ms (표 4)", color=ORG, fontsize=8)
    ax.axhline(11.6, color=INK, lw=1, ls=":")
    ax.text(30, 20, "Ours 11.6 ms (표 4, H = 20)", fontsize=8)
    ax.set_xlabel("lookahead 길이 H")
    ax.set_ylabel("파지당 시간 (ms)")
    ax.legend(fontsize=8, loc="center left")
    ax.grid(alpha=0.25)
    ax = axes[1]
    b = np.polyfit(M, tM, 1)
    xs = np.linspace(0, 34, 50)
    ax.plot(xs, np.polyval(b, xs), color=GREY, lw=1, label=f"선형 적합 {b[0]:.2f} ms/M + {b[1]:.1f}")
    ax.scatter(M, tM, color=ACC, zorder=3, label="Ours (표 9)")
    ax.set_xlabel("표본 수 M")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle("보고된 시간의 H, M 의존성 (논문 값에서 계산)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_time_fit.png", dpi=170)
    plt.close(fig)


def plot_toy():
    p = ANA / "toy_ndpp_1d_results.json"
    if not p.exists():
        return
    r = json.loads(p.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    # (A) 정확해: TV(제어 종단, 목표)
    ax = axes[0]
    rows = r["A_exact_grid"]
    labels, tv_u, tv_b, tv_t = [], [], [], []
    for row in rows:
        labels.append(f"β_max {row['bmax']:g}\nc {row['c']:g}")
        tv_u.append(row["TV_controlled_vs_target"])
        tv_b.append(row["TV_baseline_vs_target"])
        tv_t.append(row["TV_tilted_init_vs_target"])
    x = np.arange(len(rows))
    ax.bar(x - 0.27, tv_b, 0.27, color=GREY, label="안내 없음")
    ax.bar(x, tv_u, 0.27, color=ACC, label="u* (N(0,1)에서 출발)")
    ax.bar(x + 0.27, tv_t, 0.27, color=ORG, label="u* + 초기 분포를 φ0로 기울임")
    for xi, v in zip(x, tv_u):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("TV 거리 (목표 사후 분포와)")
    ax.set_title("정확해: 종단 분포가 목표와 얼마나 다른가", fontsize=9)
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    # (B) 표본 기반: c=3
    ax = axes[1]
    row = [b for b in r["B_sampling"] if b["c"] == 3.0][0]
    names = ["baseline", "mc_full", "mc_tweedie", "amortized", "amortized_nocorr", "best_of_M_full", "best_of_M_tweedie"]
    lab = ["안내 없음", "MC 전체", "MC+Tweedie", "재사용+ρ", "재사용 ρ=1", "최선 선택 전체", "최선 선택 Tweedie"]
    feas = [row["methods"][m]["feasible_frac"] for m in names]
    tvs = [row["methods"][m]["TV_vs_target_posterior"] for m in names]
    x = np.arange(len(names))
    ax.bar(x, feas, color=[GREY] + [ACC] * 4 + [ORG] * 2)
    ax.axhline(row["target_feasible"], color=INK, ls="--", lw=1)
    ax.text(0.0, row["target_feasible"] + 0.02, "목표 사후 분포의 유효율", fontsize=7)
    for i, (f, t) in enumerate(zip(feas, tvs)):
        ax.text(i, f / 2, f"TV\n{t:.2f}", ha="center", color="white", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("유효(x ≥ 0) 비율")
    ax.set_title("표본 기반 (c = 3, M = 8, H = 20, N = 4000, 시드 3개 평균)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_1d.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_succ()
    plot_time()
    plot_toy()
    print("figures written to", FIG)
