"""우리가 만든 그래프 네 장을 report/figures/ 에 저장한다. 논문 그림 조각은 여기서 만들지 않는다.

  own_scores.png     정책 9개의 ID·OOD 전체 성공률과 95% 구간(장면 군집 부트스트랩), 라운드별 점
  own_repro.png      원본 환경 대 재현 환경: 정책·과제별 점(왼쪽)과 전체 평균의 차이 대 표집 SD(오른쪽)
  own_pairs.png      정책 쌍 성공률 차이와 95% 구간이 0을 포함하는지(ID, OOD)
  own_rankstab.png   같은 장면에서 평가를 다시 할 때 인접 순위가 유지되는 확률 대 라운드 수(토이)

입력: analysis/paper_tables.json, analysis/recompute_results.json, analysis/toy_rank_stability_results.json
실행: python3 analysis/plot_figures.py   (matplotlib, CPU, 수 초)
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
D = json.loads((ROOT / "analysis" / "paper_tables.json").read_text(encoding="utf-8"))
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
T = json.loads((ROOT / "analysis" / "toy_rank_stability_results.json").read_text(encoding="utf-8"))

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
POL = ["ACT", "DiT-D", "DiT-F", "SmolVLA", "X-VLA", "pi0", "pi0.5", "MolmoAct2", "GR00T"]
LABEL = {"pi0": "π0", "pi0.5": "π0.5"}
lab = lambda p: LABEL.get(p, p)  # noqa: E731


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)


def fig_scores():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, split in zip(axes, ("ID", "OOD")):
        rows = {r["policy"]: r for r in R["V7_overall_ci"] if r["split"] == split}
        order = sorted(POL, key=lambda p: -rows[p]["mean"])
        y = np.arange(len(order))[::-1]
        for yi, p in zip(y, order):
            r = rows[p]
            lo, hi = r["cluster_boot_ci"]
            ax.plot([lo, hi], [yi, yi], color=ACC, lw=3, alpha=0.35, solid_capstyle="round")
            ax.plot(r["mean"], yi, "o", color=ACC, ms=7)
            rr = [x for x in R["V2_overall"] if x["policy"] == p and x["split"] == split][0]["round_means"]
            ax.plot(rr, [yi] * 3, "|", color=ACC2, ms=11, mew=1.6)
        ax.set_yticks(y)
        ax.set_yticklabels([lab(p) for p in order], color=INK)
        ax.set_xlim(-0.02, 0.72)
        ax.set_title(f"{split} (장면 {50 if split == 'ID' else 40}개 x 3라운드)", color=INK, fontsize=11)
        ax.set_xlabel("전체 성공률", color=INK)
        style(ax)
        ax.grid(axis="x", color="#e4e2da", lw=0.6)
    axes[0].plot([], [], "o", color=ACC, label="3라운드 평균")
    axes[0].plot([], [], "|", color=ACC2, ms=10, mew=1.6, label="라운드별 값")
    axes[0].plot([], [], "-", color=ACC, lw=3, alpha=0.35, label="95% 구간(장면 군집 부트스트랩)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle("논문 부록 G의 장면별 결과로 다시 계산한 전체 성공률", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "own_scores.png", dpi=170)
    plt.close(fig)


def fig_repro():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    colors = {"ACT": "#6b6a64", "SmolVLA": ACC2, "pi0": "#3a8f6b", "pi0.5": ACC}
    rng = np.random.default_rng(3)
    for split, mk in (("ID", "o"), ("OOD", "s")):
        tasks = [t for t in D["repro"]["ACT"][split]]
        for p, c in colors.items():
            xs = [np.nanmean([np.nan if v is None else v for v in D["orig"][p][split][t]]) for t in tasks]
            ys = [np.mean(D["repro"][p][split][t]) for t in tasks]
            jitter = rng.normal(0, 0.008, len(xs))
            ax.scatter(np.array(xs), np.array(ys) + jitter, s=26, marker=mk, color=c, alpha=0.8,
                       facecolors=c if split == "ID" else "none")
    for p, c in colors.items():
        ax.scatter([], [], color=c, s=26, label=lab(p))
    ax.scatter([], [], marker="o", color=MUTED, s=26, label="ID")
    ax.scatter([], [], marker="s", facecolors="none", edgecolors=MUTED, s=26, label="OOD")
    ax.set_xlabel("원본 환경 과제 성공률(3라운드 평균)", color=INK)
    ax.set_ylabel("재현 환경 과제 성공률(5 시행)", color=INK)
    ax.set_title("과제별 비교 (정책 4개 x 18 과제)", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    style(ax)
    ax = axes[1]
    rows = R["V5_reproducibility"]
    names = [f"{lab(r['policy'])} {r['split']}" for r in rows]
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.plot([-r["sim_sd_overall"] * 1.96, r["sim_sd_overall"] * 1.96], [yi, yi], color=ACC, lw=6, alpha=0.25, solid_capstyle="butt")
        ax.plot(r["diff"], yi, "o", color=ACC2, ms=6)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=INK, fontsize=9)
    ax.set_xlabel("재현 평균 - 원본 평균", color=INK)
    ax.set_title("전체 평균의 차이와, 장면별 확률이 같을 때의\n표집 변동(±1.96 SD, 모의)", color=INK, fontsize=10.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_repro.png", dpi=170)
    plt.close(fig)


def fig_pairs():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, split in zip(axes, ("ID", "OOD")):
        rows = {r["policy"]: r for r in R["V7_overall_ci"] if r["split"] == split}
        order = sorted(POL, key=lambda p: -rows[p]["mean"])
        n = len(order)
        M = np.full((n, n), np.nan)
        S = np.zeros((n, n), bool)
        for r in R["V8_pairs"]:
            if r["split"] != split:
                continue
            i, j = order.index(r["a"]), order.index(r["b"])
            M[i, j] = r["diff"]
            S[i, j] = r["excludes0"]
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.5)
        for i in range(n):
            for j in range(n):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.2f}" + ("*" if S[i, j] else ""), ha="center", va="center", fontsize=7.5,
                            color="white" if M[i, j] > 0.3 else INK, fontweight="bold" if S[i, j] else "normal")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([lab(p) for p in order], rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels([lab(p) for p in order], fontsize=8.5)
        ax.set_title(f"{split}: 행 - 열 성공률 차이 (* = 95% 구간이 0을 제외)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_pairs.png", dpi=170)
    plt.close(fig)


def fig_rankstab():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split in zip(axes, ("ID", "OOD")):
        order = T[split]["truth_order"]
        pairs = list(T[split]["by_rounds"]["3"]["p_adjacent_order_kept"].keys())
        Rs = ["1", "3", "10", "30"]
        for k, pr in enumerate(pairs):
            ys = [T[split]["by_rounds"][r]["p_adjacent_order_kept"][pr] for r in Rs]
            a, b = pr.split(">")
            ax.plot(range(4), ys, "-o", ms=4, lw=1.4, alpha=0.85, label=f"{lab(a)}>{lab(b)}")
        ax.axhline(0.95, color=MUTED, lw=0.8, ls="--")
        ax.set_xticks(range(4))
        ax.set_xticklabels(Rs)
        ax.set_xlabel("평가 라운드 수(장면 고정)", color=INK)
        ax.set_title(f"{split}: 인접 순위가 다시 같게 나올 확률", color=INK, fontsize=10.5)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
        style(ax)
    axes[0].set_ylabel("확률(모의 20000회)", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "own_rankstab.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_scores()
    fig_repro()
    fig_pairs()
    fig_rankstab()
    print("wrote 4 figures to", FIG)
