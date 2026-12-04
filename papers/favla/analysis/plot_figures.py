"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_task_ci.png      : 그림 5의 과제별 성공률과 Wilson 95% 구간 (성공 횟수는 시행 수 25/30/20/20/25로 되돌린 값)
own_version_shift.png: v1(2026-02)과 v3(2026-11)의 공통 네 과제 성공률 값
own_peak_force.png   : 표 3과 표 7로 본 구성 요소별 평균 최대 접촉력 (Gear, Box)
own_toy_schedule.png : 토이(FAMI 라벨, 합성 힘 궤적) 대표 궤적과 σ별 평균 AE 빈도

먼저 python3 analysis/recompute.py 와 python3 analysis/toy_fami_schedule.py 를 돌려 JSON을 만들 것.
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
INK, ACC, GREY = "#1b1b1a", "#1f5fae", "#9a9890"
COLORS = ["#b8b6ad", "#d9a066", "#8fb0d9", "#7fb89a", ACC]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def plot_task_ci(rec):
    tasks = ["USB", "Gear", "Box", "Board", "Cucumber"]
    ns = {"USB": 25, "Gear": 30, "Box": 20, "Board": 20, "Cucumber": 25}
    methods = ["pi0", "TA-VLA*", "TA-VLA", "ForceVLA", "FAVLA"]
    cells = rec["V1_fig5_integer_feasibility"]["cells"]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    w = 0.16
    for j, m in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for i, t in enumerate(tasks):
            k = cells[f"{t}|{m}"]["k"]
            n = ns[t]
            a, b = wilson(k, n)
            xs.append(i + (j - 2) * w)
            ys.append(100 * k / n)
            lo.append(100 * k / n - a)
            hi.append(b - 100 * k / n)
        ax.bar(xs, ys, width=w * 0.92, color=COLORS[j], label=m if m != "pi0" else "π0")
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=2, lw=0.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{t}\n(n={ns[t]})" for t in tasks])
    ax.set_ylabel("성공률 (%)")
    ax.set_ylim(0, 108)
    ax.legend(ncol=5, fontsize=8, loc="upper center", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("그림 5를 시행 수로 되돌린 성공률과 Wilson 95% 구간", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_task_ci.png", dpi=200)
    plt.close(fig)


def plot_version(rec):
    v = rec["V10_v1_vs_v3"]["cells"]
    tasks = ["USB", "Gear", "Box", "Board"]
    methods = ["pi0", "pi0+Force(=TA-VLA*, 가정)", "TA-VLA", "ForceVLA", "FAVLA"]
    labels = ["π0", "π0+Force / TA-VLA*", "TA-VLA", "ForceVLA", "FAVLA"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for ax, t in zip(axes, tasks):
        for i, m in enumerate(methods):
            c = next(x for x in v if x["task"] == t and x["method"] == m)
            ax.plot([0, 1], [c["v1"], c["v3"]], color=COLORS[i] if i < 4 else ACC, lw=2 if i == 4 else 1.2, marker="o", ms=4,
                    label=labels[i])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["v1", "v3"])
        nv1 = next(x for x in v if x["task"] == t)["n_v1"]
        nv3 = next(x for x in v if x["task"] == t)["n_v3"]
        ax.set_title(f"{t} (n: {nv1}→{nv3})" if nv1 != nv3 else f"{t} (n={nv1})", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.3, 1.3)
    axes[0].set_ylabel("성공률 (%)")
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle("v1과 v3에 적힌 공통 네 과제의 성공률 (같은 값은 수평선)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_version_shift.png", dpi=200)
    plt.close(fig)


def plot_peak_force():
    # 표 3(Vision-Only, FAMI만, 전체)과 표 7(Fixed 1:1 = FGDF만)
    cfg = ["Vision-Only", "FGDF만\n(표 7, 1:1)", "FAMI만\n(표 3)", "FAMI + FGDF\n(전체)"]
    gear = [12.5, 9.2, 12.0, 7.6]
    box = [12.8, 14.1, 10.1, 10.9]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, vals, title in zip(axes, (gear, box), ("Gear Assembly", "Box Flipping")):
        bars = ax.bar(range(4), vals, color=[GREY, "#8fb0d9", "#d9a066", ACC], width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v}", ha="center", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(cfg, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("평균 최대 접촉력 (N)")
    axes[0].set_ylim(0, 16.5)
    fig.suptitle("구성 요소별 평균 최대 접촉력 (논문 표 3, 표 7의 값, 시행별 분산은 논문에 없음)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_peak_force.png", dpi=200)
    plt.close(fig)


def plot_toy():
    toy = json.loads((ANA / "toy_fami_schedule_results.json").read_text(encoding="utf-8"))
    rep = toy["representative_trace"]
    t = np.arange(len(rep["Fz"])) / 30.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    ax.plot(t, rep["Fz"], color=INK, lw=0.9, label="Fz (합성, N)")
    ax.set_ylabel("Fz (N)")
    ax.set_xlabel("시간 (s)")
    ax2 = ax.twinx()
    ax2.step(t, rep["n_sigma2.0"], color=ACC, lw=1.4, where="post", label="n (σ=2)")
    ax2.step(t, rep["n_sigma4.0"], color="#d9a066", lw=1.2, where="post", label="n (σ=4)")
    ax2.step(t, [x + 0.08 for x in rep["n_heuristic_matched"]], color="#7fb89a", lw=1.0, where="post", label="현재 분산 규칙")
    ax2.set_ylabel("AE 실행 횟수 n")
    ax2.set_ylim(0.5, 4.6)
    ax2.set_yticks([1, 2, 3, 4])
    for s, ln, a in rep["onsets"]:
        ax.axvspan(s / 30, (s + ln) / 30, color="#e8e6dd", alpha=0.6, lw=0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center", bbox_to_anchor=(0.3, 0.55), frameon=True, framealpha=0.9)
    ax.set_title("대표 궤적: 접촉 구간(회색)과 라벨이 정하는 n", fontsize=9)
    ax.spines[["top"]].set_visible(False)
    ax = axes[1]
    ks = ["sigma=1.0", "sigma=2.0", "sigma=4.0", "sigma=8.0"]
    ae = [toy["label_schedule"][k]["avg_AE_Hz"]["mean"] for k in ks]
    vlm = [toy["label_schedule"][k]["avg_VLM_Hz"]["mean"] for k in ks]
    x = np.arange(4)
    ax.bar(x - 0.18, ae, width=0.34, color=ACC, label="평균 AE Hz")
    ax.bar(x + 0.18, vlm, width=0.34, color="#d9a066", label="평균 VLM Hz")
    ax.axhline(25.81, color=GREY, ls="--", lw=0.9, label="고정 1:4의 AE 25.8 Hz")
    ax.axhline(13.51, color=GREY, ls=":", lw=0.9, label="고정 1:1 (13.5 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(["σ=1", "σ=2", "σ=4", "σ=8"])
    ax.set_ylim(0, 36)
    ax.legend(fontsize=7, loc="upper left", frameon=False, ncol=2)
    ax.set_title("σ(논문에 값 없음)에 따른 평균 실행 빈도", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_schedule.png", dpi=200)
    plt.close(fig)


def main():
    rec = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
    plot_task_ci(rec)
    plot_version(rec)
    plot_peak_force()
    plot_toy()
    print("wrote", sorted(p.name for p in FIG.glob("own_*.png")))


if __name__ == "__main__":
    main()
