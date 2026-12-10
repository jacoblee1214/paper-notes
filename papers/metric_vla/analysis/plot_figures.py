"""우리가 만든 그래프 세 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_libero_ci.png : 표 1 LIBERO-Pose 전체 성공률(540개)과 Wilson 95% 구간
own_seen_unseen.png: 본 과제와 미지 물체의 성공률 분해 (미지 180, 본 360)
own_rop_family.png : 표 2a ROP 과제군별 성공 수와 Wilson 95% 구간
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
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
rec = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c4622d"


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def bars(ax, labels, ks, n, colors):
    pct = [100 * k / n for k in ks]
    lo = [wilson(k, n)[0] for k in ks]
    hi = [wilson(k, n)[1] for k in ks]
    ax.barh(range(len(labels)), pct, color=colors, height=0.62)
    ax.errorbar(pct, range(len(labels)), xerr=[np.array(pct) - lo, np.array(hi) - pct], fmt="none",
                ecolor=INK, capsize=3, lw=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    for i, k in enumerate(ks):
        ax.text(min(hi[i] + 1, 99), i, f"{k}/{n}", va="center", fontsize=8, color=INK)


def libero():
    t1 = rec["V1_table1_libero"]
    names = ["pi0.5", "OpenVLA-OFT", "Fast-WAM", "Cosmos Policy", "PointACT", "SpatialVLA", "GeoVLA",
             "Planner+exec (GT)", "Metric-VLA (pred)", "Metric-VLA (GT)"]
    ks = [t1[n]["k_all"][0] for n in names]
    cols = [GREY] * 7 + ["#8fb0d9", ACC, "#8fb0d9"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars(ax, names, ks, 540, cols)
    ax.set_xlim(0, 100)
    ax.set_xlabel("전체 성공률 (%) 와 Wilson 95% 구간 (540개 과제, 롤아웃 1회)")
    ax.set_title("LIBERO-Pose 표 1의 전체 성공률 (성공 수는 퍼센트에서 복원)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_libero_ci.png", dpi=160)
    plt.close(fig)


def seen_unseen():
    v9 = rec["V9_seen_unseen"]
    names = ["pi0.5", "Cosmos Policy", "SpatialVLA", "Planner+exec (GT)", "Metric-VLA (pred)", "Metric-VLA (GT)"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(names))
    seen = [v9[n]["seen_pct"] for n in names]
    uns = [v9[n]["unseen_pct"] for n in names]
    ax.bar(x - 0.19, seen, 0.36, color=ACC, label="본 물체 (360개, All에서 Unseen을 뺌)")
    ax.bar(x + 0.19, uns, 0.36, color=ORG, label="미지 물체 (180개)")
    for i, (a, b) in enumerate(zip(seen, uns)):
        ax.text(i - 0.19, a + 1, f"{a:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.19, b + 1, f"{b:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("성공률 (%)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("본 물체와 미지 물체의 성공률 (표 1에서 복원한 정수 성공 수)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_seen_unseen.png", dpi=160)
    plt.close(fig)


def rop():
    fam = rec["V7_rop_family"]
    names = list(fam)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = np.arange(len(names))
    for off, key, col, lab in ((-0.18, "pi0.5", GREY, "pi0.5"), (0.18, "metric_vla", ACC, "Metric-VLA")):
        for i, nm in enumerate(names):
            n, k = fam[nm]["n"], fam[nm][key]
            lo, hi = wilson(k, n)
            p = 100 * k / n
            ax.barh(i + off, p, height=0.34, color=col, label=lab if i == 0 else None)
            ax.errorbar(p, i + off, xerr=[[p - lo], [hi - p]], fmt="none", ecolor=INK, capsize=2, lw=0.9)
            ax.text(min(hi + 1, 97), i + off, f"{k}/{n}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{nm} (n={fam[nm]['n']})" for nm in names], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("성공 비율 (%) 와 Wilson 95% 구간")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("ROP 과제군별 성공 수 (표 2a)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_rop_family.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    libero()
    seen_unseen()
    rop()
    print("wrote figures in", FIG)
