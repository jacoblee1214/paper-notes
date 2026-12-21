"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 수치와 toy 결과를 다시 그림).

own_t2t3_means.png  : 표 2·3의 SD, PD, CA 평균과 ±1 표준편차(보고값). 방법 사이 겹침을 보인다
own_iv_vs_ca.png    : 표 2·3의 접촉 면적(CA)과 교차 부피(IV). 같은 IV/CA 선을 함께 그림
own_ablation.png    : 표 4 절제 일곱 행의 SD, PD, CA
own_toy_recon.png   : toy T1 — 표면 점 접촉 지도와 부피 격자의 꼭짓점 복원 오차와 깊이 오차
own_toy_plate_iv.png: toy T2 — 얇은 판에서 최근접 관통 규칙의 깊이 오차, toy T3 — IV 지표의 1 mm 띠
실행: python3 analysis/plot_figures.py   (numpy, matplotlib. recompute.py와 toy_volco.py의 결과 JSON을 읽음)
한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서. 그래프 글자의 빼기는 ASCII '-'.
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
from recompute import T2, T3, T4  # noqa: E402

REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_volco_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b"


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        boxes.append((t.get_text().strip()[:30], t.get_window_extent(r)))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    bad_glyph = [s for s, _ in boxes if "\u2212" in s]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}, U+2212 {len(bad_glyph)}", out[:3], over[:3])
    return not out and not over and not bad_glyph


def save(fig, name):
    ok = check_layout(fig, name)
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)
    return ok


SHORT = {"GrabNet": "GrabNet", "ContactGen": "ContactGen", "FastGrasp": "FastGrasp", "FAGrasp": "FAGrasp",
         "GraspTTA": "GraspTTA", "Ours": "VolCoDiff"}


def plot_t2t3_means():
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6))
    cols = [("SD", 0, "SD (cm), 낮을수록"), ("PD", 2, "PD (cm), 낮을수록"), ("CA", 6, "CA (cm2), 높을수록")]
    w5 = REC["V5_welch"]
    for r, (tname, T, label) in enumerate((("T2", T2, "GRAB (표 2)"), ("T3", T3, "HO3D (표 3)"))):
        names = list(T)
        for c, (m, j, ttl) in enumerate(cols):
            ax = axes[r, c]
            means = [T[k][j] for k in names]
            sds = [T[k][j + 1] for k in names]
            colors = [ACC if k == "Ours" else GREY for k in names]
            x = np.arange(len(names))
            ax.bar(x, means, color=colors, width=0.62)
            ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=INK, elinewidth=0.9, capsize=3)
            ax.set_xticks(x)
            ax.set_xticklabels([SHORT[k] for k in names], rotation=35, ha="right", fontsize=8)
            ax.tick_params(axis="y", labelsize=8)
            p = w5[tname][m]["p"]
            ax.set_title(f"{label} {ttl}\n최고 기준선 대비 p = {p:.3g} (n = {w5[tname][m]['n_assumed']} 가정)", fontsize=9)
            ax.set_ylim(bottom=0)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("표 2·3 평균과 ±1 표준편차 (보고값). 파란 막대가 VolCoDiff", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, "own_t2t3_means.png")


def plot_iv_vs_ca():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    offs_all = {"T2": {"GrabNet": (6, 4), "ContactGen": (6, -10), "FastGrasp": (6, 4), "FAGrasp": (-52, 6), "Ours": (6, -12)},
                "T3": {"GrabNet": (6, 4), "ContactGen": (8, -4), "FastGrasp": (-20, 7), "FAGrasp": (-52, 6), "GraspTTA": (-50, -4),
                       "Ours": (6, -12)}}
    for ax, (tn, T, ttl) in zip(axes, (("T2", T2, "GRAB (표 2)"), ("T3", T3, "HO3D (표 3)"))):
        offs = offs_all[tn]
        xmax = max(T[k][6] for k in T) * 1.25
        ytop = 52 if tn == "T3" else 9
        for ratio in (0.1, 0.2, 0.5, 1.0):
            xs = np.linspace(0, xmax, 50)
            ax.plot(xs, ratio * xs, color=GREY, lw=0.6, ls=":")
            xl = min(xmax * 0.97, ytop * 0.9 / ratio)
            ax.text(xl, ratio * xl, f"IV/CA = {ratio:g} cm", fontsize=7, color=GREY, ha="right", va="bottom")
        for k in T:
            ca, iv = T[k][6], T[k][4]
            ax.scatter(ca, iv, s=46, color=ACC if k == "Ours" else WARM, zorder=3)
            ax.annotate(SHORT[k], (ca, iv), textcoords="offset points", xytext=offs[k], fontsize=8)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ytop)
        ax.set_xlabel("접촉 면적 CA (cm2)", fontsize=9)
        ax.set_ylabel("교차 부피 IV (cm3)", fontsize=9)
        ax.set_title(ttl, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("접촉 면적과 교차 부피의 평균 (표 2·3). 점선은 같은 IV/CA", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "own_iv_vs_ca.png")


def plot_ablation():
    rows = sorted(T4)
    labels = []
    for r in rows:
        f = T4[r][0]
        labels.append(f"{r}: " + "".join(ch if on else "-" for ch, on in zip("VPSI", f)))
    vals = np.array([T4[r][1] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
    for ax, (j, ttl) in zip(axes, ((0, "SD (cm), 낮을수록"), (1, "PD (cm), 낮을수록"), (4, "CA (cm2), 높을수록"))):
        y = np.arange(len(rows))[::-1]
        colors = [ACC if r == 7 else (WARM if r == 6 and j == 1 else GREY) for r in rows]
        ax.barh(y, vals[:, j], color=colors, height=0.6)
        for yy, v in zip(y, vals[:, j]):
            ax.text(v, yy, f" {v:g}", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, vals[:, j].max() * 1.25)
        ax.set_title(ttl, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("표 4 절제. 행 이름: V = VolCo, P = 사전 유도 가지, S = 안정성 손실, I = 가지 출력으로 초기화", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "own_ablation.png")


def plot_toy_recon():
    t1 = TOY["T1_reconstruction"]
    ks = [int(k.split("=")[1]) for k in t1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    for name, col, lab in (("volume", ACC, "부피 격자 (VolCo)"), ("surface", WARM, "표면 점 접촉 지도")):
        ax.plot(ks, [t1[f"k={k}"][name]["epe_mm_median"] for k in ks], "o-", color=col, label=lab + " 꼭짓점 오차")
        ax.plot(ks, [t1[f"k={k}"][name]["depth_err_mm_abs_median"] for k in ks], "s--", color=col, label=lab + " |깊이 오차|")
    ax.set_xlabel("격자 해상도 k (점 수 = 16 x k^2, 두 표현이 같음)", fontsize=9)
    ax.set_ylabel("중앙값 (mm)", fontsize=9)
    ax.set_title("복원 오차와 해상도 (150회씩)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    bins = ["-1..0", "0..1", "1..2", "2..3"]
    xb = np.array([-0.5, 0.5, 1.5, 2.5])
    for k, ls in ((4, ":"), (8, "-"), (12, "--")):
        for name, col in (("volume", ACC), ("surface", WARM)):
            d = t1[f"k={k}"][name]["depth_err_by_true_depth"]
            ax.plot(xb, [d[b] for b in bins], ls, marker="o", ms=3.5, color=col,
                    label=f"{'부피' if name == 'volume' else '표면'} k={k}")
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xlabel("참 관통 깊이 (mm, 음수는 틈)", fontsize=9)
    ax.set_ylabel("맞춘 깊이 - 참 깊이 (mm, 평균)", fontsize=9)
    ax.set_title("깊이 오차가 참 깊이에 따라 변하는가", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("toy T1: 2차원 손가락-물체, 정답 접촉에서 손가락 위치 복원", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "own_toy_recon.png")


def plot_toy_plate_iv():
    t2, t3 = TOY["T2_thin_plate"], TOY["T3_iv_band"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    for (key, v), col in zip(t2.items(), (WARM, ACC, INK)):
        xs = [r["init_push_mm"] for r in v["nn_rule"]]
        ys = [r["depth_err_mm"] for r in v["nn_rule"]]
        ax.plot(xs, ys, "-", color=col, label=f"최근접 규칙, 판 {key.split('=')[1]}")
        ax.axhline(v["volco_depth_err_mm"], color=col, lw=0.8, ls=":")
    ax.text(16, 0.9, "점선: VolCo 맞춤 (초기값과 무관)", fontsize=7.5, ha="right", color=GREY)
    ax.set_xlabel("초기 자세를 판 안쪽으로 민 거리 (mm)", fontsize=9)
    ax.set_ylabel("최종 깊이 - 참 깊이 (mm)", fontsize=9)
    ax.set_title("toy T2: 얇은 판과 최근접 관통 손실", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="center right")
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    for key, col, lab in (("alpha=22.5deg", ACC, "코드 절차, 접촉 방향 22.5도"), ("alpha=0deg", WARM, "코드 절차, 접촉 방향 0도")):
        rows = t3[key]
        ax.plot([r["delta_mm"] for r in rows], [r["iv_code_mm3"] / 1000 for r in rows], "o-", color=col, label=lab)
    rows = t3["alpha=0deg"]
    ax.plot([r["delta_mm"] for r in rows], [r["iv_true_mm3"] / 1000 for r in rows], "k--", label="참 교차 부피")
    ax.set_xlabel("손가락 관통 깊이 (mm, 음수는 틈)", fontsize=9)
    ax.set_ylabel("IV (cm3), 손가락 하나 60 mm", fontsize=9)
    ax.set_title("toy T3: IV 지표의 1 mm 띠와 경계 상자", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, "own_toy_plate_iv.png")


def main():
    oks = [plot_t2t3_means(), plot_iv_vs_ca(), plot_ablation(), plot_toy_recon(), plot_toy_plate_iv()]
    print("layout ok:", all(oks))
    if not all(oks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
