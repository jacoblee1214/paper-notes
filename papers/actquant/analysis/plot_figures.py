"""우리가 만든 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 표 수치와 우리 계산을 다시 그림).

own_libero_bpw_curve.png : 표 1 평균 성공률을 백본 bpw별로 그림, Wilson 95% 구간(설정당 2,000회 가정)
own_oft3_suite_diff.png  : 표 1 OpenVLA-OFT ActQuant 3.0 bpw 대 fp16, 스위트별·합산 차이와 Newcombe 95% 구간
own_compare_ci.png       : 실로봇 표 3(v1·v4)·표 4, 절제 표 5, 부록 표 11의 비교 차이와 95% 구간
own_memory_ratio.png     : 같은 수치에서 나오는 압축 배율의 여러 읽기(표 1·3·13, 부록 K)
own_toy_alloc.png        : CPU toy, 같은 평균 bpw에서 비트 할당 점수별 폐루프 성공률과 2단계 척도 절제
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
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
from recompute import T1  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN, PURP = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3f8f4f", "#7a4fa0"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_mixed_bit_policy_results.json").read_text(encoding="utf-8"))
BAD = []


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:  # 보이는 범위 밖 눈금의 글자는 그려지지 않으므로 뺀다
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(r)
        boxes.append((t.get_text().strip()[:30], b))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    if out or over:
        BAD.append(name)
    return not out and not over


def finish(fig, name, rect=None):
    if rect:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def plot_bpw_curve():
    rows = REC["table1"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=170, sharey=True)
    style = {"AWQ": (GREY, "s"), "GPTQ": (PURP, "^"), "QVLA": (WARM, "D"), "ActQuant": (ACC, "o")}
    for ax, model, title in ((axes[0], "OFT", "OpenVLA-OFT"), (axes[1], "pi05", "pi0.5")):
        fp = T1[(model, "fp16", 16.0)][4]
        ax.axhline(fp, color=INK, lw=0.9, ls=":")
        ax.text(2.02, fp - 6.5, f"fp16 {fp:.1f}", fontsize=7.5, color=INK)
        for meth, (c, mk) in style.items():
            pts = sorted(b for (m, me, b) in T1 if m == model and me == meth)
            ys = [T1[(model, meth, b)][4] for b in pts]
            lo = [max(0.0, ys[i] - rows[f"{model}|{meth}|{b}"]["wilson95_pooled"][0]) for i, b in enumerate(pts)]
            hi = [max(0.0, rows[f"{model}|{meth}|{b}"]["wilson95_pooled"][1] - ys[i]) for i, b in enumerate(pts)]
            ax.errorbar(pts, ys, yerr=[lo, hi], color=c, marker=mk, ms=4.5, lw=1.3, capsize=2, label=meth)
        ax.set_xlim(1.85, 4.15)
        ax.set_ylim(-4, 104)
        ax.set_xticks([2.0, 2.5, 3.0, 3.5, 4.0])
        ax.set_xlabel("백본 bpw (블록 척도 포함)", fontsize=9)
        ax.set_title(f"{title}: 표 1 평균 성공률", fontsize=9.5)
        spines(ax)
    axes[0].set_ylabel("LIBERO 평균 성공률 (%)", fontsize=9)
    axes[1].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.text(0.5, 0.01, "오차 막대: Wilson 95% 구간, 설정당 2,000회(스위트당 500회) 가정. 구간은 막대 기호보다 좁은 곳이 많음",
             ha="center", fontsize=7.5, color=GREY)
    finish(fig, "own_libero_bpw_curve", rect=(0, 0.05, 1, 1))


def plot_suite_diff():
    by = REC["table1"]["oft_3bpw_vs_fp16_by_suite"]
    pooled = [c for c in REC["table1"]["comparisons_pooled"] if c["cmp"] == "OFT ActQuant 3.0 vs fp16"][0]
    labels = [f"{b['suite']} ({b['actquant']}/500 대 {b['fp16']}/500)" for b in by]
    labels.append(f"합산 ({pooled['k1']}/2000 대 {pooled['k2']}/2000)")
    d = [b["diff_pp"] for b in by] + [pooled["diff_pp"]]
    ci = [b["newcombe95"] for b in by] + [pooled["newcombe95"]]
    ph = [b["p_holm"] for b in by] + [pooled["p_holm"]]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=170)
    y = np.arange(len(d))[::-1]
    for yi, di, (lo, hi), p, k in zip(y, d, ci, ph, range(len(d))):
        c = INK if k == len(d) - 1 else (WARM if hi < 0 else ACC)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.0)
        ax.plot(di, yi, "o", color=c, ms=5)
        ax.text(3.6, yi, f"{di:+.2f}%p, Holm p {p:.3f}".replace("+-", "-"), va="center", fontsize=7.5, color=c)
    ax.axvline(0, color=GREY, lw=0.9)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(-9, 9)
    ax.set_xlabel("ActQuant 3.0 bpw - fp16 (%p), Newcombe 95% 구간", fontsize=9)
    ax.set_title("표 1 OpenVLA-OFT 3.0 bpw: 차이 -2.05%p의 대부분은 Spatial(-4.8%p)", fontsize=9.5)
    spines(ax)
    finish(fig, "own_oft3_suite_diff")


def plot_compare_ci():
    t3, t4, t5, t11 = REC["table3"], REC["table4"], REC["table5"], REC["appendix"]["table11"]
    pooled4 = [x for x in t4["tests"] if x["cmp"] == "ActQuant3.0 vs AWQ3.0 pooled"][0]
    step = {s["step"]: s for s in t5["steps"]}
    items = [
        ("표 3 v1 UR3 한 팔 (30/40 대 31/40)", -2.5, t3["v1"]["diff_newcombe95"], t3["v1"]["p_fisher"]),
        ("표 3 v4 UR3 한 팔 (60/80 대 62/80)", -2.5, t3["v4"]["diff_newcombe95"], t3["v4"]["p_fisher"]),
        ("표 4 양팔 ActQuant 3.0 - AWQ 3.0 (32/60 대 25/60)", 100 * (32 - 25) / 60, pooled4["newcombe95"], pooled4["p"]),
        ("표 5 AMF - Action-Only (2,000회 가정)", step["+ActionMixedFisher"]["gain_pp"],
         step["+ActionMixedFisher"]["newcombe95"], step["+ActionMixedFisher"]["p"]),
        ("표 5 +HSIC 할당 (2.7 대 2.6 bpw)", step["+HSIC"]["gain_pp"], step["+HSIC"]["newcombe95"], step["+HSIC"]["p"]),
        ("표 11 HSIC - llama.cpp 할당 (800회)", 86.0 - 83.125, t11["pooled_newcombe95"], t11["pooled_p"]),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.9), dpi=170)
    y = np.arange(len(items))[::-1]
    for yi, (lab, di, (lo, hi), p) in zip(y, items):
        c = ACC if lo > 0 or hi < 0 else GREY
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.0)
        ax.plot(di, yi, "o", color=c, ms=5)
        ax.text(31, yi, f"p {p:.3f}", va="center", fontsize=7.5, color=c)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(y, [it[0] for it in items], fontsize=7.8)
    ax.set_xlim(-24, 38)
    ax.set_xlabel("차이 (%p), Newcombe 95% 구간 / Fisher 정확 검정 p", fontsize=9)
    ax.set_title("0을 넘는 구간(회색)은 이 시행 수로 두 조건을 구분하지 못함", fontsize=9.5)
    spines(ax)
    finish(fig, "own_compare_ci")


def plot_memory_ratio():
    m = REC["memory_bpw"]["ratios"]
    items = [
        ("OFT 표 1: 14.3 / 2.7 GB (전체 가중치)", m["OFT_14.3_over_2.7"], ACC),
        ("OFT 헤드 0.4 GB를 뺀 백본만", m["OFT_backbone_only_(14.3-0.4)/(2.7-0.4)"], GREY),
        ("OFT 표 13: 최대 VRAM 15.3 / 3.8 GB", m["peak_vram_15.3_over_3.8_(Table13)"], GREY),
        ("pi0.5 표 3: 6.7 / 2.7 GB (3.0 bpw)", m["pi05_6.7_over_2.7_(Table3)"], WARM),
        ("pi0.5 표 1: 6.7 / 2.4 GB (3.0 bpw)", m["pi05_6.7_over_2.4_(Table1_ActQuant_3.0)"], WARM),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=170)
    y = np.arange(len(items))[::-1]
    for yi, (lab, v, c) in zip(y, items):
        ax.barh(yi, v, color=c, height=0.55)
        ax.text(v + 0.08, yi, f"{v:.2f}배", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [it[0] for it in items], fontsize=8)
    ax.set_xlim(0, 7.2)
    ax.set_xlabel("압축 배율 (fp16 / 양자화)", fontsize=9)
    ax.set_title("같은 논문 수치에서 나오는 배율 읽기 (초록 5.3배, 2.5배)", fontsize=9.5)
    spines(ax)
    finish(fig, "own_memory_ratio")


def plot_toy():
    S = TOY["summary"]
    N = S["n"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=170, gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    budgets = TOY["config"]["budgets"]
    style = {"measured_calib": ("보정 세트 실측 손상", GREEN, "s"), "fisher": ("Fisher 대각 합", ACC, "o"),
             "hsic_code_sens": ("HSIC 코드식 (sens, 선형 Y)", PURP, "^"), "hsic_paper": ("HSIC 논문 식 (5)", WARM, "D")}
    for key, (lab, c, mk) in style.items():
        ys = [100 * S["alloc"][str(b)][key]["succ"] / N for b in budgets]
        ax.plot(budgets, ys, color=c, marker=mk, ms=4.5, lw=1.4, label=lab)
    ax.plot(budgets, [100 * S["alloc"][str(b)]["random"]["succ_mean"] / N for b in budgets],
            color=GREY, ls="--", marker="x", lw=1.2, label="무작위 할당 20회 평균")
    ub = [(2.5, "K2"), (3.5, "K3"), (4.5, "K4")]
    ax.plot([u[0] for u in ub], [100 * S["uniform"][u[1]]["succ"] / N for u in ub], color=INK, ls=":",
            marker="*", ms=7, lw=1.0, label="균등 K2 / K3 / K4")
    ax.axhline(100 * S["fp32_succ"] / N, color=INK, lw=0.8)
    ax.text(2.45, 100 * S["fp32_succ"] / N + 1.5, f"양자화 전 {100 * S['fp32_succ'] / N:.1f}%", fontsize=7.5)
    ax.set_xlim(2.35, 4.65)
    ax.set_ylim(0, 100)
    ax.set_xticks([2.5, 3.0, 3.5, 4.0, 4.5])
    ax.set_xlabel("평균 bpw (블록 척도 0.5 포함)", fontsize=9)
    ax.set_ylabel(f"폐루프 성공률 (%, 시드 3 x {N // 3}회)", fontsize=9)
    ax.set_title("1단계: 할당 점수만 바꿈 (2단계는 Fisher 가중 고정)", fontsize=9)
    ax.legend(fontsize=6.8, loc="lower right", frameon=False)
    spines(ax)

    ax = axes[1]
    modes = [("rtn", "최소·최대"), ("mse", "MSE"), ("magnitude", "크기 가중"), ("fisher", "Fisher x 크기")]
    x = np.arange(len(modes))
    for j, (n, c) in enumerate(((2, WARM), (3, ACC))):
        vals = [100 * S["stage2"][f"K{n}_{m}"]["succ"] / N for m, _ in modes]
        ax.bar(x + (j - 0.5) * 0.38, vals, width=0.36, color=c, label=f"균등 K{n} ({n + 0.5} bpw)")
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 0.5) * 0.38, v + 1.2, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x, [m[1] for m in modes], fontsize=7.8)
    ax.set_ylim(0, 100)
    ax.set_title("2단계: 블록 척도 선택 방식만 바꿈", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    spines(ax)
    finish(fig, "own_toy_alloc")


def main():
    plot_bpw_curve()
    plot_suite_diff()
    plot_compare_ci()
    plot_memory_ratio()
    plot_toy()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems:", BAD)


if __name__ == "__main__":
    main()
