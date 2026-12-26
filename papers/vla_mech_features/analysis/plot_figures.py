"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 수치와 toy 결과를 다시 그림).

own_override_metrics.png : 표 3(tie band 조건부)과 표 10(tie 포함)의 override를 지표 이름과 함께
own_ur10e.png            : 표 5 UR10e의 비율과 Wilson 95% 구간, 옮긴 물체 시험 50/50
own_v1_v7.png            : v1과 v7 사이에 바뀐 대표 수치
own_toy_binding.png      : toy. 학습 위치 다양성에 따른 주입 결과와 주입 없는 물체 추적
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
INK, ACC, GREY, WARM, LIGHT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_injection_binding_results.json").read_text(encoding="utf-8"))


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
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    return len(out) + len(over)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_override_metrics():
    t10 = REC["V2_table10_wilson"]
    models = ["pi0.5", "OFT", "X-VLA", "SmolVLA", "GR00T"]
    keys = ["pi05", "OFT", "X-VLA", "SmolVLA", "GR00T"]
    cond = [99.6, 96.4, 99.8, 52.1, 57.0]
    incl = [t10[k]["rate"] for k in keys]
    lo = [t10[k]["paper_ci"][0] for k in keys]
    hi = [t10[k]["paper_ci"][1] for k in keys]
    metric = ["행동 코사인", "표10 행동 코사인\n(부록 K.1은 EEF 속도)", "EEF 속도", "회차 분류", "EEF 속도"]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=170)
    ax.bar(x - 0.19, cond, 0.36, color=ACC, label="표 3: tie band 조건부 (tau = 0.05)")
    ax.bar(x + 0.19, incl, 0.36, color=LIGHT, label="표 10: tie 포함 (Wilson 95%)")
    ax.errorbar(x + 0.19, incl, yerr=[np.array(incl) - lo, np.array(hi) - incl], fmt="none", ecolor=INK, lw=0.9, capsize=3)
    ax.plot([2 + 0.19], [39.5], "D", color=WARM, ms=5, label="X-VLA 행동 코사인 tie 포함 39.5% (부록 H)")
    for xi, c, i in zip(x, cond, incl):
        ax.text(xi - 0.19, c + 1.5, f"{c:.1f}", ha="center", fontsize=7.5)
        ax.text(xi + 0.19, i + 4.5, f"{i:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{m}\n{t}" for m, t in zip(models, metric)], fontsize=7.6)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("override (%)", fontsize=9)
    ax.axhline(50, color=GREY, ls=":", lw=0.9)
    ax.text(4.62, 51.5, "반반", fontsize=7.5, color=GREY, ha="right")
    ax.legend(fontsize=7.5, loc="upper right", ncol=1, frameon=False, bbox_to_anchor=(1.0, 1.02))
    ax.set_title("같은 교차 과제 주입도 지표와 tie 처리에 따라 6.7–99.8%로 달라집니다", fontsize=9.5)
    clean(ax)
    fig.tight_layout()
    n = check_layout(fig, "own_override_metrics")
    fig.savefig(FIG / "own_override_metrics.png")
    plt.close(fig)
    return n


def plot_ur10e():
    c = REC["V1_table5_ur10e"]["cells"]
    rows = [("blocks_under_plushie", "블록 프로그램 → 인형 지시"), ("plushie_under_blocks", "인형 프로그램 → 블록 지시")]
    conds = [("directed", "지시 주입", ACC), ("no_injection", "주입 없음", GREY), ("random", "같은 노름 무작위", WARM)]
    fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=170)
    for gi, (key, lab) in enumerate(rows):
        for ci, (ck, cl, col) in enumerate(conds):
            v = c[f"{key}/{ck}"]
            xpos = gi * 4 + ci
            p, l, h = v["wilson"]
            ax.bar(xpos, p, 0.8, color=col, label=cl if gi == 0 else None)
            ax.errorbar(xpos, p, yerr=[[p - l], [h - p]], fmt="none", ecolor=INK, lw=0.9, capsize=3)
            ax.text(xpos, h + 3, f"{v['k']}/{v['n']}", ha="center", fontsize=7.5)
    d = REC["V1_table5_ur10e"]["displaced_50_of_50"]["wilson"]
    ax.bar(8, d[0], 0.8, color="#6c8fbf", label="옮긴 물체 시험(주입)")
    ax.errorbar(8, d[0], yerr=[[d[0] - d[1]], [0]], fmt="none", ecolor=INK, lw=0.9, capsize=3)
    ax.text(8, 103, "50/50", ha="center", fontsize=7.5)
    ax.set_xticks([1, 5, 8], [rows[0][1], rows[1][1], "기록 좌표로 감"], fontsize=8)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("원천 과제로 분류된 비율 (%)", fontsize=9)
    p = REC["V1_table5_ur10e"]["tests"]["asymmetry: 26/26 vs 18/26"]["fisher_p"]
    ax.set_title(f"UR10e 표 5와 Wilson 95% 구간. 두 방향 차이 26/26 대 18/26은 Fisher p = {p:.4f}", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(1.0, 1.0))
    clean(ax)
    fig.tight_layout()
    n = check_layout(fig, "own_ur10e")
    fig.savefig(FIG / "own_ur10e.png")
    plt.close(fig)
    return n


def plot_v1_v7():
    items = [("pi0.5 null prompt, object 성공", 77.0, 31.6), ("pi0.5 null prompt, goal 성공", 80.0, 5.8),
             ("OFT 교차 과제 override (대표값)", 77.9, 96.4), ("SmolVLA expert 경로 override", 15.8, 78.6),
             ("SmolVLA VLM 경로 override", 9.0, 25.6), ("X-VLA per-token SAE 롤아웃", 95.0, 50.6),
             ("X-VLA mean-pool SAE 롤아웃", 97.0, 80.4)]
    y = np.arange(len(items))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=170)
    for yi, (lab, a, b) in zip(y, items):
        ax.plot([a, b], [yi, yi], color=GREY, lw=1.2, zorder=1)
        ax.plot([a], [yi], "o", color=LIGHT, ms=7, zorder=2, label="v1 (2026-03)" if yi == y[0] else None)
        ax.plot([b], [yi], "o", color=ACC, ms=7, zorder=3, label="v7 (2026-11)" if yi == y[0] else None)
        off = 3.5
        ax.text(a + (off if a > b else -off), yi + 0.28, f"{a:.1f}", fontsize=7.2, ha="left" if a > b else "right", color=GREY)
        ax.text(b + (-off if a > b else off), yi + 0.28, f"{b:.1f}", fontsize=7.2, ha="right" if a > b else "left", color=ACC)
    ax.set_yticks(y, [i[0] for i in items], fontsize=8)
    ax.set_xlim(-8, 112)
    ax.set_ylim(-0.7, len(items) - 0.2)
    ax.set_xlabel("% (X-VLA v1 값은 범위 92–98, 94–100의 가운데)", fontsize=8.5)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.set_title("v1과 v7 사이에 크게 바뀐 수치 (조건과 지표도 함께 바뀐 항목 포함)", fontsize=9.5)
    clean(ax)
    fig.tight_layout()
    n = check_layout(fig, "own_v1_v7")
    fig.savefig(FIG / "own_v1_v7.png")
    plt.close(fig)
    return n


def plot_toy():
    S = TOY["config"]["sigmas"]
    get = lambda var, cond, lab: [TOY["summary"][f"{var}/sigma={s}"][cond][lab][0] for s in S]
    xs = np.arange(len(S))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=170, sharey=True)
    ax = axes[0]
    ax.plot(xs, get("reentry", "no_injection_taskA_displaced", "object_now"), "-o", color=ACC, ms=4, label="주입 없음: 옮긴 물체로 감")
    ax.plot(xs, get("reentry", "no_injection_taskA_displaced", "recorded_coord"), "--o", color=GREY, ms=4, label="주입 없음: 원래 자리로 감")
    ax.plot(xs, get("reentry", "no_injection_taskA_displaced", "cos_override"), ":s", color=WARM, ms=4, label="주입 없음인데 코사인 override")
    ax.set_title("주입 없는 정책 (장면 재입력형)", fontsize=9)
    ax.set_ylabel("비율 (%)", fontsize=9)
    ax = axes[1]
    ax.plot(xs, get("reentry", "inject_L3", "recorded_coord"), "-o", color=INK, ms=4, label="마지막 층 주입: 기록 좌표")
    ax.plot(xs, get("bottleneck", "inject_L1", "recorded_coord"), "--^", color=GREY, ms=4, label="병목형 가운데 층: 기록 좌표")
    ax.plot(xs, get("reentry", "inject_L0", "recorded_coord"), "-o", color=ACC, ms=4, label="재입력형 첫 층: 기록 좌표")
    ax.plot(xs, get("reentry", "random_L3", "cos_override"), ":s", color=WARM, ms=4, label="무작위 방향: 코사인 override")
    ax.set_title("주입 (과제 A 상태를 과제 B 장면에)", fontsize=9)
    for ax in axes:
        ax.set_xticks(xs, [str(s) for s in S], fontsize=8)
        ax.set_xlabel("학습 위치 다양성 sigma", fontsize=8.5)
        ax.set_ylim(-5, 150)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.legend(fontsize=7, loc="upper left", frameon=False)
        clean(ax)
    fig.suptitle("toy: 상태를 통째로 덮으면 물체를 따라가는 정책도 기록 좌표로 갑니다 (시드 3 × 240회)", fontsize=9.5)
    fig.tight_layout()
    n = check_layout(fig, "own_toy_binding")
    fig.savefig(FIG / "own_toy_binding.png")
    plt.close(fig)
    return n


def main():
    total = plot_override_metrics() + plot_ur10e() + plot_v1_v7() + plot_toy()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems total:", total)


if __name__ == "__main__":
    main()
