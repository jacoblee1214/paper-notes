"""우리가 만든 그래프 여섯 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 수치와 우리 계산을 다시 그림).

own_latency_breakdown.png : 표 6의 단계별 지연(full 라운드, flash 라운드)과 과제 평균 지연
own_latency_mixture.png   : 표 2 스위트별 지연과 혼합식 FR·(flash) + (1 - FR)·(full)의 예측
own_libero_diff_ci.png    : 표 1 스위트별 성공률 차이(Torch-pi0 기준)와 95% 구간(스위트당 500회)
own_conveyor_ci.png       : 표 4 실로봇 성공 횟수와 Wilson 95% 구간(조건당 10회)
own_verifier_accept.png   : toy T1, 가우스 정책에서 초안 오차별 수락 확률(K = 2, δ = 0.15)
own_toy_conveyor.png      : toy T2, 동기 컨베이어 추종에서 실행 라운드당 지연과 추종 오차
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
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
from recompute import SUITES, T1, T2, T4, T4_COLS, T6  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3f8f4f"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_flash_conveyor_results.json").read_text(encoding="utf-8"))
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


def finish(fig, name):
    fig.tight_layout()
    check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_latency_breakdown():
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=170)
    bars = [("Torch full", T6["Torch-pi0"]["full"]), ("Triton full", T6["Triton-pi0"]["full"]),
            ("FLASH flash", T6["FLASH-pi0"]["flash"]), ("FLASH+Triton flash", T6["FLASH+Triton-pi0"]["flash"])]
    names = ["이미지 인코더", "VLM prefill / 초안", "행동 디노이즈 / 검증"]
    cols = [GREY, ACC, WARM]
    y = np.arange(len(bars))[::-1]
    for yi, (lab, parts) in zip(y, bars):
        left = 0.0
        for j, v in enumerate(parts):
            ax.barh(yi, v, left=left, color=cols[j], height=0.55, label=names[j] if yi == y[0] else None)
            left += v
        ax.text(left + 0.8, yi, f"{left:.1f} ms", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [b[0] for b in bars], fontsize=8.5)
    for lat, lab, c in ((34.9, "FLASH 과제 평균 34.9", WARM), (19.1, "FLASH+Triton 과제 평균 19.1", GREEN)):
        ax.axvline(lat, color=c, lw=1.0, ls="--")
    ax.text(34.9 + 0.5, 3.45, "FLASH 평균 34.9", fontsize=7.5, color=WARM, va="bottom")
    ax.text(19.1 + 0.5, 3.45, "FLASH+Triton 평균 19.1", fontsize=7.5, color=GREEN, va="bottom")
    ax.set_xlim(0, 68)
    ax.set_ylim(-0.6, 4.0)
    ax.set_xlabel("라운드 지연 (ms, RTX 4090D, 표 6)", fontsize=9)
    ax.set_title("표 6: flash 라운드의 60%는 이미지 인코더 (Triton 4.7 / 7.8 ms)", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    spines(ax)
    finish(fig, "own_latency_breakdown")


def plot_latency_mixture():
    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=170)
    for key, c, lab in (("FLASH", WARM, "FLASH (flash 17.9, full 58.0)"), ("+Tri", ACC, "FLASH+Triton (flash 7.8, full 39.7)")):
        rows = REC["V3_latency_mixture"][key]["rows"][:4]
        xs = [r_["lat_mix"] for r_ in rows]
        ys = [r_["lat_table"] for r_ in rows]
        ax.scatter(xs, ys, color=c, s=36, label=lab, zorder=3)
        off = {("FLASH", "Spatial"): (0.6, -1.3, "left"), ("FLASH", "Object"): (-0.6, 0.4, "right"),
               ("FLASH", "Goal"): (-0.6, 0.4, "right"), ("FLASH", "10"): (0.6, -0.4, "left")}
        for r_, xv, yv in zip(rows, xs, ys):
            dx, dy, ha = off.get((key, r_["suite"]), (0.6, -0.9 if r_["suite"] == "Goal" else 0.3, "left"))
            ax.text(xv + dx, yv + dy, r_["suite"], fontsize=7.5, color=c, ha=ha)
    ax.plot([8, 42], [8, 42], color=GREY, lw=0.8, ls="--")
    ax.text(40, 37.3, "y = x", fontsize=7.5, color=GREY, ha="right")
    ax.set_xlim(8, 42)
    ax.set_ylim(8, 42)
    ax.set_xlabel("혼합식 FR x flash + (1 - FR) x full (ms)", fontsize=9)
    ax.set_ylabel("표 2의 스위트 지연 (ms)", fontsize=9)
    ax.set_title("표 2: Triton은 0.2-1.5 ms 차이, Torch는 3.5-5.6 ms 차이 (10은 -1.7)", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    spines(ax)
    finish(fig, "own_latency_mixture")


def plot_libero_diff():
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=170)
    meths = [("Triton-pi0", GREY), ("FLASH-pi0", WARM), ("FLASH+Triton-pi0", ACC)]
    xs = np.arange(5)
    for j, (m, c) in enumerate(meths):
        d = REC["V7_table1_tests"][m]
        vals = [row["diff_pp"] for row in d["rows"]] + [d["pooled"]["diff_pp"]]
        lo = [row["newcombe95_pp"][0] for row in d["rows"]] + [d["pooled"]["newcombe95_pp"][0]]
        hi = [row["newcombe95_pp"][1] for row in d["rows"]] + [d["pooled"]["newcombe95_pp"][1]]
        xx = xs + (j - 1) * 0.22
        ax.errorbar(xx, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt="o", color=c,
                    ms=4, capsize=2.5, lw=1.1, label=m.replace("-pi0", "-π0"))
    ax.axhline(0, color=INK, lw=0.7)
    ax.axhline(-2, color=GREY, lw=0.7, ls=":")
    ax.text(4.45, -2.25, "-2 %p", fontsize=7.5, color=GREY, ha="right", va="top")
    ax.set_xticks(xs, ["Spatial", "Object", "Goal", "LIBERO-10", "합동 (2,000회)"], fontsize=8.5)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-7.5, 7.5)
    ax.set_ylabel("Torch-π0 대비 성공률 차이 (%p)", fontsize=9)
    ax.set_title("표 1: 차이는 모두 구간 안 (스위트당 500회, Newcombe 95%)", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=3)
    spines(ax)
    finish(fig, "own_libero_diff_ci")


def plot_conveyor():
    fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=170)
    meths = [("JAX-pi0", GREY, "JAX-π0"), ("Triton-pi0", WARM, "Triton-π0"), ("FLASH+Triton-pi0", ACC, "FLASH+Triton-π0")]
    cells = REC["V9_table4_realworld"]["cells"]
    xs = np.arange(6)
    from recompute import wilson
    for j, (m, c, lab) in enumerate(meths):
        ks = [v // 10 for v in T4[m]]
        lo = [wilson(k, 10)[0] * 10 for k in ks]
        hi = [wilson(k, 10)[1] * 10 for k in ks]
        xx = xs + (j - 1) * 0.24
        ax.errorbar(xx, ks, yerr=[np.array(ks) - np.array(lo), np.array(hi) - np.array(ks)], fmt="o", color=c, ms=4,
                    capsize=2.5, lw=1.1, label=lab)
    labels = [f"{s.split()[0]} m/min\n{'장난감 개' if o == 'toy dog' else '빗'}" for s, o in T4_COLS]
    ax.set_xticks(xs, labels, fontsize=8)
    for x, c in zip(xs, cells):
        ax.text(x, 10.6, f"p={c['fisher_vs_triton']:.2f}", fontsize=7, ha="center", color=INK)
    ax.set_ylim(-0.5, 11.5)
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylabel("성공 횟수 / 10 (Wilson 95%)", fontsize=9)
    ax.set_title("표 4: 칸별 FLASH+Triton 대 Triton Fisher p (위 숫자), 6칸 층화 MH p = 0.013", fontsize=9)
    ax.legend(fontsize=7.5, loc="center right", frameon=False)
    spines(ax)
    finish(fig, "own_conveyor_ci")


def plot_verifier():
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=170)
    cols = [INK, ACC, WARM, GREY]
    for row, c in zip(TOY["T1"]["rows"], cols):
        ax.plot(row["e"], row["p_accept_K2_mc"], color=c, lw=1.4, marker="o", ms=3,
                label=f"s = {row['s']} (δ/a = {row['delta_over_a_max']:.2f})")
    ax.axvline(0.15, color=GREY, lw=0.7, ls=":")
    ax.text(0.155, 0.05, "δ = 0.15", fontsize=7.5, color=GREY)
    ax.set_xlabel("초안 오차 e (정규화 단위, 6채널 RMS)", fontsize=9)
    ax.set_ylabel("수락 확률 (K = 2, t = 0.1, 0.05)", fontsize=9)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("toy T1: 정책 폭 s가 t보다 크면 검증이 느슨해진다 (가우스 정책)", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    spines(ax)
    finish(fig, "own_verifier_accept")


def plot_toy_conveyor():
    rows = TOY["T2"]["rows"]
    speeds = ["6 m/min", "8 m/min", "10 m/min", "13 m/min", "15 m/min"]
    sel = [("sync58", 0.03, 0, GREY, "동기 full 58.0 ms", "-"), ("sync39", 0.03, 0, WARM, "동기 full 39.7 ms", "-"),
           ("fresh", 0.03, 0, GREEN, "FLASH, 현재 문맥 검증 (s=0.03)", "-"),
           ("stale", 0.03, 0, ACC, "FLASH, 캐시 문맥 검증 (s=0.03)", "-"),
           ("stale", 0.3, 0, ACC, "FLASH, 캐시 문맥 검증 (s=0.3)", "--")]
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=170)
    for m, s, pf, c, lab, ls in sel:
        rr = [next(r_ for r_ in rows if r_["speed"] == sp and r_["method"] == m and r_["s"] == s and r_["pf"] == pf) for sp in speeds]
        axs[0].plot(range(5), [r_["lat_per_exec_round"] for r_ in rr], color=c, ls=ls, marker="o", ms=3, lw=1.3, label=lab)
        axs[1].plot(range(5), [r_["track_rms_cm"] for r_ in rr], color=c, ls=ls, marker="o", ms=3, lw=1.3, label=lab)
    for ax in axs:
        ax.set_xticks(range(5), [s.split()[0] for s in speeds], fontsize=8)
        ax.set_xlabel("벨트 속도 (m/min)", fontsize=9)
        spines(ax)
    axs[0].set_ylabel("실행 라운드당 지연 (ms)", fontsize=9)
    axs[0].set_ylim(0, 66)
    axs[1].set_ylabel("추종 오차 RMS (cm)", fontsize=9)
    axs[1].set_ylim(0, 2.0)
    axs[0].set_title("지연 (거부된 flash 시간 포함)", fontsize=9)
    axs[1].set_title("추종 오차 (물체에 3 cm 안으로 들어온 뒤)", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="lower center", frameon=False, ncol=3)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    check_layout(fig, "own_toy_conveyor")
    fig.savefig(FIG / "own_toy_conveyor.png")
    plt.close(fig)


def main():
    plot_latency_breakdown()
    plot_latency_mixture()
    plot_libero_diff()
    plot_conveyor()
    plot_verifier()
    plot_toy_conveyor()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems:", BAD)


if __name__ == "__main__":
    main()
