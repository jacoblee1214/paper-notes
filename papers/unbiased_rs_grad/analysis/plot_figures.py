"""우리가 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_step_bias.png     : 토이 T1-T2. 계단 + sin 함수에서 세 추정량의 평균과 분산 (x/σ에 따라)
own_bounce.png        : 토이 T4. 튀는 공 세 접촉 모형의 f(h)와 추정량의 편향·분산
own_variance_N.png    : CFoBG/FoBG 분산비의 N 의존성. 1차원 선행 차수 7/3 + 4/(N-1), 토이, 그림 9 판독 값과 a + b/(N-1) 맞춤
own_sigma_auc.png     : 그림 8 판독 값의 ZoBG/CFoBG 분산비(σ별)와 표 1 AUC 비, 표 1 AUC를 그림 8 적분값으로 나눈 비
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서, 그리스 문자는 DejaVu Sans로 보충)
"""
import json
import logging
import warnings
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


plt.rcParams["font.family"] = [korean_font(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#2f8a4c"
COL = {"ZoBG": WARM, "FoBG": GREY, "CFoBG": ACC, "KnownJump": GREEN}
GLYPH_WARN = []


class _GlyphLog(logging.Handler):
    def emit(self, record):
        msg = record.getMessage()
        if "glyph" in msg.lower():
            GLYPH_WARN.append(msg)


logging.getLogger("matplotlib").addHandler(_GlyphLog())


def ascii_log(ax, which, exps):
    """로그 축 눈금 글자를 ASCII로 쓴다(mathtext의 U+2212 빼기 기호는 Apple SD Gothic Neo에 없다)."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

    def lab(k):
        return {-1: "0.1", 0: "1", 1: "10", -2: "0.01"}.get(k, f"1e{k}")
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_locator(FixedLocator([10.0 ** k for k in exps]))
    axis.set_major_formatter(FixedFormatter([lab(k) for k in exps]))
    axis.set_minor_formatter(NullFormatter())


def load(name):
    return json.loads((ANA / name).read_text(encoding="utf-8"))


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        fig.canvas.draw()
    for w in wlist:
        if "Glyph" in str(w.message) or "missing" in str(w.message):
            GLYPH_WARN.append(f"{name}: {w.message}")
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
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
    return not out and not over


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_step():
    d = load("toy_step_results.json")
    cases = [c for c in d["t1_t2_1d"]["cases"] if c["f"] == "sin(2x)+H(x)" and c["sigma"] == 0.1 and c["N"] == 4]
    xs = np.array([c["x_over_sigma"] for c in cases])
    sig = 0.1
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=170)
    ax = axes[0]
    xx = np.linspace(-0.2, 3.3, 300)
    phi = np.exp(-0.5 * xx ** 2) / np.sqrt(2 * np.pi)
    smooth = 2 * np.cos(2 * xx * sig) * np.exp(-2 * sig ** 2)
    ax.plot(xx, smooth + phi / sig, color=INK, lw=1.6, label="참값 (평활 기울기)")
    ax.plot(xx, smooth, color=GREY, lw=1.2, ls="--", label="FoBG 기댓값 (불연속 항 빠짐)")
    for k, off in (("ZoBG_anti", -0.06), ("FoBG_anti", 0.0), ("CFoBG", 0.06)):
        m = np.array([c["stats"][k]["mean"] for c in cases])
        s = np.sqrt([c["stats"][k]["var"] for c in cases])
        ax.errorbar(xs + off, m, yerr=s, fmt="o", ms=3.5, color=COL[k.split("_")[0]], capsize=2, lw=1, label=f"{k.split('_')[0]} 평균 ± 표준편차 (N = 4)")
    ax.set_xlabel("불연속점에서 떨어진 거리 x/σ (σ = 0.1)", fontsize=9)
    ax.set_ylabel("기울기 추정값", fontsize=9)
    ax.set_title("f(x) = sin 2x + 1{x > 0}: FoBG만 계단의 기여를 놓친다", fontsize=9.5)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    ax.set_ylim(-1.0, 9.2)
    clean(ax)
    ax = axes[1]
    for k in ("ZoBG_anti", "CFoBG", "FoBG_anti"):
        v = np.array([c["stats"][k]["var"] for c in cases])
        ax.semilogy(xs, v, "o-", color=COL[k.split("_")[0]], ms=3.5, lw=1.2, label=k.split("_")[0])
    kap = d["kappa"]["1"]
    ax.axhline(kap / (4 * sig ** 2), color=INK, lw=0.8, ls=":")
    ax.text(1.55, kap / (4 * sig ** 2) * 1.35, "명제 3의 극한 κ1 J²/(N σ²)", fontsize=7.5, color=INK)
    ascii_log(ax, "y", [-4, -3, -2, -1, 0, 1, 2])
    ax.set_xlabel("x/σ (σ = 0.1, N = 4, 반복 20,000번)", fontsize=9)
    ax.set_ylabel("분산", fontsize=9)
    ax.set_title("불연속 근처에서는 ZoBG와 CFoBG가 비슷하다", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_step_bias")
    fig.savefig(FIG / "own_step_bias.png")
    plt.close(fig)


def plot_bounce():
    d = load("toy_bounce_results.json")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), dpi=170, gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axes[0]
    names = {"exact": ("정확한 해", INK), "reflect": ("반사 규칙 (dt = 0.01)", WARM), "penalty": ("침투 비례 힘", ACC)}
    for m, (lab, c) in names.items():
        cv = d["curves"][m]
        ax.plot(cv["h"], cv["f"], color=c, lw=1.1, label=lab)
    ax.set_xlabel("놓는 높이 h", fontsize=9)
    ax.set_ylabel("1초 뒤 높이 y_T", fontsize=9)
    ax.set_title("같은 공, 세 적분 규칙", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.set_ylim(-0.05, 1.45)
    clean(ax)
    sel = [c for c in d["cases"] if c["h"] == 1.0 and c["sigma"] == 0.03 and c["N"] == 4]
    xs = np.arange(3)
    wdt = 0.26
    for j, k in enumerate(("ZoBG", "FoBG", "CFoBG")):
        b = [next(c for c in sel if c["model"] == m)[k]["bias"] for m in names]
        v = [next(c for c in sel if c["model"] == m)[k]["var"] for m in names]
        axes[1].bar(xs + (j - 1) * wdt, b, width=wdt, color=COL[k], label=k)
        axes[2].bar(xs + (j - 1) * wdt, np.maximum(v, 1e-9), width=wdt, color=COL[k], label=k)
    for ax, ttl, yl in ((axes[1], "편향 (h = 1, σ = 0.03, N = 4)", "추정값 평균 - 참값"),
                        (axes[2], "분산 (같은 조건, 1e-9 아래는 1e-9로 표시)", "분산")):
        ax.set_xticks(xs, ["정확", "반사", "침투 힘"], fontsize=8.5)
        ax.set_title(ttl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        clean(ax)
    axes[1].axhline(0, color=INK, lw=0.7)
    axes[1].legend(fontsize=7.5, loc="lower left", frameon=False)
    axes[1].set_ylim(-2.6, 0.5)
    axes[2].set_yscale("log")
    axes[2].set_ylim(1e-9, 30)
    ascii_log(axes[2], "y", [-9, -7, -5, -3, -1, 1])
    fig.tight_layout()
    check_layout(fig, "own_bounce")
    fig.savefig(FIG / "own_bounce.png")
    plt.close(fig)


def plot_variance_N():
    st = load("toy_step_results.json")
    fr = load("figure_read_results.json")["summary"]["F9_fig9"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=170)
    NN = np.linspace(2, 32, 200)
    ax.plot(NN, 7 / 3 + 4 / (NN - 1), color=INK, lw=1.4, label="1차원 선행 차수 7/3 + 4/(N-1) (03 §4)")
    far = [r for r in st["t1_t2_1d"]["far_x1"] if r["sigma"] == 0.02]
    ax.plot([r["N"] for r in far], [r["ratio_CFoBG_over_FoBG"] for r in far], "s", color=GREY, ms=4.5,
            label="토이 T2 (sin, σ = 0.02, 반복 20,000번)")
    for k, lab, c in (("fig9_jump", "그림 9 Jump (그림 판독 값)", ACC), ("fig9_land_jump", "그림 9 Land & Jump (그림 판독 값)", WARM)):
        o = fr[k]
        ax.plot(o["N"], o["ratio_CFoBG_over_FoBG"], "o", color=c, ms=5, label=lab)
        a, b = o["fit_ratio_a_plus_b_over_Nm1"]["a"], o["fit_ratio_a_plus_b_over_Nm1"]["b"]
        ax.plot(NN, a + b / (NN - 1), color=c, lw=0.9, ls="--")
    o = fr["fig9_jump"]["fit_ratio_a_plus_b_over_Nm1"]
    ax.text(12.5, 1.95, f"그림 9 맞춤: {o['a']:.2f} + {o['b']:.2f}/(N-1)", fontsize=8, color=ACC)
    ax.axhline(1, color=GREY, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("반대 표본 쌍 수 N", fontsize=9)
    ax.set_ylabel("Var(CFoBG) / Var(FoBG)", fontsize=9)
    ax.set_title("한 개 뺀 평균 때문에 작은 N에서 CFoBG 분산이 FoBG의 2-6배", fontsize=9.5)
    ax.legend(fontsize=7.3, loc="upper right", frameon=False)
    ax.set_ylim(0.8, 7.2)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_variance_N")
    fig.savefig(FIG / "own_variance_N.png")
    plt.close(fig)


def plot_sigma_auc():
    fr = load("figure_read_results.json")["summary"]["F8_fig8_table1_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=170, gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for k, lab, c, tab in (("fig8_jump", "Jump", ACC, 9.05 / 2.6e-3), ("fig8_land_jump", "Land & Jump", WARM, 16 / 1.8e-3)):
        o = fr[k]
        n = len(o["ratio_ZoBG_over_CFoBG"])
        ax.loglog(o["ZoBG"]["sigma"][:n], o["ratio_ZoBG_over_CFoBG"], "o-", color=c, ms=3.5, lw=1.1, label=f"{lab}: 그림 8 σ별 비 (그림 판독 값)")
        ax.axhline(tab, color=c, lw=0.9, ls="--")
        ax.text(0.15, tab * 1.25, f"표 1 AUC 비 {tab:,.0f}", fontsize=7.5, color=c)
    ax.invert_xaxis()
    ax.set_xlabel("σ (오른쪽으로 갈수록 작음, 담금질 순서)", fontsize=9)
    ax.set_ylabel("Var(ZoBG) / Var(CFoBG)", fontsize=9)
    ax.set_title("호퍼: 분산비는 σ가 작아질수록 커진다 (N = 4)", fontsize=9.5)
    ax.legend(fontsize=7.3, loc="upper left", frameon=False)
    ax.set_ylim(1e3, 1e9)
    ascii_log(ax, "y", [3, 4, 5, 6, 7, 8, 9])
    ascii_log(ax, "x", [-2, -1])
    clean(ax)
    ax = axes[1]
    est = ["ZoBG", "FoBG", "CFoBG"]
    xs = np.arange(3)
    for j, (k, lab, c) in enumerate((("fig8_jump", "Jump", ACC), ("fig8_land_jump", "Land & Jump", WARM))):
        vals = [fr[k][e]["table1_over_trapz_log10"] for e in est]
        ax.bar(xs + (j - 0.5) * 0.36, vals, width=0.36, color=c, label=lab)
        for x, v in zip(xs + (j - 0.5) * 0.36, vals):
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.text(1.55, 0.93, "같으면 1", fontsize=7.5, color=INK)
    ax.set_xticks(xs, est, fontsize=8.5)
    ax.set_ylabel("표 1 AUC / 그림 8 사다리꼴 적분 (log10 σ)", fontsize=8.5)
    ax.set_title("표 1의 AUC는 그림 8 곡선의 적분과 다르다", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.set_ylim(0, 1.12)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_sigma_auc")
    fig.savefig(FIG / "own_sigma_auc.png")
    plt.close(fig)


def main():
    plot_step()
    plot_bounce()
    plot_variance_N()
    plot_sigma_auc()
    print("glyph warnings:", len(GLYPH_WARN), GLYPH_WARN[:5])
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
