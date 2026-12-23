"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않고 논문 표 수치·재계산·toy 결과로 다시 그림).

own_main_tasks.png    : 표 1·2, 과제 8개 성공률과 METIS·GR00T N1.5의 Wilson 95% 구간(시행 20회)
own_mixture.png       : 표 9 비율과 공식 저장소 "egoatlas" 혼합(가중치 x 프레임 수)의 실효 비율
own_toy_alignment.png : toy 1, 사람-로봇 좌표계 회전 오차와 로봇 소량 미세조정 뒤 상대 MSE
own_toy_rq.png        : toy 2, RQ 코드북 크기·단계 수·토큰 수와 손끝 궤적 복원 상대 MSE
실행: python3 analysis/plot_figures.py   (numpy, matplotlib. recompute/toy 결과 JSON 필요)
한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서. 빼기 기호는 ASCII '-'만 쓴다.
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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402


class GlyphLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        m = record.getMessage()
        if "glyph" in m.lower():
            self.msgs.append(m)


GLYPH_LOG = GlyphLog()
logging.getLogger("matplotlib").addHandler(GLYPH_LOG)

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TA = json.loads((ANA / "toy_alignment_results.json").read_text(encoding="utf-8"))
TR = json.loads((ANA / "toy_rq_tokens_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, LIGHT, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#6c8fbf", "#4f8a4b"
PROBLEMS = []


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다."""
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
    if out or over:
        PROBLEMS.append(name)


def save(fig, name):
    GLYPH_LOG.msgs.clear()
    fig.tight_layout()
    check_layout(fig, name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig.savefig(FIG / f"{name}.png")
    glyph = [str(x.message) for x in w if "glyph" in str(x.message).lower()] + list(GLYPH_LOG.msgs)
    if glyph:
        PROBLEMS.append(f"{name}: 글리프 경고 {len(glyph)}건 {glyph[:2]}")
    plt.close(fig)


def logfmt(ax, ticks):
    """로그 축 눈금을 '0.001'처럼 ASCII 글자로 쓴다(mathtext의 U+2212를 피함)."""
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("\u2212", "-")))
    ax.yaxis.set_minor_formatter(NullFormatter())


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def plot_main_tasks():
    tasks = ["Pick and\nPlace", "Close\nLaptop", "Open\nDrawer", "Grasp Two\nDrinks", "Put\nCola", "Drawer\n+Bread",
             "Pour\nDrinks", "Water\nFlowers"]
    T1 = {"ACT": [35, 65, 95, 25, 50, 5], "OpenVLA-OFT": [50, 80, 10, 40, 55, 0], "pi0.5": [60, 85, 70, 65, 75, 60],
          "GR00T N1.5": [70, 80, 80, 65, 70, 70], "METIS": [85, 95, 90, 75, 70, 75]}
    T2 = {"pi0.5": [40, 15], "GR00T N1.5": [60, 50], "METIS": [80, 60]}
    style = {"ACT": (GREY, "s", -0.3), "OpenVLA-OFT": (LIGHT, "^", -0.15), "pi0.5": (GREEN, "D", 0.0),
             "GR00T N1.5": (WARM, "o", 0.15), "METIS": (ACC, "o", 0.3)}
    fig, ax = plt.subplots(figsize=(10.0, 4.3), dpi=170)
    for m, (c, mk, off) in style.items():
        vals = T1[m] + (T2[m] if m in T2 else [np.nan, np.nan])
        x = np.arange(8) + off
        ax.scatter(x, vals, color=c, marker=mk, s=26, label=m, zorder=3)
        if m in ("METIS", "GR00T N1.5"):
            for xi, v in zip(x, vals):
                if np.isnan(v):
                    continue
                lo, hi = wilson(round(v / 5), 20)
                ax.plot([xi, xi], [lo, hi], color=c, lw=1.1, alpha=0.8, zorder=2)
    ax.axvline(5.5, color=GREY, lw=0.8, ls=":")
    ax.text(5.6, 3, "표 2 (ACT, OpenVLA-OFT 없음)", fontsize=7, color=GREY, va="bottom")
    ax.set_xticks(range(8), tasks, fontsize=7.2)
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("성공률 (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    av = REC["table1_2_averages"]["avg_sr_6tasks"]
    ax.set_title(f"과제별 성공률 (세로줄 = Wilson 95% 구간, 시행 20회). 6과제 평균 METIS {av['METIS']:.1f}%, GR00T {av['GR00T N1.5']:.1f}%",
                 fontsize=8.8)
    ax.legend(fontsize=7.2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5)
    spines(ax)
    save(fig, "own_main_tasks")


def plot_mixture():
    t9 = {"H2O": 0.8, "OakInk": 1.9, "PH2D": 5.4, "ARCTIC": 2.8, "EgoDex": 40.3, "HoloAssist": 10.6, "ActionNet": 13.4, "Ours": 25.4}
    rep = REC["table9_vs_repo"]["repo_effective_share_pct"]
    ren = REC["table9_vs_repo"]["table9_renormalized_over_repo_sources_pct"]
    names = ["EgoDex", "Ours", "ActionNet", "HoloAssist", "PH2D", "ARCTIC", "OakInk", "H2O"]
    lab = {"Ours": "자체 수집"}
    fig, ax = plt.subplots(figsize=(9.2, 4.0), dpi=170)
    x = np.arange(len(names))
    w = 0.27
    ax.bar(x - w, [t9[n] for n in names], width=w, color=GREY, label="표 9 비율")
    ax.bar(x, [ren.get(n, 0) for n in names], width=w, color=LIGHT, label="표 9를 저장소에 있는 6개로 다시 나눈 비율")
    ax.bar(x + w, [rep.get(n, 0) for n in names], width=w, color=ACC, label="저장소 혼합의 실효 비율 (가중치 x 프레임 수)")
    for i, n in enumerate(names):
        if n not in rep:
            ax.text(i + w, 1.5, "없음", ha="center", va="bottom", fontsize=7, color=WARM)
    ax.set_xticks(x, [lab.get(n, n) for n in names], fontsize=7.5)
    ax.set_ylim(0, 75)
    ax.set_ylabel("사전학습 표본 비율 (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    d = REC["table9_vs_repo"]["max_abs_diff_pp"]
    ax.set_title(f"표 9 합계 {REC['table9_vs_repo']['table9_sum_pct']}%. 저장소 6개 원천은 다시 나눈 표 9와 최대 {d}%p 차이", fontsize=8.8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    spines(ax)
    save(fig, "own_mixture")


def plot_toy_alignment():
    S = TA["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), dpi=170)
    cols = {10: ACC, 30: GREEN, 100: WARM}
    for ax, rho, title in [(axes[0], 0.0, "사전학습 = 사람 자료만"), (axes[1], 0.134, "사전학습에 로봇 13.4% 섞음 (표 9 ActionNet 비율)")]:
        for n, c in cols.items():
            rows = sorted([r for r in S if r["rho_robot_in_pretrain"] == rho and r["scale"] == 1.0 and r["n_ft"] == n],
                          key=lambda r: r["theta_deg"])
            th = [r["theta_deg"] for r in rows]
            m = [r["rel_mse_mean"] for r in rows]
            lo = [r["rel_mse_ci95"][0] for r in rows]
            hi = [r["rel_mse_ci95"][1] for r in rows]
            ax.plot(th, m, color=c, marker="o", ms=3.5, lw=1.4, label=f"로봇 미세조정 {n}개")
            ax.fill_between(th, lo, hi, color=c, alpha=0.15, lw=0)
            rows2 = sorted([r for r in S if r["rho_robot_in_pretrain"] == rho and r["scale"] == 1.2 and r["n_ft"] == n],
                           key=lambda r: r["theta_deg"])
            ax.plot([r["theta_deg"] for r in rows2], [r["rel_mse_mean"] for r in rows2], color=c, lw=0.9, ls="--")
        ax.axhline(1.0, color=INK, lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 4)
        logfmt(ax, [1e-4, 1e-3, 1e-2, 0.1, 1])
        ax.set_xticks([0, 20, 45, 60, 90, 120])
        ax.set_xlabel("사람 손끝 좌표계 회전 오차 (도)", fontsize=8)
        ax.set_title(title, fontsize=8.6)
        ax.tick_params(labelsize=7)
        spines(ax)
    axes[0].set_ylabel("시험 MSE / 사전학습 없음 MSE", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("toy 1 (시드 20개): 실선 = 크기 오차 없음, 파선 = 손 크기 1.2배 오차, 점선 위 = 사전학습이 오히려 손해", fontsize=8.8)
    save(fig, "own_toy_alignment")


def plot_toy_rq():
    rows = TR["rows"]
    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=170)
    cols = {16: GREY, 64: LIGHT, 256: GREEN, 512: ACC}
    for K, c in cols.items():
        rr = sorted([r for r in rows if r["K"] == K and r["M"] == 2 and r["layout"] == "physical"], key=lambda r: r["L"])
        ax.plot([r["tokens"] for r in rr], [r["rel_mse_mean"] for r in rr], color=c, marker="o", ms=4, lw=1.4,
                label=f"코드북 K={K} (L=1,2,3)")
    for r in rows:
        if r["layout"] == "physical" and r["M"] != 2:
            ax.scatter([r["tokens"]], [r["rel_mse_mean"]], marker="s", s=30, color=WARM, zorder=4)
            ax.annotate(f"M={r['M']}, L=2", (r["tokens"], r["rel_mse_mean"]), xytext=(6, 4), textcoords="offset points",
                        fontsize=7, color=WARM)
    rep = [r for r in rows if r["layout"] == "repo_reshape" and r["K"] == 512 and r["L"] == 2][0]
    ax.scatter([rep["tokens"]], [rep["rel_mse_mean"]], marker="x", s=40, color=INK, zorder=5,
               label="코드의 축 순서로 묶음 (K=512, L=2)")
    ax.set_yscale("log")
    logfmt(ax, [0.03, 0.1, 0.3])
    ax.set_xticks([20, 40, 60, 80])
    ax.set_xlabel("손 동작 토큰 수 (= 시간 창 M x 손끝 10 x RQ 단계 L)", fontsize=8)
    ax.set_ylabel("복원 상대 MSE", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("toy 2 (시드 3개): 논문 설정 M=2, L=2, K=512는 토큰 40개", fontsize=8.8)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    spines(ax)
    save(fig, "own_toy_rq")


if __name__ == "__main__":
    plot_main_tasks()
    plot_mixture()
    plot_toy_alignment()
    plot_toy_rq()
    print("문제:", PROBLEMS if PROBLEMS else "없음")
