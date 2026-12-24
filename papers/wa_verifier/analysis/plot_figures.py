"""직접 그린 그래프 여섯 장을 report/figures/에 저장한다 (논문 그림을 쓰지 않고 논문 수치·재계산·toy 결과를 다시 그림).

own_sample_efficiency.png : 그림 5 판독 값으로 잰 "같은 오차에 닿는 데 기준선이 쓴 샘플 / Ours 샘플"
own_improvement_defs.png  : 그림 7(분포 안)과 그림 6(물체·상호작용 이동)의 하류 보상 향상률을 정의별로 계산
own_table1_diff.png       : 표 1의 Ours 대 Vanilla IDM, Ours 대 IDM이 아닌 최선 기준선 차이와 Welch 95% 구간 (시드 3 가정)
own_toy_auroc.png         : toy B의 AUROC (방해 차원 수 du, 잡음 sigma_u, n=1600)
own_toy_contact.png       : toy B의 상위 20% 후보 가운데 접촉 전이 비율 (참 오차, WAV, 앙상블)
own_stoch_factor.png      : 명제 3.1의 확률성 항을 등방 잡음과 방해 차원 잡음에서 계산
실행: python3 analysis/plot_figures.py   (numpy, scipy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy import stats  # noqa: E402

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
INK, ACC, GREY, WARM, GREEN, PURP = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3f8f4f", "#7a4fa0"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_wav_ranking_results.json").read_text(encoding="utf-8"))
TASKS = ["Can", "Lift", "Square", "PokeCube", "PullCube", "LiftPeg"]
LAYOUT = {}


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
    LAYOUT[name] = dict(texts=len(boxes), out=len(out), overlap=len(over))
    return not out and not over


def finish(fig, name):
    for ax in fig.axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def plot_sample_efficiency():
    eff = REC["sample_efficiency"]
    bases = ["RND", "Uncertainty", "Progress", "Vanilla IDM"]
    cols = [GREY, GREEN, WARM, PURP]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=170, sharey=True)
    for ax, n0 in zip(axes, [200, 400]):
        x = np.arange(len(TASKS))
        w = 0.2
        for k, (b, c) in enumerate(zip(bases, cols)):
            vals = []
            for t in TASKS:
                e = [r for r in eff if r["task"] == t and r["baseline"] == b and r["n0"] == n0][0]
                vals.append(e["ratio"] if e["ratio"] is not None else np.nan)
            vals = np.array(vals)
            ax.bar(x + (k - 1.5) * w, np.nan_to_num(vals, nan=0), width=w, color=c, label=b)
            for xi, v in zip(x + (k - 1.5) * w, vals):
                if np.isnan(v):
                    ax.text(xi, 0.08, ">", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axhline(2.0, color=INK, lw=0.9, ls="--")
        ax.text(len(TASKS) - 0.45, 2.04, "2배", fontsize=8, color=INK, ha="right", va="bottom")
        ax.set_xticks(x, TASKS, fontsize=8)
        ax.set_title(f"Ours가 {n0}개에서 낸 오차에 닿는 데 필요한 샘플 비", fontsize=9)
        ax.set_ylim(0, 3.0)
    axes[0].set_ylabel("기준선 샘플 / Ours 샘플", fontsize=9)
    axes[1].legend(fontsize=7.5, loc="upper left", ncol=2, frameon=False)
    fig.text(0.5, 0.01, "그림 5 판독 값, 200-1000 사이 선형 보간. '>'는 1000까지 닿지 못함", ha="center", fontsize=7.5, color=GREY)
    fig.subplots_adjust(bottom=0.2)
    finish(fig, "own_sample_efficiency")


def plot_improvement_defs():
    d7 = REC["fig7_improvement_defs"]
    f6 = REC["fig6"]["Objects & Interactions"]
    rows = [
        ("그림 7 · 최강 기준선(Vanilla IDM) 대비, 과제 평균", d7["mean_ratio_vs_strongest(incl. Vanilla IDM)"]),
        ("그림 7 · IDM 아닌 최강 기준선 대비, 과제 평균", d7["mean_ratio_vs_strongest_nonIDM"]),
        ("그림 7 · Uncertainty 대비, 과제 평균", d7["mean_ratio_vs_uncertainty"]),
        ("그림 7 · 기준선 넷 평균 대비, 과제 평균", d7["mean_ratio_vs_baseline_mean"]),
        ("그림 6 물체·상호작용 · Vanilla IDM 대비", f6["Vanilla IDM"]["reward_gain_rel"]),
        ("그림 6 물체·상호작용 · Progress 대비", f6["Progress"]["reward_gain_rel"]),
        ("그림 6 물체·상호작용 · Uncertainty 대비", f6["Uncertainty"]["reward_gain_rel"]),
        ("그림 6 물체·상호작용 · 기준선 넷 평균 대비", f6["vs_baseline_mean_reward_rel"]),
        ("그림 6 물체·상호작용 · Random 대비", f6["Random"]["reward_gain_rel"]),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=170)
    y = np.arange(len(rows))[::-1]
    vals = [100 * v for _, v in rows]
    ax.barh(y, vals, color=[ACC] * 4 + [WARM] * 5, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=INK)
    ax.axvline(18, color=GREY, lw=0.9, ls="--")
    ax.axvline(22, color=INK, lw=0.9, ls="--")
    ax.text(18, len(rows) - 0.35, "v1 18%", fontsize=7.5, ha="right", color=GREY)
    ax.text(22.4, len(rows) - 0.35, "v2 22%", fontsize=7.5, ha="left", color=INK)
    ax.set_yticks(y, [r for r, _ in rows], fontsize=8)
    ax.set_xlabel("Ours의 하류 보상 상대 향상 (%, 그림 판독 값)", fontsize=9)
    ax.set_xlim(0, 58)
    ax.set_ylim(-0.7, len(rows) + 0.2)
    finish(fig, "own_improvement_defs")


def plot_table1_diff():
    t1 = REC["table1_tests"]
    fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=170)
    x = np.arange(len(TASKS))
    for k, (key, wkey, lab, c) in enumerate([("diff_vs_vanilla", "welch_vs_vanilla", "Vanilla IDM - Ours", PURP),
                                              ("diff_vs_nonidm", "welch_vs_nonidm", "IDM 아닌 최선 기준선 - Ours", GREEN)]):
        d = np.array([r[key] for r in t1])
        half = []
        for r in t1:
            o = r["ours"]
            b = r["vanilla"] if key == "diff_vs_vanilla" else r["best_nonidm_val"]
            se = np.sqrt(o[1] ** 2 + b[1] ** 2)
            df = r[wkey][1]
            half.append(stats.t.ppf(0.975, df) * se)
        xs = x + (k - 0.5) * 0.32
        ax.bar(xs, d, width=0.3, color=c, label=lab, alpha=0.9)
        ax.errorbar(xs, d, yerr=half, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, TASKS, fontsize=8.5)
    ax.set_ylabel("예측 오차 차이 (클수록 Ours가 낮음)", fontsize=8.5)
    ax.set_title("표 1 (200 샘플): 차이와 Welch 95% 구간, 시드 3 가정", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_ylim(-6, 12)
    finish(fig, "own_table1_diff")


def toy_rows(sig, n):
    return [r for r in TOY["part_b"]["rows"] if r["sigma_u"] == sig and r["n"] == n]


def plot_toy_auroc():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=170, sharey=True)
    series = [("wav_sparse", "WAV 점수 (상태 전체 거리)", ACC, "o"), ("wav_sparse_m", "WAV 점수 (방해 차원 제외)", PURP, "s"),
              ("ensemble", "앙상블 분산", GREEN, "^"), ("random", "무작위", GREY, "x")]
    for ax, sig in zip(axes, [0.1, 0.5]):
        rows = toy_rows(sig, 1600)
        du = [r["du"] for r in rows]
        xs = np.arange(len(du))
        for key, lab, c, m in series:
            mu = [r["res"][key]["auroc"]["mean"] for r in rows]
            sd = [r["res"][key]["auroc"]["sd"] for r in rows]
            ax.errorbar(xs, mu, yerr=sd, color=c, marker=m, ms=4, lw=1.2, capsize=2, label=lab)
        ax.set_xticks(xs, [str(d) for d in du], fontsize=8.5)
        ax.set_xlabel("방해 차원 수 du", fontsize=9)
        ax.set_title(f"방해 차원 잡음 sigma_u = {sig}, 라벨 n = 1600", fontsize=9)
        ax.set_ylim(0.35, 1.05)
        ax.axhline(0.5, color=GREY, lw=0.6, ls=":")
    axes[0].set_ylabel("AUROC (참 오차 상위 20% 구분)", fontsize=9)
    axes[0].legend(fontsize=7.2, frameon=False, loc="lower left")
    finish(fig, "own_toy_auroc")


def plot_toy_contact():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=170, sharey=True)
    for ax, sig in zip(axes, [0.1, 0.5]):
        rows = toy_rows(sig, 1600)
        du = [r["du"] for r in rows]
        xs = np.arange(len(du))
        w = 0.26
        for k, (key, sub, lab, c) in enumerate([("meta_sparse", "contact_frac_true_top20", "참 오차 상위 20%", INK),
                                                ("wav_sparse", "contact_frac_top20", "WAV 점수 상위 20%", ACC),
                                                ("ensemble", "contact_frac_top20", "앙상블 상위 20%", GREEN)]):
            v = [r["res"][key][sub]["mean"] for r in rows]
            ax.bar(xs + (k - 1) * w, v, width=w, color=c, label=lab)
        base = [r["res"]["meta_sparse"]["contact_rate"]["mean"] for r in rows]
        ax.plot(xs, base, color=WARM, ls="--", lw=1, marker="_", ms=10, label="후보 전체의 접촉 비율")
        ax.set_xticks(xs, [str(d) for d in du], fontsize=8.5)
        ax.set_xlabel("방해 차원 수 du", fontsize=9)
        ax.set_title(f"sigma_u = {sig}, n = 1600", fontsize=9)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("접촉 전이의 비율", fontsize=9)
    axes[1].legend(fontsize=7.2, frameon=False, loc="upper right")
    finish(fig, "own_toy_contact")


def plot_stoch_factor():
    rows = TOY["part_a"]["sigma_a_posterior"]
    s = [r["sigma_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=170)
    ax.plot(s, [r["iso_stoch_factor"] for r in rows], marker="o", color=ACC, label="등방 잡음 (식 19 그대로)")
    ax.plot(s, [r["distractor_only_stoch_factor"] for r in rows], marker="s", color=WARM, label="잡음이 방해 차원에만 (에이전트 잡음 0.05)")
    ax.plot(s, [r["iso_sigma_a2"] for r in rows], marker="^", color=GREEN, ls="--", label="등방 잡음의 sigma_a^2 (행동 사전분산 1)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # 로그 축 기본 눈금은 mathtext(10^-2)라 U+2212 글리프를 쓴다. ASCII 숫자 글자로 바꾼다.
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.3, 0.5, 1.0, 2.0]))
    ax.yaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1, 10, 100, 1000]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("상태 잡음 sigma_s", fontsize=9)
    ax.set_ylabel("(sigma_s / (lambda sigma_a))^2, sigma_a^2", fontsize=9)
    ax.set_title("확률성 항: sigma_a가 sigma_s와 함께 움직이는지에 따라 달라짐 (beta = 1)", fontsize=8.8)
    ax.legend(fontsize=7.3, frameon=False, loc="upper left")
    finish(fig, "own_stoch_factor")


def main():
    plot_sample_efficiency()
    plot_improvement_defs()
    plot_table1_diff()
    plot_toy_auroc()
    plot_toy_contact()
    plot_stoch_factor()
    (ANA / "plot_layout_results.json").write_text(json.dumps(LAYOUT, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = {k: v for k, v in LAYOUT.items() if v["out"] or v["overlap"]}
    print("layout problems:", bad if bad else 0)


if __name__ == "__main__":
    main()
