"""직접 그린 그래프 여섯 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 표 값과 우리 계산·toy 결과를 다시 그림).

own_table2_gain.png      : 표 2의 1-shot SFT 대비 스위트별 차이와 95% 구간 (스위트당 500회 가정)
own_fidelity_vs_gain.png : 표 1 FVD와 표 2 RL 이득 (스위트 4 x WM 4 = 16칸)
own_dnv_effect.png       : 표 3 DNV 있음 - 없음 차이 8칸과 95% 구간, 표 6 step 10·20 차이
own_reward_slope.png     : 표 5 P·R에서 구한 보상 기울기(TPR - FPR, 기저율 가정)와 표 3 RL 이득(DNV 없음)
own_real_world.png       : 표 4 실로봇 성공률과 Wilson 95% 구간 (30회)
own_toy_dnv.png          : CPU toy: 환각 지속 비율 rho에 따른 최종 실제 성공률, 문턱·재생성 수별 버리는 비율
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
그래프 글자에는 U+2212 대신 ASCII '-'를 쓴다.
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
INK, ACC, GREY, WARM, GREEN, PURP = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3c8d5a", "#7a4fa3"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_dnv_filter_results.json").read_text(encoding="utf-8"))
SUITES = ["Spatial", "Object", "Goal", "Long"]
N = 500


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


def finish(fig, name):
    fig.tight_layout()
    bad = check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    return bad


def diff_ci(p1, p0, n1=N, n0=N):
    p1, p0 = p1 / 100, p0 / 100
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return 100 * 1.959964 * se


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


T2 = {"Online RL (Short)": [58.4, 60.2, 55.2, 17.6], "Online RL (Long)": [68.8, 78.8, 65.2, 22.4],
      "Zero-Shot WM": [65.8, 47.2, 60.2, 35.8], "Co-Train WM": [73.2, 60.2, 58.4, 36.6],
      "ID-FT WM": [82.0, 79.8, 63.4, 38.6], "WoVR WM": [81.6, 71.6, 66.4, 24.0]}
SFT = [54.6, 46.4, 52.2, 20.2]


def plot_table2_gain():
    cols = [("Online RL (Short)", GREY, "s"), ("Online RL (Long)", INK, "s"), ("Zero-Shot WM", ACC, "o"),
            ("Co-Train WM", GREEN, "o"), ("ID-FT WM", WARM, "o"), ("WoVR WM", PURP, "D")]
    fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=170)
    for j, (name, c, mk) in enumerate(cols):
        xs = np.arange(4) + (j - 2.5) * 0.12
        d = [v - s for v, s in zip(T2[name], SFT)]
        e = [diff_ci(v, s) for v, s in zip(T2[name], SFT)]
        ax.errorbar(xs, d, yerr=e, fmt=mk, color=c, ms=4, capsize=2, lw=1, label=name)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4), SUITES, fontsize=9)
    ax.set_ylabel("1-shot SFT 대비 차이 (%p), 95% 구간", fontsize=9)
    ax.set_title("표 2: 스위트당 500회 가정. 구간이 0을 지나는 칸: Zero-Shot Object, WoVR Long, Online RL 여럿", fontsize=8.6)
    ax.legend(fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    ax.set_ylim(-12, 42)
    spines(ax)
    return finish(fig, "own_table2_gain")


def plot_fidelity_vs_gain():
    cells = REC["table1"]["cells"]
    colors = {"Zero-Shot": ACC, "Co-Train": GREEN, "ID-FT": WARM, "WoVR": PURP}
    marks = {"Spatial": "o", "Object": "s", "Goal": "^", "Long": "D"}
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=170)
    for c in cells:
        s, wm = c["cell"].split("/")
        ax.plot(c["FVD"], c["rl_gain_pp"], marker=marks[s], color=colors[wm], ms=6, ls="none")
    for wm, col in colors.items():
        ax.plot([], [], marker="o", color=col, ls="none", label=f"{wm} WM")
    for s, mk in marks.items():
        ax.plot([], [], marker=mk, color=GREY, ls="none", label=s)
    rho = REC["table1"]["spearman_fvd_vs_gain_16"]
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("표 1 FVD (낮을수록 충실, 로그 축)", fontsize=9)
    ax.set_ylabel("표 2 RL 이득 (1-shot SFT 대비 %p)", fontsize=9)
    ax.set_title(f"16칸 Spearman rho = {rho['rho']:.2f} (p = {rho['p']:.3f}). Goal은 Zero-Shot이 Co-Train보다 RL이 높음",
                 fontsize=8.6)
    ax.legend(fontsize=7, ncol=2, loc="upper right", frameon=False)
    ax.axhline(0, color=INK, lw=0.6)
    spines(ax)
    return finish(fig, "own_fidelity_vs_gain")


def plot_dnv_effect():
    d = REC["table3"]["dnv_effect"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), dpi=170, sharey=True)
    w = {"Zero-Shot": [65.8, 47.2, 60.2, 35.8], "Co-Train": [73.2, 60.2, 58.4, 36.6]}
    wo = {"Zero-Shot": [64.0, 46.0, 56.8, 30.8], "Co-Train": [72.4, 56.4, 58.2, 30.8]}
    ax = axes[0]
    for j, (wm, c) in enumerate([("Zero-Shot", ACC), ("Co-Train", GREEN)]):
        xs = np.arange(4) + (j - 0.5) * 0.22
        diffs = [a - b for a, b in zip(w[wm], wo[wm])]
        errs = [diff_ci(a, b) for a, b in zip(w[wm], wo[wm])]
        ax.errorbar(xs, diffs, yerr=errs, fmt="o", color=c, ms=4, capsize=2, lw=1, label=f"{wm} WM")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(4), SUITES, fontsize=8.5)
    ax.set_ylabel("DNV 있음 - 없음 (%p), 95% 구간", fontsize=8.8)
    ax.set_title(f"표 3 최종: 8칸 모두 양수, 네 스위트 묶음 CMH p = {d['Zero-Shot']['cmh_p']:.3f} / {d['Co-Train']['cmh_p']:.3f}",
                 fontsize=8.2)
    ax.legend(fontsize=7.2, loc="upper left", frameon=False)
    spines(ax)
    ax = axes[1]
    t6 = REC["table6"]["wins"]
    labs = list(t6["Zero-Shot"]["cells"].keys())
    for j, (wm, c) in enumerate([("Zero-Shot", ACC), ("Co-Train", GREEN)]):
        xs = np.arange(len(labs)) + (j - 0.5) * 0.25
        ax.bar(xs, [t6[wm]["cells"][k] for k in labs], width=0.25, color=c, label=f"{wm} WM")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(labs)), [k.replace("Spatial", "Spa").replace("Object", "Obj").replace("Goal", "Goa")
                                     .replace("Long", "Lon") for k in labs], fontsize=7, rotation=45)
    ax.set_title("표 6 step 10·20: 칸별 Fisher p 최소 0.18", fontsize=8.2)
    ax.set_ylim(-11, 11)
    spines(ax)
    return finish(fig, "own_dnv_effect")


def plot_reward_slope():
    imp = REC["table5"]["implied"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), dpi=170)
    ax = axes[0]
    x = np.arange(4)
    for j, (nm, c) in enumerate([("qwen", ACC), ("robometer", WARM)]):
        lo = [imp[s][f"{nm}|base=0.5"]["slope_R_minus_FPR"] for s in SUITES]
        hi = [imp[s][f"{nm}|base=0.3"]["slope_R_minus_FPR"] for s in SUITES]
        xs = x + (j - 0.5) * 0.3
        ax.bar(xs, hi, width=0.28, color=c, alpha=0.45)
        ax.bar(xs, lo, width=0.28, color=c, label="Qwen3-VL" if nm == "qwen" else "Robometer")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, SUITES, fontsize=8.5)
    ax.set_ylabel("보상 기울기 TPR - FPR", fontsize=8.8)
    ax.set_title("표 5에서 계산: 진한 막대 기저율 0.5, 옅은 막대 0.3 가정", fontsize=8.2)
    ax.legend(fontsize=7.2, loc="upper right", frameon=False)
    ax.set_ylim(-0.25, 1.0)
    spines(ax)
    ax = axes[1]
    q = [64.0, 46.0, 56.8, 30.8]
    r = [68.4, 50.0, 61.8, 22.0]
    ax.bar(x - 0.15, [a - s for a, s in zip(q, SFT)], width=0.28, color=ACC, label="Qwen3-VL")
    ax.bar(x + 0.15, [a - s for a, s in zip(r, SFT)], width=0.28, color=WARM, label="Robometer")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, SUITES, fontsize=8.5)
    ax.set_ylabel("RL 이득 (%p), 표 3 Zero-Shot WM, DNV 없음", fontsize=8.3)
    ax.set_title("Robometer: Spatial·Goal 기울기는 작은데 RL 이득은 Qwen보다 큼", fontsize=8.2)
    ax.legend(fontsize=7.2, loc="upper right", frameon=False)
    ax.set_ylim(-2, 17)
    spines(ax)
    return finish(fig, "own_reward_slope")


def plot_real_world():
    t = REC["table4"]["per_task"]
    tasks = list(t.keys())
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=170)
    for j, (key, c, lab) in enumerate([("sft", GREY, "3-shot SFT"), ("rl", ACC, "RL (RAW-Dream)")]):
        xs = np.arange(len(tasks)) + (j - 0.5) * 0.25
        ks = [int(t[k][key].split("/")[0]) for k in tasks]
        ps = [k / 30 for k in ks]
        lo = [p - wilson(k, 30)[0] for p, k in zip(ps, ks)]
        hi = [wilson(k, 30)[1] - p for p, k in zip(ps, ks)]
        ax.errorbar(xs, ps, yerr=[lo, hi], fmt="o", color=c, ms=5, capsize=2, lw=1, label=lab)
    labs = [f"{k}\nFisher p = {t[k]['fisher_p']:.3f}" for k in tasks]
    ax.set_xticks(range(len(tasks)), labs, fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("성공률 (Wilson 95% 구간, 30회)", fontsize=9)
    pooled = REC["table4"]["pooled"]
    ax.set_title(f"표 4: 합산 {pooled['sft']} -> {pooled['rl']}, CMH p = {pooled['cmh_p']:.4f}. 과제별은 Holm 뒤 모두 0.05 이상",
                 fontsize=8.4)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    spines(ax)
    return finish(fig, "own_real_world")


def plot_toy_dnv():
    runs = TOY["runs"]
    sw = TOY["rho_sweep_v4_M1"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), dpi=170)
    ax = axes[0]
    rhos = [float(r) for r in sw["rows"]]
    m = [sw["rows"][r]["mean"] for r in sw["rows"]]
    e = [1.96 * sw["rows"][r]["se"] for r in sw["rows"]]
    ax.errorbar(rhos, m, yerr=e, fmt="o-", color=ACC, ms=4, capsize=2, lw=1.2, label="DNV (4/5표, 재생성 1번)")
    ax.axhline(sw["no_dnv_v4"], color=WARM, ls="--", lw=1, label="DNV 없음 (4/5표)")
    ax.axhline(runs["oracle"]["final_true_success"]["mean"], color=GREEN, ls=":", lw=1, label="실제 성공 보상")
    ax.axhline(TOY["settings"]["initial_true_success"], color=GREY, ls=":", lw=1, label="학습 전")
    ax.set_xlabel("환각 지속 비율 rho (잡음을 바꿔도 다시 환각)", fontsize=8.5)
    ax.set_ylabel("60 step 뒤 실제 성공률 (30 시드)", fontsize=8.5)
    ax.set_title("환각이 잡음 탓이면 DNV가 돕고, 체계적이면 해침", fontsize=8.6)
    ax.set_ylim(0.2, 0.75)
    ax.legend(fontsize=6.8, loc="lower left", frameon=False)
    spines(ax)
    ax = axes[1]
    labs, disc, tru = [], [], []
    for v in [3, 4, 5]:
        for M in [1, 2]:
            row = runs[f"v={v}|M={M}|rho=0.0"]
            labs.append(f"{v}/5표\n재생성 {M}")
            disc.append(row["discard_rate_of_positives"])
            tru.append(row["discard_rate_of_positives"] * row["discarded_that_were_true_success"])
    x = np.arange(len(labs))
    ax.bar(x, disc, width=0.6, color=GREY, label="보상 1 가운데 버린 비율")
    ax.bar(x, tru, width=0.6, color=WARM, label="그중 실제 성공이었던 몫")
    ax.set_xticks(x, labs, fontsize=7)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("비율 (rho = 0)", fontsize=8.5)
    ax.set_title("버린 rollout 대부분이 실제 성공 (VLM 재판정 누락)", fontsize=8.6)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    spines(ax)
    return finish(fig, "own_toy_dnv")


def main():
    bad = 0
    bad += plot_table2_gain()
    bad += plot_fidelity_vs_gain()
    bad += plot_dnv_effect()
    bad += plot_reward_slope()
    bad += plot_real_world()
    bad += plot_toy_dnv()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems:", bad)


if __name__ == "__main__":
    main()
