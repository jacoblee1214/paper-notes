"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않고 논문 표 값과 toy 결과로 다시 그림).

own_table1_tasks.png   : 표 1 과제별 성공 수(S2C, HIL-SERL, HIL-ConRFT)와 합계의 Wilson 95% 구간
own_table2_heatmap.png : 표 1(훈련 설정)과 표 2(네 변화 설정)의 S2C 과제별 성공 수, 기준선 합계
own_ablation.png       : 표 3 절제의 설정별 합계(40회)와 Wilson 95% 구간, w/o VLM 대 S2C Fisher p
own_vlm_backbones.png  : 표 4 백본별 성공 수(10회)와 Wilson 구간, 추론 시간
own_toy.png            : toy_region_residual 결과. (a) 상한의 90%까지 학습 에피소드 수, (b) VLM 잡음과 성공 상한
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
그래프 글자에는 빼기 기호 U+2212 대신 ASCII '-'를 쓴다(axes.unicode_minus = False).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ANA))
from recompute import T1, T2, T3, T4, TASKS, wilson  # noqa: E402

REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_region_residual_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, LIGHT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd"
SHORT = {"Charger": "Charger", "USB-Easy": "USB-E", "USB-Hard": "USB-H", "Tube-Easy": "Tube-E", "Tube-Medium": "Tube-M", "Tube-Hard": "Tube-H"}


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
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
    minus = [s for s, _ in boxes if "\u2212" in s]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}, U+2212 {len(minus)}", out[:3], over[:3])
    return len(out) + len(over) + len(minus)


def finish(fig, ax_list, name):
    for ax in ax_list:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    bad = check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    return bad


def plot_table1():
    v1 = REC["V1_table1"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=170, gridspec_kw={"width_ratios": [2.3, 1]})
    x = np.arange(len(TASKS))
    meths = [("HIL-SERL", GREY), ("HIL-ConRFT", LIGHT), ("S2C", ACC)]
    for i, (m, c) in enumerate(meths):
        ax.bar(x + (i - 1) * 0.26, T1[m][1], width=0.25, color=c, label=m)
    ax.set_xticks(x, [SHORT[t] for t in TASKS], fontsize=8.5)
    ax.set_ylim(0, 23)
    ax.set_ylabel("성공 수 (과제당 20회)", fontsize=9)
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    ax.set_title("(a) 과제별: S2C가 높은 과제 3, 같음 2, 낮음 1 (HIL-ConRFT 대비)", fontsize=9, pad=22)
    names = ["ACT", "Octo-small", "HIL-SERL", "HIL-ConRFT", "S2C"]
    for j, m in enumerate(names):
        k = v1["avg"][m]["successes"]
        lo, hi = wilson(k, 120)
        ax2.errorbar([100 * k / 120], [j], xerr=[[100 * (k / 120 - lo)], [100 * (hi - k / 120)]], fmt="o",
                     color=ACC if m == "S2C" else INK, ms=4, capsize=3, lw=1)
    ax2.set_yticks(range(len(names)), names, fontsize=8)
    ax2.set_xlim(-5, 105)
    ax2.set_xlabel("합계 성공률 (%, 120회, Wilson 95%)", fontsize=8.5)
    p = v1["fisher_pooled"]
    ax2.set_title(f"(b) Fisher: S2C 대 HIL-SERL p = {p['HIL-SERL']:.2f},\nHIL-ConRFT p = {p['HIL-ConRFT']:.2f}", fontsize=8.5)
    return finish(fig, [ax, ax2], "own_table1_tasks")


def plot_table2():
    rows = [("훈련 설정 (표 1)", T1["S2C"][1])] + [(lab, T2[st]["S2C"][0]) for lab, st in
            zip(["무늬 식탁보 + 위치", "강한 햇빛 + 위치", "색 조명 + 위치", "깜빡이는 빛 + 빨간 식탁보 + 위치"], T2)]
    mat = np.array([r[1] for r in rows], dtype=float)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6), dpi=170, gridspec_kw={"width_ratios": [2.0, 1]})
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=24, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 15 else INK)
    ax.set_xticks(range(6), [SHORT[t] for t in TASKS], fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    ax.set_title("(a) S2C 과제별 성공 수 (칸당 20회)", fontsize=9)
    labels = ["훈련", "무늬", "햇빛", "색 조명", "깜빡임+빨강"]
    sums = {"S2C": [sum(r[1]) for r in rows],
            "HIL-SERL": [sum(T1["HIL-SERL"][1])] + [sum(T2[s]["HIL-SERL"][0]) for s in T2],
            "HIL-ConRFT": [sum(T1["HIL-ConRFT"][1])] + [sum(T2[s]["HIL-ConRFT"][0]) for s in T2]}
    xx = np.arange(5)
    for m, c, mk in (("S2C", ACC, "o"), ("HIL-SERL", GREY, "s"), ("HIL-ConRFT", WARM, "^")):
        ax2.plot(xx, [100 * v / 120 for v in sums[m]], marker=mk, color=c, lw=1.2, ms=4, label=m)
    ax2.set_xticks(xx, labels, fontsize=7.5, rotation=30)
    ax2.set_ylim(-5, 105)
    ax2.set_ylabel("합계 성공률 (%, 120회)", fontsize=8.5)
    ax2.legend(fontsize=7, loc="center left", frameon=False)
    ax2.set_title("(b) 훈련 설정에서 변화 설정으로", fontsize=9)
    return finish(fig, [ax2], "own_table2_heatmap")


def plot_ablation():
    v3 = REC["V3_table3"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=170)
    order = ["w/o HIL", "w/o Contact", "w/o OC-Aug", "w/o VLM", "S2C"]
    cols = {"w/o HIL": GREY, "w/o Contact": GREY, "w/o OC-Aug": WARM, "w/o VLM": LIGHT, "S2C": ACC}
    sets = list(T3)
    lab = ["강한 햇빛 + 빨간 식탁보 + 위치", "물체 주변 잡동사니"]
    for si, st in enumerate(sets):
        for oi, m in enumerate(order):
            k = sum(T3[st][m][0])
            lo, hi = wilson(k, 40)
            xpos = si * 6 + oi
            ax.bar(xpos, 100 * k / 40, color=cols[m], width=0.8)
            ax.errorbar([xpos], [100 * k / 40], yerr=[[100 * (k / 40 - lo)], [100 * (hi - k / 40)]], color=INK, capsize=2, lw=0.8)
    ax.set_xticks([si * 6 + oi for si in range(2) for oi in range(5)], order * 2, fontsize=7, rotation=35)
    for si in range(2):
        p = v3["vlm_effect"][sets[si]]["fisher_p"]
        ax.text(si * 6 + 2, 101, f"{lab[si]}\nw/o VLM 대 S2C p = {p:.2f}", ha="center", fontsize=7.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("성공률 (%, Charger + USB-H 40회)", fontsize=8.5)
    pv = v3["vlm_pooled_80"]
    ax.set_title(f"표 3 절제: 두 설정을 합치면 w/o VLM {pv['wo_vlm']}/80 대 S2C {pv['s2c']}/80, Fisher p = {pv['fisher_p']:.3f}", fontsize=8.8)
    return finish(fig, [ax], "own_ablation")


def plot_vlm():
    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=170)
    names = list(T4)
    for j, m in enumerate(names):
        t, k = T4[m]
        lo, hi = wilson(k, 10)
        ax.errorbar([t], [100 * k / 10], yerr=[[100 * (k / 10 - lo)], [100 * (hi - k / 10)]], fmt="o",
                    color=ACC if m == "MolmoPoint-8B" else INK, capsize=3, ms=5, lw=0.9)
        dx, ha = (1.25, "left") if m != "GPT-5.5 API" else (0.8, "right")
        dy = {"Qwen3-VL-8B": -9, "MolmoPoint-8B": -9, "YOLOE": 4, "SAM 3": 4, "GPT-5.5 API": 4}[m]
        ax.text(t * dx, 100 * k / 10 + dy, f"{m} {k}/10", fontsize=7.5, ha=ha)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 40)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))  # 10^-1 수식 글자(U+2212) 대신 0.1
    ax.set_ylim(-8, 112)
    ax.set_xlabel("에피소드당 위치 추정 시간 (s, 로그 눈금)", fontsize=8.5)
    ax.set_ylabel("Charger 성공률 (%, 10회, Wilson 95%)", fontsize=8.5)
    ax.set_title("표 4: MolmoPoint 10/10의 Wilson 하한은 72.2% (실패율 상한 27.8%)", fontsize=9)
    return finish(fig, [ax], "own_vlm_backbones")


def plot_toy():
    v = TOY["variants"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), dpi=170)
    keys = [("global_fixed", "전역 탐색\n(구멍 고정)"), ("global_varying", "전역 탐색\n(구멍 4곳)"),
            ("demo_fixed", "시연 초기화\n(구멍 고정)"), ("local_sigma_0", "VLM 점 + 잔차\n(잡음 0)"), ("local_sigma_3", "VLM 점 + 잔차\n(잡음 3 mm)")]
    for i, (k, lab) in enumerate(keys):
        q = v[k]["episodes_to_90pct_of_ceiling"]
        ax.bar(i, q["median"], color=ACC if k.startswith("local") else (LIGHT if k == "demo_fixed" else GREY), width=0.6)
        ax.errorbar([i], [q["median"]], yerr=[[q["median"] - q["p25"]], [q["p75"] - q["median"]]], color=INK, capsize=3, lw=0.8)
        ax.text(i, q["p75"] * 1.25, f"{q['median']:.0f}", ha="center", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(5, 30000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}"))
    ax.set_xticks(range(len(keys)), [k[1] for k in keys], fontsize=7)
    ax.set_ylabel("상한의 90%까지 에피소드 (중앙값, 사분위)", fontsize=8)
    ax.set_title("(a) 희소 보상 CEM, 시드 50개", fontsize=9)
    grid = TOY["ceiling_curve_sigma_grid"]
    for rf, c in (("r_f=3", LIGHT), ("r_f=5", ACC), ("r_f=8", GREY)):
        ax2.plot(grid, [100 * y for y in TOY["ceiling_curve"][rf]], color=c, lw=1.6 if rf == "r_f=5" else 1.0,
                 label=f"성공 상한, 포획 반경 {rf.split('=')[1]} mm")
    sig = [0, 1, 2, 3, 4, 6, 8]
    ax2.plot(sig, [100 * v[f"local_sigma_{s}"]["final_policy_success_mean"] for s in sig], "o", color=WARM, ms=4,
             label="학습 끝 성공 확률 (r_f = 5 mm)")
    ax2.set_xlabel("VLM 점의 잡음 표준편차 (mm)", fontsize=8.5)
    ax2.set_ylabel("성공 확률 (%)", fontsize=8.5)
    ax2.set_ylim(-3, 105)
    ax2.legend(fontsize=7, loc="upper right", frameon=False)
    ax2.set_title("(b) 영역 지정 오차가 잔차 성공 상한을 정함", fontsize=9)
    return finish(fig, [ax, ax2], "own_toy")


def main():
    bad = plot_table1() + plot_table2() + plot_ablation() + plot_vlm() + plot_toy()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems total:", bad)


if __name__ == "__main__":
    main()
