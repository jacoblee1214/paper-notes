"""직접 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림을 옮기지 않고 논문 수치·공식 코드 설정·토이 결과로 다시 그림).

own_main_results.png : 표 1의 과제별 ForceFlow, ForceVLA, ForceFlow (w/o Force) 성공률과 Wilson 95% 구간 (과제당 20회)
own_cost_reference.png: 표 2의 힘 비용과, 그림 5(평균 +- 표준편차)와 표 2(MAE)를 함께 만족하는 상수 기준값의 범위 (V3)
own_ood_v2f.png      : 표 3(물리 OOD)과 표 9(V2F를 붙인 공간 OOD)의 성공률과 Wilson 95% 구간 (과제당 10회)
own_timing.png       : 표 10의 재계획 주기와, 32걸음 열린 루프 실행에서 접촉 뒤 처음 힘을 다시 볼 때의 힘 (토이 T3)
own_toy_fusion.png   : 1축 누르기 토이 T1·T2·T2b의 융합 방식별 OOD 성공률(시드 5개)과 영상 단서 의존도
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
그래프 글자에는 U+2212(마이너스 기호)와 그리스 문자를 쓰지 않는다(Apple SD Gothic Neo 글리프 문제를 피함).
"""
import json
import math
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
INK, ACC, GREY, WARM, SOFT, LIGHT, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd", "#e8b59c", "#3f8f5a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_force_fusion_results.json").read_text(encoding="utf-8"))
TASKS = ["Stamp", "Plug", "Press", "Insert", "CleanWB", "CleanVase"]
TASK_KO = {"Stamp": "Stamp", "Plug": "Plug", "Press": "Press", "Insert": "Insert", "CleanWB": "Clean WB",
           "CleanVase": "Clean Vase"}
LAYOUT_OK = []


def wilson(k, n, z=1.959963984540054):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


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
    LAYOUT_OK.append((name, len(out), len(over)))
    return not out and not over


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    check_layout(fig, name)
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)


def fmt_p(p):
    return f"{p:.2g}" if p >= 0.001 else f"{p:.1e}".replace("e-0", "e-")


# ---------------------------------------------------------------- 1. 표 1
def plot_main_results():
    v1 = REC["V1_table1"]
    rows = v1["rows"]
    cmp_fvla = v1["ForceFlow_vs"]["ForceVLA"]["per_task"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=170)
    methods = [("ForceFlow", "ForceFlow", ACC), ("ForceVLA", "ForceVLA", WARM), ("FF_woForce", "ForceFlow (w/o Force)", GREY)]
    xs = np.arange(len(TASKS) + 1)
    offs = [-0.22, 0.0, 0.22]
    for (key, label, col), off in zip(methods, offs):
        ks = [rows[key]["counts"][t] for t in TASKS]
        pts, los, his = [], [], []
        for k in ks:
            lo, hi = wilson(k, 20)
            pts.append(100 * k / 20)
            los.append(lo)
            his.append(hi)
        kp = sum(ks)
        lo, hi = wilson(kp, 120)
        pts.append(100 * kp / 120)
        los.append(lo)
        his.append(hi)
        for x, p, lo, hi in zip(xs + off, pts, los, his):
            ax.plot([x, x], [lo, hi], color=col, lw=2.2, solid_capstyle="butt")
        ax.plot(xs + off, pts, "o", color=col, ms=5, label=label)
    for j, t in enumerate(TASKS):
        hp = cmp_fvla[t]["holm_p"]
        ax.text(j, 112, f"Holm p\n{fmt_p(hp)}", ha="center", va="center", fontsize=7.2, color=INK)
    ax.text(len(TASKS), 112, "합산 p\n" + fmt_p(v1["ForceFlow_vs"]["ForceVLA"]["stratified"]["p_two_sided"]),
            ha="center", va="center", fontsize=7.2, color=INK)
    ax.set_xticks(xs, [TASK_KO[t] for t in TASKS] + ["6과제 합산\n(120회)"], fontsize=8.4)
    ax.set_ylim(-4, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("성공률 (%)", fontsize=9)
    ax.axvline(len(TASKS) - 0.5, color=GREY, lw=0.6, ls=":")
    ax.legend(loc="lower left", fontsize=7.8, frameon=False, ncol=3, bbox_to_anchor=(0.0, -0.32))
    ax.set_title("표 1 성공률과 Wilson 95% 구간 (과제당 20회). 위 숫자: ForceFlow 대 ForceVLA, Fisher + Holm(6과제)",
                 fontsize=8.8, loc="left")
    clean(ax)
    fig.tight_layout()
    save(fig, "own_main_results.png")


# ---------------------------------------------------------------- 2. 표 2와 그림 5
def plot_cost_reference():
    v2 = REC["V2_table2"]
    v3 = REC["V3_fig5_vs_table2"]["per_task"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4), dpi=170, gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.32))
    tab = {"ForceFlow": [10.61, 3.58, 5.03, 21.79, 4.59, 3.76], "ForceVLA": [30.03, 9.59, 30.94, 37.82, 20.16, 11.29],
           "FF_woForce": [30.03, 13.36, 37.50, 34.75, 7.16, 13.24]}
    cols = {"ForceFlow": ACC, "ForceVLA": WARM, "FF_woForce": GREY}
    labels = {"ForceFlow": "ForceFlow", "ForceVLA": "ForceVLA", "FF_woForce": "w/o Force"}
    w = 0.26
    for i, m in enumerate(["ForceFlow", "ForceVLA", "FF_woForce"]):
        ax1.bar(np.arange(6) + (i - 1) * w, tab[m], w, color=cols[m], label=labels[m])
    ax1.set_xticks(np.arange(6), [TASK_KO[t] for t in TASKS], fontsize=7.6, rotation=25)
    ax1.set_ylabel("J_force (N), 낮을수록 좋음", fontsize=8.6)
    ax1.set_ylim(0, 44)
    ax1.legend(fontsize=7.4, frameon=False, loc="upper left")
    ax1.set_title("표 2 힘 비용 (ForceVLA 대비 감소: Stamp 65%, Plug 63%, Press 84%)", fontsize=8.0, loc="left")
    clean(ax1)

    y = 0
    yt, yl = [], []
    for t in TASKS:
        e = v3[t]["ddof1"]
        for iv in e["ours_c"]:
            ax2.plot(iv, [y + 0.18, y + 0.18], color=ACC, lw=4, solid_capstyle="butt")
        for iv in e["base_c"]:
            ax2.plot(iv, [y - 0.18, y - 0.18], color=GREY, lw=4, solid_capstyle="butt")
        for iv in e["common_c"]:
            ax2.plot(iv, [y, y], color=GREEN, lw=7, solid_capstyle="butt")
        if not e["common_c"]:
            ax2.text(92, y, "공통 기준값 없음", va="center", fontsize=7.6, color=WARM)
        yt.append(y)
        yl.append(TASK_KO[t])
        y -= 1
    ax2.plot([], [], color=ACC, lw=4, label="ForceFlow만 만족")
    ax2.plot([], [], color=GREY, lw=4, label="w/o Force만 만족")
    ax2.plot([], [], color=GREEN, lw=7, label="둘 다 만족")
    ax2.set_yticks(yt, yl, fontsize=8)
    ax2.set_xlim(0, 125)
    ax2.set_ylim(y + 0.4, 0.6)
    ax2.set_xlabel("상수 전문가 기준값 F_expert (N)", fontsize=8.4)
    ax2.legend(fontsize=7.2, frameon=False, loc="lower right")
    ax2.set_title("그림 5 평균 +- 표준편차와 표 2 MAE를 함께 만족하는 기준값 (20회)", fontsize=8.0, loc="left")
    clean(ax2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.9)
    save(fig, "own_cost_reference.png")


# ---------------------------------------------------------------- 3. 표 3·9
def plot_ood():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=170, gridspec_kw=dict(wspace=0.28))
    t3 = {"ForceFlow": [8, 10, 6], "ForceVLA": [4, 9, 0]}
    t9 = {"ForceFlow + V2F": [4, 1, 5], "ForceVLA + V2F": [2, 0, 2], "ForceFlow (V2F 없음)": [0, 0, 0]}
    p3 = REC["V4_ood_tables_3_4_9"]["table3"]["ForceFlow_vs_ForceVLA"]
    p9 = REC["V4_ood_tables_3_4_9"]["table9"]["ForceFlowV2F_vs_ForceVLAV2F"]

    def draw(ax, data, tasks, pmap, title, colors):
        xs = np.arange(len(tasks))
        n = len(data)
        offs = np.linspace(-0.2, 0.2, n) if n > 1 else [0]
        for (m, ks), off, col in zip(data.items(), offs, colors):
            for x, k in zip(xs + off, ks):
                lo, hi = wilson(k, 10)
                ax.plot([x, x], [lo, hi], color=col, lw=2.2, solid_capstyle="butt")
            ax.plot(xs + off, [10 * k for k in ks], "o", color=col, ms=5, label=m)
        for j, t in enumerate(tasks):
            ax.text(j, 112, f"Holm p\n{fmt_p(pmap[t]['holm_p'])}", ha="center", va="center", fontsize=7.2)
        ax.set_xticks(xs, [TASK_KO[t] for t in tasks], fontsize=8.4)
        ax.set_ylim(-4, 122)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel("성공률 (%)", fontsize=8.6)
        ax.set_title(title, fontsize=8.4, loc="left")
        ax.legend(fontsize=7.2, frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.33), ncol=3)
        clean(ax)

    draw(ax1, t3, ["Press", "CleanWB", "CleanVase"], p3, "표 3 물리 OOD (10회), 층화 p = 0.0013", [ACC, WARM])
    draw(ax2, t9, ["Press", "Plug", "CleanWB"], p9, "표 4·9 공간 OOD (10회), V2F 붙인 둘의 층화 p = 0.11", [ACC, WARM, GREY])
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.26, top=0.9)
    save(fig, "own_ood_v2f.png")


# ---------------------------------------------------------------- 4. 표 10과 토이 T3
def plot_timing():
    v7 = REC["V7_table10_latency"]
    t3 = TOY["T3_chunk_blind_window"]["grid"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=170, gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.34))
    names = ["DP", "pi0.5", "ForceVLA", "ForceFlow", "ACT"]
    shown = {"DP": "DP", "pi0.5": "pi0.5", "ForceVLA": "ForceVLA", "ForceFlow": "ForceFlow", "ACT": "ACT"}
    cyc = [v7[m]["reported_cycle_s"] for m in names]
    cols = [GREY, GREY, WARM, ACC, GREY]
    ax1.barh(np.arange(len(names)), cyc, color=cols)
    for i, c in enumerate(cyc):
        ax1.text(c + 0.05, i, f"{c:.3f} s", va="center", fontsize=7.8)
    ax1.set_yticks(np.arange(len(names)), [shown[m] for m in names], fontsize=8.4)
    ax1.set_xlim(0, 4.0)
    ax1.set_xlabel("재계획 주기 = 실행 걸음 / 30 Hz + 추론 지연 (s)", fontsize=8.2)
    ax1.set_title("표 10: 힘을 다시 읽는 간격 (산술 일치)", fontsize=8.6, loc="left")
    clean(ax1)

    k = 4.0
    tas = [1, 2, 4, 8, 16, 32]
    for v, col in [(0.1, SOFT), (0.25, ACC), (0.5, WARM), (1.0, INK)]:
        mean = [next(g for g in t3 if g["Ta"] == ta and g["v_mm_per_step"] == v and g["k_N_per_mm"] == k)["mean_force_at_first_reread_N"] for ta in tas]
        mx = [next(g for g in t3 if g["Ta"] == ta and g["v_mm_per_step"] == v and g["k_N_per_mm"] == k)["max_N"] for ta in tas]
        ax2.plot(tas, mean, "o-", color=col, ms=3.5, lw=1.4, label=f"v = {v} mm/걸음 평균")
        ax2.plot(tas, mx, "--", color=col, lw=0.9)
    ax2.axhline(45, color=WARM, lw=0.7, ls=":")
    ax2.text(1.05, 49, "토이 상한 45 N", fontsize=7.2, color=WARM)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(tas, [str(t) for t in tas], fontsize=8)
    ax2.set_ylim(0, 140)
    ax2.set_xlabel("열린 루프 실행 걸음 Ta (공식 코드 32)", fontsize=8.2)
    ax2.set_ylabel("접촉 뒤 처음 다시 읽는 힘 (N)", fontsize=8.2)
    ax2.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax2.set_title("토이 T3: 강성 4 N/mm, 실선 평균, 점선 최대", fontsize=8.6, loc="left")
    clean(ax2)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.16, top=0.9)
    save(fig, "own_timing.png")


# ---------------------------------------------------------------- 5. 토이 T1·T2·T2b
def plot_toy():
    t1, t2, t2b = TOY["T1_nocue"], TOY["T2_cue_shortcut"], TOY["T2b_size_control"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.6), dpi=170, gridspec_kw=dict(width_ratios=[1.45, 1.0], wspace=0.3))
    order = [("vision_only", t2, "영상만"), ("concat", t2, "이어 붙이기"), ("concat_wide", t2b, "이어 붙이기 (넓게)"),
             ("concat+pred", t2, "이어 붙이기 + 힘 예측"),
             ("token", t2, "토큰"), ("token_d64", t2b, "토큰 (d = 64)"), ("token+pred", t2, "토큰 + 힘 예측"),
             ("adaln", t2, "AdaLN"), ("adaln_d32", t2b, "AdaLN (d = 32)"), ("adaln+pred", t2, "AdaLN + 힘 예측")]
    col = {"vision": GREY, "concat": WARM, "token": GREEN, "adaln": ACC}
    for i, (name, src, label) in enumerate(order):
        c = col[name.split("_")[0].split("+")[0]]
        seeds = [r["models"][name]["OOD"]["success"] * 100 for r in src["per_seed"]]
        ax1.scatter(np.full(len(seeds), i) + np.linspace(-0.12, 0.12, len(seeds)), seeds, s=10, color=c, alpha=0.75)
        ax1.plot([i - 0.25, i + 0.25], [np.mean(seeds)] * 2, color=c, lw=2.2)
        if name in t1["summary"]:
            ax1.plot([i], [t1["summary"][name]["OOD_success_mean"] * 100], marker="x", color=INK, ms=5)
    ax1.set_xticks(np.arange(len(order)), [o[2] for o in order], fontsize=7.0, rotation=90)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("OOD 성공률 (%)", fontsize=8.6)
    ax1.set_title("T2 지름길 조건 OOD 성공률 (점: 시드 5개, 막대: 평균, x: T1 평균)", fontsize=8.2, loc="left")
    clean(ax1)

    names = ["concat", "token", "adaln", "concat+pred", "token+pred", "adaln+pred"]
    lab = ["이어 붙이기", "토큰", "AdaLN", "이어 + 예측", "토큰 + 예측", "AdaLN + 예측"]
    rc = [t2["summary"][n]["reliance_cue"] for n in names]
    rf = [t2["summary"][n]["reliance_force"] for n in names]
    ys = np.arange(len(names))
    ax2.barh(ys + 0.18, rc, 0.34, color=WARM, label="영상 단서를 섞을 때")
    ax2.barh(ys - 0.18, rf, 0.34, color=ACC, label="힘 이력을 섞을 때")
    ax2.set_yticks(ys, lab, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.3)
    ax2.set_xlabel("행동 변화 / 행동 표준편차 (T2 학습 분포 상태)", fontsize=8.0)
    ax2.legend(fontsize=7.2, frameon=False, loc="lower right")
    ax2.set_title("의존도: 입력을 배치 안에서 섞은 효과", fontsize=8.2, loc="left")
    clean(ax2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.32, top=0.92)
    save(fig, "own_toy_fusion.png")


def main():
    plot_main_results()
    plot_cost_reference()
    plot_ood()
    plot_timing()
    plot_toy()
    bad = [x for x in LAYOUT_OK if x[1] or x[2]]
    print("layout 문제:", len(bad), bad)


if __name__ == "__main__":
    main()
