"""우리가 그린 그래프 여섯 장을 report/figures/에 저장한다 (논문 그림을 옮기지 않고 논문 수치·공식 코드 설정·토이 결과로 다시 그림).

own_main_results.png  : 표 1·2의 과제·조건별 ForceLDM과 가장 강한 기준선, Wilson 95% 구간 (시행 수: 부록 A.3, §4.3)
own_ablation_noise.png: 표 4·5의 OOD 칸 시행 수 판별(15회 대 30회)과 점진적 잡음 주입 제거의 ID·OOD 효과 (30회 가정)
own_consistency.png   : 표 10의 H = 32 행과 표 1, Piper-X(표 9·11) 합산 40회 비교
own_dataset.png       : 표 7과 공개 데이터셋 카드의 프레임 수, 차이 30,102프레임
own_code_settings.png : 공식 코드 설정. 잡음 시간표, 흐름 매칭 시간 분포, 힘·행동·광류 시점
own_toy.png           : 합성 토이 T1-T4 (방식별 성공률, 에피소드 수, 잡음 크기, 학습·시험 격차)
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
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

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
INK, ACC, GREY, WARM, SOFT, LIGHT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd", "#e8b59c"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_future_distill_results.json").read_text(encoding="utf-8"))
NAMES = {"pi0_wo_force": "pi0 w/o Force", "pi0_w_force": "pi0 w/ Force", "TA-VLA": "TA-VLA", "ForceVLA": "ForceVLA",
         "Seer_w_force": "Seer w/ Force", "Ours": "ForceLDM"}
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


def ci_rows(ax, rows, title, n_label_x, xmax_plot=100):
    """rows: (라벨, [(이름, k, n, 색), ...], 오른쪽 글자). 구간 선과 점, 오른쪽 열에 글자."""
    y = 0
    yt, yl = [], []
    for label, items, right in rows:
        offs = np.linspace(0.22, -0.22, len(items)) if len(items) > 1 else [0.0]
        for (nm, k, n, c), off in zip(items, offs):
            lo, hi = wilson(k, n)
            ax.plot([lo, hi], [y + off, y + off], color=c, lw=2.0, solid_capstyle="butt")
            ax.plot([100 * k / n], [y + off], "o", color=c, ms=4.2)
        ax.text(n_label_x, y, right, va="center", fontsize=7.0, color=INK)
        yt.append(y)
        yl.append(label)
        y -= 1
    ax.set_yticks(yt, yl, fontsize=7.6)
    ax.set_ylim(y + 0.45, 0.6)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=7.2)
    ax.axvline(xmax_plot + 1.5, color=GREY, lw=0.6)
    ax.set_title(title, fontsize=8.6, loc="left")
    clean(ax)


def plot_main_results():
    v1, v2 = REC["V1_table1"], REC["V2_table2"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.9), dpi=170, gridspec_kw=dict(height_ratios=[5, 6], hspace=0.42))
    tasks = [("USB", "USB 꽂기"), ("Gear", "기어 조립"), ("Box", "상자 뒤집기"), ("Board", "보드 닦기"), ("VGA", "VGA 꽂기")]
    rows = []
    for key, ko in tasks:
        b = v1["ours_vs_strongest_per_task"][key]
        n = v1["n"][key]
        ko_ = int(b["ours"].split("/")[0])
        kb = int(b["base"].split("/")[0])
        rows.append((f"{ko} ({n}회)", [("ForceLDM", ko_, n, ACC), (b["baseline"], kb, n, GREY)],
                     f"{ko_}/{n} 대 {kb}/{n} ({NAMES[b['baseline']]}), p = {b['p']:.2f}"))
    ci_rows(ax1, rows, "표 1 (ID): 과제별 ForceLDM(파랑)과 가장 강한 기준선(회색), Wilson 95% 구간", 104)
    ax1.set_xlim(0, 168)
    s = v1["stratified_ours_vs_baseline"]["Seer_w_force"]["p_two_sided"]
    ax1.text(104, -4.75, f"다섯 과제 층화 정확 검정: Seer w/ Force 대비 p = {s:.4f}", fontsize=7.0, color=ACC)
    conds = [("USB_Object", "USB 새 물체"), ("USB_Occlusion", "USB 가림"), ("Gear_Height", "기어 높이"),
             ("Gear_Color", "기어 색"), ("Box_Material", "상자 재질"), ("Box_Size", "상자 크기")]
    rows = []
    for key, ko in conds:
        b = v2["ours_vs_strongest_per_condition"][key]
        bm = b["baselines"][0]
        rows.append((f"{ko} (15회)", [("ForceLDM", b["ours"], 15, ACC), (bm, b["best_base"], 15, GREY)],
                     f"{b['ours']}/15 대 {b['best_base']}/15 ({NAMES[bm]}), p = {b['p']:.2f}"))
    ci_rows(ax2, rows, "표 2 (OOD): 조건별, 조건당 15회", 104)
    ax2.set_xlim(0, 168)
    ax2.set_xlabel("성공률 (%). 점은 보고 값, 선은 Wilson 95% 구간. 오른쪽 열은 성공 수와 Fisher 정확 검정 p", fontsize=7.6)
    s2 = v2["stratified_ours_vs_baseline"]["Seer_w_force"]["p_two_sided"]
    ax2.text(104, -5.75, f"여섯 조건 층화 정확 검정: Seer w/ Force 대비 p = {s2:.4f}", fontsize=7.0, color=ACC)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.95, bottom=0.08)
    check_layout(fig, "own_main_results")
    fig.savefig(FIG / "own_main_results.png")
    plt.close(fig)


def plot_ablation_noise():
    v4 = REC["V4_tables45"]
    off15 = set(v4["grid_check"]["ood_cells_off_grid_if_15_trials"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.3), dpi=170, gridspec_kw=dict(width_ratios=[1.12, 1.0], wspace=0.36))
    rows = [("T4_wo_Ldistill", "w/o L_distill (표 4)"), ("T4_wo_LT", "w/o L_T (표 4)"), ("T4_wo_stopgrad", "w/o Stop Gradient (표 4)"),
            ("T4_full", "전체 모델 (표 4)"), ("T5_joint_prediction", "Joint Prediction (표 5)"),
            ("T5_wo_progressive_noise", "w/o Progressive Noise (표 5)"), ("T5_full", "전체 모델 (표 5)")]
    tables = {"T4": REC["V4_tables45"]["rows"], "T5": REC["V4_tables45"]["rows"]}
    raw = {"T4_wo_Ldistill": [30.0, 30.0], "T4_wo_LT": [36.7, 16.7], "T4_wo_stopgrad": [50.0, 16.7], "T4_full": [86.7, 66.7],
           "T5_joint_prediction": [76.7, 20.0], "T5_wo_progressive_noise": [73.3, 40.0], "T5_full": [86.7, 66.7]}
    del tables
    for i, (key, label) in enumerate(rows):
        yy = len(rows) - 1 - i
        for j, col in enumerate(["USB_OOD", "Box_OOD"]):
            val = raw[key][j]
            bad = f"{key}:{col}={val}" in off15
            ax1.add_patch(Rectangle((j + 0.03, yy + 0.07), 0.94, 0.86, color=WARM if bad else SOFT, lw=0))
            k30 = v4["rows"][key]["counts_if_ood30"][col]
            ax1.text(j + 0.5, yy + 0.5, f"{val:.1f}  ({k30}/30)", ha="center", va="center", fontsize=7.6,
                     color="white" if bad else INK)
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, len(rows))
    ax1.set_yticks([len(rows) - 1 - i + 0.5 for i in range(len(rows))], [r[1] for r in rows], fontsize=7.4)
    ax1.set_xticks([0.5, 1.5], ["USB OOD 칸", "상자 OOD 칸"], fontsize=7.6)
    ax1.tick_params(length=0)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_title("표 4·5의 OOD 칸 14개: 15회로 나올 수 있는가", fontsize=8.6, loc="left")
    ax1.legend(handles=[Patch(color=SOFT, label="15회로 가능"), Patch(color=WARM, label="30회(두 조건 합산)로만 가능")],
               fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    t = v4["ablation_tests_ood30_assumed"]["wo_progressive_noise"]
    groups = [("ID 합산\n(USB·상자·VGA, 65회)", 59, 56, 65, t["stratified_ID"]["p_two_sided"]),
              ("OOD 합산\n(USB·상자, 60회)", 46, 34, 60, t["stratified_OOD"]["p_two_sided"])]
    for gi, (lab, kf, kw, n, p) in enumerate(groups):
        for off, k, c, nm in ((-0.13, kf, ACC, "전체 모델"), (0.13, kw, WARM, "w/o Progressive Noise")):
            lo, hi = wilson(k, n)
            ax2.plot([gi + off, gi + off], [lo, hi], color=c, lw=2.2, solid_capstyle="butt")
            ax2.plot([gi + off], [100 * k / n], "o", color=c, ms=5, label=nm if gi == 0 else None)
            ax2.text(gi + off + 0.05, 100 * k / n, f"{k}/{n}", fontsize=6.8, va="center", color=INK)
        ax2.text(gi, 101.5, f"층화 p = {p:.2f}", ha="center", fontsize=7.4, color=INK)
    ax2.set_xticks([0, 1], [g[0] for g in groups], fontsize=7.4)
    ax2.set_xlim(-0.55, 1.6)
    ax2.set_ylim(35, 108)
    ax2.set_ylabel("성공률 (%), 선은 Wilson 95% 구간", fontsize=7.6)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax2.legend(fontsize=7.0, loc="lower left", frameon=False)
    ax2.set_title("잡음 주입 제거: OOD에서만 차이 (OOD 30회 가정)", fontsize=8.6, loc="left")
    ax2.set_xlabel("표 5 평균: 표기 74.1, 다섯 칸 평균 74.46", fontsize=7.2, color=WARM)
    clean(ax2)
    fig.subplots_adjust(left=0.21, right=0.985, top=0.92, bottom=0.17)
    check_layout(fig, "own_ablation_noise")
    fig.savefig(FIG / "own_ablation_noise.png")
    plt.close(fig)


def plot_consistency():
    v6, v5 = REC["V6_horizon"], REC["V5_piper"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=170, gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.3))
    bars = [("H = 16", v6["rows"]["16"]["counts"], SOFT), ("H = 32 (표 10)", v6["rows"]["32"]["counts"], ACC),
            ("H = 50", v6["rows"]["50"]["counts"], GREY), ("표 1 (H = 32 기본)", [19, 25], WARM)]
    ns = [20, 30]
    w = 0.19
    for bi, (lab, ks, c) in enumerate(bars):
        for gi in range(2):
            k, n = ks[gi], ns[gi]
            x = gi + (bi - 1.5) * w
            lo, hi = wilson(k, n)
            ax1.bar(x, 100 * k / n, w * 0.92, color=c, label=lab if gi == 0 else None)
            ax1.plot([x, x], [lo, hi], color=INK, lw=0.8)
            ax1.text(x, hi + 1.5, f"{k}/{n}", ha="center", fontsize=6.4, color=INK)
    ax1.set_xticks([0, 1], ["상자 뒤집기 (20회 가정)", "기어 조립 (30회 가정)"], fontsize=7.6)
    ax1.set_ylim(0, 138)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.tick_params(axis="y", labelsize=7.2)
    ax1.set_ylabel("성공률 (%), 막대 위 선은 Wilson 95% 구간", fontsize=7.4)
    ax1.legend(fontsize=6.8, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax1.set_title("표 10의 H = 32 행과 같은 설정의 표 1 값", fontsize=8.6, loc="left")
    clean(ax1)
    order = [("GR00T_N1.5", "GR00T N1.5", GREY), ("GR00T_N1.5_torque", "GR00T N1.5 + 토크", GREY), ("TA-VLA", "TA-VLA", GREY),
             ("ForceLDM_RAFT", "ForceLDM (RAFT)", ACC), ("ForceLDM_DPFlow", "ForceLDM (DPFlow)", SOFT)]
    pvals = {"TA-VLA": f"ForceLDM 대비 p = {v5['ForceLDM_vs_TA-VLA']['stratified']['p_two_sided']:.2f}",
             "GR00T_N1.5": f"ForceLDM 대비 p < 0.0001",
             "GR00T_N1.5_torque": f"GR00T 대비 p = {v5['GR00T_torque_vs_GR00T']['stratified']['p_two_sided']:.2f}",
             "ForceLDM_DPFlow": f"RAFT 대비 p = {v5['DPFlow_vs_RAFT']['stratified']['p_two_sided']:.2f}", "ForceLDM_RAFT": ""}
    y = 0
    for key, lab, c in order:
        k = sum(v5["rows"][key]["counts"])
        lo, hi = wilson(k, 40)
        ax2.plot([lo, hi], [y, y], color=c, lw=2.2, solid_capstyle="butt")
        ax2.plot([100 * k / 40], [y], "o", color=c, ms=4.5)
        ax2.text(104, y, f"{k}/40  {pvals[key]}", va="center", fontsize=7.0, color=INK)
        y -= 1
    ax2.set_yticks([-i for i in range(len(order))], [o[1] for o in order], fontsize=7.4)
    ax2.set_xlim(0, 175)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="x", labelsize=7.2)
    ax2.axvline(101.5, color=GREY, lw=0.6)
    ax2.set_ylim(-len(order) + 0.4, 0.7)
    ax2.set_xlabel("두 과제 합산 성공률 (%), Wilson 95% 구간. p는 층화 정확 검정", fontsize=7.4)
    ax2.set_title("Piper-X (표 9·11, 과제당 20회)", fontsize=8.6, loc="left")
    clean(ax2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.15)
    check_layout(fig, "own_consistency")
    fig.savefig(FIG / "own_consistency.png")
    plt.close(fig)


def plot_dataset():
    v7 = REC["V7_dataset"]
    fig, ax = plt.subplots(figsize=(9.0, 3.3), dpi=170)
    tasks = [("USB", "USB 꽂기"), ("Gear", "기어"), ("Box", "상자"), ("Board", "보드"), ("VGA", "VGA")]
    cols = [ACC, "#3f78bf", "#6f97cc", "#98b4da", SOFT]
    left = 0
    for (key, ko), c in zip(tasks, cols):
        r = v7["xarm_rows"][key]
        ax.barh(2, r["frames"], left=left, color=c, height=0.55, edgecolor="white")
        ax.text(left + r["frames"] / 2, 2, f"{ko}\n{r['episodes']}편", ha="center", va="center", fontsize=6.8,
                color="white" if c in (ACC, "#3f78bf") else INK)
        left += r["frames"]
    card = v7["hf_card"]
    ax.barh(1, card["frames"], color=GREY, height=0.55)
    ax.text(card["frames"] / 2, 1, f"과제별 구성은 meta/episodes.jsonl (43 KB)에 있음 (받지 않음)", ha="center", va="center",
            fontsize=7.0, color="white")
    d = v7["hf_minus_table7"]
    ax.barh(0, d["frames"], left=v7["xarm_sum_frames"], color=WARM, height=0.55)
    ax.text(v7["xarm_sum_frames"] - 4_000, 0, f"차이: {d['episodes']}편, {d['frames']:,}프레임.  FAVLA v3 표 4의 오이 깎기는 "
            f"{v7['favla_cucumber_episodes']}편, {v7['favla_table4']['Cucumber'][1]:,}프레임", ha="right", va="center", fontsize=7.0, color=INK)
    ax.set_yticks([2, 1, 0], [f"표 7 (xArm 7, 5과제)\n{v7['xarm_sum_episodes']}편, {v7['xarm_sum_frames']:,}프레임",
                              f"데이터셋 카드 (6과제)\n{card['episodes']}편, {card['frames']:,}프레임", "카드 - 표 7"], fontsize=7.4)
    ax.set_xlim(0, 380_000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlabel("프레임 수 (30 Hz)", fontsize=7.6)
    ax.set_title("표 7과 공개 데이터셋 카드: 차이 30,102프레임은 FAVLA 표 4의 오이 깎기 프레임 수와 같고 편 수는 다름", fontsize=8.4, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.88, bottom=0.17)
    check_layout(fig, "own_dataset")
    fig.savefig(FIG / "own_dataset.png")
    plt.close(fig)


def plot_code_settings():
    v9 = REC["V9_noise"]
    fig = plt.figure(figsize=(9.0, 6.3), dpi=170)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.55, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    steps = np.arange(0, 30_001, 100)
    p = steps / 29_999
    sig = v9["sigma_max"] * np.clip((p - v9["p_start"]) / (v9["p_end"] - v9["p_start"]), 0, 1)
    ax.plot(steps, sig, color=ACC, lw=1.8, label="표 8 = pi0_forceldm_noise 설정")
    ax.plot(steps, np.zeros_like(steps, dtype=float), color=WARM, lw=1.8, ls="--", label="train.sh 기본 pi0_forceldm 설정")
    ax.set_xlabel("학습 걸음", fontsize=7.6)
    ax.set_ylabel("질의 잡음 크기 sigma", fontsize=7.6)
    ax.set_ylim(-0.03, 0.42)
    ax.set_xticks([0, 9000, 21000, 30000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.tick_params(labelsize=7.0)
    ax.legend(fontsize=6.8, loc="upper left", frameon=False)
    ax.set_title("(a) 점진적 잡음 주입 (식 6, D1)", fontsize=8.4, loc="left")
    clean(ax)
    ax = fig.add_subplot(gs[0, 1])
    tau = np.linspace(0.0, 1.0, 401)
    ax.plot(tau, np.ones_like(tau), color=ACC, lw=1.8, label="논문 식 7: 균등 U(0, 1)")
    ax.plot(tau, 1.5 * np.sqrt(np.clip(1 - tau, 0, 1)), color=WARM, lw=1.8, ls="--", label="코드: t = Beta(1.5, 1), tau = 1 - t")
    ax.set_xlabel("흐름 매칭 시간 tau (논문 표기: 0 = 잡음, 1 = 행동)", fontsize=7.6)
    ax.set_ylabel("밀도", fontsize=7.6)
    ax.set_ylim(0, 1.95)
    ax.tick_params(labelsize=7.0)
    ax.legend(fontsize=6.8, loc="upper right", frameon=False)
    ax.set_title("(b) 시간 분포: 코드는 잡음 쪽을 더 자주 뽑음 (D2)", fontsize=8.4, loc="left")
    clean(ax)
    ax = fig.add_subplot(gs[1, :])
    hist = np.arange(-36, 1, 4)
    ax.plot(hist, np.full_like(hist, 3), "o", color=ACC, ms=5)
    ax.plot(np.arange(1, 33), np.full(32, 2), "s", color=WARM, ms=2.6)
    ax.plot(np.arange(0, 32), np.full(32, 1), "|", color=INK, ms=8)
    ax.annotate("", xy=(32, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.4))
    ax.text(-36, 3.38, "10개, 4프레임 간격 (-36 ... 0) = 1.2초", fontsize=7.0, color=ACC)
    ax.text(1, 2.38, "+1 ... +32 (교사 입력)", fontsize=7.0, color=WARM)
    ax.text(16, 0.3, "RAFT 광류 t -> t+32 (에피소드 끝에서는 마지막 프레임)", fontsize=7.0, color=INK, ha="center")
    ax.set_yticks([3, 2, 1, 0], ["힘 이력 (학생·교사)", "미래 힘 (교사만)", "행동 청크 32걸음", "미래 광류 (교사만)"], fontsize=7.4)
    ax.set_xlim(-40, 36)
    ax.set_ylim(-0.5, 3.8)
    ax.set_xticks([-36, -24, -12, 0, 12, 24, 32])
    ax.set_xticklabels(["-36\n(-1.2초)", "-24\n(-0.8초)", "-12\n(-0.4초)", "0\n(현재)", "12\n(0.4초)", "24\n(0.8초)", "32\n(1.07초)"], fontsize=7.0)
    ax.axvline(0, color=GREY, lw=0.6, ls=":")
    ax.set_xlabel("프레임 오프셋 (30 Hz)", fontsize=7.6)
    ax.set_title("(c) 공식 설정의 시점: 힘 이력의 간격은 논문에 없고 저장소 설정과 README에 있음 (D4)", fontsize=8.4, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.95, bottom=0.1)
    check_layout(fig, "own_code_settings")
    fig.savefig(FIG / "own_code_settings.png")
    plt.close(fig)


def plot_toy():
    main, sw = TOY["main"], TOY["sweep"]
    ms, runs = main["summary"], main["runs"]
    lin = TOY["bayes_reference"]
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 7.0), dpi=170, gridspec_kw=dict(hspace=0.5, wspace=0.42))
    ax = axs[0, 0]
    kinds = [("bc", "BC"), ("joint_pred", "직접 예측"), ("distill", "증류"), ("distill_qnoise", "증류 + 질의 잡음"),
             ("distill_fnoise", "증류 + 특징 잡음"), ("wo_distill", "증류 손실 제거"), ("wo_LT", "교사 손실 제거")]
    modes = [("id", "ID", ACC), ("app", "외관 변화", WARM), ("occl", "가림", GREY)]
    yb = np.arange(len(kinds))[::-1]
    for mi, (m, ml, c) in enumerate(modes):
        vals = [100 * ms[k][f"{m}_success"]["mean"] for k, _ in kinds]
        sds = [100 * ms[k][f"{m}_success"]["sd"] for k, _ in kinds]
        ax.barh(yb + (1 - mi) * 0.26, vals, 0.25, xerr=sds, color=c, label=ml, error_kw=dict(lw=0.6, ecolor=INK))
    ax.axvline(100 * lin["id_success_linear_v_h"], color=ACC, lw=0.9, ls=":")
    ax.axvline(100 * lin["occl_success_linear_v_h"], color=GREY, lw=0.9, ls=":")
    ax.text(100 * lin["id_success_linear_v_h"] - 0.5, -0.95, "선형 기준 ID", fontsize=6.4, color=ACC, ha="right")
    ax.set_yticks(yb, [k[1] for k in kinds], fontsize=7.2)
    ax.set_xlim(0, 56)
    ax.set_ylim(-1.3, len(kinds) - 0.5)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel("시험 성공률 (%), 시드 10개 평균 +- 표준편차", fontsize=7.2)
    ax.legend(fontsize=6.6, loc="lower right", frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.0))
    ax.set_title("T1. 방식별 성공률", fontsize=8.4, loc="left", pad=16)
    clean(ax)
    ax = axs[0, 1]
    es = [48, 160, 480]
    for mi, (m, ml, c) in enumerate(modes):
        means, ses = [], []
        for e in es:
            d = main["paired"]["distill - bc"][m] if e == 160 else sw["paired_by_train_episodes"][str(e)]["distill - bc"][m]
            means.append(100 * d["mean_diff"])
            ses.append(100 * d["sd"] / math.sqrt(d["n_seeds"]))
        xs = np.log10(es) + (mi - 1) * 0.03
        ax.errorbar(xs, means, yerr=ses, fmt="o-", color=c, lw=1.3, ms=4, capsize=2, label=ml)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(np.log10(es), ["48", "160 (본실행)", "480"], fontsize=7.2)
    ax.set_xlabel("학습 에피소드 수", fontsize=7.4)
    ax.set_ylabel("증류 - BC (pp), 쌍체 평균 +- 표준오차", fontsize=7.2)
    ax.set_ylim(-3.5, 5.5)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.legend(fontsize=6.6, loc="upper right", frameon=False)
    ax.set_title("T3. 증류의 이득은 작고, 480편에서 사라짐", fontsize=8.4, loc="left")
    clean(ax)
    ax = axs[1, 0]
    sig = [0.0, 0.3, 1.0, 3.0]
    xs = np.arange(len(sig))
    for kind, lab, c in (("distill_qnoise", "질의 입력 잡음 (코드 위치)", ACC), ("distill_fnoise", "특징 잡음", WARM)):
        ys, rel = [], []
        for s_ in sig:
            if s_ == 0.0:
                sub = runs["distill"][:5]
            elif s_ == 0.3:
                sub = runs[kind][:5]
            else:
                sub = sw["runs_by_sigma_max_160ep"][f"{kind}_smax{s_}"]
            ys.append(100 * np.mean([r_["id_success"] for r_ in sub]))
            rel.append(100 * np.mean([r_["id_reliance"] for r_ in sub]))
        ax.plot(xs, ys, "o-", color=c, lw=1.5, ms=4, label=f"{lab}: ID 성공률")
        ax.plot(xs, rel, "s--", color=c, lw=1.1, ms=3.5, label=f"{lab}: 의존도")
    ax.set_xticks(xs, ["0 (잡음 없음)", "0.3 (표 8)", "1.0", "3.0"], fontsize=7.0)
    ax.set_xlabel("sigma_max (에피소드 160개, 시드 0-4)", fontsize=7.4)
    ax.set_ylabel("%", fontsize=7.4)
    ax.set_ylim(-2, 48)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.legend(fontsize=6.2, loc="center right", frameon=False)
    ax.set_title("T4. 잡음 크기: 성공률은 그대로, 의존도만 조금 내려감", fontsize=8.4, loc="left")
    clean(ax)
    ax = axs[1, 1]
    w = 0.19
    cols = [("bc", "train", "BC 학습 집합", LIGHT), ("bc", "id", "BC 시험 (ID)", WARM),
            ("distill", "train", "증류 학습 집합", SOFT), ("distill", "id", "증류 시험 (ID)", ACC)]
    for ci, (k, which, lab, c) in enumerate(cols):
        vals = []
        for e in es:
            src = ms if e == 160 else sw["by_train_episodes"][str(e)]
            vals.append(100 * src[k][f"{which}_success"]["mean"])
        ax.bar(np.arange(3) + (ci - 1.5) * w, vals, w * 0.92, color=c, label=lab)
    ax.axhline(100 * lin["id_success_linear_v_h"], color=INK, lw=0.9, ls=":")
    ax.text(2.45, 100 * lin["id_success_linear_v_h"] + 1.5, "외관을 쓰지 않는 선형 정책 (ID)", fontsize=6.4, color=INK, ha="right")
    ax.set_xticks(np.arange(3), ["48편", "160편", "480편"], fontsize=7.2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("성공률 (%)", fontsize=7.4)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.legend(fontsize=6.4, loc="upper right", frameon=False, ncol=2)
    ax.set_title("토이의 한계: 학습 에피소드를 외워 선형 정책보다 낮음", fontsize=8.4, loc="left")
    clean(ax)
    fig.text(0.5, 0.012, "모두 우리가 정한 합성 분포의 결과입니다. 비율보다 방향을 보는 그림입니다. 의존도는 미래 특징을 시험 평균으로 바꿨을 때의 성공률 하락입니다.",
             ha="center", fontsize=6.9, color=GREY)
    fig.subplots_adjust(left=0.14, right=0.985, top=0.93, bottom=0.09)
    check_layout(fig, "own_toy")
    fig.savefig(FIG / "own_toy.png")
    plt.close(fig)


def main():
    plot_main_results()
    plot_ablation_noise()
    plot_consistency()
    plot_dataset()
    plot_code_settings()
    plot_toy()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    bad = [x for x in LAYOUT_OK if x[1] or x[2]]
    print("layout problems:", bad if bad else 0)


if __name__ == "__main__":
    main()
