"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않음, 논문 수치·재계산·toy 결과만 다시 그림).

own_robocasa_tasks.png : 표 2 DeMiAn VLA RoboCasa 17과제의 다섯 고정 행과 instructor 행, Baseline의 Wilson 95% 구간(과제당 100회 가정)
own_oracle_null.png    : toy T1. 참 성공률이 같은 null에서 "오라클 - 최고 고정 행" 분포와 관측값 (VLA, WAM)
own_honest_select.png  : toy T2. 시험 오라클, 개발 20회로 고른 선택의 시험 값, 참 과제별 최고값 (VLA, 세 가지 참값 가정)
own_compute.png        : 본문 4.4절과 부록 A.3 산술. 62% 절감·1.3e20 절감에서 역산한 계산량과 주석 계산량(측면 1개, 4개)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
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
INK, ACC, GREY, WARM, GREEN, PURP = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#2f8a4c", "#7b4fa0"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_oracle_results.json").read_text(encoding="utf-8"))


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
    minus = [s for s, _ in boxes if "\u2212" in s]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}, U+2212 {len(minus)}",
          out[:3], over[:3])
    return len(out) + len(over) + len(minus)


def save(fig, name):
    n = check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)
    return n


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def table2_vla():
    import re
    txt = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8").splitlines()
    num = re.compile(r"(?<![\w.])\.\d\d\b")
    lab = [("Baseline", r"^\s*Baseline\b"), ("Physical Motion", r"^\s*Physical Motion\b"),
           ("Scene Composition", r"^\s*Scene Composition\b"), ("Arm Pose", r"^\s*Arm Pose\b"),
           ("Reasoning", r"^\s*Reasoning\b"), ("w/ instructor", r"^\s*w/ [Ii]nstructor\b")]
    i0 = next(i for i, l in enumerate(txt) if l.startswith("Table 2: Success rate"))
    out, cur = {}, False
    for l in txt[i0:i0 + 40]:
        if "DeMiAn VLA" in l and "Vision" not in l:
            cur = True; continue
        if "DeMiAn WAM" in l and "World" not in l:
            break
        if cur:
            for name, pat in lab:
                if re.search(pat, l):
                    v = [float(x) for x in num.findall(l)]
                    if len(v) == 23:
                        out[name] = v[:17]
                    break
    return out


TASKS = ["CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "OpenCabinet", "OpenDrawer",
         "OpenStandMixerHead", "PnPCounterToCabinet", "PnPCounterToStove", "PnPDrawerToCounter", "PnPSinkToCounter",
         "PnPToasterToCounter", "SlideDishwasherRack", "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave",
         "TurnOnSinkFaucet"]


def plot_tasks():
    T = table2_vla()
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ys = np.arange(17)[::-1]
    for y, t in zip(ys, range(17)):
        lo, hi = wilson(round(100 * T["Baseline"][t]), 100)
        ax.plot([100 * lo, 100 * hi], [y, y], color="#d9d6cc", lw=7, solid_capstyle="butt", zorder=1)
    sty = {"Baseline": (INK, "o"), "Physical Motion": (ACC, "s"), "Scene Composition": (GREEN, "^"),
           "Arm Pose": (PURP, "D"), "Reasoning": (GREY, "v"), "w/ instructor": (WARM, "*")}
    lab_ko = {"Baseline": "Baseline (과제만)", "Physical Motion": "Physical Motion", "Scene Composition": "Scene Composition",
              "Arm Pose": "Arm Pose", "Reasoning": "Reasoning", "w/ instructor": "w/ instructor (mix5 정책)"}
    for name, (c, m) in sty.items():
        ax.scatter(100 * np.array(T[name]), ys, color=c, marker=m, s=70 if m == "*" else 30, zorder=3,
                   label=lab_ko[name], alpha=0.95)
    ax.set_yticks(ys)
    ax.set_yticklabels(TASKS, fontsize=8)
    ax.set_xlim(-2, 100)
    ax.set_xlabel("성공률 (%)  [표 2 DeMiAn VLA, RoboCasa365 Test]")
    ax.set_title("과제별 다섯 고정 행과 instructor. 회색 막대: Baseline의 Wilson 95% 구간 (과제당 100회 가정)", fontsize=9.5)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    return save(fig, "own_robocasa_tasks")


def plot_oracle_null():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    rng = np.random.default_rng(0)
    for ax, b, col in ((axes[0], "VLA", ACC), (axes[1], "WAM", GREEN)):
        d = TOY[b]["T1_null_binomial"]["oracle_minus_bestfixed"]
        obs = 100 * TOY[b]["observed"]["oracle_minus_bestfixed"]
        # 요약 통계로 정규 근사 곡선을 그린다(원 표본은 JSON에 저장하지 않음)
        xs = np.linspace(0, 9, 300)
        mu, sd = 100 * d["mean"], 100 * d["sd"]
        ax.fill_between(xs, np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)), color=col, alpha=0.25)
        ax.axvline(obs, color=WARM, lw=2)
        ymax = 1 / (sd * math.sqrt(2 * math.pi))
        ax.text(obs + 0.15, 0.85 * ymax, f"관측 {obs:.1f}%p", color=WARM, fontsize=9)
        ax.text(0.2, 0.55 * ymax, f"null 평균 {mu:.1f}%p\n(5-95%: {100 * d['q05']:.1f}-{100 * d['q95']:.1f})\n"
                f"꼬리 확률 {TOY[b]['T1_null_binomial']['p_tail_oracle_minus_bestfixed']:.3f}", fontsize=8.5, color=INK)
        ax.set_xlim(0, 9)
        ax.set_ylim(0, 1.05 * ymax)
        ax.set_yticks([])
        ax.set_xlabel("오라클 평균 - 최고 고정 행 평균 (%p)")
        ax.set_title(f"DeMiAn {b}: 다섯 행의 참값이 같을 때", fontsize=9.5)
    fig.suptitle("toy T1: 같은 시험 결과로 고르고 재는 오라클의 치우침 (17과제 x 5행 x 100회, 반복 20,000)", fontsize=10)
    fig.tight_layout()
    return save(fig, "own_oracle_null")


def plot_honest():
    v = TOY["VLA"]
    cases = [("T2_null", "null\n(행 차이 없음)"), ("T2_shrunk_truth", f"줄인 참값\n(lambda {v['T2_shrunk_truth']['lambda']:.2f})"),
             ("T2_plugin_truth", "관측 표 = 참값")]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    w = 0.25
    for i, (k, lab) in enumerate(cases):
        c = v[k]
        vals = [100 * c["true_per_task_best"], 100 * c["test_oracle"]["mean"], 100 * c["honest_selected_on_test"]["mean"]]
        for j, (val, col) in enumerate(zip(vals, (GREY, ACC, GREEN))):
            ax.bar(i + (j - 1) * w, val, width=w * 0.95, color=col,
                   label=["참 과제별 최고", "시험 오라클 (고르고 같은 시험으로 잼)", "개발 20회로 고른 선택의 시험 값"][j] if i == 0 else None)
            ax.text(i + (j - 1) * w, val + 0.4, f"{val:.1f}", ha="center", fontsize=7.5)
    ax.axhline(49, color=WARM, lw=1.4, ls="--")
    ax.text(-0.45, 49.5, "표 2 instructor 49", color=WARM, fontsize=8)
    ax.axhline(52, color=INK, lw=1.0, ls=":")
    ax.text(-0.45, 52.5, "표 2 oracle 52", color=INK, fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab for _, lab in cases], fontsize=8.5)
    ax.set_ylim(35, 66)
    ax.set_ylabel("RoboCasa 17과제 평균 성공률 (%)")
    ax.set_title("toy T2: 시험 오라클과 정직한 선택의 차이 (DeMiAn VLA 표 2, 반복 20,000)", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=1)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return save(fig, "own_honest_select")


def plot_compute():
    c = REC["V11_cost"]
    labs = ["기준선\n(역산)", "DeMiAn 합계\n(역산)", "주석\n측면 1개", "주석\n측면 4개"]
    vals = [c["implied_baseline_compute"], c["implied_demian_compute"], c["F_cap_1aspect_1M"], c["F_cap_4aspects_1M"]]
    cols = [INK, ACC, GREY, WARM]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(range(4), [v / 1e20 for v in vals], color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v / 1e20 + 0.04, f"{v / 1e20:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("FLOPs (x 1e20)")
    ax.set_ylim(0, 2.6)
    ax.set_title("4.4절 '62% 적은 계산, 1.3e20 절감'에서 역산한 합계와 부록 A.3 주석 계산량", fontsize=9.5)
    ax.text(1.45, 2.3, "측면 1개 주석만으로 DeMiAn 합계의 63%,\n측면 4개면 합계보다 큼", fontsize=8.5, color=INK)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return save(fig, "own_compute")


def main():
    bad = plot_tasks() + plot_oracle_null() + plot_honest() + plot_compute()
    print("layout problems:", bad)


if __name__ == "__main__":
    main()
