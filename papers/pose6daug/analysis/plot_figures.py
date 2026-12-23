"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않음, 논문 수치와 toy 결과만 다시 그림).

own_fail_vs_retain.png : 표 1(기본 정책 실패 에피소드 성공률)과 표 5(전체)를 합쳐 얻은 기존 성공 유지율, 순변화 0 선
own_hard_real.png      : 표 2·4(8객체 × 20회)와 표 3(실로봇 4객체 × 30회) 성공률과 Wilson 95% 구간
own_toy_selection.png  : toy 1. 정책을 바꾸지 않은 null을 실패 에피소드에서 다시 평가한 성공률과 유지율
own_toy_grasp.png      : toy 2. 크기 비율과 회전에 따른 파지 기하 판정 통과 비율
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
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
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#2f8a4c"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))["checks"]
TS = json.loads((ANA / "toy_selection_results.json").read_text(encoding="utf-8"))
TG = json.loads((ANA / "toy_grasp_swap_results.json").read_text(encoding="utf-8"))
COL = {"MimicGen": GREY, "VACE": WARM, "Pose6DAug": ACC, "Base": INK}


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


def plot_fail_vs_retain():
    v4 = REC["V4_decomposition"]
    m0 = 0.472
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    r = np.linspace(0.70, 0.92, 50)
    ax.plot(100 * r, 100 * m0 * (1 - r) / (1 - m0), color=INK, lw=1.2)
    ax.text(88.2, 9.0, "전체 성공률 변화 0인 선\n(기본 47.2% 그대로)", fontsize=8.5, color=INK)
    offs = {"MimicGen": (-6.0, -3.2), "VACE": (0.8, -2.6), "Pose6DAug": (0.6, 1.0)}
    for m in ("MimicGen", "VACE", "Pose6DAug"):
        x = v4[m]["Avg"]["implied_retain_on_base_success"]
        y = v4[m]["Avg"]["recover_on_base_fail"]
        d = v4[m]["Avg"]["net_change_pp"]
        ax.scatter([x], [y], s=60, color=COL[m], zorder=3)
        dx, dy = offs[m]
        ax.text(x + dx, y + dy, f"{m}\n전체 {d:+.1f}%p".replace("\u2212", "-"), fontsize=8.5, color=COL[m])
    ax.set_xlabel("기본 정책이 성공한 에피소드를 계속 성공한 비율 (%)  [표 1·표 5에서 역산]")
    ax.set_ylabel("기본 정책이 실패한 에피소드에서의 성공률 (%)  [표 1 Avg]")
    ax.set_xlim(70, 95)
    ax.set_ylim(0, 30)
    ax.set_title("표 1의 실패 에피소드 성공률과 표 5의 전체 성공률을 함께 본 위치", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return save(fig, "own_fail_vs_retain")


def bars(ax, labels, ks, n, cols, title):
    xs = np.arange(len(labels))
    for i, (lab, k, c) in enumerate(zip(labels, ks, cols)):
        p = 100 * k / n
        z = 1.959964
        ph = k / n
        d = 1 + z * z / n
        cen = (ph + z * z / (2 * n)) / d
        h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
        lo, hi = 100 * (cen - h), 100 * (cen + h)
        ax.bar(i, p, color=c, width=0.62)
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax.text(i, 100 * (cen + h) + 1.0, f"{k}/{n}", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=9.5)
    ax.set_ylim(0, 40)
    ax.grid(axis="y", alpha=0.25)


def plot_hard_real():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [6, 3]})
    labs = ["기본", "MimicGen", "VACE", "객체 교체만", "기하 증강만", "Pose6DAug"]
    ks = [15, 9, 24, 22, 25, 34]
    cols = [INK, GREY, WARM, "#7fa7d8", "#7fa7d8", ACC]
    bars(a1, labs, ks, 160, cols, "시뮬 어려운 8객체 × 20회 (표 2·표 4)")
    a1.set_ylabel("성공률 (%)와 Wilson 95% 구간")
    bars(a2, ["기본", "VACE", "Pose6DAug"], [12, 10, 30], 120, [INK, WARM, ACC], "실로봇 4객체 × 30회 (표 3)")
    fig.tight_layout()
    return save(fig, "own_hard_real")


def plot_toy_selection():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    mk = {0.0: "o", 0.5: "s", 1.0: "^", 2.0: "D"}
    for row in TS["rows"]:
        ax.scatter(row["retain"], row["fail_all"], marker=mk[row["sigma"]], color=GREY, s=26, zorder=2)
    for row in TS["rows"]:
        if row["sigma"] == 0.0:
            ax.text(row["retain"] + 0.6, row["fail_all"] + 0.6, f"tau {row['tau']:g}", fontsize=7.5, color=GREY)
    for m, y in TS["table1_reported_fail_avg"].items():
        x = TS["table_implied_retain"][m]
        ax.scatter([x], [y], color=COL[m], s=70, marker="*", zorder=3)
    ax.text(83.5, 25.5, "별: 표에서 역산한 세 방법", fontsize=8.5, color=ACC)
    ax.text(51.0, 6.0, "회색: 증강 효과 0인 null (시드 3개 평균, 반복 2000)\n모양: 시드 사이 흔들림 sigma 0 / 0.5 / 1 / 2",
            fontsize=8, color=INK)
    ax.set_xlabel("기본 정책 성공 에피소드의 유지율 (%)")
    ax.set_ylabel("기본 정책 실패 에피소드에서의 성공률 (%)")
    ax.set_xlim(48, 92)
    ax.set_ylim(0, 50)
    ax.set_title("toy 1: 정책을 바꾸지 않아도 실패 에피소드에서 나오는 성공률", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return save(fig, "own_toy_selection")


def plot_toy_grasp():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    ks = [float(k) for k in TG["by_k"]["circle"]["S0"]]
    for e, c in (("1.0", GREY), ("2.0", ACC), ("4.0", WARM)):
        if e == "2.0":
            ys = [TG["by_k"]["box"]["S0"][str(k)]["plausible"] for k in ks]
            a1.plot(ks, ys, "-o", color=c, ms=3, label=f"허용 {e[0]} mm")
        else:
            sub = TG["eps_sensitivity_S0"][e]["box"]
            kk = [float(k) for k in sub]
            a1.plot(kk, list(sub.values()), "--s", color=c, ms=3, label=f"허용 {e[0]} mm")
    a1.set_xlabel("새 물체 / 원래 물체 크기 비율")
    a1.set_ylabel("파지 기하 판정을 통과한 비율 (%)")
    a1.set_title("그대로 바꿀 때 (상자, 축마다 흔들림 8%)", fontsize=9.5)
    a1.legend(fontsize=8, frameon=False)
    a1.grid(alpha=0.25)
    a1.set_ylim(-3, 100)
    degs = [0, 10, 30, 45, 90]
    for s, c, lab in (("circle", ACC, "원 단면"), ("ellipse", GREEN, "타원 단면"), ("box", WARM, "상자")):
        a2.plot(degs, [TG["rotation_S2_k1.2"][s][str(d)] for d in degs], "-o", color=c, ms=3, label=lab)
    a2.set_xlabel("수직 축 회전 범위 (±도)")
    a2.set_title("폭을 맞춘 뒤 회전 (크기 비율 1.2)", fontsize=9.5)
    a2.legend(fontsize=8, frameon=False)
    a2.grid(alpha=0.25)
    a2.set_ylim(-3, 105)
    fig.tight_layout()
    return save(fig, "own_toy_grasp")


def main():
    bad = plot_fail_vs_retain() + plot_hard_real() + plot_toy_selection() + plot_toy_grasp()
    print("layout problems:", bad)


if __name__ == "__main__":
    main()
