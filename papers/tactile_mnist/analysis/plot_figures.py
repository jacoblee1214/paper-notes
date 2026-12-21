"""우리가 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 수치와 저장소 곡선을 다시 그림).

own_fig5_loss.png     : 그림 5 막대를 PDF 벡터에서 읽은 값(그림 판독 값). 환경별 CrossQ·SAC·RND 평균 손실과 표준편차,
                        최고 능동 방법이 RND와 Holm 보정 뒤 구분되지 않는 환경은 회색 글자
own_seed_ci.png       : 저장소 곡선(시드 5개)으로 낸 "최고 능동 방법 - RND" 평균 손실 차이와 Welch 95% 구간
own_sim2real.png      : 부록 H 구성별 실제·시뮬 최종 정확도(저장소 곡선 2.0M-2.5M 평균, 시드 5개)와 논문 값
own_touch_curve.png   : 접촉 수에 따른 정확도. 왼쪽은 TactileMNIST 최종 정책(저장소 곡선, 그림 28과 같은 자료),
                        오른쪽은 CPU 장난감(toy_active_touch.py, 시드 20개)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
입력: analysis/recompute_results.json, figure_read_results.json, toy_active_touch_results.json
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
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
FR = json.loads((ANA / "figure_read_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_active_touch_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3f7f4f"
COL = {"crossq": GREEN, "sac": WARM, "rand_act": GREY}
NAME = {"crossq": "APPLE-CrossQ", "sac": "APPLE-SAC", "rand_act": "APPLE-RND"}
ENVS = ["CircleSquare", "MNIST", "CIFAR10", "TinyImageNet", "CIFAR10Search", "TinyImageNetSearch",
        "LightDark", "LIDARLocRoomsStatic", "LIDARLocMazeStatic", "LIDARLocRooms", "LIDARLocMaze",
        "TactileMNIST", "Starstruck", "PrimitiveGeometries", "Toolbox", "ABCCenterOfMass",
        "TactileMNISTVolume", "PrimitiveGeometriesVolume", "ABCVolume"]
TMBS = set(ENVS[11:])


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
        if "\u2212" in t.get_text():
            raise SystemExit(f"U+2212 in figure text: {t.get_text()!r}")
        b = t.get_window_extent(r)
        boxes.append((t.get_text().strip()[:30], b))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    return len(out) + len(over)


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_fig5():
    bars = FR["bars"]
    # 최고 능동 방법(값이 가장 작은 CrossQ/SAC) 대 RND의 Holm 보정 p (그림 판독 값, 오차 막대 = 표본 표준편차, 시드 5개 가정)
    holm = {(x["env"], x["method"]): (x["diff"], x["p_holm"]) for x in FR["active_vs_rand"]}
    labels = ENVS + ["ap_gym (no vision)", "ap_gym (all)", "TMBS"]
    fig, ax = plt.subplots(figsize=(8.4, 8.6), dpi=170)
    y = np.arange(len(labels))[::-1].astype(float)
    y[-3:] -= 0.6  # 묶음 집계는 조금 띄움
    h = 0.26
    for k, m in enumerate(["crossq", "sac", "rand_act"]):
        vals = [bars[e][m]["value"] for e in labels]
        sds = [bars[e][m]["sd"] or 0.0 for e in labels]
        ax.barh(y + (1 - k) * h, vals, height=h, color=COL[m], label=NAME[m], xerr=sds,
                error_kw=dict(lw=0.6, ecolor=INK, capsize=0))
    ax.set_yticks(y, labels, fontsize=7.6)
    for t, e in zip(ax.get_yticklabels(), labels):
        if e in ENVS:
            best = min(["crossq", "sac"], key=lambda m: bars[e][m]["value"])
            d, p = holm[(e, best)]
            if d >= 0 or p >= 0.05:
                t.set_color(GREY)
        if e in TMBS:
            t.set_fontweight("bold")
    ax.axvline(1.0, color=INK, lw=0.7, ls="--")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("학습 전체 평균 예측 손실 (blind = 1, 낮을수록 좋음, 그림 판독 값)", fontsize=8.5)
    ax.set_title("그림 5 다시 그리기: 굵은 글자는 TMBS, 회색 글자는 최고 능동 방법이\n"
                 "RND와 Holm 보정 뒤 구분되지 않는 환경 (오차 막대를 표본 SD, 시드 5개로 가정)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.13))
    tidy(ax)
    fig.tight_layout()
    n = check_layout(fig, "own_fig5_loss")
    fig.savefig(FIG / "own_fig5_loss.png")
    plt.close(fig)
    return n


def plot_seed_ci():
    rows = REC["E_seed_tests"]["rows"]
    best = {b["env"]: b["best"] for b in REC["E_seed_tests"]["best_per_env"]}
    sel = [next(x for x in rows if x["env"] == e and x["method"] == best[e]) for e in ENVS]
    fig, ax = plt.subplots(figsize=(8.0, 6.6), dpi=170)
    y = np.arange(len(sel))[::-1]
    for yi, x in zip(y, sel):
        c = ACC if x["p_welch_holm"] < 0.05 else GREY
        ax.plot(x["ci95"], [yi, yi], color=c, lw=1.6)
        ax.plot([x["diff"]], [yi], "o", color=c, ms=4)
        ax.text(0.09, yi, f"{NAME[x['method']][6:]}  Holm p = {x['p_welch_holm']:.2g}", va="center", fontsize=7, color=c)
    ax.set_yticks(y, [x["env"] for x in sel], fontsize=7.6)
    for t, x in zip(ax.get_yticklabels(), sel):
        if x["env"] in TMBS:
            t.set_fontweight("bold")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-0.62, 0.32)
    ax.set_xlabel("평균 손실 차이 (최고 능동 방법 - RND, 음수가 능동 쪽이 나음), Welch 95% 구간", fontsize=8.5)
    s = REC["E_seed_tests"]["summary"]
    ax.set_title(f"저장소 곡선(시드 5개)으로 본 능동 대 무작위: 38개 비교 중 Welch+Holm {s['welch_holm<0.05']}개 구분,\n"
                 f"정확 순열 검정은 5 대 5의 최소 p가 {s['perm_min_p_5v5']:.4f}라 Holm 뒤 {s['perm_holm<0.05']}개", fontsize=9)
    tidy(ax)
    fig.tight_layout()
    n = check_layout(fig, "own_seed_ci")
    fig.savefig(FIG / "own_seed_ci.png")
    plt.close(fig)
    return n


def plot_sim2real():
    F = REC["F_sim2real"]
    cfg = [("SAC 전체 방법", "sac_full_real_final", "sac_full_sim_final"),
           ("CrossQ 전체 방법", "crossq_full_real_final", "crossq_full_sim_final"),
           ("SAC 배경 깊이 덧씌움 없음", "sac_nooverlay_real_final", "sac_nooverlay_sim_final"),
           ("SAC 실제 영상 왕복 없음", "sac_raweval_real_final", "sac_full_sim_final"),
           ("SAC CycleGAN 없음 (Taxim)", "sac_taxim_real_final", "sac_taxim_sim_final")]
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=170)
    y = np.arange(len(cfg))[::-1].astype(float)
    h = 0.36
    for yi, (lab, kr, ks) in zip(y, cfg):
        r, s = F[kr], F[ks]
        ax.barh(yi + h / 2, r["mean_window"], height=h, color=ACC, xerr=r["sd1_window"], error_kw=dict(lw=0.7, ecolor=INK))
        ax.barh(yi - h / 2, s["mean_window"], height=h, color="#b7c6dd", xerr=s["sd1_window"],
                error_kw=dict(lw=0.7, ecolor=INK))
        ax.plot([r["paper"][0]], [yi + h / 2], "|", color=WARM, ms=11, mew=1.8)
        ax.text(r["mean_window"] + r["sd1_window"] + 1.5, yi + h / 2, f"{r['mean_window']:.1f}", va="center", fontsize=7.5)
        ax.text(s["mean_window"] + s["sd1_window"] + 1.5, yi - h / 2, f"{s['mean_window']:.1f}", va="center", fontsize=7.5,
                color="#55544f")
    ax.axvline(10, color=INK, lw=0.7, ls="--")
    ax.text(10.8, y[-1] - 0.75, "우연 10%", fontsize=7.5)
    ax.set_yticks(y, [c[0] for c in cfg], fontsize=8)
    ax.set_xlim(0, 132)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(y[-1] - 0.95, y[0] + 0.6)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ACC, label="실제 시험 숫자 (RealSnap)"), Patch(color="#b7c6dd", label="시뮬 (학습 환경)"),
                       Line2D([], [], color=WARM, marker="|", ls="", ms=9, mew=1.8, label="논문 실제 값")],
              fontsize=7.5, loc="lower right")
    ax.set_xlabel("최종 분류 정확도 (%), 2.0M-2.5M 스텝 평가 평균, 시드 5개, 오차 막대 = 표본 SD", fontsize=8.5)
    ax.set_title("부록 H: 저장소 곡선으로 다시 낸 값 (왕복 없음 구성의 시뮬 막대는 전체 방법 SAC와 같은 학습)", fontsize=9)
    tidy(ax)
    fig.tight_layout()
    n = check_layout(fig, "own_sim2real")
    fig.savefig(FIG / "own_sim2real.png")
    plt.close(fig)
    return n


def plot_touch_curve():
    G = REC["G_fig28"]
    S = TOY["summary"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=170)
    k = np.arange(1, 17)
    for m in ["sac", "crossq", "rand_act"]:
        acc = 100 * np.array(G[m]["acc_by_touch"])
        sd = 100 * np.array(G[m]["acc_sd"])
        a1.plot(k, acc, color=COL[m], lw=1.8, label=NAME[m])
        a1.fill_between(k, acc - sd, acc + sd, color=COL[m], alpha=0.15, lw=0)
    a1.axhline(10, color=INK, lw=0.6, ls="--")
    a1.set_xlabel("접촉 수", fontsize=8.5)
    a1.set_ylabel("정확도 (%)", fontsize=8.5)
    a1.set_ylim(0, 100)
    a1.set_title("TactileMNIST 최종 정책 (저장소 곡선, 시드 5개)", fontsize=9)
    a1.legend(fontsize=7.5, loc="upper left")
    tidy(a1)
    kk = np.arange(1, len(S["rw"]["curve_mean"]) + 1)
    lab = {"ig_free": "정보 이득, 이동 제한 없음", "ig_local": "정보 이득, 한 걸음 2칸", "sweep": "고정 지그재그",
           "rw": "무작위 걸음"}
    col = {"ig_free": "#6c8fbf", "ig_local": ACC, "sweep": GREEN, "rw": GREY}
    for st in ["ig_free", "ig_local", "sweep", "rw"]:
        mu = 100 * np.array(S[st]["curve_mean"])
        sd = 100 * np.array(S[st]["curve_sd"])
        a2.plot(kk, mu, color=col[st], lw=1.8, label=lab[st])
        a2.fill_between(kk, mu - sd, mu + sd, color=col[st], alpha=0.15, lw=0)
    a2.axvline(16, color=INK, lw=0.6, ls=":")
    a2.axhline(10, color=INK, lw=0.6, ls="--")
    a2.set_xlabel("접촉 수", fontsize=8.5)
    a2.set_ylim(0, 100)
    a2.set_title("CPU 장난감: 8x8 숫자, 2x2 창 (시드 20개)", fontsize=9)
    a2.legend(fontsize=7.5, loc="upper left")
    tidy(a2)
    fig.tight_layout()
    n = check_layout(fig, "own_touch_curve")
    fig.savefig(FIG / "own_touch_curve.png")
    plt.close(fig)
    return n


def main():
    bad = plot_fig5() + plot_seed_ci() + plot_sim2real() + plot_touch_curve()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems:", bad)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
