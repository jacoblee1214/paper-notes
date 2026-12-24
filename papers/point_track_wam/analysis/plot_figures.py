"""우리가 만든 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 수치와 토이 결과를 다시 그림).

own_libero_suites.png  : 표 1 스위트별 JOPAT, CogVLA, OpenVLA-OFT, UWM과 Wilson 95% 구간 (스위트당 500회 가정)
own_real_robot.png     : 표 2·4·5·그림 4 실로봇 합계 성공(40회 중)과 Wilson 95% 구간, JOPAT 대비 층화 CMH p
own_gain_sources.png   : LIBERO-Long(표 3·6)과 실로봇(표 4·5·그림 4)에서 사전학습과 궤적·가시성의 몫
own_ood_table7.png     : 표 7 수정 LIBERO-Long 다섯 과제의 방법별 성공률
own_toy_probe.png      : 토이 T1 선형 탐침 위치 RMSE (잠재 8차원, 시드 3개 평균과 범위)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
그래프 글자의 빼기 기호는 ASCII '-'만 쓴다 (Apple SD Gothic Neo에 U+2212가 없음).
"""
import json
import sys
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
sys.path.insert(0, str(ANA))
from recompute import T1, T7, T7_TASKS, RR, RR_TASKS, wilson  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, LIGHT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_track_vs_pixel_results.json").read_text(encoding="utf-8"))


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
        if "\u2212" in t.get_text():
            raise SystemExit(f"U+2212 in {name}: {t.get_text()!r}")
        boxes.append((t.get_text().strip()[:30], t.get_window_extent(r)))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    return not out and not over


def finish(fig, ax_list, name):
    for ax in ax_list:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    ok = check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    return ok


def plot_libero():
    methods = [("JOPAT", ACC), ("CogVLA", WARM), ("OpenVLA-OFT", GREY), ("UWM", "#6c8fbf")]
    cols = ["Spatial", "Object", "Goal", "Long", "평균"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=170, gridspec_kw={"width_ratios": [3.2, 1]})
    ax = axes[0]
    x = np.arange(5)
    for j, (m, c) in enumerate(methods[:3]):
        vals = T1[m][0]
        n = [500, 500, 500, 500, 2000]
        lo = [100 * wilson(round(v / 100 * nn), nn)[0] for v, nn in zip(vals, n)]
        hi = [100 * wilson(round(v / 100 * nn), nn)[1] for v, nn in zip(vals, n)]
        xs = x + (j - 1) * 0.22
        ax.errorbar(xs, vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="o", color=c, ms=4.5, capsize=2.5, lw=1.1, label=m)
    ax.set_xticks(x, cols, fontsize=9)
    ax.set_ylim(92, 100.4)
    ax.set_ylabel("성공률 (%)", fontsize=9)
    ax.set_title("상위 세 방법: 막대는 Wilson 95% 구간 (스위트당 500회 가정)", fontsize=9.5)
    ax.legend(fontsize=8, loc="lower left", ncol=3, frameon=False)
    p = {c["vs"] + c["suite"]: c["p"] for c in REC["V3_libero_tests"]["n_per_suite_500"]}
    ax.text(4, 93.0, f"평균 대 CogVLA p = {p['CogVLAAverage(합산)']:.2f}\n대 OFT p = {p['OpenVLA-OFTAverage(합산)']:.2f}",
            ha="center", fontsize=7.8, color=INK)
    ax2 = axes[1]
    d = [T1["JOPAT"][0][i] - T1["UWM"][0][i] for i in range(4)]
    ax2.bar(np.arange(4), d, color=["#b7c6dd", "#b7c6dd", "#b7c6dd", ACC], width=0.6)
    for i, v in enumerate(d):
        ax2.text(i, v + 0.4, f"+{v:.1f}", ha="center", fontsize=8)
    ax2.set_xticks(np.arange(4), ["Spa", "Obj", "Goal", "Long"], fontsize=8.5)
    ax2.set_ylim(0, 22)
    ax2.set_ylabel("JOPAT - UWM (점)", fontsize=9)
    ax2.set_title("픽셀 WAM(UWM)과의 차이", fontsize=9.5)
    return finish(fig, axes, "own_libero_suites")


def plot_real():
    order = ["JOPAT (표 2, 4, 5)", "w/o visibility (표 5)", "ACT (표 2)", "Latent-only (표 4)", "UWM (표 2)",
             "Track-only (표 4)", "w/o pretrain (그림 4)"]
    label = {"JOPAT (표 2, 4, 5)": "JOPAT", "w/o visibility (표 5)": "가시성 제거", "ACT (표 2)": "ACT",
             "Latent-only (표 4)": "잠재만", "UWM (표 2)": "UWM", "Track-only (표 4)": "궤적만", "w/o pretrain (그림 4)": "사전학습 없음"}
    comp = {c["vs"]: c for c in REC["V5_real_robot"]["jopat_vs"]}
    fig, ax = plt.subplots(figsize=(8.4, 3.9), dpi=170)
    for i, m in enumerate(order):
        k = sum(v // 10 for v in RR[m])
        lo, hi = wilson(k, 40)
        c = ACC if i == 0 else GREY
        ax.bar(i, 100 * k / 40, color=c if i == 0 else LIGHT, width=0.62)
        ax.plot([i, i], [100 * lo, 100 * hi], color=INK, lw=1.0)
        ax.text(i, 100 * hi + 2, f"{k}/40", ha="center", fontsize=8)
        if m in comp:
            ax.text(i, 3, f"p={comp[m]['cmh']['p']:.3f}" if comp[m]["cmh"]["p"] >= 0.001 else "p<0.001",
                    ha="center", fontsize=7.2, color="white" if 100 * k / 40 > 12 else INK)
    ax.set_xticks(range(len(order)), [label[m] for m in order], fontsize=8.5)
    ax.set_ylim(0, 85)
    ax.set_ylabel("성공률 (%, 과제 4개 x 10회)", fontsize=9)
    ax.set_title("실로봇 SO-101: 세로선은 Wilson 95% 구간, 막대 안 p는 JOPAT 대비 과제 층화 CMH (보정 전)", fontsize=9)
    return finish(fig, [ax], "own_real_robot")


def plot_sources():
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7), dpi=170)
    ax = axes[0]
    labs = ["사전학습 없음\n(표 6)", "잠재만\n(표 3, DROID)", "Joint\n(표 3, 6)"]
    vals = [66.1, 77.4, 96.4]
    ax.bar(range(3), vals, color=[LIGHT, GREY, ACC], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3), labs, fontsize=8.3)
    ax.set_ylim(0, 110)
    ax.set_ylabel("성공률 (%)", fontsize=9)
    ax.set_title("LIBERO-Long, 시연 50개", fontsize=9.5)
    ax2 = axes[1]
    labs2 = ["사전학습 없음\n(그림 4)", "잠재만\n(표 4)", "가시성 제거\n(표 5)", "Joint\n(표 2, 4, 5)"]
    vals2 = [10.0, 35.0, 47.5, 57.5]
    ax2.bar(range(4), vals2, color=[LIGHT, GREY, "#6c8fbf", ACC], width=0.6)
    for i, v in enumerate(vals2):
        ax2.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.5)
    ax2.set_xticks(range(4), labs2, fontsize=8.3)
    ax2.set_ylim(0, 75)
    ax2.set_ylabel("평균 성공률 (%)", fontsize=9)
    ax2.set_title("실로봇 SO-101, 과제당 10회", fontsize=9.5)
    return finish(fig, axes, "own_gain_sources")


def plot_ood():
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=170)
    styles = {"JOPAT": (ACC, "o"), "pi0.5 fine-tuned": (WARM, "s"), "UWM": ("#6c8fbf", "^"), "Diffusion Policy": (GREY, "D")}
    x = np.arange(5)
    for j, (m, (c, mk)) in enumerate(styles.items()):
        ax.plot(x + (j - 1.5) * 0.12, [100 * v for v in T7[m][0]], mk, color=c, ms=6, label=f"{m.replace('pi0.5', 'π0.5')} (평균 {100 * T7[m][1]:.0f})")
    ax.set_xticks(x, T7_TASKS, fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("성공률 (%)", fontsize=9)
    ax.set_title("표 7 수정 LIBERO-Long: 과제별 최고는 π0.5 셋, JOPAT 둘", fontsize=9.5)
    ax.legend(fontsize=7.8, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    return finish(fig, [ax], "own_ood_table7")


def plot_toy():
    s = TOY["summary"]
    variants = ["random", "pixel", "track", "track_novis", "joint"]
    vlab = {"random": "학습 안 함", "pixel": "픽셀", "track": "궤적 + 가시성", "track_novis": "궤적만", "joint": "픽셀 + 궤적"}
    conds = [("nuis_off", "id", "방해 없음", LIGHT), ("nuis_on", "id", "조명·질감 방해", "#6c8fbf"), ("nuis_on", "ood", "방해 + 조명 이동", ACC)]
    fig, ax = plt.subplots(figsize=(8.4, 3.9), dpi=170)
    x = np.arange(len(variants))
    for j, (pref, key, lab, c) in enumerate(conds):
        m = [s[f"{pref}_z8_{v}"][key]["pos_rmse_px"] for v in variants]
        r = [s[f"{pref}_z8_{v}"][key]["pos_rmse_range"] for v in variants]
        xs = x + (j - 1) * 0.26
        ax.bar(xs, m, width=0.25, color=c, label=lab)
        ax.vlines(xs, [a for a, _ in r], [b for _, b in r], color=INK, lw=0.9)
    ref = TOY["reference_std"]["pos_px"]
    ax.axhline(ref, color=WARM, ls="--", lw=1.0)
    ax.text(4.45, ref + 0.08, f"평균만 맞히는 탐침 {ref:.2f} px", color=WARM, fontsize=7.8, ha="right")
    ax.set_xticks(x, [vlab[v] for v in variants], fontsize=8.8)
    ax.set_ylim(0, 4.4)
    ax.set_ylabel("위치 탐침 RMSE (px, 낮을수록 좋음)", fontsize=9)
    ax.set_title("토이 T1: 학습 목표별 잠재(8차원)의 선형 위치 탐침 (시드 3개, 세로선은 최소-최대)", fontsize=9.3)
    ax.legend(fontsize=8, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    return finish(fig, [ax], "own_toy_probe")


def main():
    oks = [plot_libero(), plot_real(), plot_sources(), plot_ood(), plot_toy()]
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout ok" if all(oks) else "layout 문제 있음")


if __name__ == "__main__":
    main()
