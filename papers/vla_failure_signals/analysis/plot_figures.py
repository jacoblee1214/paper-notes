"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 수치와 우리 계산을 다시 그림).

own_gap_vs_strongest.png : 표 1·2의 18칸에서 Ours와 그 칸의 가장 강한 기준선의 차이, 시드 3개 평균±표준편차로 만든 ±2 SE
own_cp_false_alarm.png   : 공식 코드의 띠 규칙(np.quantile)과 등각 순위 규칙의 오경보율, 보정 성공 궤적 수에 따라
own_toy_methods.png      : 합성 toy에서 다섯 학습 방식의 궤적 AUROC, bACC, τ 앞 시점의 점수 분리
own_selection_bias.png   : 시험 분할 bACC로 후보 K개 중 고를 때 보고 값이 참값보다 높아지는 정도(모형 가정)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
먼저 recompute.py, toy_conformal.py, toy_coarse_supervision.py의 결과 JSON이 있어야 한다.
"""
import json
import math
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
from recompute import METRICS, T1_OPENVLA, T1_PI0, T2_PI05  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TCP = json.loads((ANA / "toy_conformal_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_coarse_supervision_results.json").read_text(encoding="utf-8"))
MET_KO = {"seen_bACC": "본 과제 bACC", "seen_wACC": "본 과제 wACC", "seen_TWA": "본 과제 TWA",
          "unseen_bACC": "새 과제 bACC", "unseen_wACC": "새 과제 wACC", "unseen_TWA": "새 과제 TWA"}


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
    return not out and not over


def plot_gap():
    rows = []
    for tname, tab, label in (("T1_OpenVLA", T1_OPENVLA, "OpenVLA"), ("T1_pi0", T1_PI0, "pi0"), ("T2_pi05_VLABench", T2_PI05, "pi0.5 VLABench")):
        for j, m in enumerate(METRICS):
            base = max((k for k in tab if k != "Ours"), key=lambda k: tab[k][j][0])
            o, b = tab["Ours"][j], tab[base][j]
            se = math.sqrt(o[1] ** 2 / 3 + b[1] ** 2 / 3)
            rows.append((f"{label} · {MET_KO[m]} (대 {base})", o[0] - b[0], se))
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8.4, 6.6), dpi=170)
    for yi, (lab, d, se) in zip(y, rows):
        color = ACC if d - 2 * se > 0 else (WARM if d < 0 else GREY)
        ax.errorbar(d, yi, xerr=2 * se, fmt="o", color=color, ms=4, capsize=2.5, lw=1.1)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.6)
    ax.set_xlabel("Ours - 그 칸의 가장 강한 기준선 (막대: +-2 SE, 시드 3개의 표준편차에서)", fontsize=8.8)
    w = REC["welch_vs_strongest_baseline"]
    ax.set_title(f"표 1·2의 18칸: Ours가 1등인 칸 17개, Welch p < 0.05인 칸 {w['p_below_0.05']}개 (Holm 뒤 {w['holm_below_0.05']}개)", fontsize=9.4)
    ax.set_xlim(-0.2, 0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_gap_vs_strongest")
    fig.savefig(FIG / "own_gap_vs_strongest.png")
    plt.close(fig)


def plot_cp():
    summ = TCP["part_a_false_alarm"]["summary"]
    Cs = sorted(int(c) for c in summ)
    code = [summ[str(c)]["code_mc_mean_fa"] for c in Cs]
    conf = [summ[str(c)]["conformal_mc_mean_fa"] for c in Cs]
    uni = [summ[str(c)]["code_uniform_mean_fa"] for c in Cs]
    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=170)
    ax.plot(Cs, code, "o-", color=WARM, lw=1.8, label="공식 코드 규칙 (np.quantile, 몬테카를로)")
    ax.plot(Cs, uni, "--", color=WARM, lw=0.9, label="공식 코드 규칙 (해석 값, 균등 점수)")
    ax.plot(Cs, conf, "s-", color=ACC, lw=1.8, label="등각 순위 규칙 (몬테카를로)")
    ax.axhline(0.2, color=INK, lw=0.9, ls=":")
    ax.text(60, 0.205, "평균 α = 0.2", fontsize=8.5, color=INK)
    marks = {7: "실로봇\n본 과제", 18: "OpenVLA\n본 과제", 29: "pi0\n본 과제", 54: "OpenVLA\n새 과제", 88: "pi0\n새 과제"}
    for c, lab in marks.items():
        ax.annotate(lab, (c, summ[str(c)]["code_mc_mean_fa"]), xytext=(c, 0.31 if c != 7 else 0.255), fontsize=7.4,
                    ha="center", color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.set_xlabel("보정에 쓰는 성공 궤적 수 C (앞 30%는 평균·폭, 나머지 70%는 분위수)", fontsize=9)
    ax.set_ylabel("새 성공 궤적의 오경보율 (α = 0.15, 0.2, 0.25 평균)", fontsize=9)
    ax.set_ylim(0.08, 0.36)
    ax.set_xlim(0, 95)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.set_title("교환 가능한 성공 궤적에서도 공식 코드의 띠는 C가 작을 때 α보다 자주 경보합니다", fontsize=9.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_cp_false_alarm")
    fig.savefig(FIG / "own_cp_false_alarm.png")
    plt.close(fig)


def plot_toy():
    S = TOY["summary"]
    methods = ["uniform", "mil_max", "inter", "inter_intra", "oracle_step"]
    names = ["균일 표지\nBCE", "최댓값\nMIL", "식 2만", "식 2 + 식 3", "참 onset\n표지(참고)"]
    panels = [("AUROC", "궤적 AUROC (최대 점수)"), ("code_bACC", "bACC (공식 코드 띠)"),
              ("pre_onset_vs_success_step_AUROC", "τ 앞 시점 대 성공 시점 AUROC")]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), dpi=170)
    x = np.arange(len(methods))
    for ax, (key, title) in zip(axes, panels):
        for k, (split, color, off) in enumerate((("seen", ACC, -0.18), ("unseen", WARM, 0.18))):
            m = [S[me][split][key]["mean"] for me in methods]
            sd = [S[me][split][key]["sd"] for me in methods]
            ax.bar(x + off, m, width=0.34, color=color, yerr=sd, capsize=2, error_kw=dict(lw=0.8),
                   label="본 과제" if split == "seen" else "새 과제")
        ax.set_xticks(x, names, fontsize=7.2)
        ax.set_title(title, fontsize=9)
        lo = 0.35 if key.startswith("pre") else 0.4
        ax.set_ylim(lo, 1.02)
        if key.startswith("pre"):
            ax.axhline(0.5, color=INK, lw=0.8, ls=":")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7.8, loc="lower right")
    fig.suptitle(f"합성 toy (시드 {len(TOY['seeds'])}개, 막대는 시드 표준편차): 최댓값 기반 세 방식은 비슷하고 균일 표지가 낮습니다", fontsize=9.6)
    fig.tight_layout()
    check_layout(fig, "own_toy_methods")
    fig.savefig(FIG / "own_toy_methods.png")
    plt.close(fig)


def plot_selection():
    rows = TCP["part_c_selection_bias"]["rows"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=170)
    colors = {0.0: WARM, 0.5: "#d99a7c", 0.8: ACC, 0.95: "#8fb0d9"}
    for rho, c in colors.items():
        r = [x for x in rows if x["rho"] == rho and x["true_spread"] == 0.0]
        ax.plot([x["K"] for x in r], [100 * x["reported_minus_true_mean"] for x in r], "o-", color=c, lw=1.6,
                label=f"후보 사이 평가 오차 상관 ρ = {rho}")
    ax.set_xscale("log")
    ax.set_xticks([25, 125, 625], ["25", "125", "625\n(정책별 격자 크기)"], fontsize=8.5)
    ax.set_xlabel("후보 수 K", fontsize=9)
    ax.set_ylabel("고른 후보의 보고 bACC - 참 bACC (%p)", fontsize=9)
    se = TCP["part_c_selection_bias"]["se_mean_bacc_one_seed"]
    ax.set_title(f"시험 분할 평균 bACC로 고를 때의 낙관 편향 (평가 오차 SE {100 * se:.1f}%p 가정, 후보 참값 같음)", fontsize=9.2)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.set_ylim(0, 8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_selection_bias")
    fig.savefig(FIG / "own_selection_bias.png")
    plt.close(fig)


def main():
    plot_gap()
    plot_cp()
    plot_toy()
    plot_selection()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
