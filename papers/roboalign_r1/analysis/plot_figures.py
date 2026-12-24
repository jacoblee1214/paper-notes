"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 수치와 우리 계산을 다시 그림).

own_table1_total.png : 표 1 합계와 표준편차, R1 대 iVideoGPT 차이의 Welch p를 표본 수 가정에 따라
own_judge_human.png  : 표 31 판정기-사람 Pearson의 Fisher 95% 구간(n = 50)과 표 32 사람 평가 승률의 Wilson 구간(n 가정 150, 50)
own_swr_prompt.png   : 프레임별 생성 위치(문맥 + 토큰)와 학습 시퀀스 길이 1931, 표 25의 보고 값과 배치 공식 값
own_toy_goodhart.png : toy T1, 학생 점수 best-of-N 선택에서 학생·교사·독립 판정기·실제 품질로 잰 향상
own_toy_swr.png      : toy T2, 세 오차 모형에서 창 크기 W별 프레임 평균 오차(AR = 1)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
그래프 글자에는 빼기 기호 U+2212 대신 ASCII '-'를 쓴다.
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
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3d8a5a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TG = json.loads((ANA / "toy_judge_goodhart_results.json").read_text(encoding="utf-8"))
TS = json.loads((ANA / "toy_swr_window_results.json").read_text(encoding="utf-8"))
LAYOUT = {}


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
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
    bad = sorted({ch for _, b in boxes for ch in _} & {"\u2212"})
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}, U+2212 {len(bad)}", out[:3], over[:3])
    LAYOUT[name] = {"texts": len(boxes), "out": len(out), "overlap": len(over)}


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_table1():
    rows = REC["V1_table1"]["rows"]
    names = list(rows)
    grp = {"Kling 2.6": "c", "Runway Gen-4.5": "c", "MiniMax Hailuo 02": "c", "Luma Dream Machine": "c",
           "RLVR-World": "e", "iVideoGPT": "e", "RoboDreamer": "e", "Vid2World": "e", "Wan2.2-TI2V-5B (LoRA)": "x", "RoboAlign-R1": "o"}
    col = {"c": "#6c8fbf", "o": WARM, "e": GREEN, "x": "#8a6fb0"}
    order = sorted(names, key=lambda k: rows[k]["reported_total"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 5.4), dpi=170, gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(order))
    ax.barh(y, [rows[k]["reported_total"] for k in order], xerr=[rows[k]["reported_total_sd"] for k in order],
            color=[col.get(grp.get(k, ""), GREY) for k in order], height=0.65, error_kw=dict(lw=0.8, capsize=2))
    ax.set_yticks(y, order, fontsize=7.5)
    ax.set_xlabel("RoboAlign-Judge 합계 (0-10, 막대 끝 선 = 표준편차)", fontsize=8.5)
    ax.set_xlim(0, 10)
    ax.set_title("표 1 합계: 같은 판정기 계열로 잰 값", fontsize=9.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col["o"], label="RoboAlign-R1"), Patch(color=col["e"], label="로봇 세계 모델"),
                       Patch(color=col["c"], label="상용 영상 모델"), Patch(color=GREY, label="공개 영상 모델"),
                       Patch(color=col["x"], label="Wan2.2 LoRA")], fontsize=7, loc="lower right")
    clean(ax)
    h = REC["V1_table1"]["headline"]
    ns = [int(n) for n in h["Total"]["welch_p_by_n_per_arm"]]
    for key, lab, c, mk in (("Total", "합계 +0.78 (+10.1%)", WARM, "o"), ("Manip", "조작 성공 +0.12 (+7.5%)", ACC, "s"),
                            ("Instr", "지시 따르기 +0.12 (+4.6%)", GREEN, "^")):
        bx.plot(ns, [h[key]["welch_p_by_n_per_arm"][str(n)] for n in ns], marker=mk, color=c, lw=1.4, ms=4, label=lab)
    bx.axhline(0.05, color=INK, ls="--", lw=0.8)
    bx.text(3.2, 0.065, "p = 0.05", fontsize=8)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_ylim(1e-12, 1)
    bx.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    bx.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    yt = [1e-12, 1e-9, 1e-6, 1e-3, 1]
    bx.set_yticks(yt, ["1e-12", "1e-9", "1e-6", "0.001", "1"], fontsize=8)
    bx.set_xticks(ns, [str(n) for n in ns], fontsize=8)
    bx.set_xlabel("가정한 표본 수 (집단마다, 논문에 없음)", fontsize=8.5)
    bx.set_ylabel("Welch 양측 p (R1 대 iVideoGPT)", fontsize=8.5)
    bx.set_title("표본 수에 따라 달라지는 유의성", fontsize=9.5)
    bx.legend(fontsize=7.5, loc="lower left")
    clean(bx)
    fig.tight_layout()
    check_layout(fig, "own_table1_total")
    fig.savefig(FIG / "own_table1_total.png")
    plt.close(fig)


def plot_judge_human():
    J = REC["V6_table31"]["judges"]
    names = list(J)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=170, gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(names))[::-1]
    for yi, k in zip(y, names):
        lo, hi = J[k]["pearson_ci95"]
        c = WARM if k == "RoboAlign-Judge" else (ACC if k.startswith(("GPT", "Gemini", "Claude")) else GREY)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2)
        ax.plot([J[k]["pearson"]], [yi], "o", color=c, ms=5)
    f22 = REC["V6_table31"]["figure22_legend"]
    ax.plot([f22["ours"]], [y[names.index("RoboAlign-Judge")]], "D", mfc="none", mec=WARM, ms=6, label="그림 22 범례 값 (0.98, 0.92)")
    ax.plot([f22["gpt41"]], [y[names.index("GPT-4.1")]], "D", mfc="none", mec=ACC, ms=6)
    ax.set_yticks(y, names, fontsize=7.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("사람 합계 점수와의 Pearson (점 = 표 31, 선 = Fisher 95% 구간, n = 50)", fontsize=8)
    ax.set_title("표 31: 판정기끼리의 비교 (세계 모델 순위 재채점이 아님)", fontsize=9.2)
    ax.legend(fontsize=7.5, loc="lower left")
    clean(ax)
    v7 = REC["V7_table32"]
    comps = ["vs iVideoGPT", "vs Wan2.2-TI2V-5B (LoRA)", "vs RLVR-World"]
    labs = ["대 iVideoGPT", "대 Wan2.2 LoRA", "대 RLVR-World"]
    for i, comp in enumerate(comps):
        for dn, off, c in ((150, -0.12, ACC), (50, 0.12, GREY)):
            d = v7[f"n{dn}"][f"{comp}/win"]
            lo, hi = d["win_rate_wilson95"]
            bx.plot([i + off, i + off], [100 * lo, 100 * hi], color=c, lw=2)
            bx.plot([i + off], [100 * d["wins"] / dn], "o", color=c, ms=5,
                    label=(f"n = {dn} 가정" + (" (12개 비율이 모두 k/150)" if dn == 150 else " (영상 50개 군집 가정)")) if i == 0 else None)
    bx.axhline(50, color=INK, ls="--", lw=0.8)
    bx.set_xticks(range(3), labs, fontsize=8)
    bx.set_ylim(35, 90)
    bx.set_ylabel("전체 승률 (%, 무승부 10-14% 포함한 분모)", fontsize=8)
    bx.set_title("표 32 사람 평가: 표본 수가 논문에 없음", fontsize=9.2)
    bx.legend(fontsize=7.3, loc="upper right")
    clean(bx)
    fig.tight_layout()
    check_layout(fig, "own_judge_human")
    fig.savefig(FIG / "own_judge_human.png")
    plt.close(fig)


def positions(W, T=30):
    out, j = [], 0
    for _ in range(T):
        if W != "AR" and j == W:
            j = 0
        out.append(1280 + 93 * (j + 1) + 80)
        j += 1
    return out


def plot_swr_prompt():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=170, gridspec_kw={"width_ratios": [1.4, 1]})
    t = np.arange(1, 31)
    for W, c, lw in (("AR", INK, 1.8), (15, GREY, 1.0), (8, "#6c8fbf", 1.0), (6, WARM, 2.0), (4, GREEN, 1.0)):
        ax.plot(t, positions(W), color=c, lw=lw, label="AR (재인코딩 없음)" if W == "AR" else f"SWR W = {W}")
    ax.axhline(1931, color=ACC, ls="--", lw=1)
    ax.text(16, 2010, "학습 시퀀스 길이 1931 (문맥 1280 + 7 x (80 + 13))", color=ACC, fontsize=8)
    ax.set_xlabel("생성하는 프레임 번호 (30프레임 설정)", fontsize=8.5)
    ax.set_ylabel("그 프레임을 다 만든 뒤의 위치 수", fontsize=8.5)
    ax.set_title("W = 6은 창 끝이 학습 길이와 정확히 같아지는 가장 큰 창", fontsize=9.2)
    ax.legend(fontsize=7.5, loc="upper left")
    clean(ax)
    t25 = REC["V4_swr_efficiency"]["table25"]
    fr = [int(k) for k in t25]
    x = np.arange(len(fr))
    bx.bar(x - 0.18, [t25[str(f)]["AR_reported"] for f in fr], width=0.36, color=GREY, label="표 25 보고 값")
    bx.bar(x + 0.18, [t25[str(f)]["AR_formula"] for f in fr], width=0.36, color=ACC, label="1280 + 93 x 프레임")
    for xi, f in zip(x, fr):
        bx.text(xi - 0.18, t25[str(f)]["AR_reported"] + 600, f"{t25[str(f)]['AR_reported']:,}", ha="center", fontsize=7)
        bx.text(xi + 0.18, t25[str(f)]["AR_formula"] + 600, f"{t25[str(f)]['AR_formula']:,}", ha="center", fontsize=7)
    bx.axhline(8192, color=WARM, ls=":", lw=1)
    bx.text(-0.45, 9000, "최대 위치 8192 (표 10)", color=WARM, fontsize=7.5)
    bx.set_xticks(x, [f"{f}프레임" for f in fr], fontsize=8)
    bx.set_ylim(0, 44000)
    bx.set_ylabel("AR 최대 프롬프트 길이 (토큰)", fontsize=8.5)
    bx.set_title("표 25 외삽 값과 시퀀스 배치 공식", fontsize=9.2)
    bx.legend(fontsize=7.5, loc="upper left")
    clean(bx)
    fig.tight_layout()
    check_layout(fig, "own_swr_prompt")
    fig.savefig(FIG / "own_swr_prompt.png")
    plt.close(fig)


def plot_toy_goodhart():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=170, sharey=True)
    titles = {"A": "A: 가우스 오차 (상관 0.89, 0.88, 0.75)", "B": "B: 교사가 3% 실패 유형을 높게 봄"}
    for ax, case in zip(axes, ("A", "B")):
        rows = TG["cases"][case]
        kl = [r["kl_nats"] for r in rows]
        for key, lab, c, ls in (("student", "학생 점수 (최적화 대상)", GREY, "-"), ("teacher", "교사 점수 (같은 계열 평가)", WARM, "-"),
                                ("independent", "독립 판정기", ACC, "--"), ("true", "실제 품질", INK, "-")):
            ax.plot(kl, [r["gain"][key] for r in rows], color=c, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
        rows0 = TG["cases"][case + "0"]
        ax.plot(kl, [r["gain"]["true"] for r in rows0], color=GREEN, ls=":", lw=1.4, label="실제 품질, 학생 = 교사 (완전 증류)")
        ax.set_xlabel("선택 강도 log N - (N-1)/N (nats, best-of-N)", fontsize=8.5)
        ax.set_title(titles[case], fontsize=9.2)
        clean(ax)
    axes[0].set_ylabel("선택 전 대비 향상 (실제 품질의 표준편차 단위)", fontsize=8.5)
    axes[0].legend(fontsize=7.3, loc="upper left")
    fig.tight_layout()
    check_layout(fig, "own_toy_goodhart")
    fig.savefig(FIG / "own_toy_goodhart.png")
    plt.close(fig)


def plot_toy_swr():
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=170)
    Ws = [w for w in TS["W_grid"] if w != "AR"]
    x = np.arange(len(Ws))
    for key, lab, c, mk in (("A_dq3", "A: 논문 가정 A1-A2 (delta_q = 3 eps)", INK, "o"),
                            ("B_k1_dq3", "B: 학습 길이를 넘으면 한 걸음 오차가 커짐", WARM, "s"),
                            ("C_g3_dq3", "C: 디코딩에 안 보이는 토큰 표류", ACC, "^")):
        s = TS["settings"][key]["by_W"]
        ar = s["AR"]["mean_err"]
        ax.plot(x, [s[w]["mean_err"] / ar for w in Ws], marker=mk, color=c, lw=1.5, ms=4, label=lab)
    ax.axhline(1, color=GREY, ls="--", lw=0.9)
    ax.text(len(Ws) - 1.6, 1.04, "AR = 1", fontsize=8, color=GREY)
    ax.axvline(Ws.index("6"), color=WARM, ls=":", lw=0.9)
    ax.set_xticks(x, [f"W={w}" for w in Ws], fontsize=8)
    ax.set_ylabel("프레임 평균 오차 / AR", fontsize=8.5)
    ax.set_title("toy T2: 논문 가정만으로는 AR이 가장 낫고, W = 6 최적은 길이 모형에서 나옴", fontsize=9.2)
    ax.legend(fontsize=7.5, loc="upper right")
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_toy_swr")
    fig.savefig(FIG / "own_toy_swr.png")
    plt.close(fig)


def main():
    plot_table1()
    plot_judge_human()
    plot_swr_prompt()
    plot_toy_goodhart()
    plot_toy_swr()
    total = sum(v["out"] + v["overlap"] for v in LAYOUT.values())
    print("layout problems total:", total)
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
