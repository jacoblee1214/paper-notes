"""우리가 만든 그래프 세 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_table2_tradeoff.png : 표 II의 타격률(strike)과 Frechet 거리(로그)를 변형별로 그린 산점도 (평균 +- 시드 std)
own_pvalues.png         : 논문의 비교 서술 열 가지에 대한 Welch p (시드 3개, 표준편차 정의 두 가지)
own_toy_following.png   : 토이 T1, 조건과 어긋난 입력에서 투영 참조의 조건 추종률 (tau_s, N별)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
선행: analysis/recompute.py, analysis/toy_projection.py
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
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c8641e"

T2 = {  # (strike mean, sd), (frechet mean, sd)
    "Task only": ((.08, .08), (311, 160)), "AMP 무조건": ((.03, .0), (9.0, 6.3)), "AMP 조건": ((.59, .10), (5.6, 1.7)),
    "SMP 무조건": ((.02, .0), (37.7, .4)), "SMP 조건": ((.80, .05), (17.9, 3.2)),
    "FMP 무조건": ((.07, .01), (32.3, 2.1)), "FMP 조건": ((.81, .08), (14.5, .2)),
}


def plot_tradeoff():
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"Task": GREY, "AMP": "#6a9f58", "SMP": ORG, "FMP": ACC}
    for name, ((sm, ss), (fm, fs)) in T2.items():
        c = colors[name.split()[0]]
        filled = "조건" in name and "무조건" not in name
        ax.errorbar(sm, fm, xerr=ss, yerr=fs, fmt="o" if filled else "s", color=c, mfc=c if filled else "white",
                    capsize=2, lw=1, ms=6)
        ax.annotate(name, (sm, fm), textcoords="offset points", xytext=(5, 5), fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 30, 100, 300])
    ax.set_yticklabels(["5", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlabel("타격률 (strike, 높을수록 좋음)")
    ax.set_ylabel("Frechet 거리 (낮을수록 좋음, 로그)")
    ax.set_title("표 II: 과제 성공과 동작 품질 (평균 ± 시드 SD, 시드 3개)", fontsize=9.5)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "own_table2_tradeoff.png", dpi=170)
    plt.close(fig)


def plot_p():
    rec = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
    pick = [
        ("표 II 타격률 FMP 대 SMP", "V3_table2_pairs", "strike: FMP cond vs SMP cond"),
        ("표 II 명령 타법 FMP 대 SMP", "V3_table2_pairs", "cmd_stroke: FMP cond vs SMP cond"),
        ("표 II 타격률 FMP 대 AMP", "V3_table2_pairs", "strike: FMP cond vs AMP cond"),
        ("표 II 착지 오차 FMP 대 AMP", "V3_table2_pairs", "landing_err: FMP cond vs AMP cond"),
        ("표 II Frechet FMP 대 AMP (AMP가 낮음)", "V3_table2_pairs", "frechet: FMP cond vs AMP cond"),
        ("표 II Frechet 조건 대 무조건 (FMP)", "V3_table2_pairs", "frechet: FMP cond vs FMP uncond"),
        ("표 III 상자 성공 조건 대 무조건", "V5_table3_pairs", "place: Cond vs Uncond"),
        ("표 III 상자 성공 조건 대 task-only", "V5_table3_pairs", "place: Cond vs Task only"),
        ("표 IV AMP 고정 대 task-only (목표)", "V6_table4_pairs", "goal: AMP frozen vs Task only"),
        ("표 IV FMP 대 SMP (목표)", "V6_table4_pairs", "goal: FMP vs SMP"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for i, (lab, key, name) in enumerate(pick):
        row = next(r for r in rec[key] if r["comparison"] == name)
        p1, p0 = row["welch_p_if_sample_sd"], row["welch_p_if_population_sd"]
        ax.plot([p1, p0], [i, i], color=GREY, lw=2, zorder=1)
        ax.scatter([p1], [i], color=ACC, zorder=2, s=22)
        ax.scatter([p0], [i], color=ORG, zorder=2, s=22, marker="s")
    ax.axvline(0.05, color=INK, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1])
    ax.set_xticklabels(["0.01", "0.1", "1"])
    ax.set_yticks(range(len(pick)))
    ax.set_yticklabels([p[0] for p in pick], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Welch p (파랑: ± = 표본 SD 가정, 주황: 모집단 SD 가정, 점선 0.05)")
    ax.set_title("시드 3개 비교의 p 값 (표의 평균과 SD만 사용한 재계산)", fontsize=9.5)
    ax.grid(alpha=.25, axis="x")
    fig.tight_layout()
    fig.savefig(FIG / "own_pvalues.png", dpi=170)
    plt.close(fig)


def plot_toy():
    res = json.loads((ANA / "toy_projection_results.json").read_text(encoding="utf-8"))["T1_condition_following_rate"]
    taus = res["taus"]
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    cm = plt.cm.Blues(np.linspace(0.35, 1.0, 5))
    for c, (N, curve) in zip(cm, res["by_N"].items()):
        ax.plot(taus, curve, "-o", ms=3.5, color=c, label=f"N={N}")
    # 논문 본문 수치(그림 9a, tau_s = 0.7): N=1 70%, N=16 24%
    ax.scatter([0.7, 0.7], [0.70, 0.24], marker="x", color=ORG, zorder=5, label="논문 본문 수치 (τs=0.7)")
    ax.set_xlabel("투영 시간 τs")
    ax.set_ylabel("조건을 따르는 참조 비율")
    ax.set_title("토이 T1: 최적 속도장에서의 조건 추종률 (입력은 다른 모드)", fontsize=9.5)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_following.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_tradeoff()
    plot_p()
    plot_toy()
    print("figures written to", FIG)
