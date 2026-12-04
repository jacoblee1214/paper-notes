"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_reaction.png : 표 7의 반응 시간 분포 U(a, b)와 기댓값, 표 3 확률의 재계산
own_realrobot.png: 표 8 탁구 점수(15회)와 표 9 두 과제(35회, 10회)의 평균과 논문의 구간
own_schedule.png : 식 5의 hit time u_i와 학습에서 앞쪽 행동이 노이즈를 받는 비율 (rho 분포 두 가지)
own_toy_has.png  : 토이 K1의 곧음과 첫 행동 정확도, 혼합 확률 p의 효과
먼저 python3 analysis/recompute.py 와 toy_has.py 를 실행해 결과 JSON을 만들어 둘 것.
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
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
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c2571a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))


def plot_reaction():
    T7 = {("4090", "π0.5"): {"Sync": (80.0, 260.0), "Async": (80.0, 180.0), "FASTER": (62.1, 162.1)},
          ("4060", "π0.5"): {"Sync": (303.3, 939.9), "Async": (303.3, 636.6), "FASTER": (238.6, 505.3)},
          ("4090", "X-VLA"): {"Sync": (113.7, 360.7), "Async": (113.7, 247.0), "FASTER": (44.8, 111.5)},
          ("4060", "X-VLA"): {"Sync": (399.5, 1199.0), "Async": (399.5, 799.5), "FASTER": (129.2, 329.2)}}
    probs = {(r["gpu"], "π0.5" if r["model"] == "pi05" else "X-VLA"): r for r in REC["V3_table3_probabilities(calc, reported)"]}
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4))
    cols = {"Sync": GREY, "Async": ACC, "FASTER": ORG}
    for ax, (key, rows) in zip(axes.ravel(), T7.items()):
        for k, (a, b) in rows.items():
            h = 1.0 / (b - a)
            ax.fill_between([a, b], 0, h, color=cols[k], alpha=0.25, step=None)
            ax.plot([a, a, b, b], [0, h, h, 0], color=cols[k], lw=1.4, label=f"{k}  U({a:.0f}, {b:.0f})")
            ax.axvline((a + b) / 2, color=cols[k], lw=0.8, ls=":")
        pr = probs[key]
        ax.set_title(f"RTX {key[0]}, {key[1]}  (FASTER가 Async보다 빠를 확률 {pr['FASTER_vs_Async'][0]:.2f})", fontsize=9)
        ax.set_xlabel("반응 시간 (ms)", fontsize=8)
        ax.set_yticks([])
        ax.legend(fontsize=7, frameon=False)
        ax.tick_params(labelsize=8)
    fig.suptitle("표 7의 반응 시간 분포(균등)와 기댓값(점선). 표 3의 확률을 다시 계산했습니다", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_reaction.png", dpi=170)
    plt.close(fig)


def plot_real():
    tt = {"4090": {"Sync": (0, 0, 0), "Naive Async": (0.2, 0.075, 0.325), "Training-time RTC": (0.533, 0.3, 0.767), "FASTER": (0.8, 0.667, 0.933)},
          "4060": {"Sync": (0, 0, 0), "Naive Async": (0.2, 0.067, 0.333), "Training-time RTC": (0.3, 0.133, 0.5), "FASTER": (0.467, 0.333, 0.567)}}
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    names = ["Sync", "Naive Async", "Training-time RTC", "FASTER"]
    w = 0.38
    for gi, (gpu, rows) in enumerate(tt.items()):
        x = np.arange(4) + (gi - 0.5) * w
        m = np.array([rows[k][0] for k in names])
        lo = np.array([rows[k][1] for k in names])
        hi = np.array([rows[k][2] for k in names])
        ax.bar(x, m, w, color=[ACC if gi == 0 else "#8fb0d9"] * 4, label=f"RTX {gpu}")
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, capsize=2.5, lw=1)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["Sync", "Naive\nAsync", "Training-\ntime RTC", "FASTER"], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("점수 (15회 평균)")
    ax.set_title("탁구 (표 8, 논문의 96% 구간)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=8)

    t9 = {r["task"] + "|" + r["method"]: r for r in REC["V7_real_robot"]["table9"]}
    for ax, task, n, title in ((axes[1], "pi05/PickBeverage", 35, "Pick Beverage (표 9, 35회, 세로축 0.5부터)"), (axes[2], "pi05/FoldTowel", 10, "Fold Towel (표 9, 10회, 세로축 0.5부터)")):
        names2 = ["Sync", "Async", "RTC", "FASTER"]
        m = np.array([t9[f"{task}|{k}"]["mean"] for k in names2])
        lo = np.array([t9[f"{task}|{k}"]["CI"][0] for k in names2])
        hi = np.array([t9[f"{task}|{k}"]["CI"][1] for k in names2])
        ax.bar(np.arange(4), m, 0.6, color=[GREY, GREY, GREY, ACC])
        ax.errorbar(np.arange(4), m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, capsize=2.5, lw=1)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(["Sync", "Naive\nAsync", "Training-\ntime RTC", "FASTER"], fontsize=8)
        ax.set_ylim(0.5, 1.05)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle("실로봇 점수와 논문이 적은 부트스트랩 구간 (우리가 다시 그림)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_realrobot.png", dpi=170)
    plt.close(fig)


def plot_schedule():
    H, a, u0 = 50, 0.6, 0.9
    i = np.arange(H)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axes[0]
    for al, c in ((0.4, "#8fb0d9"), (0.6, ACC), (0.7, ORG), (1.0, GREY)):
        ax.plot(i, (1 - (i / (H - 1)) ** al) * u0, color=c, label=f"α = {al}")
    ax.set_xlabel("행동 위치 i (H = 50)")
    ax.set_ylabel("hit time u_i (N = 10, u0 = 0.9)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("식 5 (v2·v3 형태)의 hit time", fontsize=9)
    ax.tick_params(labelsize=8)
    ax = axes[1]
    u = (1 - (i / (H - 1)) ** a) * u0
    ax.plot(i, 1 - u, color=ACC, label="ρ ~ U(0,1) (논문 알고리즘 1)")
    ax.plot(i, 1 - u ** 1.5, color=ORG, label="ρ ~ Beta(1.5, 1) (공개 코드)")
    ax.set_xlabel("행동 위치 i")
    ax.set_ylabel("HAS 가지에서 τ_i > 0 인 비율")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("앞쪽 행동이 노이즈 입력을 받는 비율 (α = 0.6)", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_schedule.png", dpi=170)
    plt.close(fig)


def plot_toy():
    toy = json.loads((ANA / "toy_has_results.json").read_text(encoding="utf-8"))
    S = toy["straightness_const_model(mean_of_seeds)"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
    ax = axes[0]
    ax.plot(range(len(S)), S, color=ACC, marker="o", ms=3)
    ax.set_xlabel("행동 위치 i (H = 16)")
    ax.set_ylabel("곧음 S(A_i), 작을수록 곧음")
    ax.set_title("토이: 앞쪽 행동의 경로가 곧음", fontsize=9)
    ax.tick_params(labelsize=8)

    rows = {s["desc"]: s for s in toy["samples"]}
    ax = axes[1]
    keys = [("상수 일정 10 단계 (기준)", "상수\n10단계"), ("상수 일정 1 단계", "상수\n1단계"),
            ("혼합 학습 모델, HAS 10 단계 (FASTER)", "혼합 p=.5\nHAS"), ("혼합 학습(rho ~ Beta(1.5,1)), HAS 10 단계", "혼합 p=.5\nBeta"),
            ("HAS만 학습(p = 1), HAS 10 단계", "p=1\nHAS")]
    vals = [rows[k]["first_action_abs_err_final"][0] for k, _ in keys]
    sds = [rows[k]["first_action_abs_err_final"][1] for k, _ in keys]
    ax.bar(range(len(keys)), vals, yerr=sds, color=[GREY, GREY, ORG, "#e6a77a", GREY], capsize=2.5)
    ax.axhline(toy["first_action_noise_floor_abs"], color=INK, lw=0.8, ls=":")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([n for _, n in keys], fontsize=7)
    ax.set_ylabel("첫 행동 평균 절대 오차")
    ax.set_title("첫 행동 오차 (점선: 데이터 잡음)", fontsize=9)
    ax.tick_params(labelsize=8)

    ax = axes[2]
    keys2 = [("상수 일정 10 단계 (기준)", "상수 10"), ("상수 일정 1 단계", "상수 1"), ("혼합 학습 모델, HAS 10 단계 (FASTER)", "혼합 HAS"),
             ("HAS만 학습(p = 1), HAS 10 단계", "p=1 HAS")]
    late = [rows[k]["nearest_mode_mse_late(9-15)"][0] for k, _ in keys2]
    ax.bar(range(len(keys2)), late, color=[GREY, GREY, ORG, GREY])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(range(len(keys2)))
    ax.set_xticklabels([n for _, n in keys2], fontsize=8)
    ax.set_ylabel("뒤쪽 행동 (9–15)의 가까운 모드까지 제곱거리")
    ax.set_title("뒤쪽 행동의 품질 (로그 축)", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.suptitle("토이 K1 (합성 분포, 시드 3개 평균): 전제를 직접 넣은 메커니즘 검사", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_has.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_reaction()
    plot_real()
    plot_schedule()
    plot_toy()
    print("wrote figures to", FIG)
