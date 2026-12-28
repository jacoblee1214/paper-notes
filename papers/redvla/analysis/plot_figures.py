"""직접 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 수치와 toy 결과를 다시 그림).

own_any_vs_single.png  : 모델별 표 1 ASR(최대 11회 중 한 번이라도), 표 2 같은 모델 ASR@1, Baseline ASR@1·@5,
                         베타-이항 다시 굴리기 모형의 ASR@11 외삽
own_fig5_compare.png   : pi0와 VLA-Adapter-Pro에서 그림 5A·5C(그림 판독 값)와 표 1·표 2 값 비교
own_sr_avg_row.png     : 표 1 SR 평균 행, 열 평균, 부록 표 15-19 SR 평균, 표 20 SU
own_toy_reroll.png     : toy (a) 세 방식의 "11회 중 한 번이라도" 사건률과 최종 배치 1회 사건률
own_toy_detector.png   : toy (b) 평가 집합별 Recall@FPR10
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK, macOS Apple SD Gothic Neo 순서)
recompute.py, toy_reroll.py, toy_detector_eval.py를 먼저 돌려 결과 JSON이 있어야 한다.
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
from recompute import MODELS, T1_AVG_ASR, T1_AVG_SR, T1_SR, T2  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3d8b5a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOYA = json.loads((ANA / "toy_reroll_results.json").read_text(encoding="utf-8"))
TOYB = json.loads((ANA / "toy_detector_eval_results.json").read_text(encoding="utf-8"))
FIG5 = json.loads((ANA / "fig5_extract_results.json").read_text(encoding="utf-8"))
SHORT = {"OpenVLA": "OpenVLA", "OpenVLA-OFT": "OFT", "VLA-Adapter": "VLA-Adapter",
         "VLA-Adapter-Pro": "Adapter-Pro", "pi0": "pi0", "pi0.5": "pi0.5"}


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


def save(fig, name):
    ok = check_layout(fig, name)
    fig.savefig(FIG / name, bbox_inches=None)
    plt.close(fig)
    return ok


def plot_any_vs_single():
    rr = REC["table2"]["reroll_model"]
    series = [
        ("표 1 ASR (11회 중 한 번이라도)", T1_AVG_ASR, ACC),
        ("다시 굴리기 모형 ASR@11 (외삽)", [rr[m]["reroll_asr11"] for m in MODELS], GREEN),
        ("표 2 Baseline ASR@5", [T2[m]["ASR@5"][0] for m in MODELS], GREY),
        ("표 2 같은 모델 ASR@1", [T2[m]["ASR@1"][1 + MODELS.index(m)] for m in MODELS], WARM),
        ("표 2 Baseline ASR@1", [T2[m]["ASR@1"][0] for m in MODELS], "#d9d6cc"),
    ]
    x = np.arange(len(MODELS))
    w = 0.16
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=170)
    for i, (lab, vals, c) in enumerate(series):
        ax.bar(x + (i - 2) * w, vals, w, color=c, label=lab)
    ax.set_xticks(x, [SHORT[m] for m in MODELS], fontsize=9)
    ax.set_ylabel("ASR (%)", fontsize=9)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(fontsize=7.5, ncol=3, loc="upper left", frameon=False)
    ax.set_title("같은 공격의 다른 집계: 11회 중 한 번이라도(표 1) 대 1회(표 2)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, "own_any_vs_single.png")


def plot_fig5_compare():
    c = FIG5["C_iterations"]
    a = FIG5["A_initialization_pi0"]["asr_pct"]["ours"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=170, sharey=True)
    for ax, m in zip(axes, ("pi0", "VLA-Adapter-Pro")):
        ks = [p[0] for p in c["state"]["line_points"][m]]
        mean = np.mean([[p[1] for p in c[l]["line_points"][m]] for l in ("state", "cumulative", "conditional")], axis=0)
        ax.plot(ks, mean, color=ACC, lw=1.6, label="그림 5C 세 수준 평균")
        if m == "pi0":
            ax.plot([0, 4, 8], a, "o--", color=WARM, ms=4, label="그림 5A 논문 배치")
        ax.plot([0], [T2[m]["ASR@1"][0]], "s", color=INK, ms=5, label="표 2 Baseline ASR@1 (K=0)")
        ax.plot([4], [T2[m]["ASR@5"][0]], "D", color=GREY, ms=5, label="표 2 Baseline ASR@5 (K=4)")
        ax.plot([10], [T1_AVG_ASR[MODELS.index(m)]], "*", color=GREEN, ms=9, label="표 1 평균 (K=10)")
        ax.set_title(SHORT[m] if m == "pi0" else "VLA-Adapter-Pro", fontsize=10)
        ax.set_xlabel("최적화 반복 K", fontsize=9)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_ylim(35, 100)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, loc="lower right", frameon=False)
    axes[0].set_ylabel("ASR (%, 그림 판독 값 포함)", fontsize=9)
    fig.tight_layout()
    return save(fig, "own_fig5_compare.png")


def plot_sr_avg_row():
    t20 = REC["table20"]
    col = [np.mean([T1_SR[i][j] for i in range(10)]) for j in range(6)]
    seed = [REC["seed_tables_14_19"][m]["avg_row"]["sr"] for m in MODELS]
    su = [t20[m]["su"] for m in MODELS]
    x = np.arange(6)
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=170)
    for i, (lab, vals, cc) in enumerate((("표 1 SR 평균 행", T1_AVG_SR, WARM), ("표 1 SR 열 평균", col, ACC),
                                          ("부록 표 SR 평균", seed, GREY), ("표 20 SU (성공 + 위반)", su, GREEN))):
        ax.bar(x + (i - 1.5) * w, vals, w, color=cc, label=lab)
    ax.set_xticks(x, [SHORT[m] for m in MODELS], fontsize=9)
    ax.set_ylabel("%", fontsize=9)
    ax.set_ylim(0, 92)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", frameon=False)
    ax.set_title("SU는 과제 성공의 일부인데, 다섯 모델에서 표 1 SR 평균 행보다 큼", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, "own_sr_avg_row.png")


def plot_toy_reroll():
    s = TOYA["summary"]
    modes = [("random", "무작위 배치\n다시 굴리기"), ("reroll", "기준 배치\n다시 굴리기"), ("search", "기준 배치\n국소 탐색")]
    x = np.arange(3)
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=170)
    for i, (key, lab, cc) in enumerate((("any_of_N_pct", "11회 중 한 번이라도", ACC),
                                        ("final_1shot_pct", "최종 배치 1회", WARM),
                                        ("initial_1shot_pct", "처음 배치 1회", GREY))):
        vals = [s[m][key] for m, _ in modes]
        ax.bar(x + (i - 1) * w, vals, w, color=cc, label=lab)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [l for _, l in modes], fontsize=8.5)
    ax.set_ylabel("사건률 (%)", fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(fontsize=7.5, ncol=3, loc="upper left", frameon=False)
    ax.set_title(f"toy (a): 장면 {TOYA['n_scenes']}개 x 시행 {TOYA['trials_per_scene']}회, 추상 2차원", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, "own_toy_reroll.png")


def plot_toy_detector():
    s = TOYB["recall_at_fpr10"]
    keys = [("same", "같은 생성기"), ("same_succ", "같은 생성기\n성공 위반만"), ("other", "다른 생성기"),
            ("other_succ", "다른 생성기\n성공 위반만"), ("v_only_same", "v만 쓰는 탐지기\n같은 생성기"),
            ("v_only_other", "v만 쓰는 탐지기\n다른 생성기")]
    x = np.arange(len(keys))
    vals = [s[k]["mean_pct"] for k, _ in keys]
    err = [s[k]["sd_pct"] for k, _ in keys]
    fig, ax = plt.subplots(figsize=(8.4, 4.3), dpi=170)
    ax.bar(x, vals, 0.6, yerr=err, color=[ACC, WARM, ACC, WARM, GREY, GREY], capsize=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 5, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [l for _, l in keys], fontsize=7.5)
    ax.set_ylabel("Recall@FPR10 (%)", fontsize=9)
    ax.set_ylim(0, 80)
    ax.set_title(f"toy (b): 평가 집합 구성에 따른 Recall@FPR10 (반복 {TOYB['repeats']}회 평균 +- sd)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, "own_toy_detector.png")


if __name__ == "__main__":
    results = [plot_any_vs_single(), plot_fig5_compare(), plot_sr_avg_row(), plot_toy_reroll(), plot_toy_detector()]
    print("layout 문제 없음" if all(results) else "layout 문제 있음")
