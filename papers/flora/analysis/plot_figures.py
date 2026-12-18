"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 수치를 다시 그림).

own_flora_vs_astra.png : 표 1의 18개 행에서 Flora와 GPT-6 Astra의 차이 (좋은 방향을 +로 맞춤)
own_cost_ratio.png     : 식 (9)의 GPT-6 Astra 대비 비용 비율. 처리 속도 S와 GPU 시간 단가 p에 따라
own_throughput_512.png : 식 (11)을 GB300 512장(8장 64벌)에 적용한 하루 처리량과 초록의 20만 시간
own_dense_failure.png  : DenseRewardBench에서 실패로 표시한 단계의 구성 (논문 수치로 계산한 범위)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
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
from recompute import T1, T1_COLS  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
KO = {"Segmentation F1@0.75": "분할 F1@0.75", "Gold-window accuracy": "골드 창 캡션 정확도", "Joint semantic F1@0.75": "결합 F1@0.75",
      "Segmentation F1@0.5": "분할 F1@0.5", "Caption point quality": "캡션 점 품질", "Joint point F1@0.5": "결합 점 F1@0.5",
      "MAE": "MAE (낮을수록 좋음)", "OOD Kendall": "OOD Kendall", "ID VOC": "ID VOC", "OOD VOC": "OOD VOC",
      "Macro F1": "매크로 F1", "Balanced accuracy": "균형 정확도", "Bad-action F1": "나쁜 행동 F1", "Failure recall": "실패 재현율",
      "Pooled L1": "L1 (낮을수록 좋음)"}
GROUP = {"WGO-Bench": "WGO", "DenseCaptionBench Human100": "DCB 사람", "DenseCaptionBench Robot200": "DCB 로봇",
         "RoboRewardBench": "RoboReward", "RobometerBench": "Robometer", "DenseRewardBench": "DenseReward", "RubricBench": "Rubric"}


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
    return not out and not over


def plot_flora_vs_astra():
    labels, diffs, kinds = [], [], []
    for group, metric, higher, vals, kind in T1:
        d = dict(zip(T1_COLS, vals))
        diff = d["Flora"] - d["GPT-6 Astra"]
        diffs.append(diff if higher else -diff)
        labels.append(f"{GROUP[group]} · {KO[metric]}")
        kinds.append(kind)
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=170)
    colors = [ACC if k == "공개" else WARM for k in kinds]
    ax.barh(y, diffs, color=colors, height=0.62)
    ax.axvline(0, color=INK, lw=0.8)
    for yi, dv in zip(y, diffs):
        ax.text(dv + (0.8 if dv >= 0 else -0.8), yi, f"{dv:+.1f}", va="center", ha="left" if dv >= 0 else "right", fontsize=7.5, color=INK)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("Flora - GPT-6 Astra (점, 좋은 방향을 +로 맞춤)", fontsize=9)
    ax.set_xlim(min(diffs) - 9, max(diffs) + 9)
    r = REC["V4_abstract_scope"]["by_kind"]
    ax.set_title(f"표 1의 18개 행: 공개 벤치마크 Flora {r['공개']['Flora']}·Astra {r['공개']['Astra']}·동률 {r['공개']['tie']}, "
                 f"내부 벤치마크 Flora {r['내부']['Flora']}·Astra {r['내부']['Astra']}", fontsize=9.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ACC, label="공개 벤치마크"), Patch(color=WARM, label="내부 벤치마크")], fontsize=8, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_flora_vs_astra")
    fig.savefig(FIG / "own_flora_vs_astra.png")
    plt.close(fig)


def plot_cost_ratio():
    N, H, g, astra = 50, 4483.54 / 3600, 8, 88.4922
    S = np.linspace(0.70804, 1.74862, 200)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=170)
    for p, c in ((5, GREY), (10, ACC), (15, "#6c8fbf"), (20, "#b7c6dd")):
        ratio = astra / (p * g * N / (3600 * H * S))
        ax.plot(S, ratio, color=c, lw=2.2 if p == 10 else 1.3, label=f"GPU 시간당 ${p}")
    ax.axhline(125, color=WARM, ls="--", lw=1.2)
    ax.text(0.72, 129, "논문 표기 '약 125배'", color=WARM, fontsize=8.5)
    ax.plot([1.23495], [122.49], "o", color=INK, ms=5)
    ax.annotate("식 (9) 기준값 122.5배\n(S = 1.23495 일화/s, $10)", (1.23495, 122.49), xytext=(1.31, 70), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.axvspan(0.70804, 1.74862, color="#eef3fa", zorder=0)
    ax.set_xlabel("8장 배치의 처리 속도 S (일화/s, 논문의 엔지니어링 시나리오 범위)", fontsize=9)
    ax.set_ylabel("GPT-6 Astra 최대 추론 대비 비용 비율 (배)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.set_title("비용 비율은 처리 속도와 GPU 단가 가정에 비례합니다 (기준값 범위 70–173배, $10 기준)", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_cost_ratio")
    fig.savefig(FIG / "own_cost_ratio.png")
    plt.close(fig)


def plot_throughput():
    N, H = 50, 4483.54 / 3600
    S = np.linspace(0.6, 1.9, 200)
    day = 60 * H * S / N * 60 * 24 * 64
    v = REC["V6_throughput"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=170)
    ax.axvspan(0.70804, 1.74862, color="#eef3fa", zorder=0, label="엔지니어링 시나리오 범위")
    ax.plot(S, day / 1e3, color=ACC, lw=2.0, label="식 (11), 8장 × 64벌 = 512장")
    ax.axhline(200, color=WARM, ls="--", lw=1.2)
    ax.text(0.62, 205, "초록: 하루 20만 시간", color=WARM, fontsize=8.5)
    ax.plot([1.23495], [v["512_gpus_h_per_day_reference"] / 1e3], "o", color=INK, ms=5)
    ax.annotate(f"기준 S에서 하루 {v['512_gpus_h_per_day_reference'] / 1e4:.1f}만 시간", (1.23495, v["512_gpus_h_per_day_reference"] / 1e3),
                xytext=(1.28, 95), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.plot([v["S_needed_for_200k"]], [200], "s", color=WARM, ms=4)
    ax.annotate(f"20만 시간에 필요한 S = {v['S_needed_for_200k']:.2f}", (v["S_needed_for_200k"], 200), xytext=(1.50, 228), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=WARM, lw=0.8))
    ax.set_xlabel("8장 배치의 처리 속도 S (일화/s)", fontsize=9)
    ax.set_ylabel("하루 처리량 (천 시간, 원본 영상)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("부록 D의 처리량 모형을 512장에 적용한 값과 초록의 수치", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_throughput_512")
    fig.savefig(FIG / "own_throughput_512.png")
    plt.close(fig)


def plot_dense_failure():
    d = REC["V7_dense"]
    lo_n, hi_n = d["precision_bound"]["normal_to_failure_range"]
    pf = d["predicted_failure_steps_range"]
    fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=170)
    ax.barh([1], [160], color=ACC, height=0.5, label="실제 실패를 실패로 표시 (160)")
    ax.barh([1], [140], left=[160], color="#b7c6dd", height=0.5, label="놓친 실제 실패 (140)")
    ax.barh([0], [160], color=ACC, height=0.5)
    mid_n = (lo_n + hi_n) / 2
    ax.barh([0], [mid_n], left=[160], color=WARM, height=0.5, label=f"정상 단계를 실패로 표시 ({lo_n}–{hi_n}, 정상의 약 11%)")
    rest = (pf[0] + pf[1]) / 2 - 160 - mid_n
    ax.barh([0], [rest], left=[160 + mid_n], color="#e8b59c", height=0.5, label="준최적 단계를 실패로 표시 (가정에 따른 범위)")
    ax.set_yticks([0, 1], [f"실패로 표시한 단계\n({pf[0]}–{pf[1]}개, 계산 범위)", "실제 실패 단계\n(300개)"], fontsize=8.5)
    ax.set_xlabel("시간 단계 수 (1 Hz, 전체 4,861개)", fontsize=9)
    up = d["precision_bound"]["failure_precision_upper"]
    ax.set_title(f"실패로 표시한 단계 중 실제 실패는 최대 {100 * up[1]:.0f}% (정상→실패 비율만 쓴 상한), "
                 f"가정을 더하면 {100 * d['failure_precision_range'][0]:.0f}–{100 * d['failure_precision_range'][1]:.0f}%", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 1.12), ncol=2, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    check_layout(fig, "own_dense_failure")
    fig.savefig(FIG / "own_dense_failure.png")
    plt.close(fig)


def main():
    plot_flora_vs_astra()
    plot_cost_ratio()
    plot_throughput()
    plot_dense_failure()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
