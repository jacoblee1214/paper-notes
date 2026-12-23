"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않고 논문 표 수치·재계산·toy 결과로 다시 그림).

own_rank_corr.png      : 표 3–6, 모델 11개에서 지표끼리의 Spearman 순위 상관(두 트랙)
own_vlm_bound.png      : 표 4·6, VLM 평균 / sqrt(SC 평균 x PQ 평균). 같은 이미지에서 평균했다면 1 이하
own_metric_toy.png     : toy 1, 관절 오차가 작은 후보를 지표가 더 좋게 매긴 비율
own_split_overlap.png  : Hugging Face 파일 목록, 시험 조각의 원천 시퀀스가 학습 조각에도 있는 비율
실행: python3 analysis/plot_figures.py   (numpy, matplotlib. recompute/metric_toy/split_overlap 결과 JSON 필요)
한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서. 빼기 기호는 ASCII '-'만 쓴다.
"""
import json
import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


class GlyphLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        m = record.getMessage()
        if "glyph" in m.lower():
            self.msgs.append(m)


GLYPH_LOG = GlyphLog()
logging.getLogger("matplotlib").addHandler(GLYPH_LOG)

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "metric_toy_results.json").read_text(encoding="utf-8"))
SPL = json.loads((ANA / "split_overlap_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, LIGHT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#6c8fbf"
PROBLEMS = []
ASCII_MINUS = FuncFormatter(lambda v, _: f"{v:g}".replace("\u2212", "-"))


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다."""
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
    if out or over:
        PROBLEMS.append(name)


def save(fig, name):
    GLYPH_LOG.msgs.clear()
    fig.tight_layout()
    check_layout(fig, name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig.savefig(FIG / f"{name}.png")
    glyph = [str(x.message) for x in w if "glyph" in str(x.message).lower()] + list(GLYPH_LOG.msgs)
    if glyph:
        PROBLEMS.append(f"{name}: 글리프 경고 {len(glyph)}건 {glyph[:2]}")
    plt.close(fig)


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


COLS = ["PSNR_Full", "PSNR_BG", "LPIPS_ROI", "Removal", "Struct", "ID", "Interaction", "SC", "PQ", "VLM"]
LABEL = {"PSNR_Full": "PSNR 전체", "PSNR_BG": "PSNR 배경", "LPIPS_ROI": "LPIPS ROI", "Removal": "손 제거",
         "Struct": "구조", "ID": "정체성", "Interaction": "상호작용", "SC": "SC", "PQ": "PQ", "VLM": "VLM"}


def plot_rank_corr():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), dpi=170)
    for ax, (track, title) in zip(axes, [("hand_only", "Hand-only (표 3·4)"), ("hand_arm", "Hand-Arm (표 5·6)")]):
        rho = REC["rank_corr"][track]["spearman"]
        M = np.array([[rho[a][b] for b in COLS] for a in COLS])
        ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1)
        for i in range(len(COLS)):
            for j in range(len(COLS)):
                v = M[i, j]
                ax.text(j, i, f"{v:.1f}".replace("\u2212", "-"), ha="center", va="center", fontsize=6.2,
                        color="white" if abs(v) > 0.6 else INK)
        ax.set_xticks(range(len(COLS)), [LABEL[c] for c in COLS], rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(COLS)), [LABEL[c] for c in COLS], fontsize=7)
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("지표끼리의 Spearman 순위 상관 (모델 11개, 낮을수록 좋은 지표는 부호를 뒤집음)", fontsize=9.5)
    save(fig, "own_rank_corr")


def plot_vlm_bound():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=170, sharey=True)
    for ax, (track, title) in zip(axes, [("hand_only", "Hand-only (표 4)"), ("hand_arm", "Hand-Arm (표 6)")]):
        rows = REC["vlm_bound"][track]
        names = [r["model"].replace("-Image-Edit", "").replace("-Image", "").replace("-Kontext-Max", "-Kontext") for r in rows]
        vals = [r["ratio"] for r in rows]
        cols = [WARM if r["model"] == "Pseudo-GT" else ACC for r in rows]
        ax.barh(range(len(rows)), vals, color=cols, height=0.65)
        ax.axvline(1.0, color=INK, lw=1, ls="--")
        for i, v in enumerate(vals):
            ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=6.8)
        ax.set_yticks(range(len(rows)), names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0.6, 1.12)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("VLM / sqrt(SC x PQ)", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        spines(ax)
    fig.suptitle("같은 이미지에서 평균했다면 비율은 1 이하 (점선). 주황 = 의사 GT 행", fontsize=9.5)
    save(fig, "own_vlm_bound")


def plot_metric_toy():
    pc = TOY["pair_concordance"]
    metrics = ["PSNR_Full", "PSNR_ROI", "PSNR_BG", "SSIM_Full", "LPIPSproxy_ROI", "Struct", "Interaction", "Removal"]
    lab = ["PSNR\n전체", "PSNR\nROI", "PSNR\n배경", "SSIM\n전체", "LPIPS 대용\nROI", "구조\n대용", "상호\n작용", "손\n제거"]
    groups = [("same_bg_color0", "배경·색 같음, 로봇 색 맞음", ACC),
              ("same_bg_color1", "배경·색 같음, 로봇 색 틀림", WARM),
              ("pose_better_but_bg_worse", "자세는 낫고 배경은 나쁨", GREY)]
    fig, ax = plt.subplots(figsize=(9.6, 4.0), dpi=170)
    x = np.arange(len(metrics))
    w = 0.26
    for k, (g, name, c) in enumerate(groups):
        ax.bar(x + (k - 1) * w, [pc[g][m] for m in metrics], width=w, color=c, label=name)
    ax.axhline(0.5, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x, lab, fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("관절 오차가 작은 쪽을 더 좋게 매긴 비율", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_title(f"toy 1: 합성 장면 {TOY['n_scenes']}개, 장면당 후보 30개의 쌍 비교 (점선 = 동전 던지기)", fontsize=9)
    spines(ax)
    save(fig, "own_metric_toy")


def plot_split_overlap():
    ov = SPL["overlap"]
    items = []
    for key, lab in [("test/Hand vs train/Hand", "Hand-only"), ("test/Hand-Arm vs train/Hand-Arm", "Hand-Arm")]:
        for src, d in ov[key].items():
            items.append((f"{lab}\n{src}", d["seq"]["test_share_pct"], d["seq"]["test"]))
    fig, ax = plt.subplots(figsize=(9.0, 3.8), dpi=170)
    x = np.arange(len(items))
    ax.bar(x, [v for _, v, _ in items], color=[ACC if "Hand-only" in n else WARM for n, _, _ in items], width=0.6)
    for i, (_, v, n) in enumerate(items):
        ax.text(i, v + 2, f"{v:.0f}%\n(시험 {n})", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [n for n, _, _ in items], fontsize=7.5)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("학습에도 있는 원천 시퀀스 비율 (%)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    same = SPL["same_sequence_same_embodiment"]
    k1 = same["test/Hand vs train/Hand"]["shared_pairs"]
    k2 = same["test/Hand-Arm vs train/Hand-Arm"]["shared_pairs"]
    ax.set_title(f"시험 조각의 원천 시퀀스가 학습 조각에도 있는 비율 (같은 시퀀스·같은 몸체 쌍은 {k1 + k2}개)", fontsize=9)
    spines(ax)
    save(fig, "own_split_overlap")


if __name__ == "__main__":
    plot_rank_corr()
    plot_vlm_bound()
    plot_metric_toy()
    plot_split_overlap()
    print("문제:", PROBLEMS if PROBLEMS else "없음")
