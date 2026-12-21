"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 수치와 토이 결과를 다시 그림).

own_table_gaps.png     : 표 1·2에서 PhysTacGen과 가까운 네 행의 SSIM·LPIPS 상대 차이와 §4.3의 '5% 미만' 폭
own_ssim_toy.png       : T1 합성 촉각 영상에서 결 대비에 따른 SSIM(512x512)과 접촉 결 상관
own_filter_toy.png     : T2 교차 모달 점수로 하위 30%를 버린 뒤의 시험 SSIM 변화
own_downstream_bound.png : 표 3의 MSE와 표지 범위 [0.1, 0.9]에서 상수 예측이 가질 수 있는 MSE의 상한
own_human_ci.png       : 표 4 사람 선호 57%의 95% 구간을 독립 단위 가정에 따라
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
그래프 글자에는 빼기 기호 U+2212 대신 ASCII '-'를 쓰고(axes.unicode_minus = False), 글리프가 빠질 수 있는 특수 문자를 쓰지 않는다.
"""
import json
import warnings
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
INK, ACC, GREY, WARM, SOFT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#eef3fa"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
T1R = json.loads((ANA / "toy_ssim_flat_results.json").read_text(encoding="utf-8"))
T2R = json.loads((ANA / "toy_pair_filter_results.json").read_text(encoding="utf-8"))
LAYOUT = {}


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:  # 보이는 범위 밖 눈금의 글자는 그려지지 않으므로 뺀다
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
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
    bad_glyph = sorted({ch for s, _ in boxes for ch in s if ch in "\u2212\u00d7\u00b1\u2264\u2265\u03c3\u2192"})
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}, 특수 글리프 {bad_glyph}", out[:3], over[:3])
    LAYOUT[name] = dict(texts=len(boxes), outside=len(out), overlaps=len(over), special_glyphs=len(bad_glyph))
    return not out and not over


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_table_gaps():
    v1 = {row["method"]: row for row in REC["V1_table1"]["rows"]}
    v2 = REC["V2_table2"]
    rows = [
        ("Mix-Fusion (표 1)", v1["Mix-Fusion"]["ssim_rel_to_ours"], v1["Mix-Fusion"]["lpips_rel_to_ours"]),
        ("일반 문구 4채널 (표 1)", v1["Four-channel"]["ssim_rel_to_ours"], v1["Four-channel"]["lpips_rel_to_ours"]),
        ("7개 표지 분류기 (표 2)", v2["gtpo_minus_classifier"]["ssim"] / 0.964, -v2["gtpo_minus_classifier"]["lpips"] / 0.559),
        ("SFT 설명 (표 2)", v2["gtpo_minus_sft"]["ssim"] / 0.964, -v2["gtpo_minus_sft"]["lpips"] / 0.559),
    ]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=170)
    ax.axvspan(-5, 5, color=SOFT, zorder=0)
    ax.axvline(0, color=INK, lw=0.8)
    h = 0.34
    ax.barh(y + h / 2, [100 * r_[1] for r_ in rows], height=h, color=ACC, label="SSIM")
    ax.barh(y - h / 2, [100 * r_[2] for r_ in rows], height=h, color=WARM, label="LPIPS")
    for yi, (_, s, l) in zip(y, rows):
        for val, off in ((100 * s, h / 2), (100 * l, -h / 2)):
            ax.text(val + (0.4 if val >= 0 else -0.4), yi + off, f"{val:+.1f}%", va="center", ha="left" if val >= 0 else "right",
                    fontsize=7.5, color=INK)
    ax.set_yticks(y, [r_[0] for r_ in rows], fontsize=8.5)
    ax.set_xlim(-6, 19)
    ax.set_xlabel("PhysTacGen이 좋은 쪽을 +로 둔 차이 (PhysTacGen 값 대비 %)", fontsize=8.5)
    ax.text(0, len(rows) - 0.42, "두 9:1 분할 모델 차이 '5% 미만' (4.3절) 폭", fontsize=7.5, color=GREY, ha="center")
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.set_title("표 1, 2에서 PhysTacGen과 가까운 행: SSIM 차이 넷 중 셋이 5% 폭 안", fontsize=9.5)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    spines(ax)
    fig.tight_layout()
    check_layout(fig, "own_table_gaps")
    fig.savefig(FIG / "own_table_gaps.png")
    plt.close(fig)


def plot_ssim_toy():
    amps = T1R["amps"]
    by = T1R["by_amp"]
    show = [("mean_image", "평균 영상 (입력 안 봄)", ACC, "-"), ("other_image", "다른 시험 영상", GREY, "-"),
            ("shifted_gt_3px", "GT 3화소 밀기", WARM, "--"), ("blurred_gt_s2", "GT 흐림 (SD 2화소)", "#6c8fbf", "--"),
            ("gt_recapture", "GT 다시 찍기 (잡음만 다름)", INK, ":")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), dpi=170)
    for key, lab, col, ls in show:
        axes[0].plot(amps, [by[str(a)][key]["up512"]["mean"] for a in amps], ls, color=col, marker="o", ms=3.5, lw=1.5, label=lab)
        axes[1].plot(amps, [by[str(a)][key]["texcorr"]["mean"] for a in amps], ls, color=col, marker="o", ms=3.5, lw=1.5)
    axes[0].axhline(0.964, color=WARM, lw=0.8, alpha=0.6)
    axes[0].text(1.05, 0.952, "참고: 표 1 PhysTacGen 0.964", fontsize=7, color=WARM, va="top")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(amps, [str(a) for a in amps])
        ax.set_xlabel("접촉 결 음영의 SD (회색조, 합성 영상)", fontsize=8.5)
        ax.tick_params(labelsize=8)
        spines(ax)
    axes[0].set_ylabel("SSIM (512x512, 7x7 창)", fontsize=8.5)
    axes[0].set_ylim(0.6, 1.0)
    axes[1].set_ylabel("접촉 영역 고주파 상관", fontsize=8.5)
    axes[1].set_ylim(-0.1, 1.05)
    axes[0].set_title("입력을 안 보는 평균 영상도 결이 약하면 0.95 이상", fontsize=9)
    axes[1].set_title("같은 예측의 결 구조 일치 (평균 영상은 0)", fontsize=9)
    fig.legend(fontsize=7.5, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    check_layout(fig, "own_ssim_toy")
    fig.savefig(FIG / "own_ssim_toy.png")
    plt.close(fig)


def plot_filter_toy():
    pred = [("translator", "번역기 (RGB 결을 앎)"), ("blurred_translator", "흐린 번역기"), ("text_only", "문구만 (종류만 앎)"),
            ("mean_image", "평균 영상")]
    conds = [("all", "고르지 않음", GREY), ("0.0", "하위 30% 버림 (점수 그대로)", ACC), ("2.0", "하위 30% 버림 (점수에 잡음)", "#6c8fbf")]
    fig, ax = plt.subplots(figsize=(7.8, 3.8), dpi=170)
    x = np.arange(len(pred))
    w = 0.26
    for j, (key, lab, col) in enumerate(conds):
        src = T2R["all_pairs"] if key == "all" else T2R["filtered"][key]
        m = [src[p]["mean"] for p, _ in pred]
        e = [src[p]["sd_over_splits"] for p, _ in pred]
        if key != "all":
            lab = lab + f", 어긋난 쌍 판별 AUC {src['filter']['mismatch_auc']:.2f}"
        ax.bar(x + (j - 1) * w, m, w, yerr=e, color=col, label=lab, capsize=2, error_kw=dict(lw=0.7))
    ax.set_xticks(x, [p[1] for p in pred], fontsize=8.5)
    ax.set_ylabel("시험 SSIM (9:1 분할 20번의 평균, 막대는 SD)", fontsize=8.5)
    ax.set_ylim(0, 0.62)
    g0 = T2R["all_pairs_gaps"]["translator_minus_mean"]
    g1 = T2R["filtered"]["0.0"]["gap_translator_minus_mean"]
    ax.set_title(f"점수로 고르면 RGB를 쓰는 예측만 오름: 번역기 - 평균 영상 차이 {g0:.3f} -> {g1:.3f} (합성 쌍)", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    spines(ax)
    fig.tight_layout()
    check_layout(fig, "own_filter_toy")
    fig.savefig(FIG / "own_filter_toy.png")
    plt.close(fig)


def plot_downstream_bound():
    t3 = [("RGB만", 0.144, 0.147, 0.1455), ("RGB + 생성 촉각", 0.132, 0.134, 0.1330), ("RGB + 실제 촉각 (오라클)", 0.130, 0.132, 0.1310)]
    v6 = REC["V6_table3"]["constant_predictor"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=170)
    y = np.arange(len(t3))[::-1]
    for yi, (lab, a, b, m) in zip(y, t3):
        ax.barh(yi, m, height=0.5, color="#b7c6dd", zorder=1)
        ax.plot([a, b], [yi, yi], "o", color=INK, ms=3, zorder=3)
        ax.text(m - 0.004, yi, f"평균 {m:.4f}", fontsize=7.5, color=INK, va="center", ha="right", zorder=3)
    lines = [(v6["max_variance_any_distribution"], "[0.1, 0.9] 위 어떤 분포든 분산 상한 0.16", WARM, "--"),
             (v6["max_variance_two_rules_any_joint"], "공개된 두 규칙만 있을 때 상한 0.04", INK, "--"),
             (v6["max_variance_two_disclosed_rules_grid"], "두 규칙, 두 속성이 독립일 때 최대 0.021", ACC, ":")]
    for v, lab, col, ls in lines:
        ax.axvline(v, color=col, ls=ls, lw=1.2, label=lab, zorder=2)
    ax.set_yticks(y, [t[0] for t in t3], fontsize=8.5)
    ax.set_xlim(0, 0.175)
    ax.set_ylim(-0.6, len(t3) - 0.4)
    ax.set_xlabel("시험 MSE (막대는 표 3 평균, 점은 두 번의 실행). 세로선은 표지 평균으로 예측할 때의 MSE 상한", fontsize=8)
    ax.set_title("표 3의 MSE는 상수 예측이 가질 수 있는 MSE 상한(0.16)의 82-91%", fontsize=9.5)
    fig.legend(fontsize=7.5, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    spines(ax)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    check_layout(fig, "own_downstream_bound")
    fig.savefig(FIG / "own_downstream_bound.png")
    plt.close(fig)


def plot_human_ci():
    v5 = REC["V5_human"]
    rows = [("선택 9,944개를 독립으로 봄", v5["wilson95"]["GTPO"]),
            ("참가자 안 상관 0.05", v5["participant_design_effect"]["0.05"]["ci95"]),
            ("참가자 안 상관 0.3", v5["participant_design_effect"]["0.3"]["ci95"]),
            ("참가자 22명 단위, 사람 사이 SD 0.2", v5["participant_level_t"]["0.2"]["ci95"]),
            ("참가자 22명 단위, 사람 사이 SD 0.3", v5["participant_level_t"]["0.3"]["ci95"])]
    fig, ax = plt.subplots(figsize=(7.6, 3.3), dpi=170)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, (lo, hi)) in zip(y, rows):
        ax.plot([100 * lo, 100 * hi], [yi, yi], color=ACC, lw=3)
        ax.plot([57], [yi], "o", color=INK, ms=4)
        ax.text(100 * hi + 0.8, yi, f"{100 * lo:.1f}-{100 * hi:.1f}%", fontsize=7.5, va="center")
    ax.axvline(100 / 3, color=WARM, ls="--", lw=1.1)
    ax.text(100 / 3 + 0.6, -0.55, "세 설명 중 우연히 고를 비율 33.3%", fontsize=7.5, color=WARM, va="bottom")
    ax.axvline(27, color=GREY, ls=":", lw=1.1)
    ax.text(26.4, -0.55, "SFT 27%", fontsize=7.5, color=GREY, ha="right", va="bottom")
    ax.set_yticks(y, [r_[0] for r_ in rows], fontsize=8)
    ax.set_xlim(20, 85)
    ax.set_ylim(-0.7, len(rows) - 0.4)
    ax.set_xlabel("GTPO 설명을 고른 비율의 95% 구간 (22명 x 452장 가정)", fontsize=8.5)
    ax.set_title("사람 선호 57%는 군집 가정을 바꿔도 우연 수준(33.3%)과 SFT(27%) 위", fontsize=9.5)
    spines(ax)
    fig.tight_layout()
    check_layout(fig, "own_human_ci")
    fig.savefig(FIG / "own_human_ci.png")
    plt.close(fig)


def main():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot_table_gaps()
        plot_ssim_toy()
        plot_filter_toy()
        plot_downstream_bound()
        plot_human_ci()
    glyph = [str(w.message) for w in caught if "Glyph" in str(w.message) or "missing from" in str(w.message)]
    print("글리프 경고", len(glyph), glyph[:3])
    bad = sum(v["outside"] + v["overlaps"] for v in LAYOUT.values())
    print("check_layout 문제 합계:", bad)
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
