"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않고, 논문 수치·그림 라벨 판독 값·toy 결과를 다시 그림).

own_accuracy.png  : 그림 2a·3a 막대 라벨(그림 판독 값)로 다시 그린 대조·처치 정확도와 50%, '다수 답만 고르기' 기준
own_sdt.png       : 같은 값의 신호 탐지 지표(d′, c)와, 기저율 0.388에서 c에 따른 정확도 곡선(toy T3)
own_cluster_toy.png : toy T1의 귀무가설 5% 기각률(표준오차 군집 단위 × 시나리오)
own_chance.png    : 표 1 대조 평균과 응답 형식별 우연 기준
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
그래프 글자의 빼기는 ASCII '-'만 쓴다(Apple SD Gothic Neo에 U+2212가 없음).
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
TOY = json.loads((ANA / "toy_inference_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b"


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
            raise SystemExit(f"U+2212 in figure text: {t.get_text()!r}")
        boxes.append((t.get_text().strip()[:30], t.get_window_extent(r)))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    return len(out) + len(over)


def save(fig, name):
    bad = check_layout(fig, name)
    fig.savefig(FIG / name, dpi=170)
    plt.close(fig)
    return bad


def plot_accuracy():
    f2 = {"전체": (62.0, 66.7), "진짜 영상": (74.8, 75.4), "CGI 영상": (36.5, 46.0)}
    f3 = {"전체": (52.4, 55.3), "원격 조종 없음": (44.6, 45.2), "원격 조종": (64.7, 71.4)}
    maj = {"시각": REC["V9_chance"]["visual_always_real"] * 100, "행동": REC["V9_chance"]["behavioral_always_not_teleop"] * 100}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, (title, d, mkey, mlabel) in zip(axes, (("시각 진위 (CGI 판별)", f2, "시각", "늘 '진짜'라고 답하면"),
                                                   ("행동 진위 (원격 조종 판별)", f3, "행동", "늘 '원격 조종 아님'이라고 답하면"))):
        x = np.arange(len(d))
        c = [v[0] for v in d.values()]
        t = [v[1] for v in d.values()]
        ax.bar(x - 0.19, c, 0.36, color=GREY, label="대조")
        ax.bar(x + 0.19, t, 0.36, color=ACC, label="처치 (공개 문구)")
        for xi, (a, b) in enumerate(zip(c, t)):
            ax.text(xi - 0.19, a + 1.2, f"{a:.1f}", ha="center", fontsize=8.5, color=INK)
            ax.text(xi + 0.19, b + 1.2, f"{b:.1f}", ha="center", fontsize=8.5, color=INK)
        ax.axhline(50, color=INK, lw=0.8, ls=":")
        ax.axhline(maj[mkey], color=WARM, lw=1.0, ls="--")
        ax.text(2.55, 50 - 4.2, "50%", ha="right", fontsize=8.5, color=INK)
        ax.text(-0.55, maj[mkey] + 6.5, f"{mlabel} {maj[mkey]:.1f}%", ha="left", fontsize=8.5, color=WARM)
        ax.set_xticks(x)
        ax.set_xticklabels(list(d.keys()), fontsize=9.5)
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylabel("정확도 (%)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    fig.suptitle("그림 2a·3a 라벨 다시 그림 (그림 판독 값)", fontsize=11)
    fig.tight_layout()
    return save(fig, "own_accuracy.png")


def plot_sdt():
    sd = REC["V10_sdt"]
    t3 = TOY["T3_sdt"]["behavioral_teleop_share_0_388"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    ax = axes[0]
    for key, col, lab in (("visual", ACC, "시각"), ("behav", WARM, "행동")):
        c0, t0 = sd[f"{key}_control"], sd[f"{key}_treatment"]
        ax.annotate("", xy=(t0["c"], t0["d_prime"]), xytext=(c0["c"], c0["d_prime"]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
        ax.plot([c0["c"]], [c0["d_prime"]], "o", color=col, mfc="white")
        ax.plot([t0["c"]], [t0["d_prime"]], "o", color=col)
        ax.text(c0["c"], c0["d_prime"] - 0.07, f"{lab} 대조", ha="center", fontsize=8.5, color=col)
        ax.text(t0["c"], t0["d_prime"] + 0.04, f"{lab} 처치", ha="center", fontsize=8.5, color=col)
    ax.axvline(0, color=GREY, lw=0.8, ls=":")
    ax.set_xlim(-0.8, 0.9)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("기준 c (+ = '진짜·원격 조종 아님' 쪽)", fontsize=9.5)
    ax.set_ylabel("민감도 d'", fontsize=9.5)
    ax.set_title("신호 탐지 지표 (그림 판독 값으로 계산)", fontsize=10.5)
    ax = axes[1]
    cg = np.array(t3["c_grid"])
    for d, col in (("0.24", GREY), ("0.44", ACC), ("1.0", INK)):
        ax.plot(cg, np.array(t3["curves"][d]["acc"]) * 100, color=col, lw=1.4, label=f"d' = {d}")
    pts = TOY["T3_sdt"]["paper_points"]
    for k, mk, lab in (("behav_control", "o", "대조"), ("behav_treatment", "s", "처치")):
        ax.plot([pts[k]["c"]], [pts[k]["acc_model"] * 100], mk, color=WARM, ms=6)
        ax.text(pts[k]["c"] + 0.08, pts[k]["acc_model"] * 100 - 3.0, lab, fontsize=8.5, color=WARM)
    ax.axhline(t3["always_majority_acc"] * 100, color=WARM, lw=0.9, ls="--")
    ax.text(-1.45, t3["always_majority_acc"] * 100 + 1.2, "늘 '원격 조종 아님' 61.2%", fontsize=8.5, color=WARM)
    ax.axhline(50, color=INK, lw=0.8, ls=":")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(35, 75)
    ax.set_xlabel("기준 c", fontsize=9.5)
    ax.set_ylabel("정확도 (%)", fontsize=9.5)
    ax.set_title("행동 진위: 원격 조종 비율 0.388에서 c와 정확도", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return save(fig, "own_sdt.png")


def plot_cluster_toy():
    t1 = TOY["T1_cluster_se"]
    kinds = [("hc", "관측 단위"), ("participant", "참가자 군집"), ("video", "영상 군집\n(논문, 16)"), ("country", "나라 군집\n(6)"),
             ("twoway", "참가자+영상\n이원 군집")]
    scen = [("no_person_corr", "참가자 상관 없음", GREY), ("person_corr_0.15", "참가자 상관 (ICC 약 0.09)", ACC),
            ("person_corr_0.15_video_het_0.02", "참가자 상관 + 영상별 효과 차이", WARM)]
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    x = np.arange(len(kinds))
    w = 0.26
    for i, (sk, lab, col) in enumerate(scen):
        vals = [t1[sk]["reject_rate_5pct"][k] * 100 for k, _ in kinds]
        ax.bar(x + (i - 1) * w, vals, w, color=col, label=lab)
        for xi, v in enumerate(vals):
            ax.text(xi + (i - 1) * w, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.axhline(5, color=INK, lw=0.9, ls=":")
    ax.text(4.62, 5.6, "5%", ha="right", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([k[1] for k in kinds], fontsize=9)
    ax.set_ylim(0, 45)
    ax.set_xlim(-0.5, 4.65)
    ax.set_ylabel("효과 0일 때 5% 기각률 (%)", fontsize=9.5)
    ax.set_title(f"toy T1: 처치는 참가자 단위, 한 사람이 영상 10편 (반복 {TOY['reps_T1']}회, 시드 {TOY['seed']})", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return save(fig, "own_cluster_toy.png")


def plot_chance():
    ch = REC["V9_chance"]
    rows = [("환경 능력", ch["env"]["control_mean"], [("논문: 2지선다", 0.5), ("하나 고르기 (모름 포함 3개)", 1 / 3),
                                                     ("모두 고르기 (3개, 빈칸 제외)", 1 / 7)]),
            ("과제 능력", ch["task"]["control_mean"], [("논문: 3지선다", 1 / 3), ("모두 고르기 (3개, 빈칸 제외)", 1 / 7),
                                                      ("칸마다 동전 던지기", 1 / 8)])]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for ax, (title, cm, base) in zip(axes, rows):
        y = np.arange(len(base))
        ax.barh(y, [b[1] * 100 for b in base], 0.55, color=GREY)
        for yi, (lab, v) in enumerate(base):
            ax.text(v * 100 + 1.0, yi, f"{v * 100:.1f}%", va="center", fontsize=8.5)
        ax.axvline(cm * 100, color=ACC, lw=1.6)
        ax.text(cm * 100 + 1.0, len(base) - 0.45, f"대조 평균 {cm * 100:.1f}%", color=ACC, fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels([b[0] for b in base], fontsize=8.5)
        ax.set_xlim(0, 75)
        ax.set_ylim(-0.6, len(base) - 0.1)
        ax.set_xlabel("우연 기준 정답률 (%)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
    fig.suptitle("표 1 대조 평균과 응답 형식별 우연 기준 (정답이 한 가지라고 가정)", fontsize=11)
    fig.tight_layout()
    return save(fig, "own_chance.png")


def main():
    bad = plot_accuracy() + plot_sdt() + plot_cluster_toy() + plot_chance()
    print("layout problems:", bad)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
