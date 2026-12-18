"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림을 옮기지 않고 논문 수치·판독 값·토이 결과로 다시 그림).

own_split_overlap.png     : 공개 코드의 분할 목록 구성. '같은 운영자의 처음 보는 시연' 평가 행이 학습 목록 안에 있음
own_constant_baselines.png: 그림 A.1 판독 분포의 나이 히스토그램과, 세 회귀 과제의 상수 예측기·UNVEIL·기준선 MedAE
own_operator_ci.png       : 처음 보는 운영자 성별 정확도와 운영자 단위 Wilson 95% 구간 (시험 운영자 99명 가정)
own_anonymization.png     : 표 4의 익명화 전후 값. 재식별은 우연 수준이 평가 방식마다 다름
own_toys.png              : 합성 토이 T1(중복 누출), T2(시험 집합 선택), T3(적응 공격자), T5(뿌리 이동 축척)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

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
INK, ACC, GREY, WARM, SOFT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
DIG = json.loads((ANA / "digitize_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_leakage_results.json").read_text(encoding="utf-8"))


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


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_split_overlap():
    v8 = REC["V8"]
    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=170)
    rows = [
        ("학습 목록 (train_manifest)", [("pure_train 294명: 원본+거울", 81_391, ACC), ("seen_val\n원본", 15_233, WARM),
                                    ("seen_val\n거울", 15_233, "#e8b59c")]),
        ("검증 목록 (val_manifest)", [("seen_val\n원본 전부", 15_233, WARM)]),
        ("시험 목록 (test_manifest)", [("unseen_test\n원본", 15_002, GREY)]),
    ]
    y = [2, 1, 0]
    for yi, (label, segs) in zip(y, rows):
        left = 0
        for name, w, c in segs:
            ax.barh(yi, w, left=left, color=c, height=0.55, edgecolor="white")
            if w > 14_000:
                ax.text(left + w / 2, yi, name, ha="center", va="center", fontsize=7.4, color="white" if c in (ACC, WARM, GREY) else INK)
            left += w
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(0, 118_000)
    ax.set_xlabel("행 수 (README 표의 값. 학습 목록의 세 조각은 거울 사본 수가 원본 수와 같다고 둔 산술. seen_val·unseen_test는 각 99명)", fontsize=8.0)
    ax.annotate(f"unveil.py: 검증 목록을 배우마다 80/20으로 나눠\n80%는 학습에 더하고 20%(약 {v8['seen_ops_eval_rows_approx']:,}행)로\n'같은 운영자, 처음 보는 시연'을 잰다",
                xy=(96_624 - 7_600, 1.72), xytext=(52_000, 0.42), fontsize=7.8, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_title("공개 코드의 분할: 같은 운영자 평가 행(검증 목록)은 학습 목록에도 원본과 거울 사본으로 들어 있음", fontsize=9.2)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_split_overlap")
    fig.savefig(FIG / "own_split_overlap.png")
    plt.close(fig)


def plot_constant_baselines():
    v5 = REC["V5"]
    fig = plt.figure(figsize=(9.0, 6.4), dpi=170)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.62, wspace=0.55)
    ax0 = fig.add_subplot(gs[0, :])
    a = DIG["figA1"]["age"]
    edges, counts = np.array(a["bin_lower_edges"]), np.array(a["counts"])
    ax0.bar(edges + 0.5, counts, width=0.85, color=SOFT, edgecolor=ACC, lw=0.4)
    c_best = v5["age"]["population_492"]["best_constant"]
    ax0.axvspan(c_best - 2.1, c_best + 2.1, color="#eef3fa", zorder=0)
    ax0.axvline(c_best, color=ACC, lw=1.2)
    mean_age = REC["V4"]["age"]["mean"]
    ax0.axvline(mean_age, color=WARM, lw=1.2, ls="--")
    ax0.text(c_best + 2.4, 98, f"상수 {c_best:.1f}세 +-2.1년 안: 운영자의 {100 * REC['V4']['age']['share_24_to_28']:.0f}%", fontsize=8, color=ACC)
    ax0.text(mean_age + 0.8, 70, f"평균 {mean_age:.1f}세", fontsize=8, color=WARM)
    ax0.set_xlabel("나이 (세, 1년 칸)", fontsize=8.5)
    ax0.set_ylabel("운영자 수", fontsize=8.5)
    ax0.set_title("그림 A.1의 나이 분포 (그림 판독 값, 492명): 24-28세가 61%", fontsize=9.2)
    clean(ax0)
    units = {"age": "년", "height": "cm", "weight": "kg"}
    names = {"age": "나이", "height": "키", "weight": "몸무게"}
    for j, attr in enumerate(("age", "height", "weight")):
        ax = fig.add_subplot(gs[1, j])
        d = v5[attr]
        sim = d["simulated"]["best_medae"]
        labels = ["평균 예측기\n(그림 3 판독)", "최적 상수\n(99명 반복)", "UNVEIL", "DSGCN", "SGN", "MLP", "GaitGraph"]
        vals = [d["fig3_mean_predictor_medae"], sim["median"], d["unveil_unseen_medae"]] + [d["baselines_unseen_medae"][m] for m in ("DSGCN", "SGN", "MLP", "GaitGraph")]
        colors = [GREY, WARM, ACC, SOFT, SOFT, SOFT, SOFT]
        yy = np.arange(len(vals))[::-1]
        ax.barh(yy, vals, color=colors, height=0.62)
        ax.errorbar([sim["median"]], [yy[1]], xerr=[[sim["median"] - sim["p2.5"]], [sim["p97.5"] - sim["median"]]],
                    fmt="none", ecolor=INK, lw=0.9, capsize=2.5)
        for yi, v in zip(yy, vals):
            ax.text(v + max(vals) * 0.03, yi, f"{v:.1f}", va="center", fontsize=7.2, color=INK)
        ax.set_yticks(yy, labels, fontsize=7.2)
        ax.set_xlim(0, max(vals) * 1.32)
        ax.set_xlabel(f"MedAE ({units[attr]})", fontsize=8)
        ax.set_title(f"{names[attr]}: 처음 보는 운영자", fontsize=8.8)
        ax.tick_params(axis="x", labelsize=7.5)
        clean(ax)
    fig.text(0.5, 0.005, "최적 상수: 학습 쪽 393명에서 MedAE를 가장 작게 하는 상수를 골라 남은 99명에서 잰 값(2,000번 반복의 중앙값, 막대는 95% 범위). 운영자 단위.",
             ha="center", fontsize=7.4, color=GREY)
    check_layout(fig, "own_constant_baselines")
    fig.savefig(FIG / "own_constant_baselines.png", bbox_inches="tight")
    plt.close(fig)


def plot_operator_ci():
    rows = REC["V6"]["rows"]
    order = ["UNVEIL (SOMA)", "OmniRetarget", "GMR", "MLP", "DSGCN", "SGN", "GaitGraph",
             "w/o kinematic encoding", "w/o hierarchical graph", "w/o temporal aggregation"]
    ko = {"UNVEIL (SOMA)": "UNVEIL (SOMA 리타게팅)", "OmniRetarget": "UNVEIL (OmniRetarget)", "GMR": "UNVEIL (GMR)",
          "MLP": "MLP 기준선", "DSGCN": "DSGCN 기준선", "SGN": "SGN 기준선", "GaitGraph": "GaitGraph 기준선",
          "w/o kinematic encoding": "소거: 운동학 인코딩", "w/o hierarchical graph": "소거: 계층 그래프",
          "w/o temporal aggregation": "소거: 시간 집계"}
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=170)
    y = np.arange(len(order))[::-1]
    for yi, k in zip(y, order):
        r = rows[k]
        lo, hi = r["wilson95_operator"]
        c = ACC if k.startswith("UNVEIL") else (WARM if k.startswith("w/o") else GREY)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.2, solid_capstyle="butt")
        ax.plot([r["acc"]], [yi], "o", color=c, ms=5)
        p = r.get("fisher_p_vs_unveil")
        txt = f"{r['acc']:.1f}%" + (f"  (p={p:.2f})" if p is not None else "")
        ax.text(hi + 0.8, yi, txt, va="center", fontsize=7.6, color=INK)
    ax.axvline(50, color=GREY, lw=0.8, ls=":")
    ax.text(50.5, y[-1] - 0.75, "우연 50%", fontsize=7.6, color=GREY)
    ax.set_yticks(y, [ko[k] for k in order], fontsize=8)
    ax.set_xlim(45, 104)
    ax.set_ylim(-1.2, len(order) - 0.4)
    ax.set_xlabel("처음 보는 운영자 성별 정확도 (%), 선은 운영자 99명 단위 Wilson 95% 구간 (가정)", fontsize=8.5)
    ax.set_title(f"99명 기준으로는 UNVEIL과 다른 설정의 차이가 모두 p > 0.15 (Fisher, 차이 {REC['V6']['unveil_minus_mlp_needed_for_p05']} pp 이상이어야 p < 0.05)",
                 fontsize=8.8)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_operator_ci")
    fig.savefig(FIG / "own_operator_ci.png")
    plt.close(fig)


def plot_anonymization():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=170, gridspec_kw=dict(width_ratios=[1.25, 1.0]))
    labels = ["재식별 Top-1", "연결", "성별 (처음 보는 운영자)"]
    o = [97.2, 92.4, 83.4]
    a = [16.8, 53.1, 51.8]
    x = np.arange(3)
    ax1.bar(x - 0.18, o, 0.34, color=ACC, label="원본")
    ax1.bar(x + 0.18, a, 0.34, color=WARM, label="익명화")
    for xi, (vo, va) in enumerate(zip(o, a)):
        ax1.text(xi - 0.18, vo + 1.5, f"{vo:.1f}", ha="center", fontsize=7.4)
        ax1.text(xi + 0.18, va + 1.5, f"{va:.1f}", ha="center", fontsize=7.4)
    ax1.plot([-0.4, 0.4], [0.25, 0.25], color=INK, lw=1.0)
    ax1.plot([-0.4, 0.4], [10, 10], color=INK, lw=1.0, ls="--")
    ax1.text(0.42, 12.5, "우연: 393명 분류 0.25% (원본) /\n공개 코드 부분집합 검증 10명이면 10%", fontsize=7.0, color=INK)
    ax1.plot([0.6, 2.4], [50, 50], color=GREY, lw=0.9, ls=":")
    ax1.set_xticks(x, labels, fontsize=8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("정확도 (%)", fontsize=8.5)
    ax1.legend(fontsize=7.6, loc="upper right", frameon=False)
    ax1.set_title("표 4: 개인정보 지표 (공격자는 원본으로 학습된 UNVEIL)", fontsize=8.8)
    clean(ax1)
    labels2 = ["동작 인식 Top-1", "SONIC 추적 성공", "물체 다루기 추적"]
    o2, a2 = [88.7, 91.8, 96.4], [80.0, 72.3, 55.4]
    x2 = np.arange(3)
    ax2.bar(x2 - 0.18, o2, 0.34, color=ACC)
    ax2.bar(x2 + 0.18, a2, 0.34, color=WARM)
    for xi, (vo, va) in enumerate(zip(o2, a2)):
        ax2.text(xi - 0.18, vo + 1.5, f"{vo:.1f}", ha="center", fontsize=7.4)
        ax2.text(xi + 0.18, va + 1.5, f"{va:.1f}", ha="center", fontsize=7.4)
    ax2.set_xticks(x2, labels2, fontsize=8)
    ax2.set_ylim(0, 112)
    ax2.set_title("표 4·A.4: 쓸모 지표 (높을수록 좋음)", fontsize=8.8)
    clean(ax2)
    fig.tight_layout()
    check_layout(fig, "own_anonymization")
    fig.savefig(FIG / "own_anonymization.png")
    plt.close(fig)


def plot_toys():
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.6), dpi=170)
    ax = axs[0, 0]
    t1 = TOY["T1"]["reid_top1"]
    crops = TOY["T1"]["params"]["crops"]
    xs = np.arange(len(crops))
    clean_nn = [t1[f"crop{c}_clean_holdout"]["1nn"] * 100 for c in crops]
    leak_nn = [t1[f"crop{c}_holdout_and_mirror_in_train"]["1nn"] * 100 for c in crops]
    clean_lin = [t1[f"crop{c}_clean_holdout"]["linear"] * 100 for c in crops]
    ax.bar(xs - 0.27, clean_nn, 0.26, color=SOFT, label="1-NN, 시험 시연이 학습에 없음")
    ax.bar(xs, leak_nn, 0.26, color=WARM, label="1-NN, 시험 시연과 거울 사본이 학습에 있음")
    ax.bar(xs + 0.27, clean_lin, 0.26, color=ACC, label="선형, 시험 시연이 학습에 없음")
    ax.set_xticks(xs, [f"자르기 잡음 {c}" for c in crops], fontsize=7.6)
    ax.set_ylim(0, 128)
    ax.set_ylabel("재식별 Top-1 (%)", fontsize=8)
    ax.legend(fontsize=6.6, loc="upper right", frameon=False)
    ax.set_title("T1. 시험 시연이 학습에 들어가면 (운영자 120명)", fontsize=8.6)
    clean(ax)

    ax = axs[0, 1]
    t2 = TOY["T2"]["results"]
    for tau, c in ((0.25, SOFT), (0.5, ACC), (1.0, WARM)):
        es = [20, 100, 400]
        ax.plot(es, [t2[f"tau{tau}_E{e}"]["optimism_pp"] for e in es], "o-", color=c, lw=1.6, ms=4, label=f"체크포인트 흔들림 tau={tau}")
    ax.set_xscale("log")
    ax.set_xticks([20, 100, 400], ["20", "100", "400"])
    ax.set_xlabel("평가한 체크포인트 수", fontsize=8)
    ax.set_ylabel("과대 추정 (pp)", fontsize=8)
    ax.set_ylim(0, 5)
    ax.legend(fontsize=6.8, loc="upper left", frameon=False)
    ax.set_title("T2. 시험 99명으로 고른 체크포인트를 같은 99명에서 잴 때", fontsize=8.6)
    clean(ax)

    ax = axs[1, 0]
    t3 = TOY["T3"]["by_alpha"]
    al = [0.0, 0.3, 0.5, 0.7, 0.9]
    ax.plot(al, [t3[f"a{a}"]["gender_nonadaptive"] * 100 for a in al], "o--", color=GREY, lw=1.4, ms=4, label="성별, 비적응 공격자")
    ax.plot(al, [t3[f"a{a}"]["gender_adaptive"] * 100 for a in al], "o-", color=WARM, lw=1.6, ms=4, label="성별, 익명화 데이터로 다시 학습")
    ax.plot(al, [t3[f"a{a}"]["reid_nonadaptive"] * 100 for a in al], "s--", color=SOFT, lw=1.4, ms=4, label="재식별, 비적응")
    ax.plot(al, [t3[f"a{a}"]["reid_adaptive"] * 100 for a in al], "s-", color=ACC, lw=1.6, ms=4, label="재식별, 다시 학습")
    ax.axhline(50, color=GREY, lw=0.7, ls=":")
    ax.set_xlabel("익명화가 지운 운영자 성분 비율 alpha (더미 3명 섞음)", fontsize=8)
    ax.set_ylabel("정확도 (%)", fontsize=8)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6.6, loc="upper right", frameon=False)
    ax.set_title("T3. 공격자가 다시 학습하면 더 많이 되찾음", fontsize=8.6)
    clean(ax)

    ax = axs[1, 1]
    t5 = TOY["T5"]["results"]
    cvs = [0.05, 0.1, 0.19, 0.3, 0.5]
    ax.plot(cvs, [t5[f"cv{c}"]["r_fixed_distance_scaled"] for c in cvs], "o-", color=WARM, lw=1.6, ms=4, label="고정 거리 과제, 키 비율 축척")
    ax.plot(cvs, [t5[f"cv{c}"]["r_fixed_distance_unscaled"] for c in cvs], "o--", color=GREY, lw=1.4, ms=4, label="고정 거리 과제, 축척 없음")
    ax.plot(cvs, [t5[f"cv{c}"]["r_stride_distance_scaled"] for c in cvs], "s-", color=ACC, lw=1.4, ms=4, label="보폭(키 비례) 과제, 축척")
    ax.axhline(-0.25, color=INK, lw=0.8, ls=":")
    ax.text(0.33, -0.32, "표 3: 키와 뿌리 이동 범위 r = -0.25", fontsize=7.2, color=INK)
    ax.set_xlabel("과제 거리의 시행 간 변동 (변동계수)", fontsize=8)
    ax.set_ylabel("로봇 뿌리 이동 범위와 키의 상관 r", fontsize=8)
    ax.set_ylim(-0.8, 0.25)
    ax.legend(fontsize=6.6, loc="lower right", frameon=False)
    ax.set_title("T5. 뿌리 이동을 키로 축척하면 음의 상관이 생김", fontsize=8.6)
    clean(ax)
    fig.text(0.5, 0.004, "모두 우리가 정한 합성 분포의 결과입니다. 비율보다 방향을 보는 그림입니다.", ha="center", fontsize=7.4, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    check_layout(fig, "own_toys")
    fig.savefig(FIG / "own_toys.png")
    plt.close(fig)


def main():
    plot_split_overlap()
    plot_constant_baselines()
    plot_operator_ci()
    plot_anonymization()
    plot_toys()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
