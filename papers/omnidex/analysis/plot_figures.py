"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림을 쓰지 않고 논문 수치·재계산·toy 결과로 다시 그림).

own_scale_cost.png    : 표 1·DexGraspNet 2.0 초록의 장면 수와 장면당 파지 수, 데이터 생성 GPU 시간(부록 D와 재계산)
own_table3.png        : 표 3 Dstd Ego의 SR, SR*, CFR(본 물체/보지 않은 물체)와 "성공이면서 충돌 없음"의 가능한 범위
own_ablation.png      : 표 4 데이터 비율, 표 6 단계별 차이와 차이가 p<0.05가 되는 최소 n, 표 D1 가설 수와 지연
own_softwta_toy.png   : toy T1(직접 회귀) 모드 위 가설 비율, T2(확산) 모드 무게
own_release.png       : 공개 STD 파일 목록 점검: 표 2 장면 수와 공개 묶음 추정, 물체 수와 학습·시험 겹침
실행: python3 analysis/plot_figures.py  (numpy, matplotlib. recompute_results.json, release_audit_results.json, toy_softwta_results.json 필요)
한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서. 글리프가 없는 기호(빼기 U+2212, ±, ×, °)는 쓰지 않는다.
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
AUD = json.loads((ANA / "release_audit_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_softwta_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, LIGHT = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#6c8fbf"
PROBLEMS = []


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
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


def fmt_int(v, _=None):
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}K"
    return f"{v:g}"


def plot_scale_cost():
    v2, v3 = REC["V2_grasp_arithmetic"], REC["V3_compute"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=170, gridspec_kw={"width_ratios": [1.15, 1]})
    names = ["DDGC", "Afford-\nDexGrasp", "Clutter-\nDexGrasp", "DexGraspNet\n2.0", "OmniDex"]
    scenes = [400, 2000, 1000, 8270, 2.6e6]
    cols = [GREY, GREY, GREY, LIGHT, ACC]
    a.bar(range(5), scenes, color=cols, width=0.6)
    a.set_yscale("log")
    a.set_ylim(100, 3e8)
    a.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    a.set_xticks(range(5), names, fontsize=7.8)
    a.set_ylabel("장면 수 (로그)", fontsize=9)
    for i, s in enumerate(scenes):
        a.text(i, s * 1.35, fmt_int(s), ha="center", va="bottom", fontsize=7.8)
    a.text(3, 8270 * 12, f"장면당 파지\n{v2['dgn2']['grasps_per_scene']:,.0f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    a.text(4, 2.6e6 * 8, f"장면당 파지\n{v2['grasps_per_scene']:.0f}", ha="center", va="bottom", fontsize=7.6, color=ACC)
    a.set_title("장면 수 (표 1) 와 장면당 정답 파지", fontsize=9.3)
    a.set_xlabel("총 파지: DexGraspNet 2.0 4.27억 (초록), OmniDex 0.4B (본문)", fontsize=8)
    spines(a)
    labels = ["seed 최적화\n(재계산, 6천 물체)", "기하 DB\n(부록 D)", "렌더 DB\n(부록 D)", "장면마다 최적화\n(가정)"]
    vals = [v3["seed_opt"]["본문 '6,000개 이상'"]["seed_opt_A800_h"], v3["appendixD_geometry_h"], v3["appendixD_visual_h"],
            v3["scene_level_opt_h_if_500_inits_per_object"]]
    b.bar(range(4), vals, color=[WARM, ACC, LIGHT, GREY], width=0.6)
    b.set_yscale("log")
    b.set_ylim(1e3, 3e7)
    b.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    b.set_xticks(range(4), labels, fontsize=7.8)
    for i, v in enumerate(vals):
        b.text(i, v * 1.3, fmt_int(v), ha="center", va="bottom", fontsize=7.8)
    b.set_ylabel("A800 GPU 시간 (로그)", fontsize=9)
    b.set_title("데이터 생성 비용", fontsize=9.3)
    b.set_xlabel("seed: 4,000 후보 x 물체, 500개에 15분 / 장면마다: 물체 4.5개 x 15분", fontsize=7.8)
    spines(b)
    save(fig, "own_scale_cost")


def plot_table3():
    rows = REC["V5_sr_cfr_joint"]["rows"]
    t6 = REC["V6_table3_significance"]["vs_baselines"]
    methods = [("Ours", "OmniDex"), ("DexGraspVLA", "DexGraspVLA"), ("DexGraspNet 2.0", "DexGraspNet 2.0"), ("Grasp-as-You-Say", "GYS")]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), dpi=170, sharey=True)
    for ax, track, title in ((axes[0], "seen", "본 물체 (시험 62K 장면)"), (axes[1], "unseen", "보지 않은 물체 (시험 163K 장면)")):
        x = np.arange(len(methods))
        w = 0.2
        sr = [rows[f"{m} / Dstd / Ego / {track}"]["SR"] for m, _ in methods]
        cfr = [rows[f"{m} / Dstd / Ego / {track}"]["CFR"] for m, _ in methods]
        srs = []
        for m, _ in methods:
            if m == "Ours":
                srs.append(t6["DexGraspVLA"][f"{track}_SRs"]["ours"])
            else:
                srs.append(t6[m][f"{track}_SRs"]["base"])
        lo = [rows[f"{m} / Dstd / Ego / {track}"]["joint_low"] for m, _ in methods]
        hi = [rows[f"{m} / Dstd / Ego / {track}"]["joint_high"] for m, _ in methods]
        ax.bar(x - 1.5 * w, sr, width=w, color=ACC, label="SR_scene")
        ax.bar(x - 0.5 * w, srs, width=w, color=LIGHT, label="SR*_scene (손가락 힘 기법)")
        ax.bar(x + 0.5 * w, cfr, width=w, color=GREY, label="CFR")
        ax.bar(x + 1.5 * w, np.array(hi) - np.array(lo), bottom=lo, width=w, color=WARM, alpha=0.75, label="SR이면서 충돌 없음 (가능 범위)")
        ax.set_xticks(x, [n for _, n in methods], fontsize=8)
        ax.set_ylim(0, 112)
        ax.set_title(title, fontsize=9.3)
        spines(ax)
    axes[0].set_ylabel("%", fontsize=9)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.03, 1.2), ncol=4, fontsize=7.6, frameon=False)
    axes[1].set_xlabel("DexGraspVLA: CFR 42.86 < SR* 54.97 (SR*의 성공은 충돌 없음을 요구하지 않음)", fontsize=7.8)
    axes[0].set_xlabel("본문 '55.80 SRscene'은 SR* 열. SR 열 차이는 9.30 %p", fontsize=7.8)
    save(fig, "own_table3")


def plot_ablation():
    v8, v10 = REC["V8_ablations"], REC["V10_latency"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.2, 3.9), dpi=170, gridspec_kw={"width_ratios": [1, 1.25, 1]})
    fr = [20, 40, 60, 80, 100]
    sr = [40.50, 41.04, 43.84, 44.32, 44.41]
    cfr = [81.54, 82.64, 82.13, 84.15, 83.66]
    a.plot(fr, sr, color=ACC, marker="o", ms=3.5, label="SR_scene")
    a2 = a.twinx()
    a2.plot(fr, cfr, color=WARM, marker="s", ms=3.5, label="CFR")
    a.set_ylim(38, 47)
    a2.set_ylim(80, 86)
    a.set_xticks(fr)
    a.set_xlabel("학습 데이터 비율 (%)", fontsize=8.5)
    a.set_ylabel("SR_scene (%)", fontsize=8.5, color=ACC)
    a2.set_ylabel("CFR (%)", fontsize=8.5, color=WARM)
    a.set_title("표 4: CFR은 80%에서 최대", fontsize=9)
    for s in ("top",):
        a.spines[s].set_visible(False)
        a2.spines[s].set_visible(False)
    steps = v8["table6_steps"]
    names = ["STAND\n-> WTA", "+SDF", "+thumb\n/opp", "+closure", "무작위\n-> 순위", "TTP\n-> 순위"]
    d = [s["diff"] for s in steps]
    n = v8["n_assumed"]
    half = [1.96 * np.sqrt(2 * (s["to"] / 100) * (1 - s["to"] / 100) / n) * 100 for s in steps]
    b.bar(range(6), d, color=[GREY, LIGHT, LIGHT, LIGHT, ACC, ACC], width=0.6, yerr=half, capsize=3, ecolor=INK)
    for i, s in enumerate(steps):
        b.text(i, d[i] + half[i] + 0.25, f"n>={fmt_int(s['min_n_for_p05'])}", ha="center", va="bottom", fontsize=6.9)
    b.set_xticks(range(6), names, fontsize=7.4)
    b.set_ylim(0, 11)
    b.set_ylabel("SR_scene 차이 (%p)", fontsize=8.5)
    b.set_title("표 6 단계별 차이와 p<0.05 최소 n", fontsize=9)
    b.set_xlabel("막대: 시험 22,500 장면 가정의 95% 폭", fontsize=7.8)
    spines(b)
    ms = [219.14, 233.35, 266.39, 325.20, 543.93, 948.33, 1598.41]
    srm = [36.08, 38.02, 41.06, 42.47, 43.41, 44.37, 44.41]
    c.plot(ms, srm, color=ACC, marker="o", ms=3.5)
    for m, x, y in zip([1, 2, 4, 8, 16, 32, 64], ms, srm):
        if m in (1, 4, 16, 64):
            c.text(x * 1.06, y - 0.9, f"M={m}", fontsize=7.4)
    c.scatter([6044.60], [36.16], color=WARM, s=20, zorder=3)
    c.text(6044.60 * 0.55, 37.0, "TTP", fontsize=7.6, color=WARM)
    c.set_xscale("log")
    c.set_xlim(150, 9000)
    c.set_ylim(34, 47)
    c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    c.set_xlabel("추론 시간 (ms, 로그)", fontsize=8.5)
    c.set_ylabel("SR_scene (%)", fontsize=8.5)
    c.set_title(f"표 D1: M=1 -> 64에 지연 {v10['ratio_M64_over_M1']:.1f}배", fontsize=9)
    spines(c)
    save(fig, "own_ablation")


def plot_toy():
    t1, t2 = TOY["T1_regression"], TOY["T2_diffusion"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 4.0), dpi=170, gridspec_kw={"width_ratios": [1, 1.25]})
    taus = [0.001, 0.01, 0.1, 1.0, 10.0]
    for M, col in ((4, GREY), (16, LIGHT), (64, ACC)):
        ys = [t1[f"M{M}_soft_tau{t:g}"]["on_mode_frac"] for t in taus]
        a.plot(taus, ys, marker="o", ms=3.5, color=col, label=f"Soft WTA, M={M}")
        a.scatter([5e-4], [t1[f"M{M}_wta"]["on_mode_frac"]], marker="x", color=col, s=24)
    a.scatter([5e-4], [t1["M64_mse"]["on_mode_frac"]], marker="s", color=WARM, s=16, label="MSE (모든 M)")
    a.set_xscale("log")
    a.set_xlim(3e-4, 20)
    a.set_ylim(-0.05, 1.12)
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlabel("온도 tau (x: hard WTA)", fontsize=8.5)
    a.set_ylabel("모드 위 가설 비율", fontsize=8.5)
    a.set_title("T1 직접 회귀: tau가 맞을 때만 모든 가설이 모드에", fontsize=9)
    a.legend(loc="center left", fontsize=7.4, frameon=False)
    spines(a)
    keys = ["standard", "softwta_M4_tau10", "softwta_M4_tau1", "softwta_M64_tau1", "softwta_M4_tau0.1", "softwta_M16_tau0.1",
            "softwta_M64_tau0.1"]
    labels = ["표준", "M4\ntau10", "M4\ntau1", "M64\ntau1", "M4\ntau0.1", "M16\ntau0.1", "M64\ntau0.1"]
    wts = np.array([t2[k]["mode_weights_mean"] for k in keys])
    true = TOY["setup"]["weights"]
    bottom = np.zeros(len(keys))
    cmap = [ACC, LIGHT, "#e3b07c", WARM]
    for j in range(4):
        b.bar(range(len(keys)), wts[:, j], bottom=bottom, color=cmap[j], width=0.62, label=f"모드 {j + 1} (참 {true[j]:.1f})")
        bottom += wts[:, j]
    for i, k in enumerate(keys):
        b.text(i, 1.02, f"TV {t2[k]['tv_to_true']:.2f}", ha="center", va="bottom", fontsize=7)
    b.set_xticks(range(len(keys)), labels, fontsize=7.6)
    b.set_ylim(0, 1.32)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_ylabel("표집한 모드 무게", fontsize=8.5)
    b.set_title("T2 확산 (식 1, 같은 잡음): 작은 tau는 드문 모드를 지움", fontsize=9)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=7.2, frameon=False)
    spines(b)
    save(fig, "own_softwta_toy")


def plot_release():
    r2, r5, r7 = AUD["V13_objects"], AUD["V16_test_annotations"], AUD["V18_observations"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=170)
    labels = ["학습+본 물체\n시험", "보지 않은\n물체 시험"]
    paper = [919 + 62, 163]
    rel = [r7["est_train_scenes"] / 1000, r5["test_scene_files"] / 1000]
    x = np.arange(2)
    a.bar(x - 0.18, paper, width=0.34, color=GREY, label="표 2 Dstd (K)")
    a.bar(x + 0.18, rel, width=0.34, color=ACC, label="공개 STD (K)")
    for i in range(2):
        a.text(i - 0.18, paper[i] + 15, f"{paper[i]:.0f}", ha="center", va="bottom", fontsize=7.8)
        a.text(i + 0.18, rel[i] + 15, f"{rel[i]:.0f}", ha="center", va="bottom", fontsize=7.8)
    a.set_xticks(x, labels, fontsize=8.2)
    a.set_ylim(0, 1200)
    a.set_ylabel("장면 수 (천)", fontsize=8.5)
    a.set_title("장면 수: 표 2와 공개 묶음", fontsize=9.2)
    a.set_xlabel("공개 학습 쪽은 관측 묶음 바이트로 낸 추정, 시험은 정답 파일 수", fontsize=7.8)
    a.legend(loc="upper right", fontsize=7.6, frameon=False)
    spines(a)
    vals = [r2["train_objects"], r2["test_objects"], r2["overlap"]]
    b.bar(range(3), vals, color=[LIGHT, ACC, WARM], width=0.55)
    b.set_yscale("log")
    b.set_ylim(1, 3e4)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for i, v in enumerate(vals):
        b.text(i, v * 1.25, f"{v:,}", ha="center", va="bottom", fontsize=8)
    b.set_xticks(range(3), ["학습 폴더\n물체", "시험 폴더\n물체", "두 폴더에\n모두 (SHA-256 같음)"], fontsize=8)
    b.set_ylabel("물체 수 (로그)", fontsize=8.5)
    b.set_title(f"충돌 자산 물체: 시험 물체의 {r2['overlap_share_of_test_pct']:.1f}%가 학습 폴더에도", fontsize=9.2)
    spines(b)
    save(fig, "own_release")


def main():
    plot_scale_cost()
    plot_table3()
    plot_ablation()
    plot_toy()
    plot_release()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout/glyph problems:", PROBLEMS if PROBLEMS else 0)


if __name__ == "__main__":
    main()
