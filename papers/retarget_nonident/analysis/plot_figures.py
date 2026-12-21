"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림을 쓰지 않고 공개 결과 파일·토이 결과로 다시 그림).

own_sif_main.png        : 1,891 triple의 방법별 SIF(raw, length-controlled)와 원본 골격 블록 구간, |SIF| < 0.10 띠
own_sif_null.png        : 세 클립 triple 하나의 널 SIF 분포(U자)와, 클립 수 분포로 예측한 널 폭 대 결과 파일의 널 폭
own_gauge.png           : 토이 T1 회전 게이지별 목적 함수·사상 오차·SIF, 토이 T4 참 짝 수에 따른 사상 오차(d = 2, 32)
own_condmean.png        : 짝짓기 방식별 칸 안 분산 비(닫힌 해, MLP 학습·보류 원본)와 논문 표 18 사다리
own_sif_vs_variation.png: SIF와 출력 변동비(Truebones 1,891과 G1) — 둘이 따로 움직임
실행: python3 analysis/plot_figures.py   (numpy, matplotlib. recompute·toy 결과 JSON 필요)
한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서. 빼기는 ASCII '-'만 쓴다(U+2212 글리프 없음).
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
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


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
TG = json.loads((ANA / "toy_gauge_results.json").read_text(encoding="utf-8"))
TC = json.loads((ANA / "toy_condmean_results.json").read_text(encoding="utf-8"))
TS = json.loads((ANA / "toy_sif_results.json").read_text(encoding="utf-8"))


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


def ascii_log(ax, which="xy"):
    """로그 축 눈금을 ASCII 글자로(기본 수식 글꼴의 U+2212를 피함)."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for w in which:
        axis = ax.xaxis if w == "x" else ax.yaxis
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(NullFormatter())


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_sif_main():
    rows = REC["V3_table9"]["rows"]
    order = sorted(rows, key=lambda m: rows[m]["json_raw"])
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=170)
    ax.axvspan(-0.10, 0.10, color="#eeeeea", zorder=0)
    ax.axvline(0, color=GREY, lw=0.8)
    for i, m in enumerate(order):
        r = rows[m]
        lo, hi = r["json_ci_raw"]
        ax.plot([lo, hi], [i + 0.13, i + 0.13], color=ACC, lw=1.6)
        ax.plot(r["json_raw"], i + 0.13, "o", color=ACC, ms=5)
        ax.plot(r["json_len"], i - 0.13, "s", mfc="white", mec=WARM, ms=5)
        tag = {"at floor": "바닥", "near floor": "바닥 근처", "above floor": "바닥 위"}[r["reading_recomputed"]]
        if r["reading_holm"] != r["reading_recomputed"]:
            tag += " (Holm: 바닥)"
        ax.text(0.585, i, tag, va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlim(-0.2, 0.75)
    ax.set_xlabel("SIF (triple 평균)", fontsize=9)
    ax.plot([], [], "o-", color=ACC, label="raw, 95% 구간(원본 골격 34개 블록)")
    ax.plot([], [], "s", mfc="white", mec=WARM, label="length-controlled")
    ax.legend(fontsize=7.5, loc=(0.36, 0.01), frameon=False)
    ax.set_title("1,891 triple의 SIF (공개 결과 파일 sif_1891.json), 회색 띠 |SIF| < 0.10", fontsize=9.5)
    spines(ax)
    save(fig, "own_sif_main")


def plot_sif_null():
    rng = np.random.default_rng(0)
    r = []
    for _ in range(20000):
        a, b = rng.standard_normal((3, 6)), rng.standard_normal((3, 6))
        da = np.array([np.linalg.norm(a[i] - a[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
        db = np.array([np.linalg.norm(b[i] - b[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
        r.append(np.corrcoef(da, db)[0, 1])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=170, gridspec_kw={"width_ratios": [1.2, 1]})
    a.hist(r, bins=40, range=(-1, 1), color=LIGHT, edgecolor="white")
    a.set_xlabel("원본을 무시한 출력의 SIF (세 클립 triple 하나)", fontsize=8.5)
    a.set_ylabel("빈도 (20,000번)", fontsize=8.5)
    a.set_title(f"평균 {np.mean(r):.3f}, 표준편차 {np.std(r):.3f} (이론 0.707)", fontsize=9)
    spines(a)
    v2 = REC["V2_null_scale"]
    names = ["49", "37", "1891"]
    pred = [v2[n]["pred_mean_null_sd_independent"] for n in names]
    obs = [np.mean(v2[n].get("json_shuffled_sd_independent_range", v2[n].get("json_implied_sd_from_z_range")))
           for n in names]
    obs_hi = [max(v2[n].get("json_shuffled_sd_independent_range", v2[n].get("json_implied_sd_from_z_range")))
              for n in names]
    x = np.arange(3)
    b.bar(x - 0.18, pred, 0.34, color=ACC, label="클립 수 분포로 예측")
    b.bar(x + 0.18, obs_hi, 0.34, color=GREY, label="결과 파일(방법별 최댓값)")
    for i in range(3):
        b.text(x[i] - 0.18, pred[i] + 0.003, f"{pred[i]:.3f}", ha="center", fontsize=7.5)
        b.text(x[i] + 0.18, obs_hi[i] + 0.003, f"{obs_hi[i]:.3f}", ha="center", fontsize=7.5)
    b.set_xticks(x, ["49 triple", "37 교집합", "1,891 triple"], fontsize=8)
    b.set_ylabel("triple 평균의 널 표준편차", fontsize=8.5)
    b.set_ylim(0, 0.13)
    b.legend(fontsize=7.5, frameon=False, loc="upper right")
    b.set_title("독립 triple 가정의 널 폭", fontsize=9)
    spines(b)
    del obs
    save(fig, "own_sif_null")


def plot_gauge():
    t1 = TG["T1_isotropic"]["linear"]
    th = np.array(t1["curve_theta_deg"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=170)
    a.plot(th, t1["curve_err_rotation"], color=WARM, lw=1.6, label="사상 상대 오차")
    a.plot(th, t1["curve_sif_rotation"], color=ACC, lw=1.6, label="SIF (triple 600개)")
    a.axhline(t1["sif_true_map"], color=ACC, ls=":", lw=1)
    a.text(200, t1["sif_true_map"] + 0.08, f"참 사상의 SIF {t1['sif_true_map']:.2f}", fontsize=7.5, color=ACC)
    a.plot(th, np.zeros_like(th) + t1["loss_range"][1], color=INK, lw=1, ls="--", label="목적 함수 (모든 각에서 같음)")
    a.set_xlabel("B 잠재 공간 회전각 (도)", fontsize=8.5)
    a.set_ylim(-0.2, 4.4)
    a.legend(fontsize=7.2, frameon=False, loc="upper left")
    a.set_title("짝 없는 맞추기: 목적은 같고 사상은 다름 (선형 2차원)", fontsize=9)
    spines(a)
    t4 = TG["T4_anchor_pairs"]
    for key, col, lab in (("d2", ACC, "d = 2"), ("d32", WARM, "d = 32")):
        ks = [int(k) for k in t4[key]]
        ys = [t4[key][k]["rel_err_mean"] for k in t4[key]]
        b.plot([max(k, 0.5) for k in ks], ys, "o-", color=col, ms=4, label=lab)
    b.set_xscale("log")
    b.set_yscale("log")
    ascii_log(b)
    b.set_xlabel("참 짝 수 k (0은 0.5 위치에 표시)", fontsize=8.5)
    b.set_ylabel("사상 상대 오차", fontsize=8.5)
    b.legend(fontsize=8, frameon=False)
    b.set_title("직교 프로크루스테스로 상대 회전 고르기 (잡음 0.1)", fontsize=9)
    spines(b)
    save(fig, "own_gauge")


def plot_condmean():
    Ms = [int(m) for m in TC["M_values"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=170)
    cf = TC["T5_closed_form"]["0"]
    a.plot(Ms, [cf[str(m)]["exclude"]["held_out"]["var_ratio"] for m in Ms], "o-", color=WARM, ms=4,
           label="자기 제외 (닫힌 해, 1/(M-1)^2)")
    a.plot(Ms, [max(cf[str(m)]["uniform"]["held_out"]["var_ratio"], 1e-5) for m in Ms], "s-", color=GREY, ms=4,
           label="자기 포함 균등 (닫힌 해, 0)")
    a.plot(Ms, [cf[str(m)]["true"]["held_out"]["var_ratio"] for m in Ms], "^-", color=ACC, ms=4, label="참 짝")
    lad = REC["V10_table18"]["rows"]
    a.plot(Ms, [lad[str(m)]["ratio_mean"] if str(m) in lad else lad[m]["ratio_mean"] for m in Ms], "x--", color=INK,
           ms=5, label="논문 표 18 (보류 원본)")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(5e-6, 3)
    ascii_log(a)
    a.set_xlabel("칸마다 학습 원본 수 M", fontsize=8.5)
    a.set_ylabel("칸 안 출력 분산 / 참 목표 분산", fontsize=8.5)
    a.legend(fontsize=7, frameon=False, loc="lower left")
    a.set_title("선형 모델, 짝짓기별 극한", fontsize=9)
    spines(a)
    seeds = list(TC["T6_mlp"])
    for pairing, col, mk, lab in (("uniform", GREY, "s", "자기 포함 균등"), ("exclude", WARM, "o", "자기 제외"),
                                  ("true", ACC, "^", "참 짝")):
        ho = [np.mean([TC["T6_mlp"][s][str(m)][pairing]["held_out"]["var_ratio"] for s in seeds]) for m in Ms]
        tr = [np.mean([TC["T6_mlp"][s][str(m)][pairing]["train"]["var_ratio"] for s in seeds]) for m in Ms]
        b.plot(Ms, ho, mk + "-", color=col, ms=4, label=f"{lab}, 보류 원본")
        b.plot(Ms, tr, mk + ":", color=col, ms=4, mfc="white", label=f"{lab}, 학습 원본")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_ylim(3e-3, 3)
    ascii_log(b)
    b.set_xlabel("칸마다 학습 원본 수 M", fontsize=8.5)
    b.legend(fontsize=6.6, frameon=False, loc="lower left", ncol=2)
    b.set_title("작은 MLP, 1,500단계 (시드 2개 평균)", fontsize=9)
    spines(b)
    save(fig, "own_condmean")


def plot_sif_vs_variation():
    rows = REC["V3_table9"]["rows"]
    g1 = REC["V11_robots"]["g1_raw"]
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=170)
    for m, r in rows.items():
        v = max(r["json_variation"], 3e-4)
        ax.plot(v, r["json_raw"], "o", color=ACC, ms=5)
    lab_g1 = {"true_retarget": "G1 참 대응", "random_clip": "G1 무작위 클립", "unpaired_objective": "G1 짝 없는 목적",
              "averaging_objective": "G1 평균화 목적", "true_pair_model": "G1 참 짝 모델"}
    for m, name in lab_g1.items():
        if m in g1:
            ax.plot(max(g1[m]["variation"], 3e-4), g1[m]["sif"], "D", color=WARM, ms=5)
    notes = [("ACE-I", rows["ACE-I"]["json_variation"], rows["ACE-I"]["json_raw"], 8, 6),
             ("MoReFlow-T", rows["MoReFlow-T"]["json_variation"], rows["MoReFlow-T"]["json_raw"], 8, 6),
             ("AnyTop", rows["AnyTop"]["json_variation"], rows["AnyTop"]["json_raw"], -40, -14),
             ("ANCHOR (변동 0)", 3e-4, rows["ANCHOR"]["json_raw"], 8, -12),
             ("G1 평균화 목적", g1["averaging_objective"]["variation"], g1["averaging_objective"]["sif"], 8, 4),
             ("G1 짝 없는 목적", max(g1["unpaired_objective"]["variation"], 3e-4), g1["unpaired_objective"]["sif"], 8, 4),
             ("G1 참 대응", g1["true_retarget"]["variation"], g1["true_retarget"]["sif"], -70, -4),
             ("G1 무작위 클립", g1["random_clip"]["variation"], g1["random_clip"]["sif"], 8, -12)]
    for txt, x, y, dx, dy in notes:
        ax.annotate(txt, (max(x, 3e-4), y), xytext=(dx, dy), textcoords="offset points", fontsize=7.3)
    ax.set_xscale("log")
    ax.set_xlim(2e-4, 5)
    ascii_log(ax, "x")
    ax.set_ylim(-0.15, 1.05)
    ax.axhspan(-0.10, 0.10, color="#eeeeea", zorder=0)
    ax.set_xlabel("출력 변동비 (출력 쌍 거리 / 원본 쌍 거리, 중앙값, raw)", fontsize=8.5)
    ax.set_ylabel("SIF (raw)", fontsize=8.5)
    ax.plot([], [], "o", color=ACC, label="Truebones 1,891 triple (14개 방법)")
    ax.plot([], [], "D", color=WARM, label="사람 -> G1 (표 27)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title("SIF는 크기에 무관: 변동비가 0.001-0.05여도 SIF 0.2-0.4", fontsize=9.5)
    spines(ax)
    save(fig, "own_sif_vs_variation")


def main():
    plot_sif_main()
    plot_sif_null()
    plot_gauge()
    plot_condmean()
    plot_sif_vs_variation()
    if PROBLEMS:
        raise SystemExit(f"layout/glyph 문제: {PROBLEMS}")
    print("ok: 5 figures, check_layout 0건")


if __name__ == "__main__":
    main()
