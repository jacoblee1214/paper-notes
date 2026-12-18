"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림을 쓰지 않고 논문 수치·판독 값으로 다시 그림).

own_success_ci.png      : 표 II 배치 성공률(조건당 5회)과 표 I 수집 성공/시도의 Wilson 95% 구간, Fisher p
own_time_power.png      : 표 II 과제 시간(±를 표준편차로 가정)과 Contact AFC on 대비 시간·에너지·평균 전력
own_joint_tracking.png  : 그림 3 판독: 관절별 RMSE(표기 값, 판독 값, 지연 보정 뒤)와 지연
own_fig7b_timeline.png  : 그림 7(b) 판독 통과 시각을 이은 누적 회전각, 음영 구간, 표 II 과제 시간 범위
own_fg_afc_rules.png    : 식 (1)의 T_f 단위에 따른 각도 보정량, 식 (2)–(3)의 AFC 이득
실행: python3 analysis/plot_figures.py   (numpy, matplotlib. recompute_results.json, figure_read_results.json 필요)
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
    """matplotlib이 로그로 내는 글리프 대체 경고(예: 수식 글꼴의 U+2212)를 모은다."""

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
FR = json.loads((ANA / "figure_read_results.json").read_text(encoding="utf-8"))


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


def plot_success_ci():
    v2, v1 = REC["V2_table2_success"], REC["V1_table1"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=170, gridspec_kw={"width_ratios": [2.1, 1]})
    keys = ["teleop_off", "teleop_on", "contact_off", "contact_on", "fg_off", "dexfit"]
    labels = ["원격\nAFC 끔", "원격\nAFC 켬", "접촉\nAFC 끔", "접촉\nAFC 켬", "FG\nAFC 끔", "DexFIT\nFG+AFC"]
    for i, k in enumerate(keys):
        row = v2["rows"][k]
        p = 100 * row["k"] / row["n"]
        lo, hi = row["wilson95_pct"]
        a.bar(i, p, color=ACC if k == "dexfit" else (LIGHT if row["k"] == row["n"] else GREY), width=0.62)
        a.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=INK, capsize=4, lw=1)
        a.text(i, hi + 3, f"{row['k']}/{row['n']}", ha="center", va="bottom", fontsize=8.5)
    a.set_xticks(range(len(keys)), labels, fontsize=8)
    a.set_ylim(0, 120)
    a.set_yticks([0, 20, 40, 60, 80, 100])
    a.set_ylabel("성공률 (%)", fontsize=9)
    f = v2["fisher_pairs"]
    a.set_title("표 II 배치 성공률과 Wilson 95% 구간 (조건당 5회)", fontsize=9.5)
    a.set_xlabel(f"Fisher 양측: 5/5 대 1/5 p = {f['contact_off_vs_contact_on']:.3f}, 5/5 대 0/5 p = {f['teleop_off_vs_dexfit']:.3f}, "
                 f"5/5끼리 p = 1", fontsize=8.3)
    spines(a)
    keys1, labels1 = ["teleop", "contact", "fg"], ["원격", "접촉", "FG"]
    for i, k in enumerate(keys1):
        row = v1["rows"][k]
        p = row["rate_pct"]
        lo, hi = row["wilson95_pct"]
        b.bar(i, p, color=GREY if k == "teleop" else LIGHT, width=0.6)
        b.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=INK, capsize=4, lw=1)
        b.text(i, hi + 3, row["success_try"], ha="center", va="bottom", fontsize=8.5)
    b.set_xticks(range(3), labels1, fontsize=8.5)
    b.set_ylim(0, 120)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.set_title("표 I 수집 성공/시도", fontsize=9.5)
    b.set_xlabel(f"Fisher: 원격 대 접촉 p = {v1['pairs']['teleop_vs_contact']['fisher_success_per_try']:.3f}", fontsize=8.3)
    spines(b)
    save(fig, "own_success_ci")


def plot_time_power():
    v3, v5, v7 = REC["V3_table2_time"], REC["V5_power"], REC["V7_scaling40"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.2), dpi=170, gridspec_kw={"width_ratios": [1.25, 1]})
    names = ["접촉\nAFC 끔\n(성공 1회)", "접촉\nAFC 켬", "FG\nAFC 끔", "DexFIT", "DexFIT\n시연 40개"]
    mean = [40.39, 41.86, 31.48, 26.45, 24.22]
    sd = [0, 9.31, 5.37, 1.41, 11.50]
    cols = [GREY, LIGHT, LIGHT, ACC, "#b7c6dd"]
    for i, (m, s, c) in enumerate(zip(mean, sd, cols)):
        a.bar(i, m, color=c, width=0.62)
        if s:
            a.errorbar(i, m, yerr=s, color=INK, capsize=4, lw=1)
        a.text(i, m + s + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(range(len(names)), names, fontsize=7.8)
    a.set_ylim(0, 64)
    a.set_ylabel("과제 시간 (s)", fontsize=9)
    a.set_title("표 II 과제 시간: 평균과 +/- 막대 (표준편차로 가정)", fontsize=9.2)
    a.set_xlabel(f"Welch: DexFIT 대 접촉 AFC 켬 p = {v3['dexfit_vs_contact_on']['welch_pm_as_sd']['p']:.3f}, "
                 f"대 FG AFC 끔 p = {v3['dexfit_vs_fg_off']['welch_pm_as_sd']['p']:.2f}\n"
                 f"시연 40개 대 10개 p = {v7['welch_time_pm_as_sd_n5']['p']:.2f} (시행 5회 가정)", fontsize=8)
    spines(a)
    rows = v5["rows"]
    base_t, base_e = rows["contact_on"]["time_s"], rows["contact_on"]["energy_kJ"]
    base_p = base_e / base_t
    conds = [("contact_off", "접촉\nAFC 끔"), ("fg_off", "FG\nAFC 끔"), ("dexfit", "DexFIT")]
    width = 0.25
    for j, (metric, lab, col) in enumerate((("t", "과제 시간", GREY), ("e", "에너지", LIGHT), ("p", "평균 전력 (에너지/시간)", WARM))):
        vals = []
        for key, _ in conds:
            t, e = rows[key]["time_s"], rows[key]["energy_kJ"]
            vals.append(100 * {"t": t / base_t, "e": e / base_e, "p": (e / t) / base_p}[metric])
        xs = np.arange(len(conds)) + (j - 1) * width
        b.bar(xs, vals, width=width, color=col, label=lab)
        b.text(xs[-1], vals[-1] + 2, f"{vals[-1]:.0f}", ha="center", va="bottom", fontsize=7.8)
    b.axhline(100, color=INK, lw=0.8, ls="--")
    b.set_xticks(range(len(conds)), [c for _, c in conds], fontsize=8)
    b.set_ylim(0, 150)
    b.set_ylabel("접촉 AFC 켬 = 100 (%)", fontsize=9)
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.6, frameon=False)
    b.set_xlabel(f"평균 전력 {v5['power_range_kW'][0]:.1f}-{v5['power_range_kW'][1]:.1f} kW (에너지 단위 kJ 그대로)", fontsize=8)
    spines(b)
    save(fig, "own_time_power")


def plot_joint_tracking():
    j = FR["fig3"]["joints"]
    v8 = REC["V8_fig3"]["figure_read"]
    names = ["thumb J1", "thumb J2", "thumb J3", "thumb J4", "index J1", "index J2", "index J3", "index J4"]
    labels = [("엄지" if n.startswith("thumb") else "검지") + "\n" + n.split()[1] for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=170, gridspec_kw={"width_ratios": [1.8, 1]})
    x = np.arange(len(names))
    w = 0.27
    a.bar(x - w, [v8[n]["paper_rmse"] for n in names], width=w, color=GREY, label="그림 3 표기 RMSE")
    a.bar(x, [j[n]["rmse_raw"] for n in names], width=w, color=LIGHT, label="판독 RMSE")
    a.bar(x + w, [j[n]["rmse_lag_comp"] for n in names], width=w, color=ACC, label="판독, 지연 보정 뒤")
    a.set_xticks(x, labels, fontsize=8)
    a.set_ylim(0, 30)
    a.set_ylabel("장갑-로봇 관절각 RMSE (deg)", fontsize=9)
    a.legend(loc="upper right", fontsize=7.8, frameon=False)
    tip = FR["fig3"]["index_fingertip_mm"]
    a.set_title("그림 3 판독: 지연을 보정하면 검지 오차는 크게 줄고 엄지는 남음", fontsize=9.2)
    a.set_xlabel(f"검지 손끝(마디 45, 25, 20 mm 가정): {tip['rmse_raw']:.1f} mm, 지연 {tip['common_lag_ms']} ms 보정 뒤 "
                 f"{tip['rmse_after_common_lag']:.1f} mm", fontsize=8)
    spines(a)
    pd = [v8[n]["paper_delay"] for n in names]
    rd = [j[n]["lag_ms"] for n in names]
    b.plot([30, 120], [30, 120], color=GREY, lw=0.8, ls="--")
    b.scatter([p for p, n in zip(pd, names) if n != "index J1"], [r for r, n in zip(rd, names) if n != "index J1"],
              color=ACC, s=22, zorder=3, label="움직임 20도 넘는 관절 등")
    b.scatter([pd[4]], [rd[4]], color=WARM, s=26, zorder=3, label="검지 J1 (움직임 약 4도)")
    b.set_xlim(30, 120)
    b.set_ylim(30, 120)
    b.set_xlabel("그림 3 표기 지연 (ms)", fontsize=9)
    b.set_ylabel("판독 지연 (ms)", fontsize=9)
    b.set_title("지연: 7개 관절이 표기 값과 6 ms 안", fontsize=9.2)
    b.legend(loc="upper left", fontsize=7.6, frameon=False)
    spines(b)
    save(fig, "own_joint_tracking")


def plot_fig7b():
    f7 = FR["fig7b"]
    c = f7["crossing_s"]
    v12 = REC["V12_fig7b_vs_table2"]
    ts = [0.0, c["100"], c["200"], c["300"], c["350"], c["400"], c["430"], 30.0, f7["t_end"]]
    angs = [0.0, 100, 200, 300, 350, 400, 430, f7["angle_at"]["30.00"], f7["angle_max"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=170)
    s0, s1 = f7["shade_s"]
    ax.axvspan(s0, s1, color="#f3c7c0", alpha=0.6, lw=0)
    ax.axvspan(26.45 - 1.41, 26.45 + 1.41, color="#cfdcef", alpha=0.9, lw=0)
    ax.axhline(300, color=INK, lw=0.8, ls="--")
    ax.axvline(v12["min_single_time_pm_as_sample_sd"], color=ACC, lw=0.9, ls=":")
    ax.plot(ts, angs, color="#2e7d32", lw=1.8, marker="o", ms=3.5)
    ax.annotate(f"300도 통과 {c['300']:.1f} s", (c["300"], 300), xytext=(3.0, 370), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    ax.text(s0 + 0.4, 462, f"음영 구간 {s0:.1f}-{s1:.1f} s", fontsize=8.3, va="center")
    ax.text(s0 + 0.4, 438 - 55, f"시작 시 {f7['angle_at']['shade_start']:.0f}도", fontsize=8, va="center")
    ax.text(28.4, 150, "표 II DexFIT\n26.45 +/- 1.41 s", fontsize=8, va="center")
    ax.annotate(f"시행 5회에서 한 시행이\n가질 수 있는 최단 {v12['min_single_time_pm_as_sample_sd']:.1f} s",
                (v12["min_single_time_pm_as_sample_sd"], 70), xytext=(9.0, 40), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=ACC, lw=0.7))
    ax.text(31.0, 292, "성공 기준 300도", fontsize=8, va="top", color=INK)
    ax.set_xlim(0, 37.5)
    ax.set_ylim(0, 490)
    ax.set_xlabel("시간 (s)", fontsize=9)
    ax.set_ylabel("누적 회전각 (deg)", fontsize=9)
    ax.set_title("그림 7(b) 판독 통과 시각을 이은 선과 표 II 과제 시간 (그림 판독 값)", fontsize=9.3)
    spines(ax)
    save(fig, "own_fig7b_timeline")


def plot_rules():
    v10 = REC["V10_fg_units"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=170)
    dp = np.linspace(0.1, v10["dP_max_from_ambient_pa"], 200)
    a.plot(dp / 1000, 30 * dp / 1e6, color=ACC, lw=1.8, label="T_f가 Pa 단위")
    a.plot(dp / 1000, 30 * dp * 100 / 1e6, color=WARM, lw=1.8, label="T_f가 0.01 Pa 단위")
    a.axhline(2.59, color=GREY, lw=0.9, ls="--")
    a.axhline(100, color=INK, lw=0.9, ls=":")
    a.text(23.5, 3.3, "장갑 보정 RMSE 2.59도", fontsize=7.8, ha="right", va="bottom")
    a.text(23.5, 125, "관절 범위 100도", fontsize=7.8, ha="right", va="bottom")
    a.set_yscale("log")
    a.set_ylim(1e-4, 1e3)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_xlim(0, 24)
    a.set_xlabel("기준값을 뺀 압력 증가 (kPa, BMP384 상한까지)", fontsize=8.5)
    a.set_ylabel("DIP·PIP 보정 각 (deg, K = 30)", fontsize=8.5)
    a.set_title("식 (1): T_f 단위에 따라 보정 각이 100배 달라짐", fontsize=9.2)
    a.legend(loc="lower right", fontsize=7.8, frameon=False)
    spines(a)
    w = np.linspace(-5, 15, 401)
    g = [max(0.0, min(max(10 - x, -10), 10) / 10 * 500) for x in w]
    b.plot(w, g, color=ACC, lw=1.8)
    tv = [3.881, 6.603, 9.107]
    b.scatter(tv, [max(0.0, (10 - x) / 10 * 500) for x in tv], color=WARM, s=22, zorder=3, label="표 II AFC 켬 세 조건의 평균 각속도")
    b.scatter([11.342], [0], color=INK, s=22, zorder=3, label="시연 40개 평균 각속도")
    b.set_xlim(-5, 15)
    b.set_ylim(0, 560)
    b.set_xlabel("전구 회전 속도 (deg/s, 외부 카메라 마커 추적)", fontsize=8.5)
    b.set_ylabel("AFC 추가 굽힘 (엔코더 단위)", fontsize=8.5)
    b.set_title("식 (2)-(3): 목표 10 deg/s, 최대 500", fontsize=9.2)
    b.legend(loc="upper right", fontsize=7.6, frameon=False)
    spines(b)
    save(fig, "own_fg_afc_rules")


def main():
    plot_success_ci()
    plot_time_power()
    plot_joint_tracking()
    plot_fig7b()
    plot_rules()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout/glyph problems:", PROBLEMS if PROBLEMS else 0)


if __name__ == "__main__":
    main()
