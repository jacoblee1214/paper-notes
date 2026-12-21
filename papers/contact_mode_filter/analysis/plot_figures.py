"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_table_relations.png : 표 6-9의 경험 상대분산 대 상대 가중분산(기울기 1/64)과 표 6/7의 가림별 ESS/N
own_one_step.png        : T1. 한 단계 방어 혼합: ESS∞ 대 λ와 정리 1의 하한 λ/ρ, 가지 소실 빈도와 (1 - 0.3λ)^64
own_pf_lambda.png       : T2. 1차원 블록 입자 필터: λ에 따른 가지 소실·충돌 재현율·NLL 붕괴 비율·ESS/N
own_segmentation.png    : 표 2·11. VHyDRO - 가장 강한 기준선 차이와 95% 구간(표의 SEM)
own_sparse_stages.png   : T3. 단계별 지지 F1과 정리 3 점수 ||Â^T ζ||_∞/n
실행: python3 analysis/plot_figures.py  (numpy, matplotlib; 한글 폰트 Linux Noto CJK -> macOS Apple SD Gothic Neo, 빼기는 ASCII)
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

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = [korean_font(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN, PURP = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#2f8a4c", "#7a4fa0"
GLYPH_WARN = []
BAD_LAYOUT = []


class _GlyphLog(logging.Handler):
    def emit(self, record):
        if "glyph" in record.getMessage().lower():
            GLYPH_WARN.append(record.getMessage())


logging.getLogger("matplotlib").addHandler(_GlyphLog())


def load(name):
    return json.loads((ANA / name).read_text(encoding="utf-8"))


def ascii_log(ax, which, exps):
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    def lab(k):
        return {-3: "0.001", -2: "0.01", -1: "0.1", 0: "1", 1: "10", 2: "100", 3: "1000"}.get(k, f"1e{k}")
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_locator(FixedLocator([10.0 ** k for k in exps]))
    axis.set_major_formatter(FixedFormatter([lab(k) for k in exps]))
    axis.set_minor_formatter(NullFormatter())


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        fig.canvas.draw()
    for w in wlist:
        if "Glyph" in str(w.message) or "missing" in str(w.message):
            GLYPH_WARN.append(f"{name}: {w.message}")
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
        BAD_LAYOUT.append(name)
    bad = [t for t, _ in boxes if "\u2212" in t]
    if bad:
        BAD_LAYOUT.append(f"{name}: U+2212 {bad[:2]}")


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_table_relations():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rc", ANA / "recompute.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=170, gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    rel, emp = [], []
    for T in (rc.T6, rc.T7):
        for row in T.values():
            rel.append(row["RelWVar"]["mean"]); emp.append(row["EmpRelVar"]["mean"])
    for TT in (rc.T8, rc.T9):
        for row in TT.values():
            rel.append(row["RelWVar"]); emp.append(row["EmpRelVar"])
    ax.plot(rel, emp, "o", ms=3.5, color=ACC, alpha=0.8, label=f"표 6-9의 {len(rel)}행")
    xx = np.linspace(10, 60, 10)
    ax.plot(xx, xx / 64, color=WARM, lw=1.1, ls="--", label="Emp = RelW / 64")
    ax.set_xlabel("상대 가중분산 (Rel. w-var)", fontsize=9)
    ax.set_ylabel("경험 상대분산 (Emp. rel-var)", fontsize=9)
    ax.set_title("두 열은 모든 행에서 1/64 배 관계", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    clean(ax)
    ax = axes[1]
    occs = [0.0, 0.25, 0.5, 0.75, 0.9]
    styles = {"full": ("adaptive (표 6 'full')", ACC, "o"), "high": ("conservative (high λ)", GREEN, "s"),
              "lam0": ("λ = 0 (no-support)", WARM, "^"), "smooth": ("smooth latent", GREY, "D")}
    for m, (lab, c, mk) in styles.items():
        ax.plot(occs, [rc.T6[(o, m)]["ESS/N"]["mean"] for o in occs], marker=mk, color=c, lw=1.2, ms=4, label=f"{lab}, Contact")
        ax.plot(occs, [rc.T7[(o, m)]["ESS/N"]["mean"] for o in occs], marker=mk, color=c, lw=0.9, ms=3.5, ls=":", mfc="white")
    ax.set_xlabel("가림 비율 (실선 Contact-style, 점선 Sawyer/Bridge)", fontsize=9)
    ax.set_ylabel("ESS/N (표 6, 7)", fontsize=9)
    ax.set_title("기본 방법(adaptive)은 0-50% 가림에서 네 방법 중 가장 낮다", fontsize=9.5)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_ylim(0, 0.2)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_table_relations")
    fig.savefig(FIG / "own_table_relations.png")
    plt.close(fig)


def plot_one_step():
    d = load("toy_defensive_is_results.json")
    cs = [c for c in d["cases"] if c["y"] == 1.4]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=170)
    ax = axes[0]
    for q, lab, col in (("miss", "Q가 접촉 가지를 지움", WARM), ("good", "Q가 관측에 맞지만 좁음", ACC)):
        rows = [c for c in cs if c["Q"] == q and c["lambda"] > 0]
        lam = [c["lambda"] for c in rows]
        ax.plot(lam, [c["ess_inf"] for c in rows], "o-", color=col, ms=4, lw=1.2, label=f"{lab}: ESS∞ = 1/(1+χ²)")
    rows = [c for c in cs if c["Q"] == "miss" and c["lambda"] > 0]
    ax.plot([c["lambda"] for c in rows], [c["ess_lower"] for c in rows], color=INK, lw=0.9, ls="--", label="정리 1 하한 λ/ρ (ρ = 4.77)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ascii_log(ax, "x", [-3, -2, -1, 0])
    ascii_log(ax, "y", [-3, -2, -1, 0])
    ax.set_xlabel("혼합 비율 λ", fontsize=9)
    ax.set_ylabel("점근 ESS/N", fontsize=9)
    ax.set_title("가지를 지운 Q에서는 하한이 그대로 등식", fontsize=9.5)
    ax.legend(fontsize=7.2, loc="lower right", frameon=False)
    clean(ax)
    ax = axes[1]
    rows = [c for c in cs if c["Q"] == "trunc" and c["lambda"] > 0]
    lam = np.array([c["lambda"] for c in rows])
    ax.plot(lam, [c["mc"]["branch_lost_frac"] for c in rows], "o", color=WARM, ms=5, label="Monte Carlo (20,000번, N = 64)")
    ll = np.logspace(-3, 0, 100)
    ax.plot(ll, (1 - 0.3 * ll) ** 64, color=INK, lw=1.0, label="(1 - 0.3 λ)^64")
    ax.plot(lam, [c["mc"]["median_Zhat_over_Z"] for c in rows], "s--", color=ACC, ms=3.5, lw=0.9, label="Z^/Z 중앙값")
    ax.set_xscale("log")
    ascii_log(ax, "x", [-3, -2, -1, 0])
    ax.set_xlabel("혼합 비율 λ", fontsize=9)
    ax.set_ylabel("비율", fontsize=9)
    ax.set_title("가지 소실(접촉 가지 가중치 < 1%) 빈도", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="center left", frameon=False)
    ax.set_ylim(-0.03, 1.08)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_one_step")
    fig.savefig(FIG / "own_one_step.png")
    plt.close(fig)


def plot_pf_lambda():
    d = load("toy_hybrid_pf_results.json")
    lams = [0.0, 0.01, 0.05, 0.1, 0.3, 1.0]
    xs = np.arange(len(lams) + 1)
    labels = ["0", "0.01", "0.05", "0.1", "0.3", "1", "적응"]
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.6), dpi=170)
    keys = [("branch_lost_at_impact", "충돌 걸음의 가지 소실 비율"), ("impact_recall", "충돌 모드 재현율"),
            ("collapse_frac", "NLL 붕괴 걸음 비율 (기준 + 5 초과)"), ("ess_mean", "평균 ESS/N")]
    cols = {0.0: GREEN, 0.5: ACC, 0.9: WARM}
    for ax, (k, ttl) in zip(axes, keys):
        for occ, c in cols.items():
            cells = {str(cl["lambda"]): cl for cl in d["cells"] if cl["occ"] == occ}
            vals = [cells[str(l)][k]["mean"] for l in lams] + [cells["adaptive"][k]["mean"]]
            sems = [cells[str(l)][k]["sem"] for l in lams] + [cells["adaptive"][k]["sem"]]
            ax.errorbar(xs, vals, yerr=sems, fmt="o-", color=c, ms=3.5, lw=1.1, capsize=2, label=f"가림 {occ}")
        ax.set_xticks(xs, labels, fontsize=7.5)
        ax.set_xlabel("λ", fontsize=9)
        ax.set_title(ttl, fontsize=8.8)
        ax.set_ylim(-0.04, 1.05)
        clean(ax)
    axes[0].legend(fontsize=7.5, loc="upper right", frameon=False)
    fig.tight_layout()
    check_layout(fig, "own_pf_lambda")
    fig.savefig(FIG / "own_pf_lambda.png")
    plt.close(fig)


def plot_segmentation():
    r = load("recompute_results.json")["V11_joint_profile"]["aggregate"]
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=170)
    names = {"ModeF1": "Mode F1", "ARI": "ARI", "CPF1": "변화점 F1", "Purity": "구간 순도"}
    for j, (tab, lab, c) in enumerate((("T2", "ManiSkill (표 2)", ACC), ("T11", "Sawyer/Bridge (표 11)", WARM))):
        rows = [x for x in r if x["table"] == tab]
        xs = np.arange(4) + (j - 0.5) * 0.3
        diffs = [x["diff"] for x in rows]
        ses = [abs(x["diff"] / x["z"]) if x["z"] else 0 for x in rows]
        ax.errorbar(xs, diffs, yerr=1.96 * np.array(ses), fmt="o", color=c, ms=5, capsize=3, lw=1.2, label=lab)
        for x0, row in zip(xs, rows):
            ax.text(x0 + 0.04, row["diff"] + 0.02, row["best_baseline"].replace("no_support", "no-sup"), fontsize=6.8, color=c)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(4), [names[x["metric"]] for x in r[:4]], fontsize=8.5)
    ax.set_ylabel("VHyDRO - 가장 강한 기준선", fontsize=9)
    ax.set_title("ARI·변화점 F1은 뚜렷하고, Mode F1(ManiSkill)·순도는 구간이 0을 덮는다", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.set_ylim(-0.12, 0.5)
    clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_segmentation")
    fig.savefig(FIG / "own_segmentation.png")
    plt.close(fig)


def plot_sparse_stages():
    s = load("toy_sparse_law_results.json")["summary"]
    st = [("S0", "참 상태"), ("S1", "필터 상태\n참 모드"), ("S2", "필터 상태\n필터 모드"), ("S3", "λ = 0 필터"), ("S5", "최소제곱")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=170)
    xs = np.arange(len(st))
    for j, (m, lab, c) in enumerate(((0, "자유 모드", ACC), (2, "미끄럼 모드", WARM))):
        f1 = [s[f"{k}_mode{m}"]["support_f1"]["mean"] for k, _ in st]
        sd = [s[f"{k}_mode{m}"]["support_f1"]["sd"] for k, _ in st]
        axes[0].bar(xs + (j - 0.5) * 0.36, f1, width=0.36, yerr=sd, capsize=2, color=c, label=lab)
        sc = [s[f"{k}_mode{m}"]["score"]["mean"] if s[f"{k}_mode{m}"]["score"] else np.nan for k, _ in st[:4]]
        axes[1].bar(np.arange(4) + (j - 0.5) * 0.36, sc, width=0.36, color=c, label=lab)
    nm = s["S4_nomode"]["support_f1_vs_slip"]["mean"]
    axes[0].axhline(nm, color=GREY, lw=0.9, ls="--")
    axes[0].text(2.6, nm + 0.03, f"모드 없이 합침(미끄럼 기준) {nm:.2f}", fontsize=7.5, color=GREY)
    axes[0].set_xticks(xs, [b for _, b in st], fontsize=7.8)
    axes[0].set_ylabel("지지 F1 (20 시드 평균 ± SD)", fontsize=9)
    axes[0].set_title("가지를 잃은 필터의 궤적이 오히려 높은 F1", fontsize=9.5)
    axes[0].set_ylim(0, 1.25)
    axes[0].legend(fontsize=7.5, loc="upper left", frameon=False)
    axes[1].set_xticks(np.arange(4), [b for _, b in st[:4]], fontsize=7.8)
    axes[1].set_ylabel("||A^T ζ||_inf / n (정리 3 점수)", fontsize=9)
    axes[1].set_title("필터·미분 오차가 점수를 키운다", fontsize=9.5)
    axes[1].legend(fontsize=7.5, loc="upper left", frameon=False)
    for ax in axes:
        clean(ax)
    fig.tight_layout()
    check_layout(fig, "own_sparse_stages")
    fig.savefig(FIG / "own_sparse_stages.png")
    plt.close(fig)


def main():
    plot_table_relations()
    plot_one_step()
    plot_pf_lambda()
    plot_segmentation()
    plot_sparse_stages()
    print("glyph warnings:", len(GLYPH_WARN), GLYPH_WARN[:5])
    print("layout problems:", BAD_LAYOUT)
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
