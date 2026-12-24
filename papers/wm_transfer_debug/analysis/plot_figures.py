"""우리가 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림과 별개, 논문 수치와 우리 계산을 다시 그림).

own_rollout_counts.png : RECURSIVE-ϕ 롤아웃 수(표 1·2)와 본문 원인 위치로 다시 센 값, 비용식 2^K·R과 4^K·R
own_budget_ratios.png  : 표 1·2의 '처음 회복한 예산'(로그 축)과 RECURSIVE-ϕ 대비 배수
own_toy_cost.png       : CPU toy의 롤아웃 수(길이 T 따라, 비영 시점 수 K 따라)와 기준선 비용
own_toy_semantics.png  : CPU toy의 상호작용 사례에서 정확 Shapley와 RECURSIVE-ϕ 값
own_repair_counts.png  : 표 5 Pong 14개 롤아웃의 수리 횟수 분포(두 순위)와 부호 검정 p
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
그래프 글자에는 U+2212 대신 ASCII '-'를 쓴다(Apple SD Gothic Neo에 글리프가 없음).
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
TOY = json.loads((ANA / "toy_recursive_phi_results.json").read_text(encoding="utf-8"))


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3a8a4a"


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
    bad = [s for s, _ in boxes if "\u2212" in s]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}, U+2212 {len(bad)}", out[:3], over[:3])
    return len(out) + len(over) + len(bad)


def save(fig, name):
    n = check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)
    return n


def plot_rollout_counts():
    v4 = REC["V4_recursive_counts"]["floor_linspace"]
    keys = ["pong_L100", "pong_L500", "pong_L1000", "pong_L3000", "coinA_N100", "coinA_N300", "coinA_N500", "coinA_N1000"]
    labels = ["Pong\nL=100", "Pong\nL=500", "Pong\nL=1000", "Pong\nL=3000", "Coin A\nN=100", "Coin A\nN=300", "Coin A\nN=500", "Coin A\nN=1000"]
    rep = [v4[k]["reported"] for k in keys]
    ours = [v4[k]["count"] for k in keys]
    ours[3] = v4["pong_L3000_T_variants"]["1858"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    x = np.arange(len(keys))
    ax.bar(x - 0.2, rep, 0.38, color=ACC, label="논문 표 1·2")
    ax.bar(x + 0.2, ours, 0.38, color=GREY, label="원인 위치로 다시 셈")
    for xi, (a, b) in enumerate(zip(rep, ours)):
        if a != b:
            ax.annotate(f"{b} (T=1858)\n156 (T=1857)", (xi + 0.2, b), xytext=(xi - 1.6, b + 40), fontsize=8, color=WARM,
                        arrowprops=dict(arrowstyle="-", color=WARM, lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 240)
    ax.set_ylabel("반사실 롤아웃 수")
    ax.set_title("RECURSIVE-phi 롤아웃 수: 보고 값과 재계산 (B=2, M=100)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax = axes[1]
    rows = REC["V6_cost_formula"]["rows"]
    names = ["Pong 100", "Pong 500", "Pong 1000", "Pong 3000", "Coin A 1000"]
    x = np.arange(len(rows))
    ax.plot(x, [r["reported"] for r in rows], "o", color=ACC, label="보고 값")
    ax.plot(x, [r["2^K*R"] for r in rows], "s--", color=WARM, label="2^K x 라운드 (Remark E.8)")
    ax.plot(x, [r["2^(2K)*R"] for r in rows], "^:", color=INK, label="4^K x 라운드 (B=2 상한)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=20)
    ax.set_ylim(0, 200)
    ax.set_ylabel("롤아웃 수")
    ax.set_title("비용식과 보고 값 (비영 시점 K=1-2)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    return save(fig, "own_rollout_counts")


def plot_budget_ratios():
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9), sharey=True)
    data = [
        ("Pong (표 1)", [100, 300, 500, 1000, 3000],
         {"RECURSIVE": [28, 34, 132, 148, 156], "FLAT": [750, 4200, None, None, None], "LIME": [None, 120, 1089, 1214, None]}),
        ("CoinRun A (표 2)", [100, 300, 500, 1000],
         {"RECURSIVE": [28, 34, 132, 136], "FLAT": [620, 3800, None, None], "SHAP": [800, 3950, None, None]}),
        ("CoinRun B (표 2)", [100, 300, 500, 1000],
         {"RECURSIVE": [40, 60, 276, 76], "FLAT": [810, 1711, 3125, None], "SHAP": [1080, 1620, None, None], "LIME": [467, None, 367, None]}),
    ]
    col = {"RECURSIVE": ACC, "FLAT": WARM, "SHAP": GREEN, "LIME": GREY}
    for ax, (title, Ls, d) in zip(axes, data):
        for meth, vals in d.items():
            xs = [L for L, v in zip(Ls, vals) if v is not None]
            ys = [v for v in vals if v is not None]
            ax.plot(xs, ys, "o-", color=col[meth], label=meth, ms=4)
        ax.axhline(5000, color=GREY, lw=0.8, ls=":")
        ax.text(Ls[0], 5600, "예산 상한 5000", fontsize=8, color=GREY)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(15, 12000)
        ax.set_xticks(Ls)
        ax.set_xticklabels([str(L) for L in Ls], fontsize=8)
        ax.minorticks_off()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("궤적 길이 L")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].set_ylabel("처음 회복한 예산 (롤아웃)")
    fig.suptitle("표 1·2의 롤아웃 칸: 점이 없는 곳은 '-' (10시드 중 3개 미만 회복)", fontsize=10)
    fig.tight_layout()
    return save(fig, "own_budget_ratios")


def plot_toy_cost():
    e1 = TOY["E1"]
    Ts = [int(k.split("=")[1]) for k in e1]
    rec = [e1[f"T={T}"]["summary"]["recursive_rollouts_mean"] for T in Ts]
    lo = [e1[f"T={T}"]["summary"]["recursive_rollouts_range"][0] for T in Ts]
    hi = [e1[f"T={T}"]["summary"]["recursive_rollouts_range"][1] for T in Ts]
    flat90 = []
    for T in Ts:
        fb = e1[f"T={T}"]["summary"]["flat_recovered_by_budget"]
        ok = [int(b) for b, v in fb.items() if v >= 0.9]
        flat90.append(min(ok) if ok else np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax = axes[0]
    ax.fill_between(Ts, lo, hi, color=ACC, alpha=0.15)
    ax.plot(Ts, rec, "o-", color=ACC, label="RECURSIVE (평균, 범위)")
    ax.plot(Ts, Ts, "s--", color=INK, label="모든 시점 하나씩 고치기 (T)")
    ax.plot(Ts, [1024] * len(Ts), ":", color=GREEN, label="블랙아웃 시점만 정확 Shapley (2^10)")
    ax.plot(Ts, [10] * len(Ts), "-.", color=GREY, label="블랙아웃 시점만 하나씩 고치기 (10)")
    ax.plot(Ts, flat90, "^-", color=WARM, label="FLAT 우리 구현: 90% 회복 예산")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(5, 30000)
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(T) for T in Ts])
    ax.minorticks_off()
    ax.set_xlabel("궤적 길이 T")
    ax.set_ylabel("반사실 롤아웃 수")
    ax.set_title("E1: 블랙아웃 10개, 궤적 10개씩", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax = axes[1]
    e3 = TOY["E3"]
    Ks = [1, 2, 3, 4, 5]
    for M, c, mk in ((100, WARM, "o-"), (2000, ACC, "s-")):
        ys = [e3[f"M={M},K={K}"]["rollouts_mean"] for K in Ks]
        ax.plot(Ks, ys, mk, color=c, label=f"RECURSIVE, M={M}")
        for K, y in zip(Ks, ys):
            if e3[f"M={M},K={K}"]["support_exact_frac"] < 1:
                ax.annotate("지지 집합 틀림", (K, y), xytext=(K - 1.3, y * 2.6), fontsize=8, color=c,
                            arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
                break
    ax.plot(Ks, [e3[f"M=100,K={K}"]["bound_4^K_x_rounds"] for K in Ks], "^:", color=INK, label="4^K x 11 라운드")
    ax.plot(Ks, [2 ** K * 11 for K in Ks], "v--", color=GREY, label="2^K x 11 라운드")
    ax.set_yscale("log")
    ax.set_ylim(10, 60000)
    ax.set_xticks(Ks)
    ax.set_xlabel("비영 시점 수 K (T=2048)")
    ax.set_title("E3: K가 늘 때 (가산 게임, 시행 5번씩)", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    return save(fig, "own_toy_cost")


def plot_toy_semantics():
    e2 = TOY["E2"]
    cases = [
        ("AND\n(여유 1, 둘 다 있어야 놓침)", e2["AND_slack1_two_blackouts"]["merge"], ["앞", "뒤"]),
        ("OR\n(여유 0, 하나만 있어도 놓침)", e2["OR_slack0_two_blackouts"]["merge"], ["앞", "뒤"]),
        ("같은 오류 둘\n(점수가 상태에 없음)", e2["ORDER_two_identical_errors"]["merge"], ["앞", "뒤"]),
        ("같은 오류 둘\n(점수가 상태에 있음)", e2["ORDER_two_identical_errors"]["score"], ["앞", "뒤"]),
        ("부호 상쇄\n(보너스+2, 놓침 A, 놓침 C)", e2["CANCEL_same_block"]["merge"], ["보너스", "A", "C"]),
    ]
    fig, axes = plt.subplots(1, len(cases), figsize=(12.4, 4.1), sharey=True)
    for ax, (title, d, names) in zip(axes, cases):
        x = np.arange(len(names))
        ax.bar(x - 0.2, d["exact_phi"], 0.38, color=GREY, label="정확 Shapley")
        ax.bar(x + 0.2, d["recursive_phi_on_players"], 0.38, color=ACC, label="RECURSIVE")
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(-4.2, 3.0)
        ax.text(0.5, 0.04, f"갭 {d['gap']:+.0f}", transform=ax.transAxes, ha="center", fontsize=8, color=INK)
    axes[0].set_ylabel("phi (점수)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("CPU toy: 반사실 Shapley가 주는 몫 (f = Y - Y^z, 음수는 실제가 더 나쁨)", fontsize=10)
    fig.tight_layout()
    return save(fig, "own_toy_semantics")


def plot_repair_counts():
    from recompute import PONG_DIR, PONG_MAG
    v7 = REC["V7_table5"]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    bins = np.arange(0.5, 16.5, 1)
    ax.hist([PONG_DIR, PONG_MAG], bins=bins, color=[ACC, WARM], label=["갭 방향 순위 (평균 2.71)", "크기 순위 (평균 5.36)"])
    ax.set_xlabel("수리에 필요한 주입 수 (DIAMOND Pong, 롤아웃 14개)")
    ax.set_ylabel("롤아웃 수")
    ax.set_xticks(range(1, 16))
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    st = v7["sign_tests"]
    txt = (f"부호 검정 (양측): 방향 대 프레임 오차 p = {st['pong_dir_vs_frame (9,3)']['p_two_sided']:.3f}, "
           f"대 잠재 오차 p = {st['pong_dir_vs_latent (12,1)']['p_two_sided']:.4f}\n"
           f"방향 대 크기 p = {st['pong_dir_vs_mag (8,1)']['p_two_sided']:.3f}, "
           f"Cube 크기 대 잠재 오차 p = {st['cube_mag_vs_latent (24,12)']['p_two_sided']:.3f}")
    ax.text(0.98, 0.62, txt, transform=ax.transAxes, ha="right", fontsize=7.5, color=INK)
    ax.set_title("표 5 수리 횟수 목록 (부록 C.5 본문의 14개 값)", fontsize=10)
    fig.tight_layout()
    return save(fig, "own_repair_counts")


def main():
    import sys
    sys.path.insert(0, str(ANA))
    bad = plot_rollout_counts() + plot_budget_ratios() + plot_toy_cost() + plot_toy_semantics() + plot_repair_counts()
    print("layout problems total:", bad)


if __name__ == "__main__":
    main()
