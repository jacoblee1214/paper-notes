"""직접 그린 그래프 일곱 장을 report/figures/에 저장한다 (논문 그림을 쓰지 않고 논문 수치·재계산·toy 결과를 다시 그림).

own_sr_grid.png      : 합의 SR(표 1·10, 24칸)과 가장 가까운 k/160, k/80의 차이 (V1)
own_sr_ci.png        : DiT-S·DiT-L 합의 SR과 Wilson 95% 구간(n=160), 과제 군집 설계효과를 넣은 구간 (V5, V7)
own_raters_ditl.png  : 표 11로 다시 센 DiT-L 평가자별 성공률과 합의 SR (V4)
own_axis_ranks.png   : 시각 축과 정책 축의 평균 순위, DiT-S 9개 대 DiT-L 8개 (V8)
own_scale_winner.png : 크기별로 각 지표의 최고가 의미 계열인지 재구성 계열인지 (V9)
own_multiview.png    : 단일 시점 대 다중 시점의 CEM 오차와 FVD (표 15, V12)
own_toy.png          : toy의 PSNR(예측) 대 행동 복원 오차, 질감 세기별 (T1)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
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


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, GREEN, PURP = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3f8f4f", "#7a4fa0"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_latent_choice_results.json").read_text(encoding="utf-8"))
RECF = {"VAE", "VA-VAE", "Cosmos"}
LAYOUT = {}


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
    LAYOUT[name] = dict(texts=len(boxes), out=len(out), overlap=len(over))
    return not out and not over


def finish(fig, name, tight=True):
    for ax in fig.axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    if tight:
        fig.tight_layout()
    check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def short(m):
    return (m.replace("V-JEPA 2.1", "VJ2.1").replace("Web-DINO", "WDINO").replace("SigLIP 2", "SigLIP2")
            .replace("-96", "/96").replace("-16", "/16").replace("-64", "/64").replace("-256", "/256"))


def plot_sr_grid():
    rows = REC["V1_consensus_grid"]["rows"]
    v = np.array([r["cons"] for r in rows])
    r160 = v - np.round(v * 160) / 160
    r80 = v - np.round(v * 80) / 80
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=170)
    ax.axhspan(-0.0006, 0.0006, color=GREY, alpha=0.25, lw=0)
    ax.scatter(v, 1000 * r80, marker="x", color=WARM, s=26, label="k/80과의 차 (20 x 8 = 80으로 읽을 때)")
    ax.scatter(v, 1000 * r160, marker="o", color=ACC, s=18, label="k/160과의 차 (20 x 8 = 160)")
    ax.set_xlabel("표 1·10의 합의 성공률 (24칸, DiT-S·B·L)", fontsize=9)
    ax.set_ylabel("가장 가까운 격자값과의 차 (x 1/1000)", fontsize=9)
    ax.set_ylim(-7.5, 9.5)
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")
    ax.text(0.405, -6.6, "회색 띠: 소수 셋째 자리 반올림 폭", fontsize=7.5, color=GREY, ha="right")
    finish(fig, "own_sr_grid")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def plot_sr_ci():
    deff = REC["V7_fisher"]["design_effect_adjusted"]["design_effect_median_from_table11"]
    v1 = {(r["size"], r["model"]): r for r in REC["V1_consensus_grid"]["rows"]}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=170, gridspec_kw=dict(width_ratios=[12, 8]))
    for ax, size in zip(axes, ["S", "L"]):
        ms = [m for (s, m) in v1 if s == size]
        ks = [v1[(size, m)]["k160"] for m in ms]
        x = np.arange(len(ms))
        for i, (m, k) in enumerate(zip(ms, ks)):
            p = k / 160
            lo, hi = wilson(k, 160)
            neff = 160 / deff
            lo2, hi2 = wilson(p * neff, neff)
            c = WARM if m in RECF else ACC
            ax.plot([i, i], [lo2, hi2], color=c, lw=6, alpha=0.22, solid_capstyle="butt")
            ax.plot([i, i], [lo, hi], color=c, lw=1.6)
            ax.plot(i, p, "o", color=c, ms=4.5)
        ax.set_xticks(x, [short(m) for m in ms], rotation=60, ha="right", fontsize=7.5)
        ax.set_title(f"DiT-{size}: 합의 SR (n = 160)", fontsize=9.5)
        ax.set_ylim(0.0, 0.62)
    axes[0].set_ylabel("합의 성공률", fontsize=9)
    axes[0].plot([], [], color=INK, lw=1.6, label="Wilson 95% (시행 독립)")
    axes[0].plot([], [], color=INK, lw=6, alpha=0.22, label=f"설계효과 {deff:.1f} 반영 (n_eff = {160 / deff:.0f})")
    axes[0].plot([], [], "o", color=WARM, label="재구성 계열")
    axes[0].plot([], [], "o", color=ACC, label="의미 계열")
    axes[0].legend(fontsize=7.2, frameon=False, loc="upper left", ncol=2)
    finish(fig, "own_sr_ci")


def plot_raters():
    v = REC["V4_table11"]["per_rater_SR"]
    ms = list(v)
    q = [float(v[m]["qwen"].split("=")[1]) for m in ms]
    it = [float(v[m]["internvl"].split("=")[1]) for m in ms]
    cons = [v[m]["consensus_table10"] for m in ms]
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=170)
    x = np.arange(len(ms))
    w = 0.26
    ax.bar(x - w, q, w, color=ACC, label="Qwen 3.6 (표 11 합)")
    ax.bar(x, it, w, color=GREEN, label="InternVL 3.5 (표 11 합)")
    ax.bar(x + w, cons, w, color=GREY, label="합의 SR (표 10)")
    for xi, a, b, c in zip(x, q, it, cons):
        ax.text(xi - w, a + 0.01, f"{a:.2f}", ha="center", fontsize=6.8)
        ax.text(xi, b + 0.01, f"{b:.2f}", ha="center", fontsize=6.8)
        ax.text(xi + w, c + 0.01, f"{c:.2f}", ha="center", fontsize=6.8)
    ax.set_xticks(x, [short(m) for m in ms], fontsize=8.5)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("성공률 (DiT-L, 20과제 x 8회)", fontsize=9)
    rho = REC["V4_table11"]["rater_model_order"]["spearman"]
    ax.set_title(f"두 평가자의 모델 순위 Spearman = {rho:.2f} (모델 5개)", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=3)
    finish(fig, "own_raters_ditl")


def plot_axis_ranks():
    sets = [("DiT-S 9개 (시각·정책)", "DiT-S"), ("DiT-L 8개 (시각·정책)", "DiT-L")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=170)
    for ax, (key, lab) in zip(axes, sets):
        d = REC["V8_axis_ranks"][key]
        vis, pol = d["mean_rank"]["vis"], d["mean_rank"]["pol"]
        n = len(vis)
        for m in vis:
            c = WARM if m in RECF else ACC
            ax.plot(vis[m], pol[m], "o", color=c, ms=6)
        # 이름표는 점 옆에 두되 서로 겹치지 않게 아래 위치표를 쓴다
        offs = {"DiT-S": {"VAE": (0.15, 0.25), "VA-VAE": (0.15, -0.45), "Cosmos": (-1.3, 0.25), "V-JEPA 2.1": (0.15, -0.35),
                          "V-JEPA 2.1-96": (0.15, 0.2), "Web-DINO": (0.15, 0.2), "Web-DINO-96": (0.2, -0.05),
                          "SigLIP 2": (0.15, 0.2), "SigLIP 2-96": (-1.45, -0.15)},
                "DiT-L": {"VAE": (0.15, -0.3), "Cosmos": (-1.25, 0.15), "V-JEPA 2.1": (0.15, 0.15),
                          "V-JEPA 2.1-96": (0.15, 0.15), "Web-DINO": (0.15, -0.35), "Web-DINO-96": (-1.75, 0.15),
                          "SigLIP 2": (-1.35, 0.1), "SigLIP 2-96": (0.15, -0.3)}}[lab]
        for m in vis:
            dx, dy = offs.get(m, (0.15, 0.15))
            ax.text(vis[m] + dx, pol[m] + dy, short(m), fontsize=7.2)
        c = d["axis_corr"]["vis-pol"]
        ax.set_title(f"{lab}: Spearman {c['spearman']:.2f} (p = {c['p']:.3f})", fontsize=9.5)
        ax.set_xlim(0.5, n + 0.8)
        ax.set_ylim(0.5, n + 0.5)
        ax.set_xlabel("시각 축 평균 순위 (SSIM, LPIPS, FID, FVD, PSNR)", fontsize=8.5)
    axes[0].set_ylabel("정책 축 평균 순위 (합의·ID·OOD SR, CEM)", fontsize=8.5)
    finish(fig, "own_axis_ranks")


def plot_scale_winner():
    v = REC["V9_scale"]
    sizes = ["DiT-S", "DiT-B", "DiT-L"]
    order = ["cons", "id", "oodd", "oodi", "iq", "instr", "borda", "cem1", "cem4", "pck", "idm_wm1", "idm_wm4", "cls_wm",
             "ssim", "lpips", "psnr", "fid", "fvd"]
    names = {"cons": "합의 SR", "id": "ID SR", "oodd": "OOD 방해물", "oodi": "OOD 지시문", "iq": "상호작용 품질",
             "instr": "지시 따르기", "borda": "Borda", "cem1": "CEM k=1", "cem4": "CEM k=4", "pck": "PCK (표 10)",
             "idm_wm1": "IDM r (WM, k=1)", "idm_wm4": "IDM r (WM, k=4)", "cls_wm": "성공 분류 (WM)", "ssim": "SSIM",
             "lpips": "LPIPS", "psnr": "PSNR", "fid": "FID", "fvd": "FVD"}
    fig, ax = plt.subplots(figsize=(6.4, 6.2), dpi=170)
    for j, s in enumerate(sizes):
        rows = v[s]["rows"]
        for i, mcol in enumerate(order):
            r = rows.get(mcol)
            if r is None:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#f2f1ec"))
                ax.text(j + 0.5, i + 0.5, "없음", ha="center", va="center", fontsize=7, color=GREY)
                continue
            col = {"sem": ACC, "rec": WARM, "tie": GREY}[r["winner"]]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=col, alpha=0.75))
            ax.text(j + 0.5, i + 0.5, short(r["top_model"]), ha="center", va="center", fontsize=6.8, color="white")
    ax.set_xlim(0, 3)
    ax.set_ylim(len(order), 0)
    ax.set_xticks([0.5, 1.5, 2.5], [f"{s} ({v['encoders_per_size'][s[-1]]}개)" for s in sizes], fontsize=8.5)
    ax.set_yticks(np.arange(len(order)) + 0.5, [names[c] for c in order], fontsize=7.8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("지표별 최고 모델 (파랑 = 의미 계열, 주황 = 재구성 계열)", fontsize=9)
    fig.tight_layout()
    check_layout(fig, "own_scale_winner")
    fig.savefig(FIG / "own_scale_winner.png")
    plt.close(fig)


def plot_multiview():
    rows = REC["V12_multiview"]["rows"]
    ms = list(rows)
    fvd = {"VAE": (6.8, 12.9), "Cosmos": (8.2, 13.8), "V-JEPA 2.1": (5.5, 6.2), "Web-DINO": (6.7, 7.3)}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=170)
    x = np.arange(len(ms))
    w = 0.36
    for ax, (key, lab) in zip(axes, [("cem", "CEM 행동 오차 (k=1, 낮을수록 좋음)"), ("fvd", "FVD (낮을수록 좋음)")]):
        a = [rows[m]["cem_single"] if key == "cem" else fvd[m][0] for m in ms]
        b = [rows[m]["cem_multi"] if key == "cem" else fvd[m][1] for m in ms]
        ax.bar(x - w / 2, a, w, color=GREY, label="단일 시점 (DiT-S)")
        ax.bar(x + w / 2, b, w, color=[WARM if m in RECF else ACC for m in ms], label="다중 시점 미세조정")
        for xi, u, t in zip(x, a, b):
            fmt = "{:.3f}" if key == "cem" else "{:.1f}"
            ax.text(xi - w / 2, u * 1.02, fmt.format(u), ha="center", fontsize=6.8)
            ax.text(xi + w / 2, t * 1.02, fmt.format(t), ha="center", fontsize=6.8)
        ax.set_xticks(x, [short(m) for m in ms], fontsize=8.5)
        ax.set_title(lab, fontsize=9)
        ax.set_ylim(0, max(a + b) * 1.25)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper right")
    finish(fig, "own_multiview")


def plot_toy():
    summ = TOY["summary"]
    taus = TOY["meta"]["taus"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=170, sharey=True)
    styles = {"REC-8": (WARM, "o"), "SEM-8": (ACC, "s"), "REC-32": (PURP, "^")}
    for ax, h in zip(axes, TOY["meta"]["hidden"]):
        for enc, (c, mk) in styles.items():
            xs, ys = [], []
            for tau in taus:
                s = [r for r in summ if r["tau"] == tau and r["hidden"] == h][0]["agg"][enc]
                xs.append(s["psnr_wm"]["mean"])
                ys.append(s["act_err_interior"]["mean"])
            ax.plot(xs, ys, color=c, marker=mk, lw=1.2, ms=5, label=enc)
            for x_, y_, tau in zip(xs, ys, taus):
                if enc == "REC-8" and tau in (taus[0], taus[-1]):
                    dy = 0.72 if tau == taus[0] else 1.25
                    ax.text(x_ + 0.15, y_ * dy, f"tau {tau:g}", fontsize=6.8, color=c)
        ax.set_yscale("log")
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0, 2.0]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(0.04, 3.0)
        ax.set_xlim(19, 31.5)
        ax.set_xlabel("예측 프레임 PSNR (dB, 높을수록 좋음)", fontsize=8.8)
        ax.set_title(f"순방향 MLP 은닉 {h}, 시드 3 평균", fontsize=9.2)
    axes[0].set_ylabel("행동 복원 오차 (격자 탐색, 낮을수록 좋음)", fontsize=8.8)
    axes[1].legend(fontsize=7.5, frameon=False, loc="center right")
    finish(fig, "own_toy")


def main():
    plot_sr_grid()
    plot_sr_ci()
    plot_raters()
    plot_axis_ranks()
    plot_scale_winner()
    plot_multiview()
    plot_toy()
    (ANA / "plot_layout_results.json").write_text(json.dumps(LAYOUT, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = {k: v for k, v in LAYOUT.items() if v["out"] or v["overlap"]}
    print("layout problems:", bad if bad else 0)


if __name__ == "__main__":
    main()
