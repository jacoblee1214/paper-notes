"""직접 그린 그래프 다섯 장을 report/figures/에 저장한다 (논문 그림이 아니라 논문 수치와 toy 결과를 다시 그림).

own_mse_reduction.png  : 표 5의 과제별 잠재 예측 MSE 감소율(피드백 대 기본 월드 모델, 롤아웃 강화 대 기본)
own_success_ci.png     : 표 1의 과제별 성공률(기본 정책, 표준 유도, 제안법)과 Wilson 95% 구간 (시행 수 가정은 그림 안에 표시)
own_gain_table12.png   : 표 12의 이득 l별 MSE 감소율(LIBERO 네 과제)과 부록 M이 고른 이득
own_toy_gain.png       : CPU toy에서 잔차 종류별 보정 예측 MSE 비율과 유효 이득 alpha = dt*l
own_toy_closed_loop.png: CPU toy 폐루프의 스펙트럼 반경 (행동 이득 오차 g x alpha)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서)
그래프 글자에는 U+2212 대신 ASCII '-'를 쓴다.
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
INK, ACC, GREY, WARM, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#3c8d5a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
TOY = json.loads((ANA / "toy_feedback_observer_results.json").read_text(encoding="utf-8"))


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
        boxes.append((t.get_text().strip()[:30], t.get_window_extent(r)))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    return len(out) + len(over)


def finish(fig, name):
    fig.tight_layout()
    bad = check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    return bad


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def plot_mse_reduction():
    d = REC["table5_mse_reduction"]["per_task"]
    names = list(d.keys())
    fb = [d[k]["feedback_vs_base_pct"] for k in names]
    ro = [d[k]["rollout_vs_base_pct"] for k in names]
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=170)
    ax.barh(y, fb, color=ACC, height=0.55, label="피드백 WM 대 기본 WM")
    for yi, v in zip(y, ro):
        if v is not None:
            ax.plot([v], [yi], marker="D", color=WARM, ms=5, ls="none")
    ax.plot([], [], marker="D", color=WARM, ls="none", label="롤아웃 강화 WM 대 기본 WM")
    for yi, v in zip(y, fb):
        ax.text(v + 1.2, yi, f"{v:.1f}%", va="center", fontsize=8)
    m9 = REC["table5_mse_reduction"]["mean_all9_pct"]
    m7 = REC["table5_mse_reduction"]["mean_sim7_pct"]
    ax.axvline(m9, color=GREY, ls="--", lw=1)
    ax.axvline(m7, color=GREY, ls=":", lw=1)
    ax.text(m9 + 0.8, len(names) - 0.35, f"9과제 평균 {m9:.1f}%", fontsize=7.5, color=INK)
    ax.text(m7 - 0.8, len(names) - 0.35, f"시뮬 7과제 평균 {m7:.1f}%", fontsize=7.5, color=INK, ha="right")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [n.replace("LivingRoom", "LR") for n in names], fontsize=8.5)
    ax.set_xlim(-28, 90)
    ax.set_ylim(-0.7, len(names) + 0.1)
    ax.set_xlabel("한 청크 앞 잠재 예측 MSE 감소율 (%), 표 5 값으로 계산", fontsize=9)
    ax.set_title("최대 76.4%는 실로봇 Drawer-Open(20 에피소드)의 값", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return finish(fig, "own_mse_reduction")


def plot_success_ci():
    t = REC["table1_tests"]
    tasks = list(t["Base"]["per_task"].keys())
    fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=170)
    cols = [("Base", GREY, "기본 정책"), ("Std. Guid.", WARM, "표준 유도(피드백 없음)"), ("ours", ACC, "제안법")]
    for j, (key, color, lab) in enumerate(cols):
        xs, ps, lo, hi = [], [], [], []
        for i, task in enumerate(tasks):
            src = t["Base"]["per_task"][task] if key in ("Base", "ours") else t["Std. Guid."]["per_task"][task]
            k, n = map(int, src[key].split("/"))
            a, b = wilson(k, n)
            xs.append(i + (j - 1) * 0.24)
            ps.append(k / n)
            lo.append(k / n - a)
            hi.append(b - k / n)
        ax.errorbar(xs, ps, yerr=[lo, hi], fmt="o", color=color, ms=4, capsize=2, lw=1, label=lab)
    lab_tasks = [f"{x}\n(n={t['Base']['per_task'][x]['ours'].split('/')[1]})" for x in tasks]
    ax.set_xticks(range(len(tasks)), lab_tasks, fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("성공률 (Wilson 95% 구간)", fontsize=9)
    ax.set_title("Robomimic은 n=50(코드 기본값) 가정, LIBERO는 변형 수. 7과제 묶음 CMH p: 대 기본 %.4f, 대 표준 유도 %.3f"
                 % (t["Base"]["cmh_p"], t["Std. Guid."]["cmh_p"]), fontsize=8.2)
    ax.legend(fontsize=7.5, ncol=3, loc="upper left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return finish(fig, "own_success_ci")


def plot_gain_table12():
    g = [0.02, 0.1, 0.2, 0.3, 0.5, 1.0]
    vals = {"Kitchen-S3": [7.6, 13.5, 16.0, 17.6, 9.5, -20.0], "Kitchen-S6": [11.0, 23.0, 24.9, 24.3, 19.9, -9.4],
            "Kitchen-S8": [10.8, 21.3, 18.1, 20.5, 12.8, -12.5], "LR-S6": [10.7, 19.9, 22.3, 22.7, 18.8, -8.6]}
    used = REC["table12_gain"]["paper_appM_used"]
    t5 = REC["table12_gain"]["table5_reduction"]
    colors = [ACC, WARM, GREEN, "#7a4fa3"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=170)
    for (k, v), c in zip(vals.items(), colors):
        ax.plot(g, v, marker="o", color=c, lw=1.3, ms=4, label=k)
        ax.plot([used[k]], [t5[k]], marker="*", color=c, ms=11, ls="none")
    ax.plot([], [], marker="*", color=INK, ms=10, ls="none", label="부록 M이 고른 이득에서 표 5의 감소율")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(g, [str(x) for x in g], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("표 12의 이득 l (LIBERO dt = 0.75 s, 유효 이득 dt*l = 0.75 l)", fontsize=8.8)
    ax.set_ylabel("기본 WM 대비 MSE 감소율 (%)", fontsize=9)
    ax.set_title("표 12의 최적은 l = 0.1-0.3. 부록 M의 LIBERO 이득은 코드 설정의 dt*l 값과 같다", fontsize=8.8)
    ax.legend(fontsize=7.2, loc="lower left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return finish(fig, "own_gain_table12")


def plot_toy_gain():
    a1 = TOY["T1_T33_n_ep200_sig_w0.05"]
    alphas = [float(a) for a in TOY["alphas"] if float(a) > 0]
    lab = {"S1_const": "상수 편향", "S2_state_linear": "상태 선형", "S3_state_nonlinear": "상태 비선형(sin)",
           "S4_action_gain": "행동 의존(이득 1.5배)", "S5_drifting_bias": "느리게 바뀌는 편향"}
    colors = [ACC, GREEN, WARM, "#7a4fa3", GREY]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), dpi=170, sharey=True)
    for ax, sig in zip(axes, ["0.05", "0.15"]):
        for (k, name), c in zip(lab.items(), colors):
            row = a1[f"{k}|sig_n={sig if sig != '0.0' else '0.0'}"]
            ys = [row[str(a)] if row[str(a)] != "diverged" else np.nan for a in [x for x in TOY["alphas"] if x > 0]]
            ax.plot(alphas, ys, marker="o", ms=3, lw=1.2, color=c, label=name)
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.02, 0.1, 0.5, 1.0, 1.9], ["0.02", "0.1", "0.5", "1", "1.9"], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("유효 이득 alpha = dt*l", fontsize=8.8)
        ax.set_title(f"관측 잡음 sd {sig}, 에피소드 33 갱신", fontsize=8.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"], fontsize=8)
    axes[0].set_ylabel("보정 MSE / 개루프 MSE (1 아래가 개선)", fontsize=8.5)
    axes[1].legend(fontsize=7, loc="upper left", frameon=False)
    return finish(fig, "own_toy_gain")


def plot_toy_closed_loop():
    B = TOY["T3_closed_loop_k0.5"]
    gs = list(B.keys())
    als = list(B[gs[0]].keys())
    M = np.array([[B[g][a]["rho"] for a in als] for g in gs])
    fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=170)
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.4, vmax=1.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(M[i, j] - 1.0) > 0.4 else INK)
    ax.set_xticks(range(len(als)), als, fontsize=8)
    ax.set_yticks(range(len(gs)), [g.replace("g=", "g = ") for g in gs], fontsize=8)
    ax.set_xlabel("유효 이득 alpha = dt*l (alpha = 0은 보정 없음, 보정 상태가 0에 머묾)", fontsize=8.3)
    ax.set_ylabel("참 행동 이득 / 모델 행동 이득", fontsize=8.5)
    ax.set_title("폐루프 스펙트럼 반경 (1 초과면 발산). 행동 이득 오차가 크면 작은 alpha에서도 발산", fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.ax.tick_params(labelsize=7.5)
    return finish(fig, "own_toy_closed_loop")


def main():
    bad = 0
    bad += plot_mse_reduction()
    bad += plot_success_ci()
    bad += plot_gain_table12()
    bad += plot_toy_gain()
    bad += plot_toy_closed_loop()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    print("layout problems:", bad)


if __name__ == "__main__":
    main()
