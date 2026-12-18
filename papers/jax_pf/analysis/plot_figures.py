"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_speedup.png      : 그림 3의 가장 큰 격자 벽시계 시간과 속도비, DOF당 한 걸음 비용 (캡션 걸음 수 가정)
own_toy_scaling.png  : 토이 1. 격자 크기별 한 걸음 시간(numpy, torch CPU, torch MPS)과 위상장 변수 개수별 반복문 대 배열 연산
own_toy_adjoint.png  : 토이 2. FDM 간격에 따른 AD-FDM 상대 차이와 시간 역전파 비용
own_calibration.png  : 표 3 보정 계수의 참값 대비 편차와 그림 8a 목적값(그림에 라벨이 있는 점)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 먼저 recompute.py와 두 토이를 실행해 결과 JSON을 만든다)
한글 폰트는 Linux Noto CJK → macOS Apple SD Gothic Neo 순서로 찾는다.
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
INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c4661f"


def sci(ax, axis="both"):
    """로그 축 눈금을 1e-3 형태의 ASCII로 쓴다 (수식 글꼴에 한글 폰트의 마이너스가 없어서)."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}" if v > 0 else "")
    from matplotlib.ticker import NullFormatter
    if axis in ("both", "x"):
        ax.xaxis.set_major_formatter(f)
        ax.xaxis.set_minor_formatter(NullFormatter())
    if axis in ("both", "y"):
        ax.yaxis.set_major_formatter(f)
        ax.yaxis.set_minor_formatter(NullFormatter())


def load(name):
    return json.loads((ANA / name).read_text(encoding="utf-8"))


def plot_speedup():
    rec = load("recompute_results.json")
    cases = ["AC", "CH", "coupled"]
    names = ["Allen-Cahn\n(2048², 4.19M DOF)", "Cahn-Hilliard\n(512², 0.52M DOF)", "결합 AC+CH\n(1024², 3.1M DOF)"]
    pri = [8460, 1330, 1200]
    jax = [1665, 205, 282]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    x = np.arange(3)
    ax.bar(x - 0.19, pri, 0.36, color=GREY, label="PRISMS-PF (CPU, MPI 24)")
    ax.bar(x + 0.19, jax, 0.36, color=ACC, label="JAX-PF (A100 1장)")
    for i, c in enumerate(cases):
        ax.text(i, max(pri[i], jax[i]) * 1.03 + 150, f"{rec['V2_speedup'][c]['speedup']:.2f}배", ha="center", fontsize=9, color=INK)
        ax.text(i - 0.19, pri[i] / 2, f"{pri[i]}", ha="center", color="white", fontsize=8, rotation=90)
        ax.text(i + 0.19, jax[i] / 2 if jax[i] > 400 else jax[i] + 60, f"{jax[i]}", ha="center",
                color="white" if jax[i] > 400 else INK, fontsize=8, rotation=90 if jax[i] > 400 else 0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("벽시계 시간 (s), 그림 3의 주석 값")
    ax.set_ylim(0, 10000)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("가장 큰 격자의 명시적 풀이 (논문 그림 3 주석 값)", fontsize=9.5)
    ax = axes[1]
    v3 = rec["V3_cost_per_step_assumed_caption_steps"]
    pr = [v3[c]["prisms_ns_per_dof_step"] for c in cases]
    jx = [v3[c]["jaxpf_ns_per_dof_step"] for c in cases]
    ax.bar(x - 0.19, pr, 0.36, color=GREY, label="PRISMS-PF")
    ax.bar(x + 0.19, jx, 0.36, color=ACC, label="JAX-PF")
    v4 = rec["V4_coupled_steps_sensitivity"]["150000"]
    ax.plot([2 - 0.19], [v4["prisms_ns_per_dof_step"]], marker="o", mfc="white", mec=INK, ls="none")
    ax.plot([2 + 0.19], [v4["jaxpf_ns_per_dof_step"]], marker="o", mfc="white", mec=INK, ls="none", label="결합 사례를 150,000 걸음으로 가정할 때")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["AC", "CH", "결합"], fontsize=9)
    ax.set_ylabel("DOF당 한 걸음 시간 (ns, 로그)")
    sci(ax, "y")
    ax.set_title("캡션 걸음 수(500,000 / 500,000 / 1500,000)로 환산", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "own_speedup.png", dpi=170)
    plt.close(fig)


def plot_toy_scaling():
    t = load("toy_vectorize_results.json")
    s = t["part2_step_time_vs_size"]
    sizes = [int(k) for k in s if k.isdigit()]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axes[0]
    ax.plot(sizes, [s[str(n)]["numpy_ms"] for n in sizes], "o-", color=GREY, label="numpy (float64)")
    ax.plot(sizes, [s[str(n)]["torch_cpu_f64_ms"] for n in sizes], "s-", color=ACC, label="torch CPU (float64)")
    ax.plot(sizes, [s[str(n)]["torch_mps_f32_ms"] for n in sizes], "^-", color=ORG, label="torch MPS (float32)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    sci_y = ax.yaxis
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("격자 한 변 N (노드 N²)")
    ax.set_ylabel("명시적 한 걸음 시간 (ms)")
    ax.set_title("토이 1: 작은 격자는 호출 비용이 지배", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    g = t["part3_order_parameters"]
    keys = ["N32_n6", "N32_n20", "N128_n6", "N128_n20"]
    lab = ["N=32\nn=6", "N=32\nn=20", "N=128\nn=6", "N=128\nn=20"]
    x = np.arange(4)
    ax.bar(x - 0.19, [g[k]["numpy_ratio"] for k in keys], 0.36, color=GREY, label="numpy")
    ax.bar(x + 0.19, [g[k]["mps_ratio"] for k in keys], 0.36, color=ORG, label="torch MPS")
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylabel("반복문 시간 / 배열 연산 시간")
    ax.set_title("위상장 변수 n개를 변수별 반복문 대 한 번에", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_scaling.png", dpi=170)
    plt.close(fig)


def plot_toy_adjoint():
    r = load("toy_stability_adjoint_results.json")
    fd = r["B_adjoint_vs_fd"]["fd"]
    hs = [float(h) for h in fd]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axes[0]
    for i, (lab, c) in enumerate((("theta1 (M 배수)", ACC), ("theta2 (kappa 배수)", ORG))):
        ax.loglog(hs, [fd[h]["rel_diff"][i] for h in fd], "o-", color=c, label=lab)
    ax.loglog(hs, [6e-2 * 1e-3 * (h / 1e-2) ** 2 for h in hs], "--", color=GREY, lw=1, label="기울기 h² (참고선)")
    ax.axhline(1e-4, color=INK, lw=0.8, ls=":")
    ax.text(hs[-1], 1.3e-4, "0.1‰ (논문 표 1의 크기)", fontsize=7.5)
    sci(ax)
    ax.set_xlabel("중심차분 간격 h")
    ax.set_ylabel("|수반 기울기 - FDM| / |수반 기울기|")
    ax.set_title("토이: FDM 간격에 따른 차이 (64², 5 단계)", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax = axes[1]
    rows = r["C_reverse_mode_cost"]["rows"]
    K = [int(k) for k in rows]
    ax.plot(K, [1e3 * rows[str(k)]["fwd_s"] for k in K], "o-", color=GREY, label="정방향 (ms)")
    ax.plot(K, [1e3 * rows[str(k)]["bwd_s"] for k in K], "s-", color=ACC, label="역전파 (ms)")
    ax2 = ax.twinx()
    ax2.plot(K, [rows[str(k)]["saved_tensors_MB"] for k in K], "^--", color=ORG, label="역전파용 저장 텐서 (MB)")
    ax.set_xlabel("명시적 걸음 수 K (64²)")
    ax.set_ylabel("시간 (ms)")
    ax2.set_ylabel("메모리 (MB)")
    ax.set_title("토이: 시간에 걸친 역전파는 K에 비례해 늘어남", fontsize=9.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "own_toy_adjoint.png", dpi=170)
    plt.close(fig)


def plot_calibration():
    rec = load("recompute_results.json")
    v8 = rec["V8_table3_fig8b"]["table3_pct_dev"]
    order = ["E_alpha", "E_beta", "mu_alpha", "mu_beta", "Mc", "Meta1", "Meta2", "Meta3"]
    lab = ["Eα", "Eβ", "μα", "μβ", "Mc", "Mη1", "Mη2", "Mη3"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    vals = [v8[k] for k in order]
    ax.bar(range(8), vals, color=[ACC if abs(v) < 10 else ORG for v in vals])
    for i, v in enumerate(vals):
        ax.text(i, v - 1.5, f"{v:.1f}%", ha="center", va="top", fontsize=7.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(-30, color=GREY, lw=1, ls="--")
    ax.text(-0.45, -30.5, "하한 0.7 (= -30%)", ha="left", va="top", fontsize=7.5, color=GREY)
    ax.set_ylim(-36, 3)
    ax.set_xticks(range(8))
    ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylabel("참값 대비 보정 계수 편차 (%)")
    ax.set_title("표 3의 보정 결과 (표의 행 순서와 값 그대로)", fontsize=9.5)
    ax = axes[1]
    v9 = rec["V9_fig8a_objective"]
    calls = [1, 9, 18]
    objs = [v9["first_call_label"], v9["call9_label"], v9["call18_label"]]
    ax.semilogy(calls, objs, "o-", color=ACC)
    ax.semilogy([2], [v9["peak_read_approx"]], "o", mfc="white", mec=INK)
    ax.text(2.4, v9["peak_read_approx"], "눈금 판독 약 6e5", fontsize=7.5, va="center")
    for c, o in zip(calls, objs):
        ax.text(c - 0.6 if c > 15 else c + 0.4, o * 1.25, f"{o:.1e}", fontsize=8, ha="right" if c > 15 else "left")
    sci(ax, "y")
    ax.set_xlabel("위상장 호출 횟수 (그림 8a의 x축)")
    ax.set_ylabel("목적값 (로그)")
    ax.set_ylim(1e3, 2e6)
    ax.set_title("그림 8a에 값이 적힌 세 점", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "own_calibration.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_speedup()
    plot_toy_scaling()
    plot_toy_adjoint()
    plot_calibration()
    print("wrote 4 figures to", FIG)
