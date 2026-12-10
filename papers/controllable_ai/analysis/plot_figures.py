"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_levels.png : 네 축(토큰, 깊이, 생성, 상호작용)의 상태·전이·제어 입력·센서 한 장 지도 (논문 표 1, 식 22·25·30·32 요약)
own_token.png  : K1 시변 전이의 고유값 반례(곱의 노름)와 b_t 스케일에 따른 분산
own_depth.png  : K2 스킵 이득 λ에 따른 rank collapse, K3 깊이 제어 배치별 대역 진입률
own_gen_reach.png : K5 노출 편향 증폭, K6 도달 가능성 추정의 셀 질량별 누락 확률
먼저 python3 analysis/toys.py 를 실행해 toys_results.json 을 만들어 둘 것.
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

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
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


def logfmt(axis):
    """로그 축 눈금을 1e-4 꼴로 쓴다 (글꼴에 유니코드 마이너스가 없어도 되도록)."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}" if v > 0 else ""))
    axis.set_minor_formatter(NullFormatter())


INK, ACC, GREY, ORG = "#1b1b1a", "#1f5fae", "#9a9890", "#c2571a"
RES = json.loads((ANA / "toys_results.json").read_text(encoding="utf-8"))


def plot_levels():
    rows = [
        ("토큰 축", "x_t ∈ R^d", "충격 응답 계수 α_tτ (식 22)", "A_t, b_t, 읽기 ρ, 정규화 ν_t", "설계 변수(안정성, 선택성)", "가장 안쪽, 가장 빠름"),
        ("깊이 축", "h_ℓ ∈ R^{T×d}", "블록 B[f] (식 24)", "u_ℓ(h_ℓ) (식 25)", "선형 센서 + 투영 (S26–S28)", "층 L개"),
        ("생성 축", "s_k", "디코딩 ϕ와 F_θ (식 29)", "u_k(s_k, k) (식 30)", "HJB 폐루프 (S31)", "단계 K개"),
        ("상호작용 축", "컨텍스트 c_n", "ψ와 Φ (식 6, 32)", "개입 ι_n", "도달 가능 집합 추정 (S33–S36)", "교환 N회, 가장 바깥"),
    ]
    head = ["축", "상태", "전이", "제어 입력", "제어 도구(논문)", "위치"]
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    ax.axis("off")
    xs = [0.0, 0.10, 0.25, 0.47, 0.70, 0.90]
    for x, h in zip(xs, head):
        ax.text(x, 0.93, h, fontsize=10, fontweight="bold", color=ACC, va="center")
    for i, r in enumerate(rows):
        y = 0.74 - i * 0.2
        ax.add_patch(FancyBboxPatch((-0.02, y - 0.08), 1.03, 0.16, boxstyle="round,pad=0.005", fc="#eef3fa" if i % 2 == 0 else "white", ec="#dcdad3", lw=0.6))
        for x, t in zip(xs, r):
            ax.text(x, y, t, fontsize=8.6, color=INK, va="center", wrap=True)
    ax.set_xlim(-0.03, 1.12)
    ax.set_ylim(0, 1)
    ax.set_title("논문의 네 축 한눈에 보기 (우리가 정리한 표)", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "own_levels.png", dpi=170)
    plt.close(fig)


def plot_token():
    k1 = RES["K1"]
    M1 = np.array([[0.9, 5.0], [0.0, 0.9]]); M2 = M1.T
    P = np.eye(2); alt = []
    for t in range(1, 41):
        P = (M1 if t % 2 else M2) @ P
        alt.append(np.linalg.norm(P, 2))
    D = [np.diag([0.9, 0.5]), np.diag([0.3, 0.95])]
    P = np.eye(2); dia = []
    for t in range(1, 41):
        P = D[t % 2] @ P
        dia.append(np.linalg.norm(P, 2))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax[0].semilogy(range(1, 41), alt, color=ORG, lw=2, label="두 행렬 교대 (각각 스펙트럼 반경 0.9)")
    ax[0].semilogy(range(1, 41), dia, color=ACC, lw=2, label="대각 전이 두 개 (스펙트럼 반경 0.95 이하)")
    logfmt(ax[0].yaxis)
    ax[0].set_xlabel("곱하는 단계 수 t - τ", fontsize=9); ax[0].set_ylabel("‖A_t...A_{τ+1}‖2", fontsize=9)
    ax[0].set_title("고유값만으로는 시변 곱이 안정하지 않음 (K1 e)", fontsize=9.5)
    ax[0].legend(fontsize=7.5, frameon=False); ax[0].tick_params(labelsize=8)
    ms = [4, 16, 64, 256]
    v1 = [k1["c_variance_vs_state_size"][str(m)]["b=1"] for m in ms]
    v2 = [k1["c_variance_vs_state_size"][str(m)]["b=1/sqrt(m)"] for m in ms]
    logfmt(ax[1].xaxis); logfmt(ax[1].yaxis)
    ax[1].loglog(ms, v1, "o-", color=ORG, lw=2, label="b = 1")
    ax[1].loglog(ms, v2, "s-", color=ACC, lw=2, label="b = 1/sqrt(m)")
    ax[1].set_xlabel("상태 차원 m", fontsize=9); ax[1].set_ylabel("Var(q^Tξ) (성분 표준정규 가정)", fontsize=9)
    ax[1].set_title("충격 스케일 b_t = O(1/sqrt(m))의 근거 (K1 c)", fontsize=9.5)
    ax[1].legend(fontsize=8, frameon=False); ax[1].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_token.png", dpi=170)
    plt.close(fig)


def plot_depth():
    k2, k3 = RES["K2"], RES["K3"]
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.6))
    items = sorted((float(k), v) for k, v in k2["mu_over_norm_at_layer_24_by_lambda"].items())
    lam = [k for k, _ in items]
    mu = [max(v, 1e-17) for _, v in items]
    ax[0].semilogy(lam, mu, "o-", color=ACC, lw=2)
    logfmt(ax[0].yaxis)
    ax[0].set_xlabel("스킵 이득 λ", fontsize=9); ax[0].set_ylabel("μ(h_L)/‖h_L‖ (24층, 시드 8개 평균)", fontsize=8.5)
    ax[0].set_title("λ가 0 근처면 붕괴, |λ|가 커지면 회복 (K2)", fontsize=9.5); ax[0].tick_params(labelsize=8)
    ls = np.linspace(0.05, 30, 300); c = 2.0
    ax[1].plot(ls, (ls / (c + ls)) ** 2, color=ORG, lw=2)
    ax[1].axhline(1, color=GREY, ls=":", lw=1)
    ax[1].set_xlabel("|λ| (S·C_M = 2 가정)", fontsize=9); ax[1].set_ylabel("(S15)가 허용하는 최대 a", fontsize=9)
    ax[1].set_title("조건 (S15)는 a < 1 에서만 가능, a는 1에 접근 가능", fontsize=9.5); ax[1].tick_params(labelsize=8)
    names = [("first_layer_only", "첫 층만"), ("middle_layer_only", "가운데 층만"), ("last_layer_only", "마지막 층만"), ("all_layers", "모든 층")]
    vals = [k3["b_depth_control_comparison"][k]["in_band_fraction"] for k, _ in names]
    ax[2].bar([n for _, n in names], vals, color=[GREY, GREY, GREY, ACC])
    ax[2].axhline(k3["b_baseline_in_band_fraction"], color=ORG, ls="--", lw=1.3)
    ax[2].text(3.4, k3["b_baseline_in_band_fraction"] + 0.02, "제어 없음", color=ORG, fontsize=8, ha="right")
    ax[2].set_ylim(0, 1); ax[2].set_ylabel("마지막 특징이 대역 안인 비율", fontsize=9)
    ax[2].set_title("제어 위치별 대역 진입률 (K3, 시험 1000개)", fontsize=9.5); ax[2].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_depth.png", dpi=170)
    plt.close(fig)


def plot_gen_reach():
    k5, k6 = RES["K5"], RES["K6"]
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6))
    a = ["0.9", "1.0", "1.05"]
    r = [k5["c_exposure_bias_amplification"][x]["ratio"] for x in a]
    ax[0].bar([f"a = {x}" for x in a], r, color=[ACC, ORG, ORG])
    ax[0].set_yscale("log"); logfmt(ax[0].yaxis)
    ax[0].set_ylabel("30단계 자유 실행 오차 / 한 단계 오차", fontsize=9)
    ax[0].set_title("한 단계 오차가 같은 규모여도 롤아웃에서 증폭 (K5 c)", fontsize=9.5); ax[0].tick_params(labelsize=8)
    Q, eps, delta = 20, 0.02, 0.05
    J = k6["b_cover_probability_all_cells_massge_eps"]["J"]
    p = np.logspace(-4, -1, 200)
    ax[1].semilogx(p, (1 - p) ** J, color=ACC, lw=2)
    logfmt(ax[1].xaxis)
    ax[1].axhline(delta, color=ORG, ls="--", lw=1.2); ax[1].text(1.2e-4, delta + 0.03, "δ = 0.05", color=ORG, fontsize=8)
    ax[1].axvline(eps, color=GREY, ls=":", lw=1.2); ax[1].text(eps * 1.1, 0.5, "ε = 0.02", color=GREY, fontsize=8)
    ax[1].set_xlabel("셀의 질량 p (개입 표본 분포 아래)", fontsize=9); ax[1].set_ylabel(f"J = {J}개 표본에서 한 번도 안 뽑힐 확률", fontsize=9)
    ax[1].set_title("질량이 ε보다 작은 셀은 '도달 불가'로 읽힐 수 있음 (K6)", fontsize=9.5); ax[1].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "own_gen_reach.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_levels(); plot_token(); plot_depth(); plot_gen_reach()
    print("figures written to", FIG)
