"""우리가 만든 그래프 네 장을 그린다 (matplotlib). 입력은 analysis/*_results.json 이다.

  own_toy_leak.png   : 토이(선형 LAM 닫힌 해)의 p_switch 대 행동 NMSE와 정규화 분산 (d_z = 8, 16)
  own_toy_alpha.png  : 토이의 alpha 대 행동 NMSE. 논문 모형(mult)과 소음 항만 남긴 대조 모형(add), p_switch 세 값
  own_toy_xexo.png   : 토이의 교차 외생 재구성(L_X-exo 단독 최소해) 대 L_LAM 최소해, 외생 상태 수 n_xi에 따른 NMSE
  own_tables.png     : 논문 표 3(평균 +- 평균의 표준오차, n = 100 가정)과 표 4(dPSNR와 95% 구간) 다시 그림

한글 글꼴은 Linux Noto CJK, macOS Apple SD Gothic Neo 순서로 찾는다.
실행: python3 analysis/plot_figures.py   -> report/figures/own_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
             "/Library/Fonts/AppleGothic.ttf"):
    if Path(cand).exists():
        font_manager.fontManager.addfont(cand)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

C = {"purple": "#7a5bc0", "blue": "#2a72d4", "green": "#0f8f78", "grey": "#777777", "orange": "#d9822b"}
toy = json.loads((HERE / "toy_linear_lam_results.json").read_text())
rec = json.loads((HERE / "recompute_results.json").read_text())


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def leak():
    ps = [0.0, 0.05, 0.12, 0.3, 0.6]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for dz, ls in ((8, "-"), (16, "--")):
        m = [toy["sweep_p"][f"dz{dz}_p{p}"]["lam_nmse"] for p in ps]
        ax[0].errorbar(ps, [x[0] for x in m], [x[1] for x in m], color=C["blue"], ls=ls, marker="o", capsize=2, label=f"d_z = {dz}")
        vi = [toy["sweep_p"][f"dz{dz}_p{p}"]["lam_nvar_int"] for p in ps]
        vd = [toy["sweep_p"][f"dz{dz}_p{p}"]["lam_nvar_dat"] for p in ps]
        ax[1].errorbar(ps, [x[0] for x in vi], [x[1] for x in vi], color=C["purple"], ls=ls, marker="o", capsize=2, label=f"d_z = {dz}, xi' 개입")
        ax[1].errorbar(ps, [x[0] for x in vd], [x[1] for x in vd], color=C["orange"], ls=ls, marker="s", capsize=2, label=f"d_z = {dz}, 데이터 분포")
    ax[0].set_xlabel("p_switch"); ax[0].set_ylabel("행동 NMSE (선형 탐침)"); ax[0].set_title("행동 정보는 p_switch와 함께 줄어든다")
    ax[1].set_xlabel("p_switch"); ax[1].set_ylabel("Var(z) / E||z||^2"); ax[1].set_title("z의 xi' 의존(누출)도 같이 커진다")
    ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        style(a)
    fig.text(0.5, -0.02, "우리 토이(닫힌 해, alpha = 1, mult 모형, 시드 4개 평균 +- SD). n_xi = 8, T = 10은 가정.", ha="center", fontsize=8, color=C["grey"])
    fig.tight_layout(); fig.savefig(FIG / "own_toy_leak.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def alpha():
    als = [0.5, 1.0, 1.5, 2.0]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    cols = {0.0: C["purple"], 0.12: C["blue"], 0.6: C["green"]}
    for j, (model, title) in enumerate((("mult", "논문 모형 H_xi = H_0 + alpha R_xi"), ("add", "대조 모형: 소음 항만 (o = H_0 s + alpha g_xi)"))):
        for p, col in cols.items():
            m = [toy["sweep_alpha"][f"{model}_p{p}_a{al}"]["lam_nmse"] for al in als]
            ax[j].errorbar(als, [max(x[0], 1e-4) for x in m], [x[1] for x in m], color=col, marker="o", capsize=2, label=f"p_switch = {p}")
        ax[j].set_yscale("log"); ax[j].set_yticks([1e-3, 1e-2, 1e-1, 1]); ax[j].set_yticklabels(["0.001", "0.01", "0.1", "1"])
        ax[j].minorticks_off(); ax[j].set_xlabel("alpha"); ax[j].set_title(title, fontsize=9); style(ax[j])
    ax[0].set_ylabel("행동 NMSE (로그)"); ax[0].legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, "p_switch = 0(보라)에서는 eps = 0인데도 mult 모형의 NMSE가 alpha와 함께 커진다. add 모형은 p = 0에서 0에 가깝다. 우리 토이(시드 4개).",
             ha="center", fontsize=8, color=C["grey"])
    fig.tight_layout(); fig.savefig(FIG / "own_toy_alpha.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def xexo():
    ns = [4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    lam = [toy["sweep_nxi"][f"nxi{n}"]["lam_nmse"][0] for n in ns]
    xe = [toy["sweep_nxi"][f"nxi{n}"]["xexo_nmse"][0] for n in ns]
    ax.plot(ns, lam, "o-", color=C["blue"], label="L_LAM 최소해 (PCA)")
    ax.plot(ns, xe, "s--", color=C["purple"], label="L_X-exo 단독 최소해 (저계수 회귀)")
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels(ns)
    ax.set_xlabel("외생 상태 수 n_xi (가정, 논문에 없음)"); ax.set_ylabel("행동 NMSE"); style(ax); ax.legend(frameon=False, fontsize=8)
    ax.set_title("n_xi에 따른 L_X-exo의 이득 (alpha = 1, p = 0.3, d_z = 8)", fontsize=9)
    fig.text(0.5, -0.03, "시드 2개 평균. L_X-exo 단독(lambda -> 무한대)이라 논문의 L_LAM + lambda L_X-exo와 같은 실험이 아님.", ha="center", fontsize=7.5, color=C["grey"])
    fig.tight_layout(); fig.savefig(FIG / "own_toy_xexo.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def tables():
    t3 = {"BC": (0.18, 0.12), "LAM": (0.05, 0.04), "+f": (0.15, 0.06), "+X-exo": (0.16, 0.07), "+Action": (0.15, 0.11), "+Flow": (0.18, 0.10)}
    t4 = {"L_LAM": (0.69, 0.150, 1.230), "+L_xi-robust": (-3.95, -4.094, -3.796), "+L_X-exo": (-3.18, -3.343, -3.008), "+f_dino": (-3.36, -3.459, -3.262)}
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ks = list(t3)
    for i, k in enumerate(ks):
        m, sd = t3[k]
        col = C["grey"] if k == "BC" else (C["blue"] if k == "LAM" else C["purple"])
        ax[0].bar(i, m, color=col, alpha=0.85)
        ax[0].errorbar(i, m, 1.96 * sd / 10, color="black", capsize=3, lw=1.2)           # 평균의 95% 구간 (n = 100 가정)
        ax[0].errorbar(i + 0.28, m, sd, color=C["grey"], capsize=2, lw=0.8, alpha=0.8)    # 표의 SD
    ax[0].set_xticks(range(len(ks))); ax[0].set_xticklabels(ks, fontsize=8)
    ax[0].set_ylabel("정규화 반환"); ax[0].set_title("표 3: 평균과 95% 구간(검정, n = 100 가정) / 회색 선은 표의 SD", fontsize=8.5); style(ax[0])
    ks4 = list(t4)
    for i, k in enumerate(ks4):
        m, lo, hi = t4[k]
        ax[1].errorbar(i, m, [[m - lo], [hi - m]], fmt="o", color=C["blue"] if i == 0 else C["purple"], capsize=4)
    ax[1].axhline(0, color=C["grey"], lw=0.8, ls="--")
    ax[1].set_xticks(range(len(ks4))); ax[1].set_xticklabels(ks4, fontsize=8)
    ax[1].set_ylabel("dPSNR = PSNR(o~') - PSNR(o') [dB]"); ax[1].set_title("표 4: dPSNR와 보고된 95% 구간 (n = 5 시드)", fontsize=8.5); style(ax[1])
    fig.text(0.5, -0.03, "논문 표 3, 표 4의 값을 다시 그림(우리가 그린 그래프). 표 3의 구간은 SD/sqrt(100)으로 계산했고, 100은 평가 에피소드 수이며 학습 시드 수는 표에 없다.",
             ha="center", fontsize=7.5, color=C["grey"])
    fig.tight_layout(); fig.savefig(FIG / "own_tables.png", dpi=170, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    leak(); alpha(); xexo(); tables()
    print("wrote own_*.png in", FIG)
