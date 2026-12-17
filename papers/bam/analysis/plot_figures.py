"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림은 쓰지 않는다).

own_fig5_mae.png          : 논문 그림 5의 막대 높이(그림 판독 값)를 다시 그리고 M1 대비 비율을 표시
own_2r_ratio.png          : 그림 7(2R 팔)의 M1 대비 최선 모델 비율과 "2배" 기준선
own_drive_backdrive.png   : 공개 파라미터로 그린 정지 상태 구동/역구동 영역 (eRob80:100, M1·M3·M5·M6)
own_rollouts.png          : 논문 식으로 다시 구현한 시뮬레이터와 기준 롤아웃의 차이(적분 방식, 이차항 정의)
필요한 것: analysis/fig_values.json, toy_models_results.json, repo/ (params 파일, 데이터로만 읽음)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib)
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ANA))
import toy_models as tm  # noqa: E402


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY = "#1b1b1a", "#1f5fae", "#9a9890"
MC = ["#8a8a8a", "#b9b9b9", "#7fb2e5", "#1f5fae", "#e0953b", "#b5482a"]


def fv():
    d = json.loads((ANA / "fig_values.json").read_text())
    keys = list(d)
    return d[keys[1]]["bars"], d[keys[0]]["bars"], d[keys[2]]["bars"]  # fig5, 2R Dynamixel, 2R eRob


def plot_fig5():
    f5, _, _ = fv()
    names = ["MX-64", "MX-106", "eRob80:100", "eRob80:50"]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for k in range(6):
        vals = [f5[6 * a + k]["mae"] for a in range(4)]
        ax.bar(np.arange(4) + (k - 2.5) * 0.13, vals, 0.13, color=MC[k], label=f"M{k+1}")
    for a in range(4):
        row = [f5[6 * a + k]["mae"] for k in range(6)]
        ax.text(a, max(row) + 0.0008, f"M1/최선 = {row[0] / min(row):.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(names)
    ax.set_ylabel("검증 로그 MAE (rad), 그림 판독 값")
    ax.set_ylim(0, 0.033)
    ax.legend(ncol=6, fontsize=8, loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("논문 그림 5의 막대 높이를 다시 그림 (식별 후 검증 로그)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "own_fig5_mae.png", dpi=170); plt.close(fig)


def plot_2r():
    _, dyn, rob = fv()
    cfg = ["원 LG", "원 HG", "사각 LG", "사각 HG", "사각파 LG", "사각파 HG", "삼각파 LG", "삼각파 HG"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
    for ax, bars, best, title in ((axes[0], dyn, 3, "Dynamixel 2R 팔: M1 / M4"), (axes[1], rob, 5, "eRob 2R 팔: M1 / M6")):
        ratio = [bars[6 * g]["mae"] / bars[6 * g + best]["mae"] for g in range(8)]
        ax.bar(range(8), ratio, color=[ACC if r >= 2 else "#c44e3a" for r in ratio], width=0.65)
        for i, r in enumerate(ratio):
            ax.text(i, r + 0.05, f"{r:.2f}", ha="center", fontsize=8)
        ax.axhline(2, color=INK, ls="--", lw=1)
        ax.set_xticks(range(8)); ax.set_xticklabels(cfg, rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MAE 비율 (그림 7 판독 값)")
    fig.suptitle("본문 7.B절의 \"MAE가 2배 넘게 낮다\"와 막대 높이 비율 (점선 = 2배)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "own_2r_ratio.png", dpi=170); plt.close(fig)


def static_region(model, p, tm_grid):
    lo, hi = [], []
    for tmv in tm_grid:
        xs = np.linspace(0, 130, 2600)  # x = -te
        ok = [abs(tmv - x) <= tm.budget(model, p, tmv, -x, 0.0) for x in xs]
        idx = np.where(ok)[0]
        lo.append(xs[idx[0]] if len(idx) else np.nan); hi.append(xs[idx[-1]] if len(idx) else np.nan)
    return np.array(lo), np.array(hi)


def plot_drive():
    grid = np.linspace(0, 120, 61)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=True)
    for ax, k in zip(axes, (1, 3, 5, 6)):
        model = f"m{k}"
        p = json.load(open(tm.PARAMS / "erob80_100" / f"{model}.json"))
        lo, hi = static_region(model, p, grid)
        hi = np.where(hi > 125, np.nan, hi)
        ax.fill_between(grid, lo, hi, color="#cfd8e6", label="정지 영역")
        ax.plot(grid, lo, color=ACC, lw=1.2, label="구동 경계")
        ax.plot(grid, hi, color="#c44e3a", lw=1.2, label="역구동 경계")
        ax.plot(grid, grid, "k--", lw=0.8)
        ax.set_ylim(0, 125); ax.set_title(f"M{k}", fontsize=10); ax.set_xlabel("모터 토크 τm (N·m)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("-τe (N·m)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("공개 파라미터(eRob80:100)로 그린 속도 0일 때의 정지 영역. 식 3, 7, 9, 10에서 직접 계산", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "own_drive_backdrive.png", dpi=170); plt.close(fig)


def plot_rollouts():
    r = json.loads((ANA / "toy_models_results.json").read_text())
    motors = ["mx64", "mx106", "erob80_50", "erob80_100"]
    labels = {"B_paper_integration": "논문 알고리즘 1의 적분 (9행)", "C_paper_Q": "논문 식 10의 Q (부호 조건 없음)", "D_paper_strict": "논문 식 그대로 (적분, Q, 팔 질량 없음)"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for j, (v, lab) in enumerate(labels.items()):
        vals = []
        for m in motors:
            vals.append(max(x[v] for k, x in r["golden_compare"].items() if k.startswith(m + "|")))
        ax.bar(np.arange(4) + (j - 1) * 0.26, vals, 0.26, label=lab, color=[ACC, "#e0953b", "#8a8a8a"][j])
    ax.set_yscale("log"); ax.set_ylim(1e-5, 5); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.set_xticks(range(4)); ax.set_xticklabels(["MX-64", "MX-106", "eRob80:50", "eRob80:100"])
    ax.set_ylabel("기준 롤아웃과의 최대 위치 차이 (rad)")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("3초 합성 로그 72개(4 모터 × M1–M6 × 3 궤적) 중 최댓값", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    # MX-106 M4 lift_and_drop 트레이스
    p = json.load(open(tm.PARAMS / "mx106" / "m4.json")); c = tm.MOTORS["mx106"]
    qa, _ = tm.simulate("m4", p, c, "lift_and_drop")
    qb, _ = tm.simulate("m4", p, c, "lift_and_drop", integ="paper")
    t = np.arange(len(qa)) * tm.DT
    ax.plot(t, 1000 * (qb - qa), color="#e0953b", label="논문 알고리즘 1의 적분 - 코드 적분")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("시간 (s)"); ax.set_ylabel("위치 차이 (mrad)")
    ax.set_title("MX-106, M4, lift_and_drop (2초 뒤 토크 해제)", fontsize=9)
    ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "own_rollouts.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    plot_fig5(); plot_2r(); plot_drive(); plot_rollouts()
    print("figures written to", FIG)
