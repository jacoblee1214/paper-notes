"""우리가 만든 그래프 네 장을 report/figures/에 저장한다 (논문 그림과 별개).

own_rank_agreement.png : 규칙 쌍별 순위 상관과 시드 잡음 기준 (recompute_results.json)
own_retention_strip.png: 몸별 Reset-free/Standard 유지율, 가문별, 시작 높이 0.30 m 몸 표시 (공식 저장소 records의 몸별 값)
own_heldout_toy.png    : 토이: 표본 안, 토이의 보류 시드, 논문 보류 시드 유지율 (toy_heldout_selection_results.json)
own_sac24_ratio.png    : 24개 몸의 PPO Strict/Reset-free 비를 몸별로 찍고 평균·중앙값 비교
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; recompute.py와 toy_heldout_selection.py를 먼저 실행)
공식 저장소: https://github.com/kevinxqiu/reset-dependence 커밋 66dbc847c23c38fb73b858936d6cd74e4b563983 (repo/)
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
REC = ROOT / "repo" / "records"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY = "#1b1b1a", "#1f5fae", "#9a9890"
FAMC = {"floor": "#d9822b", "vt": "#1f5fae", "mvt": "#3a9a5b"}
FAMN = {"floor": "Floor", "vt": "VT", "mvt": "MVT"}

res = json.load(open(ANA / "recompute_results.json"))
toy = json.load(open(ANA / "toy_heldout_selection_results.json"))
ep = json.load(open(REC / "energy_proxy.json"))
aud = json.load(open(REC / "standard_threshold_audit.json"))["bodies"]
bodies = sorted({r["morph"] for r in ep})
psr = {p: np.array([next(r["psr"] for r in ep if r["morph"] == b and r["protocol"] == p) for b in bodies]) for p in ("episodic", "strict", "reset_free")}
fam = np.array([aud[b]["family"] for b in bodies])
z0 = np.array([aud[b]["z0"] for b in bodies])

# ---- 1. 순위 상관
fig, ax = plt.subplots(figsize=(6.4, 3.4))
labels = [("len_rf", "Standard vs Reset-free"), ("len_str", "Standard vs Strict"), ("rf_str", "Reset-free vs Strict")]
for i, (k, lab) in enumerate(labels):
    d = res["V2_table2"][k]
    ax.errorbar(d["rho"], i, xerr=[[d["rho"] - d["ci"][0]], [d["ci"][1] - d["rho"]]], fmt="o", color=ACC, capsize=3, label="관측 ρ (몸 100개, 95% 부트스트랩)" if i == 0 else None)
    ax.plot(d["seed_noise_ref"], i, "D", color="#c0392b", label="시드 잡음만 있을 때의 기준" if i == 0 else None)
    ax.annotate(f"{d['rho']:.2f}", (d["rho"], i + 0.15), ha="center", fontsize=8, color=ACC)
    ax.annotate(f"{d['seed_noise_ref']:.2f}", (d["seed_noise_ref"], i + 0.15), ha="center", fontsize=8, color="#c0392b")
ax.set_yticks(range(3), [l for _, l in labels])
ax.set_xlim(-0.1, 1.05)
ax.set_xlabel("Spearman ρ (3시드 평균 PSR 순위)")
ax.set_ylim(-0.6, 2.7)
ax.legend(loc="lower left", fontsize=8, frameon=False)
ax.set_title("규칙 쌍별 순위 일치도: 우리가 다시 계산한 값", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "own_rank_agreement.png", dpi=170)
plt.close(fig)

# ---- 2. 유지율 스트립
rf_std = psr["reset_free"] / psr["episodic"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
rng = np.random.default_rng(1)
for i, f in enumerate(("floor", "vt", "mvt")):
    m = fam == f
    x = i + rng.uniform(-0.18, 0.18, m.sum())
    short = z0[m] <= 0.45
    ax.scatter(x[~short], rf_std[m][~short], s=16, color=FAMC[f], alpha=0.8, label="시작 높이 > 0.45 m" if i == 0 else None)
    ax.scatter(x[short], rf_std[m][short], s=22, facecolors="none", edgecolors=FAMC[f], linewidths=1.1, label="시작 높이 ≤ 0.45 m (28개, Standard 컷오프가 몸통 반지름 아래)" if i == 0 else None)
    ax.hlines(rf_std[m].mean(), i - 0.3, i + 0.3, color=INK, lw=2)
    ax.annotate(f"평균 {rf_std[m].mean():.2f}", (i + 0.32, rf_std[m].mean()), fontsize=8, va="center")
ax.axhline(1, color=GREY, lw=0.8, ls=":")
ax.set_xticks(range(3), [f"{FAMN[f]} (n={int((fam == f).sum())})" for f in ("floor", "vt", "mvt")])
ax.set_ylabel("Reset-free / Standard (몸별 PSR 비)")
ax.set_title("Reset-free 유지율: 속이 빈 점은 두 규칙이 사실상 같은 몸", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "own_retention_strip.png", dpi=170)
plt.close(fig)

# ---- 3. 보류 시드 토이
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
ks = [5, 10, 20]
for ax, name in zip(axs, ("Min over protocols", "Mean over protocols")):
    t = toy["table"][name]
    w = 0.27
    x = np.arange(3)
    ax.bar(x - w, t["in_sample_paper_%"], w, color=ACC, label="표본 안 (논문 표 3)")
    ax.bar(x, t["held_out_seed_toy_%"], w, color="#9db8dd", label="보류 시드 (토이)")
    ax.bar(x + w, t["held_out_paper_%"], w, color="#c0392b", label="보류 시드 (논문 부록 E)")
    ax.set_xticks(x, [f"k={k}" for k in ks])
    ax.set_title("최솟값 기준" if "Min" in name else "평균 기준", fontsize=10)
    ax.set_ylim(60, 100)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("상위 k 유지율, 최악 규칙 (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "own_heldout_toy.png", dpi=170)
plt.close(fig)

# ---- 4. 24개 몸의 Strict/RF 비
mech = [l.strip().replace(".xml", "") for l in (ROOT / "repo/scripts/mechanism_morphologies.txt").read_text().split() if l.strip()]
msk = np.isin(bodies, mech) & (psr["reset_free"] > 0.05)
ratio = psr["strict"] / psr["reset_free"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, f in enumerate(("floor", "vt", "mvt")):
    m = msk & (fam == f)
    r = ratio[m]
    ax.scatter(i + np.random.default_rng(2).uniform(-0.15, 0.15, m.sum()), r, s=22, color=FAMC[f], alpha=0.85)
    ax.hlines(r.mean(), i - 0.3, i - 0.02, color=INK, lw=2.2)
    ax.hlines(np.median(r), i + 0.02, i + 0.3, color="#c0392b", lw=2.2)
    ax.annotate(f"평균 {r.mean():.2f}", (i - 0.33, r.mean() + 0.25), ha="right", fontsize=8, va="center")
    ax.annotate(f"중앙값 {np.median(r):.2f}", (i + 0.33, np.median(r) - 0.3), fontsize=8, va="center", color="#c0392b")
ax.axhline(1, color=GREY, lw=0.8, ls=":")
ax.set_xticks(range(3), [f"{FAMN[f]} (n={int((msk & (fam == f)).sum())})" for f in ("floor", "vt", "mvt")])
ax.set_xlim(-0.9, 2.9)
ax.set_ylabel("PPO Strict / Reset-free (몸별)")
ax.set_title("SAC 패널의 24개 몸(RF > 0.05인 23개): 평균과 중앙값", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "own_sac24_ratio.png", dpi=170)
plt.close(fig)
print("wrote 4 figures in", FIG)
