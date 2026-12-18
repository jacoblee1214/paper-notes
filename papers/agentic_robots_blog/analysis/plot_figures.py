"""우리가 그린 그래프 세 장 (report/figures/own_*.png). recompute.py, toy_rasch.py 결과를 읽는다.
실행: python3 analysis/plot_figures.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

A = Path(__file__).resolve().parent
OUT = A.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for p in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(p).exists():
        fm.fontManager.addfont(p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.loads((A / "recompute_results.json").read_text())
T = json.loads((A / "toy_rasch_results.json").read_text())

# 1. 프롬프트별 해결률과 Wilson 95% 구간
fig, ax = plt.subplots(figsize=(7.5, 4))
labels = ["VLA 프롬프트", "에이전트 프롬프트", "완전 명세"]
for off, (ag, c) in zip((-0.12, 0.12), (("GPT-6 Astra", "#1f5fae"), ("Claude Fable 5.2", "#c0562b"))):
    cells = R["V10_robodojo_prompt"]["cells"][ag]
    ys = [x["pct"] for x in cells]
    lo = [x["pct"] - x["wilson95"][0] for x in cells]
    hi = [x["wilson95"][1] - x["pct"] for x in cells]
    ax.errorbar([i + off for i in range(3)], ys, yerr=[lo, hi], fmt="o-", color=c, capsize=4, label=ag)
ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylabel("해결한 과제 비율 (%) / 54개, 한 번씩")
ax.set_ylim(0, 100); ax.legend(); ax.grid(alpha=.3)
ax.set_title("RoboDojo 54개 과제: 프롬프트별 해결률(Wilson 95% 구간)")
fig.tight_layout(); fig.savefig(OUT / "own_prompt_ci.png", dpi=160); plt.close(fig)

# 2. Rasch 기대값 대 관측
fig, ax = plt.subplots(figsize=(5.6, 5.2))
e = [r["expected"] for r in T["pairs"]]; o = [r["observed"] for r in T["pairs"]]
ax.scatter(e, o, s=22, color="#1f5fae")
ax.plot([0, 190], [0, 190], color="#888", lw=1)
ax.set_xlabel("기대값 (에이전트 고유 강점 없는 모형)"); ax.set_ylabel("관측 (블로그 표)")
ax.set_title("행이 풀고 열이 못 푼 테스트 수, 30쌍")
ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(OUT / "own_rasch_pairs.png", dpi=160); plt.close(fig)

# 3. arXiv v1 대 글(블로그)의 같은 지표
items = [("GPT-6 Astra\nClaude Code", 22, 27), ("물질 단계\n실패율", 66, 54), ("몸 단계\n실패율", 45, 36), ("기구 단계\n실패율", 20, 15),
         ("같은 최난 단계\n(첫 단계 제외)", 57, 52), ("Realtime 아무도\n못 푼 비율", 63, 41)]
fig, ax = plt.subplots(figsize=(8, 4))
for i, (n, a, b) in enumerate(items):
    ax.bar(i - 0.2, a, 0.38, color="#9aa7b8", label="arXiv v1 (2026-11-09)" if i == 0 else None)
    ax.bar(i + 0.2, b, 0.38, color="#1f5fae", label="글 / 블로그 (2026-11-24 갱신)" if i == 0 else None)
    ax.text(i - 0.2, a + 1, str(a), ha="center", fontsize=8); ax.text(i + 0.2, b + 1, str(b), ha="center", fontsize=8)
ax.set_xticks(range(len(items))); ax.set_xticklabels([x[0] for x in items], fontsize=8)
ax.set_ylabel("%"); ax.set_ylim(0, 80); ax.legend(fontsize=8); ax.set_title("같은 지표의 두 시점 값")
fig.tight_layout(); fig.savefig(OUT / "own_efe_vs_blog.png", dpi=160); plt.close(fig)
print("ok")
