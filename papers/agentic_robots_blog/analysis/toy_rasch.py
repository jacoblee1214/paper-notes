"""토이: 시행 잡음만으로 '약한 에이전트가 강한 에이전트가 못 푼 테스트를 푼다'가 나오는가.

모형(Rasch): P(에이전트 i가 테스트 j를 풂) = sigmoid(a_i + b_j), b_j ~ N(0, s^2). 에이전트 고유 강점은 없음.
a_i는 EFE 블로그의 Standard 해결 수(481개 중 279, 248, 175, 163, 130, 127, 55, 32, 17, 12)에 맞추고,
s는 '모든 에이전트가 못 푸는 테스트 112개'에 맞춘다. 그 뒤 쌍별 표(블로그 '풀고 상대는 못 푼 수', 여섯 강한 에이전트)와 비교한다.
기대값은 b에 대한 수치 적분(가우스-에르미트)으로 구하고 시뮬레이션 없음. 1초 미만.
실행: python3 analysis/toy_rasch.py → analysis/toy_rasch_results.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

N = 481
names = ["GPT-6.2 Astra", "Fable 5.2", "GPT-6 Astra", "GPT-6.1 Sol", "Opus 5.5", "Argon", "Kimi", "Gem3.8F", "DeepSeek", "GLM"]
tot = np.array([279, 248, 175, 163, 130, 127, 55, 32, 17, 12])
x, w = np.polynomial.hermite_e.hermegauss(80)
w = w / w.sum()
sig = lambda z: 1 / (1 + np.exp(-z))

def fit_a(s):
    return np.array([brentq(lambda a: N * (w * sig(a + s * x)).sum() - t, -30, 30) for t in tot])

def none_solved(s):
    a = fit_a(s)
    return N * (w * np.prod(1 - sig(a[:, None] + s * x[None, :]), axis=0)).sum()

s = brentq(lambda s: none_solved(s) - 112, 0.3, 8)
a = fit_a(s)
P = sig(a[:, None] + s * x[None, :])
obs = {  # 행이 풀고 열은 못 푼 수 (블로그 표), 열 순서 = names[:6]
    (0, 1): 96, (0, 2): 139, (0, 3): 146, (0, 4): 174, (0, 5): 175,
    (1, 0): 65, (1, 2): 113, (1, 3): 115, (1, 4): 141, (1, 5): 135,
    (2, 0): 35, (2, 1): 40, (2, 3): 63, (2, 4): 94, (2, 5): 84,
    (3, 0): 30, (3, 1): 30, (3, 2): 51, (3, 4): 74, (3, 5): 78,
    (4, 0): 25, (4, 1): 23, (4, 2): 49, (4, 3): 41, (4, 5): 54,
    (5, 0): 23, (5, 1): 14, (5, 2): 36, (5, 3): 42, (5, 4): 51}
rows = []
for (i, j), o in obs.items():
    e = N * (w * P[i] * (1 - P[j])).sum()
    sd = np.sqrt(N * (w * P[i] * (1 - P[j]) * (1 - (P[i] * (1 - P[j])))).sum() + 1e-9)
    rows.append({"row": names[i], "col": names[j], "observed": o, "expected": round(float(e), 1), "diff": round(o - float(e), 1), "z_binomial_approx": round((o - float(e)) / float(sd), 2)})
all6 = N * (w * np.prod(P[:6], axis=0)).sum()
exactly1 = N * (w * sum(P[i] * np.prod([1 - P[k] for k in range(10) if k != i], axis=0) for i in range(10))).sum()
weak_not_astra = [round(float(N * (w * P[k] * (1 - P[0])).sum()), 1) for k in (6, 7, 8, 9)]
res = {"sigma": round(float(s), 3), "a": [round(float(v), 3) for v in a], "pairs": rows,
       "checks": {"solved_by_all_six_strong(obs 42)": round(float(all6), 1), "exactly_one_agent(obs 94)": round(float(exactly1), 1),
                  "none(fit 112)": round(float(none_solved(s)), 1),
                  "weak_solves_what_gpt62_fails(Kimi obs 8 vs Fable; Kimi/Gem/DS/GLM expected)": weak_not_astra},
       "abs_z_gt2": sum(abs(r["z_binomial_approx"]) > 2 for r in rows), "n_pairs": len(rows)}
Path(__file__).with_name("toy_rasch_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(res["sigma"], res["checks"], res["abs_z_gt2"], "/", len(rows))
for r in rows: print(r)
