"""토이 1: 챌린지 평가의 시드 수가 순위를 얼마나 가리는가 (numpy, 1초 안팎).

가정(문서 03 §4와 같다):
  - 에피소드 점수의 변동은 '실패 여부'에서만 온다(실패 한 번이 과제 점수를 1점 깎는다고 둔다). 행동 점수의 에피소드 간
    변동은 원자료가 없어 넣지 못했으므로, 이 SD는 하한이다.
  - 실패율은 과제 사이에 같다. 팀별 실패율은 표 6의 성공률(99.3, 99.1, 98.9%)에서 가져온다.
  - 팀의 참 RDS는 표 6의 비공개 시드 값(0.988, 0.982, 0.978)이고, 실패 외의 손실은 상수로 둔다.
  - 시행 수: 공식 시드 실행은 8과제 x 50 = 400회, 비공개 시드 실행은 8 x 1000 = 8000회(1000시드는 표 6, 8과제는 본문).
실행: python3 analysis/toy_eval_noise.py → analysis/toy_eval_noise_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_eval_noise_results.json"
rng = np.random.default_rng(0)

TEAMS = {"1위 해법": (0.988, 0.993), "2위": (0.982, 0.991), "3위": (0.978, 0.989)}  # (참 RDS 가정, 성공률)
res = {"assumptions": {"failure_costs_points": 1.0, "n_official_run": 400, "n_unpublished_run": 8000}}


def sd_run(q, n):
    return math.sqrt(q * (1 - q) / n)


# (a) 한 번의 실행의 SD
res["sd_of_one_run"] = {}
for label, q in (("보류 시드 평균 실패율 0.4%", 0.004), ("공식 시드 0.75%", 0.0075), ("1위 0.7%", 0.007), ("3위 1.1%", 0.011)):
    res["sd_of_one_run"][label] = {"n400": round(sd_run(q, 400), 5), "n8000": round(sd_run(q, 8000), 5)}

# (b) 순위를 맞힐 확률
M = 200_000
out = {}
for tag, n in (("official_50_seeds", 400), ("unpublished_1000_seeds", 8000)):
    r = []
    for name, (rds, succ) in TEAMS.items():
        q = 1 - succ
        base_loss = (1 - rds) - q  # 실패 외 손실(상수)
        fails = rng.binomial(n, q, size=M)
        r.append(1 - base_loss - fails / n + rng.uniform(0, 1e-9, M))  # 동점은 무작위로 깬다
    r = np.array(r)
    out[tag] = {
        "P(1>2)": float((r[0] > r[1]).mean()), "P(1>3)": float((r[0] > r[2]).mean()), "P(2>3)": float((r[1] > r[2]).mean()),
        "P(order 1>2>3 exactly)": float(((r[0] > r[1]) & (r[1] > r[2])).mean()),
        "P(1 is the top)": float(((r[0] > r[1]) & (r[0] > r[2])).mean()),
        "sd_of_difference_1_2": float(np.std(r[0] - r[1])),
        "sd_of_difference_1_3": float(np.std(r[0] - r[2])),
    }
res["rank_probabilities"] = out

# (b2) 과제당 시드 수에 따른 순위 확률 (8과제)
sweep = {}
for seeds in (25, 50, 100, 200, 500, 1000):
    n = seeds * 8
    r = []
    for name, (rds, succ) in TEAMS.items():
        q = 1 - succ
        r.append(1 - ((1 - rds) - q) - rng.binomial(n, q, size=100_000) / n + rng.uniform(0, 1e-9, 100_000))
    r = np.array(r)
    sweep[str(seeds)] = {"P(order 1>2>3 exactly)": float(((r[0] > r[1]) & (r[1] > r[2])).mean()),
                         "P(1>2)": float((r[0] > r[1]).mean()), "P(2>3)": float((r[1] > r[2]).mean())}
res["rank_probability_by_seeds_per_task"] = sweep

# (c) 표 5와 표 4의 차이(0.003)가 한 번의 50시드 실행 SD의 몇 배인가
d = 0.990 - 0.987
res["heldout_vs_official_gap"] = {"gap": d, "sd_official_run_failure_only": round(sd_run(0.004, 400), 5),
                                  "gap_over_sd": round(d / sd_run(0.004, 400), 2),
                                  "paper_text": "single 50-seed run varies by about +-0.005 RDS"}
# (d) 팀 3의 공식 시드 점수와 비공개 시드 점수의 차이
gap3 = 0.987 - 0.978
sd3 = sd_run(0.011, 400)
res["team3_gap"] = {"gap": gap3, "sd_official_run_failure_only": round(sd3, 5), "gap_over_sd": round(gap3 / sd3, 2)}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res["rank_probabilities"], indent=1))
print(res["sd_of_one_run"], res["heldout_vs_official_gap"], res["team3_gap"])
