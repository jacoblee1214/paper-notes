"""토이: 평가 성공률의 최댓값을 보고하면 얼마나 부풀까 (SimVLA 98.6 대 세 시드 98.1)

논문 부록 H.3은 본문 표의 값이 "시드 0 실행의 최고 체크포인트"라고 쓴다(표 24는 세 시드 평균 98.1 ± 0.5).
정책의 진짜 성공률이 p이고 K개의 평가(체크포인트 × 설정)가 각각 독립적으로 2,000 에피소드(LIBERO 4개 스위트 × 500)를
채점된다고 가정하고 최댓값의 기대 부풀림을 몬테카를로로 구한다.

가정(결과를 읽을 때 같이 말할 것)
  - 평가 사이의 잡음은 서로 독립이다. 같은 초기 상태를 다시 쓰면 잡음이 일부 공유되므로 이 값은 상한 쪽이다.
  - K는 논문에 없다. 공개 코드는 10,000 스텝마다 체크포인트를 저장한다(train_smolvlm_*.sh의 SAVE_INTERVAL). 그래서 K = 5–20 범위를 본다.
  - p = 0.981은 표 24 세 시드 평균 98.1이다.

실행: python3 analysis/toy_selection.py   (numpy, 수 초)  → toy_selection_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_selection_results.json"
rng = np.random.default_rng(0)
N = 2000          # 에피소드 수 (LIBERO 4 스위트 × 500)
SIMS = 20000
res = {"n_episodes": N, "sims": SIMS, "assumption": "평가 사이 잡음 독립, 같은 진짜 성공률 p", "rows": []}

for p in (0.975, 0.981, 0.986):
    se = float(np.sqrt(p * (1 - p) / N))
    for K in (1, 2, 3, 5, 10, 15, 20, 40):
        x = rng.binomial(N, p, size=(SIMS, K)) / N
        mx = x.max(axis=1)
        res["rows"].append({
            "p_true": p, "K": K, "se_one_eval_pp": round(100 * se, 3),
            "mean_inflation_pp": round(100 * float(mx.mean() - p), 3),
            "p_report_ge_0.986": round(float((mx >= 0.986).mean()), 3),
            "p_report_ge_0.985": round(float((mx >= 0.985).mean()), 3),
        })

# 관측된 부풀림 +0.5 pp (표 7 평균 열 17행이 모두 세 시드 평균보다 높고 평균 +0.49 pp)와 맞는 K
target = 0.5
base = [r for r in res["rows"] if r["p_true"] == 0.981]
res["K_matching_plus_0.5pp_at_p0.981"] = min(base, key=lambda r: abs(r["mean_inflation_pp"] - target))["K"]

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for r in base:
    print(r)
print("K matching +0.5 pp:", res["K_matching_plus_0.5pp_at_p0.981"])
