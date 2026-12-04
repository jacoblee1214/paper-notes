"""토이 1: 오라클 이득으로 과제를 고르면 '세계모델 이득'이 부풀어 보이는 정도 (numpy, 2초 미만).

설정(모두 가정이다. 논문 값은 표 3의 과제당 50회, 선택 기준은 부록 C.4.3의 '오라클이 직접 정책보다 나은 과제'):
  - 과제의 진짜 기준 성공률 p0 ~ U(0.3, 0.8). 과제마다 직접 정책(base), 세계모델 순위(sw), 오라클 순위(orc)를 각각 50회씩 돌린다.
  - 진짜 오라클 이득 g, 진짜 세계모델 이득 = 0.75 g (표 3의 w/ Calib가 오라클 이득의 약 70%를 회복한 값에 맞춤).
  - 선택 규칙: 관측 (orc − base) >= 0.08 (표 3에서 고른 세 과제 중 가장 작은 값 0.60 − 0.52).
  - 두 경우를 비교: (A) 선택에 쓴 기준 성공률 관측값을 그대로 표에 보고, (B) 선택은 별도 50회 실행으로 하고 표는 새 50회로 보고.
논문이 어느 쪽인지는 쓰여 있지 않다. 이 토이는 A에서 편향이 생기고 B에서는 없음을 보일 뿐이며, 논문의 숫자가 그렇게 나왔다는 뜻이 아니다.

실행: python3 analysis/toy_selection.py → analysis/toy_selection_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_selection_results.json"
rng = np.random.default_rng(0)
N = 50
M = 400_000
THR = 0.08
RATIO = 0.75
out = {"assumptions": {"n_per_cell": N, "p0": "U(0.3, 0.8)", "selection": "obs(orc - base) >= 0.08", "sw_gain_over_oracle_gain": RATIO}, "rows": []}
for g in (0.0, 0.03, 0.06, 0.10, 0.15):
    p0 = rng.uniform(0.3, 0.8, M)
    p_orc = np.clip(p0 + g, 0, 1)
    p_sw = np.clip(p0 + RATIO * g, 0, 1)
    base = rng.binomial(N, p0) / N
    orc = rng.binomial(N, p_orc) / N
    sw = rng.binomial(N, p_sw) / N
    sel = (orc - base) >= THR
    # (A) 같은 기준 관측값을 보고
    gainA = (sw - base)[sel].mean()
    gainA_orc = (orc - base)[sel].mean()
    # (B) 선택은 별도 실행, 보고는 새 기준 실행
    base2 = rng.binomial(N, p0) / N
    gainB = (sw - base2)[sel].mean()
    out["rows"].append({
        "true_oracle_gain": g, "true_sw_gain": round(RATIO * g, 4), "p_selected": round(float(sel.mean()), 4),
        "A_observed_sw_gain_in_selected": round(float(gainA), 4), "A_observed_oracle_gain_in_selected": round(float(gainA_orc), 4),
        "B_observed_sw_gain_in_selected": round(float(gainB), 4),
        "A_bias": round(float(gainA - RATIO * g), 4),
    })
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for r in out["rows"]:
    print(r)
