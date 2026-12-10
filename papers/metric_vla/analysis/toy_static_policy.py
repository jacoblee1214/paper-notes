"""토이: 물체를 전혀 움직이지 않는 정책이 표 1의 기준선 오차와 성공률을 얼마나 설명하는가.

실행: python3 analysis/toy_static_policy.py  → analysis/toy_static_policy_results.json (numpy, 1초 미만)

가정(논문에 없는 것, 모두 우리 가정):
 - 평가 명령 크기가 학습 범위와 같다: 이동 U(1, 25) cm, 회전 U(5, 120) 도 (4.1절은 학습 범위만 적고, 평가는 "1.5 cm, 8도까지"라고만 씀).
 - 과제 구성은 POS(이동), ROT(회전), JNT(이동+회전) 세 종류가 같은 비율이거나 (A) 이동이 포함된 과제가 189개(본문 5.2절)인 경우 (B).
 - 정지 정책은 물체를 건드리지 않으므로 오차는 명령 크기 그대로이고 명령이 없는 축의 오차는 0이다.
 - 성공 판정은 "오차 <= 허용치(2 cm, 30도)"의 단순 규칙이다. 논문은 작은 명령에 더 엄격한 허용치(6–9 mm, 3–5도)를 쓴다고만 쓰고 기준 크기를 적지 않았다.
결과는 기준선 표의 중앙값 오차(6.0–8.0 cm, 21.2–39.9도)와 비교하는 정합성 검사이며 기준선의 실제 동작을 재현하지 않는다.
"""
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
M = 400_000


def run(n_pos, n_rot, n_jnt):
    tr_pos, tr_jnt = rng.uniform(1, 25, (2, M))
    rt_rot, rt_jnt = rng.uniform(5, 120, (2, M))
    # 가중 표본: 과제 종류별 비율로 섞는다
    tot = n_pos + n_rot + n_jnt
    kinds = rng.choice(3, size=M, p=[n_pos / tot, n_rot / tot, n_jnt / tot])
    et = np.where(kinds == 0, tr_pos, np.where(kinds == 1, 0.0, tr_jnt))
    er = np.where(kinds == 0, 0.0, np.where(kinds == 1, rt_rot, rt_jnt))
    ok_plain = (et <= 2.0) & (er <= 30.0)
    return {
        "tasks": [n_pos, n_rot, n_jnt],
        "median_et_cm": round(float(np.median(et)), 2),
        "median_eR_deg": round(float(np.median(er)), 2),
        "pass_rate_plain_tolerance_pct": round(100 * float(ok_plain.mean()), 2),
        "pass_rate_by_kind_pct": {k: round(100 * float(ok_plain[kinds == i].mean()), 2)
                                  for i, k in enumerate(["POS", "ROT", "JNT"])},
        "expected_passes_of_270": round(270 * float(ok_plain.mean()), 1),
    }


res = {
    "A_equal_thirds": run(90, 90, 90),
    "B_189_translation_81_rot_only": run(99, 81, 90),
    "reported_baselines": {"median_et_cm": [6.00, 8.00], "median_eR_deg": [21.2, 39.9],
                           "metric_SR_pct": [0.0, 3.0]},
    "note": "표 1 기준선 중앙값은 정지 정책의 값(이동 약 7–8 cm, 회전 약 29–34도)과 같은 범위이고, "
            "단순 허용치 규칙의 정지 정책 통과율(약 9%, 기대 24개)은 기준선 Metric SR 0.0–3.0%보다 높다. "
            "SR 판정에 단순 허용치 외 조건이 있다고 보아야 하며 정의는 보충 자료 확인이 필요하다.",
}
(Path(__file__).resolve().parent / "toy_static_policy_results.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
