"""CPU toy T1: 증류된 판정기 점수로 최적화할 때, 같은 판정기 계열로 잰 향상과 독립 판정기·실제 품질로 잰 향상이 어떻게 벌어지는가.

우리가 만든 모형이다(논문의 모형이 아님). 논문의 상관 값만 빌려 왔다.
- 실제 품질 q ~ N(0, 1) (사람 평가가 보는 양이라고 둔다)
- 교사 T = q + e_T, corr(T, q) = 0.89 (표 31, RoboAlign-Judge 대 사람 Pearson)
- 학생 S = T + e_S, corr(S, T) = 0.88 (표 20, 학생 대 교사 Pearson)
- 독립 판정기 I = q + e_I, corr(I, q) = 0.75 (표 31, GPT-4.1 대 사람), e_I는 e_T와 독립
최적화 강도는 학생 점수로 N개 중 하나를 고르는 best-of-N으로 둔다(정책 KL ~ log N - (N-1)/N).

경우
  A 가우스 오차: 교사 오차가 가우스
  A0 완전 증류: 학생 = 교사 (온라인 반복 증류가 학생 오차를 모두 없앤 극단)
  B 착취 가능한 교사 오류: 후보의 3%가 교사가 +3 sd 높게 보는 실패 유형(예: 움직임이 적고 매끈한 영상)이고,
    그 후보의 실제 품질은 평균 -1. 학생은 교사를 배우므로 같은 오류를 물려받는다.
  B0 B + 완전 증류
결과: analysis/toy_judge_goodhart_results.json
실행: python3 analysis/toy_judge_goodhart.py   (numpy, 수 초, 시드 0, 각 N마다 시행 4000회)
"""
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_judge_goodhart_results.json"
SEED, TRIALS = 0, 4000
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
R_TQ, R_ST, R_IQ = 0.89, 0.88, 0.75
P_EXPLOIT, EXPLOIT_BONUS, EXPLOIT_Q = 0.03, 3.0, -1.0


def sample(rng, shape, case):
    q = rng.standard_normal(shape)
    sd_t = math.sqrt(1 / R_TQ ** 2 - 1)
    e_t = sd_t * rng.standard_normal(shape)
    if case in ("B", "B0"):
        ex = rng.random(shape) < P_EXPLOIT
        q = np.where(ex, EXPLOIT_Q + rng.standard_normal(shape) * 0.5, q)
        e_t = e_t + ex * EXPLOIT_BONUS * math.sqrt(1 + sd_t ** 2)
    t = q + e_t
    if case in ("A0", "B0"):
        s = t.copy()
    else:
        var_t = 1 + sd_t ** 2
        s = t + math.sqrt(var_t * (1 / R_ST ** 2 - 1)) * rng.standard_normal(shape)
    i = q + math.sqrt(1 / R_IQ ** 2 - 1) * rng.standard_normal(shape)
    return q, t, s, i


def run_case(case, rng):
    out = []
    base = None
    for n in NS:
        q, t, s, i = sample(rng, (TRIALS, n), case)
        k = np.argmax(s, axis=1)
        idx = np.arange(TRIALS)
        sel = {name: arr[idx, k] for name, arr in (("true", q), ("teacher", t), ("student", s), ("independent", i))}
        means = {name: float(v.mean()) for name, v in sel.items()}
        if base is None:
            base = means
        gains = {name: round(means[name] - base[name], 4) for name in means}
        out.append({"N": n, "kl_nats": round(math.log(n) - (n - 1) / n, 4), "mean": {k2: round(v, 4) for k2, v in means.items()},
                    "gain": gains,
                    "teacher_minus_true_gain": round(gains["teacher"] - gains["true"], 4),
                    "teacher_minus_independent_gain": round(gains["teacher"] - gains["independent"], 4),
                    "true_over_teacher_gain": round(gains["true"] / gains["teacher"], 3) if gains["teacher"] > 1e-9 else None,
                    "share_exploit_selected": float(np.mean(sel["teacher"] - sel["true"] > 2.0)) if case.startswith("B") else None})
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "trials_per_N": TRIALS, "N_grid": NS,
           "params": {"corr_teacher_true": R_TQ, "corr_student_teacher": R_ST, "corr_independent_true": R_IQ,
                      "p_exploit": P_EXPLOIT, "exploit_bonus_teacher_sd": EXPLOIT_BONUS, "exploit_true_mean": EXPLOIT_Q},
           "linear_gaussian_theory": {
               "cov_true_student": 1.0, "var_teacher": round(1 / R_TQ ** 2, 4),
               "true_over_teacher_gain": round(R_TQ ** 2, 4),
               "note": "가우스 경우 선택된 후보의 실제 향상 / 교사로 잰 향상 = cov(q,S)/cov(T,S) = corr(T,q)^2 (학생 오차와 무관)"},
           "cases": {}}
    for case in ("A", "A0", "B", "B0"):
        res["cases"][case] = run_case(case, rng)
    res["seconds"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for case, rows in res["cases"].items():
        last = rows[-1]
        peak = max(rows, key=lambda r: r["gain"]["true"])
        print(case, "N=1024 gains", last["gain"], "| true gain peak at N =", peak["N"], peak["gain"]["true"],
              "| true/teacher", last["true_over_teacher_gain"])
    print("wrote", OUT.relative_to(ROOT), res["seconds"], "s")


if __name__ == "__main__":
    main()
