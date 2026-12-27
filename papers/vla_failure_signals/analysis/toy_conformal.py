"""등각 띠의 오경보율과 하이퍼파라미터 선택 편향 toy (numpy, 수 초).

실행: python3 analysis/toy_conformal.py -> analysis/toy_conformal_results.json

A. 공식 코드(hns/evaluate.py prediction_band)의 띠 규칙을 그대로 옮겨, 보정 성공 궤적 수 C에 따라
   새 성공 궤적의 오경보율(어느 시점이든 s_t ≥ ζ_t인 비율)을 잰다.
   - code: 앞 30%로 평균·폭 함수, 나머지 70%의 최대 편차에 np.quantile(1 − α) (선형 보간)
   - conformal: 같은 띠에서 h만 ⌈(N2 + 1)(1 − α)⌉번째 순서 통계량으로 바꾼 것(그 순위가 N2를 넘으면 h = ∞)
   교환 가능성 아래 오경보 사건은 "D_test ≥ h"와 같으므로, 연속 점수라면 결과는 곡선 모양과 상관없이 N2와 규칙에만 달려 있다.
   해석 값(균등 분포 경우)과 몬테카를로(합성 곡선으로 전체 절차를 돈 값)를 함께 낸다.
B. 과제 이동: 보정은 본 과제 성공 궤적, 시험은 점수 평균이 Δ만큼 다른 새 과제 성공 궤적일 때의 오경보율.
C. 선택 편향: 후보 K개 가운데 시험 분할의 bACC 평균으로 고를 때, 고른 후보의 보고 값과 참값의 차이.
   후보 사이 평가 오차의 상관 ρ와 후보 참값의 퍼짐을 바꿔 본다(모형 가정).
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("toy_conformal_results.json")
SEED = 20261226
ALPHAS = [0.15, 0.20, 0.25]
# 보정 성공 궤적 수: 실로봇 본 과제 보정(12회 × 약 61%), VLABench 보정(35 × 40%), OpenVLA 보정(35 × 51%),
# 실로봇 새 과제용(36 × 61%), π0 보정(35 × 84%), VLABench·OpenVLA·π0 새 과제용(105 × 성공률)
C_LIST = [7, 14, 18, 22, 29, 42, 54, 88]


def band(success, alpha, rule):
    """success: (C, T). 공식 코드의 prediction_band와 같은 계산. rule = 'code' | 'conformal'"""
    n_fit = int(len(success) * 0.3)
    fitting, calib = success[:n_fit], success[n_fit:]
    center = fitting.mean(0)
    resid = np.abs(fitting - center)
    maximum = resid.max(1)
    rank = min(int(np.ceil((n_fit + 1) * (1 - alpha))), n_fit)
    cutoff = np.sort(maximum)[rank - 1]
    scale = resid[maximum <= cutoff].max(0) + 1e-8
    nonconf = ((calib - center) / scale).max(1)
    if rule == "code":
        width = np.quantile(nonconf, 1 - alpha)
    else:
        n2 = len(nonconf)
        k = int(np.ceil((n2 + 1) * (1 - alpha)))
        width = np.inf if k > n2 else np.sort(nonconf)[k - 1]
    return center + width * scale


def analytic_fa(n2, alpha, rule):
    """교환 가능, 연속 점수. code 규칙은 순서 통계량 j와 j+1 사이 보간이라 오경보율이 [1 − (j+1)/(n2+1), 1 − j/(n2+1)] 안.
    균등 분포 점수면 선형 보간 값이 정확하다."""
    if rule == "conformal":
        k = math.ceil((n2 + 1) * (1 - alpha))
        return {"fa": 0.0 if k > n2 else 1 - k / (n2 + 1)}
    pos = (n2 - 1) * (1 - alpha)
    j = int(math.floor(pos)) + 1  # 1부터 세는 순위
    f = pos - math.floor(pos)
    lo = 1 - min(j + 1, n2) / (n2 + 1)
    hi = 1 - j / (n2 + 1)
    uni = 1 - ((1 - f) * j + f * min(j + 1, n2)) / (n2 + 1)
    return {"fa_uniform": uni, "fa_range": [lo, hi]}


def curves(rng, n, T=40, shift=0.0):
    """성공 궤적의 실패 점수 곡선: 낮은 기저 + 부드러운 잡음 + 가끔 일시적 혹(머뭇거림)"""
    t = np.linspace(0, 1, T)
    base = 0.08 + 0.06 * np.sin(np.pi * t)
    z = rng.normal(size=(n, T))
    smooth = np.zeros_like(z)
    for i in range(T):
        smooth[:, i] = (0.7 * smooth[:, i - 1] if i else 0) + 0.3 * z[:, i]
    bump = np.zeros((n, T))
    has = rng.random(n) < 0.3
    loc = rng.integers(5, T - 5, n)
    for k in np.where(has)[0]:
        bump[k, loc[k]:loc[k] + 3] = rng.uniform(0.05, 0.2)
    return base + 0.05 * smooth + bump + shift


def part_a(rng, trials=3000):
    out = []
    for C in C_LIST:
        n2 = C - int(C * 0.3)
        for alpha in ALPHAS:
            row = {"C": C, "N1": int(C * 0.3), "N2": n2, "alpha": alpha}
            for rule in ("code", "conformal"):
                row[rule + "_analytic"] = analytic_fa(n2, alpha, rule)
                fa = 0
                for _ in range(trials):
                    s = curves(rng, C + 1)
                    b = band(s[:C], alpha, rule)
                    fa += bool((s[C] >= b).any())
                row[rule + "_mc"] = fa / trials
            out.append(row)
    summary = {}
    for C in C_LIST:
        rows = [r for r in out if r["C"] == C]
        summary[str(C)] = {"mean_alpha": float(np.mean(ALPHAS)),
                           "code_mc_mean_fa": round(float(np.mean([r["code_mc"] for r in rows])), 4),
                           "conformal_mc_mean_fa": round(float(np.mean([r["conformal_mc"] for r in rows])), 4),
                           "code_uniform_mean_fa": round(float(np.mean([r["code_analytic"]["fa_uniform"] for r in rows])), 4)}
    return {"trials_per_cell": trials, "rows": out, "summary": summary}


def part_b(rng, trials=1500, C=54):
    out = []
    for shift in [-0.04, -0.02, 0.0, 0.02, 0.04, 0.08]:
        fa = {"code": 0, "conformal": 0}
        for _ in range(trials):
            cal = curves(rng, C)
            test = curves(rng, 20, shift=shift)
            for rule in fa:
                b = band(cal, 0.2, rule)
                fa[rule] += float((test >= b).any(1).mean())
        out.append({"shift": shift, "alpha": 0.2, "C": C,
                    "code_fa": round(fa["code"] / trials, 4), "conformal_fa": round(fa["conformal"] / trials, 4)})
    return {"trials": trials, "test_per_trial": 20, "note": "점수 단위 이동(성공 점수 평균 약 0.1, 잡음 폭 약 0.05)", "rows": out}


def part_c(rng, reps=4000):
    # 한 시드에서 seen·unseen bACC 평균의 평가 오차: OpenVLA 분할(105, 150회)·bACC 0.85의 이항 SE를 평균한 값
    se_seen = 0.5 * math.sqrt(2 * 0.85 * 0.15 / 52)
    se_unseen = 0.5 * math.sqrt(2 * 0.85 * 0.15 / 75)
    se = 0.5 * math.sqrt(se_seen ** 2 + se_unseen ** 2)
    out = []
    for K in (25, 125, 625):
        for rho in (0.0, 0.5, 0.8, 0.95):
            for spread in (0.0, 0.02):
                mu = rng.normal(0.80, spread, size=(reps, K)) if spread else np.full((reps, K), 0.80)
                shared = rng.normal(0, se * math.sqrt(rho), size=(reps, 1))
                own = rng.normal(0, se * math.sqrt(1 - rho), size=(reps, K))
                obs = mu + shared + own
                pick = obs.argmax(1)
                idx = np.arange(reps)
                bias = obs[idx, pick] - mu[idx, pick]
                regret = mu.max(1) - mu[idx, pick]
                out.append({"K": K, "rho": rho, "true_spread": spread,
                            "reported_minus_true_mean": round(float(bias.mean()), 4),
                            "reported_minus_true_mean_given_shared_removed": round(float((bias - shared[:, 0]).mean()), 4),
                            "regret_mean": round(float(regret.mean()), 4)})
    return {"reps": reps, "se_mean_bacc_one_seed": round(se, 4), "rows": out,
            "note": "공식 코드의 정책별 격자는 5 × 5 × 5 × 5 = 625개, 공통 격자는 3 × 5 × 5 × 4 × 4 × 3 × 5 = 18,000개"}


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "alphas": ALPHAS, "part_a_false_alarm": part_a(rng),
           "part_b_task_shift": part_b(rng), "part_c_selection_bias": part_c(rng)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for C, s in res["part_a_false_alarm"]["summary"].items():
        print("C", C, s)
    for r in res["part_b_task_shift"]["rows"]:
        print(r)
    for r in res["part_c_selection_bias"]["rows"]:
        if r["true_spread"] == 0.0:
            print(r)


if __name__ == "__main__":
    main()
