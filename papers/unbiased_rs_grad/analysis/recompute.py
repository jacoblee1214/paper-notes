"""표 1, 표 2, 본문 수치의 재계산과 닫힌 식 확인 (numpy, scipy, 1초 안).

V1  표 1: 분산 AUC 비(ZoBG/CFoBG, ZoBG/FoBG, CFoBG/FoBG)와 자릿수, 궤적 손실 차이
V2  표 2: 중앙값 차이와 사분위 범위 겹침, AoBG 열과 ZoBG 열의 일치, (가정을 둔) 근사 검정
V3  본문 닫힌 식: Heaviside 예(∇H_p = p), 합성 예 (H∘H)_p 대 H_p∘H_p의 비 22, κ_n, 불연속 위 상대 표준편차
V4  CFoBG/FoBG 분산비의 N 의존성: 1차원 3차 함수의 선행 차수 7/3 + 4/(N-1)와 그림 9 판독 값의 a + b/(N-1) 맞춤
V5  같은 계산량 비교: 값+기울기 한 번의 비용이 값 한 번의 c배일 때 ZoBG가 쓸 수 있는 표본으로 환산한 분산비
V6  그림 9 캡션의 "ZoBG는 10^3–10^4 표본이 필요" 환산 (그림 판독 값)
V7  σ 담금질 격자(그림 8 판독 값)와 본문의 "1에서 0.01"
V8  그림 3 본문 서술("ZoBG는 1e-2에 10^3 µs", "QFoBG는 1e-5에 몇 µs")과 판독 값
그림 판독 값은 analysis/figure_read_results.json(figure_read.py가 만듦)에서 읽는다.
실행: python3 analysis/recompute.py -> analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "figure_read_results.json").read_text(encoding="utf-8"))["summary"]

# 표 1 (v1 9쪽): 중앙 궤적 손실(무작위 시드 400개), 분산 AUC
T1 = {"Platformer": {"ZoBG": (9.29, 8.0e1), "FoBG": (100.7, 0.0), "CFoBG": (9.29, 8.0e1)},
      "Hopper": {"ZoBG": (0.085, 9.05), "FoBG": (0.055, 1.4e-3), "CFoBG": (0.056, 2.6e-3)},
      "Hopper land&jump": {"ZoBG": (0.153, 1.6e1), "FoBG": (0.107, 8.5e-4), "CFoBG": (0.105, 1.8e-3)}}
# 표 2 (v1 17쪽): 최종 비용 중앙값 [Q25, Q75], 시드 100개
T2 = {"Tennis": {"ZoBG": (3.211, 3.208, 3.213), "FoBG": (5.576, 5.576, 5.576), "AoBG": (3.211, 3.208, 3.213), "CFoBG": (3.211, 3.208, 3.213)},
      "Friction": {"ZoBG": (8.858, 8.855, 8.860), "FoBG": (9.081, 9.080, 9.086), "AoBG": (8.858, 8.855, 8.860), "CFoBG": (8.853, 8.850, 8.857)},
      "Pushing (soft; N=4)": {"ZoBG": (7.064, 7.060, 7.070), "FoBG": (7.028, 7.028, 7.028), "AoBG": (7.064, 7.060, 7.070), "CFoBG": (7.028, 7.028, 7.028)},
      "Pushing (soft; N=100)": {"ZoBG": (7.029, 7.029, 7.029), "FoBG": (7.028, 7.028, 7.028), "AoBG": (7.029, 7.029, 7.029), "CFoBG": (7.028, 7.028, 7.028)}}


def v1():
    out = {}
    for task, d in T1.items():
        z, f, c = d["ZoBG"][1], d["FoBG"][1], d["CFoBG"][1]
        r = {"loss": {k: v[0] for k, v in d.items()}, "auc": {k: v[1] for k, v in d.items()}}
        if c > 0 and f > 0:
            r["ZoBG_over_CFoBG"] = z / c
            r["ZoBG_over_FoBG"] = z / f
            r["CFoBG_over_FoBG"] = c / f
            r["orders_ZoBG_over_CFoBG"] = math.log10(z / c)
            r["orders_ZoBG_over_FoBG"] = math.log10(z / f)
            r["loss_rel_diff_CFoBG_vs_FoBG_percent"] = 100 * (d["CFoBG"][0] - d["FoBG"][0]) / d["FoBG"][0]
            r["loss_rel_diff_ZoBG_vs_CFoBG_percent"] = 100 * (d["ZoBG"][0] - d["CFoBG"][0]) / d["CFoBG"][0]
        else:
            r["ZoBG_over_CFoBG"] = z / c
            r["FoBG_loss_over_CFoBG_loss"] = d["FoBG"][0] / d["CFoBG"][0]
        out[task] = r
    return out


def v2():
    """중앙값 차이와 사분위 범위. 근사 검정은 '정규 분포, 시드 독립'을 가정한다(논문에 시드별 값이 없음)."""
    out = {}
    n = 100
    for task, d in T2.items():
        r = {}
        best = min(v[0] for v in d.values())
        r["best_median"] = best
        r["estimators_at_best"] = [k for k, v in d.items() if abs(v[0] - best) < 1e-12]
        r["AoBG_identical_to_ZoBG"] = d["AoBG"] == d["ZoBG"]
        r["CFoBG_identical_to_ZoBG"] = d["CFoBG"] == d["ZoBG"]
        r["CFoBG_identical_to_FoBG"] = d["CFoBG"] == d["FoBG"]
        z, c = d["ZoBG"], d["CFoBG"]
        r["CFoBG_minus_ZoBG"] = round(c[0] - z[0], 6)
        r["CFoBG_minus_ZoBG_percent"] = 100 * (c[0] - z[0]) / z[0]
        r["IQR_overlap_CFoBG_ZoBG"] = not (c[2] < z[1] or z[2] < c[1])
        sd_z, sd_c = (z[2] - z[1]) / 1.349, (c[2] - c[1]) / 1.349
        se = math.sqrt((1.2533 * sd_z) ** 2 / n + (1.2533 * sd_c) ** 2 / n)
        if se > 0:
            zstat = (c[0] - z[0]) / se
            r["approx_test_assuming_normal_independent"] = {"sd_ZoBG": sd_z, "sd_CFoBG": sd_c, "se_median_diff": se,
                                                            "z": zstat, "two_sided_p": float(2 * norm.sf(abs(zstat))),
                                                            "effect_in_sd": (c[0] - z[0]) / max(sd_z, sd_c)}
        out[task] = r
    return out


def v3():
    phi0 = 1 / math.sqrt(2 * math.pi)
    x, s = -2.0, 1.0
    hh = norm.cdf(x / s)
    hp_hp = norm.cdf(norm.cdf(x / s) / s)
    kappa = {n: n / 4 - 1 / (2 * math.pi) for n in (1, 2, 3, 6, 12)}
    rel_sd = {N: math.sqrt(2 * math.pi * kappa[1] / N) for N in (2, 4, 16, 100)}
    return {"heaviside_grad_at_0_sigma1": phi0, "composition_HH_p": hh, "composition_Hp_Hp": hp_hp, "composition_ratio": hp_hp / hh,
            "kappa_n": kappa, "relative_sd_at_jump_1d_sigma_to_0": rel_sd,
            "note_rel_sd": "1차원 순수 계단, σ→0에서 sqrt(Var)/|∇f_p| = sqrt((π/2 - 1)/N), σ와 무관"}


def v4():
    th = {N: 7 / 3 + 4 / (N - 1) for N in (2, 4, 8, 16, 32)}
    f9 = FIG["F9_fig9"]
    return {"theory_1d_cubic_CFoBG_over_FoBG": th,
            "fig9_jump": {"N": f9["fig9_jump"]["N"], "ratio": f9["fig9_jump"]["ratio_CFoBG_over_FoBG"],
                          "fit": f9["fig9_jump"]["fit_ratio_a_plus_b_over_Nm1"]},
            "fig9_land_jump": {"N": f9["fig9_land_jump"]["N"], "ratio": f9["fig9_land_jump"]["ratio_CFoBG_over_FoBG"],
                               "fit": f9["fig9_land_jump"]["fit_ratio_a_plus_b_over_Nm1"]},
            "general_formula": "Var(CFoBG) = [E‖β‖² + ((n+1) tr Σ_a + τ)/(N-1)] / N,  Var(FoBG_anti) = tr Σ_a / N"}


def v5():
    f9 = FIG["F9_fig9"]
    out = {}
    for k in ("fig9_jump", "fig9_land_jump"):
        N = f9[k]["N"]
        i4 = N.index(4.0)
        r = f9[k]["ratio_ZoBG_over_CFoBG"][i4]
        out[k] = {"var_ratio_ZoBG_over_CFoBG_N4": r, "equal_cost": {str(c): r / c for c in (1, 2, 3, 5)}}
    return out


def v6():
    f9 = FIG["F9_fig9"]
    return {k: {"ZoBG_pairs_to_match_CFoBG_N4": f9[k]["ZoBG_pairs_to_match_CFoBG_N4"],
                "ZoBG_pairs_to_match_FoBG_N4": f9[k]["ZoBG_pairs_to_match_FoBG_N4"],
                "function_evals_CFoBG_match": 2 * f9[k]["ZoBG_pairs_to_match_CFoBG_N4"]} for k in ("fig9_jump", "fig9_land_jump")}


def v7():
    f8 = FIG["F8_fig8_table1_auc"]["fig8_jump"]
    grid = f8["sigma_grid"]
    return {"sigma_grid_read": grid, "ratio": f8["sigma_ratio_between_levels"], "one_over_1p7": 1 / 1.7,
            "sigma_1_over_1p7_pow": [1 / 1.7 ** k for k in range(10)], "levels_from_1": f8["levels_to_reach_from_1"],
            "last_level": min(grid), "text_says": "annealed from 1 to 0.01"}


def v8():
    return FIG["F3_fig3"]


def main():
    res = {"V1_table1": v1(), "V2_table2": v2(), "V3_closed_forms": v3(), "V4_N_dependence": v4(), "V5_equal_cost": v5(),
           "V6_fig9_samples": v6(), "V7_sigma_grid": v7(), "V8_fig3": v8()}
    (HERE / "recompute_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res["V1_table1"], indent=1, ensure_ascii=False))
    print(json.dumps(res["V2_table2"], indent=1, ensure_ascii=False))
    print(json.dumps(res["V3_closed_forms"], indent=1, ensure_ascii=False))
    print(json.dumps(res["V4_N_dependence"], indent=1, ensure_ascii=False))
    print(json.dumps(res["V5_equal_cost"], indent=1, ensure_ascii=False))
    print(json.dumps(res["V6_fig9_samples"], indent=1, ensure_ascii=False))
    print(json.dumps(res["V7_sigma_grid"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
