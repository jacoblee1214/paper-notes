"""VHyDRO (arXiv:2605.16398 v1) 표·본문 수치 재계산 V1-V14.

논문 표 값을 그대로 옮겨 적고(아래 dict), 표 사이 일치, 평균, 지표 사이 산술 관계, Welch 검정과 Holm 보정을 계산한다.
결과: analysis/recompute_results.json
실행: python3 analysis/recompute.py   (numpy, scipy; 1초 안)
시행 수: 표 6-12 캡션의 "twenty seeds"를 따라 칸마다 n = 20으로 둔다(가정은 각 항목의 note에 적음).
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
METRICS1 = ["ESS/N", "RelWVar", "EmpRelVar", "NLL", "ECE", "Cov90"]
HIGHER1 = {"ESS/N": True, "RelWVar": False, "EmpRelVar": False, "NLL": False, "ECE": False, "Cov90": True}
METHODS1 = ["full", "high", "lam0", "smooth"]  # 표 6/7 이름: VHyDRO full, VHyDRO high λ, VHyDRO λ=0, Smooth latent
NAME1 = {"full": "VHyDRO-adaptive (표 6 'VHyDRO full')", "high": "VHyDRO-conservative (표 6 'high λ')",
         "lam0": "VHyDRO-no-support (표 6 'λ = 0')", "smooth": "Smooth latent"}


def parse_sweep(txt):
    out = {}
    for line in txt.strip().splitlines():
        f = line.split()
        occ, m = float(f[0]), f[1]
        vals = [tuple(float(x) for x in v.split("±")) for v in f[2:]]
        out[(occ, m)] = {k: {"mean": a, "sem": b} for k, (a, b) in zip(METRICS1, vals)}
    return out


# 표 6: Contact-style 가림 스윕 (평균 ± SEM, 20 시드)
T6 = parse_sweep("""
0.00 full 0.018±0.000 56.407±0.060 0.881±0.001 1.833±0.119 0.625±0.001 0.162±0.001
0.00 high 0.046±0.001 29.642±0.544 0.463±0.009 0.071±0.014 0.271±0.006 0.591±0.007
0.00 lam0 0.057±0.001 25.858±0.594 0.404±0.009 0.098±0.066 0.231±0.007 0.638±0.008
0.00 smooth 0.057±0.001 26.808±0.240 0.419±0.004 1.193±0.064 0.247±0.002 0.619±0.003
0.25 full 0.020±0.000 53.675±0.088 0.839±0.001 1.427±0.098 0.577±0.002 0.222±0.002
0.25 high 0.042±0.001 32.223±0.557 0.503±0.009 0.213±0.013 0.303±0.006 0.553±0.007
0.25 lam0 0.054±0.001 27.275±0.658 0.426±0.010 0.275±0.070 0.258±0.007 0.607±0.009
0.25 smooth 0.054±0.001 27.986±0.264 0.437±0.004 0.999±0.039 0.270±0.002 0.593±0.002
0.50 full 0.025±0.000 46.771±0.167 0.731±0.003 0.936±0.068 0.468±0.002 0.352±0.003
0.50 high 0.032±0.001 40.113±0.426 0.627±0.007 0.551±0.014 0.399±0.004 0.437±0.005
0.50 lam0 0.045±0.001 31.287±0.752 0.489±0.012 1.103±0.062 0.369±0.008 0.476±0.010
0.50 smooth 0.047±0.000 30.804±0.259 0.481±0.004 1.434±0.023 0.374±0.002 0.470±0.002
0.75 full 0.044±0.000 31.086±0.142 0.486±0.002 0.377±0.027 0.264±0.002 0.595±0.002
0.75 high 0.056±0.000 33.022±0.058 0.516±0.001 0.410±0.020 0.298±0.001 0.555±0.001
0.75 lam0 0.042±0.002 33.068±0.957 0.517±0.015 4.299±0.069 0.443±0.009 0.387±0.011
0.75 smooth 0.046±0.000 31.015±0.211 0.485±0.003 4.016±0.030 0.442±0.002 0.389±0.002
0.90 full 0.059±0.000 21.057±0.020 0.329±0.000 0.186±0.019 0.152±0.001 0.727±0.001
0.90 high 0.141±0.001 15.851±0.107 0.248±0.002 0.161±0.023 0.125±0.001 0.756±0.001
0.90 lam0 0.042±0.002 33.195±1.128 0.519±0.018 11.286±0.151 0.467±0.010 0.358±0.012
0.90 smooth 0.047±0.001 30.366±0.290 0.474±0.005 9.660±0.098 0.469±0.001 0.356±0.001
""")

# 표 7: Sawyer/BridgeData-style 가림 스윕
T7 = parse_sweep("""
0.00 full 0.019±0.000 54.593±0.200 0.853±0.003 1.945±0.065 0.596±0.003 0.198±0.003
0.00 high 0.052±0.001 26.870±0.594 0.420±0.009 -0.086±0.028 0.244±0.006 0.624±0.008
0.00 lam0 0.067±0.002 22.779±0.494 0.356±0.008 -0.115±0.017 0.201±0.005 0.674±0.006
0.00 smooth 0.065±0.000 24.502±0.143 0.383±0.002 0.328±0.028 0.224±0.001 0.646±0.002
0.25 full 0.022±0.000 51.286±0.282 0.801±0.004 1.595±0.064 0.540±0.003 0.266±0.004
0.25 high 0.049±0.001 28.631±0.626 0.447±0.010 0.026±0.028 0.264±0.007 0.600±0.008
0.25 lam0 0.064±0.002 23.852±0.547 0.373±0.009 0.013±0.024 0.222±0.005 0.650±0.006
0.25 smooth 0.062±0.000 25.418±0.136 0.397±0.002 0.370±0.025 0.241±0.001 0.627±0.001
0.50 full 0.028±0.000 43.903±0.319 0.686±0.005 1.067±0.052 0.430±0.004 0.398±0.005
0.50 high 0.037±0.001 36.249±0.389 0.566±0.006 0.354±0.029 0.355±0.002 0.490±0.003
0.50 lam0 0.051±0.001 28.336±0.535 0.443±0.008 0.707±0.029 0.335±0.004 0.517±0.005
0.50 smooth 0.053±0.000 28.455±0.161 0.445±0.003 0.949±0.019 0.343±0.001 0.508±0.001
0.75 full 0.047±0.000 29.046±0.233 0.454±0.004 0.646±0.123 0.242±0.002 0.621±0.002
0.75 high 0.062±0.001 30.229±0.163 0.472±0.003 0.309±0.020 0.267±0.002 0.591±0.002
0.75 lam0 0.047±0.001 30.110±0.511 0.470±0.008 3.426±0.054 0.414±0.003 0.422±0.003
0.75 smooth 0.051±0.000 28.715±0.037 0.449±0.001 3.246±0.027 0.413±0.002 0.423±0.002
0.90 full 0.060±0.000 20.432±0.043 0.319±0.001 0.369±0.097 0.147±0.000 0.732±0.001
0.90 high 0.151±0.002 14.355±0.071 0.224±0.001 0.074±0.019 0.111±0.001 0.772±0.001
0.90 lam0 0.046±0.001 30.205±0.325 0.472±0.005 9.401±0.067 0.435±0.002 0.397±0.003
0.90 smooth 0.052±0.000 28.050±0.120 0.438±0.002 8.095±0.016 0.440±0.004 0.391±0.004
""")

# 표 1 (본문): 90% 가림
T1 = {
    "Contact": {"high": [0.141, 15.851, 0.248, 0.161, 0.125, 0.756], "full": [0.059, 21.057, 0.329, 0.186, 0.152, 0.727],
                "smooth": [0.047, 30.366, 0.474, 9.660, 0.469, 0.356], "lam0": [0.042, 33.195, 0.519, 11.286, 0.467, 0.358]},
    "Sawyer": {"high": [0.151, 14.355, 0.224, 0.074, 0.111, 0.772], "full": [0.060, 20.432, 0.319, 0.369, 0.147, 0.732],
               "smooth": [0.052, 28.050, 0.438, 8.095, 0.440, 0.391], "lam0": [0.046, 30.205, 0.472, 9.401, 0.435, 0.397]},
}


def parse_task(txt):
    out = {}
    for line in txt.strip().splitlines():
        f = line.split()
        out[(f[0], f[1])] = dict(zip(METRICS1, [float(x) for x in f[2:]]))
    return out


# 표 8, 9: 90% 가림 과제별 평균(20 시드)
T8 = parse_task("""
PickCube full 0.059 21.140 0.330 0.162 0.154 0.724
PickCube high 0.141 15.883 0.248 0.167 0.125 0.756
PickCube lam0 0.041 33.337 0.521 11.444 0.468 0.357
PickCube smooth 0.047 30.444 0.476 9.712 0.469 0.356
PokeCube full 0.060 21.027 0.329 0.168 0.150 0.728
PokeCube high 0.141 15.881 0.248 0.148 0.125 0.756
PokeCube lam0 0.042 33.164 0.518 11.189 0.467 0.359
PokeCube smooth 0.047 30.374 0.475 9.644 0.469 0.356
PullCube full 0.059 21.087 0.329 0.158 0.152 0.727
PullCube high 0.142 15.763 0.246 0.161 0.125 0.756
PullCube lam0 0.042 33.179 0.518 11.262 0.466 0.358
PullCube smooth 0.047 30.345 0.474 9.620 0.469 0.356
PushCube full 0.060 20.971 0.328 0.255 0.151 0.727
PushCube high 0.141 15.874 0.248 0.167 0.124 0.758
PushCube lam0 0.042 33.106 0.517 11.246 0.467 0.358
PushCube smooth 0.048 30.292 0.473 9.662 0.468 0.356
""")
T9 = parse_task("""
BridgeDataOcclusion full 0.058 21.814 0.341 0.351 0.156 0.719
BridgeDataOcclusion high 0.130 17.182 0.268 0.312 0.138 0.743
BridgeDataOcclusion lam0 0.046 30.752 0.481 10.950 0.448 0.381
BridgeDataOcclusion smooth 0.051 28.568 0.446 9.765 0.452 0.376
SawyerLaundryLayout full 0.061 20.154 0.315 0.297 0.144 0.736
SawyerLaundryLayout high 0.152 14.085 0.220 0.050 0.107 0.777
SawyerLaundryLayout lam0 0.048 29.461 0.460 8.683 0.425 0.408
SawyerLaundryLayout smooth 0.054 27.525 0.430 7.489 0.436 0.396
SawyerObjectSearch full 0.060 20.577 0.322 0.308 0.145 0.734
SawyerObjectSearch high 0.143 15.027 0.235 0.109 0.116 0.766
SawyerObjectSearch lam0 0.046 30.422 0.475 9.918 0.440 0.390
SawyerObjectSearch smooth 0.052 28.425 0.444 8.752 0.447 0.383
SawyerTowerCreation full 0.062 19.372 0.303 0.527 0.143 0.739
SawyerTowerCreation high 0.177 11.585 0.181 -0.141 0.089 0.798
SawyerTowerCreation lam0 0.046 30.244 0.473 8.253 0.429 0.404
SawyerTowerCreation smooth 0.053 27.689 0.433 6.598 0.427 0.406
""")

METRICS2 = ["ModeF1", "ARI", "CPF1", "Purity"]


def parse_seg(txt, with_task=True):
    out = {}
    for line in txt.strip().splitlines():
        f = line.split()
        key = (f[0], f[1]) if with_task else f[0]
        vals = f[2:] if with_task else f[1:]
        out[key] = {k: dict(zip(["mean", "sem"], [float(x) for x in v.split("±")])) for k, v in zip(METRICS2, vals)}
    return out


# 표 2 (ManiSkill 합계), 표 10 (과제별), 표 11 (Sawyer 합계), 표 12 (과제별)
T2 = parse_seg("""
VHyDRO 0.724±0.026 0.647±0.019 0.652±0.019 0.919±0.007
no_support 0.612±0.014 0.465±0.018 0.433±0.018 0.915±0.005
HMM 0.675±0.033 0.490±0.032 0.527±0.028 0.890±0.005
no_mode 0.221±0.002 0.000±0.000 0.000±0.000 0.496±0.006
""", with_task=False)
T10 = parse_seg("""
PushCube VHyDRO 0.810±0.004 0.714±0.015 0.716±0.007 0.915±0.002
PushCube no_support 0.635±0.040 0.536±0.023 0.371±0.028 0.901±0.008
PushCube HMM 0.828±0.008 0.647±0.054 0.664±0.016 0.907±0.013
PushCube no_mode 0.218±0.002 0.000±0.000 0.000±0.000 0.485±0.006
PokeCube VHyDRO 0.583±0.006 0.599±0.014 0.557±0.013 0.886±0.001
PokeCube no_support 0.558±0.007 0.398±0.016 0.420±0.029 0.914±0.007
PokeCube HMM 0.523±0.008 0.403±0.018 0.409±0.006 0.897±0.004
PokeCube no_mode 0.229±0.001 0.000±0.000 0.000±0.000 0.524±0.005
PullCubeTool VHyDRO 0.770±0.002 0.697±0.006 0.698±0.002 0.942±0.001
PullCubeTool no_support 0.648±0.006 0.495±0.021 0.509±0.001 0.915±0.008
PullCubeTool HMM 0.672±0.009 0.488±0.003 0.530±0.022 0.876±0.006
PullCubeTool no_mode 0.217±0.002 0.000±0.000 0.000±0.000 0.482±0.005
PegInsertionSide VHyDRO 0.732±0.003 0.578±0.009 0.637±0.002 0.934±0.000
PegInsertionSide no_support 0.607±0.022 0.430±0.012 0.431±0.026 0.932±0.009
PegInsertionSide HMM 0.678±0.006 0.422±0.013 0.504±0.005 0.879±0.002
PegInsertionSide no_mode 0.220±0.003 0.000±0.000 0.000±0.000 0.494±0.011
""")
T11 = parse_seg("""
VHyDRO 0.708±0.003 0.560±0.008 0.706±0.004 0.918±0.002
no_support 0.535±0.009 0.171±0.010 0.389±0.004 0.920±0.003
HMM 0.470±0.005 0.174±0.004 0.348±0.003 0.882±0.001
no_mode 0.222±0.001 0.000±0.000 0.000±0.000 0.498±0.003
""", with_task=False)
T12 = parse_seg("""
SawyerTowerCreation VHyDRO 0.697±0.001 0.528±0.004 0.697±0.009 0.908±0.001
SawyerTowerCreation no_support 0.516±0.009 0.165±0.024 0.398±0.002 0.917±0.009
SawyerTowerCreation HMM 0.448±0.014 0.193±0.006 0.363±0.001 0.880±0.002
SawyerTowerCreation no_mode 0.221±0.002 0.000±0.000 0.000±0.000 0.495±0.005
SawyerLaundryLayout VHyDRO 0.724±0.005 0.592±0.014 0.722±0.009 0.928±0.002
SawyerLaundryLayout no_support 0.579±0.009 0.187±0.024 0.403±0.011 0.922±0.005
SawyerLaundryLayout HMM 0.489±0.001 0.161±0.002 0.346±0.003 0.881±0.003
SawyerLaundryLayout no_mode 0.222±0.000 0.000±0.000 0.000±0.000 0.499±0.001
BridgeDataOcclusion VHyDRO 0.707±0.001 0.558±0.007 0.705±0.004 0.919±0.001
BridgeDataOcclusion no_support 0.513±0.001 0.192±0.003 0.381±0.000 0.930±0.002
BridgeDataOcclusion HMM 0.472±0.001 0.177±0.003 0.350±0.001 0.886±0.001
BridgeDataOcclusion no_mode 0.220±0.001 0.000±0.000 0.000±0.000 0.492±0.005
SawyerObjectSearch VHyDRO 0.704±0.000 0.563±0.008 0.700±0.004 0.915±0.002
SawyerObjectSearch no_support 0.530±0.010 0.139±0.018 0.375±0.005 0.912±0.007
SawyerObjectSearch HMM 0.470±0.003 0.165±0.003 0.335±0.003 0.881±0.002
SawyerObjectSearch no_mode 0.224±0.003 0.000±0.000 0.000±0.000 0.505±0.009
""")

# 표 3 = 표 13 (평균 ± 표준편차, 4계 × 20 시드)
T13 = {"VHyDRO": {"SupportF1": (0.978, 0.042), "RelCoef": (0.006, 0.010), "NRMSE": (0.001, 0.001), "PhysConst": (0.001, 0.001)},
       "no_mode": {"SupportF1": (0.713, 0.039), "RelCoef": (1.087, 0.330), "NRMSE": (0.287, 0.196), "PhysConst": (0.188, 0.234)},
       "no_sparsity": {"SupportF1": (0.771, 0.073), "RelCoef": (0.851, 0.559), "NRMSE": (0.043, 0.043), "PhysConst": (0.014, 0.008)},
       "no_pH": {"NRMSE": (0.031, 0.015)}}

# 표 14 (부록 실험 4)
T14 = {"PegInsertionSide": [0.246, 0.857, 29.643, 18.786, 0.295, 0.705, 0.705],
       "PickCube": [0.493, 2.452, 11.638, -0.813, 0.516, 0.484, 0.484],
       "PushCube": [0.502, 1.658, 11.171, 1.179, 0.637, 0.196, 0.308],
       "StackCube": [0.460, 3.210, 20.038, 6.828, 0.603, 0.397, 0.397]}
T14_COLS = ["RMSE", "EnergyDrift", "Return", "SafeReturn", "PredRisk", "RiskGap", "ECE"]


def welch(m1, s1, m2, s2, n=20):
    """평균과 SEM으로 Welch t 검정(양측). SEM이 둘 다 0이면 표기 정밀도(0.0005)를 SEM으로 둔다."""
    s1 = s1 if s1 > 0 else 0.0005
    s2 = s2 if s2 > 0 else 0.0005
    se = math.sqrt(s1 ** 2 + s2 ** 2)
    t = (m1 - m2) / se
    df = se ** 4 / (s1 ** 4 / (n - 1) + s2 ** 4 / (n - 1))
    return {"diff": round(m1 - m2, 4), "t": round(t, 2), "df": round(df, 1), "p": float(2 * stats.t.sf(abs(t), df))}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def main():
    R = {"meta": {"paper": "arXiv:2605.16398 v1", "n_assumed_per_cell": 20,
                  "note": "표 값은 원문 표를 옮겨 적은 것. Welch 검정은 표의 SEM과 칸당 20 시드 가정으로 계산."}}

    # V1 표 1 = 표 6/7의 90% 행, 이름 대응
    v1 = {"name_map": NAME1, "max_abs_diff": {}}
    for fam, T in (("Contact", T6), ("Sawyer", T7)):
        d = max(abs(T1[fam][m][j] - T[(0.9, m)][k]["mean"]) for m in METHODS1 for j, k in enumerate(METRICS1))
        v1["max_abs_diff"][fam] = d
    v1["intro_headline"] = {"Contact_ESS": [T6[(0.9, "lam0")]["ESS/N"]["mean"], T6[(0.9, "high")]["ESS/N"]["mean"]],
                            "Sawyer_ESS": [T7[(0.9, "lam0")]["ESS/N"]["mean"], T7[(0.9, "high")]["ESS/N"]["mean"]],
                            "Contact_NLL": [T6[(0.9, "lam0")]["NLL"]["mean"], T6[(0.9, "high")]["NLL"]["mean"]],
                            "Sawyer_NLL": [T7[(0.9, "lam0")]["NLL"]["mean"], T7[(0.9, "high")]["NLL"]["mean"]]}
    R["V1_table1_vs_sweep"] = v1

    # V2 과제별 평균(표 8/9) → 표 6/7 90% 행
    v2 = {}
    for fam, TT, T in (("Contact", T8, T6), ("Sawyer", T9, T7)):
        tasks = sorted({k[0] for k in TT})
        rows = []
        for m in METHODS1:
            for k in METRICS1:
                vals = [TT[(t, m)][k] for t in tasks]
                mean = float(np.mean(vals))
                rep = T[(0.9, m)][k]["mean"]
                rows.append({"method": m, "metric": k, "task_mean": round(mean, 5), "reported": rep,
                             "diff": round(rep - mean, 5), "beyond_rounding": abs(rep - mean) > 0.0011,
                             "between_task_sd": round(float(np.std(vals, ddof=1)), 5),
                             "reported_sem": T[(0.9, m)][k]["sem"]})
        v2[fam] = {"tasks": tasks, "rows": rows,
                   "n_beyond_rounding": sum(r["beyond_rounding"] for r in rows),
                   "largest": sorted(rows, key=lambda r: -abs(r["diff"]))[:5]}
    # 과제별 NLL: adaptive가 conservative보다 낮은 과제
    v2["Contact"]["nll_full_below_high_tasks"] = [t for t in v2["Contact"]["tasks"] if T8[(t, "full")]["NLL"] < T8[(t, "high")]["NLL"]]
    v2["Sawyer"]["nll_full_below_high_tasks"] = [t for t in v2["Sawyer"]["tasks"] if T9[(t, "full")]["NLL"] < T9[(t, "high")]["NLL"]]
    R["V2_task_means"] = v2

    # V3 경험 상대분산 / 상대 가중분산 = 1/N 관계
    ratios = []
    for T in (T6, T7):
        for key, row in T.items():
            ratios.append(row["RelWVar"]["mean"] / row["EmpRelVar"]["mean"])
    for TT in (T8, T9):
        for key, row in TT.items():
            ratios.append(row["RelWVar"] / row["EmpRelVar"])
    ratios = np.array(ratios)
    # 표기 반올림(0.0005)만으로 생기는 비의 범위
    R["V3_emp_over_relw"] = {"n_rows": int(len(ratios)), "implied_N_min": float(ratios.min()), "implied_N_max": float(ratios.max()),
                             "implied_N_median": float(np.median(ratios)),
                             "max_abs_dev_from_64_of_emp": float(max(abs(r["EmpRelVar"]["mean"] - r["RelWVar"]["mean"] / 64)
                                                                     for T in (T6, T7) for r in T.values())),
                             "note": "모든 행에서 Emp. rel-var = Rel. w-var / 64 (표기 반올림 안). 두 열은 독립 측정이 아니라 N = 64 입자의 식 Var(Z^)/Z^2 = CV^2/N로 이어진 값일 가능성"}

    # V4 ESS/N 와 1/(1+상대 가중분산) (젠센: 평균 ESS/N ≥ 1/(1+평균 CV²)이면 일관)
    v4 = []
    for fam, T in (("Contact", T6), ("Sawyer", T7)):
        for (occ, m), row in T.items():
            e = row["ESS/N"]["mean"]
            lb = 1 / (1 + row["RelWVar"]["mean"])
            v4.append({"fam": fam, "occ": occ, "method": m, "ESS": e, "inv_1p_relw": round(lb, 4), "ratio": round(e / lb, 3)})
    R["V4_ess_vs_relw"] = {"rows": v4, "min_ratio": min(r["ratio"] for r in v4), "max_ratio": max(r["ratio"] for r in v4),
                           "high_0.9": [r for r in v4 if r["occ"] == 0.9 and r["method"] == "high"]}

    # V5 가림별 순위: 기본 방법(adaptive)이 어느 지표에서 꼴찌/1등인가
    v5 = {}
    for fam, T in (("Contact", T6), ("Sawyer", T7)):
        per = {}
        for occ in (0.0, 0.25, 0.5, 0.75, 0.9):
            worst, best = [], []
            for k in METRICS1:
                vals = {m: T[(occ, m)][k]["mean"] for m in METHODS1}
                order = sorted(vals, key=lambda m: -vals[m] if HIGHER1[k] else vals[m])
                if order[0] == "full":
                    best.append(k)
                if order[-1] == "full":
                    worst.append(k)
            per[str(occ)] = {"adaptive_best": best, "adaptive_worst": worst}
        v5[fam] = per
    v5["text_claims"] = {"main_text": "Appendix A.1 shows that low-occlusion coverage can be sharper for adaptive support mixing",
                         "appendix": "At 0-25% occlusion, it under-covers: Cov90 is 0.162-0.222 (Contact), 0.198-0.266 (Sawyer)",
                         "check_cov90_range": {"Contact": [T6[(0.0, "full")]["Cov90"]["mean"], T6[(0.25, "full")]["Cov90"]["mean"]],
                                               "Sawyer": [T7[(0.0, "full")]["Cov90"]["mean"], T7[(0.25, "full")]["Cov90"]["mean"]]}}
    # 같은 Q, P라면 ESS_λ ≥ (1-λ) ESS_0 (점근) → λ ≥ 1 - ESS_full/ESS_lam0 이 필요
    v5["implied_lambda_if_same_QP"] = {fam: {str(occ): round(1 - T[(occ, "full")]["ESS/N"]["mean"] / T[(occ, "lam0")]["ESS/N"]["mean"], 3)
                                             for occ in (0.0, 0.25, 0.5, 0.75, 0.9)} for fam, T in (("Contact", T6), ("Sawyer", T7))}
    R["V5_low_occlusion"] = v5

    # V6 90% 가림 Welch 검정(표 6/7 SEM, n = 20 가정) + Holm
    v6 = []
    for fam, T in (("Contact", T6), ("Sawyer", T7)):
        for a, b in (("high", "lam0"), ("full", "lam0"), ("high", "full"), ("full", "smooth")):
            for k in METRICS1:
                ra, rb = T[(0.9, a)][k], T[(0.9, b)][k]
                w = welch(ra["mean"], ra["sem"], rb["mean"], rb["sem"])
                v6.append({"fam": fam, "a": a, "b": b, "metric": k, **w})
    adj = holm([r["p"] for r in v6])
    for r, h in zip(v6, adj):
        r["holm"] = h
    R["V6_occ90_tests"] = {"rows": v6, "n_tests": len(v6), "n_holm_lt_0.05": int(sum(h < 0.05 for h in adj)),
                           "nonsig": [r for r in v6 if r["holm"] >= 0.05]}
    # 0% 가림에서 λ=0 대 adaptive
    v6b = []
    for fam, T in (("Contact", T6), ("Sawyer", T7)):
        for k in METRICS1:
            ra, rb = T[(0.0, "lam0")][k], T[(0.0, "full")][k]
            v6b.append({"fam": fam, "metric": k, **welch(ra["mean"], ra["sem"], rb["mean"], rb["sem"])})
    R["V6b_occ0_lam0_vs_adaptive"] = v6b

    # V7 과제 사이 퍼짐: 표 8/9의 과제 평균 SD 와 표 6/7 SEM
    v7 = {}
    for fam, TT, T in (("Contact", T8, T6), ("Sawyer", T9, T7)):
        tasks = sorted({k[0] for k in TT})
        rows = []
        for m in METHODS1:
            for k in ("ESS/N", "NLL", "Cov90"):
                vals = [TT[(t, m)][k] for t in tasks]
                rows.append({"method": m, "metric": k, "values": vals, "range": round(max(vals) - min(vals), 4),
                             "sd_between_tasks": round(float(np.std(vals, ddof=1)), 4), "sem_reported": T[(0.9, m)][k]["sem"]})
        v7[fam] = rows
    R["V7_between_task_spread"] = v7

    # V8 표 2 = 표 10 과제 평균, 합계 SEM의 출처 가설
    v8 = {"rows": []}
    for m in ("VHyDRO", "no_support", "HMM", "no_mode"):
        for k in METRICS2:
            vals = np.array([T10[(t, m)][k]["mean"] for t in ("PushCube", "PokeCube", "PullCubeTool", "PegInsertionSide")])
            sems = np.array([T10[(t, m)][k]["sem"] for t in ("PushCube", "PokeCube", "PullCubeTool", "PegInsertionSide")])
            within_var = np.mean((sems * math.sqrt(20)) ** 2) * 19 / 20
            pooled80 = math.sqrt((within_var + np.var(vals)) * 80 / 79)  # 80칸(4과제 × 20 시드) 전체의 표준편차
            v8["rows"].append({"method": m, "metric": k, "task_mean": round(float(vals.mean()), 4), "reported": T2[m][k]["mean"],
                               "reported_sem": T2[m][k]["sem"],
                               "sem_4tasks": round(float(vals.std(ddof=1) / 2), 4),
                               "sem_pooled80": round(pooled80 / math.sqrt(80), 4),
                               "sem_of_seed_means": round(float(math.sqrt(np.sum(sems ** 2)) / 4), 4)})
    v8["max_mean_diff"] = max(abs(r["task_mean"] - r["reported"]) for r in v8["rows"])
    R["V8_table2_vs_table10"] = v8

    v9 = {"rows": []}
    tasks12 = ("SawyerTowerCreation", "SawyerLaundryLayout", "BridgeDataOcclusion", "SawyerObjectSearch")
    for m in ("VHyDRO", "no_support", "HMM", "no_mode"):
        for k in METRICS2:
            vals = np.array([T12[(t, m)][k]["mean"] for t in tasks12])
            v9["rows"].append({"method": m, "metric": k, "task_mean": round(float(vals.mean()), 4), "reported": T11[m][k]["mean"],
                               "reported_sem": T11[m][k]["sem"], "sem_4tasks": round(float(vals.std(ddof=1) / 2), 4)})
    v9["max_mean_diff"] = max(abs(r["task_mean"] - r["reported"]) for r in v9["rows"])
    v9["purity_winner_table11"] = max(("VHyDRO", "no_support", "HMM", "no_mode"), key=lambda m: T11[m]["Purity"]["mean"])
    v9["purity_per_task_winner"] = {t: max(("VHyDRO", "no_support", "HMM"), key=lambda m: T12[(t, m)]["Purity"]["mean"]) for t in tasks12}
    v9["purity_per_task_winner_table10"] = {t: max(("VHyDRO", "no_support", "HMM"), key=lambda m: T10[(t, m)]["Purity"]["mean"])
                                            for t in ("PushCube", "PokeCube", "PullCubeTool", "PegInsertionSide")}
    v9["modef1_per_task_winner_table10"] = {t: max(("VHyDRO", "no_support", "HMM"), key=lambda m: T10[(t, m)]["ModeF1"]["mean"])
                                            for t in ("PushCube", "PokeCube", "PullCubeTool", "PegInsertionSide")}
    R["V9_table11_vs_table12"] = v9

    # V10 no-mode 행: 한 모드만 내면 Mode F1(3클래스 매크로) = (2p/(1+p))/3, 순도 = 다수 클래스 비율 p
    v10 = []
    for name, T in (("T10", T10), ("T12", T12)):
        for (t, m), row in T.items():
            if m != "no_mode":
                continue
            p = row["Purity"]["mean"]
            pred = 2 * p / (1 + p) / 3
            v10.append({"table": name, "task": t, "purity": p, "predicted_modeF1": round(pred, 4), "reported_modeF1": row["ModeF1"]["mean"],
                        "diff": round(row["ModeF1"]["mean"] - pred, 4)})
    for name, T in (("T2", T2), ("T11", T11)):
        p = T["no_mode"]["Purity"]["mean"]
        v10.append({"table": name, "task": "aggregate", "purity": p, "predicted_modeF1": round(2 * p / (1 + p) / 3, 4),
                    "reported_modeF1": T["no_mode"]["ModeF1"]["mean"], "diff": round(T["no_mode"]["ModeF1"]["mean"] - 2 * p / (1 + p) / 3, 4)})
    R["V10_nomode_identity"] = {"rows": v10, "max_abs_diff": max(abs(r["diff"]) for r in v10)}

    # V11 "joint profile": VHyDRO 대 가장 강한 기준선(지표마다) Welch + Holm
    v11 = []
    for tab, T in (("T2", T2), ("T11", T11)):
        for k in METRICS2:
            best = max(("no_support", "HMM", "no_mode"), key=lambda m: T[m][k]["mean"])
            a, b = T["VHyDRO"][k], T[best][k]
            se = math.sqrt(a["sem"] ** 2 + b["sem"] ** 2)
            z = (a["mean"] - b["mean"]) / se
            v11.append({"table": tab, "metric": k, "best_baseline": best, "diff": round(a["mean"] - b["mean"], 4), "z": round(z, 2),
                        "p": float(2 * stats.norm.sf(abs(z)))})
    adj = holm([r["p"] for r in v11])
    for r, h in zip(v11, adj):
        r["holm"] = h
    # 과제별: VHyDRO 대 가장 강한 기준선, n = 20 가정 Welch
    pt = []
    for tab, T, tasks in (("T10", T10, ("PushCube", "PokeCube", "PullCubeTool", "PegInsertionSide")), ("T12", T12, tasks12)):
        for t in tasks:
            for k in METRICS2:
                best = max(("no_support", "HMM"), key=lambda m: T[(t, m)][k]["mean"])
                a, b = T[(t, "VHyDRO")][k], T[(t, best)][k]
                pt.append({"table": tab, "task": t, "metric": k, "best_baseline": best, **welch(a["mean"], a["sem"], b["mean"], b["sem"])})
    adjp = holm([r["p"] for r in pt])
    for r, h in zip(pt, adjp):
        r["holm"] = h
    summ = {}
    for tab in ("T10", "T12"):
        for k in METRICS2:
            rs = [r for r in pt if r["table"] == tab and r["metric"] == k]
            summ[f"{tab}_{k}"] = {"vhydro_higher": sum(r["diff"] > 0 for r in rs), "sig_higher_holm": sum(r["diff"] > 0 and r["holm"] < 0.05 for r in rs),
                                  "sig_lower_holm": sum(r["diff"] < 0 and r["holm"] < 0.05 for r in rs), "n": len(rs)}
    R["V11_joint_profile"] = {"aggregate": v11, "per_task": pt, "per_task_summary": summ}

    # V12 표 3/13: n = 80(4계 × 20 시드) 가정 Welch(표준편차)
    v12 = []
    for k in ("SupportF1", "RelCoef", "NRMSE", "PhysConst"):
        for b in ("no_mode", "no_sparsity", "no_pH"):
            if k not in T13[b]:
                continue
            (m1, s1), (m2, s2) = T13["VHyDRO"][k], T13[b][k]
            se = math.sqrt(s1 ** 2 / 80 + s2 ** 2 / 80)
            t = (m1 - m2) / se
            v12.append({"metric": k, "vs": b, "diff": round(m1 - m2, 4), "t": round(t, 1), "cohen_d": round((m1 - m2) / math.sqrt((s1 ** 2 + s2 ** 2) / 2), 2)})
    # 지지 F1의 격자: p ≤ 12, k ≤ 3 에서 한 실행의 F1이 가질 수 있는 값
    f1_vals = sorted({round(2 * tp / (2 * tp + fp + fn), 4) for k in (1, 2, 3) for tp in range(0, k + 1)
                      for fn in [k - tp] for fp in range(0, 12 - k + 1) if (2 * tp + fp + fn) > 0})
    R["V12_table3"] = {"tests": v12, "support_f1_grid_k_le_3": f1_vals[-8:],
                       "note": "VHyDRO 0.978 ± 0.042: 80개 실행 중 대부분 1.0이고 일부가 0.8·0.857 등 한 항 틀림이면 나오는 값(예: 1.0 × 71 + 0.8 × 9 → 평균 0.978, SD 0.063 정도). 원자료 없음"}

    # V13 표 14
    arr = np.array([T14[t] for t in T14])
    means = dict(zip(T14_COLS, arr.mean(axis=0).round(4).tolist()))
    rows = []
    for t, v in T14.items():
        d = dict(zip(T14_COLS, v))
        rows.append({"task": t, "pred_plus_gap": round(d["PredRisk"] + d["RiskGap"], 3), "gap_eq_ece": d["RiskGap"] == d["ECE"],
                     "implied_realized_failure": sorted({round(d["PredRisk"] + d["RiskGap"], 3), round(d["PredRisk"] - d["RiskGap"], 3)})})
    R["V13_table14"] = {"column_means": means, "text_means": {"RMSE": 0.425, "EnergyDrift": 2.044, "SafeReturn": 6.495, "abs_RiskGap": 0.445},
                        "rows": rows}

    # V14 기타 본문 수치
    R["V14_misc"] = {
        "exp2_text_vhydro_best_ari_cp_every_task": all(
            T10[(t, "VHyDRO")][k]["mean"] > max(T10[(t, b)][k]["mean"] for b in ("no_support", "HMM", "no_mode"))
            for t in ("PushCube", "PokeCube", "PullCubeTool", "PegInsertionSide") for k in ("ARI", "CPF1")),
        "exp2_text_purity_best_3of4": sum(v9["purity_per_task_winner_table10"][t] == "VHyDRO" for t in v9["purity_per_task_winner_table10"]),
        "sawyer_vhydro_purity_best_tasks": sum(v9["purity_per_task_winner"][t] == "VHyDRO" for t in tasks12),
        "occlusion_levels": [0, 0.25, 0.5, 0.75, 0.9],
        "exp3_library": {"p_max": 12, "k_max": 3},
    }

    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    # 요약 출력
    print("V1", R["V1_table1_vs_sweep"]["max_abs_diff"])
    for fam in ("Contact", "Sawyer"):
        print("V2", fam, "beyond rounding", v2[fam]["n_beyond_rounding"], [(r["method"], r["metric"], r["task_mean"], r["reported"]) for r in v2[fam]["largest"]])
        print("   nll full<high", v2[fam]["nll_full_below_high_tasks"])
    print("V3", {k: v for k, v in R["V3_emp_over_relw"].items() if k != "note"})
    print("V4", R["V4_ess_vs_relw"]["min_ratio"], R["V4_ess_vs_relw"]["max_ratio"], R["V4_ess_vs_relw"]["high_0.9"])
    print("V5", json.dumps(v5["Contact"]), json.dumps(v5["Sawyer"]))
    print("V5 implied λ", v5["implied_lambda_if_same_QP"])
    print("V6 n", R["V6_occ90_tests"]["n_tests"], "holm<.05", R["V6_occ90_tests"]["n_holm_lt_0.05"])
    for r in R["V6_occ90_tests"]["nonsig"]:
        print("   nonsig", r["fam"], r["a"], r["b"], r["metric"], r["diff"], r["t"], round(r["holm"], 3))
    for r in v6b:
        print("V6b", r["fam"], r["metric"], r["diff"], r["t"], f"{r['p']:.2g}")
    for fam in v7:
        for r in v7[fam]:
            print("V7", fam, r["method"], r["metric"], r["range"], r["sd_between_tasks"], r["sem_reported"])
    print("V8 maxdiff", v8["max_mean_diff"])
    for r in v8["rows"]:
        if r["method"] in ("VHyDRO", "HMM"):
            print("   ", r)
    print("V9 maxdiff", v9["max_mean_diff"], v9["purity_winner_table11"], v9["purity_per_task_winner"], v9["modef1_per_task_winner_table10"])
    print("V10", R["V10_nomode_identity"]["max_abs_diff"])
    for r in v11:
        print("V11", r)
    print("V11 per task", summ)
    print("V12", v12)
    print("V13", means, rows)
    print("V14", R["V14_misc"])


if __name__ == "__main__":
    main()
