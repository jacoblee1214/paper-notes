"""DexFIT (arXiv:2612.10136 v1) 표·본문 수치 재계산. numpy, scipy만 쓰고 수 초 안에 끝난다.

V1  표 I(수집): 성공/시도의 Wilson 구간과 Fisher 검정, 성공 시간 Welch 검정(성공 10회, ±를 표준편차로 가정), 21.6%
V2  표 II(배치) 성공률: 조건당 5회의 Wilson 구간, 15쌍 Fisher 검정, 본문 서술 4쌍의 Holm 보정, Boschloo 검정
V3  표 II 과제 시간: Welch 검정(성공 5회, ±를 표준편차로 가정. 표준오차로 읽은 경우도 계산), Holm 보정
V4  초록·본문·프로젝트 페이지의 백분율
V5  에너지 ÷ 과제 시간 = 평균 전력, 에너지 비 = 시간 비 × 전력 비
V6  평균 각속도 × 과제 시간, 300° ÷ 과제 시간, 최대 회전각과 성공 기준 300°
V7  시연 40개 실험(시행 수 5 가정)과 본문 세 곳의 서술
V8  그림 3 표기 값(RMSE, 지연)의 평균과 그림 판독 값(figure_read_results.json이 있으면)
V9  장갑 각도 보정 산술: 분해능, R²과 보정 범위
V10 식 (1)의 단위: T_f가 Pa인지 0.01 Pa인지에 따른 Δθ 크기 (BMP384 측정 범위는 제조사 사양 300–1250 hPa로 둠)
V11 식 (2)–(3) AFC 이득과 그림 7(b) 판독 속도
V12 그림 7(b) 판독 시점과 표 II 과제 시간: 시행 5회에서 한 시행이 가질 수 있는 가장 짧은 시간
V13 그림 6 스냅숏의 로봇/사람 회전각 비와 표 I의 상대 실행률
V14 시행 수와 검정력: 조건당 n회에서 Fisher 검정의 검정력과 80%에 필요한 n
LOC 본문 인용 문장의 paper/paper.txt 행 번호와 원문 쪽

실행: python3 analysis/recompute.py   (figure_read_results.json이 있으면 V8, V11, V12에 판독 값을 넣는다)
결과: analysis/recompute_results.json
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
OUT = ANA / "recompute_results.json"
FR_PATH = ANA / "figure_read_results.json"
FR = json.loads(FR_PATH.read_text(encoding="utf-8")) if FR_PATH.exists() else None

# ---------------------------------------------------------------- 원문 값 (v1)
# 표 I: key, 이름, 성공, 시도, 평균 성공 시간, ±, 평균 각속도(deg/s), 상대 실행률(%)
T1 = [
    ("teleop", "Teleoperation", 10, 21, 33.35, 16.54, 12.83, None),
    ("contact", "Contact Teleoperation", 10, 12, 33.47, 5.81, 10.43, 40.69),
    ("fg", "FG Teleoperation", 10, 13, 26.24, 5.85, 15.07, 48.53),
]
# 표 II: key, 이름, 성공률(%), 과제 시간, ±(없으면 None), 평균 각속도, 최대 회전각, 에너지(kJ)
T2 = [
    ("teleop_off", "Teleop. (AFC off)", 0, None, None, 1.186, 318.73, None),
    ("teleop_on", "Teleop. (AFC on)", 0, None, None, 3.881, 49.87, None),
    ("contact_off", "Contact Teleop. (AFC off)", 20, 40.39, None, 4.374, 357.99, 571.2),
    ("contact_on", "Contact Teleop. (AFC on)", 100, 41.86, 9.31, 6.603, 430.52, 576.3),
    ("fg_off", "FG Teleop. (AFC off)", 100, 31.48, 5.37, 7.366, 447.35, 543.9),
    ("dexfit", "DexFIT (Ours)", 100, 26.45, 1.41, 9.107, 435.82, 479.9),
]
N_TRIALS = 5  # 표 II "No. of Trials"
SCALE40 = dict(time=24.22, sd=11.50, vel=11.342, energy=432.4)  # §V-E. 시행 수와 성공률은 본문에 없음
N_TRIALS_40_ASSUMED = 5
SUCCESS_DEG = 300.0
FIG3 = {  # 그림 3에 적힌 값: (RMSE deg, 지연 ms)
    "thumb J1": (6.3, 42), "thumb J2": (2.76, 50), "thumb J3": (19.4, 67), "thumb J4": (16.4, 52),
    "index J1": (1.2, 64), "index J2": (4.4, 51), "index J3": (10.4, 59), "index J4": (9.5, 56),
}
FIG6 = {  # 그림 6의 글자 (시각 s, 사람 H deg, 로봇 R deg). 0 s 칸은 비율에서 뺀다
    "contact": [(11, 351.8, 89.7), (16, 529.9, 158.6), (19, 742.4, 181.0)],
    "fg": [(5, 70.5, 48.3), (9, 145.2, 96.8), (17, 300.7, 188.6)],
}
GLOVE = dict(counts=4096, res_deg=0.08, adc10=1024, r2=0.998, rmse=2.59, cal_range=190.0, joint_lo=-5.0, joint_hi=95.0)
FG = dict(K_distal=30.0, K_mcp=15.0, T_scale=1_000_000.0, sweep=[5, 10, 30, 50], sweep_page=[5, 10, 20, 30, 40, 50])
BMP384 = dict(p_min_pa=30_000.0, p_max_pa=125_000.0, p_amb_pa=101_325.0)  # 제조사 사양 300–1250 hPa, 해면 대기압
AFC = dict(target=10.0, clip=10.0, G_max=500.0)

LOC = {  # 본문 문장(한 줄 안의 부분 문자열) → paper.txt 행
    "abstract_100": "achieves a 100% task completion rate in",
    "abstract_368": "with a 36.8% reduction in task",
    "abstract_vision_free": "We trained a vision-free Diffusion",
    "intro_368": "with AFC, the task completion time decreases by 36.8%",
    "intro_ang_vel": "average angular velocity of",
    "kinesthetic_4": "4 three-axis kinesthetic",
    "hard_stop": "hard stops limit each joint to",
    "r2": "calibration maps counts to degrees with R2 = 0.998",
    "joint_numbering": "starting from the joint closest to the palm",
    "cmc_play": "to mechanical play in the CMC region",
    "response_50ms": "response time of <50 ms",
    "glove_rate": "approximately 100 Hz via SPI",
    "tscale": "Tscale = 1, 000, 000",
    "ring_sync": "tactile module, is synchronized with the middle finger",
    "nano17": "dual ATI Nano17 F/T sensors",
    "k_sweep": "We swept K ∈ {5, 10, 30, 50}",
    "fg_k30": "selected K = 30 for the DIP and PIP joints, and K = 15",
    "success_def": "define task success as reaching 300",
    "lock450": "the bulb is fully locked",
    "aruco_problem": "measured by tracking an ArUco",
    "hdf5_rate": "are recorded in HDF5 files at 100 Hz",
    "aruco_afc": "ArUco marker tracking",
    "gmax": "where Gmax = 500 is the maximum force gain in encoder",
    "afc_dip": "DIP joints to curl further",
    "obs_dim": "o ∈ R32",
    "unet_channels": "channel dimensions (64, 127, 256)",
    "denoiser_input": "R16×16",
    "dp_steps": "with T = 100 diffusion steps",
    "action_chunk": "Action chunking uses Tobs = 2, Tpred = 16, and Texec = 8.",
    "adam": "Training uses the Adam optimizer",
    "table1_title": "DATA C OLLECTION P ERFORMANCE",
    "data_collect_n": "For each condition, we collected 10 successful demon-",
    "rer_def": "The Relative Execution Rate, which measures how",
    "deploy_n": "strations were used for training, and 5 deployment trials were",
    "post_success": "this post-success portion is excluded from the performance",
    "energy_def": "Energy consumption is com-",
    "table2_title": "TABLE II",
    "knock": "frequently knocks the bulb off the socket",
    "excessive_effort": "nipulation trajectories that do not require excessive actuator",
    "fig7_text": "As illustrated in Fig. 7(b), the Z-axis torque",
    "torque_300": "As the bulb rotation approaches 300",
    "fig7_caption": "rotation angle during a DexFIT deployment trial; the shaded region indicates",
    "ve_considerably": "considerably improve policy efficiency",
    "ve_saturation": "saturation point, where additional data yields diminishing",
    "necessary_not_sufficient": "essary but not sufficient",
    "conclusion_d_100": "with AFC achieve a 100% task completion rate, the",
    "conclusion_d_only": "only configuration to do so in our evaluations",
    "conclusion_e": "increasing to 40 demonstrations signifi",
    "conclusion_strong": "These results provide strong evidence",
    "limitations_diminishing": "our results suggest diminishing returns",
}


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def fisher(a, n1, b, n2):
    return float(stats.fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="two-sided")[1])


def boschloo(a, n1, b, n2):
    try:
        return float(stats.boschloo_exact([[a, b], [n1 - a, n2 - b]], alternative="two-sided").pvalue)
    except Exception as e:  # 오래된 scipy
        return f"계산 못 함: {e}"


def welch(m1, s1, n1, m2, s2, n2):
    r = stats.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=False)
    v1, v2 = s1 * s1 / n1, s2 * s2 / n2
    df = (v1 + v2) ** 2 / (v1 * v1 / (n1 - 1) + v2 * v2 / (n2 - 1))
    return {"t": round(float(r.statistic), 3), "df": round(float(df), 2), "p": round(float(r.pvalue), 4)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def pct(a, b):
    return round(100 * (a - b) / a, 2)


def r(x, d=4):
    return None if x is None else round(float(x), d)


# ---------------------------------------------------------------- V1
def v1():
    rows, pairs = {}, {}
    for key, name, k, n, t, sd, vel, rer in T1:
        lo, hi = wilson(k, n)
        rows[key] = {"name": name, "success_try": f"{k}/{n}", "rate_pct": r(100 * k / n, 1),
                     "wilson95_pct": [r(100 * lo, 1), r(100 * hi, 1)], "time": t, "pm": sd,
                     "vel_x_time_deg": r(vel * t, 1), "deg300_over_time": r(SUCCESS_DEG / t, 3)}
    d = {x[0]: x for x in T1}
    for a, b in combinations(d, 2):
        A, B = d[a], d[b]
        pairs[f"{a}_vs_{b}"] = {
            "fisher_success_per_try": r(fisher(A[2], A[3], B[2], B[3])),
            "welch_time_pm_as_sd_n10": welch(A[4], A[5], 10, B[4], B[5], 10),
            "welch_time_pm_as_se_n10": welch(A[4], A[5] * math.sqrt(10), 10, B[4], B[5] * math.sqrt(10), 10),
        }
    return {"rows": rows, "pairs": pairs, "fg_vs_contact_time_reduction_pct": pct(33.47, 26.24),
            "note": "성공 시간은 성공한 10회의 평균으로 읽음(표 머리 'Avg. Success Time'). ±의 종류(표준편차/표준오차)는 본문에 없어 둘 다 계산"}


# ---------------------------------------------------------------- V2
def v2():
    rows = {}
    k = {key: round(sp * N_TRIALS / 100) for key, _, sp, *_ in T2}
    for key, name, sp, *_ in T2:
        lo, hi = wilson(k[key], N_TRIALS)
        rows[key] = {"name": name, "k": k[key], "n": N_TRIALS, "wilson95_pct": [r(100 * lo, 1), r(100 * hi, 1)]}
    pairs = {f"{a}_vs_{b}": r(fisher(k[a], N_TRIALS, k[b], N_TRIALS)) for a, b in combinations(k, 2)}
    narrative = [("contact_on", "contact_off", "AFC 효과(접촉 데이터)"), ("fg_off", "contact_off", "FG 효과(AFC 끔)"),
                 ("dexfit", "fg_off", "AFC 효과(FG 데이터)"), ("dexfit", "contact_on", "FG 효과(AFC 켬)")]
    ps = [fisher(k[a], N_TRIALS, k[b], N_TRIALS) for a, b, _ in narrative]
    adj = holm(ps)
    fam = [{"pair": f"{a} vs {b}", "what": w, "fisher_p": r(p), "holm_p": r(q)} for (a, b, w), p, q in zip(narrative, ps, adj)]
    all15 = holm(list(pairs.values()))
    return {"rows": rows, "fisher_pairs": pairs, "narrative_family_holm": fam,
            "min_holm_p_over_15_pairs": r(min(all15)),
            "boschloo_5of5_vs_1of5": r(boschloo(5, 5, 1, 5)) if not isinstance(boschloo(5, 5, 1, 5), str) else boschloo(5, 5, 1, 5),
            "boschloo_5of5_vs_0of5": r(boschloo(5, 5, 0, 5)) if not isinstance(boschloo(5, 5, 0, 5), str) else boschloo(5, 5, 0, 5),
            "rows_at_100pct": [key for key in k if k[key] == N_TRIALS]}


# ---------------------------------------------------------------- V3
def v3():
    d = {x[0]: x for x in T2}
    comps = [("dexfit", "contact_on"), ("dexfit", "fg_off"), ("fg_off", "contact_on")]
    out, ps = {}, []
    for a, b in comps:
        A, B = d[a], d[b]
        w = welch(A[3], A[4], 5, B[3], B[4], 5)
        ws = welch(A[3], A[4] * math.sqrt(5), 5, B[3], B[4] * math.sqrt(5), 5)
        out[f"{a}_vs_{b}"] = {"diff_s": r(B[3] - A[3], 2), "welch_pm_as_sd": w, "welch_pm_as_se": ws}
        ps.append(w["p"])
    for (a, b), q in zip(comps, holm(ps)):
        out[f"{a}_vs_{b}"]["holm_p_pm_as_sd"] = r(q)
    out["note"] = "과제 시간은 성공한 시행의 평균으로 읽음(성공 1회인 Contact AFC off는 ±가 없음). 100% 행은 성공 5회"
    return out


# ---------------------------------------------------------------- V4
def v4():
    return {
        "time_dexfit_vs_contact_on_pct": pct(41.86, 26.45), "paper": 36.8,
        "energy_dexfit_vs_contact_on_pct": pct(576.3, 479.9), "paper_energy": 16.7,
        "vel_contact_on_vs_off_pct": round(100 * (6.603 - 4.374) / 4.374, 2), "paper_vel": 51,
        "page_time_vs_contact_off_pct": pct(40.39, 26.45), "page": 34.5,
        "page_energy_vs_contact_off_pct": pct(571.2, 479.9), "page_energy": 16,
        "page_afc_time_fg_pct": pct(31.48, 26.45), "page_afc_time": 16,
        "page_afc_energy_fg_pct": pct(543.9, 479.9), "page_afc_energy": 12,
        "table1_time_fg_vs_contact_pct": pct(33.47, 26.24), "paper_t1": 21.6,
        "fg_off_vs_contact_on_time_pct": pct(41.86, 31.48),
    }


# ---------------------------------------------------------------- V5
def v5():
    rows = {}
    for key, name, sp, t, sd, vel, mx, e in T2:
        if t is None or e is None:
            continue
        rows[key] = {"energy_kJ": e, "time_s": t, "mean_power_kW_if_kJ": r(e / t, 2), "mean_power_W_if_J": r(e / t, 2)}
    d = rows
    ratio_t = 26.45 / 41.86
    ratio_e = 479.9 / 576.3
    return {"rows": rows, "dexfit_over_contact_on": {"time": r(ratio_t, 4), "energy": r(ratio_e, 4),
                                                     "power": r(ratio_e / ratio_t, 4)},
            "dexfit_over_fg_off": {"time": r(26.45 / 31.48, 4), "energy": r(479.9 / 543.9, 4),
                                   "power": r((479.9 / 543.9) / (26.45 / 31.48), 4)},
            "power_range_kW": [min(v["mean_power_kW_if_kJ"] for v in d.values()), max(v["mean_power_kW_if_kJ"] for v in d.values())],
            "energy_def": "공급 전압 × 16개 관절 모터 전류의 합을 시행 시간에 걸쳐 적분(§V-B). 같은 값이 J 단위라면 평균 전력은 W"}


# ---------------------------------------------------------------- V6
def v6():
    rows = {}
    for key, name, sp, t, sd, vel, mx, e in T2:
        rows[key] = {"vel": vel, "max_rot": mx, "max_rot_over_300": mx > SUCCESS_DEG, "success_pct": sp}
        if t is not None:
            rows[key].update({"vel_x_time_deg": r(vel * t, 1), "deg300_over_time": r(SUCCESS_DEG / t, 3),
                              "max_rot_over_vel_s": r(mx / vel, 1)})
    return {"rows": rows, "deg300_over_dexfit_time": r(SUCCESS_DEG / 26.45, 4), "scaling40_vel": SCALE40["vel"],
            "deg300_over_scaling40_time": r(SUCCESS_DEG / SCALE40["time"], 4),
            "table1_vel_x_time": {k: v["vel_x_time_deg"] for k, v in v1()["rows"].items()}}


# ---------------------------------------------------------------- V7
def v7():
    n = N_TRIALS_40_ASSUMED
    return {"welch_time_pm_as_sd_n5": welch(26.45, 1.41, 5, SCALE40["time"], SCALE40["sd"], n),
            "time_change_pct": r(100 * (SCALE40["time"] - 26.45) / 26.45, 2),
            "energy_change_pct": r(100 * (SCALE40["energy"] - 479.9) / 479.9, 2),
            "vel_change_pct": r(100 * (SCALE40["vel"] - 9.107) / 9.107, 2),
            "sd_ratio": r(SCALE40["sd"] / 1.41, 2),
            "assumption": "시연 40개 조건의 시행 수와 성공률은 본문에 없어 시행 5회, 모두 성공으로 가정"}


# ---------------------------------------------------------------- V8
def v8():
    th = [FIG3[f"thumb J{i}"] for i in range(1, 5)]
    ix = [FIG3[f"index J{i}"] for i in range(1, 5)]
    out = {"thumb_mean_rmse": r(np.mean([a for a, _ in th]), 3), "index_mean_rmse": r(np.mean([a for a, _ in ix]), 3),
           "thumb_mean_delay_ms": r(np.mean([b for _, b in th]), 2), "index_mean_delay_ms": r(np.mean([b for _, b in ix]), 2),
           "all_mean_delay_ms": r(np.mean([b for _, b in th + ix]), 2), "rmse_range": [1.2, 19.4], "delay_range_ms": [42, 67]}
    if FR:
        f3 = FR["fig3"]["joints"]
        out["figure_read"] = {k: {"paper_rmse": FIG3[k][0], "read_rmse": v["rmse_raw"], "paper_delay": FIG3[k][1],
                                  "read_lag_ms": v["lag_ms"], "rmse_after_lag": v["rmse_lag_comp"],
                                  "mean_offset_glove_minus_robot": v["mean_offset"]} for k, v in f3.items()}
    return out


# ---------------------------------------------------------------- V9
def v9():
    g = GLOVE
    sd_uniform = lambda w: w / math.sqrt(12)
    return {"span_deg_implied_by_res": r(g["res_deg"] * g["counts"], 1),
            "deg_per_count_if_190": r(g["cal_range"] / g["counts"], 4),
            "deg_per_count_if_joint_range_100": r((g["joint_hi"] - g["joint_lo"]) / g["counts"], 4),
            "adc_ratio_vs_10bit": g["counts"] / g["adc10"],
            "r2_if_uniform_190": r(1 - g["rmse"] ** 2 / sd_uniform(g["cal_range"]) ** 2, 5),
            "r2_if_uniform_100": r(1 - g["rmse"] ** 2 / sd_uniform(g["joint_hi"] - g["joint_lo"]) ** 2, 5),
            "rmse_over_resolution": r(g["rmse"] / g["res_deg"], 1)}


# ---------------------------------------------------------------- V10
def v10():
    b, f = BMP384, FG
    dp_max = b["p_max_pa"] - b["p_amb_pa"]
    out = {"dP_max_from_ambient_pa": dp_max}
    for unit, mult in (("Pa", 1.0), ("0.01Pa", 100.0)):
        out[unit] = {
            "dtheta_max_deg_K30_baseline_removed": r(f["K_distal"] * dp_max * mult / f["T_scale"], 3),
            "dtheta_max_deg_K15_baseline_removed": r(f["K_mcp"] * dp_max * mult / f["T_scale"], 3),
            "dtheta_at_rest_deg_K30_no_baseline": r(f["K_distal"] * b["p_amb_pa"] * mult / f["T_scale"], 3),
            "pa_per_degree_K30": r(f["T_scale"] / (f["K_distal"] * mult), 2),
        }
    out["glove_rmse_deg"] = GLOVE["rmse"]
    out["finger_total_flexion_gain"] = 2 * f["K_distal"] + f["K_mcp"]
    out["sweep_paper"] = f["sweep"]
    out["sweep_page"] = f["sweep_page"]
    out["optimum_bracket_paper"] = [10, 50]
    out["optimum_bracket_page"] = [20, 40]
    return out


# ---------------------------------------------------------------- V11
def g_afc(w):
    e = min(max(AFC["target"] - w, -AFC["clip"]), AFC["clip"])
    return max(0.0, e / 10 * AFC["G_max"])


def v11():
    ws = [-5, 0, 2.5, 5, 6.603, 7.366, 9.107, 10, 11.342, 15]
    out = {"g_afc_counts": {str(w): r(g_afc(w), 2) for w in ws},
           "lower_clip_has_effect": False,
           "deg_per_500_counts_if_12bit_output": r(500 * 360 / 4096, 2),
           "deg_per_500_counts_if_14bit_output": r(500 * 360 / 16384, 2),
           "note": "e_ω < 0이면 max(0, ·)가 0을 내므로 clip의 아래쪽 -10은 g_AFC에 영향이 없음. 엔코더 분해능·감속비는 논문에 없어 각도 환산은 가정"}
    if FR:
        f7 = FR["fig7b"]
        out["fig7b_velocity_segments"] = f7["segment_velocity_deg_s"]
        out["fig7b_first_below_target_s"] = f7["first_time_vel_below_10_after_5s"]
        out["fig7b_shade_start_s"] = f7["shade_s"][0]
        out["g_afc_at_fig7b_segments"] = {k: r(g_afc(v), 1) for k, v in f7["segment_velocity_deg_s"].items()}
    return out


# ---------------------------------------------------------------- V12
def v12():
    n, m, s = 5, 26.45, 1.41
    out = {"min_single_time_pm_as_sample_sd": r(m - s * (n - 1) / math.sqrt(n), 2),
           "min_single_time_pm_as_population_sd": r(m - s * math.sqrt(n - 1), 2),
           "min_single_time_pm_as_se": r(m - s * math.sqrt(n) * (n - 1) / math.sqrt(n), 2)}
    if FR:
        f7 = FR["fig7b"]
        out["fig7b_t_300"] = f7["crossing_s"]["300"]
        out["fig7b_angle_at_26.45s"] = f7["angle_at"]["26.45"]
        out["fig7b_t_430"] = f7["crossing_s"]["430"]
    return out


# ---------------------------------------------------------------- V13
def v13():
    out = {}
    for key, rows in FIG6.items():
        out[key] = [{"t": t, "H": h, "R": rr, "R_over_H_pct": r(100 * rr / h, 1)} for t, h, rr in rows]
    out["table1_rer_pct"] = {"contact": 40.69, "fg": 48.53}
    out["H_above_lock450"] = [h for rows in FIG6.values() for _, h, _ in rows if h > 450]
    return out


# ---------------------------------------------------------------- V14
def v14():
    def pmat(n):
        return np.array([[fisher(a, n, b, n) for b in range(n + 1)] for a in range(n + 1)])

    def power(p1, p2, n, P):
        pa = stats.binom.pmf(np.arange(n + 1), n, p1)
        pb = stats.binom.pmf(np.arange(n + 1), n, p2)
        return float((pa[:, None] * pb[None, :] * (P < 0.05)).sum())

    scen = [(1.0, 0.2), (1.0, 0.6), (0.9, 0.6), (0.8, 0.5)]
    cache, out = {}, {}
    for p1, p2 in scen:
        key = f"{p1:.1f}_vs_{p2:.1f}"
        pw, need = {}, None
        for n in range(3, 41):
            if n not in cache:
                cache[n] = pmat(n)
            v = power(p1, p2, n, cache[n])
            if n in (5, 10, 20, 30):
                pw[str(n)] = round(v, 3)
            if need is None and v >= 0.8:
                need = n
        out[key] = {"power": pw, "n_for_80pct": need}
    out["note"] = "조건당 n회, 양측 Fisher α = 0.05. (1.0, 0.2)는 표 II의 AFC 효과(5/5 대 1/5)를 참값으로 둔 경우"
    return out


# ---------------------------------------------------------------- LOC
def loc():
    path = ROOT / "paper" / "paper.txt"
    if not path.exists():  # 원문 텍스트가 없으면 위치를 건너뛴다 (pdftotext -layout paper/paper.pdf로 만듦)
        return {key: None for key in LOC}
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    out = {}
    for key, phrase in LOC.items():
        hit = None
        for i, ln in enumerate(lines):
            if phrase in ln:
                hit = {"line": i + 1, "page": text[:starts[i]].count("\f") + 1}
                break
        out[key] = hit
    return out


def main():
    res = {
        "paper": "arXiv:2612.10136 v1 (2026-12-07)",
        "assumptions": {
            "pm": "표의 ±는 표준편차로 읽고, 표준오차로 읽은 경우도 따로 계산",
            "n_success": "표 I 성공 시간은 성공 10회, 표 II 100% 행의 과제 시간은 성공 5회의 평균",
            "n_40demo": "시연 40개 조건은 시행 5회, 모두 성공으로 가정(본문에 없음)",
            "bmp384": "BMP384 측정 범위 300–1250 hPa(제조사 사양, 논문에 없음), 대기압 101,325 Pa",
        },
        "V1_table1": v1(), "V2_table2_success": v2(), "V3_table2_time": v3(), "V4_percentages": v4(),
        "V5_power": v5(), "V6_velocity": v6(), "V7_scaling40": v7(), "V8_fig3": v8(), "V9_glove": v9(),
        "V10_fg_units": v10(), "V11_afc": v11(), "V12_fig7b_vs_table2": v12(), "V13_fig6": v13(),
        "V14_power_analysis": v14(), "LOC": loc(),
        "figure_read_used": FR is not None,
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
