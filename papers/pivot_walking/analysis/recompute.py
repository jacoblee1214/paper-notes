"""논문(arXiv:2611.33828 v1)의 표와 본문 수치를 다시 계산하고 서로 맞는지 검사한다.

실행: python3 analysis/recompute.py   (numpy, scipy 필요, 1초 미만)
결과: analysis/recompute_results.json

논문에 없는 값(시행 수, 시드별 값)은 계산에 넣지 않는다. 가정한 것은 각 항목에 assumption으로 적었다.
항목 번호: V = 재계산, K = 일관성 검사 (analysis/03_analysis.md와 같은 번호)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}

EPISODE_S = 20.0          # 모의 평가 길이 (§III-C, §V-A)
L = 0.20                  # 공간 참조 파장 [m] (식 4)
HALF_L = L / 2            # 부호가 바뀌는 간격 0.10 m


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cp(k, n, alpha=0.05):
    """Clopper-Pearson 양측 (1 - alpha)."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


# ---------------------------------------------------------------- V1: 표 I
tab1 = {  # 질량 kg: (travel m, swings/env, Tcycle s, LC)
    4: (5.88, 58.8, 0.68, 0.57),
    8: (5.45, 54.5, 0.73, 0.36),
    14.9: (4.12, 41.2, 0.97, 0.059),
}
v1 = {}
for m, (trav, sw, tc, lc) in tab1.items():
    v1[str(m)] = {
        "tcycle_from_swings": round(2 * EPISODE_S / sw, 4),
        "tcycle_from_travel_L_over_v": round(L / (trav / EPISODE_S), 4),
        "tcycle_paper": tc,
        "swings_from_travel_over_halfL": round(trav / HALF_L, 3),
        "swings_paper": sw,
        "speed_m_per_s": round(trav / EPISODE_S, 4),
        "travel_per_swing_m": round(trav / sw, 4),
    }
R["V1_table1"] = v1
R["V1_note"] = ("스윙 수 = 누적 전진 거리 / 0.10 m 가 세 행 모두 소수 첫째 자리까지 일치하고, "
                "Tcycle = 2*20 s / 스윙 수 = L / (거리/20 s)도 일치한다. 세 열은 독립 정보가 아니다.")

# ---------------------------------------------------------------- V2: 표 II
tab2 = [  # 이름, 시계 주기 [s] 또는 None, 이동 [m], 스윙/env, 종료
    ("clock 4 s (hand-chosen)", 4.0, 0.84, 10.4, 0, 0.23),
    ("clock 1.1 s (4 s-gait init)", 1.1, 1.51, 36.0, 0, 0.18),
    ("clock 1.1 s (scratch+ladder)", 1.1, 4.83, 35.9, 963, 0.08),
    ("path (progress-paced)", None, 4.12, 41.2, 0, 0.059),
]
v2 = []
for name, T, trav, sw, term, lc in tab2:
    row = {"route": name, "travel": trav, "swings": sw, "terminations": term,
           "travel_per_swing_m": round(trav / sw, 4)}
    if T is not None:
        row["swings_expected_from_clock"] = round(2 * EPISODE_S / T, 2)
        row["ratio_obs_over_clock"] = round(sw / (2 * EPISODE_S / T), 3)
    else:
        row["swings_expected_from_travel"] = round(trav / HALF_L, 2)
    v2.append(row)
R["V2_table2"] = v2
R["V2_terminations_per_env_20s"] = round(963 / 256, 3)

# ---------------------------------------------------------------- V3: 구간 (0건 / 소수 건)
counts = {
    "path 14.9kg 종료 0/128": (0, 128),
    "표 I 4,8kg 종료 0/256": (0, 256),
    "pi_hw 시뮬 상자 낙하 4/512": (4, 512),
    "하드웨어 교대 보행 재현 5/5": (5, 5),
    "하드웨어 1 m 초과 전진 5/5": (5, 5),
    "하드웨어 안전 정지로 종료 5/5": (5, 5),
    "하드웨어 지속 운반(5회 중 0회)": (0, 5),
    "하드웨어 상자 전도 2/5": (2, 5),
    "외부결과만 보상 경로 중 교대 스윙 0/6": (0, 6),
}
v3 = {}
for name, (k, n) in counts.items():
    v3[name] = {"k": k, "n": n, "wilson95": [round(x, 4) for x in wilson(k, n)],
                "clopper_pearson95": [round(x, 4) for x in cp(k, n)],
                "rule_of_three_upper": round(3 / n, 4) if k == 0 else None}
R["V3_intervals"] = v3

# ---------------------------------------------------------------- V4: 표 III 산술
n = 5
dur_m, dur_sd = 16.2, 3.0
spd_m, spd_sd = 0.11, 0.01
rev_m, rev_sd = 15.6, 3.0
adv_m, adv_sd = 1.93, 0.41

# 구간 12-22 s 와 평균 16.2, SD 3.0이 동시에 가능한가 (정수 반올림 허용)
best = None
for a in np.arange(11.5, 12.5001, 0.05):
    for b in np.arange(21.5, 22.5001, 0.05):
        for m in np.arange(16.15, 16.2501, 0.01):
            s_rest = 5 * m - a - b
            ss = (a - m) ** 2 + (b - m) ** 2 + (s_rest - 3 * m) ** 2 / 3
            # 나머지 세 값이 [a, b] 안인지
            if not (a * 3 <= s_rest <= b * 3):
                continue
            if best is None or ss < best[0]:
                best = (ss, a, b, m)
ss, a, b, m = best
ss_exact = (12 - 16.2) ** 2 + (22 - 16.2) ** 2 + ((81 - 34) - 3 * 16.2) ** 2 / 3
R["V4_duration_range_feasibility"] = {
    "assumption": "'12-22 s'는 §V-G 본문의 종료 시각 범위, 표 III의 관측 보행 시간 평균 16.2 SD 3.0과 같은 양이라고 가정",
    "min_sample_sd_exact_12_22_mean16.2": round(math.sqrt(ss_exact / 4), 3),
    "min_population_sd_exact": round(math.sqrt(ss_exact / 5), 3),
    "min_sample_sd_with_rounding_slack": round(math.sqrt(ss / 4), 3),
    "min_population_sd_with_rounding_slack": round(math.sqrt(ss / 5), 3),
    "reported_sd": dur_sd,
    "argmin_with_slack": {"min": round(float(a), 2), "max": round(float(b), 2), "mean": round(float(m), 2)},
}

samuelson_sample = adv_m - adv_sd * (n - 1) / math.sqrt(n)
samuelson_pop = adv_m - adv_sd * math.sqrt(n - 1)
R["V4_advance_lower_bounds"] = {
    "mean": adv_m, "sd": adv_sd,
    "min_if_sd_is_sample": round(samuelson_sample, 3),
    "min_if_sd_is_population": round(samuelson_pop, 3),
    "note": "평균과 SD만으로 가능한 최솟값(Samuelson 부등식). 5회 모두 1 m 초과라는 서술과 모순이 없고 최소 1.1-1.2 m 이상이어야 한다.",
}
R["V4_speed_times_duration"] = {
    "speed_x_duration_m": round(spd_m * dur_m, 3),
    "max_with_rounding_and_covariance": round(0.115 * 16.25 + spd_sd * dur_sd, 3),
    "tape_measured_advance_m": adv_m,
    "advance_over_duration_m_per_s": round(adv_m / dur_m, 4),
    "ratio_advance_over_speed_x_duration": round(adv_m / (spd_m * dur_m), 3),
    "note": "속도는 영상 표식 추정(스케일은 똑바로 선 채 끝난 두 시행으로 맞춤, 프로젝트 페이지), 전진은 줄자 측정. 서로 다른 양이다.",
}
R["V4_reversal_rate"] = {
    "reversals_per_s": round(rev_m / dur_m, 3),
    "clock_1.4s_halfcycles_per_s": round(2 / 1.4, 3),
    "ratio": round((rev_m / dur_m) / (2 / 1.4), 3),
    "implied_full_cycle_s_if_reversal_is_half_cycle": round(dur_m / (rev_m / 2), 3),
    "tape_advance_per_reversal_m": round(adv_m / rev_m, 4),
    "tape_advance_per_clock_halfcycle_m": round(adv_m / (dur_m / 0.7), 4),
    "note": "논문은 검출기가 스윙, 지지 교대, 역전마다 다르고 서로 바꿔 쓸 수 없다고 적었다. 비율은 같은 양이라는 가정의 값이다.",
}

# ---------------------------------------------------------------- V5: 속도 사슬
chain = [
    ("학습 시뮬 path 14.9 kg (표 I)", 4.12 / 20, "누적 양의 이동 / 20 s"),
    ("학습 시뮬 pi_post (그림 4)", 3.68 / 20, "누적 양의 이동 / 20 s"),
    ("학습 시뮬 pi_clock (§V-F)", 4.67 / 20, "누적 양의 이동 / 20 s"),
    ("학습 시뮬 pi_hw (§V-F)", 4.44 / 20, "누적 양의 이동 / 20 s"),
    ("MuJoCo C++ 스택 pi_path (모의 상자 자세)", 10.2 / 55, "10.2 m / 55 s"),
    ("MuJoCo C++ 스택 pi_clock", 9.9 / 73.8, "9.9 m / 73.8 s 활성 구간"),
    ("하드웨어 표식 속도 (표 III)", 0.11, "영상 표식 추정"),
    ("하드웨어 줄자 전진 / 관측 시간", 1.93 / 16.2, "1.93 m / 16.2 s"),
]
R["V5_speed_chain"] = [{"what": a, "m_per_s": round(b, 4), "basis": c} for a, b, c in chain]
R["V5_hw_over_sim_clock"] = round((1.93 / 16.2) / (4.44 / 20), 3)

# 실제 전진당 스윙/지지 교대 길이
per_alt = [
    ("pi_post 리플레이 (34회 교대, 3.68 m 학습 시뮬 값)", 3.68 / 34),
    ("pi_path 리플레이 (32회 교대, 2.32 m)", 2.32 / 32),
    ("pi_clock 리플레이 (30회 교대, 4.67 m 학습 시뮬 값 가정)", 4.67 / 30),
    ("pi_hw 시뮬 (약 26 스윙, 4.44 m)", 4.44 / 26),
    ("path 표 I (41.2 스윙, 4.12 m)", 4.12 / 41.2),
]
R["V5_travel_per_alternation_m"] = [{"what": a, "m": round(b, 4)} for a, b in per_alt]
R["V5_note"] = ("pi_clock과 pi_hw는 교대(스윙)당 0.16-0.17 m로 path의 0.10 m보다 크다. "
                "교대 수와 이동 거리가 서로 다른 롤아웃·검출기에서 나온 값이라 같은 양이라는 가정이 들어간다.")

# ---------------------------------------------------------------- V6: 시드 세 개
seeds = {"travel_range": (4.12, 4.32), "swings_range": (41, 43), "proxy": [0.059, 0.29, 0.054]}
prox = np.array(seeds["proxy"])
R["V6_seeds"] = {
    "swings_expected_from_travel": [round(4.12 / HALF_L, 2), round(4.32 / HALF_L, 2)],
    "swings_paper": [41, 43],
    "proxy_mean": round(float(prox.mean()), 4),
    "proxy_sd_sample": round(float(prox.std(ddof=1)), 4),
    "proxy_cv": round(float(prox.std(ddof=1) / prox.mean()), 3),
    "travel_range_pct_of_mean": round((4.32 - 4.12) / ((4.32 + 4.12) / 2) * 100, 2),
}

# ---------------------------------------------------------------- V7: 24 kg
R["V7_24kg"] = {
    "adapted_travel_range_m": [0.76, 0.81],
    "adapted_swings_range": [10, 13],
    "adapted_swings_per_m": [round(10 / 0.76, 1), round(13 / 0.81, 1), round(10 / 0.81, 1), round(13 / 0.76, 1)],
    "path_14.9kg_swings_per_m": round(41.2 / 4.12, 1),
    "adapted_over_best_dragger": [round(0.76 / 0.33, 2), round(0.81 / 0.33, 2)],
    "adapted_per_swing_m": [round(0.76 / 10, 3), round(0.81 / 13, 3)],
    "note": "스윙 수와 전진의 짝(어느 시드가 몇 스윙인지)은 논문에 없어 범위만 쓴다.",
}
R["V7_outcome_only_routes"] = {"1_at_8kg": 1, "1_at_14.9kg": 1, "4_at_24kg": 4, "total": 6,
                                "drag": 5, "unstable_push": 1,
                                "consistent": 1 + 1 + 4 == 6}

# ---------------------------------------------------------------- V8: 산술
tilt_deg = math.degrees(math.atan(0.475 / 0.82))
R["V8_arithmetic"] = {
    "per_arm_kg_if_lifted": round(14.9 / 2, 3),
    "over_arm_payload_x": round(14.9 / 2 / 3, 3),
    "actor_obs_dim": 29 + 29 + 3 + 3 + 29 + 3 + 2,
    "actor_obs_dim_paper": 98,
    "box_obs_actor_dim_lower_bound_without_box": 29 + 29 + 3 + 3 + 29,
    "ppo_samples_per_iter": 4096 * 24,
    "samples_2000_iter": 4096 * 24 * 2000,
    "sim_hours_2000_iter_at_50Hz": round(4096 * 24 * 2000 / 50 / 3600, 1),
    "sim_hours_6000_updates_branch": round(4096 * 24 * 6000 / 50 / 3600, 1),
    "mean_yaw_amplitude_vs_reference": {"reported_mean_amplitude_deg": 32.6, "A_deg": 18.0,
                                         "peak_to_peak_2A_deg": 36.0, "fig4_peak_deg": 17.0,
                                         "half_of_reported_deg": 16.3},
    "tip_angle_atan_w_over_h_deg": round(tilt_deg, 2),
    "tip_angle_alt_atan_d_over_h_deg": round(math.degrees(math.atan(0.35 / 0.82)), 2),
    "tilt_window_deg": [12, 30], "termination_tilt_deg": 35,
    "assumption": "기울임 축이 상자 깊이 방향(가로 0.475 m가 기울어지는 쪽), 질량 중심이 기하 중심",
}
# 보상 식 (5) 값
yaw_err = np.array([0, 3, 6, 9, 12, 18])
R["V8_rpath_yaw_factor"] = {str(int(e)): round(float(math.exp(-(e / 6.0) ** 2)), 4) for e in yaw_err}
R["V8_rfwd_yaw_factor_sigma30"] = {str(int(e)): round(float(math.exp(-(e / 30.0) ** 2)), 4) for e in (0, 10, 18, 30)}
R["V8_vmax_vs_observed"] = {"vmax": 0.15, "path_accumulated_speed": round(4.12 / 20, 3),
                            "ratio": round(4.12 / 20 / 0.15, 2)}

# ---------------------------------------------------------------- V9: C++ 스택, 발 높이
R["V9_cpp_stack"] = {
    "pi_clock_lateral_drift_m": 1.70, "forward_m": 9.9,
    "lateral_over_forward": round(1.70 / 9.9, 3),
    "mean_heading_offset_deg_if_straight": round(math.degrees(math.atan(1.70 / 9.9)), 2),
}
R["V9_feet"] = {
    "pi_path_rise_events_per_swing": [round(1.4 / 41.2, 3), round(2.9 / 41.2, 3)],
    "note": "발이 15 mm 위로 올라가는 횟수가 에피소드당 1.4/2.9회, 스윙은 41.2회라 스윙 한 번당 0.03-0.07회",
}

# ---------------------------------------------------------------- V10: 접촉력 리플레이
R["V10_replay"] = {
    "pi_post": {"alternations": 34, "dominant_frac": 0.995, "slide": 0.09, "travel_train": 3.68},
    "pi_path": {"alternations": 32, "dominant_frac": 0.957, "slide": 0.123, "travel_replay": 2.32},
    "pi_clock": {"alternations": 30, "predicted_by_clock": round(2 * 20 / 1.4, 2), "dominant_frac": 0.78, "slide": 0.24},
    "pi_hw": {"corner_proxy": 0.66, "alternation_confirmed": False},
}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", OUT)
for k in ("V1_table1", "V4_duration_range_feasibility", "V4_advance_lower_bounds", "V4_speed_times_duration",
          "V4_reversal_rate"):
    print(k, json.dumps(R[k], ensure_ascii=False))
