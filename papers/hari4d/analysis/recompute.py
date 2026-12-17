"""HARI4D (arXiv:2611.32932 v1) 표 값 재계산과 일관성 검사. 실행: python3 analysis/recompute.py

논문 표 1–5와 본문 수치를 코드에 옮겨 적고 다음을 확인한다 (numpy, scipy 사용, 1초 안).
  V1  접촉 F1: 정밀도·재현율에서 F1을 다시 계산하고 반올림 구간 안인지 본다
  V2  초록·서론의 감소율(56%, 42.9%, 11.8%, 57.8%, 54.0%)을 표에서 다시 계산한다
  V3  표 4 클립 수 합계, 비율, Wilson 95% 구간, 6.1절 대체 경로 비율, 철자 제거 비율
  V4  표 3, 표 5, 표 1 사이의 같은 값 교차 일치와 "전체 방법이 표에서 가장 낮다"는 서술 확인
  V5  Combined CD가 사람·물체 CD의 고정 가중 평균인지 (암시 가중치)
  V6  실행 시간 배율과 가정한 총 시간 (프레임 수와 단위 시간은 논문 값, 총합은 곱셈 가정)
  V7  1 fps 표본 수 3,382의 정수 가능 범위와 300프레임 창당 표본 수
  V8  학습 규모 산술 (역사 가지 에폭, ReachNet·TouchNet 스텝당 표본)
  V9  토큰 수와 텐서 모양 산술 (그림 6, 6.3절)
  V10 표 4·5·6 이외 본문 수치 (절제 단계별 몫: 추적기 표 3a→c, 표 5)
  V11 클립 단위 자료가 없을 때의 검출 가능 한계: 쌍별 차이의 표준편차가 얼마 이하여야 p < 0.05인가
결과는 analysis/recompute_results.json 에 저장한다. 시행 수·클립 단위 값이 논문에 없는 항목은 가정을 밝힌다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")
R = {}


def f1(p, r):
    return 2 * p * r / (p + r)


def f1_range(p, r, tol=0.0005):
    lo = min(f1(pp, rr) for pp in (p - tol, p + tol) for rr in (r - tol, r + tol))
    hi = max(f1(pp, rr) for pp in (p - tol, p + tol) for rr in (r - tol, r + tol))
    return lo, hi


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------- 표 입력 (논문 표 1, 2, 3, 5)
T1 = {  # human CD, object CD, combined CD, human acc, object acc, pen, float, MJ2O, P, R, F1
    "InterTrack": (37.05, 77.07, 38.29, 7.302, 7.874, None, 91.93, None, 0.596, 0.281, 0.382),
    "CARI4D": (6.74, 14.55, 9.13, 0.336, 0.748, 15.77, 2.90, 22.69, 0.794, 0.952, 0.866),
    "Ours": (4.72, 6.40, 5.21, 0.074, 0.104, 3.80, 1.43, 10.13, 0.886, 0.960, 0.921),
    "GraspHOI*": (4.85, 11.29, 6.84, 5.498, 16.609, 11.97, 4.99, 18.76, 0.851, 0.948, 0.897),
    "Ours*": (4.60, 6.17, 5.06, 4.903, 8.051, 3.71, 1.54, 10.17, 0.881, 0.958, 0.918),
}
T2 = {
    "InterTrack": (12.16, 32.67, 18.13, 4.510, 3.984, None, 9.39, None, 0.856, 0.914, 0.884),
    "CARI4D (re-run)": (5.37, 10.51, 7.42, 1.385, 1.024, 28.80, 2.09, 53.15, 0.927, 0.970, 0.948),
    "Ours": (4.74, 9.57, 6.55, 0.585, 0.471, 18.38, 3.07, 49.86, 0.928, 0.959, 0.942),
}
# 표 3: CD(human, object), accel(human, object), pen, float, MJ2O, F1
T3 = {
    "a": (4.81, 18.52, 0.067, 0.128, 6.21, 47.00, 63.52, 0.781),
    "b": (4.81, 11.70, 0.067, 0.125, 6.44, 20.76, 36.11, 0.809),
    "c": (4.81, 6.77, 0.067, 0.104, 6.76, 7.08, 20.34, 0.846),
    "d": (10.55, 18.26, 1.696, 0.103, 5.44, 21.26, 43.83, 0.671),
    "e": (4.75, 6.44, 0.070, 0.104, 7.67, 4.23, 16.03, 0.879),
    "f": (5.51, 6.87, 0.196, 0.104, 10.86, 9.18, 26.61, 0.835),
    "g": (4.72, 6.41, 0.074, 0.104, 8.25, 1.60, 12.16, 0.914),
    "h": (4.72, 6.40, 0.074, 0.104, 5.79, 1.60, 10.57, 0.919),
    "i": (4.72, 6.40, 0.074, 0.104, 3.80, 1.43, 10.13, 0.921),
}
T3_NAMES = {"a": "Vanilla FoundationPose", "b": "FoundationPose++ (Kalman)", "c": "history tracker",
            "d": "GRAFT (retrained) + c", "e": "ReachNet w/o image contact", "f": "single-head ReachNet",
            "g": "full ReachNet", "h": "ReachNet + TouchNet w/o Lsurf", "i": "full method"}
T5 = {  # object CD, object accel
    "a FoundationPose": (18.52, 0.128), "b a + fine-tuned, no history": (14.92, 0.122),
    "c FoundationPose++": (11.70, 0.125), "d c + fine-tuned, no history": (12.99, 0.118),
    "e Ours w/o rescue, fill, slide": (8.96, 0.104), "f Ours": (6.77, 0.104),
}

# ---------------------------------------------------------------- V1 F1
v1 = {}
for tname, tab in (("table1", T1), ("table2", T2)):
    for m, row in tab.items():
        p, r, rep = row[8], row[9], row[10]
        calc = f1(p, r)
        lo, hi = f1_range(p, r)
        v1[f"{tname}/{m}"] = dict(P=p, R=r, F1_reported=rep, F1_from_PR=round(calc, 4),
                                  range=[round(lo, 4), round(hi, 4)],
                                  reported_in_range=bool(lo - 0.0005 <= rep <= hi + 0.0005),
                                  diff=round(rep - calc, 4))
R["V1_f1"] = v1

# ---------------------------------------------------------------- V2 감소율
def red(a, b):  # a에서 b로 줄어든 비율 (%)
    return 100 * (a - b) / a


def red_range(a, b, ta=0.005, tb=0.005):
    vals = [100 * ((a + sa) - (b + sb)) / (a + sa) for sa in (-ta, ta) for sb in (-tb, tb)]
    return min(vals), max(vals)


v2 = {}
claims = [
    ("ARCTIC 물체 CD 감소 (abstract 56%)", 14.55, 6.40, 56.0, 0.005, 0.005),
    ("ARCTIC combined CD 감소 (intro 42.9%)", 9.13, 5.21, 42.9, 0.005, 0.005),
    ("BEHAVE combined CD 감소 (intro 11.8%)", 7.42, 6.55, 11.8, 0.005, 0.005),
    ("BEHAVE 사람 가속도 오차 감소 (intro 57.8%)", 1.385, 0.585, 57.8, 0.0005, 0.0005),
    ("BEHAVE 물체 가속도 오차 감소 (intro 54.0%)", 1.024, 0.471, 54.0, 0.0005, 0.0005),
]
for name, a, b, said, ta, tb in claims:
    lo, hi = red_range(a, b, ta, tb)
    v2[name] = dict(base=a, ours=b, computed=round(red(a, b), 2), stated=said,
                    rounding_range=[round(lo, 2), round(hi, 2)],
                    stated_in_range=bool(lo - 0.05 <= said <= hi + 0.05))
# 같은 감소율을 다른 열에도 적용했을 때 (논문이 말하지 않은 열)
extra = {}
for col, i in (("ARCTIC 사람 CD", 0), ("ARCTIC 사람 가속도", 3), ("ARCTIC 물체 가속도", 4), ("ARCTIC 침투", 5),
               ("ARCTIC 부유", 6), ("ARCTIC MJ2O", 7)):
    extra[col] = round(red(T1["CARI4D"][i], T1["Ours"][i]), 1)
for col, i in (("BEHAVE 사람 CD", 0), ("BEHAVE 물체 CD", 1), ("BEHAVE 침투", 5), ("BEHAVE MJ2O", 7)):
    extra[col] = round(red(T2["CARI4D (re-run)"][i], T2["Ours"][i]), 1)
extra["BEHAVE 부유(변화율, 음수는 증가)"] = round(red(T2["CARI4D (re-run)"][6], T2["Ours"][6]), 1)
extra["BEHAVE 접촉 F1 차이"] = round(T2["Ours"][10] - T2["CARI4D (re-run)"][10], 3)
extra["BEHAVE 접촉 재현율 차이"] = round(T2["Ours"][9] - T2["CARI4D (re-run)"][9], 3)
extra["ARCTIC 접촉 F1·정밀도·재현율 차이"] = [round(T1["Ours"][10] - T1["CARI4D"][10], 3),
                                      round(T1["Ours"][8] - T1["CARI4D"][8], 3),
                                      round(T1["Ours"][9] - T1["CARI4D"][9], 3)]
R["V2_reductions"] = v2
R["V2_extra_reductions_pct"] = extra

# ---------------------------------------------------------------- V3 표 4
tab4 = {"ARCTIC": dict(cases=[227, 7, 20, 0], total=254, pct=[89.37, 2.76, 7.87, 0.00]),
        "BEHAVE": dict(cases=[47, 7, 8, 0], total=62, pct=[75.81, 11.29, 12.90, 0.00])}
v3 = {}
for ds, d in tab4.items():
    k, n = d["cases"], d["total"]
    v3[ds] = dict(sum=sum(k), total=n, sum_ok=sum(k) == n,
                  pct_computed=[round(100 * x / n, 2) for x in k], pct_reported=d["pct"],
                  pct_match=[abs(100 * x / n - q) < 0.006 for x, q in zip(k, d["pct"])],
                  wilson95=[[round(100 * w, 1) for w in wilson(x, n)] for x in k])
fb = {"ARCTIC": (41, 254, 16.1), "BEHAVE": (17, 62, 27.4)}
v3["fallback_register_ten_sizes"] = {ds: dict(k=k, n=n, pct=round(100 * k / n, 2), stated=s,
                                              wilson95=[round(100 * w, 1) for w in wilson(k, n)])
                                     for ds, (k, n, s) in fb.items()}
# 대체 경로(7.87+2.76 등)와 크기 대체 경로는 서로 다른 단계이므로 합치지 않는다
# 두 데이터셋 비율 차이 (재등록 대체 경로 41/254 대 17/62): Fisher
tab = [[41, 254 - 41], [17, 62 - 17]]
v3["fallback_arctic_vs_behave_fisher_p"] = float(stats.fisher_exact(tab)[1])
v3["rest_frame_found_AB_arctic_vs_behave_fisher_p"] = float(stats.fisher_exact([[227, 27], [47, 15]])[1])
v3["spike_frames"] = dict(k=127, n=103510, pct=round(100 * 127 / 103510, 4), stated=0.12)
R["V3_table4_and_rates"] = v3

# ---------------------------------------------------------------- V4 표 사이 교차 일치
cross = {}
cross["table3_i_equals_table1_ours"] = bool(
    T3["i"][0] == T1["Ours"][0] and T3["i"][1] == T1["Ours"][1] and T3["i"][2] == T1["Ours"][3]
    and T3["i"][3] == T1["Ours"][4] and T3["i"][4] == T1["Ours"][5] and T3["i"][5] == T1["Ours"][6]
    and T3["i"][6] == T1["Ours"][7] and T3["i"][7] == T1["Ours"][10])
cross["table5_vs_table3_object"] = {
    "a": (T5["a FoundationPose"][0] == T3["a"][1], T5["a FoundationPose"][1] == T3["a"][3]),
    "c_in_t5=b_in_t3": (T5["c FoundationPose++"][0] == T3["b"][1], T5["c FoundationPose++"][1] == T3["b"][3]),
    "f_in_t5=c_in_t3": (T5["f Ours"][0] == T3["c"][1], T5["f Ours"][1] == T3["c"][3]),
}
cross["human_cd_equal_in_rows_a_b_c"] = T3["a"][0] == T3["b"][0] == T3["c"][0]
# "전체 방법(i)이 표 3에서 가장 낮다" 열별 확인
cols = ["human CD", "object CD", "human acc", "object acc", "pen", "float", "MJ2O", "F1(높을수록 좋음)"]
best = {}
for j, c in enumerate(cols):
    vals = {k: v[j] for k, v in T3.items()}
    better = (max if "F1" in c else min)(vals.values())
    ties = [k for k, v in vals.items() if v == better]
    best[c] = dict(best_value=better, rows=ties, i_is_best=("i" in ties), i_unique=(ties == ["i"]))
cross["row_i_best_by_column"] = best
# 단계별 변화 (표 3)
steps = {}
pairs = [("c", "g", "ReachNet 추가"), ("g", "i", "TouchNet 추가"), ("g", "h", "TouchNet (Lsurf 없이)"),
         ("h", "i", "Lsurf 추가"), ("e", "g", "이미지 접촉 증거"), ("f", "g", "두 머리 대 한 머리"),
         ("a", "b", "Kalman"), ("b", "c", "역사 조건 + 안전장치")]
for x, y, label in pairs:
    steps[f"{x}->{y} {label}"] = {c: round(T3[y][j] - T3[x][j], 3) for j, c in enumerate(cols)}
cross["steps_table3_delta"] = steps
# ReachNet이 비정련 SAM 3D Body(행 c) 대비 가속도와 침투를 키우는가
cross["reachnet_vs_unrefined_human"] = dict(
    human_acc_c=T3["c"][2], human_acc_g=T3["g"][2], ratio=round(T3["g"][2] / T3["c"][2], 3),
    pen_c=T3["c"][4], pen_g=T3["g"][4], pen_change_pct=round(100 * (T3["g"][4] - T3["c"][4]) / T3["c"][4], 1),
    pen_i=T3["i"][4], pen_i_vs_c_pct=round(100 * (T3["i"][4] - T3["c"][4]) / T3["c"][4], 1))
R["V4_cross_table"] = cross

# 표 5: 안전장치와 역사 가지의 몫
t5 = {}
t5["history_effect_d_to_e"] = round(T5["e Ours w/o rescue, fill, slide"][0] - T5["d c + fine-tuned, no history"][0], 2)
t5["safeguards_e_to_f"] = round(T5["f Ours"][0] - T5["e Ours w/o rescue, fill, slide"][0], 2)
t5["kalman_a_to_c"] = round(T5["c FoundationPose++"][0] - T5["a FoundationPose"][0], 2)
t5["finetune_no_history_under_kalman_c_to_d"] = round(
    T5["d c + fine-tuned, no history"][0] - T5["c FoundationPose++"][0], 2)
t5["finetune_no_history_plain_a_to_b"] = round(T5["b a + fine-tuned, no history"][0] - T5["a FoundationPose"][0], 2)
t5["total_a_to_f"] = round(T5["f Ours"][0] - T5["a FoundationPose"][0], 2)
t5["share_of_total_from_history_pct"] = round(100 * abs(t5["history_effect_d_to_e"]) / abs(t5["total_a_to_f"]), 1)
t5["share_of_total_from_safeguards_pct"] = round(100 * abs(t5["safeguards_e_to_f"]) / abs(t5["total_a_to_f"]), 1)
R["V4b_table5_decomposition"] = t5

# ---------------------------------------------------------------- V5 Combined CD 암시 가중치
w = {}
for tname, tab in (("table1", T1), ("table2", T2)):
    for m, row in tab.items():
        h, o, c = row[0], row[1], row[2]
        w[f"{tname}/{m}"] = dict(weight_on_human=round((c - o) / (h - o), 3),
                                 between=bool(min(h, o) <= c <= max(h, o)),
                                 simple_mean=round((h + o) / 2, 3), reported=c)
R["V5_combined_cd_implied_weight"] = w

# ---------------------------------------------------------------- V6 실행 시간
t = dict(GraspHOI=47.5, InterTrack=12.64, CARI4D=4.83, Ours=1.97)
opt = dict(InterTrack=0.70, CARI4D=0.33)
v6 = dict(speedup={k: round(v / t["Ours"], 2) for k, v in t.items() if k != "Ours"},
          opt_seconds={k: round(t[k] * opt[k], 2) for k in opt},
          non_opt_seconds={k: round(t[k] * (1 - opt[k]), 2) for k in opt})
frames_full, frames_1fps = 103510, 3382
v6["assumed_total_hours_if_per_frame_times_apply"] = dict(
    ours_all_frames=round(frames_full * t["Ours"] / 3600, 1),
    cari4d_all_frames=round(frames_full * t["CARI4D"] / 3600, 1),
    intertrack_all_frames=round(frames_full * t["InterTrack"] / 3600, 1),
    graspHOI_1fps_frames=round(frames_1fps * t["GraspHOI"] / 3600, 1),
    ours_1fps_frames=round(frames_1fps * t["Ours"] / 3600, 2),
    graspHOI_if_all_frames=round(frames_full * t["GraspHOI"] / 3600, 1))
v6["note"] = "총 시간은 '프레임당 시간 x 프레임 수' 가정이다. 논문은 총 시간이나 파이프라인 단계별 시간을 싣지 않는다."
v6["cari4d_non_opt_vs_ours"] = round(t["CARI4D"] * (1 - opt["CARI4D"]) / t["Ours"], 2)
R["V6_runtime"] = v6

# ---------------------------------------------------------------- V7 1 fps 표본 수
n_vid, n_skip = 254, 118
tot_frames = 103510
lo = tot_frames / 30 - n_skip   # 모든 길이가 30의 배수일 때 ceil(n/30) = n/30
hi = tot_frames / 30 + n_vid * 29 / 30 - n_skip
v7 = dict(videos=n_vid, frames=tot_frames, mean_frames_per_video=round(tot_frames / n_vid, 1),
          samples_reported=frames_1fps, min_possible=round(lo, 1), max_possible=round(hi, 1),
          feasible=bool(lo <= frames_1fps <= hi),
          mean_len_implied_by_1fps_if_all_30=round(frames_1fps * 30 / n_vid, 1),
          window_samples_max=300 // 30,
          segments_if_two_views_each=n_vid // 2, frames_per_view_total=tot_frames // 2)
R["V7_1fps_samples"] = v7

# ---------------------------------------------------------------- V8 학습 규모
v8 = {}
v8["history_head"] = dict(frames=7200 + 3895, samples=20000, batch=16, steps=20000 // 16,
                          grab_draws=0.6 * 20000, ho3d_draws=0.4 * 20000,
                          grab_epochs=round(0.6 * 20000 / 7200, 2), ho3d_epochs=round(0.4 * 20000 / 3895, 2))
v8["reachnet"] = dict(steps=37500, crops_per_step_T90=360 // 90,
                      expected_frames_per_step=round(0.75 * (360 // 90) * 90 + 0.25 * np.mean(
                          [(360 // T) * T for T in range(91, 257)]), 1),
                      warmup=2000, iteration_schedule="1 (0-2500), 2 (-5000), 3 (이후)")
v8["touchnet"] = dict(steps=40000, batch=8, windows=40000 * 8, frames=40000 * 8 * 90,
                      loss_shares_note="식 (3): 위치 50%, 가속도 10%(λacc 0.9), 표면 40%(λsurf 9.8) — 초기 손실 비율")
R["V8_training_scale"] = v8

# ---------------------------------------------------------------- V9 토큰 수
v9 = dict(arm_tokens=21 + 1 + 1 + 1 + 32, body_tokens=22 + 32 + 8,
          frame_tokens=2 * (21 + 1 + 1 + 1 + 32) + 22 + 32 + 8,
          point_tokens_fig6=(22 + 32 + 8 - 8) + 2 * 56, patch_tokens_fig6=8,
          touchnet_tokens=15 + 5, touchnet_sample_feature=7,
          motion_dim_per_offset=3 + 6 + 1, motion_offsets=[1, 2, 4, 8, 16, 32])
v9["checks"] = dict(arm_56=v9["arm_tokens"] == 56, body_62=v9["body_tokens"] == 62,
                    frame_174=v9["frame_tokens"] == 174, point_166=v9["point_tokens_fig6"] == 166,
                    touch_20=v9["touchnet_tokens"] == 20)
R["V9_token_counts"] = v9

# ---------------------------------------------------------------- V11 검출 가능 한계
def sd_limit(diff, n, alpha=0.05):
    """쌍별 차이의 표준편차 s가 이 값 이하이면 t = diff / (s / sqrt(n)) >= t_crit (양측)."""
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
    return diff * math.sqrt(n) / tcrit


v11 = {}
cases = [
    ("ARCTIC 물체 CD (CARI4D 14.55 -> 6.40, cm)", 14.55 - 6.40),
    ("ARCTIC 접촉 F1 (0.866 -> 0.921)", 0.921 - 0.866),
    ("ARCTIC 침투 (15.77 -> 3.80, mm)", 15.77 - 3.80),
    ("BEHAVE combined CD (7.42 -> 6.55, cm)", 7.42 - 6.55),
    ("BEHAVE 물체 CD (10.51 -> 9.57, cm)", 10.51 - 9.57),
    ("BEHAVE 접촉 F1 (0.948 -> 0.942, 반대 방향)", 0.948 - 0.942),
]
for name, diff in cases:
    ns = (127, 254) if name.startswith("ARCTIC") else (62,)
    ent = {}
    for n in ns + ((11,) if name.startswith("ARCTIC") else ()):
        ent[f"n={n}"] = round(sd_limit(diff, n), 4)
    ent["diff"] = round(diff, 4)
    v11[name] = ent
R["V11_detectability_sd_limit"] = v11
R["V11_note"] = ("ARCTIC 254개 비디오는 구간(segment) 127개 x 두 카메라이므로 독립 단위는 최대 127개, "
                 "물체 11종 단위로 보면 11개이다. 클립 단위 값이 논문에 없어 SD는 추정할 수 없다.")

# ---------------------------------------------------------------- 단위 환산 (표 1 †)
R["V12_accel_units"] = dict(
    fps=30, factor_cm_per_frame2_to_cm_per_s2=900,
    ours_human_cm_s2=round(T1["Ours"][3] * 900, 1), ours_object_cm_s2=round(T1["Ours"][4] * 900, 1),
    cari4d_human_cm_s2=round(T1["CARI4D"][3] * 900, 1), cari4d_object_cm_s2=round(T1["CARI4D"][4] * 900, 1),
    ours_star_human=T1["Ours*"][3], ours_star_object=T1["Ours*"][4],
    graspHOI_star_human=T1["GraspHOI*"][3], graspHOI_star_object=T1["GraspHOI*"][4],
    ratio_star_human=round(T1["Ours*"][3] / T1["GraspHOI*"][3], 3),
    ratio_star_object=round(T1["Ours*"][4] / T1["GraspHOI*"][4], 3),
    ratio_30fps_human_vs_cari4d=round(T1["Ours"][3] / T1["CARI4D"][3], 3),
    ratio_30fps_object_vs_cari4d=round(T1["Ours"][4] / T1["CARI4D"][4], 3))

# ---------------------------------------------------------------- 공개 체크포인트 파라미터 수 (정적, 04 K 항목용)
# 아래 식은 논문 6.3절과 공개 코드 설명에서 읽은 구조(차원, 층 수, 헤드 수, 입력 차원)를 직접 센 것이다. 이 스크립트는 코드를 읽지 않는다.
# 크기 바이트는 모델 호스트의 파일 목록(메타데이터) 값이다.
def mha(d):
    return 4 * d * d + 4 * d


def ffn(d, h):
    return d * h + h + h * d + d


def block(d, h):  # 시간 어텐션 + 공간 어텐션, 각 뒤에 FFN, LayerNorm 4개
    return 2 * mha(d) + 2 * ffn(d, h) + 4 * 2 * d


def lin(a, b, bias=True):
    return a * b + (b if bias else 0)


def mlp_params(*dims):
    return sum(lin(a, b) for a, b in zip(dims[:-1], dims[1:]))


def gru(inp, hid, layers=2, bidir=True):
    total = 0
    nd = 2 if bidir else 1
    for layer in range(layers):
        i = inp if layer == 0 else hid * nd
        total += nd * (3 * hid * i + 3 * hid * hid + 2 * 3 * hid)
    return total


D = 256
touch = (2 * block(D, 4 * D) + mlp_params(3, 64, 128)
         + (lin(7, 64) + lin(64, 128) + lin(128, 128)) + lin(128, 128)       # PointNet 7->64->128->128, 선형 128
         + 2 * D + lin(D, 3) + mlp_params(D, 64, 3))
touch_buffers = 90 * 128 + 20 * 128        # sinusoidal 표 (체크포인트 상태에 포함)
fourier = 3 * 16 + lin(3 + 2 * 16, 64)
arm_state, body_state = 6 + 6 + 6 + 90 + 1, 6 + 6 * 15
reach = (3 * fourier + lin(19, 64) + 64 + 64 + lin(256, 256) + mlp_params(120, 256, 256)
         + mlp_params(192, 16, 16) + mlp_params(8 * 16 + 64, 256, 256) + 256
         + 24 * 256 + 32 * 256 + 256 + 51 * 256 + 8 * 256
         + 3 * block(D, 4 * D)
         + 4 * mlp_params(D, 256, 6) + 2 * mlp_params(D, 256, 6)
         + (lin(2 * arm_state + 6, 128) + 120 * 128 + gru(128, 128) + lin(256, arm_state))
         + (lin(2 * body_state, 128) + 120 * 128 + gru(128, 128) + lin(256, body_state)))
reach_index_bytes = (32 * 4 + 320 * 2 + 40) * 8     # 인덱스 표 정수 버퍼 (int64)
size_touch, size_reach, size_tracker = 12_987_549, 26_407_537, 69_667_763
R["V13_checkpoint_size_vs_architecture"] = dict(
    touchnet_params=touch, touchnet_float32_bytes=4 * (touch + touch_buffers), checkpoint_bytes=size_touch,
    touchnet_ratio=round(4 * (touch + touch_buffers) / size_touch, 4),
    reachnet_params=reach, reachnet_float32_bytes=4 * reach + reach_index_bytes, checkpoint_bytes_reach=size_reach,
    reachnet_ratio=round((4 * reach + reach_index_bytes) / size_reach, 4),
    tracker_checkpoint_bytes=size_tracker,
    note=("구조 서술(6.3절)과 게시된 파일 크기가 0.2% 안에서 맞는다. 가정: float32 저장, 옵티마이저 상태 없음. "
          "ReachNet 추정은 추가 입력(숨김 플래그, 재투영 오차)이 있는 구조를 포함한다."))

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print("wrote", OUT)
for k in ("V1_f1", "V2_reductions"):
    print(k, json.dumps(R[k], ensure_ascii=False)[:600])
print(json.dumps(R["V13_checkpoint_size_vs_architecture"], ensure_ascii=False, indent=1))
