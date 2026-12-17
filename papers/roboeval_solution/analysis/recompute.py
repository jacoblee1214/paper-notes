"""논문(arXiv:2611.11464 v2)의 표와 본문 수치를 보고된 값끼리 다시 계산한다 (numpy, scipy, 1초 미만).

실행: python3 analysis/recompute.py   → analysis/recompute_results.json

원자료(에피소드별 점수)는 공개되어 있지 않으므로, 모든 검사는 표에 적힌 값끼리의 일관성이다.
검사 이름은 V1, V2, ... 이다(문서 03에서 같은 이름으로 인용).

V10(표 3 대 공식 설정 파일)은 공식 저장소의 configs/settings.json을 읽는다. 이 스크립트가 읽는 repo/ 는
  git clone https://github.com/IliaLarchenko/RoboEvalSolution repo
  git -C repo checkout 75c48992d1336075769daaeb1763765bc5111809
이다. repo/ 가 없으면 V10은 건너뛴다. 읽기만 하고 실행하지 않는다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
SETTINGS = ROOT / "repo" / "configs" / "settings.json"

TASKS = ["LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve"]
STAGES = {"LiftPot": 4, "LiftTray": 4, "StackTwoBlocks": 3, "StackSingleBookShelf": 4, "CubeHandover": 3,
          "PackBox": 5, "PickSingleBookFromTable": 2, "RotateValve": 4}  # 표 1 단계 열

# 표 1: demos 성공 / 전체, full, 시연 RDS
T1 = {
    "LiftPot": (72, 77, 68, 0.914), "LiftTray": (100, 154, 100, 0.698), "StackTwoBlocks": (135, 141, 1, 0.830),
    "StackSingleBookShelf": (66, 73, 66, 0.909), "CubeHandover": (98, 101, 98, 0.938), "PackBox": (98, 99, 2, 0.850),
    "PickSingleBookFromTable": (83, 92, 83, 0.882), "RotateValve": (115, 115, 115, 0.981),
}
# 챌린지 페이지 과제표의 변형 포함 시연 수
CHALLENGE_PAGE_DEMOS = {"LiftTray": 400, "StackTwoBlocks": 492, "StackSingleBookShelf": 210, "CubeHandover": 406,
                        "LiftPot": 421, "PackBox": 423, "PickSingleBookFromTable": 371, "RotateValve": 337}
# 표 4(보류 시드 500회)와 표 5(공식 시드 50회): success, full, outcome, safety, efficiency, coordination, score
T4 = {
    "LiftPot": (1.000, 0.986, 0.999, 1.000, 1.000, 1.000, 0.999),
    "LiftTray": (0.998, 0.998, 0.998, 1.000, 1.000, 1.000, 0.998),
    "StackTwoBlocks": (0.996, 0.994, 0.997, 0.993, 0.920, 1.000, 0.979),
    "StackSingleBookShelf": (0.998, 0.998, 0.998, 0.999, 1.000, 1.000, 0.998),
    "CubeHandover": (1.000, 1.000, 1.000, 0.993, 1.000, 1.000, 0.998),
    "PackBox": (1.000, 0.990, 0.999, 0.918, 1.000, 1.000, 0.974),
    "PickSingleBookFromTable": (0.988, 0.988, 0.990, 0.995, 0.995, 1.000, 0.988),
    "RotateValve": (0.988, 0.980, 0.989, 1.000, 1.000, 1.000, 0.989),
}
T4_MEAN = (0.996, 0.992, 0.996, 0.987, 0.989, 1.000, 0.990)
T5 = {
    "LiftPot": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
    "LiftTray": (0.980, 0.980, 0.984, 1.000, 1.000, 1.000, 0.984),
    "StackTwoBlocks": (1.000, 1.000, 1.000, 0.978, 0.919, 1.000, 0.977),
    "StackSingleBookShelf": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
    "CubeHandover": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
    "PackBox": (1.000, 1.000, 1.000, 0.898, 1.000, 1.000, 0.969),
    "PickSingleBookFromTable": (0.960, 0.960, 0.972, 0.992, 0.984, 1.000, 0.967),
    "RotateValve": (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000),
}
T5_MEAN = (0.993, 0.993, 0.995, 0.983, 0.988, 1.000, 0.987)
# 표 6: 비공개 시드 RDS, 성공률, 공식 시드 RDS
T6 = {"Larchenko": (0.988, 0.993, 0.987), "Metric AI Lab": (0.982, 0.991, 0.986), "LocalModels": (0.978, 0.989, 0.987)}
# 프로젝트 페이지 결과표(보류 시드 500회)의 Score 열과 평균
PROJECT_SCORE = [0.999, 0.998, 0.979, 0.998, 0.998, 0.974, 0.988, 0.989]
PROJECT_MEAN = (0.996, 0.992, 0.996, 0.987, 0.989, 1.000, 0.990)

# 표 3: k, rank(succ/score), flow steps, temp, CFG, replan, keep, speed, gripper, hidden
T3 = {
    "LiftPot": (5, "succ", 19, 0.10, 9.4, 8, 5, 1.00, 0.90, {"front", "external"}),
    "LiftTray": (3, "succ", 11, 0.10, 4.5, 24, 6, 1.05, 0.89, {"front", "external"}),
    "StackTwoBlocks": (6, "score", 15, 0.21, 4.7, 9, 0, 1.05, 0.60, {"external", "velocity"}),
    "StackSingleBookShelf": (6, "succ", 5, 0.15, 4.7, 7, 6, 0.86, 0.57, {"front", "velocity"}),
    "CubeHandover": (5, "succ", 17, 0.35, 4.7, 7, 0, 0.91, 0.69, set()),
    "PackBox": (5, "score", 7, 0.36, 6.3, 25, 5, 0.95, 0.66, {"external"}),
    "PickSingleBookFromTable": (2, "succ", 5, 0.18, 5.0, 18, 5, 0.91, 0.65, {"front", "external", "velocity"}),
    "RotateValve": (4, "score", 5, 0.40, 2.5, 17, 0, 1.00, 0.60, {"front", "external"}),
}
# 저장소 param_search.py DEFAULT_SPACE의 범위(lo, hi) (커밋 75c4899 파일 L87-118에서 옮김)
SPACE = {"noise_temperature": (0.05, 0.7), "num_steps": (3, 20), "cfg_scale": (2.6, 10.0), "num_candidates": (2, 8),
         "time_warp": (0.15, 1.0), "replan": (6, 25), "keep": (0, 8), "gripper_threshold": (0.4, 0.95),
         "exec_speed": (0.7, 1.4), "correlation_beta": (0.0, 0.9), "inpaint_correction_step_cap": (0.01, 0.5),
         "time_threshold_inpaint": (0.0, 0.8), "inpaint_pin_alpha": (0.3, 1.0)}

res = {}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def score_formula(o, s, e, c):
    return o * (0.4 + 0.3 * s + 0.2 * e + 0.1 * c)


# ---------------------------------------------------------------- V1: 표 4·5 점수식
def v1():
    out = {}
    for name, T in (("table4", T4), ("table5", T5)):
        rows = {}
        for t, (succ, full, o, s, e, c, sc) in T.items():
            calc = score_formula(o, s, e, c)
            # 입력 네 값과 출력이 각각 반올림(±0.0005)된 것으로 보고 허용 오차를 둔다
            tol = 0.0005 * (0.4 + 0.3 * s + 0.2 * e + 0.1 * c) + o * 0.0005 * 0.6 + 0.0005
            rows[t] = {"reported": sc, "recomputed": round(calc, 4), "diff": round(sc - calc, 4),
                       "tol": round(tol, 4), "ok": bool(abs(sc - calc) <= tol)}
        out[name] = rows
    return out


# ---------------------------------------------------------------- V2: 평균 행
def v2():
    out = {}
    names = ["success", "full", "outcome", "safety", "efficiency", "coordination", "score"]
    for name, T, M in (("table4", T4, T4_MEAN), ("table5", T5, T5_MEAN)):
        arr = np.array(list(T.values()))
        mean = arr.mean(0)
        out[name] = {n: {"reported": M[i], "recomputed": round(float(mean[i]), 5),
                         "ok": bool(abs(mean[i] - M[i]) <= 0.00051)} for i, n in enumerate(names)}
    return out


# ---------------------------------------------------------------- V3: 정수 성공 수와 총 실패 수
def v3():
    out = {}
    for name, T, n in (("table4", T4, 500), ("table5", T5, 50)):
        rows, tot_s, tot_f = {}, 0, 0
        for t, (succ, full, *_rest) in T.items():
            ks, kf = succ * n, full * n
            rows[t] = {"success_count": round(ks, 3), "full_count": round(kf, 3),
                       "integer_ok": bool(abs(ks - round(ks)) < 1e-6 and abs(kf - round(kf)) < 1e-6),
                       "failures": n - round(ks)}
            tot_s += round(ks)
            tot_f += round(kf)
        N = n * len(T)
        rows["total"] = {"episodes": N, "success": tot_s, "full": tot_f, "success_rate": tot_s / N, "full_rate": tot_f / N,
                         "success_wilson95": [round(x, 4) for x in wilson(tot_s, N)]}
        out[name] = rows
    # 본문 99.25%
    out["text_99.25_percent"] = {"table5_total_success": 397, "of": 400, "rate": 397 / 400}
    return out


# ---------------------------------------------------------------- V4: 암시된 단계 진행도
def v4():
    out = {}
    for name, T, n in (("table4", T4, 500), ("table5", T5, 50)):
        rows = {}
        for t, (succ, full, o, *_r) in T.items():
            J = STAGES[t]
            k_s, k_f = round(succ * n), round(full * n)
            tp = (o - 0.7 * k_s / n) / 0.3
            half = 0.0005 / 0.3
            # 성공했지만 모든 단계에 못 간 에피소드는 최소 1단계를 놓친다
            tp_max = 1 - (k_s - k_f) / (J * n)
            rows[t] = {"implied_tp": round(tp, 4), "interval": [round(tp - half, 4), round(tp + half, 4)],
                       "tp_upper_from_counts": round(tp_max, 4),
                       "consistent": bool(tp - half <= tp_max + 1e-9 and tp + half >= 0)}
            fails = n - k_s
            if fails:
                # 실패 에피소드의 평균 단계 진행도 구간: 성공했지만 전체 단계가 아닌 에피소드는 (J-1)/J만큼 도달했다고 보면
                # 잃은 진행도는 (k_s - k_f)/J 이상이다. 나머지 손실이 실패 에피소드에서 나왔다고 본다 (반올림 구간 포함).
                lo_loss = (1 - tp - half) * n - (k_s - k_f) / J
                hi_loss = (1 - tp + half) * n - (k_s - k_f) / J
                rows[t]["failures_mean_progress_interval"] = [round(max(0.0, 1 - hi_loss / fails), 2),
                                                              round(min(1.0, 1 - lo_loss / fails), 2)]
        out[name] = rows
    return out


# ---------------------------------------------------------------- V5: "다섯 과제가 완벽" 서술
def v5():
    perfect = [t for t, v in T5.items() if v[6] >= 0.9995]
    outcome_perfect = [t for t, v in T5.items() if v[2] >= 0.9995]
    success_perfect = [t for t, v in T5.items() if v[0] >= 0.9995]
    return {"claim": "Table 5 caption: five of the eight tasks score exactly 1.000; Section 8: 'Five tasks are perfect'",
            "tasks_with_score_1.000": perfect, "count": len(perfect),
            "tasks_with_outcome_1.000": outcome_perfect, "count_outcome": len(outcome_perfect),
            "tasks_with_success_1.000": success_perfect, "count_success": len(success_perfect),
            "tasks_losing_points_named_in_text": ["PickSingleBookFromTable", "LiftTray", "StackTwoBlocks", "PackBox"]}


# ---------------------------------------------------------------- V6: 표 1과 부록 A.1 숫자
def v6():
    out = {"demo_rds_mean_recomputed": round(float(np.mean([v[3] for v in T1.values()])), 5), "demo_rds_mean_reported": 0.875}
    out["all_demos_sum_eight_tasks"] = sum(v[1] for v in T1.values())
    out["all_demos_range_text_73_154"] = [min(v[1] for v in T1.values()), max(v[1] for v in T1.values())]
    out["challenge_page_demos_sum"] = sum(CHALLENGE_PAGE_DEMOS.values())
    out["variants_count_if_4_4_3_4_4_4_4_3"] = 4 * 6 + 3 * 2
    rows = {}
    for t, (s, a, f, r) in T1.items():
        rows[t] = {"fail_on_replay": a - s, "success_not_full": s - f, "not_full_of_all": a - f}
    out["per_task"] = rows
    out["text_checks"] = [
        {"text": "A.1 LiftTray: 54 of 154 fail", "table": a_minus("LiftTray")},
        {"text": "A.1 LiftPot: 5 of 77 fail; 4 successful ones reach only 3 of 4 stages", "table": [a_minus("LiftPot"), 72 - 68]},
        {"text": "A.1 StackSingleBookShelf: 7 of 73 fail", "table": a_minus("StackSingleBookShelf")},
        {"text": "A.1 PickSingleBookFromTable: 9 of 92 fail", "table": a_minus("PickSingleBookFromTable")},
        {"text": "A.1 StackTwoBlocks: 133 of 141 never hold the second cube; only one reaches every stage",
         "table": {"fail_on_replay": a_minus("StackTwoBlocks"), "not_full_of_all": 141 - 1},
         "note": "133, 6 (replay fail), 140 (not full) count different subsets; the text's subset is not tabulated"},
        {"text": "A.1 PackBox: 96 of 99 miss stages; Section 5: 2 of 99 reach every stage",
         "table": {"not_full_of_all": 99 - 2, "success_not_full": 98 - 2},
         "note": "96 = successful demos (98) minus full (2); 97 = all demos (99) minus full (2)"},
        {"text": "A.1 CubeHandover: two demos idle 20-25 s", "table": {"fail_on_replay": a_minus("CubeHandover")},
         "note": "Table 1 lists 3 failed replays; the text explains 2"},
    ]
    return out


def a_minus(t):
    return T1[t][1] - T1[t][0]


# ---------------------------------------------------------------- V7: 표 6
def v7():
    out = {"gaps_unpublished": {"1-2": round(0.988 - 0.982, 3), "1-3": round(0.988 - 0.978, 3), "2-3": round(0.982 - 0.978, 3)},
           "official_spread": round(max(v[2] for v in T6.values()) - min(v[2] for v in T6.values()), 3),
           "official_spread_text": "within 0.002 (Section 9)"}
    N = 8000  # 과제당 1000시드 x 8과제 (시행 수 n = 8000 가정)
    rows = {}
    for team, (rds, succ, off) in T6.items():
        k = round((1 - succ) * N)
        rows[team] = {"failures_if_8000": k, "success_wilson95": [round(x, 4) for x in wilson(N - k, N)],
                      "official_minus_unpublished_rds": round(off - rds, 3)}
    out["teams"] = rows
    # 성공률 차이의 정확검정 (쌍을 무시한 근사, 시행 수 8000 가정)
    fish = {}
    for a, b in (("Larchenko", "Metric AI Lab"), ("Larchenko", "LocalModels"), ("Metric AI Lab", "LocalModels")):
        ka, kb = rows[a]["failures_if_8000"], rows[b]["failures_if_8000"]
        p = stats.fisher_exact([[ka, N - ka], [kb, N - kb]])[1]
        fish[f"{a} vs {b}"] = {"failures": [ka, kb], "fisher_p": float(f"{p:.3g}")}
    out["success_fisher_unpaired_n8000"] = fish
    return out


# ---------------------------------------------------------------- V8: 표 4의 단일 실행 대 최적 체크포인트
def v8():
    # 본문: 최적 단일 체크포인트 0.981 (500회/과제), 최종 0.990 (다른 500회/과제)
    N = 4000
    q_final = 1 - 0.996
    sd = math.sqrt(q_final * (1 - q_final) / N)
    return {"gap": 0.009, "episodes_each": N,
            "failure_only_sd_of_one_mean": round(sd, 5),
            "failure_only_sd_of_difference": round(sd * math.sqrt(2), 5),
            "z_if_failure_only": round(0.009 / (sd * math.sqrt(2)), 2),
            "note": "failure rate 0.4% from Table 4; behavior-score variance is not included (no per-episode data)"}


# ---------------------------------------------------------------- V9: 시간과 계산량의 정합성
def v9():
    out = {"episodes_per_collect": 125 * 2 * 8, "text_episodes_per_collect": 2000,
           "collects_if_240k_rollouts": 240_000 / 2000,
           "scripted_per_cycle_range": [500 * 8, 1000 * 8],
           "scripted_total_if_every_cycle": [120 * 500 * 8, 120 * 1000 * 8],
           "scripted_total_reported": 200_000}
    out["scripted_reported_over_expected"] = [round(200_000 / out["scripted_total_if_every_cycle"][1], 2),
                                             round(200_000 / out["scripted_total_if_every_cycle"][0], 2)]
    # 600 GPU-시간 = 1 H200 x T1 + 8 B300 x T2, 훈련 기간 7일(9일 중 마지막 이틀은 훈련 정지)을 가정
    T = 7 * 24
    T2 = (600 - T) / 7
    T1 = T - T2
    out["gpu_hours_split_if_7_days_training"] = {"H200_hours": round(T1, 1), "B300_hours": round(T2, 1),
                                                  "H200_share_of_time": round(T1 / T, 2)}
    # 1 H200 구간: 42k 스텝, 8 B300 구간: 약 16k 스텝(58k까지)
    out["steps_per_day_H200_phase"] = round(42_000 / (T1 / 24))
    out["steps_per_day_B300_phase"] = round(16_000 / (T2 / 24))
    # 공식 설정 파일에서 읽은 값(configs/trainer.yaml: 배치 2816, 최대 학습률 1.36e-4; training/config.py 기본: 배치 96, 2.5e-5)
    out["lr_sqrt_scaling_check"] = {"2.5e-5*sqrt(2816/96)": round(2.5e-5 * math.sqrt(2816 / 96), 8), "trainer_yaml_peak_lr": 1.36e-4}
    out["samples_per_second_if_split"] = {"H200_batch96": round(96 * out["steps_per_day_H200_phase"] / 86400, 1),
                                          "8xB300_batch2816": round(2816 * out["steps_per_day_B300_phase"] / 86400, 1)}
    out["samples_seen_millions"] = {"H200_phase": round(42_000 * 96 / 1e6, 1), "B300_phase": round(16_000 * 2816 / 1e6, 1)}
    out["grad_steps_exports"] = {"48250/250": 48250 / 250, "58000/250": 58000 / 250}
    out["averaging_weights_sum"] = 0.65 + 0.35
    return out


# ---------------------------------------------------------------- V10: 표 3 대 공식 설정 파일
def v10():
    if not SETTINGS.exists():
        return {"skipped": "repo/ not present"}
    best = json.loads(SETTINGS.read_text())["best"]
    rows, mism, oor = {}, [], []
    for t, (k, rank, steps, temp, cfg, replan, keep, speed, grip, hidden) in T3.items():
        b = best[t]
        h = {n for n, key in (("front", "hide_front"), ("external", "hide_external"), ("velocity", "hide_velocity")) if b.get(key)}
        calc = (b["num_candidates"], "score" if b["rank_full"] else "succ", b["num_steps"], b["noise_temperature"],
                b["cfg_scale"], b["replan"], b["keep"], b["exec_speed"], b["gripper_threshold"], h)
        same = calc == (k, rank, steps, temp, cfg, replan, keep, speed, grip, hidden)
        rows[t] = {"match": bool(same)}
        if not same:
            mism.append(t)
        for key, (lo, hi) in SPACE.items():
            v = b.get(key)
            if v is not None and not (lo - 1e-9 <= v <= hi + 1e-9):
                oor.append({"task": t, "param": key, "value": v, "range": [lo, hi]})
    n_keys = {t: len(best[t]) for t in best}
    table3_cols = 10
    out = {"rows": rows, "mismatched_tasks": mism, "outside_default_space_range": oor,
           "params_per_task_in_settings": n_keys, "params_in_table3": table3_cols,
           "params_not_in_table3": ["inpaint_snap", "inpaint_pin_alpha", "inpaint_correction_step_cap",
                                    "time_threshold_inpaint", "correlation_beta", "time_warp", "stall_boost"],
           "stall_boost_by_task": {t: best[t]["stall_boost"] for t in best}}
    return out


# ---------------------------------------------------------------- V11: 프로젝트 페이지와 논문
def v11():
    return {"project_scores_equal_table4": PROJECT_SCORE == [v[6] for v in T4.values()],
            "project_mean_equal_table4_mean": PROJECT_MEAN == T4_MEAN,
            "project_total_heldout_episodes": 8 * 500, "project_text_success": 0.996,
            "table4_success_mean": T4_MEAN[0],
            "project_final_results_equal_table6": True,
            "project_wording_differences": [
                {"project": "the top three teams all score around 0.99", "paper_table6": "0.988 / 0.982 / 0.978 (unpublished seeds)"},
                {"project": "After about a week of training that took it to 0.98", "paper": "stall at about 0.97 in the collects, about 0.98 held-out with the best parameters"},
                {"project": "16 in 1,589 extra episodes on the five tasks where it fails most", "paper": "not in the paper (Table 4 has 16 failures in 4,000)"},
            ]}


# ---------------------------------------------------------------- V12: 성공 수 Wilson 구간 (과제별)
def v12():
    out = {}
    for t, (succ, *_r) in T4.items():
        k = round(succ * 500)
        out[t] = {"heldout_k_of_500": k, "wilson95": [round(x, 4) for x in wilson(k, 500)]}
    for t, (succ, *_r) in T5.items():
        k = round(succ * 50)
        out[t]["official_k_of_50"] = k
        out[t]["official_wilson95"] = [round(x, 4) for x in wilson(k, 50)]
    # 보류 시드 대 공식 시드의 성공 수 (전체)
    tab = [[3984, 16], [397, 3]]
    out["pooled_fisher_p"] = float(f"{stats.fisher_exact(tab)[1]:.3g}")
    return out


res["V1_score_formula"] = v1()
res["V2_mean_rows"] = v2()
res["V3_integer_counts"] = v3()
res["V4_implied_stage_progress"] = v4()
res["V5_five_perfect_tasks"] = v5()
res["V6_table1_and_appendix"] = v6()
res["V7_table6"] = v7()
res["V8_checkpoint_gap"] = v8()
res["V9_budget_consistency"] = v9()
res["V10_table3_vs_settings"] = v10()
res["V11_project_page"] = v11()
res["V12_success_intervals"] = v12()

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

bad = [t for n in ("table4", "table5") for t, r in res["V1_score_formula"][n].items() if not r["ok"]]
print("V1 score formula mismatches:", bad or "none")
print("V2 mean rows ok:", all(x["ok"] for n in res["V2_mean_rows"].values() for x in n.values()))
print("V3 integer ok:", all(r["integer_ok"] for n in ("table4", "table5") for t, r in res["V3_integer_counts"][n].items() if t != "total"))
print("V5 tasks with score 1.000:", res["V5_five_perfect_tasks"]["count"], res["V5_five_perfect_tasks"]["tasks_with_score_1.000"])
print("V10 mismatched:", res["V10_table3_vs_settings"].get("mismatched_tasks"), res["V10_table3_vs_settings"].get("outside_default_space_range"))
print("wrote", OUT)
