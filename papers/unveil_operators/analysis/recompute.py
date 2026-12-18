"""UNVEIL (arXiv:2612.08583 v1) 표·본문 수치 재계산. numpy, scipy만 쓰고 수 초 안에 끝난다.

V1  초록·본문 수치와 표 1의 대응, 우연 대비 배수
V2  표 2 소거 차이(↓) 12칸과 본문 서술
V3  그림 3 막대(그림 판독 값)와 표 1·A.3의 대응, 그림의 우연 기준
V4  그림 A.1 히스토그램(그림 판독 값): 492명 분포와 본문의 522명
V5  상수 예측기 기준선: 평균 예측기와 MedAE를 가장 작게 하는 상수 (운영자 단위, 무작위 99명 시험 집합 반복)
V6  처음 보는 운영자 성별 정확도의 운영자 단위 Wilson 구간과 비교 검정 (시험 운영자 99명 가정)
V7  같은 운영자 프로토콜에서 성별·회귀 값과 재식별 값의 관계
V8  공개 코드의 분할 행 수 산술(README 행 수, 논문 전체 142,220)
V9  표 4·A.4: 익명화 전후 비율, '전체' 값의 구성
V10 표 A.5: 격차 18칸, 0.9/0.1 가중 전체 성공률
V11 설문 100명 비율의 정수 가능성과 Wilson 구간
V12 표 3 상관의 설명 분산과 활동 하나 안의 유의 수준

실행: python3 analysis/recompute.py  (먼저 analysis/digitize_figures.py 결과 digitize_results.json이 있어야 함)
결과: analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
DIG = json.loads((ANA / "digitize_results.json").read_text(encoding="utf-8"))
OUT = ANA / "recompute_results.json"

# ---------------------------------------------------------------- 표 값 (v1)
# (gender acc, weight MedAE kg, height MedAE cm, age MedAE yr, reid top1, reid top5, linkage)
T1 = {
    "SOMA": {"unseen": (83.4, 5.3, 3.9, 2.1, None, None, None), "seen": (96.0, 1.9, 1.9, 1.6, 97.2, 98.8, 92.4)},
    "OmniRetarget": {"unseen": (80.9, 6.3, 5.1, 1.8, None, None, None), "seen": (94.6, 4.3, 3.2, 1.7, 90.5, 95.6, 88.7)},
    "GMR": {"unseen": (76.1, 8.4, 5.7, 2.6, None, None, None), "seen": (91.0, 4.2, 4.1, 1.9, 90.8, 97.2, 90.2)},
}
TA3 = {
    "MLP": {"unseen": (79.4, 7.4, 5.1, 3.2, None, None, None), "seen": (87.6, 4.9, 2.8, 2.1, 85.3, 95.2, 81.7)},
    "GaitGraph": {"unseen": (74.8, 8.7, 6.1, 3.3, None, None, None), "seen": (83.4, 6.9, 5.3, 2.7, 88.4, 97.1, 87.6)},
    "SGN": {"unseen": (78.2, 6.9, 4.7, 2.5, None, None, None), "seen": (81.4, 3.0, 3.1, 2.2, 80.0, 90.0, 80.1)},
    "DSGCN": {"unseen": (79.0, 7.1, 4.4, 2.2, None, None, None), "seen": (82.8, 4.8, 2.8, 1.7, 95.9, 98.0, 91.1)},
}
# 표 2: (seen gender, unseen gender, top1, top5) 와 논문이 적은 감소량
T2 = {
    "full": ((96.0, 83.4, 97.2, 98.8), None),
    "no_kinematic_encoding": ((94.1, 81.2, 93.0, 98.1), (1.9, 2.2, 4.2, 0.7)),
    "no_hierarchical_graph": ((93.9, 81.3, 94.7, 98.0), (2.1, 2.1, 2.5, 0.8)),
    "no_temporal_aggregation": ((87.7, 76.9, 86.7, 94.7), (8.3, 6.5, 10.5, 4.1)),
}
# 표 3: (feature, r, r_partial)
T3 = {
    "Age": [("waist_rom", -0.30, -0.25), ("hip_peak_vel", -0.29, -0.28), ("waist_mean_vel", -0.27, -0.23)],
    "Height": [("root_translate_rom", -0.25, -0.25), ("root_translate_peak_vel", -0.19, -0.18), ("ankle_peak_vel", -0.16, -0.14)],
    "Weight": [("root_translate_peak_vel", -0.25, -0.20), ("waist_rom", -0.20, -0.14), ("wrist_mean_vel", -0.15, -0.08)],
    "Gender": [("ankle_rom", -0.31, -0.18), ("wrist_rom", -0.14, -0.13), ("shoulder_rom", -0.11, -0.10)],
}
# 표 4
T4 = {
    "original": dict(reid=97.2, linkage=92.4, gender=83.4, age=2.1, height=3.9, weight=5.3, action=88.7, tracking=91.8, acc=10.4, jerk=836),
    "anonymized": dict(reid=16.8, linkage=53.1, gender=51.8, age=5.4, height=7.7, weight=8.5, action=80.0, tracking=72.3, acc=5.2, jerk=278),
}
# 표 A.4: category -> (original, anonymized, delta)
TA4 = {
    "Gestures": (98.8, 93.4, -5.4), "Basic locomotion styles": (99.2, 86.6, -12.6), "Object interaction": (93.7, 75.4, -18.3),
    "Baseline": (71.4, 52.9, -18.5), "Basic locomotion neutral": (91.1, 70.3, -20.8), "Object manipulation": (96.4, 55.4, -41.0),
}
TA4_OVERALL = (91.8, 72.3, -19.5)
# 표 A.5: (arch, trained_on) -> attr -> (tails, mid, gap)
TA5 = {
    ("BC-RNN", "original"): {"Age": (30.0, 49.6, 19.6), "Height": (35.1, 45.8, 10.7), "Weight": (35.7, 45.3, 9.6)},
    ("BC-RNN", "anonymized"): {"Age": (32.4, 43.5, 11.1), "Height": (36.4, 41.5, 5.1), "Weight": (38.9, 40.5, 1.6)},
    ("BC-Trans.", "original"): {"Age": (56.6, 74.0, 17.4), "Height": (60.8, 70.7, 9.9), "Weight": (65.1, 69.2, 4.1)},
    ("BC-Trans.", "anonymized"): {"Age": (59.1, 70.4, 11.3), "Height": (65.2, 67.6, 2.4), "Weight": (63.7, 66.4, 2.7)},
}

# 공개 코드(README·create_splits.py)의 분할 수
SPLIT = dict(raw_actors=522, eligible=492, skipped=30, pure_train=294, seen_val=99, unseen_test=99,
             train_rows=111_857, val_rows=15_233, test_rows=15_002, paper_total=142_220)
N_TEST_OPERATORS = 99   # 공개 코드 기준. 논문은 시험 운영자 수를 적지 않음(가정)
N_REID_CLASSES = 393    # 부록 A.2와 코드(294 + 99)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def r1(x, d=1):
    return None if x is None else round(float(x), d)


# ---------------------------------------------------------------- V1
def v1():
    s = T1["SOMA"]
    chance_393, chance_522 = 100 / N_REID_CLASSES, 100 / SPLIT["raw_actors"]
    return {
        "abstract_vs_table1": {
            "reid_top1": (97.2, s["seen"][4]), "gender_seen": (96.0, s["seen"][0]), "gender_unseen": (83.4, s["unseen"][0]),
            "age_height_weight_unseen": ((2.1, 3.9, 5.3), (s["unseen"][3], s["unseen"][2], s["unseen"][1])),
        },
        "reid_chance_percent": {"1/393": round(chance_393, 4), "1/522": round(chance_522, 4), "paper_text": 0.2},
        "reid_multiple_of_chance": {"vs_1/393": round(97.2 / chance_393, 1), "vs_1/522": round(97.2 / chance_522, 1),
                                    "vs_0.2pct": round(97.2 / 0.2, 1), "paper_text": "~400x"},
        "gender_pp_above_50": round(83.4 - 50, 1),
        "linkage_eer_if_acc_at_eer_threshold": round(100 - 92.4, 1),
    }


# ---------------------------------------------------------------- V2
def v2():
    full = T2["full"][0]
    rows = {}
    ok = True
    for k, (vals, drops) in T2.items():
        if drops is None:
            continue
        rec = tuple(round(f - v, 1) for f, v in zip(full, vals))
        rows[k] = {"recomputed_drop": rec, "paper_drop": drops, "match": rec == drops}
        ok &= rec == drops
    return {"rows": rows, "all_match": ok, "full_row_equals_table1_soma": full == (96.0, 83.4, 97.2, 98.8)}


# ---------------------------------------------------------------- V3
def v3():
    f3 = DIG["fig3"]
    tab = {"UNVEIL": T1["SOMA"], **TA3}
    idx_c = {"Gender (unseen ops)": ("unseen", 0), "Re-ID Top-1": ("seen", 4), "Re-ID Top-5": ("seen", 5), "Linkage": ("seen", 6)}
    idx_r = {"Age MedAE (yr)": ("unseen", 3), "Height MedAE (cm)": ("unseen", 2), "Weight MedAE (kg)": ("unseen", 1)}
    diffs = []
    for name, (proto, i) in idx_c.items():
        for m, v in f3["classification"][name]["values_percent"].items():
            diffs.append(abs(v - tab[m][proto][i]))
    for name, (proto, i) in idx_r.items():
        for m, v in f3["regression"][name]["values"].items():
            diffs.append(abs(v - tab[m][proto][i]))
    chance = {k: v["chance_percent"] for k, v in f3["classification"].items()}
    mean_pred = {k: v["mean_predictor_medae"] for k, v in f3["regression"].items()}
    worse = {k: v["models_worse_than_mean_predictor"] for k, v in f3["regression"].items() if v["models_worse_than_mean_predictor"]}
    return {"n_bars": len(diffs), "max_abs_diff_vs_tables": round(max(diffs), 3),
            "chance_percent_fig3": chance, "implied_N_for_reid_chance": round(100 / chance["Re-ID Top-1"], 1),
            "implied_N_for_top5_chance": round(500 / chance["Re-ID Top-5"], 1),
            "mean_predictor_medae_fig3": mean_pred, "models_worse_than_mean_predictor": worse}


# ---------------------------------------------------------------- V4, V5
def operator_values(attr, jitter=False, rng=None):
    a = DIG["figA1"][attr]
    edges, counts = a["bin_lower_edges"], a["counts"]
    vals = []
    for e, c in zip(edges, counts):
        if jitter:
            width = 2 if e == edges[-1] else 1   # 마지막 칸은 위 끝값을 포함
            vals.extend((e + rng.random(c) * width).tolist())
        else:
            vals.extend([e] * c)
    return np.array(vals, dtype=float)


def best_constant_medae(x, grid_step=0.05):
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    grid = np.arange(lo, hi + grid_step, grid_step)
    med = np.array([np.median(np.abs(x - c)) for c in grid])
    j = int(np.argmin(med))
    return float(grid[j]), float(med[j])


def v4():
    out = {}
    for attr in ("age", "height", "weight"):
        x = operator_values(attr)
        a = DIG["figA1"][attr]
        out[attr] = {"n": int(len(x)), "min_bin": a["bin_lower_edges"][0], "max_bin_upper": a["last_bin_includes_upper_edge"],
                     "mean": round(float(x.mean()), 2), "median": float(np.median(x)), "sd": round(float(x.std(ddof=1)), 2),
                     "mode_bin": int(a["bin_lower_edges"][int(np.argmax(a["counts"]))]), "mode_count": int(max(a["counts"]))}
    ages = operator_values("age")
    out["age"]["share_24_to_28"] = round(float(np.mean((ages >= 24) & (ages <= 28))), 3)
    out["gender"] = DIG["figA1"]["gender"]
    out["gender"]["majority_share"] = round(max(out["gender"].values()) / sum(out["gender"].values()), 4)
    out["total_vs_text"] = {"figA1_total": out["age"]["n"], "text_operators": SPLIT["raw_actors"], "code_eligible": SPLIT["eligible"]}
    return out


def v5(R=2000, seed=0):
    rng = np.random.default_rng(seed)
    unveil = {"age": 2.1, "height": 3.9, "weight": 5.3}
    base = {m: {"age": TA3[m]["unseen"][3], "height": TA3[m]["unseen"][2], "weight": TA3[m]["unseen"][1]} for m in TA3}
    fig3 = {"age": DIG["fig3"]["regression"]["Age MedAE (yr)"]["mean_predictor_medae"],
            "height": DIG["fig3"]["regression"]["Height MedAE (cm)"]["mean_predictor_medae"],
            "weight": DIG["fig3"]["regression"]["Weight MedAE (kg)"]["mean_predictor_medae"]}
    out = {}
    for attr in ("age", "height", "weight"):
        x = operator_values(attr)
        c_best, med_best = best_constant_medae(x)
        pop = {
            "mean_predictor_medae": round(float(np.median(np.abs(x - x.mean()))), 3),
            "median_predictor_medae": round(float(np.median(np.abs(x - np.median(x)))), 3),
            "best_constant": round(c_best, 2), "best_constant_medae": round(med_best, 3),
            "mean_predictor_mae": round(float(np.mean(np.abs(x - x.mean()))), 3),
            "median_predictor_mae": round(float(np.mean(np.abs(x - np.median(x)))), 3),
        }
        sims = {k: [] for k in ("mean_medae", "best_medae", "median_mae", "mean_mae", "best_medae_jitter", "best_medae_clipweighted")}
        n = len(x)
        for _ in range(R):
            perm = rng.permutation(n)
            te, tr = perm[:N_TEST_OPERATORS], perm[N_TEST_OPERATORS:]
            xtr, xte = x[tr], x[te]
            c_mean, c_med = xtr.mean(), np.median(xtr)
            c_b, _ = best_constant_medae(xtr, grid_step=0.25)
            sims["mean_medae"].append(np.median(np.abs(xte - c_mean)))
            sims["best_medae"].append(np.median(np.abs(xte - c_b)))
            sims["median_mae"].append(np.mean(np.abs(xte - c_med)))
            sims["mean_mae"].append(np.mean(np.abs(xte - c_mean)))
            # 칸 안 위치를 균등하게 흩뜨린 경우(정수 값이 아닐 가능성)
            xj = operator_values(attr, jitter=True, rng=rng)
            cj, _ = best_constant_medae(xj[tr], grid_step=0.25)
            sims["best_medae_jitter"].append(np.median(np.abs(xj[te] - cj)))
            # 시퀀스 수가 운영자마다 다를 때(로그정규 가중, 속성과 독립 가정)의 가중 중앙값
            w = rng.lognormal(0.0, 0.7, size=N_TEST_OPERATORS)
            err = np.abs(xte - c_b)
            order = np.argsort(err)
            cw = np.cumsum(w[order]) / w.sum()
            sims["best_medae_clipweighted"].append(err[order][np.searchsorted(cw, 0.5)])
        summ = {k: {"median": round(float(np.median(v)), 3), "p2.5": round(float(np.percentile(v, 2.5)), 3),
                    "p97.5": round(float(np.percentile(v, 97.5)), 3)} for k, v in sims.items()}
        share_unveil_beats_best = float(np.mean(np.array(sims["best_medae"]) > unveil[attr]))
        out[attr] = {"population_492": pop, "split_99_test_R": R, "simulated": summ,
                     "unveil_unseen_medae": unveil[attr], "fig3_mean_predictor_medae": fig3[attr],
                     "baselines_unseen_medae": {m: base[m][attr] for m in base},
                     "share_of_splits_where_best_constant_worse_than_unveil": round(share_unveil_beats_best, 3),
                     "unveil_reduction_vs_fig3_mean_predictor_pct": round(100 * (1 - unveil[attr] / fig3[attr]), 1),
                     "unveil_reduction_vs_best_constant_pct": round(100 * (1 - unveil[attr] / summ["best_medae"]["median"]), 1)}
    return out


# ---------------------------------------------------------------- V6
def v6():
    n = N_TEST_OPERATORS
    entries = {"UNVEIL (SOMA)": 83.4, "OmniRetarget": 80.9, "GMR": 76.1, "MLP": 79.4, "GaitGraph": 74.8, "SGN": 78.2, "DSGCN": 79.0,
               "w/o kinematic encoding": 81.2, "w/o hierarchical graph": 81.3, "w/o temporal aggregation": 76.9,
               "anonymized (Tab. 4)": 51.8}
    out = {"assumption": "operator-level accuracy = clip-level accuracy, one vote per operator, n = 99 (code split)", "rows": {}}
    k_u = round(0.834 * n)
    for name, acc in entries.items():
        k = round(acc / 100 * n)
        lo, hi = wilson(k, n)
        row = {"acc": acc, "k_of_99": k, "wilson95_operator": (round(100 * lo, 1), round(100 * hi, 1))}
        if not name.startswith("UNVEIL"):
            _, p = stats.fisher_exact([[k_u, n - k_u], [k, n - k]])
            row["fisher_p_vs_unveil"] = round(float(p), 4)
        out["rows"][name] = row
    # 시퀀스 단위(15,002개를 독립으로 본 경우)의 구간: 하한 쪽 비교용
    kc = round(0.834 * SPLIT["test_rows"])
    lo, hi = wilson(kc, SPLIT["test_rows"])
    out["clip_level_if_independent"] = {"n": SPLIT["test_rows"], "wilson95": (round(100 * lo, 2), round(100 * hi, 2))}
    # 부분 표본 20명(익명화 평가·소거 실험의 공개 코드 설정)일 때
    for acc in (51.8, 83.4):
        k = round(acc / 100 * 20)
        lo, hi = wilson(k, 20)
        out[f"n20_acc{acc}"] = {"k": k, "wilson95": (round(100 * lo, 1), round(100 * hi, 1))}
    lo, hi = wilson(round(0.834 * n), n)
    out["unveil_minus_mlp_needed_for_p05"] = None
    for delta in np.arange(0, 40, 0.5):
        k2 = round((83.4 - delta) / 100 * n)
        if stats.fisher_exact([[k_u, n - k_u], [k2, n - k2]])[1] < 0.05:
            out["unveil_minus_mlp_needed_for_p05"] = round(float(delta), 1)
            break
    return out


# ---------------------------------------------------------------- V7
def v7():
    out = {}
    for m, d in {"UNVEIL": T1["SOMA"], "OmniRetarget": T1["OmniRetarget"], "GMR": T1["GMR"], **TA3}.items():
        g, top1 = d["seen"][0], d["seen"][4]
        out[m] = {"seen_gender": g, "seen_reid_top1": top1, "gender_minus_reid": round(g - top1, 1),
                  "lookup_gender_lower_bound": top1,
                  "lookup_regression_medae_if_top1_over_50": 0.0 if top1 > 50 else None,
                  "seen_medae_reported": {"weight": d["seen"][1], "height": d["seen"][2], "age": d["seen"][3]}}
    return out


# ---------------------------------------------------------------- V8
def v8():
    s = SPLIT
    n_unseen = math.ceil(0.2 * s["eligible"])
    n_seen_val = math.ceil(0.25 * (s["eligible"] - n_unseen))
    counts_ok = (n_unseen == s["unseen_test"], n_seen_val == s["seen_val"], s["eligible"] - n_unseen - n_seen_val == s["pure_train"])
    # 가설 A: 공개 create_splits.py대로 학습 목록에 seen_val 배우의 원본·거울 사본이 모두 들어감
    a_test_mirrors_plus_skipped = s["paper_total"] - s["train_rows"] - s["test_rows"]
    a_skipped_if_full_mirror = a_test_mirrors_plus_skipped - s["test_rows"]
    a_pure_train_originals_if_full_mirror = (s["train_rows"] - 2 * s["val_rows"]) / 2
    # 가설 B: 학습 목록에 seen_val 배우가 없음(README의 80/20 서술만 맞는 경우)
    b_remaining = s["paper_total"] - s["train_rows"] - s["val_rows"] - s["test_rows"]
    b_pure_train_originals_if_full_mirror = s["train_rows"] / 2
    b_total_if_full_mirror = s["train_rows"] + 2 * s["val_rows"] + 2 * s["test_rows"]
    eval_rows = s["val_rows"] - round(0.8 * s["val_rows"])
    return {
        "actor_partition_reproduced_from_code_fractions": all(counts_ok),
        "per_actor_originals": {"seen_val": round(s["val_rows"] / s["seen_val"], 1), "unseen_test": round(s["test_rows"] / s["unseen_test"], 1)},
        "A_code_as_written": {"test_mirrors_plus_skipped_rows": a_test_mirrors_plus_skipped,
                              "skipped_rows_if_every_test_original_has_mirror": a_skipped_if_full_mirror,
                              "pure_train_originals_per_actor_if_full_mirror": round(a_pure_train_originals_if_full_mirror / s["pure_train"], 1)},
        "B_train_excludes_seen_val": {"rows_left_for_all_unused_mirrors_and_skipped": b_remaining,
                                      "pure_train_originals_per_actor_if_full_mirror": round(b_pure_train_originals_if_full_mirror / s["pure_train"], 1),
                                      "total_if_every_original_has_mirror": b_total_if_full_mirror},
        "seen_ops_eval_rows_approx": eval_rows,
        "train_rows_per_epoch_in_code": s["train_rows"] + round(0.8 * s["val_rows"]),
    }


# ---------------------------------------------------------------- V9
def v9():
    o, a = T4["original"], T4["anonymized"]
    cats = list(TA4.values())
    deltas_ok = all(round(an - orig, 1) == d for orig, an, d in cats)
    macro_o = float(np.mean([c[0] for c in cats]))
    macro_a = float(np.mean([c[1] for c in cats]))
    return {
        "acc_ratio": round(a["acc"] / o["acc"], 3), "jerk_ratio": round(a["jerk"] / o["jerk"], 4),
        "action_drop_pp": round(o["action"] - a["action"], 1), "tracking_drop_pp": round(o["tracking"] - a["tracking"], 1),
        "tableA4_deltas_match": deltas_ok,
        "tableA4_overall_vs_unweighted_mean_of_six": {"original": (TA4_OVERALL[0], round(macro_o, 2)), "anonymized": (TA4_OVERALL[1], round(macro_a, 2))},
        "tableA4_overall_delta_match": round(TA4_OVERALL[1] - TA4_OVERALL[0], 1) == TA4_OVERALL[2],
        "regression_increase_pct": {k: round(100 * (a[k] / o[k] - 1), 1) for k in ("age", "height", "weight")},
        "original_row_protocols": {"reid": "seen-ops (Tab.1)", "linkage": "seen-ops (Tab.1)", "gender": "unseen-ops (Tab.1)",
                                   "age/height/weight": "unseen-ops (Tab.1)"},
        "reid_chance_by_gallery": {"393-way classifier": round(100 / 393, 2), "10 val actors (code subset)": 10.0, "20 actors": 5.0},
    }


# ---------------------------------------------------------------- V10
def v10():
    gaps_ok = True
    implied = {}
    shifts = {}
    for key, attrs in TA5.items():
        implied[" / ".join(key)] = {}
        for attr, (tails, mid, gap) in attrs.items():
            gaps_ok &= round(mid - tails, 1) == gap
            implied[" / ".join(key)][attr] = round(0.9 * mid + 0.1 * tails, 2)
    for arch in ("BC-RNN", "BC-Trans."):
        shifts[arch] = {}
        for attr in ("Age", "Height", "Weight"):
            t0, m0, g0 = TA5[(arch, "original")][attr]
            t1, m1, g1 = TA5[(arch, "anonymized")][attr]
            shifts[arch][attr] = {"gap_change": round(g1 - g0, 1), "mid_change": round(m1 - m0, 1), "tails_change": round(t1 - t0, 1),
                                  "share_of_gap_reduction_from_mid_drop": round((m0 - m1) / (g0 - g1), 2) if g0 != g1 else None}
    spread = {k: round(max(v.values()) - min(v.values()), 2) for k, v in implied.items()}
    return {"gaps_match": gaps_ok, "implied_overall_0.9mid_0.1tails": implied, "implied_overall_spread_across_attributes": spread,
            "shifts": shifts}


# ---------------------------------------------------------------- V11
def v11():
    n = 100
    lo, hi = wilson(73, n)
    feasible_w = []
    for W in range(1, n + 1):
        ks = [k for k in range(W + 1) if abs(100 * k / W - 63) <= 0.5]
        if ks:
            feasible_w.append((W, ks))
    feasible_u = []
    for U in range(1, n + 1):
        ks = [k for k in range(U + 1) if abs(100 * k / U - 75) <= 0.5]
        if ks:
            feasible_u.append((U, ks))
    ex = {}
    for W in (30, 46, 60, 73):
        cands = [k for k in range(W + 1) if abs(100 * k / W - 63) <= 0.5]
        if cands:
            k = cands[0]
            l, h = wilson(k, W)
            ex[W] = {"k": k, "wilson95": (round(100 * l, 1), round(100 * h, 1))}
    return {"believed_conceals_73_of_100_wilson95": (round(100 * lo, 1), round(100 * hi, 1)),
            "withdrew_63pct_feasible_W_count": len(feasible_w), "withdrew_63pct_smallest_W": feasible_w[0] if feasible_w else None,
            "withdrew_examples": ex,
            "guarantee_75pct_feasible_U_count": len(feasible_u), "guarantee_75pct_smallest_U": feasible_u[0] if feasible_u else None}


# ---------------------------------------------------------------- V12
def v12():
    def p_of_r(r, n):
        t = r * math.sqrt((n - 2) / (1 - r * r))
        return 2 * stats.t.sf(abs(t), n - 2)
    out = {"max_r2": round(max(abs(r) for v in T3.values() for _, r, _ in v) ** 2, 4), "rows": {}}
    for attr, rows in T3.items():
        for feat, r, rp in rows:
            out["rows"][f"{attr}:{feat}"] = {"r": r, "r_partial": rp, "r2": round(r * r, 3),
                                             "shrink_pct": round(100 * (1 - rp / r), 1),
                                             "p_single_activity_n30": round(p_of_r(r, 30), 3),
                                             "p_single_activity_n100": round(p_of_r(r, 100), 4)}
    return out


def main():
    res = {"V1": v1(), "V2": v2(), "V3": v3(), "V4": v4(), "V5": v5(), "V6": v6(), "V7": v7(), "V8": v8(),
           "V9": v9(), "V10": v10(), "V11": v11(), "V12": v12()}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                   encoding="utf-8")
    v5r = res["V5"]
    print("V1", res["V1"]["reid_multiple_of_chance"])
    print("V2 all match:", res["V2"]["all_match"])
    print("V3", res["V3"]["max_abs_diff_vs_tables"], res["V3"]["chance_percent_fig3"], res["V3"]["mean_predictor_medae_fig3"], res["V3"]["models_worse_than_mean_predictor"])
    print("V4", {k: res["V4"][k] for k in ("age", "height", "weight")})
    for a in ("age", "height", "weight"):
        print("V5", a, v5r[a]["population_492"], v5r[a]["simulated"]["best_medae"], v5r[a]["simulated"]["mean_medae"],
              "jitter", v5r[a]["simulated"]["best_medae_jitter"], "clipw", v5r[a]["simulated"]["best_medae_clipweighted"],
              "MAE(median c)", v5r[a]["simulated"]["median_mae"])
    print("V6", {k: (v["wilson95_operator"], v.get("fisher_p_vs_unveil")) for k, v in res["V6"]["rows"].items()})
    print("V6 needed delta", res["V6"]["unveil_minus_mlp_needed_for_p05"], res["V6"]["clip_level_if_independent"], res["V6"]["n20_acc51.8"])
    print("V7", {k: v["gender_minus_reid"] for k, v in res["V7"].items()})
    print("V8", json.dumps(res["V8"], ensure_ascii=False))
    print("V9", json.dumps(res["V9"], ensure_ascii=False))
    print("V10", res["V10"]["gaps_match"], res["V10"]["implied_overall_spread_across_attributes"])
    print("V10 shifts", json.dumps(res["V10"]["shifts"]))
    print("V11", json.dumps(res["V11"]))
    print("V12", res["V12"]["max_r2"])
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
