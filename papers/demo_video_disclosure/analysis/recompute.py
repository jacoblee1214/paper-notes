"""논문 표·본문·그림 라벨 수치를 다시 계산한다 (Robot Demonstration Videos Should Include Transparency Disclosures, arXiv:2611.18982 v2).

자료: 원문 표 1, 표 S.1, 표 S.3, 표 S.4, 표 S.2(영상 목록), 본문 §3.4–§3.6. 그림 2a·2b·3a·3b의 막대·계수 라벨은
비트맵 글자를 macOS Vision OCR로 읽은 값이다(그림 판독 값, FIG_OCR). 응답 원자료와 분석 코드는 논문에 없어 집계 수치만 쓴다.

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 1초 안)
검사 번호 V1–V14는 analysis/03_analysis.md와 같다.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"

# ---------------------------------------------------------------- 원문 수치
COUNTRY_N = {"Brazil": 1550, "China": 1732, "France": 1528, "India": 1528, "South Korea": 1493, "United States": 1510}  # §3.1 (paper.txt 158–159)
N_TOTAL = 9341
# 표 S.4: 나라 -> 변수 -> (기준, 대조 평균, 대조 SD, 처치 평균, 처치 SD, p)
S4 = {
    "France": {"women": (0.518, 0.538, 0.499, 0.516, 0.500, 0.400), "age35_54": (0.313, 0.313, 0.464, 0.313, 0.464, 1.000),
               "age55": (0.377, 0.383, 0.486, 0.367, 0.482, 0.526), "tertiary": (0.416, 0.458, 0.499, 0.415, 0.493, 0.095),
               "n": (756, 772), "attrition": (0.147, 0.158, 0.495)},
    "Brazil": {"women": (0.517, 0.515, 0.500, 0.512, 0.500, 0.883), "age35_54": (0.363, 0.369, 0.483, 0.374, 0.484, 0.835),
               "age55": (0.247, 0.231, 0.422, 0.262, 0.440, 0.158), "tertiary": (0.210, 0.204, 0.403, 0.218, 0.413, 0.513),
               "n": (779, 771), "attrition": (0.128, 0.137, 0.576)},
    "China": {"women": (0.481, 0.455, 0.498, 0.453, 0.498, 0.919), "age35_54": (0.370, 0.360, 0.480, 0.381, 0.486, 0.376),
              "age55": (0.325, 0.328, 0.470, 0.311, 0.463, 0.458), "tertiary": (0.185, 0.204, 0.403, 0.200, 0.400, 0.848),
              "n": (867, 865), "attrition": (0.199, 0.172, 0.116)},
    "India": {"women": (0.469, 0.470, 0.499, 0.466, 0.499, 0.857), "age35_54": (0.351, 0.364, 0.481, 0.345, 0.476, 0.444),
              "age55": (0.183, 0.183, 0.387, 0.181, 0.385, 0.942), "tertiary": (0.130, 0.130, 0.337, 0.131, 0.338, 0.950),
              "n": (772, 756), "attrition": (0.090, 0.078, 0.394)},
    "South Korea": {"women": (0.498, 0.494, 0.500, 0.502, 0.500, 0.755), "age35_54": (0.352, 0.368, 0.483, 0.357, 0.479, 0.643),
                    "age55": (0.378, 0.362, 0.481, 0.358, 0.480, 0.889), "tertiary": (0.528, 0.548, 0.498, 0.509, 0.500, 0.129),
                    "n": (741, 752), "attrition": (0.115, 0.135, 0.210)},
    "United States": {"women": (0.509, 0.506, 0.500, 0.507, 0.500, 0.953), "age35_54": (0.327, 0.331, 0.471, 0.329, 0.470, 0.939),
                      "age55": (0.384, 0.378, 0.485, 0.383, 0.486, 0.848), "tertiary": (0.500, 0.503, 0.500, 0.519, 0.500, 0.542),
                      "n": (765, 745), "attrition": (0.232, 0.231, 0.935)},
}
# 표 S.3: 변수 -> (대조 평균, 대조 SD, 처치 평균, 처치 SD, p)
S3 = {"women": (0.495, 0.500, 0.492, 0.500, 0.723), "age35_54": (0.351, 0.477, 0.350, 0.477, 0.948),
      "age55": (0.310, 0.463, 0.310, 0.463, 0.996), "tertiary": (0.335, 0.472, 0.327, 0.469, 0.439)}
S3_N = (4680, 4661)
S3_ATTR = (0.155, 0.146, 0.159)

# 표 1: 열 -> (계수, SE, 별 개수, 대조 평균 또는 None, 관측 수)
TABLE1 = {
    "A_env_correct": (0.015, 0.003, 2, 0.461, 93410), "A_env_over": (-0.016, 0.003, 3, 0.435, 93410),
    "A_task_correct": (0.012, 0.003, 3, 0.279, 93410), "A_task_over": (-0.011, 0.003, 3, 0.350, 93410),
    "B_env_correct": (0.008, 0.004, 0, 0.461, 46705), "B_env_over": (-0.006, 0.003, 0, 0.435, 46705),
    "B_task_correct": (0.005, 0.003, 0, 0.279, 46705), "B_task_over": (-0.005, 0.004, 0, 0.350, 46705),
}

# 표 S.1 (전문가 N = 107이라고 적힌 표): 묶음 -> 백분율
S1 = {"expertise": [49.5, 50.5], "years": [34.3, 32.4, 33.3], "gender": [79.0, 21.0],
      "race_us_only": [68.6, 10.3, 7.9, 9.3, 3.9], "current_employment": [19.0, 81.0],
      "past_employment_multi": [61.0, 51.4, 14.3, 19.0]}

# 표 S.2 영상 20개: (이름, 형태, CGI, 원격 조종, 사람 등장, 과제 유형)
BANK = [("mani_1", "Quadruped", 0, 1, 1, "M"), ("mani_2", "Quadruped", 0, 1, 0, "M"), ("mani_3", "Arm", 0, 1, 1, "M"),
        ("mani_4", "Arm", 0, 1, 0, "M"), ("mani_5", "Arm", 0, 0, 0, "M"), ("mani_6", "Arm", 0, 0, 1, "M"),
        ("mani_7", "Quadruped", 0, 0, 1, "M"), ("mani_8", "Quadruped", 0, 0, 0, "M"), ("mob_1", "Humanoid", 0, 0, 0, "L"),
        ("mob_2", "Humanoid", 0, 0, 0, "L"), ("mob_3", "Quadruped", 0, 0, 1, "L"), ("mob_4", "Quadruped", 0, 0, 0, "L"),
        ("mob_5", "Quadruped", 0, 1, 0, "L"), ("mob_6", "Quadruped", 0, 1, 1, "L"), ("mob_7", "Wheel", 0, 0, 1, "L"),
        ("mob_8", "Wheel", 0, 0, 0, "L"), ("s_1", "Wheel", 1, None, 0, "L"), ("s_2", "Humanoid", 1, None, 0, "M"),
        ("s_3", "Quadruped", 1, None, 1, "L"), ("s_4", "Quadruped", 1, None, 1, "M")]
# 원격 조종 '아니오'인데 공개 문구에 사람 조종자·리모컨이 나오는 영상 (표 S.2 공개 문구)
NO_TELEOP_WITH_OPERATOR_TEXT = ["mob_3", "mob_4", "mob_7", "mob_8"]

# 그림 라벨 (OCR, 그림 판독 값). 정확도는 %, 계수는 비율
FIG_OCR = {
    "fig2a": {"overall": (62.0, 66.7), "authentic": (74.8, 75.4), "cgi": (36.5, 46.0)},
    "fig3a": {"overall": (52.4, 55.3), "no_teleop": (44.6, 45.2), "teleop": (64.7, 71.4)},
    "fig2b": {"overall": {"T": 0.047}, "interaction": {"T": 0.023, "I": -0.224, "TxI": 0.072},
              "persistence": {"T": 0.004, "I": -0.258, "TxI": 0.027}},
    "fig3b": {"overall": {"T": 0.029}, "interaction": {"T": 0.005, "I": 0.334, "TxI": 0.062},
              "persistence": {"T": 0.001, "I": 0.299, "TxI": 0.027}},
}

LOC = {
    "country_n": "§3.1, paper.txt 158–159", "videos_12_of_20": "§3.2, paper.txt 172–173", "three_end_videos": "§3.2, paper.txt 181–183",
    "cluster_video": "§3.3, paper.txt 223–224", "eq1_fe": "식 (1), paper.txt 219–224", "rel_7_6": "§3.4, paper.txt 246–249",
    "rel_5_5": "§3.5, paper.txt 288–291", "persist_sum": "paper.txt 281, 323", "chance_claim": "§3.6, paper.txt 330–335",
    "table1": "표 1, paper.txt 337–361", "seen_before_omit": "부록 A.1.2, paper.txt 814–816", "s1": "표 S.1, paper.txt 901–932",
    "s2": "표 S.2, paper.txt 966–1176", "s3": "표 S.3, paper.txt 1191–1207", "s4": "표 S.4, paper.txt 1212–1266",
    "eq3": "식 (3), paper.txt 736–747",
}


def welch_p(m1, s1, n1, m2, s2, n2):
    se = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    if se == 0:
        return 1.0
    t = (m1 - m2) / se
    df = (s1 ** 2 / n1 + s2 ** 2 / n2) ** 2 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1))
    return float(2 * stats.t.sf(abs(t), df))


def welch_range(m1, s1, n1, m2, s2, n2, h=0.0005):
    """반올림(소수 셋째 자리) 안에서 평균과 SD를 움직였을 때 p의 범위."""
    ps = [welch_p(m1 + a, max(s1 + c, 1e-6), n1, m2 + b, max(s2 + d, 1e-6), n2)
          for a, b, c, d in itertools.product((-h, h), repeat=4)]
    ps.append(welch_p(m1, s1, n1, m2, s2, n2))
    return min(ps), max(ps)


def two_prop_p(p1, n1, p2, n2):
    k1, k2 = p1 * n1, p2 * n2
    pp = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    return float(2 * stats.norm.sf(abs(p1 - p2) / se))


def attrition_check(a_c, a_t, n_c, n_t, h=0.0005):
    """완주자 수 n과 탈락률 a로 시작 인원 n/(1-a)를 되살려 두 비율 z 검정."""
    def p_of(ac, at):
        return two_prop_p(ac, n_c / (1 - ac), at, n_t / (1 - at))
    grid = [p_of(a_c + x, a_t + y) for x, y in itertools.product((-h, 0, h), repeat=2)]
    return {"starters": (round(n_c / (1 - a_c)), round(n_t / (1 - a_t))), "p": p_of(a_c, a_t), "p_range": (min(grid), max(grid))}


def binary_sd(p, n):
    return math.sqrt(p * (1 - p)), math.sqrt(p * (1 - p) * n / (n - 1))


def grim_ns(values, n_max=107, n_min=1):
    """모든 백분율(소수 첫째 자리)이 k/n으로 나올 수 있는 n 목록."""
    ok = []
    for n in range(n_min, n_max + 1):
        if all(any(abs(100 * k / n - v) <= 0.05 + 1e-9 for k in range(n + 1)) for v in values):
            ok.append(n)
    return ok


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def stars(p):
    return 3 if p < 0.001 else 2 if p < 0.01 else 1 if p < 0.05 else 0


def zq(p):
    return float(stats.norm.ppf(p))


def main():
    res = {"paper": "arXiv:2611.18982 v2", "loc": LOC,
           "assumptions": ["그림 2a·2b·3a·3b 값은 비트맵 라벨을 macOS Vision OCR로 읽은 그림 판독 값",
                           "표 1 p값은 계수/SE의 정규 근사와, 진짜 영상 16개 군집을 가정한 t(15)",
                           "ICC 경계(V8)는 참가자당 관측 수 m(표 1 관측 수/9,341)과 설계 효과 1+(m-1)ICC 가정",
                           "SDT(V10)는 등분산 가우스 모형. 셀 표본 수는 논문에 없어 구간은 내지 않음"]}

    # V1 표본 수
    s4_c = sum(v["n"][0] for v in S4.values())
    s4_t = sum(v["n"][1] for v in S4.values())
    res["V1_sample"] = {
        "sum_country_text": sum(COUNTRY_N.values()), "n_total_text": N_TOTAL,
        "s4_country_sum_match_text": {c: (sum(S4[c]["n"]), COUNTRY_N[c]) for c in COUNTRY_N},
        "s4_control_sum": s4_c, "s4_treat_sum": s4_t, "s3_n": S3_N,
        "obs_per_participant_tableA": 93410 / N_TOTAL, "obs_per_participant_tableB": 46705 / N_TOTAL,
        "note": "표 1 관측 수가 참가자 수의 정확히 10배·5배. '본 적 있음' 응답 제외(부록 A.1.2)가 표 1 표본에서는 0건이거나 다른 방식으로 처리됐다는 뜻. 끝의 영상은 본문상 3개인데 B 패널은 참가자당 5개",
    }

    # V2 표 S.3·S.4 SD와 Welch p
    sd_rows, p_rows = [], []
    for c, d in S4.items():
        n_c, n_t = d["n"]
        for var in ("women", "age35_54", "age55", "tertiary"):
            bench, mc, sc, mt, st, p = d[var]
            for arm, m, s, n in (("C", mc, sc, n_c), ("T", mt, st, n_t)):
                sd0, sd1 = binary_sd(m, n)
                sd_rows.append({"country": c, "var": var, "arm": arm, "mean": m, "sd_reported": s,
                                "sd_binary": round(sd0, 4), "sd_binary_n1": round(sd1, 4),
                                "ok": min(abs(sd0 - s), abs(sd1 - s)) <= 0.0015})
            lo, hi = welch_range(mc, sc, n_c, mt, st, n_t)
            p_rows.append({"country": c, "var": var, "p_reported": p, "p_recalc": round(welch_p(mc, sc, n_c, mt, st, n_t), 3),
                           "p_range": (round(lo, 3), round(hi, 3)), "inside": lo - 0.0015 <= p <= hi + 0.0015})
    for var, (mc, sc, mt, st, p) in S3.items():
        lo, hi = welch_range(mc, sc, S3_N[0], mt, st, S3_N[1])
        p_rows.append({"country": "pooled(S.3)", "var": var, "p_reported": p, "p_recalc": round(welch_p(mc, sc, S3_N[0], mt, st, S3_N[1]), 3),
                       "p_range": (round(lo, 3), round(hi, 3)), "inside": lo - 0.0015 <= p <= hi + 0.0015})
    res["V2_balance"] = {"sd_checked": len(sd_rows), "sd_ok": sum(r["ok"] for r in sd_rows),
                         "sd_not_ok": [r for r in sd_rows if not r["ok"]],
                         "p_checked": len(p_rows), "p_inside_rounding": sum(r["inside"] for r in p_rows),
                         "p_outside": [r for r in p_rows if not r["inside"]], "rows": p_rows}

    # V3 표 S.3 평균 = 표 S.4 가중 평균?
    pooled = {}
    for var in ("women", "age35_54", "age55", "tertiary"):
        mc = sum(S4[c][var][1] * S4[c]["n"][0] for c in S4) / s4_c
        mt = sum(S4[c][var][3] * S4[c]["n"][1] for c in S4) / s4_t
        pooled[var] = {"control_from_s4": round(mc, 4), "control_s3": S3[var][0], "treat_from_s4": round(mt, 4), "treat_s3": S3[var][2],
                       "ok": abs(mc - S3[var][0]) <= 0.0015 and abs(mt - S3[var][2]) <= 0.0015}
    # 탈락
    att = {c: attrition_check(d["attrition"][0], d["attrition"][1], d["n"][0], d["n"][1]) | {"p_reported": d["attrition"][2]}
           for c, d in S4.items()}
    att["pooled(S.3)"] = attrition_check(S3_ATTR[0], S3_ATTR[1], *S3_N) | {"p_reported": S3_ATTR[2]}
    st_c = sum(att[c]["starters"][0] for c in S4)
    st_t = sum(att[c]["starters"][1] for c in S4)
    res["V3_pooling_attrition"] = {
        "pooled_means": pooled, "attrition": att,
        "pooled_attrition_from_countries": (round(1 - s4_c / st_c, 4), round(1 - s4_t / st_t, 4)),
        "pooled_attrition_s3": S3_ATTR[:2],
        "unweighted_mean_country_attrition": (round(np.mean([d["attrition"][0] for d in S4.values()]), 4),
                                              round(np.mean([d["attrition"][1] for d in S4.values()]), 4)),
        "p_if_pooled_from_countries": two_prop_p(1 - s4_c / st_c, st_c, 1 - s4_t / st_t, st_t),
        "starters_total": st_c + st_t,
        "attrition_range_by_country": (min(d["attrition"][0] for d in S4.values()), max(d["attrition"][0] for d in S4.values())),
    }

    # V4 표 S.1 분모
    s1 = {}
    for k, v in S1.items():
        ns = grim_ns(v)
        s1[k] = {"values": v, "n107_ok": 107 in ns, "n105_ok": 105 in ns, "consistent_n_90_107": [n for n in ns if n >= 90],
                 "consistent_n_le_107_count": len(ns), "largest_consistent_n": max(ns) if ns else None}
    common = sorted(set.intersection(*[set(grim_ns(v, 107, 50)) for k, v in S1.items() if k != "race_us_only"]))
    s1["common_n_non_race_50_107"] = common
    s1["race_us_only_candidates_50_107"] = grim_ns(S1["race_us_only"], 107, 50)
    s1["race_us_only_smallest_n_le_2000"] = grim_ns(S1["race_us_only"], 2000, 1)[:3]
    s1["race_max_values_fitting_any_n_60_107"] = max(
        sum(any(abs(100 * k / n - x) <= 0.05 + 1e-9 for k in range(n + 1)) for x in S1["race_us_only"]) for n in range(60, 108))
    s1["response_rate"] = 107 / 190
    res["V4_table_s1_denominators"] = s1

    # V5 본문 산술
    res["V5_text_arithmetic"] = {
        "visual_rel": 4.7 / 62.0, "behavioral_rel": 2.9 / 52.4, "env_rel": 1.5 / 46.1, "task_rel": 1.2 / 27.9,
        "persist_cgi": 0.027 + 0.004, "persist_teleop": 0.027 + 0.001,
        "eq3_novelty_term": {n: 1 + 2 ** (3 - n / 5) for n in (0, 5, 10, 15, 25, 50)},
    }

    # V6 그림 2a·3a 혼합 가중치와 원자료 차이 대 회귀 계수
    def mix_w(overall, a, b, h=0.05):
        vals = [(o - bb) / (aa - bb) for o, aa, bb in itertools.product((overall - h, overall + h), (a - h, a + h), (b - h, b + h))]
        return (overall - b) / (a - b), (min(vals), max(vals))
    f2, f3 = FIG_OCR["fig2a"], FIG_OCR["fig3a"]
    w2c = mix_w(f2["overall"][0], f2["authentic"][0], f2["cgi"][0])
    w2t = mix_w(f2["overall"][1], f2["authentic"][1], f2["cgi"][1])
    w3c = mix_w(f3["overall"][0], f3["no_teleop"][0], f3["teleop"][0])
    w3t = mix_w(f3["overall"][1], f3["no_teleop"][1], f3["teleop"][1])
    n_teleop = sum(1 for b in BANK if b[2] == 0 and b[3] == 1)
    n_auth = sum(1 for b in BANK if b[2] == 0)
    g2, g3 = FIG_OCR["fig2b"], FIG_OCR["fig3b"]
    res["V6_mixing_and_coefficients"] = {
        "visual_authentic_share_control": w2c, "visual_authentic_share_treatment": w2t,
        "behavioral_noteleop_share_control": w3c, "behavioral_noteleop_share_treatment": w3t,
        "bank_authentic_share": n_auth / len(BANK), "bank_noteleop_share_among_authentic": (n_auth - n_teleop) / n_auth,
        "raw_diff_pp": {"visual_overall": f2["overall"][1] - f2["overall"][0], "visual_authentic": f2["authentic"][1] - f2["authentic"][0],
                        "visual_cgi": f2["cgi"][1] - f2["cgi"][0], "behav_overall": f3["overall"][1] - f3["overall"][0],
                        "behav_noteleop": f3["no_teleop"][1] - f3["no_teleop"][0], "behav_teleop": f3["teleop"][1] - f3["teleop"][0]},
        "model_implied_pp": {"visual_authentic": 100 * g2["interaction"]["T"], "visual_cgi": 100 * (g2["interaction"]["T"] + g2["interaction"]["TxI"]),
                             "behav_noteleop": 100 * g3["interaction"]["T"], "behav_teleop": 100 * (g3["interaction"]["T"] + g3["interaction"]["TxI"])},
        "overall_from_interaction_model_pp": {"visual_w2_3": 100 * (g2["interaction"]["T"] + g2["interaction"]["TxI"] / 3),
                                              "behav_w_0_388": 100 * (g3["interaction"]["T"] + 0.388 * g3["interaction"]["TxI"])},
        "control_gap_raw_vs_I_coef": {"cgi_raw": (f2["cgi"][0] - f2["authentic"][0]) / 100, "cgi_coef_I": g2["interaction"]["I"],
                                      "teleop_raw": (f3["teleop"][0] - f3["no_teleop"][0]) / 100, "teleop_coef_I": g3["interaction"]["I"]},
        "caption_states_answer_but_wrong_in_treatment_pp": {"cgi_said_real": 100 - f2["cgi"][1], "teleop_said_not": 100 - f3["teleop"][1],
                                                            "noteleop_said_teleop": 100 - f3["no_teleop"][1]},
    }

    # V7 표 1 유의 표시와 Holm
    t1 = {}
    for k, (b, se, st, cm, nobs) in TABLE1.items():
        z = abs(b) / se
        p_n = float(2 * stats.norm.sf(z))
        p_t15 = float(2 * stats.t.sf(z, 15))
        zs = [abs(b + x) / (se + y) for x, y in itertools.product((-0.0005, 0.0005), repeat=2)]
        p_rng = (float(2 * stats.t.sf(max(zs), 15)), float(2 * stats.t.sf(min(zs), 15)))
        t1[k] = {"coef": b, "se": se, "stars_reported": st, "t": z, "p_normal": p_n, "p_t15": p_t15, "p_t15_range_rounding": p_rng,
                 "stars_from_p_normal": stars(p_n), "stars_from_p_t15": stars(p_t15),
                 "stars_possible_under_rounding_t15": sorted({stars(p_rng[0]), stars(p_rng[1])})}
    pa = [t1[k]["p_t15"] for k in t1 if k.startswith("A_")]
    pall = [t1[k]["p_t15"] for k in t1]
    res["V7_table1"] = {"cols": t1, "holm_panelA_t15": dict(zip([k for k in t1 if k.startswith("A_")], holm(pa))),
                        "holm_all8_t15": dict(zip(list(t1), holm(pall)))}
    # A(즉시)와 B(지속) 계수 차이: 두 추정의 공분산 0 가정(같은 참가자라 실제로는 양의 공분산일 수 있음)
    ab = {}
    for col in ("env_correct", "env_over", "task_correct", "task_over"):
        ba, sa = TABLE1["A_" + col][:2]
        bb, sb = TABLE1["B_" + col][:2]
        z = (ba - bb) / math.sqrt(sa ** 2 + sb ** 2)
        ab[col] = {"diff": ba - bb, "z": z, "p_normal": float(2 * stats.norm.sf(abs(z))), "B_mde_80": 2.80 * sb}
    res["V7b_A_vs_B"] = ab

    # V8 독립 가정 SE와 ICC 경계
    icc = {}
    for k, (b, se, st, cm, nobs) in TABLE1.items():
        m = nobs / N_TOTAL
        p0 = cm
        se_iid = math.sqrt(p0 * (1 - p0) * (1 / (S3_N[0] * m) + 1 / (S3_N[1] * m)))
        deff_needed = (abs(b) / (1.96 * se_iid)) ** 2
        icc[k] = {"m_per_person": m, "se_iid": se_iid, "se_reported": se, "ratio_reported_over_iid": se / se_iid,
                  "deff_for_t_1_96": deff_needed, "icc_for_t_1_96": (deff_needed - 1) / (m - 1) if m > 1 else None}
    res["V8_icc_boundary"] = icc

    # V9 우연 기준(응답 형식별)
    res["V9_chance"] = {
        "env": {"paper_2_choices": 0.5, "single_choice_3_with_dk": 1 / 3, "select_all_2_substantive_nonempty": 1 / 3,
                "select_all_3_nonempty": 1 / 7, "independent_coin_3_boxes": 1 / 8, "control_mean": 0.461},
        "task": {"paper_3_choices": 1 / 3, "select_all_3_nonempty": 1 / 7, "independent_coin_3_boxes": 1 / 8, "control_mean": 0.279},
        "visual_always_real": w2c[0], "visual_control": 0.620,
        "behavioral_always_not_teleop": w3c[0], "behavioral_control": 0.524,
    }

    # V10 신호 탐지 지표 (CGI·원격 조종을 '신호'로)
    def sdt(hit, fa):
        return {"hit": hit, "fa": fa, "d_prime": zq(hit) - zq(fa), "c": -(zq(hit) + zq(fa)) / 2}
    res["V10_sdt"] = {
        "visual_control": sdt(f2["cgi"][0] / 100, 1 - f2["authentic"][0] / 100),
        "visual_treatment": sdt(f2["cgi"][1] / 100, 1 - f2["authentic"][1] / 100),
        "behav_control": sdt(f3["teleop"][0] / 100, 1 - f3["no_teleop"][0] / 100),
        "behav_treatment": sdt(f3["teleop"][1] / 100, 1 - f3["no_teleop"][1] / 100),
        "cohen_h": {k: float(2 * math.asin(math.sqrt(t / 100)) - 2 * math.asin(math.sqrt(c / 100)))
                    for k, (c, t) in {"visual_cgi": f2["cgi"], "visual_auth": f2["authentic"], "behav_teleop": f3["teleop"],
                                      "behav_noteleop": f3["no_teleop"]}.items()},
    }

    # V11 영상 목록 구성
    comp = {"total": len(BANK), "cgi": sum(b[2] for b in BANK), "authentic": n_auth, "teleop": n_teleop,
            "form": {f: sum(1 for b in BANK if b[1] == f) for f in ("Quadruped", "Arm", "Humanoid", "Wheel")},
            "human_in_scene": sum(b[4] for b in BANK), "manipulation": sum(1 for b in BANK if b[5] == "M"),
            "no_teleop_with_operator_text": NO_TELEOP_WITH_OPERATOR_TEXT,
            "share_of_no_teleop_with_operator_text": len(NO_TELEOP_WITH_OPERATOR_TEXT) / (n_auth - n_teleop)}
    res["V11_bank"] = comp

    # V12 참가자당 영상 배치 추정
    res["V12_design_inference"] = {
        "visual_authentic_share_control": w2c[0],
        "hypothesis": "시각 진위 6편(진짜 4 + CGI 2), 행동 진위 6편(모두 진짜)이면 참가자당 진짜 영상 10편 = 표 1 A 패널 관측 10/인과 맞음",
        "fits_tableA": abs(93410 / N_TOTAL - 10) < 1e-9,
        "tableB_per_person_vs_text": (46705 / N_TOTAL, 3),
    }

    # V13 검출 가능 효과(MDE, 양측 5%, 검정력 80%). 참가자당 시각 6편(CGI 2), 행동 6편(원격 조종 약 2.3) 가정
    def mde(p, n_obs_per_arm, m, icc):
        se = math.sqrt(2 * p * (1 - p) / n_obs_per_arm * (1 + (m - 1) * icc))
        return (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se
    arm = N_TOTAL / 2
    country_arm = min(COUNTRY_N.values()) / 2
    res["V13_mde_pp"] = {
        f"icc_{icc}": {"visual_overall": 100 * mde(0.62, arm * 6, 6, icc), "visual_cgi": 100 * mde(0.365, arm * 2, 2, icc),
                       "behav_teleop": 100 * mde(0.647, arm * 2.33, 2.33, icc),
                       "per_country_visual_cgi": 100 * mde(0.365, country_arm * 2, 2, icc),
                       "per_country_env_capability": 100 * mde(0.461, country_arm * 10, 10, icc)}
        for icc in (0.0, 0.1, 0.2)}
    res["V13_mde_pp"]["assumption"] = "참가자당 시각 6편(CGI 2편), 행동 6편(원격 조종 비율 0.388), 진짜 영상 10편. 나라별은 가장 작은 나라(1,493명)"

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    # 요약 출력
    print("V1", res["V1_sample"]["sum_country_text"], s4_c, s4_t, res["V1_sample"]["obs_per_participant_tableA"], res["V1_sample"]["obs_per_participant_tableB"])
    print("V2 sd ok", res["V2_balance"]["sd_ok"], "/", res["V2_balance"]["sd_checked"], "p inside", res["V2_balance"]["p_inside_rounding"], "/", res["V2_balance"]["p_checked"])
    for r in res["V2_balance"]["p_outside"]:
        print("   p outside:", r)
    print("V3 pooled", {k: v["ok"] for k, v in pooled.items()}, "attr pooled", res["V3_pooling_attrition"]["pooled_attrition_from_countries"])
    for c, a in att.items():
        print("   attr", c, a["starters"], round(a["p"], 3), tuple(round(x, 3) for x in a["p_range"]), a["p_reported"])
    for k, v in s1.items():
        print("V4", k, v if not isinstance(v, dict) else (v["n107_ok"], v["n105_ok"], v["consistent_n_90_107"]))
    print("V6 w", w2c, w2t, w3c, w3t)
    print("V6", res["V6_mixing_and_coefficients"]["raw_diff_pp"], res["V6_mixing_and_coefficients"]["model_implied_pp"],
          res["V6_mixing_and_coefficients"]["overall_from_interaction_model_pp"])
    for k, v in t1.items():
        print("V7", k, round(v["t"], 2), f"{v['p_normal']:.2e}", f"{v['p_t15']:.2e}", v["stars_reported"], v["stars_from_p_t15"], v["stars_possible_under_rounding_t15"])
    print("V7 holm A", {k: f"{p:.1e}" for k, p in res["V7_table1"]["holm_panelA_t15"].items()})
    for k, v in icc.items():
        print("V8", k, round(v["se_iid"], 5), round(v["ratio_reported_over_iid"], 2), round(v["icc_for_t_1_96"], 3))
    for k, v in res["V10_sdt"].items():
        print("V10", k, v)
    print("V11", comp)


if __name__ == "__main__":
    main()
