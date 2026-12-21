"""S2C(Semantics-to-Contact, arXiv:2611.07532 v1) 표·본문 수치 재계산과 검정.

V1 표 1(훈련 설정): 평균, Wilson, Fisher, 층화(CMH), 과제별 부호, 학습 시간 합, 검정력
V2 표 2(시각+위치 변화): 평균, 전체 78.75%, 칸별 Fisher와 Holm, 설정별 CMH, 표 1 대비 하락
V3 표 3(절제): 평균, w/o VLM 대 S2C(칸별·합산·CMH·Holm), 본문 인용 값 대조, 표 2와의 설정 차이
V4 표 4(VLM 비교): Fisher, Wilson, 1단계 실패율 상한, 추론 시간 서술 대조
V5 표 5(확장 시험): 과제별 합과 Wilson
V6 표 6(제거 과제): 본문 서술 대조
V7 부록: 시연 수, 표 번호 참조, 무작위화 범위
LOC: 본문 위치(paper/paper.txt 행 번호)

실행: python3 analysis/recompute.py  (numpy, scipy; 수 초) → analysis/recompute_results.json
시행 수는 표 캡션의 값(표 1·2·3 칸당 20회, 표 4·5·6 10회)을 그대로 썼다. 시행이 서로 독립이라는 가정은 검정의 가정이다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
TXT = ROOT / "paper" / "paper.txt"

TASKS = ["Charger", "USB-Easy", "USB-Hard", "Tube-Easy", "Tube-Medium", "Tube-Hard"]
N = 20

# 표 1: (TT 분, 성공 수) 과제 순서는 TASKS. TT가 '–'이면 None
T1 = {
    "ACT": ([None] * 6, [0, 1, 0, 2, 0, 0], 2.50),
    "SERL": ([120] * 6, [0, 0, 0, 0, 0, 0], 0.00),
    "Octo-small": ([None] * 6, [0, 2, 0, 5, 0, 0], 5.83),
    "HIL-SERL": ([30, 60, 120, 30, 120, 120], [19, 20, 18, 20, 16, 16], 90.83),
    "HIL-ConRFT": ([30, 40, 60, 20, 100, 100], [18, 20, 19, 20, 16, 17], 91.76),
    "S2C": ([30, 30, 60, 20, 90, 90], [20, 20, 20, 20, 17, 16], 94.17),
}
# 표 2: 설정 → 방법 → (성공 수, 보고 평균)
T2 = {
    "Patterned tablecloth + Position": {
        "HIL-SERL": ([0] * 6, 0.00), "HIL-ConRFT": ([0] * 6, 0.00), "S2C": ([18, 15, 11, 13, 14, 12], 69.17)},
    "Strong sun light + Position": {
        "HIL-SERL": ([0] * 6, 0.00), "HIL-ConRFT": ([0] * 6, 0.00), "S2C": ([20, 17, 15, 20, 16, 13], 84.17)},
    "Color light + Position": {
        "HIL-SERL": ([0] * 6, 0.00), "HIL-ConRFT": ([0] * 6, 0.00), "S2C": ([18, 18, 19, 16, 12, 12], 79.17)},
    "Flashing white light + Red tablecloth + Position": {
        "HIL-SERL": ([0, 0, 0, 6, 2, 3], 9.17), "HIL-ConRFT": ([0, 0, 0, 8, 4, 4], 13.33), "S2C": ([18, 19, 17, 17, 15, 13], 82.50)},
}
# 표 3: 설정 → 변형 → ([Charger, USB-Hard], 보고 평균)
T3 = {
    "Strong sun light + Red tablecloth + Position": {
        "w/o HIL": ([0, 0], 0.00), "w/o VLM": ([10, 12], 55.00), "w/o OC-Aug": ([0, 0], 0.00),
        "w/o Contact": ([0, 0], 0.00), "S2C": ([16, 14], 75.00)},
    "Placing clutter around objects": {
        "w/o HIL": ([0, 0], 0.00), "w/o VLM": ([13, 10], 57.50), "w/o OC-Aug": ([2, 1], 7.50),
        "w/o Contact": ([0, 0], 0.00), "S2C": ([16, 15], 77.50)},
}
# 표 4: 백본 → (추론 시간 s, 성공 수 / 10)
T4 = {"YOLOE": (0.07, 0), "SAM 3": (0.12, 3), "Qwen3-VL-8B": (2.00, 5), "GPT-5.5 API": (15.00, 10), "MolmoPoint-8B": (2.00, 10)}
# 표 5: 과제 A–I, 각 10회
T5_COLS = list("ABCDEFGHI")
T5 = {"Charger": [10, 9, 0, 10, 8, 10, 10, 10, 0], "USB-Easy": [10, 8, 3, 10, 8, 10, 10, 10, 0]}
T5_DESC = {"A": "작업 공간 주변 물체 변화", "B": "다른 색 식탁보", "C": "흰 멀티탭 안의 분포 밖 물체", "D": "강한 빛(정지·깜빡임)",
           "E": "색 조명", "F": "팔에 가한 약한 외력", "G": "실내등 켜기·끄기", "H": "실행 중 삽입 위치 미세 이동", "I": "검은 충전기로 교체"}
# 표 6
T6 = {"Test-tube Removal": (25, 9, 10, 90), "Hard-drive Removal": (35, 10, 10, 100)}
# 부록 표 7–12
APPX = {
    "Tube-Easy": {"table": 7, "demos": 30, "rand": "5 cm x,y / 10 deg rz", "xyz_bound": "45x20x20 cm", "rpy": "rz +/-10 deg", "action": "6D twist + 1D gripper"},
    "Tube-Medium": {"table": 8, "demos": 40, "rand": "5 cm x,y / 10 deg rz", "xyz_bound": "45x30x30 cm", "rpy": "rz +/-10 deg", "action": "6D twist + 1D gripper"},
    "Charger": {"table": 9, "demos": 38, "rand": "5 cm x,y / 30 deg rz", "xyz_bound": "45x30x30 cm", "rpy": "rz +/-60 deg", "action": "6D twist + 1D gripper"},
    "Tube-Hard": {"table": 10, "demos": 40, "rand": "5 cm x,y / 10 deg rz", "xyz_bound": "45x30x30 cm", "rpy": "rz +/-10 deg", "action": "6D twist + 1D gripper"},
    "USB-Easy": {"table": 11, "demos": 35, "rand": "5 cm x,y / 30 deg rz", "xyz_bound": "50x25x25 cm", "rpy": "rz +/-60 deg", "action": "6D twist"},
    "USB-Hard": {"table": 12, "demos": 35, "rand": "10 cm x,y / 30 deg rz", "xyz_bound": "50x25x25 cm", "rpy": "rz +/-60 deg", "action": "6D twist"},
}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def cmh(strata):
    """Mantel-Haenszel 검정(연속성 보정). strata: [(k1, n1, k2, n2), ...]. 공통 오즈비 MH 추정도 낸다."""
    a_sum = e_sum = v_sum = 0.0
    num = den = 0.0
    for k1, n1, k2, n2 in strata:
        t = n1 + n2
        m1 = k1 + k2
        m0 = t - m1
        if t <= 1:
            continue
        a_sum += k1
        e_sum += n1 * m1 / t
        v_sum += n1 * n2 * m1 * m0 / (t * t * (t - 1))
        num += k1 * (n2 - k2) / t
        den += k2 * (n1 - k1) / t
    if v_sum == 0:
        return {"chi2": None, "p": 1.0, "or_mh": None, "note": "모든 층에서 분산 0(양쪽 모두 전부 성공 또는 전부 실패)"}
    chi2 = (abs(a_sum - e_sum) - 0.5) ** 2 / v_sum
    return {"chi2": round(chi2, 4), "p": float(stats.chi2.sf(chi2, 1)),
            "or_mh": (round(num / den, 3) if den > 0 else "inf")}


def n_for_power(p1, p2, alpha=0.05, power=0.8):
    """두 비율 비교(양측, 정규근사)에서 군당 필요한 시행 수."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)


def fisher_power(p1, p2, n, sims=4000, seed=0):
    rng = np.random.default_rng(seed)
    k1 = rng.binomial(n, p1, sims)
    k2 = rng.binomial(n, p2, sims)
    cache = {}
    hit = 0
    for a, b in zip(k1, k2):
        key = (int(a), int(b))
        if key not in cache:
            cache[key] = fisher(key[0], n, key[1], n)
        hit += cache[key] < 0.05
    return hit / sims


def pct(k, n):
    return round(100 * k / n, 2)


def v1_table1():
    out = {"avg": {}, "wilson_avg": {}, "tt_sum_min": {}, "per_task_vs": {}, "fisher_pooled": {}, "cmh": {}}
    s2c = T1["S2C"][1]
    for m, (tt, k, rep) in T1.items():
        tot = sum(k)
        out["avg"][m] = {"successes": tot, "n": 120, "recomputed_pct": pct(tot, 120),
                         "mean_of_task_rates_pct": round(100 * np.mean([x / N for x in k]), 2), "reported_pct": rep,
                         "diff_pct_points": round(rep - pct(tot, 120), 2)}
        out["wilson_avg"][m] = wilson(tot, 120)
        if all(t is not None for t in tt):
            out["tt_sum_min"][m] = sum(tt)
    for m in ["HIL-SERL", "HIL-ConRFT"]:
        kb = T1[m][1]
        d = [a - b for a, b in zip(s2c, kb)]
        out["per_task_vs"][m] = {"diff_successes": dict(zip(TASKS, d)), "s2c_higher": sum(x > 0 for x in d),
                                 "tie": sum(x == 0 for x in d), "s2c_lower": sum(x < 0 for x in d),
                                 "ties_at_20of20": sum(1 for a, b in zip(s2c, kb) if a == b == 20),
                                 "per_task_fisher_p": {t: round(fisher(a, N, b, N), 4) for t, a, b in zip(TASKS, s2c, kb)}}
        out["fisher_pooled"][m] = round(fisher(sum(s2c), 120, sum(kb), 120), 4)
        out["cmh"][m] = cmh([(a, N, b, N) for a, b in zip(s2c, kb)])
        out["per_task_vs"][m]["tt_diff_min"] = dict(zip(TASKS, [a - b for a, b in zip(T1["S2C"][0], T1[m][0])]))
    # 검정력: 94% 대 91%를 가르는 데 필요한 시행 수, 과제당 20회의 검정력
    out["power"] = {
        "n_per_arm_for_0.94_vs_0.91": n_for_power(113 / 120, 110 / 120),
        "fisher_power_n120_0.942_vs_0.917": fisher_power(113 / 120, 110 / 120, 120),
        "fisher_power_n20_1.0_vs_0.8": fisher_power(0.999, 0.8, 20),
        "n_per_arm_for_1.0_vs_0.9_approx": n_for_power(0.99, 0.9),
    }
    out["tt_note"] = "TT는 학습기 쪽 actor-critic 최적화 시간(분, 표 1 캡션). SERL은 모든 과제 120분이고 성공 0이라 상한 예산일 가능성이 있음(정의는 논문에 없음)"
    return out


def v2_table2():
    out = {"avg": {}, "overall": {}, "cells": [], "setting_cmh": {}, "drop_from_table1": {}}
    s2c_total = 0
    pvals = []
    for st, rows in T2.items():
        out["avg"][st] = {}
        for m, (k, rep) in rows.items():
            out["avg"][st][m] = {"successes": sum(k), "recomputed_pct": pct(sum(k), 120), "reported_pct": rep,
                                 "wilson": wilson(sum(k), 120)}
        s2c_total += sum(rows["S2C"][0])
        for m in ["HIL-SERL", "HIL-ConRFT"]:
            for t, a, b in zip(TASKS, rows["S2C"][0], rows[m][0]):
                p = fisher(a, N, b, N)
                out["cells"].append({"setting": st, "vs": m, "task": t, "s2c": a, "base": b, "fisher_p": p})
                pvals.append(p)
            out["setting_cmh"].setdefault(st, {})[m] = cmh([(a, N, b, N) for a, b in zip(rows["S2C"][0], rows[m][0])])
    adj = holm(pvals)
    for c, a in zip(out["cells"], adj):
        c["holm_p"] = a
    out["overall"] = {"s2c_successes": s2c_total, "n": 480, "recomputed_pct": pct(s2c_total, 480), "reported_pct": 78.75,
                      "wilson": wilson(s2c_total, 480)}
    out["cells_s2c_higher"] = sum(c["s2c"] > c["base"] for c in out["cells"])
    out["cells_total"] = len(out["cells"])
    out["cells_holm_sig_0.05"] = sum(c["holm_p"] < 0.05 for c in out["cells"])
    worst = max(out["cells"], key=lambda c: c["holm_p"])
    out["weakest_cell"] = {k: worst[k] for k in ("setting", "vs", "task", "s2c", "base", "fisher_p", "holm_p")}
    s2c1 = T1["S2C"][1]
    for st, rows in T2.items():
        k = rows["S2C"][0]
        out["drop_from_table1"][st] = {
            "pooled": f"{sum(s2c1)}/120 -> {sum(k)}/120", "fisher_p": fisher(sum(s2c1), 120, sum(k), 120),
            "per_task": {t: f"{a}->{b}" for t, a, b in zip(TASKS, s2c1, k)},
            "task_min": TASKS[int(np.argmin(k))], "min_successes": int(min(k))}
    hil_t1 = {m: sum(T1[m][1]) for m in ["HIL-SERL", "HIL-ConRFT"]}
    out["baseline_drop"] = {m: f"{hil_t1[m]}/120 (표 1) -> 설정별 " + ", ".join(str(sum(T2[s][m][0])) for s in T2) + " /120"
                            for m in hil_t1}
    return out


def v3_table3():
    out = {"avg": {}, "vlm_effect": {}, "ocaug_effect": {}}
    cells, pv = [], []
    for st, rows in T3.items():
        out["avg"][st] = {m: {"recomputed_pct": pct(sum(k), 40), "reported_pct": rep} for m, (k, rep) in rows.items()}
        for i, t in enumerate(["Charger", "USB-Hard"]):
            a, b = rows["S2C"][0][i], rows["w/o VLM"][0][i]
            p = fisher(a, N, b, N)
            cells.append({"setting": st, "task": t, "s2c": a, "wo_vlm": b, "fisher_p": round(p, 4)})
            pv.append(p)
        a, b = sum(rows["S2C"][0]), sum(rows["w/o VLM"][0])
        out["vlm_effect"][st] = {"pooled": f"{a}/40 vs {b}/40", "fisher_p": round(fisher(a, 40, b, 40), 4)}
        a2, b2 = sum(rows["S2C"][0]), sum(rows["w/o OC-Aug"][0])
        out["ocaug_effect"][st] = {"pooled": f"{a2}/40 vs {b2}/40", "fisher_p": fisher(a2, 40, b2, 40)}
    for c, h in zip(cells, holm(pv)):
        c["holm_p"] = round(h, 4)
    out["vlm_cells"] = cells
    strata = [(T3[s]["S2C"][0][i], N, T3[s]["w/o VLM"][0][i], N) for s in T3 for i in range(2)]
    out["vlm_cmh_4strata"] = cmh(strata)
    a = sum(sum(T3[s]["S2C"][0]) for s in T3)
    b = sum(sum(T3[s]["w/o VLM"][0]) for s in T3)
    out["vlm_pooled_80"] = {"s2c": a, "wo_vlm": b, "fisher_p": round(fisher(a, 80, b, 80), 4),
                            "boschloo_p": round(float(stats.boschloo_exact([[a, 80 - a], [b, 80 - b]]).pvalue), 4)}
    out["usb_clutter_10_vs_15"] = round(fisher(15, 20, 10, 20), 4)
    # 표 3의 S2C(강한 햇빛 + 빨간 식탁보 + 위치)와 표 2의 가까운 설정
    out["cross_table2"] = {
        "table3_sun_red": {"Charger": 16, "USB-Hard": 14},
        "table2_sun": {"Charger": T2["Strong sun light + Position"]["S2C"][0][0], "USB-Hard": T2["Strong sun light + Position"]["S2C"][0][2]},
        "table2_flash_red": {"Charger": T2["Flashing white light + Red tablecloth + Position"]["S2C"][0][0],
                             "USB-Hard": T2["Flashing white light + Red tablecloth + Position"]["S2C"][0][2]},
        "note": "표 3의 '강한 햇빛 + 빨간 식탁보 + 위치'는 표 2에 없는 설정이라 S2C 행을 바로 대조할 수 없음"}
    out["text_claims"] = {
        "sun_red_s2c": "본문 16/20, 14/20 = 표 3 일치", "clutter_ocaug": "본문 2/20, 1/20 = 표 3 일치",
        "clutter_s2c": "본문 16/20, 15/20 = 표 3 일치", "wo_vlm": "본문 10/20·12/20, 13/20·10/20 = 표 3 일치",
        "all_tasks": "본문 'complete failure across all tasks'(w/o HIL, w/o Contact)는 표 3의 두 과제(Charger, USB-Hard) 기준"}
    return out


def v4_table4():
    out = {"rows": {}}
    for m, (t, k) in T4.items():
        out["rows"][m] = {"time_s": t, "successes": k, "n": 10, "wilson": wilson(k, 10),
                          "fisher_vs_molmo": round(fisher(10, 10, k, 10), 4)}
    pv = [out["rows"][m]["fisher_vs_molmo"] for m in ["YOLOE", "SAM 3", "Qwen3-VL-8B"]]
    out["holm_vs_molmo"] = dict(zip(["YOLOE", "SAM 3", "Qwen3-VL-8B"], [round(x, 4) for x in holm(pv)]))
    out["molmo_failure_upper95"] = round(1 - wilson(10, 10)[0], 4)
    out["molmo_failure_upper95_with_table1_charger"] = {"successes": "10/10 + 20/20(표 1 S2C Charger, 같은 파이프라인이라고 가정)",
                                                       "upper95": round(1 - wilson(30, 30)[0], 4)}
    out["text_vs_table"] = {"sec4_1": "MolmoPoint 2 s, 'GPT-5 API (>= 10s)', 'open-source GPT-5'",
                            "table4": "GPT-5.5 API 15.00 s", "sec5_2_ref": "본문은 이 비교를 'Table 2'로 가리킴(실제 표 4)"}
    return out


def v5_table5():
    out = {}
    for task, ks in T5.items():
        out[task] = {"total": f"{sum(ks)}/90", "cells": {c: {"k": k, "wilson": wilson(k, 10)} for c, k in zip(T5_COLS, ks)}}
    claimed = list("ABDEFHG")
    out["claimed_robust"] = {c: {"charger": T5["Charger"][T5_COLS.index(c)], "usb": T5["USB-Easy"][T5_COLS.index(c)],
                                 "pooled_wilson": wilson(T5["Charger"][T5_COLS.index(c)] + T5["USB-Easy"][T5_COLS.index(c)], 20)}
                             for c in claimed}
    out["desc"] = T5_DESC
    out["prompt_note"] = "부록 D 프롬프트가 '흰 충전기(white charger)'·'흰 멀티탭(white power strip)'을 지정하고, 그림 1의 분할 프롬프트도 'White charger'. 과제 I(검은 충전기)는 0/10, 0/10"
    return out


def v6_table6():
    return {"table": {k: {"tt_min": v[0], "k": v[1], "n": v[2], "reported_pct": v[3], "wilson": wilson(v[1], v[2])} for k, v in T6.items()},
            "text": "본문: 'successfully completed all trials, achieving a success rate of 100% and 90% on both tasks'",
            "diff": "표 6은 시험관 제거 9/10(90%), 하드디스크 제거 10/10(100%). 한 과제에 실패가 1회 있고, 본문의 100%·90% 순서는 표의 과제 순서와 반대"}


def v7_appendix():
    return {
        "per_task": APPX,
        "demos_offline_range": [min(v["demos"] for v in APPX.values()), max(v["demos"] for v in APPX.values())],
        "appendix_b": {"ACT_Octo_baselines_demos": 50, "rl_offline_demos": "30-40", "s2c_base_ACT_demos": 40,
                       "s2c_base_epochs": 5000, "ACT_baseline_epochs": 10000, "octo_epochs": 20000},
        "table_refs": {"A.3.2 Charger": "본문 'In Table 8'(표 8은 Tube-Medium), 실제 Charger 표는 표 9",
                       "A.2.1-A.6.1": "다섯 절이 'hardware setup for the motherboard assembly task'라고 적지만 그림 캡션은 'Sample input images', 논문에 메인보드 조립 과제는 없음"},
        "missing": ["잔차 행동의 크기 한계(스케일·클리핑)", "사람 개입 횟수·개입 시간 비율", "실제 로봇 상호작용 시간(벽시계)",
                    "VLM 점의 위치 오차(mm)와 실패율(표 4의 10회 외)", "사전 접촉 목표의 자세(방향)와 접근 높이", "학습 종료 기준(TT가 수렴 시간인지 예산인지)",
                    "OC-Aug 배경 텍스처 분포 q(B)의 구성과 이미지 수", "YOLOE 선형 탐침 학습에 쓴 마스크 수"],
    }


def locate():
    if not TXT.exists():
        return {}
    lines = TXT.read_text(encoding="utf-8").split("\n")  # splitlines는 쪽 나눔(\f)도 줄로 세어 grep 행 번호와 어긋남
    keys = {
        "abstract_consistently": "consistently improves success rates",
        "t1_caption": "Table 1: Training time and success rate",
        "t1_conrft_row": "HIL-ConRFT     30   18/20",
        "text_91_76": "of 90.83% and 91.76%",
        "overall_78_75": "overall average success rate of 78.75%",
        "removing_either": "Removing either",
        "table2_ref_vlm": "Table 2 illustrates comparison of different",
        "gpt5_open_source": "open-source GPT-5",
        "gpt5_10s": "GPT-5 API (",
        "eq5_se3": "target = Tcam",
        "fig1_80": "VLM planning first completes 80%",
        "t5_caption": "Table 5: Scalability evaluation",
        "t6_text": "achieving a success rate of 100% and 90%",
        "appx_motherboard": "motherboard assembly task",
        "appx_table8_charger": "In Table 8, we report additional details",
        "appx_b_demos": "we train Octo-small and ACT using 50 data samples",
        "appx_b_base": "was pretrained with 40",
        "vlm_prompts": "Point to the square USB port on the white charger",
        "tube_hard_prompt": "Point to the red test tube",
        "eq9_bc": "We use the Action-Chunking",
        "alg_line4": "Get focused region with",
        "episode_begin": "At the beginning of each episode, the robot receives",
        "checklist_q7": "calculated the average success rate metric",
        "act_cite": "Transformer (ACT) [56, 31]",
    }
    out = {}
    for k, s in keys.items():
        out[k] = [i + 1 for i, l in enumerate(lines) if s in l]
    return out


def main():
    res = {
        "paper": "arXiv:2611.07532 v1 (2026-11-05)",
        "assumptions": ["표 1·2·3 칸당 20회, 표 4·5·6 10회(캡션 값). 시행은 서로 독립이라고 가정",
                        "Fisher는 양측, Wilson 95%, CMH는 연속성 보정 Mantel-Haenszel, Holm은 같은 표 안의 비교 묶음 기준",
                        "검정력은 정규근사(양측 0.05, 80%)와 Fisher 모의실험(시드 0, 4,000회)"],
        "V1_table1": v1_table1(),
        "V2_table2": v2_table2(),
        "V3_table3": v3_table3(),
        "V4_table4": v4_table4(),
        "V5_table5": v5_table5(),
        "V6_table6": v6_table6(),
        "V7_appendix": v7_appendix(),
        "LOC": locate(),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    v1, v2, v3, v4 = res["V1_table1"], res["V2_table2"], res["V3_table3"], res["V4_table4"]
    print("V1 avg:", {m: (d["recomputed_pct"], d["reported_pct"]) for m, d in v1["avg"].items()})
    print("V1 fisher pooled:", v1["fisher_pooled"], "cmh:", v1["cmh"])
    print("V1 per-task:", {m: (d["s2c_higher"], d["tie"], d["s2c_lower"]) for m, d in v1["per_task_vs"].items()})
    print("V1 TT sum:", v1["tt_sum_min"], "power:", v1["power"])
    print("V2 overall:", v2["overall"], "cells higher:", v2["cells_s2c_higher"], "/", v2["cells_total"],
          "holm sig:", v2["cells_holm_sig_0.05"], "weakest:", v2["weakest_cell"])
    print("V2 drop:", {s: (d["pooled"], f"{d['fisher_p']:.2e}") for s, d in v2["drop_from_table1"].items()})
    print("V3 vlm:", v3["vlm_effect"], v3["vlm_pooled_80"], v3["vlm_cmh_4strata"], v3["usb_clutter_10_vs_15"])
    print("V3 cells:", v3["vlm_cells"])
    print("V3 ocaug:", v3["ocaug_effect"])
    print("V4:", {m: (d["successes"], d["fisher_vs_molmo"]) for m, d in v4["rows"].items()}, v4["holm_vs_molmo"],
          v4["molmo_failure_upper95"], v4["molmo_failure_upper95_with_table1_charger"]["upper95"])
    print("V5:", {t: d["total"] for t, d in res["V5_table5"].items() if isinstance(d, dict) and "total" in d})
    print("LOC:", res["LOC"])


if __name__ == "__main__":
    main()
