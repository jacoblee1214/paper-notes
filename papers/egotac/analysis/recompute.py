"""EgoTac (arXiv:2608.15060) 표·본문 수치 재계산 V1-V11.

실행: python3 analysis/recompute.py  -> analysis/recompute_results.json (numpy, scipy, 수 초)

- 표 값은 arXiv v2(2026-10-16) 본문과 부록에서 옮겨 적었다. v1(2026-08-15)과 다른 칸은 V4에 따로 적는다.
- paper/paper_v1.txt(gitignore)와 paper/paper.txt가 둘 다 있으면 두 판의 숫자 줄을 직접 비교한다(V4). 없으면 기록해 둔 결과만 쓴다.
- 논문에 없는 값(표본 수, 짝 차이의 표준편차, 원천별 표본 수)은 가정으로 두고 결과 JSON에 가정을 함께 적는다.
- 공개 데이터 목록(Hugging Face wkzhang/EgoTac-SC의 aether_v1/manifest.json, 저장소 리비전 3506c3e1)에서
  묶음별 녹화 수와 바이트 수, 녹화 이름(밀리초 시각)의 날짜별 개수만 옮겨 적었다(V8, V9). 데이터 자체는 받지 않았다.
- V11은 공식 코드(커밋 87ba7059)의 모듈 정의를 읽어 파라미터 수를 손으로 센 것이다. 코드는 import·실행하지 않았고,
  체크포인트는 받지 않았다. 비교 대상은 저장소 weights/*.json에 적힌 바이트 수뿐이다.
"""
import difflib
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"

H3 = 0.0005  # 소수 셋째 자리 반올림 폭
H2 = 0.005   # 소수 둘째 자리 반올림 폭

# ---------------------------------------------------------------- 표 값 (v2)
TABLE2 = {  # EgoTac-SC 시험 분할: MAE, MAE_act, Temporal Pearson
    "EgoTac": (0.004, 0.056, 0.506),
    "w/o temporal context": (0.005, 0.056, 0.463),
    "w/o active-region loss": (0.004, 0.097, 0.482),
    "w/o force supervision": (0.322, 0.108, 0.240),
}
# 접촉 표: (AUROC, IoU, Precision, Recall, F1)
TABLE3 = {
    "HOT3D": {"EgoTac-i": (0.976, 0.587, 0.656, 0.771, 0.702), "EgoTac": (0.976, 0.593, 0.667, 0.767, 0.706)},
    "H2O": {"EgoTac-i": (0.989, 0.647, 0.725, 0.846, 0.777), "EgoTac": (0.989, 0.743, 0.804, 0.904, 0.850)},
    "ARCTIC": {"EgoTac-i": (0.972, 0.676, 0.716, 0.905, 0.790), "EgoTac": (0.977, 0.669, 0.732, 0.897, 0.795)},
}
TABLEX7 = {
    "TACO": {"EgoTac-i": (0.974, 0.657, 0.732, 0.855, 0.788), "EgoTac": (0.973, 0.656, 0.729, 0.858, 0.787)},
    "HOI4D": {"EgoTac-i": (0.961, 0.575, 0.647, 0.828, 0.720), "EgoTac": (0.959, 0.579, 0.657, 0.818, 0.724)},
}
TABLE4 = {
    "OAKINK2": {"BSTRO": (0.537, 0.076, 0.172, 0.139, 0.134), "DECO": (0.655, 0.144, 0.291, 0.329, 0.243),
                "HACO": (0.772, 0.259, 0.356, 0.568, 0.400), "EgoTac": (0.844, 0.285, 0.498, 0.441, 0.435)},
    "FPHA": {"BSTRO": (0.535, 0.017, 0.080, 0.033, 0.032), "DECO": (0.635, 0.041, 0.161, 0.092, 0.075),
             "HACO": (0.699, 0.160, 0.187, 0.716, 0.268), "EgoTac": (0.758, 0.178, 0.304, 0.401, 0.290)},
}
TABLE5 = {1: (0.603, 0.065, 0.120), 4: (0.832, 0.263, 0.407), 6: (0.844, 0.285, 0.435)}  # AUROC, IoU, F1 (OAKINK2)
TABLE6 = {  # OAKINK2 (AUROC, IoU, F1) | OpenTouch (Force-Cosine, Rise-F1, Fall-F1)
    "EgoTac-SC only": ((0.60, 0.07, 0.12), (0.745, 0.404, 0.385)),
    "Contact-only HOI": ((0.84, 0.29, 0.44), None),
    "Mixed": ((0.84, 0.29, 0.44), (0.777, 0.403, 0.403)),
}
TABLEX4 = {  # OAKINK2 (AUROC, IoU, Precision, Recall, F1), 소수 둘째 자리
    "EgoTac-SC only": (0.60, 0.07, 0.35, 0.08, 0.12),
    "Contact-only HOI": (0.84, 0.29, 0.51, 0.45, 0.44),
    "EgoTac-SC + Contact-only HOI": (0.84, 0.29, 0.50, 0.44, 0.44),
}
DYN_KEYS = ["Force-Cosine", "Rise-F1", "Fall-F1", "DFT-Pearson", "Spec-Conv", "Dom-Freq-Err"]
DYN_HIGHER = [True, True, True, True, False, False]
TABLEX2 = {"EgoTac-i": (0.829, 0.396, 0.391, 0.831, 0.684, 0.206), "EgoTac": (0.844, 0.424, 0.397, 0.860, 0.645, 0.184)}
TABLEX3 = {  # OpenTouch, EgoTac-i, 데이터 비율
    0.1: (0.754, 0.397, 0.394, 0.754, 0.683, 0.127), 0.2: (0.756, 0.408, 0.409, 0.767, 0.656, 0.108),
    0.5: (0.756, 0.413, 0.405, 0.744, 0.699, 0.131), 1.0: (0.787, 0.419, 0.417, 0.771, 0.641, 0.119),
}
TABLEX5 = {"EgoTac-SC only": (0.745, 0.404, 0.385, 0.767, 0.656, 0.142),
           "EgoTac-SC + Contact-only HOI": (0.777, 0.403, 0.403, 0.756, 0.693, 0.127)}
TABLEX6 = {"EgoTac w/o Lcons": (0.759, 0.398, 0.400, 0.753, 0.672, 0.131),
           "EgoTac": (0.777, 0.403, 0.403, 0.756, 0.693, 0.127)}
RATIOS = [0.1, 0.2, 0.5, 1.0]
TABLEX8 = {  # EgoTac-i, (AUROC, IoU, Precision, Recall, F1)
    "HOT3D": [(0.914, 0.392, 0.586, 0.524, 0.524), (0.932, 0.454, 0.603, 0.603, 0.581),
              (0.958, 0.539, 0.634, 0.771, 0.658), (0.976, 0.587, 0.656, 0.771, 0.702)],
    "H2O": [(0.936, 0.323, 0.565, 0.469, 0.458), (0.954, 0.425, 0.626, 0.613, 0.574),
            (0.975, 0.567, 0.708, 0.737, 0.706), (0.989, 0.647, 0.725, 0.846, 0.777)],
    "ARCTIC": [(0.810, 0.236, 0.462, 0.356, 0.381), (0.846, 0.330, 0.483, 0.518, 0.480),
               (0.910, 0.475, 0.628, 0.674, 0.636), (0.972, 0.676, 0.716, 0.905, 0.790)],
    "TACO": [(0.933, 0.510, 0.647, 0.689, 0.660), (0.949, 0.564, 0.686, 0.743, 0.708),
             (0.968, 0.634, 0.720, 0.830, 0.769), (0.974, 0.657, 0.732, 0.855, 0.788)],
    "HOI4D": [(0.934, 0.449, 0.638, 0.629, 0.600), (0.943, 0.493, 0.641, 0.700, 0.644),
              (0.955, 0.547, 0.644, 0.785, 0.693), (0.961, 0.575, 0.647, 0.828, 0.720)],
}
TABLEX8_V1_HOT3D_RECALL = {0.5: 0.711, 1.0: 0.711}  # v1에서 다른 칸 (v2는 둘 다 0.771)

TABLE1_FRAMES = {  # 표 1 "# Frames" (백만), 9개 원천
    "EgoTac-SC": 3.9, "HOT3D": 1.5, "TACO": 5.2, "HOI4D": 2.4, "H2O": 0.571, "ARCTIC": 2.1,
    "OAKINK2": 4.0, "FPHA": 0.105, "OpenTouch": 0.55,
}
TABLE1_CLIPS_SC = 857
FPS_SC = 30
TRAIN_SOURCES = ["EgoTac-SC", "HOT3D", "HOI4D", "TACO", "H2O", "ARCTIC"]  # configs/train_h4.yaml 순서
CODE_MIN_QUOTA = [0.1, 0.05, 0.05, 0.05, 0.03, 0.03]
CODE_TAU = 0.5
PRE_SPLIT = 150  # configs: enable_pre_split true, pre_split_length 150
VAL_RATIO = 0.1

# Hugging Face wkzhang/EgoTac-SC aether_v1/manifest.json (리비전 3506c3e1): 묶음 45개의 (녹화 수, 원본 바이트)
MANIFEST_PARTS = [(40, 10691718810), (74, 10637641984), (40, 10692496580), (35, 10529465188), (26, 10525104455),
                  (21, 8319039742), (12, 10331025106), (16, 9596110955), (9, 9979526085), (17, 10512279631),
                  (19, 10541230361), (19, 10615016779), (18, 10578942582), (16, 10209798314), (17, 10589585067),
                  (14, 10200273102), (21, 10509581513), (20, 10064325508), (17, 9936436775), (18, 10133325584),
                  (19, 10139868531), (12, 10520386457), (13, 10062210601), (17, 10370831499), (17, 10543165380),
                  (20, 10164096977), (18, 10200199240), (13, 10420367310), (14, 10522118485), (18, 10323433353),
                  (14, 10544153304), (17, 10152613671), (18, 10131719704), (16, 10689989102), (13, 10632815662),
                  (14, 10641432938), (14, 10094688363), (14, 10519444539), (14, 10279419819), (22, 10555492950),
                  (19, 10689449074), (16, 10670048149), (14, 9834309323), (17, 10239962757), (5, 4094038776)]
MANIFEST_TOTAL_BYTES_README = 458229180085  # 데이터 카드 README의 합계 (위 목록의 합과 같아야 함)
MANIFEST_DAYS = {  # 녹화 이름(밀리초 Unix 시각, UTC)의 날짜별 개수
    "2025-11-20": 8, "2025-11-21": 16, "2025-11-22": 11, "2025-11-25": 19, "2025-11-26": 12, "2025-11-27": 20,
    "2025-11-28": 17, "2025-12-02": 14, "2025-12-03": 21, "2025-12-04": 15, "2025-12-05": 82, "2025-12-06": 41,
    "2025-12-08": 56, "2025-12-09": 64, "2025-12-10": 61, "2025-12-11": 14, "2025-12-17": 61, "2025-12-19": 84,
    "2025-12-20": 82, "2025-12-22": 1, "2025-12-23": 63, "2025-12-24": 93, "2025-12-27": 1, "2025-12-30": 1,
}


def r(x, n=4):
    return None if x is None else float(round(float(x), n))


def g_iou(f1):
    """같은 단위(프레임·배치)에서 IoU = F1 / (2 - F1). 볼록 함수라 평균에도 하한으로 남는다."""
    return f1 / (2.0 - f1)


# ---------------------------------------------------------------- V1 표 2
def v1_table2():
    mae, act = TABLE2["EgoTac"][0], TABLE2["EgoTac"][1]
    a_max = (mae + H3) / (act - H3)
    rows = {}
    for k, (m, ma, tp) in TABLE2.items():
        rows[k] = {"MAE": m, "MAE_act": ma, "TempPearson": tp,
                   "MAE_act_over_threshold_0.05": r(ma / 0.05, 3)}
    # w/o force supervision: 비활성 꼭짓점의 평균 오차 하한·상한 (활성 비율 a는 0..a_max)
    m, ma = TABLE2["w/o force supervision"][0], TABLE2["w/o force supervision"][1]
    e_lo = (m - H3 - 0.0 * (ma + H3)) / 1.0
    e_hi = (m + H3) / (1.0 - a_max)
    return {
        "rows": rows,
        "active_fraction_upper_bound": r(a_max, 4),
        "active_fraction_note": "MAE = a*MAE_act + (1-a)*MAE_inactive >= a*MAE_act 이므로 a <= MAE/MAE_act (반올림 폭 포함)",
        "wo_force_supervision_inactive_error_range_N": [r(e_lo, 3), r(e_hi, 3)],
        "MAE_act_change_without_active_loss_pct": r(100 * (0.097 - 0.056) / 0.056, 1),
        "temporal_pearson_gain_from_temporal_context": r(0.506 - 0.463, 3),
        "MAE_act_same_with_and_without_temporal_context": True,
    }


# ---------------------------------------------------------------- V2 접촉 표의 산술 경계
def bound_check(name, auroc, iou, p, rec, f1, h):
    out = {"row": name}
    lo_ok = (iou + h) >= g_iou(max(f1 - h, 0.0)) - 1e-12
    hi_ok = (iou - h) <= (f1 + h) + 1e-12
    out["IoU_lower_bound_g(F1)"] = r(g_iou(f1), 4)
    out["IoU"] = iou
    out["IoU_between_g(F1)_and_F1"] = bool(lo_ok and hi_ok)
    if p is not None:
        am = (p + rec) / 2.0
        hm = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
        out["F1_le_mean_of_P_and_R"] = bool((f1 - h) <= am + h + 1e-12)
        out["mean_of_P_and_R"] = r(am, 4)
        out["harmonic_of_means_minus_F1"] = r(hm - f1, 4)
    return out


def v2_contact_bounds():
    rows = []
    for ds, d in TABLE3.items():
        for m, v in d.items():
            rows.append(bound_check(f"표3 {ds} {m}", *v, H3))
    for ds, d in TABLEX7.items():
        for m, v in d.items():
            rows.append(bound_check(f"표X7 {ds} {m}", *v, H3))
    for ds, d in TABLE4.items():
        for m, v in d.items():
            rows.append(bound_check(f"표4 {ds} {m}", *v, H3))
    for n, (a, iou, f1) in TABLE5.items():
        rows.append(bound_check(f"표5 {n} datasets", a, iou, None, None, f1, H3))
    for k, v in TABLEX4.items():
        rows.append(bound_check(f"표X4 {k}", *v, H2))
    for ds, lst in TABLEX8.items():
        for ratio, v in zip(RATIOS, lst):
            rows.append(bound_check(f"표X8 {ds} {int(ratio * 100)}%", *v, H3))
    # v1의 HOT3D 50%·100% 재현율 0.711
    v1rows = []
    for ratio in (0.5, 1.0):
        a, iou, p, _, f1 = TABLEX8["HOT3D"][RATIOS.index(ratio)]
        v1rows.append(bound_check(f"v1 표X8 HOT3D {int(ratio * 100)}% (재현율 0.711)", a, iou, p,
                                  TABLEX8_V1_HOT3D_RECALL[ratio], f1, H3))
    n_fail_iou = sum(1 for x in rows if not x["IoU_between_g(F1)_and_F1"])
    n_fail_am = sum(1 for x in rows if x.get("F1_le_mean_of_P_and_R") is False)
    return {
        "assumption": "P, R, F1, IoU를 같은 단위(프레임 또는 배치)마다 계산해 평균했다고 본다. 그러면 단위마다 "
                      "IoU = F1/(2-F1) <= F1, F1 <= (P+R)/2 가 성립하고 평균에도 g(평균 F1) <= 평균 IoU <= 평균 F1, "
                      "평균 F1 <= (평균 P + 평균 R)/2 가 남는다.",
        "rows": rows,
        "n_rows": len(rows),
        "n_fail_IoU_bounds": n_fail_iou,
        "n_fail_F1_le_mean_PR": n_fail_am,
        "v1_hot3d_rows": v1rows,
    }


# ---------------------------------------------------------------- V3 표 사이 대조
def rounds_to(x, y, nd):
    return abs(round(x + 1e-12, nd) - y) < 1e-9 or abs(x - y) <= 10 ** (-nd) / 2 + 1e-9


def v3_cross_tables():
    out = []
    e = TABLE4["OAKINK2"]["EgoTac"]
    out.append({"what": "표4 EgoTac(OAKINK2) = 표5 6 datasets (AUROC, IoU, F1)",
                "ok": TABLE5[6] == (e[0], e[1], e[4])})
    out.append({"what": "표4 EgoTac(OAKINK2) 반올림 = 표6 Mixed (AUROC, IoU, F1)",
                "ok": all(rounds_to(a, b, 2) for a, b in zip((e[0], e[1], e[4]), TABLE6["Mixed"][0]))})
    out.append({"what": "표4 EgoTac(OAKINK2) 반올림 = 표X4 SC + HOI (P, R)",
                "ok": rounds_to(e[2], TABLEX4["EgoTac-SC + Contact-only HOI"][2], 2)
                and rounds_to(e[3], TABLEX4["EgoTac-SC + Contact-only HOI"][3], 2)})
    s = TABLE5[1]
    out.append({"what": "표5 1 dataset 반올림 = 표6·표X4 EgoTac-SC only (AUROC, IoU, F1)",
                "ok": all(rounds_to(a, b, 2) for a, b in zip(s, TABLE6["EgoTac-SC only"][0]))})
    out.append({"what": "표6 OpenTouch = 표X5 (SC only, Mixed)",
                "ok": TABLE6["EgoTac-SC only"][1] == TABLEX5["EgoTac-SC only"][:3]
                and TABLE6["Mixed"][1] == TABLEX5["EgoTac-SC + Contact-only HOI"][:3]})
    out.append({"what": "표X5 Mixed = 표X6 EgoTac (여섯 지표)",
                "ok": TABLEX5["EgoTac-SC + Contact-only HOI"] == TABLEX6["EgoTac"]})
    for ds in ("HOT3D", "H2O", "ARCTIC"):
        out.append({"what": f"표3 EgoTac-i {ds} = 표X8 {ds} 100% (v2)", "ok": TABLE3[ds]["EgoTac-i"] == TABLEX8[ds][3]})
    for ds in ("TACO", "HOI4D"):
        out.append({"what": f"표X7 EgoTac-i {ds} = 표X8 {ds} 100%", "ok": TABLEX7[ds]["EgoTac-i"] == TABLEX8[ds][3]})
    v1_row = list(TABLEX8["HOT3D"][3])
    v1_row[3] = TABLEX8_V1_HOT3D_RECALL[1.0]
    out.append({"what": "v1: 표3 EgoTac-i HOT3D 재현율 0.771 대 표X8 100% 재현율 0.711", "ok": tuple(v1_row) == TABLE3["HOT3D"]["EgoTac-i"]})
    # EgoTac-i(100%) 대 EgoTac: OpenTouch(표X3 100% 대 표X5·X6) 과 EgoTac-SC(표X2)
    x3, x6 = TABLEX3[1.0], TABLEX6["EgoTac"]
    better_i = [(k, a, b) for k, a, b, hb in zip(DYN_KEYS, x3, x6, DYN_HIGHER) if (a > b if hb else a < b)]
    x2i, x2 = TABLEX2["EgoTac-i"], TABLEX2["EgoTac"]
    better_t = [(k, a, b) for k, a, b, hb in zip(DYN_KEYS, x2, x2i, DYN_HIGHER) if (a > b if hb else a < b)]
    return {
        "checks": out,
        "opentouch_egotac_i_100pct_better_than_egotac": {"n": len(better_i), "of": 6,
                                                         "rows": [{"metric": k, "EgoTac-i_100%": a, "EgoTac": b} for k, a, b in better_i]},
        "egotac_sc_egotac_better_than_egotac_i": {"n": len(better_t), "of": 6},
        "mixed_vs_sc_only_opentouch": [{"metric": k, "SC_only": a, "Mixed": b,
                                        "mixed_better": bool(b > a if hb else b < a)}
                                       for k, a, b, hb in zip(DYN_KEYS, TABLEX5["EgoTac-SC only"],
                                                              TABLEX5["EgoTac-SC + Contact-only HOI"], DYN_HIGHER)],
        "lcons_effect_opentouch": [{"metric": k, "wo_Lcons": a, "with_Lcons": b, "with_better": bool(b > a if hb else b < a)}
                                   for k, a, b, hb in zip(DYN_KEYS, TABLEX6["EgoTac w/o Lcons"], TABLEX6["EgoTac"], DYN_HIGHER)],
        "temporal_context_in_domain_contact_F1_gain": {ds: r(t["EgoTac"][4] - t["EgoTac-i"][4], 3)
                                                       for ds, t in {**TABLE3, **TABLEX7}.items()},
    }


# ---------------------------------------------------------------- V4 판 비교
def v4_versions():
    p1, p2 = ROOT / "paper" / "paper_v1.txt", ROOT / "paper" / "paper.txt"
    recorded = {
        "numeric_lines_changed": [
            {"v1": "50% 0.958 0.539 0.634 0.711 0.658", "v2": "50% 0.958 0.539 0.634 0.771 0.658"},
            {"v1": "100% 0.976 0.587 0.656 0.711 0.702", "v2": "100% 0.976 0.587 0.656 0.771 0.702"},
        ],
        "source": "기록값 (2026-12-18 두 판 비교)",
    }
    if not (p1.exists() and p2.exists()):
        return recorded

    def norm(p):
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in p.read_text(encoding="utf-8").splitlines()]
        lines = [ln for ln in lines if ln]
        for i, ln in enumerate(lines):
            if ln.startswith("NeurIPS Paper Checklist"):
                return lines[:i]
        return lines

    a, b = norm(p1), norm(p2)
    num = re.compile(r"\d\.\d{2,3}")
    dels, adds = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        dels += [x for x in a[i1:i2] if num.search(x)]
        adds += [x for x in b[j1:j2] if num.search(x)]
    # 자리만 옮긴 줄은 빼고 내용이 바뀐 숫자 줄만 남긴다
    moved = set(dels) & set(adds)
    changed_v1 = [x for x in dels if x not in moved]
    changed_v2 = [x for x in adds if x not in moved]
    tables_v1 = sorted(set(re.findall(r"Table (?:X?\d+)", " ".join(a))))
    tables_v2 = sorted(set(re.findall(r"Table (?:X?\d+)", " ".join(b))))
    return {
        "source": "paper_v1.txt 와 paper.txt 직접 비교 (체크리스트 앞까지)",
        "lines_v1": len(a), "lines_v2": len(b),
        "numeric_lines_only_in_v1": changed_v1,
        "numeric_lines_only_in_v2": changed_v2,
        "tables_only_in_v2": [t for t in tables_v2 if t not in tables_v1],
        "tables_only_in_v1": [t for t in tables_v1 if t not in tables_v2],
        "recorded": recorded,
    }


# ---------------------------------------------------------------- V5 표 4 차이와 필요한 표본 수
def v5_table4_power():
    names = ["AUROC", "IoU", "Precision", "Recall", "F1"]
    alpha_fam = 0.05
    m = 10  # 두 데이터셋 x 다섯 지표
    z_a = stats.norm.ppf(1 - alpha_fam / (2 * m))  # 가장 엄한 Holm 단계(= Bonferroni)
    z_a1 = stats.norm.ppf(1 - alpha_fam / 2)
    z_b = stats.norm.ppf(0.8)
    sds = [0.05, 0.1, 0.15, 0.2, 0.3]
    out = {"assumption": "논문에 단위별 값이 없어, EgoTac - HACO 짝 차이의 표준편차 sd_d를 0.05-0.3으로 가정. "
                         "필요 n = ((z_alpha + z_beta) sd_d / 차이)^2, 검정력 0.8, 양측. 열 비교 Holm 가장 엄한 단계(0.005)와 단일 비교(0.05).",
           "z_alpha_holm_first": r(z_a, 3), "rows": []}
    for ds in ("OAKINK2", "FPHA"):
        e, h = TABLE4[ds]["EgoTac"], TABLE4[ds]["HACO"]
        for k, a, b in zip(names, e, h):
            d = a - b
            row = {"dataset": ds, "metric": k, "EgoTac": a, "HACO": b, "diff": r(d, 3)}
            row["n_needed_holm"] = {str(s): int(math.ceil(((z_a + z_b) * s / abs(d)) ** 2)) for s in sds}
            row["n_needed_single"] = {str(s): int(math.ceil(((z_a1 + z_b) * s / abs(d)) ** 2)) for s in sds}
            out["rows"].append(row)
    out["reference_units"] = {"OAKINK2_sequences_table1": 627,
                              "note": "표 1의 OakInk2 클립 수. 평가에 쓴 시퀀스·프레임 수는 논문에 없음. FPHA는 물체 자세·메시가 없는 시퀀스를 변환기가 건너뜀."}
    # HACO의 평가 규약: 접촉이 전혀 없는 손은 평가에서 뺀다(HACO 논문 5.2절). EgoTac은 처리 방식을 적지 않음.
    out["haco_protocol_note"] = "HACO 논문(arXiv:2505.11152, 5.2절)은 접촉이 전혀 없는 손을 평가에서 뺀다고 적는다. EgoTac 본문에는 비접촉 프레임 처리 규칙이 없다."
    out["haco_training_sets"] = ["ObMan", "DexYCB", "MOW", "HO3D", "H2O3D", "ARCTIC", "HOI4D", "H2O",
                                 "InterHand2.6M", "HIC", "PROX", "RICH", "Decaf", "Hi4D"]
    return out


# ---------------------------------------------------------------- V6 데이터 다양성 (표 5·6·X4)
def v6_diversity():
    t = TABLE5
    inc = {"1->4": [r(b - a, 3) for a, b in zip(t[1], t[4])], "4->6": [r(b - a, 3) for a, b in zip(t[4], t[6])]}
    share = [r((t[4][i] - t[1][i]) / (t[6][i] - t[1][i]), 3) for i in range(3)]
    return {
        "increments": inc,
        "share_of_total_gain_reached_at_4": dict(zip(["AUROC", "IoU", "F1"], share)),
        "contact_only_5_sources_equals_6_sources_at_2dp": TABLE6["Contact-only HOI"][0] == TABLE6["Mixed"][0],
        "note": "표 5의 '4 datasets' 구성은 논문에 없다. '1 dataset'은 표 6·X4의 EgoTac-SC only와 반올림이 맞는다. "
                "EgoTac-SC를 뺀 접촉 전용 5개 원천이 6개 원천과 OAKINK2 접촉에서 소수 둘째 자리까지 같다.",
    }


# ---------------------------------------------------------------- V7 데이터 양 곡선 다시 맞추기
def fit_curves(xs, ys, higher_better=True):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    lx = np.log10(xs)
    res = {}
    # (a) 로그 선형 m = a + b log10 x
    b, a = np.polyfit(lx, ys, 1)
    pred = a + b * lx
    ss = np.sum((ys - ys.mean()) ** 2)
    res["loglin_slope_per_decade"] = r(b, 4)
    res["loglin_R2"] = r(1 - np.sum((ys - pred) ** 2) / ss if ss > 0 else float("nan"), 4)
    # (b) 거듭제곱: 오차 e = 1 - m (높을수록 좋은 지표) 또는 e = m (낮을수록 좋은 지표), log e = log c - k log x
    e = (1 - ys) if higher_better else ys
    if np.all(e > 0):
        k, c = np.polyfit(lx, np.log10(e), 1)
        pe = c + k * lx
        sse = np.sum((np.log10(e) - pe) ** 2)
        sst = np.sum((np.log10(e) - np.log10(e).mean()) ** 2)
        res["power_exponent_on_error"] = r(-k, 4)
        res["power_R2_logspace"] = r(1 - sse / sst if sst > 0 else float("nan"), 4)
    # (c) 앞 세 점으로 맞춰 100%를 외삽
    b3, a3 = np.polyfit(lx[:3], ys[:3], 1)
    res["loglin_first3_predict_last"] = r(a3 + b3 * lx[3], 4)
    res["loglin_first3_residual_last"] = r(ys[3] - (a3 + b3 * lx[3]), 4)
    # (d) 기울기 변화: 10->20 대 50->100 (로그 10배당)
    s1 = (ys[1] - ys[0]) / (lx[1] - lx[0])
    s3 = (ys[3] - ys[2]) / (lx[3] - lx[2])
    res["slope_10_20_per_decade"] = r(s1, 4)
    res["slope_50_100_per_decade"] = r(s3, 4)
    d = np.diff(ys)
    res["monotone"] = bool(np.all(d > 0) if higher_better else np.all(d < 0))
    res["n_points"] = int(len(xs))
    return res


def v7_scaling():
    names = ["AUROC", "IoU", "Precision", "Recall", "F1"]
    x8 = {}
    for ds, lst in TABLEX8.items():
        arr = np.array(lst)
        x8[ds] = {nm: fit_curves(RATIOS, arr[:, j]) for j, nm in enumerate(names)}
    x3 = {}
    arr = np.array([TABLEX3[x] for x in RATIOS])
    for j, (nm, hb) in enumerate(zip(DYN_KEYS, DYN_HIGHER)):
        x3[nm] = fit_curves(RATIOS, arr[:, j], hb)
        x3[nm]["values"] = [float(v) for v in arr[:, j]]
    mono8 = {nm: sum(1 for ds in x8 if x8[ds][nm]["monotone"]) for nm in names}
    accel = sum(1 for ds in x8 for nm in ("AUROC", "IoU", "F1") if x8[ds][nm]["slope_50_100_per_decade"] > x8[ds][nm]["slope_10_20_per_decade"])
    return {
        "note": "점 4개(10, 20, 50, 100%)에 두 매개변수 곡선을 맞춘다. 자유도가 2뿐이라 R2는 참고용이다. 시드 반복과 오차 막대는 논문에 없다.",
        "tableX8": x8,
        "tableX8_monotone_count_of5": mono8,
        "tableX8_accelerating_in_log_x_count": {"n": accel, "of": 15, "what": "AUROC·IoU·F1 x 5 데이터셋 중 50->100 기울기가 10->20 기울기보다 큰 경우"},
        "tableX3": x3,
        "tableX3_monotone_metrics": [nm for nm in DYN_KEYS if x3[nm]["monotone"]],
        "tableX3_force_cosine_10_to_50_change": r(TABLEX3[0.5][0] - TABLEX3[0.1][0], 3),
        "tableX3_force_cosine_50_to_100_change": r(TABLEX3[1.0][0] - TABLEX3[0.5][0], 3),
    }


# ---------------------------------------------------------------- V8 말뭉치 구성과 표본 추출
def temperature_counts(pool, tau, quotas, total=None):
    """vt_dataset.py _resample_indices_by_source_order_temperature 의 개수 계산을 따라 한다."""
    pool = np.asarray(pool, float)
    total = int(pool.sum()) if total is None else int(total)
    w = np.power(np.maximum(pool, 1.0), tau)
    expected = total * w / w.sum()
    cnt = np.floor(expected).astype(int)
    remain = total - cnt.sum()
    order = np.argsort(-(expected - cnt), kind="stable")
    for i in range(remain):
        cnt[order[i % len(order)]] += 1
    mins = np.floor(total * np.asarray(quotas)).astype(int)
    cnt = np.maximum(cnt, mins)
    overflow = cnt.sum() - total
    while overflow > 0:
        red = [i for i in range(len(cnt)) if cnt[i] > mins[i]]
        if not red:
            break
        red.sort(key=lambda i: (cnt[i] - mins[i], cnt[i]), reverse=True)
        for i in red:
            if overflow <= 0:
                break
            if cnt[i] > mins[i]:
                cnt[i] -= 1
                overflow -= 1
    return cnt


def v8_corpus():
    sc_frames = TABLE1_FRAMES["EgoTac-SC"] * 1e6
    frames_per_clip = sc_frames / TABLE1_CLIPS_SC
    tot_bytes = sum(b for _, b in MANIFEST_PARTS)
    n_rec = sum(n for n, _ in MANIFEST_PARTS)
    sum9 = sum(TABLE1_FRAMES.values())
    out = {
        "EgoTac_SC": {
            "frames_table1": sc_frames, "clips_table1": TABLE1_CLIPS_SC,
            "frames_per_clip": r(frames_per_clip, 1), "seconds_per_clip_at_30fps": r(frames_per_clip / FPS_SC, 1),
            "hours_total_at_30fps": r(sc_frames / FPS_SC / 3600, 2),
            "manifest_recordings": n_rec, "manifest_bytes": tot_bytes, "manifest_GB": r(tot_bytes / 1e9, 2),
            "manifest_bytes_match_card": tot_bytes == MANIFEST_TOTAL_BYTES_README,
            "bytes_per_frame_if_3.9M": r(tot_bytes / sc_frames, 0),
            "manifest_days": len(MANIFEST_DAYS), "manifest_first_day": min(MANIFEST_DAYS), "manifest_last_day": max(MANIFEST_DAYS),
            "sensors_total": 264, "sensors_per_hand": 60 + 72,
            "code_patch_grid_cells": 5 * 4 * 3 + 5 * 15, "code_palm_padding_cells": 3,
        },
        "corpus": {
            "claimed_samples_M": 5.7,
            "table1_frames_sum_9_sources_M": r(sum9, 3),
            "table1_frames_sum_train_6_sources_M": r(sum(TABLE1_FRAMES[s] for s in TRAIN_SOURCES), 3),
            "EgoTac_SC_share_of_5.7M_if_all_frames": r(3.9 / 5.7, 3),
            "other_8_sources_at_most_M": r(5.7 - 3.9, 2),
            "note": "표 1 프레임은 원 데이터셋의 전체(여러 시점 포함) 크기라 5.7M의 몫이 아니다. 원천별 몫과 학습에 쓴 표본 수는 논문에 없다.",
        },
    }
    # 온도 표본 추출의 몫: 원천별 크기를 가정한 예시 (실제 크기는 논문·코드에 없음)
    scen = {}
    for sc_share in (0.5, 0.68, 0.8):
        pool = np.array([sc_share] + [(1 - sc_share) / 5] * 5) * 1e6
        cnt = temperature_counts(pool, CODE_TAU, CODE_MIN_QUOTA)
        scen[f"SC_{sc_share}"] = {"pool_share": [r(x, 3) for x in pool / pool.sum()],
                                  "epoch_share": [r(x, 3) for x in cnt / cnt.sum()]}
    pool_t1 = np.array([TABLE1_FRAMES[s] for s in TRAIN_SOURCES]) * 1e6
    cnt = temperature_counts(pool_t1, CODE_TAU, CODE_MIN_QUOTA)
    scen["table1_frames_as_pool"] = {"pool_share": [r(x, 3) for x in pool_t1 / pool_t1.sum()],
                                     "epoch_share": [r(x, 3) for x in cnt / cnt.sum()]}
    out["temperature_sampling_examples"] = {"sources": TRAIN_SOURCES, "tau": CODE_TAU, "min_quota": CODE_MIN_QUOTA,
                                            "scenarios": scen,
                                            "note": "원천 크기는 가정이다. EgoTac-SC 몫 s와 나머지 다섯의 균등 분배를 두거나, 표 1 프레임 수를 그대로 썼다."}
    return out


# ---------------------------------------------------------------- V9 분할 단위 (150프레임 조각)
def v9_split():
    m_mean = TABLE1_FRAMES["EgoTac-SC"] * 1e6 / TABLE1_CLIPS_SC / PRE_SPLIT
    rows = []
    for use in RATIOS:
        q = (1 - VAL_RATIO) * use  # 이웃 조각이 학습에 들어갈 확률
        rows.append({"use_ratio": use, "P_val_chunk_has_adjacent_train_chunk": r(1 - (1 - q) ** 2, 4),
                     "P_val_chunk_both_neighbors_in_train": r(q * q, 4)})
    # 녹화별 조각 수 분포: 묶음별 평균 크기(바이트 비례)로 프레임 수를 나눠 준다(가정)
    sizes = []
    for n, b in MANIFEST_PARTS:
        sizes += [b / n] * n
    sizes = np.array(sizes)
    frames = sizes / sizes.sum() * TABLE1_FRAMES["EgoTac-SC"] * 1e6
    m = np.floor(frames / PRE_SPLIT)
    p_has_val = 1 - (1 - VAL_RATIO) ** m
    p_has_train = 1 - VAL_RATIO ** m
    p_both = 1 - (1 - VAL_RATIO) ** m - VAL_RATIO ** m
    return {
        "pre_split_length_frames": PRE_SPLIT, "seconds_per_chunk_at_30fps": PRE_SPLIT / FPS_SC,
        "mean_chunks_per_recording": r(m_mean, 2),
        "adjacency_by_use_ratio": rows,
        "recordings_with_val_chunk_expected_share": r(p_has_val.mean(), 4),
        "recordings_in_both_splits_expected_share": r(p_both.mean(), 4),
        "recordings_only_val_expected": r((VAL_RATIO ** m).sum(), 4),
        "chunks_per_recording_quantiles_assumed": [r(x, 1) for x in np.percentile(m, [5, 25, 50, 75, 95])],
        "note": "코드(vt_dataset.py)는 긴 에피소드를 150프레임 조각으로 자른 뒤 조각 단위로 9:1을 무작위로 나눈다. "
                "녹화별 프레임 수는 묶음 크기 비례로 가정했다(바이트가 프레임 수에 비례한다는 가정).",
    }


# ---------------------------------------------------------------- V10 본문 주장
def v10_claims():
    auroc = {f"{ds} {m}": v[0] for ds, d in {**TABLE3, **TABLEX7}.items() for m, v in d.items()}
    f1 = {f"{ds} {m}": v[4] for ds, d in {**TABLE3, **TABLEX7}.items() for m, v in d.items()}
    e4 = {ds: {k: r(a - b, 3) for k, a, b in zip(["AUROC", "IoU", "Precision", "Recall", "F1"],
                                                  TABLE4[ds]["EgoTac"], TABLE4[ds]["HACO"])} for ds in TABLE4}
    return {
        "MAE_act_below_0.06": TABLE2["EgoTac"][1] < 0.06,
        "global_MAE": TABLE2["EgoTac"][0],
        "AUROC_gt_0.97_table3": all(v[0] > 0.97 for d in TABLE3.values() for v in d.values()),
        "AUROC_gt_0.97_incl_X7": {k: v > 0.97 for k, v in auroc.items()},
        "F1_gt_0.70_all_in_domain": all(v > 0.70 for v in f1.values()),
        "egotac_minus_haco": e4,
        "egotac_wins_metrics_per_dataset": {ds: [k for k, v in e4[ds].items() if v > 0] for ds in e4},
        "opentouch_rise_fall_above_0.4_x3": {str(x): (TABLEX3[x][1] > 0.4, TABLEX3[x][2] > 0.4) for x in RATIOS},
        "opentouch_cosine_above_0.7_x3": {str(x): TABLEX3[x][0] > 0.7 for x in RATIOS},
    }


# ---------------------------------------------------------------- V11 공개 체크포인트 크기와 코드 구조
def v11_param_count():
    """공식 코드의 모듈 정의(configs/train_h4.yaml 기본값)로 파라미터 수를 세고 체크포인트 바이트 수와 견준다.

    가정: timm vit_base_patch14_dinov2.lvd142m(224 입력, LayerScale 포함, 등록 토큰 없음),
    timm AttentionPoolLatent(잠재 토큰 1개, MLP 4배), 저장 dtype fp32. 학습되지 않는 정규화 통계도 state_dict에 들어 있다.
    """
    def lin(i, o, bias=True):
        return i * o + (o if bias else 0)

    d, L, ff_vit, V2 = 768, 12, 3072, 1556
    n_patch = (224 // 14) ** 2
    vit_block = (2 * d + lin(d, 3 * d) + lin(d, d) + d      # norm1, qkv, proj, LayerScale
                 + 2 * d + lin(d, ff_vit) + lin(ff_vit, d) + d)  # norm2, MLP, LayerScale
    parts = {
        "vit_dinov2_b14": lin(3 * 14 * 14, d) + d + (n_patch + 1) * d + L * vit_block + 2 * d,
        # 프레임 안 패치 토큰 256개를 토큰 하나로 모으는 timm AttentionPoolLatent (feature_aggregation: map)
        "frame_pool_map": d + lin(d, d) + lin(d, 2 * d) + lin(d, d) + 2 * d + lin(d, 4 * d) + lin(4 * d, d),
        # 프레임 T개를 모으는 AttentivePooler(질의 1개, 헤드 16): 출력 투영이 없다
        "temporal_pool": d + 2 * d + lin(d, d) + lin(d, 2 * d) + 2 * d + lin(d, 4 * d) + lin(4 * d, d),
        "decoder_input_emb_pos_cond": lin(V2, d) + d + lin(d, d),  # input_emb, pos_emb(K=1), cond_obs_emb(만들어지지만 쓰지 않음)
        # 층마다 AdaLN MLP: Linear(768, 3072) - Mish - Linear(3072, 1536)
        "decoder_adaln_mlps": L * (lin(d, 4 * d) + lin(4 * d, 2 * d)),
        # DiT 블록: RMSNorm 3개, q, kv, q/k RMSNorm(헤드 64), proj, FFN(768 -> 768 -> 768)
        "decoder_blocks": L * (3 * d + lin(d, d) + lin(d, 2 * d) + 2 * 64 + lin(d, d) + lin(d, d) + lin(d, d)),
        "decoder_ln_f": 2 * d,
        # 힘 머리와 접촉 머리: Linear(768, 768) - Mish - Linear(768, 768) - Mish - Linear(768, 1556)
        "heads_force_contact": 2 * (lin(d, d) + lin(d, d) + lin(d, V2)),
        "learnable_query_tokens": 1 * V2,
    }
    total = sum(parts.values())
    normalizer_floats = 6 * V2 + 6 * 3  # 힘: scale, offset, min, max, mean, std / RGB(ImageNet): 같은 6개 x 3채널
    ckpt_bytes = {"egotac_base_h4": 933773086, "egotac_base_h1": 933773086}  # weights/*.json
    fp32_bytes = 4 * (total + normalizer_floats)
    dec = parts["decoder_input_emb_pos_cond"] + parts["decoder_adaln_mlps"] + parts["decoder_blocks"] + parts["decoder_ln_f"]
    return {
        "assumption": "모듈 정의를 읽어 센 값. timm 판에 따라 수천 개 차이가 날 수 있다. 저장 dtype은 fp32로 가정.",
        "parts": parts,
        "total_params": int(total),
        "share_of_total": {k: r(v / total, 4) for k, v in parts.items()},
        "decoder_params": int(dec),
        "adaln_share_of_decoder": r(parts["decoder_adaln_mlps"] / dec, 4),
        "normalizer_floats": normalizer_floats,
        "fp32_bytes_params_plus_normalizer": int(fp32_bytes),
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_minus_fp32_bytes": int(ckpt_bytes["egotac_base_h4"] - fp32_bytes),
        "relative_gap": r((ckpt_bytes["egotac_base_h4"] - fp32_bytes) / ckpt_bytes["egotac_base_h4"], 6),
        "h4_equals_h1_bytes": ckpt_bytes["egotac_base_h4"] == ckpt_bytes["egotac_base_h1"],
        "note": "남는 바이트는 state_dict 키 이름, torch 저장 형식(zip)의 머리와 정렬, 함께 저장된 정책 설정(payload['policy'])의 몫으로 본다. "
                "관측 창 T는 파라미터 수를 바꾸지 않으므로 h4와 h1의 크기가 같은 것과 맞는다. "
                "K = 1이라 디코더의 질의 토큰은 하나이고, 자기 주의는 자기 자신만 본다.",
    }


def main():
    res = {
        "paper": "EgoTac: In-the-wild Tactile Prediction from Egocentric Vision, arXiv:2608.15060 v2 (2026-10-16)",
        "V1_table2": v1_table2(),
        "V2_contact_bounds": v2_contact_bounds(),
        "V3_cross_tables": v3_cross_tables(),
        "V4_versions": v4_versions(),
        "V5_table4_power": v5_table4_power(),
        "V6_diversity": v6_diversity(),
        "V7_scaling": v7_scaling(),
        "V8_corpus": v8_corpus(),
        "V9_split": v9_split(),
        "V10_claims": v10_claims(),
        "V11_param_count": v11_param_count(),
        "tables": {"table2": TABLE2, "table3": TABLE3, "tableX7": TABLEX7, "table4": TABLE4,
                   "table5": {str(k): v for k, v in TABLE5.items()}, "tableX2": TABLEX2,
                   "tableX3": {str(k): v for k, v in TABLEX3.items()}, "tableX5": TABLEX5, "tableX6": TABLEX6,
                   "tableX8": TABLEX8, "ratios": RATIOS, "dyn_keys": DYN_KEYS},
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    v2 = res["V2_contact_bounds"]
    print("V1 active fraction <=", res["V1_table2"]["active_fraction_upper_bound"])
    print("V2 rows", v2["n_rows"], "IoU bound fails", v2["n_fail_IoU_bounds"], "F1<=mean(P,R) fails", v2["n_fail_F1_le_mean_PR"])
    for x in v2["v1_hot3d_rows"]:
        print("   ", x["row"], "F1<=mean(P,R):", x["F1_le_mean_of_P_and_R"], "mean", x["mean_of_P_and_R"])
    print("V3", [(c["what"][:40], c["ok"]) for c in res["V3_cross_tables"]["checks"]])
    print("V3 OpenTouch EgoTac-i 100% better on", res["V3_cross_tables"]["opentouch_egotac_i_100pct_better_than_egotac"]["n"], "of 6")
    v4 = res["V4_versions"]
    print("V4", v4.get("source"), v4.get("numeric_lines_only_in_v1"), v4.get("numeric_lines_only_in_v2"), v4.get("tables_only_in_v2"))
    print("V7 X8 monotone", res["V7_scaling"]["tableX8_monotone_count_of5"], "accel", res["V7_scaling"]["tableX8_accelerating_in_log_x_count"])
    print("V7 X3 monotone", res["V7_scaling"]["tableX3_monotone_metrics"])
    print("V8", res["V8_corpus"]["EgoTac_SC"], res["V8_corpus"]["temperature_sampling_examples"]["scenarios"])
    print("V9", res["V9_split"])
    v11 = res["V11_param_count"]
    print("V11 params", v11["total_params"], "fp32 bytes", v11["fp32_bytes_params_plus_normalizer"],
          "ckpt - fp32", v11["checkpoint_minus_fp32_bytes"], "rel", v11["relative_gap"], v11["share_of_total"])
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
