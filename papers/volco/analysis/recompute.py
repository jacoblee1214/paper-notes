"""VolCo (arXiv:2610.10197 v1) 표·본문 수치 재계산과 검정.

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 1초 안쪽)

V1  표 1 상대 개선율(EPE, F@5, F@15, AUC)과 점 수(64 x 4^3 = 4096)
V2  표 2·3 상대 개선율과 본문 백분율(14.8, 32.5, 1.6, 12.3, 28.5, 18.2)
V3  표 2·3 지표별 순위(관통 깊이 PD, 교차 부피 IV, 접촉 면적 CA, 다양성)
V4  "much less severe penetrations": PD 배수(기준선별)
V5  Welch 검정과 Holm 보정 (시행 수 가정: 물체 수 x 20, 코드 기본값 test.n_samples = 20)
V6  검출에 필요한 표본 수, 평균 - 표준편차 < 0인 행(분포 비대칭), 로그정규 가정 중앙값
V7  IV/CA(평균의 비) — 코드에 있는 지표, 논문에는 없음
V8  표 4 절제: 한 요인만 바뀌는 쌍과 본문이 든 쌍
V9  표 5 시간 합, 순위, 배치 확장 비율
V10 표 사이 일치(표 4 행 7 = 표 2 Ours, 표 4 행 1 = 표 5 Point-Contact, 표 5 = 표 2 기준선)
V11 격자 기하(간격, d0, 부피, 점 수)와 128개 부피의 표면 덮개 상한
V12 데이터 수(323,622 x 1,024 = 331.4M, 부피 데이터셋의 프레임당 근방 점)
V13 접촉 비율 1.00의 Wilson 구간, 엔트로피 상한 ln 20
"""
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TXT = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8") if (ROOT / "paper" / "paper.txt").exists() else ""
LINES = TXT.splitlines()


def loc(pattern):
    """paper.txt에서 pattern이 처음 나오는 행 번호(1부터). 없으면 None."""
    rx = re.compile(pattern)
    for i, line in enumerate(LINES, 1):
        if rx.search(line):
            return i
    return None


# ---------------------------------------------------------------- 표 값 (원문 7–9쪽)
T1 = {  # 표 1: EPE(mm) 낮을수록, F@5, F@15, AUC 높을수록
    "ContactOpt": [89.42, 0.125, 0.365, 0.067],
    "ContactGen": [59.38, 0.405, 0.773, 0.619],
    "ManiDext": [11.19, 0.616, 0.923, 0.785],
    "Sparse (64x4^3)": [6.70, 0.739, 0.970, 0.868],
    "Normal (128x8^3)": [6.33, 0.752, 0.971, 0.875],
}
T1_PCT = {"Sparse (64x4^3)": [40.1, 20.0, 5.1, 10.6], "Normal (128x8^3)": [43.4, 22.1, 5.2, 11.4]}

# 표 2 (GRAB), 표 3 (HO3D): (SD mean, SD std, PD mean, PD std, IV mean, IV std, CA mean, CA std, CR, Entropy, Cluster)
COLS = ["SD", "PD", "IV", "CA"]
T2 = {
    "GrabNet": (1.02, 2.07, 0.40, 0.34, 7.43, 9.89, 25.5, 13.5, 1.00, 2.79, 2.57),
    "ContactGen": (2.32, 3.47, 0.52, 0.49, 3.32, 3.46, 19.9, 13.3, 0.99, 2.76, 4.28),
    "FastGrasp": (2.55, 3.71, 0.53, 0.66, 2.02, 2.19, 13.3, 7.42, 0.86, 2.77, 0.41),
    "FAGrasp": (0.61, 1.37, 0.73, 0.67, 4.74, 4.71, 30.6, 11.1, 1.00, 2.65, 3.84),
    "Ours": (0.52, 0.64, 0.27, 0.28, 3.78, 4.05, 31.1, 12.9, 1.00, 2.77, 3.61),
}
T3 = {
    "GrabNet": (1.61, 2.84, 1.04, 0.78, 8.30, 6.69, 31.4, 17.7, 1.00, 2.87, 3.18),
    "GraspTTA": (4.17, 4.21, 1.12, 0.92, 3.40, 3.38, 16.6, 15.5, 0.72, 2.76, 0.22),
    "ContactGen": (3.41, 4.31, 0.98, 0.78, 4.01, 2.93, 19.9, 12.3, 0.95, 2.77, 4.56),
    "FastGrasp": (2.49, 3.35, 1.18, 0.88, 9.54, 19.7, 18.1, 15.2, 1.00, 2.76, 0.34),
    "FAGrasp": (1.21, 1.93, 1.93, 1.33, 45.4, 93.6, 38.4, 21.8, 1.00, 2.76, 4.17),
    "Ours": (1.06, 1.68, 0.70, 0.64, 10.9, 27.3, 45.4, 29.2, 1.00, 2.85, 3.85),
}
LOWER_BETTER = {"SD": True, "PD": True, "IV": True, "CA": False}
TABLE_PCT = {"T2": {"SD": 14.8, "PD": 32.5, "CA": 1.6}, "T3": {"SD": 12.3, "PD": 28.6, "CA": 18.2}}
TEXT_PCT = {"T2": {"SD": 14.8, "PD": 32.5, "CA": 1.6}, "T3": {"SD": 12.3, "PD": 28.5, "CA": 18.2}}
N_OBJ = {"T2": 6, "T3": 10}  # GRAB 시험 물체 6개(코드 grab_dataset.test_objects), HO3D 10개(논문 4절)
N_SAMPLES_PER_OBJ = 20  # 코드 기본값 config/volcodiff_128_8.yaml test.n_samples. 논문에는 없음

# 표 4 절제: (VolCo, Prior, Stability, Init) -> (SD, PD, IV, CR, CA)
T4 = {
    1: ((0, 0, 0, 0), (1.72, 0.42, 4.64, 0.92, 24.7)),
    2: ((1, 0, 0, 0), (1.28, 0.42, 2.34, 1.00, 19.5)),
    3: ((1, 0, 1, 0), (1.24, 0.39, 2.11, 1.00, 19.1)),
    4: ((1, 1, 0, 0), (1.63, 0.23, 4.16, 1.00, 26.5)),
    5: ((1, 1, 0, 1), (0.78, 0.26, 3.61, 1.00, 28.5)),
    6: ((1, 1, 1, 0), (1.10, 0.21, 3.53, 1.00, 30.8)),
    7: ((1, 1, 1, 1), (0.52, 0.27, 3.78, 1.00, 31.1)),
}
T4_FACTORS = ["VolCo", "Prior Guidance", "Stability Loss", "Initialization"]
TEXT_PAIRS = {"VolCo (1->2)": [(1, 2)], "Prior guidance (2->4; 3->5)": [(2, 4), (3, 5)],
              "Initialization (4->5; 6->7)": [(4, 5), (6, 7)], "Stability loss (4->6; 5->7)": [(4, 6), (5, 7)]}

# 표 5: 추론 s, 최적화 반복, 최적화 s, 합 s, SD, PD
T5 = {
    "GrabNet": (0.14, None, None, 0.14, 1.02, 0.40, "VAE"),
    "GraspTTA": (0.17, 1000, 6.83, 7.00, 3.35, 0.64, "VAE"),
    "ContactGen": (0.34, 1200, 43.6, 44.0, 2.32, 0.52, "VAE"),
    "FastGrasp": (8.60, None, None, 8.60, 2.55, 0.53, "Diffusion"),
    "FAGrasp": (0.415, 1200, 39.1, 39.5, 0.61, 0.73, "VAE"),
    "Point-Contact Diff": (2.90, 1000, 4.69, 7.59, 1.72, 0.42, "Diffusion"),
    "VolCoDiff-S": (5.48, 1000, 4.89, 10.4, 0.67, 0.32, "Diffusion"),
    "VolCoDiff": (5.28, 1000, 5.39, 10.7, 0.52, 0.27, "Diffusion"),
}


def rel(base, new, lower):
    return 100.0 * ((base - new) / base if lower else (new - base) / base)


def welch(m1, s1, n1, m2, s2, n2):
    se = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    t = (m1 - m2) / se
    df = se ** 4 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1))
    p = 2 * stats.t.sf(abs(t), df)
    d = (m1 - m2) / math.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return {"t": t, "df": df, "p": p, "cohen_d": d}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def metric(row, name):
    i = COLS.index(name)
    return row[2 * i], row[2 * i + 1]


def main():
    out = {"source": "arXiv:2610.10197 v1, paper/paper.txt", "assumptions": {
        "n_per_method": "물체 수 x 20 (GRAB 6 x 20 = 120, HO3D 10 x 20 = 200). 20은 코드 기본값(test.n_samples)이며 논문에 없음. 기준선도 같은 수로 가정",
        "pm": "표 2·3의 ±는 표본 표준편차(논문 체크리스트 7번 '1-sigma', 코드 on_test_epoch_end의 np.std over 모든 표본)",
        "lognormal": "V6의 중앙값은 분포를 로그정규로 가정한 예시 계산",
        "coverage": "V11의 물체 표면적은 대략 치수를 가정한 상자 근사"}}

    # V1
    v1 = {}
    base = T1["ManiDext"]
    for name in ("Sparse (64x4^3)", "Normal (128x8^3)"):
        vals = T1[name]
        comp = [rel(base[0], vals[0], True)] + [rel(base[j], vals[j], False) for j in (1, 2, 3)]
        v1[name] = {"computed_pct": [round(c, 2) for c in comp], "reported_pct": T1_PCT[name],
                    "match_0.05": [abs(round(c, 1) - r) <= 0.05 + 1e-9 for c, r in zip(comp, T1_PCT[name])]}
    v1["sparse_points"] = 64 * 4 ** 3
    v1["normal_points"] = 128 * 8 ** 3
    v1["loc_table1"] = loc(r"Table 1: Quantitative results of hand reconstruction")
    v1["loc_40pct_text"] = loc(r"reduces EPE by 40\.1%")
    out["V1_table1"] = v1

    # V2, V3, V4
    v2, v3, v4 = {}, {}, {}
    for tname, T in (("T2", T2), ("T3", T3)):
        ours = T["Ours"]
        base_rows = {k: v for k, v in T.items() if k != "Ours"}
        d2 = {}
        for mname in ("SD", "PD", "CA"):
            lower = LOWER_BETTER[mname]
            om = metric(ours, mname)[0]
            best_name = (min if lower else max)(base_rows, key=lambda k: metric(base_rows[k], mname)[0])
            bm = metric(base_rows[best_name], mname)[0]
            c = rel(bm, om, lower)
            d2[mname] = {"best_baseline": best_name, "baseline": bm, "ours": om, "computed_pct": round(c, 3),
                         "table_pct": TABLE_PCT[tname][mname], "text_pct": TEXT_PCT[tname][mname]}
        v2[tname] = d2
        d3 = {}
        for mname in COLS:
            lower = LOWER_BETTER[mname]
            ranking = sorted(T, key=lambda k: metric(T[k], mname)[0], reverse=not lower)
            d3[mname] = {"ranking": ranking, "ours_rank": ranking.index("Ours") + 1, "n_methods": len(T)}
        for j, mname in ((9, "Entropy"), (10, "Cluster Size")):
            ranking = sorted(T, key=lambda k: T[k][j], reverse=True)
            d3[mname] = {"ranking": ranking, "ours_rank": ranking.index("Ours") + 1, "values": {k: T[k][j] for k in T}}
        v3[tname] = d3
        pd_o = metric(ours, "PD")[0]
        v4[tname] = {k: round(metric(v, "PD")[0] / pd_o, 3) for k, v in base_rows.items()}
    v2["loc_text_grab"] = loc(r"exceeding the previous state-of-the-art by 14\.8%")
    v2["loc_text_ho3d"] = loc(r"12\.3% \(SD\), 28\.5% \(PD\)")
    v2["note"] = "표 3 SD: (1.21-1.06)/1.21 = 12.40%, 표와 본문은 12.3%. 표 3 PD: 28.57%, 표 28.6% 대 본문 28.5%"
    out["V2_pct"] = v2
    out["V3_rank"] = v3
    out["V4_pd_ratio_baseline_over_ours"] = v4

    # V5, V6
    v5, v6 = {}, {}
    fam = []
    for tname, T in (("T2", T2), ("T3", T3)):
        n = N_OBJ[tname] * N_SAMPLES_PER_OBJ
        ours = T["Ours"]
        res = {}
        for mname in ("SD", "PD", "CA", "IV"):
            best = v2[tname][mname]["best_baseline"] if mname != "IV" else min(
                (k for k in T if k != "Ours"), key=lambda k: metric(T[k], "IV")[0])
            m1, s1 = metric(ours, mname)
            m2, s2 = metric(T[best], mname)
            w = welch(m1, s1, n, m2, s2, n)
            # 같은 표준편차에서 p < 0.05가 되는 표본 수 (방법당)
            n_need = math.ceil((1.959964 * math.sqrt(s1 ** 2 + s2 ** 2) / abs(m1 - m2)) ** 2)
            res[mname] = {"vs": best, "n_assumed": n, **{k: round(v, 5) for k, v in w.items()},
                          "n_needed_per_method_p05": n_need}
            if mname != "IV":
                fam.append((tname, mname, w["p"]))
        v5[tname] = res
        skew = {}
        for k, row in T.items():
            for mname in COLS:
                m, s = metric(row, mname)
                if m - s < 0:
                    sig2 = math.log(1 + (s / m) ** 2)
                    skew.setdefault(k, {})[mname] = {"mean_minus_sd": round(m - s, 3),
                                                      "lognormal_median": round(m / math.sqrt(1 + (s / m) ** 2), 3),
                                                      "lognormal_sigma": round(math.sqrt(sig2), 3)}
        v6[tname] = skew
    adj = holm([p for _, _, p in fam])
    v5["holm_family_6"] = [{"table": t, "metric": m, "p": round(p, 5), "holm": round(a, 5)} for (t, m, p), a in zip(fam, adj)]
    v5["loc_pm"] = loc(r"along with 1-sigma")
    out["V5_welch"] = v5
    out["V6_skew"] = v6

    # V7
    v7 = {}
    for tname, T in (("T2", T2), ("T3", T3)):
        r = {k: round(metric(v, "IV")[0] / metric(v, "CA")[0], 4) for k, v in T.items()}
        v7[tname] = {"iv_over_ca_cm": r, "ranking_low_first": sorted(r, key=r.get)}
    v7["note"] = "평균의 비. 코드의 IV/CA는 표본별 비의 평균이라 값이 다를 수 있음"
    out["V7_iv_over_ca"] = v7

    # V8
    names = ["SD", "PD", "IV", "CR", "CA"]
    single = []
    for a in T4:
        for b in T4:
            fa, fb = T4[a][0], T4[b][0]
            diff = [i for i in range(4) if fa[i] != fb[i]]
            if len(diff) == 1 and fa[diff[0]] == 0:
                single.append({"from": a, "to": b, "factor": T4_FACTORS[diff[0]],
                               "delta": {n_: round(T4[b][1][j] - T4[a][1][j], 3) for j, n_ in enumerate(names)}})
    text_check = {}
    for label, pairs in TEXT_PAIRS.items():
        lst = []
        for a, b in pairs:
            fa, fb = T4[a][0], T4[b][0]
            diff = [T4_FACTORS[i] for i in range(4) if fa[i] != fb[i]]
            lst.append({"pair": f"{a}->{b}", "factors_changed": diff, "single_factor": len(diff) == 1})
        text_check[label] = lst
    best_pd = min(T4, key=lambda r: T4[r][1][1])
    out["V8_ablation"] = {"single_factor_pairs": single, "text_pairs": text_check,
                          "lowest_pd_row": best_pd, "lowest_pd": T4[best_pd][1][1],
                          "loc_text": loc(r"Adding prior guidance \(2 → 4; 3 →")}

    # V9
    v9 = {}
    for k, (inf, it, opt, tot, sd, pd_, fw) in T5.items():
        s = inf + (opt or 0)
        v9[k] = {"sum": round(s, 3), "reported_total": tot, "match_0.05": abs(round(s, 1) - tot) <= 0.051}
    diff_inf = sorted((k for k in T5 if T5[k][6] == "Diffusion"), key=lambda k: T5[k][0])
    opt_rank = sorted((k for k in T5 if T5[k][2] is not None), key=lambda k: T5[k][2])
    v9["diffusion_inference_rank"] = diff_inf
    v9["optimization_time_rank"] = opt_rank
    v9["volcodiff_opt_rank_all"] = opt_rank.index("VolCoDiff") + 1
    v9["volcodiff_opt_rank_excl_S"] = [k for k in opt_rank if k != "VolCoDiff-S"].index("VolCoDiff") + 1
    v9["batch_1_to_10"] = {"VolCoDiff": [5.28, 5.47, round(5.47 / 5.28, 3)],
                           "Point-Contact Diff": [2.90, 19.57, round(19.57 / 2.90, 3)]}
    v9["params_M"] = [74.04, 24.41]
    v9["tflops"] = [2.01, 13.2]
    v9["loc_text"] = loc(r"second-fastest inference time")
    out["V9_table5"] = v9

    # V10
    v10 = {
        "t4_row7_eq_t2_ours": list(T4[7][1]) == [T2["Ours"][0], T2["Ours"][2], T2["Ours"][4], T2["Ours"][8], T2["Ours"][6]],
        "t4_row1_eq_t5_point_contact": [T4[1][1][0], T4[1][1][1]] == [T5["Point-Contact Diff"][4], T5["Point-Contact Diff"][5]],
        "t5_eq_t2_baselines": {k: [T5[k][4], T5[k][5]] == [T2[k][0], T2[k][2]] for k in ("GrabNet", "ContactGen", "FastGrasp", "FAGrasp")},
        "t5_volcodiff_eq_t2_ours": [T5["VolCoDiff"][4], T5["VolCoDiff"][5]] == [T2["Ours"][0], T2["Ours"][2]],
        "grasptta_grab_only_in_t5": [T5["GraspTTA"][4], T5["GraspTTA"][5]],
    }
    out["V10_cross_table"] = v10

    # V11
    s = 1.0  # cm, 반 변
    geo = {}
    for N, k in ((128, 8), (64, 4)):
        gap = 2 * s / (k - 1)
        geo[f"{N}x{k}^3"] = {"grid_gap_mm": round(10 * gap, 3), "d0_mm": round(10 * s / (k - 1), 3),
                             "points_total": N * k ** 3, "points_per_volume": k ** 3,
                             "contact_at_1gap": round((1 / 2) ** 2, 3),
                             "contact_at_3mm": round(min(1.0, (10 * s / (k - 1) / 3.0) ** 2), 3)}
    sq = (2 * s) ** 2
    hexa = 3 * math.sqrt(3) / 2 * (math.sqrt(2) * s) ** 2
    boxes = {"crackerbox_like_16x21x7cm": (16, 21, 7), "sugarbox_like_9x17.5x4.5cm": (9, 17.5, 4.5),
             "mustard_like_9.5x6x19cm": (9.5, 6, 19), "mug_like_8x8x8cm": (8, 8, 8)}
    areas = {k: 2 * (a * b + a * c + b * c) for k, (a, b, c) in boxes.items()}
    geo["cover"] = {"volume_cm3": (2 * s) ** 3, "max_planar_area_per_cube_cm2": [sq, round(hexa, 3)],
                    "max_cover_128_cm2": [128 * sq, round(128 * hexa, 1)],
                    "max_cover_64_cm2": [64 * sq, round(64 * hexa, 1)],
                    "box_surface_cm2": {k: round(v, 1) for k, v in areas.items()},
                    "loc_claim": loc(r"N = 128 volumes roughly cover all objects")}
    out["V11_geometry"] = geo

    # V12
    v12 = {"frames_train": 323622, "volumes_total": 323622 * 1024, "reported_M": 331.4,
           "match": abs(323622 * 1024 / 1e6 - 331.4) < 0.05}
    train_frames = 323622 / 5
    v12["train_near_points_per_frame"] = round(7320315 / (train_frames * 0.4), 1)
    v12["train_near_points_per_frame_if_far10pct"] = round(7320315 / 1.1 / (train_frames * 0.4), 1)
    v12["val_frames_x4"] = 7757 * 4
    v12["test_frames_x64"] = 1012 * 64
    v12["val_near_per_frame"] = round(165651 / (7757 * 4 / 10 * 0.2), 1)
    v12["test_near_per_frame"] = round(273315 / (1012 * 64 / 10 * 0.2), 1)
    v12["note"] = ("프레임당 근방 부피 수는 시험 프레임 수를 64배 하향 표집 전 수로 되돌린 가정 계산. "
                   "코드 grab_local_grid.yaml의 far_point_rate 0.1(손 없는 부피 10% 추가)은 논문에 없음")
    v12["loc"] = loc(r"331\.4M local volumes")
    out["V12_data"] = v12

    # V13
    out["V13_misc"] = {"cr_wilson_n120": [round(x, 4) for x in wilson(120, 120)],
                       "cr_wilson_n200": [round(x, 4) for x in wilson(200, 200)],
                       "entropy_max_ln20": round(math.log(20), 4),
                       "entropy_range_reported": [2.65, 2.87],
                       "entropy_range_over_max": [round(2.65 / math.log(20), 3), round(2.87 / math.log(20), 3)]}

    (ROOT / "analysis" / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("V1_table1", "V2_pct", "V4_pd_ratio_baseline_over_ours")}, ensure_ascii=False, indent=1)[:3000])
    print(json.dumps(out["V5_welch"], ensure_ascii=False, indent=1)[:3500])
    print(json.dumps({k: out[k] for k in ("V6_skew", "V7_iv_over_ca", "V9_table5", "V10_cross_table", "V11_geometry", "V12_data", "V13_misc")}, ensure_ascii=False, indent=1)[:6000])
    print(json.dumps(out["V8_ablation"]["text_pairs"], ensure_ascii=False))
    print(json.dumps(out["V3_rank"], ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
