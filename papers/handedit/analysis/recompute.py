"""HandEdit (arXiv:2608.12122v1) 표와 본문 수치 재계산.

입력은 논문 표 3–6, 표 2, 그림 S1, 표 S5, 표 S16, 표 S22, 부록 F 본문 수치를 옮겨 적은 값이다.
출력: analysis/recompute_results.json
"""
from __future__ import annotations

import itertools
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))

MODELS = ["GPT-Image-2", "Nano-Banana-2", "GPT-Image-1.5", "Seedream-4.5", "Flux-2-Pro", "Hunyuan-Image-3.0",
          "Nano-Banana", "Qwen-Image-Edit-2511", "Flux-Kontext-Max", "Omnigen2", "FireRed-Image-Edit-1.1"]

# 표 3 (Hand-only 일반 유사도): PSNR Full/BG/ROI, SSIM Full/BG/ROI, LPIPS Full/BG/ROI, FID Full/ROI
T3 = {
    "GPT-Image-2": [19.85, 22.82, 12.00, 0.781, 0.828, 0.584, 0.224, 0.150, 0.482, 58.83, 99.71],
    "Nano-Banana-2": [18.92, 21.92, 11.12, 0.814, 0.865, 0.594, 0.228, 0.152, 0.501, 74.77, 103.83],
    "GPT-Image-1.5": [15.68, 16.26, 12.13, 0.678, 0.722, 0.542, 0.466, 0.393, 0.611, 89.60, 123.14],
    "Seedream-4.5": [18.31, 20.98, 11.67, 0.792, 0.839, 0.595, 0.296, 0.222, 0.537, 79.15, 117.90],
    "Flux-2-Pro": [13.13, 13.37, 11.41, 0.606, 0.655, 0.480, 0.590, 0.519, 0.683, 99.90, 108.36],
    "Hunyuan-Image-3.0": [13.37, 13.90, 10.81, 0.631, 0.678, 0.513, 0.565, 0.490, 0.667, 102.19, 113.40],
    "Nano-Banana": [13.17, 13.38, 11.79, 0.627, 0.670, 0.527, 0.624, 0.548, 0.713, 99.57, 117.97],
    "Qwen-Image-Edit-2511": [12.14, 12.25, 11.43, 0.593, 0.638, 0.468, 0.659, 0.588, 0.737, 129.99, 142.18],
    "Flux-Kontext-Max": [12.08, 12.23, 11.28, 0.594, 0.639, 0.488, 0.639, 0.565, 0.720, 127.89, 136.10],
    "Omnigen2": [12.60, 12.75, 11.70, 0.622, 0.665, 0.512, 0.632, 0.555, 0.752, 98.90, 127.39],
    "FireRed-Image-Edit-1.1": [12.43, 12.54, 11.84, 0.605, 0.647, 0.505, 0.650, 0.576, 0.728, 149.12, 144.16],
}
# 표 5 (Hand-Arm 일반 유사도)
T5 = {
    "GPT-Image-2": [15.07, 18.70, 9.59, 0.748, 0.843, 0.592, 0.301, 0.164, 0.514, 108.90, 146.07],
    "GPT-Image-1.5": [13.87, 15.40, 10.09, 0.679, 0.771, 0.567, 0.478, 0.342, 0.592, 127.99, 152.34],
    "Nano-Banana-2": [14.95, 19.73, 9.22, 0.764, 0.861, 0.598, 0.292, 0.148, 0.515, 124.71, 158.15],
    "Flux-2-Pro": [14.60, 17.65, 9.47, 0.752, 0.848, 0.586, 0.341, 0.199, 0.555, 128.23, 157.08],
    "Hunyuan-Image-3.0": [12.41, 13.37, 9.73, 0.632, 0.726, 0.529, 0.564, 0.421, 0.669, 136.74, 161.39],
    "Qwen-Image-Edit-2511": [12.81, 14.67, 8.71, 0.673, 0.771, 0.541, 0.460, 0.319, 0.599, 147.08, 165.79],
    "Seedream-4.5": [13.04, 14.46, 9.51, 0.668, 0.759, 0.561, 0.508, 0.365, 0.624, 146.33, 167.19],
    "Nano-Banana": [11.23, 11.79, 9.35, 0.598, 0.689, 0.521, 0.634, 0.491, 0.700, 166.07, 164.08],
    "FireRed-Image-Edit-1.1": [11.82, 12.78, 9.06, 0.644, 0.732, 0.559, 0.595, 0.440, 0.703, 158.60, 190.08],
    "Omnigen2": [11.97, 12.63, 9.80, 0.630, 0.716, 0.539, 0.635, 0.484, 0.741, 142.16, 178.56],
    "Flux-Kontext-Max": [11.25, 11.74, 9.71, 0.594, 0.681, 0.528, 0.673, 0.530, 0.727, 189.22, 199.52],
}
G_COLS = ["PSNR_Full", "PSNR_BG", "PSNR_ROI", "SSIM_Full", "SSIM_BG", "SSIM_ROI",
          "LPIPS_Full", "LPIPS_BG", "LPIPS_ROI", "FID_Full", "FID_ROI"]
# 표 4 (Hand-only 몸체 인지 지표와 VLM 판정): Removal, Struct, ID, Interaction, SC, PQ, VLM
T4 = {
    "GPT-Image-2": [0.953, 0.780, 0.852, 0.703, 0.785, 0.590, 0.663],
    "Nano-Banana-2": [0.925, 0.746, 0.792, 0.617, 0.762, 0.669, 0.692],
    "GPT-Image-1.5": [0.955, 0.730, 0.915, 0.435, 0.862, 0.698, 0.765],
    "Seedream-4.5": [0.931, 0.723, 0.758, 0.608, 0.568, 0.662, 0.570],
    "Flux-2-Pro": [0.939, 0.723, 0.759, 0.375, 0.729, 0.654, 0.672],
    "Hunyuan-Image-3.0": [0.933, 0.716, 0.851, 0.389, 0.762, 0.602, 0.662],
    "Nano-Banana": [0.923, 0.693, 0.753, 0.329, 0.463, 0.521, 0.432],
    "Qwen-Image-Edit-2511": [0.954, 0.670, 0.619, 0.306, 0.435, 0.694, 0.472],
    "Flux-Kontext-Max": [0.952, 0.660, 0.746, 0.274, 0.357, 0.598, 0.363],
    "Omnigen2": [0.904, 0.678, 0.529, 0.266, 0.538, 0.512, 0.471],
    "FireRed-Image-Edit-1.1": [0.952, 0.630, 0.890, 0.293, 0.228, 0.754, 0.292],
    "Pseudo-GT": [0.964, 1.000, 0.964, 0.821, 0.776, 0.492, 0.623],
}
# 표 6 (Hand-Arm)
T6 = {
    "GPT-Image-2": [0.983, 0.778, 0.563, 0.595, 0.888, 0.716, 0.786],
    "GPT-Image-1.5": [0.985, 0.744, 0.606, 0.421, 0.909, 0.814, 0.856],
    "Nano-Banana-2": [0.968, 0.726, 0.503, 0.634, 0.691, 0.756, 0.673],
    "Flux-2-Pro": [0.960, 0.743, 0.516, 0.541, 0.726, 0.741, 0.704],
    "Hunyuan-Image-3.0": [0.977, 0.744, 0.519, 0.336, 0.863, 0.778, 0.812],
    "Qwen-Image-Edit-2511": [0.982, 0.743, 0.468, 0.489, 0.705, 0.798, 0.705],
    "Seedream-4.5": [0.965, 0.702, 0.502, 0.424, 0.484, 0.734, 0.530],
    "Nano-Banana": [0.978, 0.706, 0.471, 0.275, 0.856, 0.786, 0.808],
    "FireRed-Image-Edit-1.1": [0.983, 0.707, 0.510, 0.270, 0.349, 0.635, 0.400],
    "Omnigen2": [0.912, 0.707, 0.417, 0.236, 0.467, 0.463, 0.380],
    "Flux-Kontext-Max": [0.983, 0.679, 0.470, 0.246, 0.388, 0.531, 0.351],
    "Pseudo-GT": [0.963, 1.000, 0.962, 0.788, 0.782, 0.482, 0.644],
}
E_COLS = ["Removal", "Struct", "ID", "Interaction", "SC", "PQ", "VLM"]
LOWER_BETTER = {"LPIPS_Full", "LPIPS_BG", "LPIPS_ROI", "FID_Full", "FID_ROI"}


def table(track: str) -> dict[str, dict[str, float]]:
    g, e = (T3, T4) if track == "hand_only" else (T5, T6)
    out = {}
    for m in MODELS:
        row = dict(zip(G_COLS, g[m]))
        row.update(dict(zip(E_COLS, e[m])))
        out[m] = row
    return out


def vlm_bound(track: str) -> list[dict]:
    """표의 VLM 평균은 같은 이미지 집합에서 sqrt(SC*PQ)의 평균이므로 sqrt(평균 SC * 평균 PQ) 이하여야 한다(코시–슈바르츠)."""
    e = T4 if track == "hand_only" else T6
    rows = []
    for m, v in e.items():
        sc, pq, vlm = v[4], v[5], v[6]
        bound = math.sqrt(sc * pq)
        # 반올림 여유: 표 값이 소수 셋째 자리 반올림이라 각 값이 최대 0.0005 다를 수 있다
        bound_hi = math.sqrt((sc + 0.0005) * (pq + 0.0005))
        rows.append({"model": m, "SC": sc, "PQ": pq, "VLM": vlm, "sqrt_SC_PQ": round(bound, 4),
                     "ratio": round(vlm / bound, 4), "violates_even_with_rounding": bool(vlm - 0.0005 > bound_hi)})
    return rows


def best_two(track: str) -> dict:
    t = table(track)
    out = {}
    for c in G_COLS + E_COLS:
        vals = sorted(((t[m][c], m) for m in MODELS), reverse=(c not in LOWER_BETTER))
        out[c] = {"best": vals[0][1], "best_val": vals[0][0], "second": vals[1][1], "second_val": vals[1][0]}
    return out


def text_claims() -> list[dict]:
    """4.2절 본문 주장을 두 트랙 표와 대조."""
    res = []
    for track in ["hand_only", "hand_arm"]:
        b = best_two(track)
        res += [
            {"track": track, "claim": "GPT-Image-2 best LPIPS(ROI)", "holds": b["LPIPS_ROI"]["best"] == "GPT-Image-2", "actual": b["LPIPS_ROI"]},
            {"track": track, "claim": "GPT-Image-2 best FID(ROI)", "holds": b["FID_ROI"]["best"] == "GPT-Image-2", "actual": b["FID_ROI"]},
            {"track": track, "claim": "GPT-Image-2 highest structural fidelity", "holds": b["Struct"]["best"] == "GPT-Image-2", "actual": b["Struct"]},
            {"track": track, "claim": "GPT-Image-2 highest interaction", "holds": b["Interaction"]["best"] == "GPT-Image-2", "actual": b["Interaction"]},
            {"track": track, "claim": "GPT-Image-1.5 highest VLM", "holds": b["VLM"]["best"] == "GPT-Image-1.5", "actual": b["VLM"]},
            {"track": track, "claim": "FireRed highest PQ", "holds": b["PQ"]["best"] == "FireRed-Image-Edit-1.1", "actual": b["PQ"]},
        ]
    return res


def rank_corr(track: str) -> dict:
    t = table(track)
    cols = G_COLS + E_COLS
    # 높을수록 좋게 부호를 맞춘다
    X = {c: np.array([(-1 if c in LOWER_BETTER else 1) * t[m][c] for m in MODELS]) for c in cols}
    rho = {a: {b: round(float(stats.spearmanr(X[a], X[b]).statistic), 3) for b in cols} for a in cols}
    tau = {a: {b: round(float(stats.kendalltau(X[a], X[b]).statistic), 3) for b in cols} for a in cols}
    return {"spearman": rho, "kendall": tau, "cols": cols}


def cross_track() -> dict:
    a, b = table("hand_only"), table("hand_arm")
    out = {}
    for c in G_COLS + E_COLS:
        x = [a[m][c] for m in MODELS]
        y = [b[m][c] for m in MODELS]
        out[c] = round(float(stats.spearmanr(x, y).statistic), 3)
    return out


def pairwise_agreement(track: str, metric_a: str, metric_b: str) -> dict:
    """모델 쌍 55개에서 두 지표가 같은 쪽을 고르는 비율과, 2명(지표 둘)의 Scott pi(=Fleiss kappa)."""
    t = table(track)
    agree, n = 0, 0
    for m1, m2 in itertools.combinations(MODELS, 2):
        da = t[m1][metric_a] - t[m2][metric_a]
        db = t[m1][metric_b] - t[m2][metric_b]
        if metric_a in LOWER_BETTER:
            da = -da
        if metric_b in LOWER_BETTER:
            db = -db
        if da == 0 or db == 0:
            continue
        n += 1
        agree += int((da > 0) == (db > 0))
    po = agree / n
    # 쌍의 순서를 무작위로 두면 '앞쪽 선택' 비율이 0.5라 기대 일치 0.5 → kappa = 2 po - 1
    return {"pairs": n, "agree": agree, "po": round(po, 3), "kappa_balanced": round(2 * po - 1, 3)}


def bhatia_davis_tests(track: str, n_img: int = 1000) -> list[dict]:
    """[0,1] 값의 분산은 mu(1-mu) 이하(Bhatia–Davis). 이미지 n_img개, 두 모델 독립 표본이라는 가정에서
    가장 나쁜 분산으로도 1·2위 차이가 z>1.96인지 본다(시행 수 n=1000 가정, 논문 4.1절 '1K images')."""
    t = table(track)
    out = []
    for c in E_COLS:
        vals = sorted(((t[m][c], m) for m in MODELS), reverse=True)
        (v1, m1), (v2, m2) = vals[0], vals[1]
        se = math.sqrt((v1 * (1 - v1) + v2 * (1 - v2)) / n_img)
        z = (v1 - v2) / se
        # 두 값을 가르는 데 필요한 최소 n (같은 최악 분산)
        need = math.ceil((1.96 / (v1 - v2)) ** 2 * (v1 * (1 - v1) + v2 * (1 - v2))) if v1 > v2 else None
        out.append({"metric": c, "first": m1, "v1": v1, "second": m2, "v2": v2, "diff": round(v1 - v2, 3),
                    "worst_case_se": round(se, 4), "z_worst": round(z, 2), "n_needed_worst": need})
    return out


def dataset_arith() -> dict:
    frames = {"EgoDex": 90e6, "ARCTIC": 2.1e6, "OakInk2": 4.01e6, "HOI4D": 2.4e6, "HO-Cap": 0.656e6}
    clips = {"EgoDex": 338e3, "ARCTIC": 339, "OakInk2": 627, "HOI4D": 4e3, "HO-Cap": 64}
    tot = sum(frames.values())
    share = {k: round(100 * v / tot, 2) for k, v in frames.items()}
    fig_s1 = {"EgoDex": 90.7, "OakInk2": 4.0, "HOI4D": 2.4, "ARCTIC": 2.1, "HO-Cap": 0.7}
    return {
        "total_source_frames_M": round(tot / 1e6, 3),
        "share_pct": share, "fig_S1_pct": fig_s1,
        "fig_S1_sum": round(sum(fig_s1.values()), 1),
        "total_clips": int(sum(clips.values())),
        "edits_per_source_frame_if_200M": round(200e6 / tot, 3),
        "edits_if_all_frames_x26": round(tot * 26 / 1e9, 3),
        "frames_per_clip": {k: round(frames[k] / clips[k]) for k in frames},
        "note": "표 2의 'HandEdit 200M Frames'는 원천 프레임 합 99.2M과 다르다. 200M이 편집 사례 수라면 원천 프레임 하나당 평균 2.02개.",
    }


def arctic_failures() -> dict:
    counts = {"retarget": 3173, "segmentation": 927, "inpainting": 586, "render": 314}
    n = sum(counts.values())
    out = {"sum": n}
    for k, c in counts.items():
        p = c / n
        lo, hi = wilson(c, n)
        out[k] = {"pct": round(100 * p, 2), "wilson95": [round(100 * lo, 2), round(100 * hi, 2)]}
    nonkept = 734864
    cand = nonkept / 0.33
    out["nonkept"] = nonkept
    out["implied_candidates_if_33pct"] = round(cand)
    out["implied_kept"] = round(cand - nonkept)
    out["arctic_all_view_frames"] = 2.1e6
    out["arctic_ego_frames_if_1_of_9_views"] = round(2.1e6 / 9)
    out["candidates_per_ego_frame"] = round(cand / (2.1e6 / 9), 2)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def human_eval() -> dict:
    outputs, raters, axes = 2860, 5, 3
    pairs = 2 * math.comb(11, 2)
    kap = {"Target": 0.586, "Scene+Int": 0.572, "Realism": 0.554}
    out = {"outputs": outputs, "per_editor_track": outputs / 22, "annotations": outputs * raters,
           "ratings": outputs * raters * axes, "pooled_pairs": pairs}
    for k, v in kap.items():
        po = (v + 1) / 2  # 기대 일치 0.5 가정(쌍 순서가 균형)
        se = math.sqrt(po * (1 - po) / pairs) / 0.5  # 쌍 독립 가정의 근사
        out[k] = {"kappa": v, "implied_agreement_if_pe_0.5": round(po, 3),
                  "approx_95ci_pairs_independent": [round(v - 1.96 * se, 3), round(v + 1.96 * se, 3)]}
    return out


def pseudo_gt_checks() -> dict:
    out = {}
    for track, e in [("hand_only", T4), ("hand_arm", T6)]:
        pg = dict(zip(E_COLS, e["Pseudo-GT"]))
        # 의사 GT는 자기 자신과 Lab 거리 0 → S_Lab=1 → S_ref = 2*ID - 1
        out[track] = {
            "implied_S_ref": round(2 * pg["ID"] - 1, 3),
            "PQ_rank_among_12": 1 + sum(1 for m in MODELS if e[m][5] < pg["PQ"]),
            "models_with_higher_PQ": sum(1 for m in MODELS if e[m][5] > pg["PQ"]),
            "models_with_higher_VLM": sum(1 for m in MODELS if e[m][6] > pg["VLM"]),
            "models_with_Removal_ge_pseudoGT": sum(1 for m in MODELS if e[m][0] >= pg["Removal"]),
            "removal_range": [min(e[m][0] for m in MODELS), max(e[m][0] for m in MODELS)],
        }
    return out


def costs() -> dict:
    price = {"GPT-Image-2": 211.0, "GPT-Image-1.5": 133.0, "Nano-Banana": 39.0, "Nano-Banana 2": 67.0,
             "FLUX-Kontext-Max": 80.0, "FLUX-2-Pro": 45.0, "Seedream-4.5": 40.0}
    per1k = sum(price.values())
    return {"sum_usd_per_1k_images_all_7_api": per1k,
            "if_2k_images_total": round(per1k * 2, 1),
            "if_13k_per_track_x2": round(per1k * 26, 1)}


def main() -> None:
    res = {
        "vlm_bound": {t: vlm_bound(t) for t in ["hand_only", "hand_arm"]},
        "text_claims": text_claims(),
        "best_two": {t: best_two(t) for t in ["hand_only", "hand_arm"]},
        "rank_corr": {t: rank_corr(t) for t in ["hand_only", "hand_arm"]},
        "cross_track_spearman": cross_track(),
        "pairwise_metric_agreement": {
            t: {f"{a} vs {b}": pairwise_agreement(t, a, b) for a, b in
                [("VLM", "Struct"), ("VLM", "Interaction"), ("VLM", "ID"), ("SC", "ID"), ("PQ", "SC"),
                 ("PSNR_Full", "Struct"), ("LPIPS_ROI", "Struct"), ("Interaction", "LPIPS_BG"),
                 ("Interaction", "PSNR_BG"), ("Removal", "SC")]}
            for t in ["hand_only", "hand_arm"]},
        "bhatia_davis_n1000": {t: bhatia_davis_tests(t) for t in ["hand_only", "hand_arm"]},
        "bhatia_davis_n130": {t: bhatia_davis_tests(t, 130) for t in ["hand_only", "hand_arm"]},
        "dataset_arith": dataset_arith(),
        "arctic_failures": arctic_failures(),
        "human_eval": human_eval(),
        "pseudo_gt": pseudo_gt_checks(),
        "virtual_base_grid": 3 * 3 * 3,
        "api_cost": costs(),
        "url_roster": {"table_S1_hand_only_names": 12, "table_S14_hand_only_rows": 13, "repo_reference_hand_only_png": 13,
                       "missing_in_S1": "Ability"},
    }
    json.dump(res, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
    for t in ["hand_only", "hand_arm"]:
        print(t, [(r["model"], r["ratio"], r["violates_even_with_rounding"]) for r in res["vlm_bound"][t] if r["ratio"] > 0.99])
    print([(c["track"], c["claim"], c["holds"]) for c in res["text_claims"]])
    print("cross-track", res["cross_track_spearman"])
    for t in ["hand_only", "hand_arm"]:
        r = res["rank_corr"][t]["spearman"]
        print(t, {k: r["VLM"][k] for k in ["Struct", "ID", "Interaction", "PSNR_Full", "LPIPS_ROI", "SC", "PQ"]})
        print(t, "Struct", {k: r["Struct"][k] for k in ["PSNR_Full", "SSIM_Full", "LPIPS_ROI", "Interaction", "ID"]})
        print(t, "Interaction", {k: r["Interaction"][k] for k in ["PSNR_BG", "LPIPS_BG", "LPIPS_Full", "SSIM_BG"]})
    print(json.dumps(res["pairwise_metric_agreement"], indent=0)[:1500])
    print(json.dumps(res["bhatia_davis_n1000"], indent=0)[:2500])
    print(res["dataset_arith"], res["arctic_failures"], res["human_eval"], res["pseudo_gt"], res["api_cost"], sep="\n")


if __name__ == "__main__":
    main()
