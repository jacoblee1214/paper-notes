"""논문 표·본문 수치 재계산 (Why Cross-Skeleton Retargeting Is Non-Identifiable, arXiv:2609.37297 v1).

공식 저장소(LiZhYun/NeurIPS2026-Cross-Skeleton-Retargeting, 커밋 63724558)의 results/*.json과
benchmark/sets/*.json을 읽기만 한다(코드 import·실행 없음). 저장소가 repo/에 있어야 한다.
논문 값은 원문 표에서 옮겨 적은 것이다. 결과는 analysis/recompute_results.json.

실행: python3 analysis/recompute.py   (numpy, scipy, 1초 안)
"""
import json
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
RES = REPO / "results"
OUT = ROOT / "analysis" / "recompute_results.json"


def load(rel):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def holm(pvals):
    """Holm 단계 하향 보정. 입력 순서대로 보정 p를 돌려준다."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def reading(p_raw, p_len, r_raw, r_len, alpha=0.05):
    """paper/make_tables.py의 reading()과 같은 규칙(저장소 71–76행)."""
    if p_raw >= alpha and p_len >= alpha:
        return "at floor"
    if abs(r_raw) < 0.10 and abs(r_len) < 0.10:
        return "near floor"
    return "above floor"


# ---------------------------------------------------------------- 논문 표 값 (옮겨 적음)
TABLE9 = {  # method: (n, raw, p_raw, len, p_len, variation, reading)
    "ACE-I": (1891, 0.420, 0.001, 0.248, 0.001, 0.03, "above floor"),
    "MoReFlow-T": (1891, 0.255, 0.001, 0.246, 0.001, 0.20, "above floor"),
    "MoReFlow-I": (1891, 0.257, 0.001, 0.244, 0.001, 0.16, "above floor"),
    "ACE-T": (1891, 0.336, 0.001, 0.180, 0.009, 0.02, "above floor"),
    "Motion2Motion-Direct": (1891, 0.143, 0.001, 0.129, 0.001, 1.52, "above floor"),
    "Motion2Motion-BVH": (1872, 0.032, 0.024, 0.032, 0.016, 0.79, "near floor"),
    "random-same-exact-action": (1864, 0.002, 0.413, 0.018, 0.293, 0.13, "at floor"),
    "AL-Flow": (1683, 0.020, 0.114, 0.017, 0.135, 0.03, "at floor"),
    "random-same-cluster": (1883, -0.023, 0.958, 0.001, 0.475, 0.44, "at floor"),
    "DPG-SB-v3": (1891, 0.016, 0.158, -0.008, 0.700, 0.22, "at floor"),
    "ANCHOR": (1891, 0.006, 0.387, -0.010, 0.683, 0.00, "at floor"),
    "AL-Flow-Src": (1413, -0.012, 0.744, -0.026, 0.928, 0.07, "at floor"),
    "AL-Flow-Src-G": (1891, -0.024, 0.931, -0.029, 0.966, 0.03, "at floor"),
    "AnyTop": (1891, -0.048, 0.915, -0.061, 0.954, 1.50, "at floor"),
}
TABLE10 = {  # method: (n, raw, p_raw, len, p_len)
    "MoReFlow-T": (49, 0.203, 0.011, 0.220, 0.005), "ACE-T": (49, 0.385, 0.001, 0.205, 0.013),
    "ACE-I": (49, 0.484, 0.001, 0.178, 0.022), "MoReFlow-I": (49, 0.137, 0.061, 0.160, 0.038),
    "Motion2Motion-Direct": (49, 0.053, 0.290, 0.091, 0.146), "ANCHOR": (49, 0.014, 0.380, 0.035, 0.226),
    "random-same-exact-action": (48, 0.096, 0.049, 0.032, 0.338),
    "random-same-cluster": (48, 0.073, 0.170, 0.008, 0.464), "AL-Flow-Src": (38, 0.070, 0.258, -0.009, 0.534),
    "DPG-SB-v3": (49, -0.058, 0.756, -0.031, 0.644), "AL-Flow": (45, -0.066, 0.769, -0.044, 0.682),
    "AnyTop": (49, -0.033, 0.639, -0.065, 0.773), "AL-Flow-Src-G": (49, -0.028, 0.629, -0.104, 0.882),
    "Motion2Motion-BVH": (49, -0.085, 0.823, -0.171, 0.982),
}
TABLE13 = {"AnyTop": (0.60, 0.122, 0.060, 0.021, 0.012), "ACE-T": (0.59, 0.124, 0.060, 0.022, 0.013),
           "ACE-I": (0.56, 0.110, 0.054, 0.019, 0.012), "MoReFlow-T": (0.57, 0.123, 0.059, 0.023, 0.013),
           "random-same-exact-action": (0.31, 0.089, 0.046, 0.017, 0.010)}
TABLE18 = {2: (0.020, 0.006, 1.45, 0.08), 4: (0.014, 0.002, 1.29, 0.03), 8: (0.020, 0.006, 1.34, 0.08),
           16: (0.015, 0.002, 1.31, 0.12), 32: (0.017, 0.001, 1.22, 0.05), 50: (0.016, 0.003, 1.26, 0.09)}
TABLE6 = {"ACE-T-seed42": 1.93, "ACE-T-seed43": 1.78, "ACE-T-seed44": 2.04, "ACE-I-seed42": 2.35,
          "ACE-I-seed43": 1.98, "ACE-I-seed44": 1.92, "ACE-no-source-latent-seed42": 1.95,
          "ACE-no-adversarial-loss-seed42": 1.08, "ACE-no-adversarial-loss-seed43": 1.12,
          "ACE-no-adversarial-loss-seed44": 1.10, "MoReFlow-T": 11.33, "MoReFlow-I": 11.32,
          "AL-Flow": 31.40, "AL-Flow-Src": 13.18, "AL-Flow-Src-G": 8.46}
TABLE29 = {  # robot: [(setting, scoring, true_sif, random_sif, unpaired_Q, averaging_Q, truepair_sif, truepair_Q)]
    "G1": [("3", "raw", .988, .066, .059, .286, .987, 1.00), ("3", "len", .987, .066, .059, .286, .987, 1.00),
           ("d", "raw", .966, -.061, .012, .035, .965, .99), ("d", "len", .966, -.058, .012, .035, .965, .99)],
    "T1": [("3", "raw", .799, .024, .055, .347, .845, .99), ("3", "len", .788, .026, .057, .346, .842, .99),
           ("d", "raw", .790, -.062, .036, .067, .772, .99), ("d", "len", .790, -.059, .036, .067, .772, .99)],
    "N1": [("3", "raw", .883, .098, .027, .278, .882, 1.00), ("3", "len", .883, .099, .026, .280, .881, 1.01),
           ("d", "raw", .899, -.047, .019, .044, .895, 1.00), ("d", "len", .898, -.044, .019, .044, .894, 1.00)],
    "Toddy": [("3", "raw", .768, .182, .017, .267, .866, 1.00), ("3", "len", .877, .185, .017, .267, .872, 1.00),
              ("d", "raw", .861, -.050, .190, .049, .862, .99), ("d", "len", .860, -.047, .191, .049, .861, .99)],
    "PM01": [("3", "raw", .887, .099, .316, .294, .885, 1.00), ("3", "len", .885, .099, .317, .295, .883, 1.00),
             ("d", "raw", .906, -.051, .027, .051, .907, .99), ("d", "len", .907, -.048, .027, .051, .908, .99)],
    "Talos": [("3", "raw", .895, .027, .405, .260, .892, 1.00), ("3", "len", .896, .026, .405, .261, .892, 1.00),
              ("d", "raw", .878, -.043, .134, .051, .878, .99), ("d", "len", .878, -.041, .134, .051, .878, .99)],
}


def v1_dataset():
    """V1: 평가 집합 구성(triple 수, 원본 클립 수 분포, 동작 비율, 원본 골격 블록)."""
    out = {}
    for name in ("1891", "49", "37"):
        spec = load(f"benchmark/sets/truebones_{name}.json")
        groups = defaultdict(set)
        for q in spec["queries"]:
            groups[(q["skel_a"], q["skel_b"], q["src_action"])].add(q["src_fname"])
        sizes = Counter(min(len(v), 6) for v in groups.values())
        acts = Counter(k[2] for k in groups)
        blocks = Counter(k[0] for k in groups)
        out[name] = {
            "n_triples": len(groups), "n_queries": len(spec["queries"]),
            "clips_per_triple": {str(k): v for k, v in sorted(sizes.items())},
            "n_source_skeletons_blocks": len(blocks),
            "largest_blocks_triples": sorted(blocks.values(), reverse=True)[:10],
            "share_of_triples_in_10_largest_blocks": sum(sorted(blocks.values(), reverse=True)[:10]) / len(groups),
            "n_unique_source_clips": len({q["src_fname"] for q in spec["queries"]}),
            "n_source_groups": len({(k[0], k[2]) for k in groups}),
            "actions": dict(acts.most_common()),
            "attack_plus_idle_share": (acts.get("attack", 0) + acts.get("idle", 0)) / len(groups),
        }
    st = load("results/truebones/dataset_statistics.json")
    out["fill_rate"] = st["occupied_cells"] / st["skeleton_action_cells"]
    return out


def exact_null_r2(m, rng, n_draw=400):
    """m개 클립 triple에서, 출력을 원본 사이에 무작위로 다시 배정할 때 SIF 제곱의 평균(널 분산).

    m = 3이면 거리 값과 상관없이 정확히 1/2이다(세 거리의 순열 6개가 2차원 평면의 120도 회전·반사).
    m = 4, 5는 거리 값에 조금 달라서 무작위 거리로 평균을 낸다.
    """
    vals = []
    iu = np.triu_indices(m, 1)
    perms = [list(p) for p in permutations(range(m))]
    for _ in range(n_draw):
        a = rng.random((m, m)); a = a + a.T
        b = rng.random((m, m)); b = b + b.T
        s = a[iu]
        rs = [np.corrcoef(s, b[np.ix_(p, p)][iu])[0, 1] for p in perms]
        vals.append(np.mean(np.square(rs)))
        if m == 3:
            break
    return float(np.mean(vals))


def v2_null_scale(v1):
    """V2: triple 하나의 SIF 널 표준편차와 triple 평균의 널 표준편차를 클립 수 분포만으로 예측."""
    rng = np.random.default_rng(0)
    r2 = {m: exact_null_r2(m, rng) for m in (3, 4, 5)}
    out = {"null_E_r2_per_triple": r2}
    s49 = load("results/truebones/sif_49.json")["scoring"]
    for name in ("49", "37", "1891"):
        sizes = v1[name]["clips_per_triple"]
        n = sum(sizes.values())
        var = sum(r2[int(m)] * c for m, c in sizes.items()) / n
        pred = float(np.sqrt(var / n))
        row = {"n": n, "pred_per_triple_null_sd": float(np.sqrt(var)), "pred_mean_null_sd_independent": pred}
        if name in ("49", "37"):
            key = "truebones_49" if name == "49" else "truebones_37_intersection"
            sds = [r["shuffled_sd_independent_triples"] for r in s49["raw"][key]]
            row["json_shuffled_sd_independent_range"] = [min(sds), max(sds)]
        else:
            rows = load("results/truebones/sif_1891.json")["scoring"]["raw"]
            implied = [r["sif"] / r["z_independent_triples"] for r in rows if abs(r["z_independent_triples"]) > 1]
            row["json_implied_sd_from_z_range"] = [min(implied), max(implied)]
        out[name] = row
    return out


def v3_table9():
    """V3: 표 9 ↔ results/truebones/sif_1891.json, 판독 규칙, Holm 보정."""
    js = load("results/truebones/sif_1891.json")["scoring"]
    raw = {r["method"]: r for r in js["raw"]}
    ln = {r["method"]: r for r in js["length_controlled"]}
    rows, max_diff = {}, 0.0
    for m, (n, r, pr, l, pl, var, rd) in TABLE9.items():
        a, b = raw[m], ln[m]
        d = max(abs(a["sif"] - r), abs(b["sif"] - l), abs(a["variation"] - var))
        max_diff = max(max_diff, d)
        rows[m] = {"json_raw": a["sif"], "json_len": b["sif"], "json_p_raw": a["p_value"], "json_p_len": b["p_value"],
                   "json_p_raw_independent": a["p_value_independent_triples"],
                   "json_ci_raw": a["ci95"], "json_ci_raw_by_target": a["ci95_by_target_skeleton"],
                   "json_variation": a["variation"], "json_variation_mean": a["variation_mean"],
                   "n_match": a["n_triples"] == n,
                   "reading_recomputed": reading(a["p_value"], b["p_value"], a["sif"], b["sif"]),
                   "reading_paper": rd}
    methods = list(TABLE9)
    for mode, src in (("raw", raw), ("len", ln)):
        adj = holm([src[m]["p_value"] for m in methods])
        for m, q in zip(methods, adj):
            rows[m][f"holm_p_{mode}"] = float(q)
    for m in methods:
        rows[m]["reading_holm"] = reading(rows[m]["holm_p_raw"], rows[m]["holm_p_len"],
                                          rows[m]["json_raw"], rows[m]["json_len"])
    count = Counter(r["reading_recomputed"] for r in rows.values())
    count_h = Counter(r["reading_holm"] for r in rows.values())
    neg_by_target = [m for m in methods if raw[m]["ci95_by_target_skeleton"][1] < 0]
    return {"rows": rows, "max_abs_diff_vs_paper": max_diff,
            "reading_counts": dict(count), "reading_counts_holm": dict(count_h),
            "at_or_near_floor": count["at floor"] + count["near floor"],
            "at_or_near_floor_holm": count_h["at floor"] + count_h["near floor"],
            "raw_ci_by_target_skeleton_below_zero": neg_by_target,
            "ace_no_source_latent_raw": raw["ACE-no-source-latent"]["sif"]}


def v4_table10():
    """V4: 표 10 ↔ sif_49.json, 같은 판독 규칙과 Holm, 37 교집합의 무작위 참조."""
    js = load("results/truebones/sif_49.json")["scoring"]
    out = {}
    for key in ("truebones_49", "truebones_37_intersection"):
        raw = {r["method"]: r for r in js["raw"][key]}
        ln = {r["method"]: r for r in js["length_controlled"][key]}
        methods = [m for m in TABLE10]
        ar, al = holm([raw[m]["p_value"] for m in methods]), holm([ln[m]["p_value"] for m in methods])
        rows = {}
        for i, m in enumerate(methods):
            rows[m] = {"raw": raw[m]["sif"], "len": ln[m]["sif"], "p_raw": raw[m]["p_value"], "p_len": ln[m]["p_value"],
                       "p_raw_excluding_true": raw[m]["p_value_excluding_true_pairing"],
                       "reading": reading(raw[m]["p_value"], ln[m]["p_value"], raw[m]["sif"], ln[m]["sif"]),
                       "reading_holm": reading(ar[i], al[i], raw[m]["sif"], ln[m]["sif"]),
                       "holm_p_raw": float(ar[i]), "holm_p_len": float(al[i])}
        out[key] = {"rows": rows, "reading_counts": dict(Counter(r["reading"] for r in rows.values())),
                    "reading_counts_holm": dict(Counter(r["reading_holm"] for r in rows.values()))}
    raw49 = {r["method"]: r for r in js["raw"]["truebones_49"]}
    out["max_abs_diff_table10"] = max(abs(raw49[m]["sif"] - v[1]) for m, v in TABLE10.items())
    return out


def v5_paired():
    """V5: 표 12의 짝 차이가 표 9·10 값의 차와 같은지."""
    js = load("results/truebones/sif_paired_ace_moreflow.json")["comparisons"]
    t9 = {m: (v[1], v[3]) for m, v in TABLE9.items()}
    t10 = {m: (v[1], v[3]) for m, v in TABLE10.items()}
    rows = []
    for c in js:
        tab = t9 if c["evaluation_set"] == "truebones_1891" else t10
        k = 0 if c["scoring"] == "raw" else 1
        rows.append({"set": c["evaluation_set"], "scoring": c["scoring"], "pair": f'{c["method"]}-{c["compared_with"]}',
                     "json": c["difference"], "from_tables": tab[c["method"]][k] - tab[c["compared_with"]][k],
                     "p": c["p_value"]})
    return rows


def v6_stability():
    """V6: 표 13의 평균 흔들림이 1/sqrt(k)와 유한 모집단 보정(1,891개에서 비복원 추출)으로 설명되는지."""
    js = load("results/truebones/sif_stability.json")["methods"]
    out = {}
    for m, v in js.items():
        av = v["average_over_k_triples"]
        n_pop = v["n_triples"]
        sd25 = av["25"]["sd"]
        sigma = sd25 * np.sqrt(25) / np.sqrt((n_pop - 25) / (n_pop - 1))
        pred = {k: float(sigma / np.sqrt(int(k)) * np.sqrt((n_pop - int(k)) / (n_pop - 1)))
                for k in ("100", "500", "1000")}
        out[m] = {"sigma_from_k25": float(sigma), "pred": pred,
                  "json": {k: av[k]["sd"] for k in ("100", "500", "1000")},
                  "pred_no_fpc": {k: float(sigma / np.sqrt(int(k))) for k in ("100", "500", "1000")},
                  "single_triple_spread": {k: v["single_triple_spread"][k]["mean_sd"] for k in ("2", "3", "4")},
                  "paper": TABLE13.get(m)}
    return out


def v7_noise_control():
    """V7: 표 14 평균 ± 표준편차를 시드별 값으로 다시 계산."""
    js = load("results/truebones/sif_noise_control.json")["methods"]
    out = {}
    for m, v in js.items():
        seeds = [v[k]["sif"] for k in ("seed42", "seed43", "seed44") if k in v]
        if len(seeds) == 3:
            out[m] = {"mean": float(np.mean(seeds)), "sd_ddof1": float(np.std(seeds, ddof=1)),
                      "shared": v.get("shared_noise", {}).get("sif")}
    return out


def v8_latent_sif():
    """V8: 표 16의 평균과 SIF·L-SIF 사이 피어슨 r(16개 실행)."""
    js = load("results/latents/latent_sif.json")
    runs = js["runs"]
    s = np.array([runs[k]["sif"] for k in runs])
    l = np.array([runs[k]["latent_sif"] for k in runs])
    r, p = stats.pearsonr(s, l)
    rows = {}
    for row in js["rows"]:
        rows[row["label"]] = {"sif": float(np.mean([runs[k]["sif"] for k in row["runs"]])),
                              "lsif": float(np.mean([runs[k]["latent_sif"] for k in row["runs"]]))}
    rho, prho = stats.spearmanr(s, l)
    no_ace = [k for k in runs if not k.startswith("ACE")]
    r2, p2 = stats.pearsonr([runs[k]["sif"] for k in no_ace], [runs[k]["latent_sif"] for k in no_ace])
    return {"n_runs": len(runs), "pearson_r": float(r), "pearson_p": float(p), "spearman": float(rho),
            "spearman_p": float(prho), "rows": rows, "pearson_without_ace_runs": [float(r2), float(p2), len(no_ace)]}


def v9_rotation_ratio():
    """V9: 표 6의 비율은 질의별 비율의 평균이다. 평균끼리의 비, 중앙값과 견준다."""
    out = {}
    for f in sorted((RES / "latents" / "perturbation").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        a = d["aggregate"]
        out[f.stem] = {"paper": TABLE6.get(f.stem), "ratio_mean": a["ratio_mean"], "ratio_median": a["ratio_median"],
                       "ratio_of_means": a["rel_div_rotation_mean"] / a["rel_div_noise_mean"],
                       "ratio_max": a["ratio_max"],
                       "share_queries_ratio_below_1": float(np.mean([q["rotation_over_noise_ratio"] < 1
                                                                     for q in d["per_query"]])),
                       "latent_dim": sorted({q["latent_dim"] for q in d["per_query"]})}
    no_adv = [out[k]["ratio_mean"] for k in out if "no-adversarial" in k]
    return {"rows": out, "no_adversarial_mean_of_three": float(np.mean(no_adv))}


def v10_ladder():
    """V10: 표 18을 시드 세 개의 사다리 결과로 다시 계산."""
    rows = {}
    for s in (42, 43, 44):
        d = load(f"results/synthetic/conditional_mean_ladder_seed{s}.json")
        for r in d["rows"]:
            rows.setdefault(r["pairs_per_cell"], []).append(
                (r["variance_ratio"], r["mean_squared_error"] / r["true_map_variance_per_cell"]))
    out = {}
    for m, vals in sorted(rows.items()):
        v = np.array(vals)
        out[m] = {"ratio_mean": float(v[:, 0].mean()), "ratio_sd": float(v[:, 0].std(ddof=1)),
                  "mse_over_oracle_mean": float(v[:, 1].mean()), "mse_over_oracle_sd": float(v[:, 1].std(ddof=1)),
                  "paper": TABLE18[m],
                  "exclude_self_bayes_ratio": 1.0 / (m - 1) ** 2,
                  "uniform_bayes_ratio": 0.0}
    all_r = np.array([x[0] for v in rows.values() for x in v])
    spear = stats.spearmanr(np.repeat(sorted(rows), 3), np.array([x[0] for m in sorted(rows) for x in rows[m]]))
    return {"rows": out, "all_ratio_mean": float(all_r.mean()),
            "spearman_ratio_vs_M": [float(spear[0]), float(spear[1])]}


def v11_robots():
    """V11: 표 28·29·32의 개수와 평균."""
    flat = [(rb, *r) for rb, rs in TABLE29.items() for r in rs]
    out = {
        "true_retarget_sif_ge_080": sum(r[3] >= 0.80 for r in flat),
        "true_retarget_misses": sorted(r[3] for r in flat if r[3] < 0.80),
        "averaging_Q_le_035": sum(r[6] <= 0.35 for r in flat),
        "unpaired_Q_le_035": sum(r[5] <= 0.35 for r in flat),
        "unpaired_misses": [r[5] for r in flat if r[5] > 0.35],
        "truepair_sif_ge_060_and_Q_ge_070": sum(r[7] >= 0.60 and r[8] >= 0.70 for r in flat),
        "truepair_sif_range": [min(r[7] for r in flat), max(r[7] for r in flat)],
        "n": len(flat),
    }
    t32 = {}
    for setting in ("3", "d"):
        sel = [r for r in flat if r[1] == setting and r[2] == "raw"]
        for j, name in ((3, "true_sif"), (4, "random_sif"), (5, "unpaired_Q"), (6, "averaging_Q"), (7, "truepair_sif")):
            vals = [r[j] for r in sel]
            t32[f"{setting}|{name}"] = [float(np.mean(vals)), min(vals), max(vals)]
    out["table32_recomputed"] = t32
    g1 = {r["method"]: r for r in load("results/robots/g1_four_measures_raw.json")["rows"]}
    out["g1_raw"] = {m: {k: g1[m].get(k) for k in ("sif", "sif_median", "variation", "action_auc_mean", "realistic_pct")}
                     for m in g1}
    return out


def v12_gauge_dof():
    """V12: 따름정리 1.2의 직교 게이지 자유도 (K-1) d (d-1) / 2."""
    f = lambda K, d: (K - 1) * d * (d - 1) // 2
    return {"K70_d32": f(70, 32), "K70_d256": f(70, 256), "K60_d256": f(60, 256), "K2_d64_g1_study": f(2, 64),
            "signed_permutation_group_order_d32": "2^32 * 32!"}


def v13_misc():
    """V13: 표 1·3·19·20의 비율과 차."""
    lab = {r["method"]: r for r in load("results/action_auc/label_only_audit.json")["rows"]}
    a = lab["ANCHOR"]
    out = {m: {"overall_delta": r["overall_cluster_auc"] - a["overall_cluster_auc"],
               "held_out_delta": r["held_out_cluster_auc"] - a["held_out_cluster_auc"],
               "coverage_overall": r["overall_n"] / r["overall_total"],
               "coverage_held_out": r["held_out_n"] / r["held_out_total"]} for m, r in lab.items()}
    out["table19"] = {"in_domain": 543 / 544, "held_out": 59 / 96}
    out["table20_sum"] = 21838 + 7622 + 569
    out["table20_removed_by_filter"] = 30497 - 30029
    out["gauge_count_check"] = 69 * 32 * 31 // 2
    return out


def v14_ace():
    """V14: 부록 I의 ACE 수치(표 23·24)."""
    rem = load("results/truebones/ace_source_removal.json")["cells"]
    fx = load("results/truebones/ace_adversarial_fixed_length.json")["evaluations"]
    mr = load("results/truebones/ace_adversarial_matched_raw.json")
    return {"table23": {k: [v["sif"], v["variation"]] for k, v in rem.items()},
            "table24_1891_fixed": [fx["truebones_1891"]["models"][m]["sif_mean_over_seeds"]
                                   for m in ("ACE-I", "ACE-no-adversarial-loss")],
            "table24_1891_diff": fx["truebones_1891"]["difference"],
            "table24_49_raw": [mr["models"][m]["sif_mean_over_seeds"] for m in ("ACE-I", "ACE-no-adversarial-loss")],
            "table24_49_raw_diff": mr["difference"]}


def main():
    v1 = v1_dataset()
    res = {
        "source": "LiZhYun/NeurIPS2026-Cross-Skeleton-Retargeting @ 63724558b9b93e920258b5b4ea06298b6aca95c3 (results/, benchmark/sets/)",
        "V1_dataset": v1,
        "V2_null_scale": v2_null_scale(v1),
        "V3_table9": v3_table9(),
        "V4_table10": v4_table10(),
        "V5_table12": v5_paired(),
        "V6_table13": v6_stability(),
        "V7_table14": v7_noise_control(),
        "V8_table16": v8_latent_sif(),
        "V9_table6": v9_rotation_ratio(),
        "V10_table18": v10_ladder(),
        "V11_robots": v11_robots(),
        "V12_gauge_dof": v12_gauge_dof(),
        "V13_misc": v13_misc(),
        "V14_ace": v14_ace(),
    }
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    v3, v4 = res["V3_table9"], res["V4_table10"]
    print("V1 1891:", {k: v1["1891"][k] for k in ("n_triples", "clips_per_triple", "n_source_skeletons_blocks",
                                                   "attack_plus_idle_share", "share_of_triples_in_10_largest_blocks")})
    print("V2:", {k: res["V2_null_scale"][k] for k in ("49", "37", "1891")})
    print("V3 max diff", round(v3["max_abs_diff_vs_paper"], 4), v3["reading_counts"], "holm", v3["reading_counts_holm"],
          "neg by target", v3["raw_ci_by_target_skeleton_below_zero"])
    for m in ("Motion2Motion-BVH", "ACE-T"):
        print("   ", m, {k: round(v3["rows"][m][k], 4) for k in ("holm_p_raw", "holm_p_len")}, v3["rows"][m]["reading_holm"])
    for key in ("truebones_49", "truebones_37_intersection"):
        print("V4", key, v4[key]["reading_counts"], "holm", v4[key]["reading_counts_holm"])
    print("   37 random-exact", v4["truebones_37_intersection"]["rows"]["random-same-exact-action"])
    print("V5", [(r["set"][-4:], r["scoring"][:3], round(r["json"] - r["from_tables"], 4)) for r in res["V5_table12"]])
    print("V6", {m: (round(v["sigma_from_k25"], 3), {k: round(x, 4) for k, x in v["pred"].items()},
                     {k: round(x, 4) for k, x in v["json"].items()}) for m, v in res["V6_table13"].items()})
    print("V7", {m: (round(v["mean"], 3), round(v["sd_ddof1"], 3)) for m, v in res["V7_table14"].items()})
    print("V8", {k: round(v, 3) if isinstance(v, float) else v for k, v in res["V8_table16"].items() if k != "rows"})
    print("V9", {k: (v["paper"], round(v["ratio_mean"], 2), round(v["ratio_of_means"], 2), round(v["ratio_median"], 2),
                     round(v["share_queries_ratio_below_1"], 2), v["latent_dim"]) for k, v in res["V9_table6"]["rows"].items()})
    print("V10", {m: (round(v["ratio_mean"], 4), round(v["ratio_sd"], 4), round(v["mse_over_oracle_mean"], 3),
                      round(v["mse_over_oracle_sd"], 3), round(v["exclude_self_bayes_ratio"], 4))
                  for m, v in res["V10_table18"]["rows"].items()}, res["V10_table18"]["spearman_ratio_vs_M"])
    print("V11", {k: v for k, v in res["V11_robots"].items() if k not in ("g1_raw",)})
    print("V12", res["V12_gauge_dof"])
    print("V13", res["V13_misc"])
    print("V14", res["V14_ace"]["table24_1891_fixed"], res["V14_ace"]["table24_49_raw"])


if __name__ == "__main__":
    main()
