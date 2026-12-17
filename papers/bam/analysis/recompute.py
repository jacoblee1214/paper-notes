"""논문이 글로 보고한 수치를 그림 5, 7의 막대 높이(analysis/fig_values.json, 그림 판독 값)로 다시 계산한다.

입력: analysis/fig_values.json (먼저 python3 analysis/extract_fig_values.py)
검사: V1 본문 6.A절의 MAE 감소 배율 4개, V2 그림 5 서술(모델 순서), V3 Dynamixel 2R의 "M4가 가장 낫고 2배 넘게 낮다",
      V4 eRob 2R의 "M6이 가장 정확하고 2배 넘게 낮다", V5 모델별 파라미터 수, V6 로그 수 가정.
결과: analysis/recompute_results.json     실행: python3 analysis/recompute.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "analysis/fig_values.json").read_text())
keys = list(d)
f5, dyn, rob = d[keys[1]]["bars"], d[keys[0]]["bars"], d[keys[2]]["bars"]
M = [f"M{i}" for i in range(1, 7)]
res = {}

# V1
claimed = {"MX-64": 2.93, "MX-106": 2.02, "eRob80:100": 2.34, "eRob80:50": 1.51}
v1 = {}
for a, name in enumerate(claimed):
    row = [f5[6 * a + k]["mae"] for k in range(6)]
    best = min(range(6), key=lambda k: row[k])
    v1[name] = {"mae": dict(zip(M, row)), "best_model": M[best], "ratio_M1_over_best": round(row[0] / row[best], 3), "claimed": claimed[name]}
res["V1_reduction_factors"] = v1

# V2: 모델 순서 서술
res["V2_order"] = {
    "dynamixel_M5_vs_M6": {n: (v1[n]["mae"]["M5"], v1[n]["mae"]["M6"]) for n in ("MX-64", "MX-106")},
    "eRob80:100_monotone_M1_to_M6": all(v1["eRob80:100"]["mae"][M[k]] > v1["eRob80:100"]["mae"][M[k + 1]] for k in range(5)),
    "eRob80:50_M3_to_M6_relative_change_vs_M3": {m: round(v1["eRob80:50"]["mae"][m] / v1["eRob80:50"]["mae"]["M3"] - 1, 3) for m in ("M4", "M5", "M6")},
}

# V3, V4
cfg = ["Circle LG", "Circle HG", "Square LG", "Square HG", "SquareWave LG", "SquareWave HG", "TriWave LG", "TriWave HG"]
def two_r(bars, best_idx):
    rows = []
    for g in range(8):
        v = [bars[6 * g + k]["mae"] for k in range(6)]
        rows.append({"config": cfg[g], "mae": dict(zip(M, v)), "best_model": M[min(range(6), key=lambda k: v[k])], "M1_over_target": round(v[0] / v[best_idx], 3)})
    return rows
res["V3_dynamixel_2R"] = two_r(dyn, 3)
res["V4_erob_2R"] = two_r(rob, 5)
for k in ("V3_dynamixel_2R", "V4_erob_2R"):
    r = res[k]
    res[k + "_summary"] = {"min_ratio": min(x["M1_over_target"] for x in r), "n_below_2": sum(x["M1_over_target"] < 2 for x in r), "target_is_best_in": sum(x["best_model"] == ("M4" if k.startswith("V3") else "M6") for x in r), "n": len(r)}

# V5, V6
res["V5_param_counts"] = {"M1": 2, "M2": 5, "M3": 3, "M4": 7, "M5": 9, "M6": 11, "note": "M3(3개)는 M2(5개)보다 적지만 M2의 상위 모델이 아니다: 표기 순서와 파라미터 수 순서가 다르다"}
res["V6_log_counts_assumption"] = {"dynamixel_configs": 3 * 3 * 4, "dynamixel_logs_if_all_4_traj": 3 * 3 * 4 * 4, "erob_configs": 5 * 1 * 4, "erob_logs_if_all_4_traj": 5 * 4 * 4,
                                  "paper_says": "각 액추에이터 약 100개 (6초)", "split_75_25_dynamixel": [0.75 * 144, 0.25 * 144], "note": "표 I의 모든 조합을 궤적 4개로 기록했다고 가정한 값(가정)"}
(ROOT / "analysis/recompute_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ("V1_reduction_factors",)}, ensure_ascii=False)[:600])
for k in ("V3_dynamixel_2R_summary", "V4_erob_2R_summary", "V2_order"): print(k, res[k])
