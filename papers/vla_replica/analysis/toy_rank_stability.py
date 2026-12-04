#!/usr/bin/env python3
"""토이: 같은 장면에서 평가를 다시 하면 정책 순위가 얼마나 같게 나오는가 (numpy, 수 초).

가정(우리가 정한 모형): 정책 p의 장면 i 성공 확률 = 논문 부록 G의 3라운드 평균(plug-in). 평가를 다시 하면 시행은
독립 베르누이로 다시 뽑힌다. 장면 집합(ID 50, OOD 40)은 고정이므로 '새 장면'으로의 일반화는 이 모형에 없다.
plug-in 때문에 실제 장면별 확률의 분산은 이 모형보다 약간 더 크고(0/1/2/3 성공 관측에서 p(1-p)가 작게 추정됨),
따라서 결과는 순위 안정성의 낙관적 쪽 값이다.

입력: analysis/paper_tables.json (analysis/extract_tables.py)
출력: analysis/toy_rank_stability_results.json
실행: python3 analysis/toy_rank_stability.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "paper_tables.json"))
POL = ["ACT", "DiT-D", "DiT-F", "SmolVLA", "X-VLA", "pi0", "pi0.5", "MolmoAct2", "GR00T"]
TASKS_ID = ["Bread on Plate", "Bowl on Coaster", "Stack Block", "N Blocks into Box", "Fold Towel",
            "Open Oven", "Erase Whiteboard", "Pepper N Times", "Lift Bowl N Times", "Press Button N Times"]
TASKS_OOD = [t for t in TASKS_ID if t not in ("Open Oven", "Erase Whiteboard")]
rng = np.random.default_rng(7)
K = 20000


def scene_p(p, split):
    tasks = TASKS_ID if split == "ID" else TASKS_OOD
    out = []
    for t in tasks:
        x = np.array([np.nan if v is None else v for v in D["orig"][p][split][t]], float).reshape(5, 3)
        out += list(np.nanmean(x, axis=1))
    return np.array(out)


res = {"note": "장면 확률 = 3라운드 평균(plug-in). 낙관적 쪽 값", "K": K}
for split in ("ID", "OOD"):
    P = np.array([scene_p(p, split) for p in POL])            # (정책, 장면)
    truth = P.mean(axis=1)
    order = np.argsort(-truth)
    res[split] = {"truth_order": [POL[i] for i in order], "truth_means": {POL[i]: round(float(truth[i]), 3) for i in order}, "by_rounds": {}}
    for R in (1, 3, 10, 30):
        sims = rng.random((K, R, *P.shape)) < P[None, None]
        est = sims.mean(axis=(1, 3))                        # (K, 정책)
        top1 = float(np.mean(np.argmax(est, axis=1) == order[0]))
        top2set = float(np.mean([set(np.argsort(-e)[:2]) == set(order[:2]) for e in est[:4000]]))
        taus = [stats.kendalltau(truth, e)[0] for e in est[:3000]]
        adj = {}
        for a, b in zip(order[:-1], order[1:]):
            adj[f"{POL[a]}>{POL[b]}"] = round(float(np.mean(est[:, a] > est[:, b])), 3)
        res[split]["by_rounds"][str(R)] = {"p_top1_same": round(top1, 3), "p_top2_same_set": round(top2set, 3),
                                           "kendall_tau_mean": round(float(np.mean(taus)), 3),
                                           "p_adjacent_order_kept": adj,
                                           "mean_adjacent_order_kept": round(float(np.mean(list(adj.values()))), 3)}
json.dump(res, open(HERE / "toy_rank_stability_results.json", "w"), ensure_ascii=False, indent=1)
for split in ("ID", "OOD"):
    print(split, res[split]["truth_order"])
    for R, v in res[split]["by_rounds"].items():
        print("  rounds", R, "top1", v["p_top1_same"], "tau", v["kendall_tau_mean"], "adj kept", v["mean_adjacent_order_kept"], v["p_adjacent_order_kept"])
