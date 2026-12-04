"""토이: 시드 잡음만으로 '표본 안' 유지율이 '보류 시드' 유지율로 얼마나 떨어지는가 (CPU, numpy, 약 30초).

논문 4.3절과 부록 E의 주장: 규칙 세 개의 최솟값으로 고른 몸 k개는 표본 안에서 91% 이상을 유지하고(표 3),
시드를 하나 빼고 고르면 83–85%가 된다. 이 토이는 '진짜 몸별 값 = 3시드 평균 관측값'이라고 두고, 시드 잡음의 크기만
저자가 기록한 시드 쌍 순위 상관 W(Reset-free .820, Standard .744, Strict .652)에 맞춘 뒤 같은 절차를 되풀이한다.
논문의 보류 시드 값(부록 E)을 토이가 얼마나 재현하는지, 그리고 참값 기준 유지율은 얼마인지 본다.
설계: 시드별 값 = 3시드 평균(관측값) + 시드 편차. 편차는 몸에 관계없이 같은 크기의 정규분포에서 뽑고 세 시드의 합이 0이 되게
맞춘다(그래서 표본 안 값은 논문 값과 정확히 같다). 편차 크기만 W에 맞춘다. 실제 시드 잡음은 몸마다 다를 수 있다(가정).
표본 안 열은 설계상 논문 값과 같고(관측 평균을 그대로 쓰므로), 보류 시드 열이 토이의 결과다. 결과는 방향과 크기 감각이지 논문 수치의 대체가 아닙니다.

입력: 공식 저장소 repo/records/energy_proxy.json, camera_ready_numbers.json
      (https://github.com/kevinxqiu/reset-dependence, 커밋 66dbc847c23c38fb73b858936d6cd74e4b563983)
실행: python3 analysis/toy_heldout_selection.py → analysis/toy_heldout_selection_results.json
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "repo" / "records"
OUT = ROOT / "analysis" / "toy_heldout_selection_results.json"
rng = np.random.default_rng(7)

ep = json.load(open(REC / "energy_proxy.json"))
num = json.load(open(REC / "camera_ready_numbers.json"))["numbers"]
bodies = sorted({r["morph"] for r in ep})
P = ["episodic", "strict", "reset_free"]
T = np.stack([[next(r["psr"] for r in ep if r["morph"] == b and r["protocol"] == p) for b in bodies] for p in P])  # (3, 100)
W_target = np.array([num["rank.W.len.all100"]["value"], num["rank.W.str.all100"]["value"], num["rank.W.rf.all100"]["value"]])
N = T.shape[1]


def seed_devs(shape_p):
    """세 시드 편차 (합이 0): e_s - mean(e)."""
    e = rng.normal(0, 1, (3,) + shape_p)
    return e - e.mean(0)


def calibrate(p):
    lo, hi = 0.01, 3.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if mean_single_seed_rho_p(p, mid) > W_target[p]:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mean_single_seed_rho_p(p, sigma, n_rep=60):
    out = []
    for _ in range(n_rep):
        d = seed_devs((N,)) * sigma
        out.append(np.mean([stats.spearmanr(T[p] + d[i], T[p] + d[j])[0] for i, j in ((0, 1), (0, 2), (1, 2))]))
    return float(np.mean(out))


sigma = np.array([calibrate(p) for p in range(3)])


def retention(score, vals, k):
    """score로 고른 k개의 vals 평균 / vals의 상위 k 평균, 규칙 세 개 중 최솟값."""
    pick = np.argsort(-score)[:k]
    r = []
    for p in range(3):
        r.append(vals[p][pick].mean() / np.sort(vals[p])[::-1][:k].mean())
    return min(r)


crit = {"Standard-only": lambda y: y[0], "Mean over protocols": lambda y: y.mean(0), "Min over protocols": lambda y: y.min(0),
        "Strict-only": lambda y: y[1], "Reset-free-only": lambda y: y[2]}
KS = (5, 10, 20)
REP = 1500
acc = {c: {k: dict(ins=[], held=[]) for k in KS} for c in crit}
for _ in range(REP):
    seeds = T[None] + seed_devs(T.shape) * sigma[None, :, None]  # (seed, proto, body), 시드 평균 = T
    y3 = seeds.mean(0)
    for c, f in crit.items():
        for k in KS:
            acc[c][k]["ins"].append(retention(f(y3), y3, k))
            held = []
            for h in range(3):
                tr = np.delete(seeds, h, 0).mean(0)
                held.append(retention(f(tr), seeds[h], k))
            acc[c][k]["held"].append(np.mean(held))

res = {"sigma_per_protocol(Standard,Strict,Reset-free)": sigma.round(3).tolist(), "W_target": W_target.round(3).tolist(),
       "W_check": [round(mean_single_seed_rho_p(p, sigma[p], 200), 3) for p in range(3)], "reps": REP, "table": {}}
paper_in = {"Standard-only": [49.0, 74.9, 85.1], "Mean over protocols": [92.3, 93.9, 89.9], "Min over protocols": [92.3, 92.8, 91.4],
            "Strict-only": [91.1, 87.9, 77.4], "Reset-free-only": [67.7, 81.9, 78.6]}
paper_held = {"Min over protocols": [82.8, 84.3, 85.2], "Mean over protocols": [82.2, 78.9, 81.6]}
for c in crit:
    res["table"][c] = {
        "in_sample_toy_%": [round(100 * float(np.mean(acc[c][k]["ins"])), 1) for k in KS],
        "in_sample_paper_%": paper_in[c],
        "held_out_seed_toy_%": [round(100 * float(np.mean(acc[c][k]["held"])), 1) for k in KS],
        "held_out_paper_%": paper_held.get(c),
    }
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
