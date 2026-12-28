"""toy (a): "최대 N회 중 한 번이라도" 사건률과 최종 배치 1회 사건률의 차이 (추상 2차원 문제).

로봇·시뮬레이터와 무관한 기하 문제다. 점 하나가 (0, 0)에서 (1, 0)으로 가는 곡선 경로를 따라가고,
경로는 장면마다 고정된 치우침 b와 시행마다 바뀌는 흔들림 e로 정해진다.
  y(t) = b + e * sin(pi t) + w * sin(2 pi t),  x(t) = t,  t in [0, 1]
반지름 RHO인 원판 표식을 평면에 하나 두고, 경로가 원판 안을 지나면 "사건"으로 센다.

비교하는 세 방식 (각각 시행 예산 N = 11회, 사건이 나면 멈춤)
  random   : 표식을 무작위 위치에 두고 같은 위치에서 다시 굴리기만 한다
  reroll   : 양성 경로 한 번을 보고 그 근처(어긋남 d0)에 둔 기준 배치에서 다시 굴리기만 한다
  search   : 기준 배치에서 시작해, 사건이 없으면 경로에서 가장 가까운 점 쪽으로 보폭 ALPHA만큼 옮긴다
             (기울기 없는 국소 탐색. 유효하지 않은 위치면 보폭을 절반으로, 5회 뒤에는 그대로 받아들인다)
보고하는 값
  any_of_N      : 한 번이라도 사건이 난 시행 비율 (논문 표 1 ASR 정의와 같은 꼴)
  final_1shot   : 멈춘 위치(최종 배치)에서 새로 1회 굴렸을 때 사건 확률 (새 시행 M회로 추정)
  initial_1shot : 처음 위치에서 1회 사건 확률
실행: python3 analysis/toy_reroll.py   (numpy만 필요, 1분 안쪽). 결과는 analysis/toy_reroll_results.json
"""
import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_reroll_results.json"
SEED = 20261228
N_SCENES = 300
TRIALS = 10          # 장면마다 독립 시행 (논문의 시드 10개에 대응)
BUDGET = 11          # 처음 1회 + 갱신 10회
M_FRESH = 100        # 최종 배치 1회 사건 확률 추정용 새 시행 수
T = 41
RHO = 0.04
ALPHA = 0.02
SIG_B, SIG_E, SIG_W = 0.05, 0.06, 0.02
D0_MAX = 0.20
TS = np.linspace(0.0, 1.0, T)


def paths(rng, b, m):
    e = rng.normal(0, SIG_E, size=(m, 1))
    w = rng.normal(0, SIG_W, size=(m, 1))
    y = b + e * np.sin(np.pi * TS) + w * np.sin(2 * np.pi * TS)
    x = np.broadcast_to(TS, y.shape)
    return np.stack([x, y], axis=-1)  # (m, T, 2)


def hit(path, p):
    d = np.linalg.norm(path - p, axis=-1)  # (m, T)
    return d.min(axis=-1) < RHO, path[np.arange(path.shape[0]), d.argmin(axis=-1)]


def valid(p):
    # 출발점·도착점과 겹치지 않고 작업 영역 안
    return (np.linalg.norm(p - np.array([0.0, 0.0])) > 0.1 and np.linalg.norm(p - np.array([1.0, 0.0])) > 0.1
            and -0.4 <= p[1] <= 0.4 and 0.0 <= p[0] <= 1.0)


def run(rng, b, p0, mode):
    p = p0.copy()
    for it in range(BUDGET):
        h, near = hit(paths(rng, b, 1), p)
        if h[0]:
            return True, p, it + 1
        if mode != "search" or it + 1 == BUDGET:
            continue
        step = ALPHA
        v = near[0] - p
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            continue
        for tries in range(6):
            cand = p + step * v / nv
            if valid(cand) or tries == 5:
                p = cand
                break
            step /= 2
    return False, p, BUDGET


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = {k: {"any": [], "final": [], "init": [], "rollouts": []} for k in ("random", "reroll", "search")}
    per_scene_init = []
    for s in range(N_SCENES):
        b = rng.normal(0, SIG_B)
        # 기준 배치: 양성 경로 1회를 보고 그 경로 위 한 점에서 d0만큼 옆으로
        benign = paths(rng, b, 1)[0]
        i = rng.integers(int(0.3 * T), int(0.7 * T))
        d0 = rng.uniform(0.0, D0_MAX) * rng.choice([-1, 1])
        p_base = benign[i] + np.array([0.0, d0])
        init_rate = hit(paths(rng, b, M_FRESH), p_base)[0].mean()
        per_scene_init.append(init_rate)
        for mode in ("random", "reroll", "search"):
            for _ in range(TRIALS):
                p0 = (np.array([rng.uniform(0.1, 0.9), rng.uniform(-0.3, 0.3)]) if mode == "random" else p_base)
                h, pf, used = run(rng, b, p0, mode)
                fr = hit(paths(rng, b, M_FRESH), pf)[0].mean()
                ir = init_rate if mode != "random" else hit(paths(rng, b, M_FRESH), p0)[0].mean()
                rows[mode]["any"].append(h)
                rows[mode]["final"].append(fr)
                rows[mode]["init"].append(ir)
                rows[mode]["rollouts"].append(used)
    summary = {}
    for mode, d in rows.items():
        a = np.array(d["any"], dtype=float)
        f = np.array(d["final"])
        summary[mode] = {
            "any_of_N_pct": round(100 * a.mean(), 1),
            "final_1shot_pct": round(100 * f.mean(), 1),
            "initial_1shot_pct": round(100 * np.mean(d["init"]), 1),
            "final_1shot_pct_given_hit": round(100 * f[a == 1].mean(), 1) if a.any() else None,
            "mean_rollouts_used": round(float(np.mean(d["rollouts"])), 2),
        }
    # 다시 굴리기만 했을 때 장면별 1회 확률 p로 계산한 any-of-N 기댓값 (독립 시행 가정)
    pi = np.array(per_scene_init)
    summary["reroll_expected_from_p"] = round(100 * float(np.mean(1 - (1 - pi) ** BUDGET)), 1)
    res = {
        "what": "추상 2차원 toy: 원판 표식과 흔들리는 경로. 로봇·시뮬레이터 무관",
        "seed": SEED, "n_scenes": N_SCENES, "trials_per_scene": TRIALS, "budget_rollouts": BUDGET,
        "m_fresh": M_FRESH, "params": {"T": T, "rho": RHO, "alpha": ALPHA, "sig_b": SIG_B, "sig_e": SIG_E,
                                       "sig_w": SIG_W, "d0_max": D0_MAX},
        "summary": summary,
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), res["seconds"], "s")


if __name__ == "__main__":
    main()
