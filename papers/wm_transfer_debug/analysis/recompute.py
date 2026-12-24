"""표·본문 수치 재계산 (Counterfactual Debugging the World Model Transfer Gap, arXiv:2611.35226 v1).

V1  표 1·표 2 성공률 칸의 ± 규약 (시드 10개의 0/1 결과로 나올 수 있는 값인지)
V2  표 1·표 2 롤아웃 칸: 예산 격자에서 고른 최소 예산들의 평균·±로 나올 수 있는 다중집합과 ± 규약
V3  본문 배수 서술 ("> 25×", "4–8×", "20–100×", "50×") 재계산
V4  RECURSIVE-ϕ 롤아웃 수를 본문에 적힌 원인 시점 위치에서 다시 세기 (정확 열거 가정, B = 2, M = 100)
V5  MiniGrid 임의 위치 K = 1, 2, 5에서 롤아웃 수 분포와 본문 값(28, 3860, 8148, 16 916), 식 (12) 임계값 조건
V6  비용식 O(2^K log_B T)와 라운드당 2^(B·K)의 비교
V7  표 5 수리 횟수 목록의 평균·표준편차·Top-1·Sparse, 부호 검정 p와 Holm
V8  표 4 낙관 편향의 기울기와 0.6 ± 0.9의 정수 실현 가능성
V9  사례 연구 산술 (Cube 라운드 4+16+256+1024, 운전 2^9, Cube 귀속 합, 수리 비율)
V10 그림 1(21 → 15)과 그림 9(e)(gap = 3, |P| = 20), 1858 이전에 떨어지는 블랙아웃 수의 초기하 분포
V11 식 (1) 커널 가중치 검산, 알고리즘 4의 14행(Ns ← n)을 적힌 대로 쓸 때의 값
V12 정리 3.3 D2(인과력)의 반례 게임: 가정 E.3·E.5를 만족하는데 ϕ = 0인 비영 플레이어

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 수 초)
가정은 결과 JSON의 "assumptions"에 적는다.
"""
import itertools
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
PAPER_TXT = ROOT / "paper" / "paper.txt"
LINES = PAPER_TXT.read_text(encoding="utf-8").split("\n") if PAPER_TXT.exists() else []  # grep과 같은 행 번호(\f로 나누지 않음)


def loc(pattern):
    """paper.txt에서 문자열이 처음 나오는 행 번호(1부터). 없으면 None."""
    for i, l in enumerate(LINES, 1):
        if pattern in unicodedata.normalize("NFC", l):
            return i
    return None


# ---------------------------------------------------------------- V1 성공률 칸의 ± 규약
T1_PCT = {  # 표 1 (Pong): 방법 -> L -> (평균, ±)
    "RECURSIVE": {100: (100, 0), 300: (100, 0), 500: (100, 0), 1000: (100, 0), 3000: (100, 0)},
    "FLAT": {100: (100, 0), 300: (100, 0), 500: (10, 32), 1000: (0, 0), 3000: (0, 0)},
    "SHAP": {100: (20, 42), 300: (0, 0), 500: (0, 0), 1000: (0, 0), 3000: (0, 0)},
    "LIME": {100: (10, 32), 300: (100, 0), 500: (90, 32), 1000: (70, 48), 3000: (0, 0)},
}
T2_PCT = {  # 표 2 (CoinRun)
    "A:RECURSIVE": {100: (100, 0), 300: (100, 0), 500: (100, 0), 1000: (100, 0)},
    "A:FLAT": {100: (100, 0), 300: (100, 0), 500: (0, 0), 1000: (0, 0)},
    "A:SHAP": {100: (100, 0), 300: (100, 0), 500: (0, 0), 1000: (0, 0)},
    "A:LIME": {100: (10, 9), 300: (0, 0), 500: (0, 0), 1000: (0, 0)},
    "B:RECURSIVE": {100: (100, 0), 300: (100, 0), 500: (100, 0), 1000: (100, 0)},
    "B:FLAT": {100: (100, 0), 300: (90, 9), 500: (40, 15), 1000: (20, 13)},
    "B:SHAP": {100: (100, 0), 300: (50, 16), 500: (20, 13), 1000: (20, 13)},
    "B:LIME": {100: (30, 14), 300: (10, 9), 500: (30, 14), 1000: (0, 0)},
}


def binary_conventions(pct, n=10):
    k = round(pct / 100 * n)
    p = k / n
    sd0 = math.sqrt(p * (1 - p)) * 100
    sd1 = math.sqrt(p * (1 - p) * n / (n - 1)) * 100 if n > 1 else 0.0
    return {"k_of_10": k, "sd_ddof1": sd1, "sd_ddof0": sd0, "se_ddof1": sd1 / math.sqrt(n), "se_ddof0": sd0 / math.sqrt(n)}


def v1():
    out = {}
    for name, table in (("table1", T1_PCT), ("table2", T2_PCT)):
        rows, tally = [], {c: 0 for c in ("sd_ddof1", "sd_ddof0", "se_ddof1", "se_ddof0")}
        nonzero = 0
        for meth, cells in table.items():
            for L, (m, pm) in cells.items():
                if pm == 0:
                    continue
                nonzero += 1
                c = binary_conventions(m)
                match = [k for k in tally if round(c[k]) == pm]
                for k in match:
                    tally[k] += 1
                rows.append({"method": meth, "L": L, "reported": f"{m} ± {pm}", "k_of_10": c["k_of_10"],
                             **{k: round(c[k], 2) for k in tally}, "matches": match})
        out[name] = {"cells_with_nonzero_pm": nonzero, "matches_per_convention": tally, "rows": rows}
    out["loc"] = {"table1_caption": loc("Table 1: Attribution quality"), "table2_caption": loc("Table 2: Attribution quality")}
    return out


# ---------------------------------------------------------------- V2 롤아웃 칸
GRID_STD = (100, 200, 500, 1000, 2000, 5000)
ROLL_CELLS = [  # (표, 방법, L, 보고 평균, 보고 ±, 회복한 시드 수, 격자)
    ("table1", "FLAT", 100, 750, 264, 10, GRID_STD),
    ("table1", "FLAT", 300, 4200, 1687, 10, GRID_STD),
    ("table1", "LIME", 300, 120, 42, 10, GRID_STD),
    ("table1", "LIME", 500, 1089, 1600, 9, GRID_STD),
    ("table1", "LIME", 1000, 1214, 1792, 7, GRID_STD),
    ("table2", "A:FLAT", 100, 620, 114, 10, GRID_STD),
    ("table2", "A:FLAT", 300, 3800, 611, 10, GRID_STD),
    ("table2", "A:SHAP", 100, 800, 82, 10, GRID_STD),
    ("table2", "A:SHAP", 300, 3950, 550, 10, GRID_STD),
    ("table2", "B:FLAT", 100, 810, 165, 10, GRID_STD),
    ("table2", "B:FLAT", 300, 1711, 653, 9, GRID_STD),
    ("table2", "B:FLAT", 500, 3125, 1125, 4, GRID_STD),
    ("table2", "B:SHAP", 100, 1080, 271, 10, GRID_STD),
    ("table2", "B:SHAP", 300, 1620, 863, 5, GRID_STD),
    ("table2", "B:LIME", 100, 467, 267, 3, GRID_STD),
    ("table2", "B:LIME", 500, 367, 133, 3, GRID_STD),
]
# 그림 11(d) 캡션: Variant B, N = 1000, 평탄 최소 예산 ∈ {500, 5000} (2/10 회복). C.3의 "±2250"과 대조
EXTRA_B1000 = (500, 5000)


def stats_of(vals):
    a = np.asarray(vals, float)
    n = len(a)
    sd1 = a.std(ddof=1) if n > 1 else 0.0
    sd0 = a.std(ddof=0)
    return a.mean(), {"sd_ddof1": sd1, "sd_ddof0": sd0, "se_ddof1": sd1 / math.sqrt(n), "se_ddof0": sd0 / math.sqrt(n)}


def v2():
    rows = []
    for tab, meth, L, m, pm, n, grid in ROLL_CELLS:
        found = {k: [] for k in ("sd_ddof1", "sd_ddof0", "se_ddof1", "se_ddof0")}
        for combo in itertools.combinations_with_replacement(grid, n):
            mean, st = stats_of(combo)
            if abs(mean - m) > 0.5 + 1e-9:
                continue
            for k, v in st.items():
                if abs(v - pm) <= 0.5 + 1e-9:
                    found[k].append(combo)
        rows.append({"table": tab, "method": meth, "L": L, "reported": f"{m} ± {pm}", "n_seeds": n,
                     "n_multisets": {k: len(v) for k, v in found.items()},
                     "example": {k: list(v[0]) for k, v in found.items() if v}})
    tally = {}
    for tab in ("table1", "table2"):
        rs = [r for r in rows if r["table"] == tab]
        tally[tab] = {k: sum(1 for r in rs if r["n_multisets"][k] > 0) for k in ("sd_ddof1", "sd_ddof0", "se_ddof1", "se_ddof0")}
        tally[tab]["cells"] = len(rs)
    mean, st = stats_of(EXTRA_B1000)
    return {"rows": rows, "cells_consistent_per_convention": tally,
            "B_N1000_flat_two_seeds": {"values": list(EXTRA_B1000), "mean": mean, **{k: round(v, 1) for k, v in st.items()},
                                       "text_claim": "±2250-rollout standard error", "loc": loc("±2250")},
            "grid_note": "표 1·2의 평탄·SHAP·LIME 예산 격자 {100, 200, 500, 1000, 2000, 5000} (부록 B)"}


# ---------------------------------------------------------------- V3 본문 배수
REC_T1 = {100: 28, 300: 34, 500: 132, 1000: 148, 3000: 156}
REC_T2 = {"A": {100: 28, 300: 34, 500: 132, 1000: 136}, "B": {100: 40, 300: 60, 500: 276, 1000: 76}}


def v3():
    pong = {"FLAT/REC L=100": 750 / 28, "FLAT/REC L=300": 4200 / 34,
            "LIME/REC L=300": 120 / 34, "LIME/REC L=500": 1089 / 132, "LIME/REC L=1000": 1214 / 148}
    coin = {"A FLAT 100": 620 / 28, "A FLAT 300": 3800 / 34, "A SHAP 100": 800 / 28, "A SHAP 300": 3950 / 34,
            "B FLAT 100": 810 / 40, "B FLAT 300": 1711 / 60, "B FLAT 500": 3125 / 276,
            "B SHAP 100": 1080 / 40, "B SHAP 300": 1620 / 60}
    b1000 = (500 + 5000) / 2 / 76
    return {
        "pong_ratios": {k: round(v, 2) for k, v in pong.items()},
        "pong_text": {"flat": "> 25× more at L ∈ {100, 300}", "lime": "4–8× more where it succeeds",
                      "loc": loc("already needs > 25")},
        "coinrun_ratios": {k: round(v, 2) for k, v in coin.items()},
        "coinrun_range": [round(min(coin.values()), 2), round(max(coin.values()), 2)],
        "coinrun_text": {"claim": "need 20–100× more rollouts when they recover at all", "loc": loc("need 20–100")},
        "B_N1000_flat_mean_over_recursive": round(b1000, 2),
        "B_N1000_text": {"claim": "with a 50× larger price tag", "loc": loc("50× larger")},
        "coinrun_N100_text": {"claim": "> 20× recursive's deterministic cost of 28/40", "values": [round(620 / 28, 2), round(810 / 40, 2)],
                              "loc": loc("already > 20")},
    }


# ---------------------------------------------------------------- V4 재귀 롤아웃 수 다시 세기
def blk_of(x, T, N, scheme):
    if scheme == "array_split":
        q, rem = divmod(T, N)
        cut = rem * (q + 1)
        return x // (q + 1) if x < cut else rem + (x - cut) // q
    return ((x + 1) * N + T - 1) // T - 1  # floor(i*T/N) 경계


def blk_range(j, T, N, scheme):
    if scheme == "array_split":
        q, rem = divmod(T, N)
        start = j * (q + 1) if j < rem else rem * (q + 1) + (j - rem) * q
        return start, start + (q + 1 if j < rem else q)
    return (j * T) // N, ((j + 1) * T) // N


def merge(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def intersect(A, B):
    out, i, j = [], 0, 0
    while i < len(A) and j < len(B):
        a, b = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if a < b:
            out.append((a, b))
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out


def recursive_count(T, nonnull, B=2, M=100, scheme="floor_linspace", detail=False):
    """알고리즘 4의 라운드별 평가 수. 비영 시점(nonnull)이 든 블록만 살아남고(정확 열거 가정), 나머지는 정확히 0이라 가지친다.
    라운드 비용 = 2^n (2^n ≤ M) 또는 M (표본 추출). 표본 라운드에서도 가지치기는 같다고 가정한다."""
    nonnull = sorted(set(nonnull))
    R = math.ceil(math.log(T, B) - 1e-12)
    active = [(0, T)]
    total, per_round = 0, []
    for r in range(R):
        N = min(B ** (r + 1), T)
        blocks = set()
        for a, b in active:
            blocks.update(range(blk_of(a, T, N, scheme), blk_of(b - 1, T, N, scheme) + 1))
        n = len(blocks)
        if n == 0:
            break
        cost = 2 ** n if 2 ** n <= M else M
        total += cost
        per_round.append((n, cost))
        surv = sorted({blk_of(x, T, N, scheme) for x in nonnull} & blocks)
        active = intersect(active, merge([blk_range(j, T, N, scheme) for j in surv]))
        if N >= T:
            break
    return (total, per_round) if detail else total


PONG_POS = {100: [48], 500: [140, 463], 1000: [219, 661], 3000: [536, 1311]}  # 부록 B, C.2
PONG_T = {100: 100, 300: 300, 500: 500, 1000: 1000, 3000: 1858}  # L = 3000은 1858에서 게임이 끝남 (C.2)
COIN_A_POS = {100: [37], 300: [37], 500: [37, 364], 1000: [37, 364]}  # C.3


def v4():
    out = {"assumption": "T = L (Pong L = 3000은 T = 1858), B = 2, M = 100, 비영 시점이 든 블록만 남고 모든 라운드가 정확 열거",
           "schemes": "array_split: 앞쪽 블록이 1 큼(numpy), floor_linspace: 경계 floor(jT/N) (B = 2에서 마지막 라운드 전까지 포개짐)"}
    for scheme in ("array_split", "floor_linspace"):
        res = {}
        for L, pos in PONG_POS.items():
            tot, pr = recursive_count(PONG_T[L], pos, scheme=scheme, detail=True)
            res[f"pong_L{L}"] = {"positions": pos, "count": tot, "reported": REC_T1[L], "match": tot == REC_T1[L],
                                 "per_round_blocks": [p[0] for p in pr]}
        for L, pos in COIN_A_POS.items():
            tot, pr = recursive_count(L, pos, scheme=scheme, detail=True)
            res[f"coinA_N{L}"] = {"positions": pos, "count": tot, "reported": REC_T2["A"][L], "match": tot == REC_T2["A"][L],
                                  "per_round_blocks": [p[0] for p in pr]}
        res["pong_L3000_T_variants"] = {str(T): recursive_count(T, PONG_POS[3000], scheme=scheme) for T in (1857, 1858, 1859, 3000)}
        cnt = [recursive_count(300, [x], scheme=scheme) for x in range(300)]
        res["pong_L300_single_step_positions_giving_34"] = sum(c == 34 for c in cnt)
        res["pong_L300_count_values"] = sorted(set(cnt))
        out[scheme] = res
        out[scheme + "_matches"] = sum(1 for v in res.values() if isinstance(v, dict) and v.get("match"))
    # CoinRun B: 원인 위치가 본문에 없다. 비영 시점 2–4개의 임의 배치로 보고값이 나오는지
    rng = np.random.default_rng(0)
    feas = {}
    for N, rep in REC_T2["B"].items():
        hit = {}
        for k in (1, 2, 3, 4):
            ok = 0
            trials = 4000
            for _ in range(trials):
                if k == 1:
                    pos = [int(rng.integers(N))]
                else:  # 서로 가까운 시점을 넉넉히 섞으려고 한 점 주변 폭 w에서 뽑는다
                    c = int(rng.integers(N))
                    w = int(rng.choice([4, 16, 64, N]))
                    pos = list({int(np.clip(c + rng.integers(-w, w + 1), 0, N - 1)) for _ in range(k)})
                    if len(pos) < k:
                        continue
                if recursive_count(N, pos, scheme="floor_linspace") == rep:
                    ok += 1
            hit[f"K={k}"] = ok / trials
        feas[f"N={N} (reported {rep})"] = hit
    out["coinB_feasibility_fraction_of_random_sets"] = feas
    out["coinB_seed"] = 0
    out["loc"] = {"pong_counts": loc("R ECURSIVE-ϕ (ours)        28"), "pong_pos_L100": loc("ranks steps 52 and 53"),
                  "coin_pos": loc("a single bar at step 37")}
    return out


# ---------------------------------------------------------------- V5 MiniGrid
def v5():
    rng = np.random.default_rng(1)
    res = {}
    for n_ring, M in ((100, 10_000), (10_000, 70_000), (1_000_000, 70_000)):
        T = n_ring + 2  # 안쪽 고리 n걸음 + 목표까지 BFS 약 2걸음 (가정)
        for K in (1, 2, 5):
            vals = [recursive_count(T, rng.choice(T, K, replace=False).tolist(), M=M, scheme="floor_linspace") for _ in range(300)]
            res[f"T={T},K={K}"] = {"min": int(min(vals)), "median": float(np.median(vals)), "max": int(max(vals))}
    eps_check = {}
    for n_ring, eps in ((100, 1e-3), (500, 1e-5), (10_000, 1e-5), (1_000_000, 1e-8)):
        T = n_ring + 2
        bound = 0.1 * 2 / T  # 식 (12) 위쪽 끝: δ = 0.1 (벌점 크기), α = η = 0 (정확 열거, 가산 게임)
        eps_check[f"n={n_ring}"] = {"eps_used": eps, "upper_bound_(delta)B/T": bound, "satisfied": eps < bound}
    reported = {"L=100,K=5": 3860, "L=1e4,K=5": 8148, "max_any": 16916, "min_any": 28}
    return {"distribution_300_random_sets_seed1": res, "reported": reported, "eps_condition_eq12": eps_check,
            "ratio_16916_over_3860": round(16916 / 3860, 2),
            "assumptions": "T = n + 2, 벌점 시점 균등 무작위, 가산 보상 게임이라 벌점 시점만 비영, 모든 라운드 정확 열거, floor_linspace 분할",
            "loc": {"3860": loc("3860 to 8148"), "16916": loc("28 to 16 916"), "eps": loc("with ϵ = 10−3 at n = 100")}}


# ---------------------------------------------------------------- V6 비용식
def v6():
    rows = []
    for name, T, K, rep in (("pong L=100", 100, 1, 28), ("pong L=500", 500, 2, 132), ("pong L=1000", 1000, 2, 148),
                            ("pong L=3000", 1858, 2, 156), ("coinA N=1000", 1000, 2, 136)):
        R = math.ceil(math.log2(T))
        rows.append({"case": name, "T": T, "nonnull_K": K, "rounds": R, "reported": rep,
                     "2^K*R": 2 ** K * R, "2^(2K)*R": 4 ** K * R})
    per_round = {K: 2 ** (2 * K) for K in range(1, 9)}
    first_sampled_K = {M: next(K for K in range(1, 20) if 2 ** (2 * K) > M) for M in (100, 1500, 5000, 10_000, 70_000)}
    return {"rows": rows, "per_round_upper_2^(BK)_B2": per_round,
            "smallest_K_where_round_exceeds_M": first_sampled_K,
            "text": {"remark_E8": "O(2^K · log_B T)", "loc_E8": loc("O(2K · logB T )"),
                     "sec32": "effective number of players n is bounded by the split size B times the number of active blocks",
                     "loc_sec32": loc("bounded by the split size B times")}}


# ---------------------------------------------------------------- V7 표 5
PONG_DIR = [1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 4, 4, 5, 7]
PONG_MAG = [1, 1, 2, 2, 2, 2, 4, 4, 5, 6, 7, 9, 15, 15]


def v7():
    def desc(a):
        a = np.asarray(a, float)
        return {"n": len(a), "mean": round(a.mean(), 3), "sd_ddof1": round(a.std(ddof=1), 3), "sd_ddof0": round(a.std(ddof=0), 3),
                "top1": int((a == 1).sum()), "sparse_lt10": int((a < 10).sum())}
    sign = {
        "pong_dir_vs_frame (9,3)": (9, 3, 0.15), "pong_dir_vs_latent (12,1)": (12, 1, 0.003),
        "pong_mag_vs_frame (8,4)": (8, 4, None), "pong_mag_vs_latent (11,2)": (11, 2, None),
        "cube_mag_vs_latent (24,12)": (24, 12, 0.065), "cube_dir_vs_latent (16,25)": (16, 25, None),
        "pong_dir_vs_mag (8,1)": (8, 1, None), "cube_dir_vs_mag (2,23)": (2, 23, None),
    }
    st = {}
    for k, (a, b, rep) in sign.items():
        st[k] = {"p_two_sided": stats.binomtest(a, a + b, 0.5).pvalue, "reported": rep}
    fam = ["pong_dir_vs_frame (9,3)", "pong_dir_vs_latent (12,1)", "cube_mag_vs_latent (24,12)", "cube_dir_vs_latent (16,25)"]
    ps = np.array([st[k]["p_two_sided"] for k in fam])
    order = np.argsort(ps)
    holm = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        holm[i] = run
    cube18 = [1, 1, 2, 3, 3, 3, 3] + [4] * 11
    return {
        "pong_direction": desc(PONG_DIR), "pong_magnitude": desc(PONG_MAG),
        "reported": {"pong_direction": "2.7 ± 1.7, sparse 14, top-1 3", "pong_magnitude": "5.4 ± 4.7, sparse 12, top-1 2",
                     "cube_magnitude": "5.2 ± 2.0, sparse 18, top-1 2; 18개는 3.3 ± 1.0"},
        "cube_magnitude_18_sparse": desc(cube18),
        "cube_magnitude_other27_mean_implied": round((5.2 * 45 - sum(cube18)) / 27, 3),
        "sign_tests": st,
        "holm_family_of_4_reported_comparisons": {k: round(float(h), 4) for k, h in zip(fam, holm)},
        "table3_note": "표 3의 RECURSIVE-ϕ 행은 Pong에서 방향 순위(2.7), Cube에서 크기 순위(5.2)를 씀 (표 5)",
        "loc": {"table3": loc("Table 3: Injections needed"), "lists": loc("1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 4, 4, 5, 7"),
                "sign": loc("two-sided sign test")},
    }


# ---------------------------------------------------------------- V8 표 4
def v8():
    steps = np.array([100, 200, 500, 1000, 1500, 2000], float)
    gap = np.array([0.6, 1.6, 5.8, 11.9, 18.0, 23.9])
    lr = stats.linregress(steps, gap)
    feas = []
    for a in range(17):
        for b in range(17 - a):
            for c in range(17 - a - b):
                d = 16 - a - b - c
                vals = [0] * 32 + [1] * a + [2] * b + [3] * c + [4] * d
                m, s = np.mean(vals), np.std(vals, ddof=1)
                if 0.55 <= m < 0.65 and 0.85 <= s < 0.95:
                    feas.append({"ones": a, "twos": b, "threes": c, "fours": d, "mean": round(m, 3), "sd": round(s, 3)})
    return {"slope_points_per_1000": round(lr.slope * 1000, 2), "intercept": round(lr.intercept, 3), "r": round(lr.rvalue, 5),
            "text": "about 12 points per 1000 steps", "loc": loc("about 12 points per 1000 steps"),
            "gap100_integer_feasible_sets_(16_over,32_zero)": feas[:6], "n_feasible": len(feas),
            "assumption": "100걸음 gap은 정수 점수, 과대 예측 16시드(1–4점), 나머지 32시드 0, ±는 표본표준편차"}


# ---------------------------------------------------------------- V9 사례 산술
def v9():
    return {
        "cube_rounds": {"coalitions": [4, 16, 256, 1024], "sum": 4 + 16 + 256 + 1024, "table6": 1300,
                        "players10_rounds": math.ceil(math.log2(10)), "blocks_per_round": [min(2 ** (r + 1), 10) for r in range(4)]},
        "driving": {"2^9": 2 ** 9, "table6": 512},
        "cube_gap": {"real": 424, "imagined": 42, "gap": 424 - 42, "total_attribution_text": -382,
                     "top3": [-265, -89, -58], "top3_sum": -265 - 89 - 58, "rest_sum": -382 - (-265 - 89 - 58)},
        "cube_repairs": {"inject_35_closes_%": round(100 * (418 - 42) / (424 - 42), 1),
                         "inject_first_block_closes_%": round(100 * (293 - 42) / (424 - 42), 1),
                         "within_10%_rule": "|Ŷ − Y| ≤ 0.1 × 382 = 38.2 → 418은 수리, 293은 아님"},
        "cube_step_labels": {"budget_steps": 50, "block_size": 5, "block_starts": list(range(0, 50, 5)),
                             "C6_mentions": [181, 13], "loc": loc("picks step 181 and 13")},
        "cube_sign_convention": {"C5": "goal cost 424, 42 (양수)", "C6": "−424, −42, 임계 −331", "loc_C6": loc("final goal cost is −424"),
                                 "first_block_C5": 293, "first_block_C6": -292},
        "example1_rounds": math.ceil(math.log2(1860)), "trace_distance": 600 - 536,
        "loc": {"cube_rounds": loc("four rounds use 4, 16, 256"), "fig7": loc("moves the predicted goal cost from 42 to 418")},
    }


# ---------------------------------------------------------------- V10 그림 1과 그림 9(e)
def v10():
    hg = stats.hypergeom(3000, 1858, 20)
    return {
        "fig1_return_gap": 21 - 15, "fig9e_gap": 3, "fig9e_P": 20, "text_blackouts_in_1860_rollout": 15,
        "hypergeom_mean_below_1858": round(hg.mean(), 2), "P(X=15)": round(float(hg.pmf(15)), 4),
        "P(X>=15)": round(float(hg.sf(14)), 4),
        "assumption": "|P| = 20 지점이 {0, …, 2999}에서 비복원으로 고르게 뽑히고, 1858 뒤 지점은 실현되지 않음",
        "loc": {"fig1": loc("only scores 15"), "fig9e": loc("L = 3000, |P | = 20, K = 2, gap = 3"),
                "15blackouts": loc("contains 15 blackouts, two of which are causal")},
    }


# ---------------------------------------------------------------- V11 커널 가중치와 알고리즘 4 14행
def shapley_perm(f, T):
    phi = np.zeros(T)
    for perm in itertools.permutations(range(T)):
        z = np.zeros(T, int)
        prev = f(z)
        for t in perm:
            z[t] = 1
            cur = f(z)
            phi[t] += cur - prev
            prev = cur
    return phi / math.factorial(T)


def kernel(z, t, T):
    k = int(z.sum())
    return 1 / (T * math.comb(T - 1, k - 1)) if z[t] == 1 else -1 / (T * math.comb(T - 1, k))


def v11():
    rng = np.random.default_rng(2)
    T = 6
    table = {tuple(z): (0.0 if sum(z) == 0 else float(rng.normal())) for z in itertools.product((0, 1), repeat=T)}
    f = lambda z: table[tuple(int(v) for v in z)]  # noqa: E731
    phi_perm = shapley_perm(f, T)
    zs = [np.array(z) for z in itertools.product((0, 1), repeat=T)]
    phi_kernel = np.array([sum(kernel(z, t, T) * f(z) for z in zs) for t in range(T)])
    # 알고리즘 4를 적힌 대로: Ns ← n, 앞의 n개 연합만 돌고 Φ += δ κ / Ns
    as_written = np.array([sum(kernel(z, t, T) * f(z) for z in zs[:T]) / T for t in range(T)])
    return {"T": T, "seed": 2, "max_abs_diff_kernel_vs_permutation": float(np.abs(phi_perm - phi_kernel).max()),
            "efficiency_sum_phi": float(phi_kernel.sum()), "f_full": f(np.ones(T)),
            "algo4_as_written_vs_exact_max_abs_diff": float(np.abs(as_written - phi_kernel).max()),
            "algo4_as_written_sum": float(as_written.sum()),
            "loc": {"eq1": loc("κt (z) = T ( T −1 )"), "algo4_line14": loc("Ns ← n (only takes averages")}}


# ---------------------------------------------------------------- V12 D2 반례
def v12():
    vals = {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 2.0, (1, 1): 1.0}
    f = lambda z: vals[(int(z[0]), int(z[1]))]  # noqa: E731
    phi = shapley_perm(f, 2)
    return {"game": "f(∅)=0, f({1})=1, f({2})=2, f({1,2})=1 (f = Y − Y^z, 전이 갭 f(X) = 1)",
            "phi": phi.tolist(), "marginals_step1": [vals[(1, 0)] - vals[(0, 0)], vals[(1, 1)] - vals[(0, 1)]],
            "K_delta_sparse": "K = 1, δ = 1: |ϕ2| = 1 ≥ δ, ϕ1 = 0 → 정의 E.3 만족", "sign_consistency": "원인 시점 하나라 E.5 만족",
            "D2_violated": bool(abs(phi[0]) < 1e-12),
            "story": "1번 시점만 세계 모델로 바꾸면 1점 회복, 2번만 바꾸면 2점 회복, 둘 다 바꾸면 1점 회복 (1번 수정이 궤적을 바꿔 2번의 수정 효과를 없앰)",
            "loc": {"D2_proof": loc("D2 (Causal Power). Suppose there exist")}}


def main():
    res = {
        "paper": "arXiv:2611.35226 v1",
        "assumptions": [
            "표 1·2의 성공률 칸은 시드 10개의 0/1(회복 여부) 평균으로 본다(부록 B).",
            "롤아웃 칸은 회복한 시드의 '처음 회복한 격자 예산' 평균이고, 격자는 {100, 200, 500, 1000, 2000, 5000}이다(부록 B).",
            "재귀 롤아웃 수 재현: T = L(Pong L = 3000은 1858), B = 2, M = 100, 모든 라운드 정확 열거, 비영 시점이 든 블록만 남는다.",
            "MiniGrid: T = n + 2, 벌점 시점 균등 무작위.",
            "표 4: 100걸음 gap은 정수 점수.",
        ],
        "V1_success_pm": v1(), "V2_rollout_cells": v2(), "V3_ratios": v3(), "V4_recursive_counts": v4(),
        "V5_minigrid": v5(), "V6_cost_formula": v6(), "V7_table5": v7(), "V8_table4": v8(), "V9_cases": v9(),
        "V10_fig1_vs_fig9e": v10(), "V11_kernel_algo4": v11(), "V12_D2_counterexample": v12(),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    v1r, v2r, v4r = res["V1_success_pm"], res["V2_rollout_cells"], res["V4_recursive_counts"]
    print("V1", {k: v1r[k]["matches_per_convention"] for k in ("table1", "table2")})
    print("V2", v2r["cells_consistent_per_convention"], v2r["B_N1000_flat_two_seeds"])
    print("V3", res["V3_ratios"]["coinrun_range"], res["V3_ratios"]["B_N1000_flat_mean_over_recursive"])
    for s in ("array_split", "floor_linspace"):
        print("V4", s, v4r[s + "_matches"], {k: (v["count"], v["reported"]) for k, v in v4r[s].items() if isinstance(v, dict) and "count" in v},
              v4r[s]["pong_L300_single_step_positions_giving_34"], v4r[s]["pong_L300_count_values"], v4r[s]["pong_L3000_T_variants"])
    print("V4 coinB", v4r["coinB_feasibility_fraction_of_random_sets"])
    print("V5", res["V5_minigrid"]["distribution_300_random_sets_seed1"], res["V5_minigrid"]["eps_condition_eq12"])
    print("V6", res["V6_cost_formula"]["rows"], res["V6_cost_formula"]["smallest_K_where_round_exceeds_M"])
    print("V7", res["V7_table5"]["pong_direction"], res["V7_table5"]["pong_magnitude"], res["V7_table5"]["cube_magnitude_18_sparse"])
    print("V7 sign", {k: round(v["p_two_sided"], 4) for k, v in res["V7_table5"]["sign_tests"].items()}, res["V7_table5"]["holm_family_of_4_reported_comparisons"])
    print("V8", res["V8_table4"]["slope_points_per_1000"], res["V8_table4"]["n_feasible"], res["V8_table4"]["gap100_integer_feasible_sets_(16_over,32_zero)"][:2])
    print("V9", res["V9_cases"]["cube_repairs"], res["V9_cases"]["cube_gap"])
    print("V10", res["V10_fig1_vs_fig9e"])
    print("V11", res["V11_kernel_algo4"])
    print("V12", res["V12_D2_counterexample"]["phi"], res["V12_D2_counterexample"]["D2_violated"])


if __name__ == "__main__":
    main()
