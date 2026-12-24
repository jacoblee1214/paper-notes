"""CPU toy: 1차원 공받기 게임에서 반사실 Shapley 귀속(정확, RECURSIVE-ϕ, FLAT-ϕ)과 단순 기준선 비교.

환경 (논문 실험 1의 sim-to-sim 구성을 작게 흉내 냄)
  - 칸 0..W-1, 패들 p, 공 목표 g. 한 창(window)은 PER걸음이고 창 끝에서 p == g면 +1, 아니면 -1.
  - 정책: 관측이 있으면 목표 쪽으로 한 칸(sign(g - p)), 블랙아웃이면 가만히(0). 결정적.
  - 세계 모델 M_wm = 블랙아웃 없는 같은 시뮬레이터. 실제 M_env = 정해진 시점에 관측이 0이 되는 시뮬레이터
    (선택적으로 보상 보너스 같은 '도움이 되는' 오류도 넣음).
  - mode="diverge": 다음 목표 G[k+1] + 3·(지금까지 놓친 수), 상태 (p, g, 놓친 수). 놓친 뒤 궤적이 영영 갈라짐(E1 기본).
    mode="score": 다음 목표 G[k+1], 상태 (p, g, 놓친 수). 물리는 다시 합쳐지지만 점수가 상태에 있어(Pong 화면의 점수처럼)
      점수 결과가 바뀐 반사실은 관측 궤적으로 돌아오지 못함.
    mode="merge": 다음 목표 G[k+1], 상태 (p, g). 놓쳐도 다시 같은 궤적으로 합쳐짐(보상이 더해지는 게임에 가까움).
  - 반사실 롤아웃은 알고리즘 2(C TF S IM)대로: z_t = 0이고 상태가 관측 궤적과 같으면 관측 전이를 재사용,
    아니면 세계 모델로 한 걸음. 실제 환경은 반사실에서 다시 부르지 않는다.

실험
  E1 길이 T ∈ {128, 512, 2048}, 블랙아웃 |P| = 10 (균등 무작위), 갭이 0이 아닌 궤적 10개씩.
     방법: RECURSIVE-ϕ(B = 2, M = 100, ε = 1e-9), FLAT-ϕ(커널 중요도 표본, 예산 {100, 300, 1000, 3000}, 연합 시드 2개),
     예측 오차 순위(블랙아웃 시점은 오차가 모두 같아 무작위 동점 처리), 하나씩 고치기(LOO, |P|번),
     예측 오차로 블랙아웃 시점만 남긴 뒤 정확 Shapley(2^|P|번).
     점수: 논문과 같이 top-K를 주입 집합에서 빼고 실제 환경을 다시 돌려 깨끗한 보상이 나오면 성공.
     K는 방법과 무관하게 주입 집합의 부분집합 전수로 구한 최소 수리 집합 크기.
  E2 상호작용: AND(둘 다 있어야 놓침), OR(하나만 있어도 놓침), 순서 비대칭(같은 오류 둘, diverge 대 exo),
     부호 상쇄(놓침 -2와 보상 보너스 +2가 한 블록), 절댓값 변형(Remark E.7)으로 되살아나는지.
실행: python3 analysis/toy_recursive_phi.py  → analysis/toy_recursive_phi_results.json (numpy, 약 30–60초, 프로세스 하나)
"""
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_recursive_phi_results.json"
W, PER, SHIFT = 13, 6, 3
SEED = 20261224


# ---------------------------------------------------------------- 환경
class Game:
    def __init__(self, T, G, mode, blackout, bonus=None, p0=6):
        self.T, self.G, self.mode, self.p0 = T, np.asarray(G, int), mode, p0
        self.blackout = np.zeros(T, bool)
        self.blackout[list(blackout)] = True
        self.bonus = np.zeros(T)
        for t, v in (bonus or {}).items():
            self.bonus[t] = v
        self.obs = self._real(self.blackout[None, :], self.bonus, record=True)

    def next_target(self, k, g, m):
        if self.mode == "diverge":
            return (self.G[k + 1] + SHIFT * m) % W
        return np.broadcast_to(self.G[k + 1], g.shape).copy()

    def _real(self, blk, bonus, record=False):
        """실제 환경을 묶음으로 돌린다. blk: (n, T) 블랙아웃 마스크."""
        n = blk.shape[0]
        p = np.full(n, self.p0)
        g = np.full(n, self.G[0])
        m = np.zeros(n, int)
        ret = np.zeros(n)
        if record:
            P_, G_, M_, R_ = [np.zeros(self.T + 1, int) for _ in range(3)] + [np.zeros(self.T)]
        for t in range(self.T):
            if record:
                P_[t], G_[t], M_[t] = p[0], g[0], m[0]
            a = np.where(blk[:, t], 0, np.sign(g - p))
            p = np.clip(p + a, 0, W - 1)
            r = np.full(n, bonus[t])
            if (t + 1) % PER == 0:
                hit = p == g
                r = r + np.where(hit, 1.0, -1.0)
                m = m + (~hit)
                g = self.next_target(t // PER, g, m)
            ret += r
            if record:
                R_[t] = r[0]
        if record:
            P_[self.T], G_[self.T], M_[self.T] = p[0], g[0], m[0]
            self.Y = float(ret[0])
            return {"p": P_, "g": G_, "m": M_, "r": R_, "cum": np.concatenate([[0.0], np.cumsum(R_)])}
        return ret

    def real_returns(self, blackout_sets):
        blk = np.zeros((len(blackout_sets), self.T), bool)
        for i, s in enumerate(blackout_sets):
            blk[i, list(s)] = True
        return self._real(blk, self.bonus)

    def clean_return(self):
        return float(self._real(np.zeros((1, self.T), bool), np.zeros(self.T))[0])

    def counterfactual(self, Z):
        """알고리즘 2. Z: (n, T) bool, True = 그 시점은 세계 모델. 반환: 반사실 보상 Y^z."""
        Z = np.asarray(Z, bool)
        n = Z.shape[0]
        o = self.obs
        any_z = Z.any(axis=0)
        if not any_z.any():
            return np.full(n, self.Y)
        t0 = int(np.argmax(any_z))
        p = np.full(n, o["p"][t0])
        g = np.full(n, o["g"][t0])
        m = np.full(n, o["m"][t0])
        ret = np.full(n, o["cum"][t0])
        for t in range(t0, self.T):
            on = (~Z[:, t]) & (p == o["p"][t]) & (g == o["g"][t])
            if self.mode != "merge":
                on &= m == o["m"][t]
            if on.all() and not any_z[t:].any():
                ret += o["cum"][self.T] - o["cum"][t]
                break
            a = np.sign(g - p)  # 세계 모델: 블랙아웃 없음, 보너스 없음
            pw = np.clip(p + a, 0, W - 1)
            rw = np.zeros(n)
            mw, gw = m, g
            if (t + 1) % PER == 0:
                hit = pw == g
                rw = np.where(hit, 1.0, -1.0)
                mw = m + (~hit)
                gw = self.next_target(t // PER, g, mw)
            p = np.where(on, o["p"][t + 1], pw)
            g = np.where(on, o["g"][t + 1], gw)
            m = np.where(on, o["m"][t + 1], mw)
            ret += np.where(on, o["r"][t], rw)
        return ret

    def f(self, Z):
        return self.Y - self.counterfactual(Z)


# ---------------------------------------------------------------- Shapley 추정
def exact_phi(fvals, masks):
    with np.errstate(divide="ignore"):
        return _exact_phi(fvals, masks)


def _exact_phi(fvals, masks):
    n = masks.shape[1]
    k = masks.sum(1)
    phi = np.zeros(n)
    for i in range(n):
        w = np.where(masks[:, i] == 1,
                     1.0 / (n * np.array([math.comb(n - 1, int(kk) - 1) if kk >= 1 else 1 for kk in k])),
                     -1.0 / (n * np.array([math.comb(n - 1, int(kk)) for kk in k])))
        w[(masks[:, i] == 0) & (k == n)] = 0.0
        phi[i] = (w * fvals).sum()
    return phi


def all_masks(n):
    return np.array(list(itertools.product((0, 1), repeat=n)), int)


def is_sample(n, M, rng):
    """커널 중요도 표본: 크기 k ~ q(k) ∝ 1/(k(n-k)), 1 ≤ k ≤ n-1, 그 크기에서 균등 부분집합. 마지막 하나는 전체 연합."""
    ks = np.arange(1, n)
    q = 1.0 / (ks * (n - ks))
    c = q.sum()
    q = q / c
    k = rng.choice(ks, size=M - 1, p=q)
    masks = np.zeros((M, n), int)
    for j, kk in enumerate(k):
        masks[j, rng.choice(n, kk, replace=False)] = 1
    masks[M - 1] = 1
    return masks, c


def is_phi(fvals, masks, c):
    n = masks.shape[1]
    f_full = fvals[-1]
    fs, ms = fvals[:-1], masks[:-1]
    k = ms.sum(1)
    w = np.where(ms == 1, c * (n - k)[:, None], -c * k[:, None])
    return f_full / n + (w * fs[:, None]).mean(0)


def recursive_phi(game, M=100, B=2, eps=1e-9, rng=None, absval=False):
    T = game.T
    active = np.ones(T, bool)
    phi = np.zeros(T)
    total, rounds = 0, []
    R = math.ceil(math.log(T, B) - 1e-12)
    for r in range(R):
        N = min(B ** (r + 1), T)
        bd = (np.arange(N + 1) * T) // N
        blocks = [j for j in range(N) if active[bd[j]:bd[j + 1]].any()]
        n = len(blocks)
        if n == 0:
            break
        if 2 ** n <= M:
            masks, c = all_masks(n), None
        else:
            masks, c = is_sample(n, M, rng)
        Z = np.zeros((len(masks), T), bool)
        for i, j in enumerate(blocks):
            Z[:, bd[j]:bd[j + 1]] = masks[:, i:i + 1].astype(bool)
        fv = game.f(Z)
        if absval:
            fv = np.abs(fv)
        total += len(masks)
        Phi = exact_phi(fv, masks) if c is None else is_phi(fv, masks, c)
        rounds.append({"N": N, "active_blocks": n, "coalitions": len(masks), "exact": c is None})
        phi[:] = 0.0
        for i, j in enumerate(blocks):
            size = bd[j + 1] - bd[j]
            phi[bd[j]:bd[j + 1]] = Phi[i] / size
            if abs(Phi[i]) / size < eps:
                active[bd[j]:bd[j + 1]] = False
                phi[bd[j]:bd[j + 1]] = 0.0
        if N >= T:
            break
    return phi, total, rounds


def flat_phi(game, M, rng):
    masks, c = is_sample(game.T, M, rng)
    return is_phi(game.f(masks.astype(bool)), masks, c)


# ---------------------------------------------------------------- 점수
def ranking(scores, rng):
    jitter = rng.random(len(scores)) * 1e-12
    return np.lexsort((jitter, -np.abs(scores)))


def topk_repairs(game, order, K, P, clean):
    top = set(int(t) for t in order[:K])
    rest = [t for t in P if t not in top]
    return bool(abs(game.real_returns([rest])[0] - clean) < 1e-9)


def minimal_repair(game, P, clean):
    subsets = [s for k in range(len(P) + 1) for s in itertools.combinations(P, k)]
    rets = game.real_returns([[t for t in P if t not in s] for s in subsets])
    for s, y in zip(subsets, rets):
        if abs(y - clean) < 1e-9:
            return len(s), list(s)
    return None, None


# ---------------------------------------------------------------- E1
def e1(rng):
    out = {}
    for T in (128, 512, 2048, 8192):
        rows, tries = [], 0
        while len(rows) < 10 and tries < 400:
            tries += 1
            G = rng.integers(0, W, size=T // PER + 2)
            P = sorted(rng.choice(T, 10, replace=False).tolist())
            game = Game(T, G, "diverge", P)
            clean = game.clean_return()
            if abs(game.Y - clean) < 1e-9:
                continue
            K, Smin = minimal_repair(game, P, clean)
            # 정확 Shapley: 블랙아웃 시점만 플레이어 (그 밖 시점은 정확히 영 플레이어)
            masks = all_masks(len(P))
            Z = np.zeros((len(masks), T), bool)
            Z[:, P] = masks.astype(bool)
            phi_inj = exact_phi(game.f(Z), masks)
            phi_exact = np.zeros(T)
            phi_exact[P] = phi_inj
            support = sorted(int(t) for t in np.flatnonzero(np.abs(phi_exact) > 1e-9))
            # RECURSIVE
            t1 = time.perf_counter()
            phi_r, n_r, rounds = recursive_phi(game, M=100, rng=rng)
            dt_r = time.perf_counter() - t1
            surv = sorted(int(t) for t in np.flatnonzero(np.abs(phi_r) > 0))
            rec_ok = topk_repairs(game, ranking(phi_r, rng), K, P, clean)
            # 예측 오차 순위: 블랙아웃 시점이 모두 같은 오차라 무작위 동점 처리
            pe_ok = np.mean([topk_repairs(game, np.array(rng.permutation(P)), K, P, clean) for _ in range(20)])
            # LOO (하나씩 고치기)
            Zl = np.zeros((len(P), T), bool)
            for i, t in enumerate(P):
                Zl[i, t] = True
            loo = np.zeros(T)
            loo[P] = game.f(Zl)
            loo_ok = topk_repairs(game, ranking(loo, rng), K, P, clean)
            ex_ok = topk_repairs(game, ranking(phi_exact, rng), K, P, clean)
            # FLAT: 예산 격자, 연합 시드 2개, 처음 회복한 예산
            flat = []
            for s in range(2):
                frng = np.random.default_rng(SEED + 1000 * T + 10 * len(rows) + s)
                first = None
                for Mf in (100, 300, 1000, 3000):
                    if topk_repairs(game, ranking(flat_phi(game, Mf, frng), frng), K, P, clean):
                        first = Mf
                        break
                flat.append(first)
            rows.append({"P": P, "gap": game.Y - clean, "K_min_repair": K, "min_repair_set": Smin,
                         "exact_support": support, "exact_phi_on_support": [round(float(phi_exact[t]), 3) for t in support],
                         "recursive_survivors": surv, "recursive_rollouts": n_r, "recursive_rounds": len(rounds),
                         "recursive_round_blocks": [r["active_blocks"] for r in rounds], "recursive_all_exact": all(r["exact"] for r in rounds),
                         "recursive_seconds": round(dt_r, 3),
                         "recursive_equals_exact_support": surv == support,
                         "max_abs_err_recursive_vs_exact": float(np.abs(phi_r - phi_exact).max()),
                         "repair": {"recursive": rec_ok, "exact_on_discrepant": ex_ok, "loo_fix_one": loo_ok,
                                    "pred_error_ties_random(20 draws mean)": float(pe_ok)},
                         "flat_first_budget_per_seed": flat})
        summ = {
            "n_traj": len(rows), "tries": tries,
            "recursive_rollouts_mean": float(np.mean([r["recursive_rollouts"] for r in rows])),
            "recursive_rollouts_range": [int(min(r["recursive_rollouts"] for r in rows)), int(max(r["recursive_rollouts"] for r in rows))],
            "support_size_range": [min(len(r["exact_support"]) for r in rows), max(len(r["exact_support"]) for r in rows)],
            "K_min_range": [min(r["K_min_repair"] for r in rows), max(r["K_min_repair"] for r in rows)],
            "recursive_equals_exact_support": sum(r["recursive_equals_exact_support"] for r in rows),
            "repair_rate": {k: float(np.mean([r["repair"][k] for r in rows])) for k in rows[0]["repair"]},
            "flat_recovered_by_budget": {str(Mf): float(np.mean([any(b is not None and b <= Mf for b in [x]) for r in rows for x in r["flat_first_budget_per_seed"]]))
                                         for Mf in (100, 300, 1000, 3000)},
            "exact_on_discrepant_rollouts": 2 ** 10, "loo_rollouts": 10, "loo_all_steps_rollouts": T,
            "traj_with_sampled_round": sum(not r["recursive_all_exact"] for r in rows),
            "traj_mixed_sign_support": sum(min(r["exact_phi_on_support"]) < 0 < max(r["exact_phi_on_support"]) for r in rows),
            "traj_min_repair_set_not_in_support": sum(not set(r["min_repair_set"]) <= set(r["exact_support"]) for r in rows),
        }
        out[f"T={T}"] = {"summary": summ, "rows": rows}
    return out


# ---------------------------------------------------------------- E2
def scenario(T, G, mode, P, bonus=None, absval=False, rng=None):
    game = Game(T, G, mode, P, bonus)
    clean = game.clean_return()
    players = sorted(set(P) | set((bonus or {}).keys()))
    masks = all_masks(len(players))
    Z = np.zeros((len(masks), T), bool)
    Z[:, players] = masks.astype(bool)
    fv = game.f(Z)
    phi = exact_phi(fv, masks)
    loo = []
    for t in players:
        z = np.zeros((1, T), bool)
        z[0, t] = True
        loo.append(float(game.f(z)[0]))
    pr, n_r, _ = recursive_phi(game, M=100, rng=rng)
    res = {"players": players, "gap": game.Y - clean, "exact_phi": [round(float(x), 3) for x in phi],
           "loo_fix_one": loo, "recursive_phi_on_players": [round(float(pr[t]), 3) for t in players], "recursive_rollouts": n_r,
           "f_by_mask": {"".join(map(str, mk)): float(v) for mk, v in zip(masks, fv)} if len(players) <= 3 else None}
    if absval:
        pa, n_a, _ = recursive_phi(game, M=100, rng=rng, absval=True)
        res["recursive_absval_phi_on_players"] = [round(float(pa[t]), 3) for t in players]
        res["recursive_absval_rollouts"] = n_a
    return res


def window_targets(n_win, specials, base_slack=4):
    """창 k의 목표를 정한다. 이전 목표에서 거리 = PER - slack. specials: {창: slack}."""
    G = [6]
    for k in range(1, n_win + 2):
        slack = specials.get(k, base_slack)
        dist = PER - slack
        prev = G[-1]
        g = prev + dist if prev + dist <= W - 1 else prev - dist
        G.append(g)
    return G


def e2(rng):
    n_win = 12
    T = n_win * PER
    out = {}
    # AND: 창 3의 여유 1, 블랙아웃 둘 (창 시작 두 걸음)
    G = window_targets(n_win, {3: 1})
    s3 = 3 * PER
    out["AND_slack1_two_blackouts"] = {m: scenario(T, G, m, [s3, s3 + 1], rng=rng) for m in ("merge", "score")}
    # OR: 창 3의 여유 0, 블랙아웃 둘
    G = window_targets(n_win, {3: 0})
    out["OR_slack0_two_blackouts"] = {m: scenario(T, G, m, [s3, s3 + 1], rng=rng) for m in ("merge", "score")}
    # 순서 비대칭: 창 2와 창 8, 같은 여유 0 블랙아웃
    G = window_targets(n_win, {2: 0, 8: 0})
    out["ORDER_two_identical_errors"] = {m: scenario(T, G, m, [2 * PER, 8 * PER], rng=rng) for m in ("merge", "score")}
    # 부호 상쇄: 창 3 블랙아웃(놓침 -2)과 같은 반쪽의 보상 보너스 +2(시간상 앞), 창 10 블랙아웃(-2)
    G = window_targets(n_win, {3: 0, 10: 0})
    out["CANCEL_same_block"] = {m: scenario(T, G, m, [3 * PER, 10 * PER], bonus={3 * PER - 4: 2.0}, absval=True, rng=rng)
                                for m in ("merge", "score")}
    # 상쇄 거리 의존: T = 256, 블랙아웃 A(여유 0) 앞 d걸음에 보너스 +2, 블랙아웃 C는 반대쪽 반
    n_w = 256 // PER
    T2 = n_w * PER
    lost = {}
    for d in (1, 4, 16, 64):
        hits, hits_abs, n = 0, 0, 0
        for trial in range(20):
            wa = int(rng.integers(8, n_w // 2 - 2))
            wc = int(rng.integers(n_w // 2 + 2, n_w - 2))
            G = window_targets(n_w, {wa: 0, wc: 0})
            a_t, c_t = wa * PER, wc * PER
            b_t = a_t - d
            if b_t < 0:
                continue
            game = Game(T2, G, "merge", [a_t, c_t], {b_t: 2.0})
            pr, _, _ = recursive_phi(game, M=100, rng=rng)
            pa, _, _ = recursive_phi(game, M=100, rng=rng, absval=True)
            n += 1
            hits += abs(pr[a_t]) == 0
            hits_abs += (abs(pr[a_t]) == 0) and (abs(pa[a_t]) == 0)
        lost[f"d={d}"] = {"trials": n, "A_pruned_frac": hits / n, "A_pruned_even_with_abs_union_frac": hits_abs / n}
    out["CANCEL_distance_sweep_T"] = T2
    out["CANCEL_distance_sweep"] = lost
    return out


# ---------------------------------------------------------------- E3 (K sweep, merge mode; truth = exact Shapley over the planted steps)
def e3(rng):
    T = 2048
    n_w = T // PER
    out = {"T": T, "mode": "merge"}
    for M in (100, 2000):
        for K in (1, 2, 3, 4, 5):
            rows = []
            for trial in range(5):
                wins = sorted(rng.choice(np.arange(2, n_w - 2), K, replace=False).tolist())
                G = window_targets(n_w, {w: 0 for w in wins})
                P = [w * PER for w in wins]
                game = Game(T, G, "merge", P)
                masks = all_masks(K)
                Zt = np.zeros((len(masks), T), bool)
                Zt[:, P] = masks.astype(bool)
                truth = np.zeros(T)
                truth[P] = exact_phi(game.f(Zt), masks)
                phi, n_r, rounds = recursive_phi(game, M=M, rng=rng)
                surv = set(int(t) for t in np.flatnonzero(np.abs(phi) > 0))
                rows.append({"rollouts": n_r, "max_abs_err": float(np.abs(phi - truth).max()),
                             "support_exact": surv == set(int(t) for t in np.flatnonzero(np.abs(truth) > 1e-9)), "sampled_rounds": sum(not r["exact"] for r in rounds),
                             "max_active_blocks": max(r["active_blocks"] for r in rounds)})
            out[f"M={M},K={K}"] = {"rollouts_mean": float(np.mean([r["rollouts"] for r in rows])),
                                   "rollouts_range": [min(r["rollouts"] for r in rows), max(r["rollouts"] for r in rows)],
                                   "support_exact_frac": float(np.mean([r["support_exact"] for r in rows])),
                                   "max_abs_err_max": float(max(r["max_abs_err"] for r in rows)),
                                   "sampled_rounds_mean": float(np.mean([r["sampled_rounds"] for r in rows])),
                                   "max_active_blocks": int(max(r["max_active_blocks"] for r in rows)),
                                   "bound_4^K_x_rounds": int(4 ** K * math.ceil(math.log2(T)))}
    return out


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "env": {"W": W, "PER": PER, "SHIFT_after_miss": SHIFT, "policy": "sign(g - p), 블랙아웃이면 0"},
           "E1": e1(rng), "E2": e2(rng), "E3": e3(rng)}
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    for T, v in res["E1"].items():
        print(T, json.dumps(v["summary"], ensure_ascii=False))
    for k, v in res["E2"].items():
        print(k, json.dumps(v, ensure_ascii=False)[:600])
    for k, v in res["E3"].items():
        print("E3", k, v)
    print("seconds", res["seconds"])


if __name__ == "__main__":
    main()
