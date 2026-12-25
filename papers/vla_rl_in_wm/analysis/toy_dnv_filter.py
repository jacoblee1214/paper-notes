"""CPU toy: 환각 rollout과 잡음 있는 VLM 보상이 섞인 상상 환경에서 GRPO, 그리고 이중 잡음 검증(DNV)의 문턱.

논문(arXiv:2605.12334 v2) §3.2·부록 A.2·A.5를 작게 흉내 낸 우리 모형이다. 논문 수치를 재현하지 않는다.

- 정책: 전략 5개 위의 softmax(로짓). 전략마다 실제 성공 확률 p, 월드 모델(WM) 환각률 h(실제 실패가 성공처럼 그려질 확률),
  누락률 m(실제 성공이 실패처럼 그려질 확률)이 있다. 전략 2는 "WM을 속이는" 전략이다(p = 0.05, h = 0.6).
- VLM: 성공처럼 보이는 영상에 한 표당 q1 = 0.85, 실패처럼 보이는 영상에 q0 = 0.15로 성공 표를 준다. 5표 중 v표 이상이면 보상 1
  (논문 기본은 v = 4).
- DNV: 보상 1을 받은 rollout만 새 잡음으로 M번 다시 그려 VLM이 모두 성공이라 해야 남긴다. 환각은 같은 행동에서 비율 rho만큼
  "지속"(잡음을 바꿔도 다시 환각, WM의 체계적 오류)되고 나머지는 새로 h로 뽑는다(잡음 탓 환각). 표시된 rollout의 보상은 남은
  rollout의 평균으로 바꿔 이점 0으로 만들고, 한 묶음에서 2개보다 많이 표시되면 묶음을 버린다(부록 A.2). 보상이 모두 같은
  묶음도 버린다(부록 A.4).
- 학습: 묶음 크기 G = 8, step당 16묶음, 60 step, 로짓 SGD(학습률 2.0), 이점은 묶음 안 평균·표준편차로 정규화.
- 결과: 실제 성공률 sum(pi * p), 해킹 전략 확률, 보상 1 가운데 버린 비율, 버린 것 가운데 실제 성공 비율(편향의 반대쪽 비용),
  남긴 보상 1의 정밀도, 추가 WM 생성 수.

실행: python3 analysis/toy_dnv_filter.py → analysis/toy_dnv_filter_results.json (numpy, 단일 프로세스, 수십 초)
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_dnv_filter_results.json"
SEED = 20261225
N_SEEDS = 30
STEPS, GROUPS, G = 60, 16, 8
LR = 2.0
P = np.array([0.70, 0.40, 0.05, 0.10, 0.10])   # 실제 성공 확률
H = np.array([0.05, 0.05, 0.60, 0.10, 0.10])   # 환각률 (실제 실패 -> 성공처럼 보임)
MISS = np.array([0.10, 0.10, 0.10, 0.10, 0.10])  # 누락률 (실제 성공 -> 실패처럼 보임)
PI0 = np.array([0.15, 0.35, 0.15, 0.175, 0.175])
Q1, Q0, VOTES = 0.85, 0.15, 5
NAMES = ["정답 전략", "보통 전략", "WM 속이기", "실패 A", "실패 B"]


def vlm(looks, v, rng):
    """영상이 성공처럼 보이는지(looks)에 따라 5표를 뽑고 v표 이상이면 1."""
    q = np.where(looks, Q1, Q0)
    return (rng.binomial(VOTES, q) >= v).astype(float)


def run(v, M, rho, reward="vlm", cap=2, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.log(PI0)
    st = {"judged_pos": 0, "flagged": 0, "flagged_true": 0, "kept_pos": 0, "kept_pos_true": 0, "extra_gen": 0,
          "groups": 0, "groups_dropped_cap": 0, "groups_dropped_flat": 0, "rollouts": 0}
    for _ in range(STEPS):
        pi = np.exp(theta - theta.max())
        pi /= pi.sum()
        k = rng.choice(5, size=(GROUPS, G), p=pi)
        succ = rng.random((GROUPS, G)) < P[k]
        hall = (~succ) & (rng.random((GROUPS, G)) < H[k])
        looks = np.where(succ, rng.random((GROUPS, G)) >= MISS[k], hall)
        if reward == "oracle":
            r = succ.astype(float)
        else:
            r = vlm(looks, v, rng)
        st["rollouts"] += r.size
        flag = np.zeros_like(r, dtype=bool)
        if reward == "vlm" and M > 0:
            pos = r > 0
            st["judged_pos"] += int(pos.sum())
            ok = pos.copy()
            for _m in range(M):
                st["extra_gen"] += int(ok.sum())
                persist = hall & (rng.random((GROUPS, G)) < rho)
                re_h = (~succ) & (persist | (rng.random((GROUPS, G)) < H[k]))
                re_looks = np.where(succ, rng.random((GROUPS, G)) >= MISS[k], re_h)
                ok &= vlm(re_looks, v, rng) > 0
            flag = pos & ~ok
            st["flagged"] += int(flag.sum())
            st["flagged_true"] += int((flag & succ).sum())
        elif reward == "vlm":
            st["judged_pos"] += int((r > 0).sum())
        kept = (r > 0) & ~flag
        st["kept_pos"] += int(kept.sum())
        st["kept_pos_true"] += int((kept & succ).sum())
        grad = np.zeros(5)
        n_used = 0
        for g in range(GROUPS):
            st["groups"] += 1
            nf = int(flag[g].sum())
            if nf > cap:
                st["groups_dropped_cap"] += 1
                continue
            rr = r[g].copy()
            if nf:
                rr[flag[g]] = rr[~flag[g]].mean()
            if rr.std() < 1e-9:
                st["groups_dropped_flat"] += 1
                continue
            adv = (rr - rr.mean()) / rr.std()
            onehot = np.eye(5)[k[g]]
            grad += (adv[:, None] * (onehot - pi[None, :])).sum(0)
            n_used += G
        if n_used:
            theta += LR * grad / n_used
    pi = np.exp(theta - theta.max())
    pi /= pi.sum()
    return float(pi @ P), float(pi[2]), st


def expected_reward(v, M, rho):
    """전략별 기대 보상(표시된 것은 0으로 셈, 묶음 효과 제외)과 실제 성공의 관계를 해석적으로 계산."""
    from math import comb
    acc1 = sum(comb(5, j) * Q1 ** j * (1 - Q1) ** (5 - j) for j in range(v, 6))
    acc0 = sum(comb(5, j) * Q0 ** j * (1 - Q0) ** (5 - j) for j in range(v, 6))
    out = []
    for p, h, m in zip(P, H, MISS):
        lk_s = 1 - m  # 실제 성공이 성공처럼 보일 확률
        # 실제 성공: 첫 판정, 재판정 M번 모두 통과 (재생성은 독립)
        a_s = lk_s * acc1 + (1 - lk_s) * acc0
        s_pass = a_s * a_s ** M
        # 실제 실패, 환각: 재생성에서 환각 유지 확률 rho + (1 - rho) h
        a_h = acc1
        h_keep = rho + (1 - rho) * h
        re_h = h_keep * acc1 + (1 - h_keep) * acc0
        f_h = h * a_h * re_h ** M
        # 실제 실패, 환각 없음: VLM 거짓 양성 뒤 재생성에서 새로 h
        re_n = h * acc1 + (1 - h) * acc0
        f_n = (1 - h) * acc0 * re_n ** M
        out.append(round(float(p * s_pass + (1 - p) * (f_h + f_n)), 4))
    return out


def summarize(vals):
    a = np.array(vals)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4),
            "se": round(float(a.std(ddof=1) / np.sqrt(len(a))), 4)}


def main():
    t0 = time.time()
    res = {"settings": {"seed_base": SEED, "n_seeds": N_SEEDS, "steps": STEPS, "groups_per_step": GROUPS, "G": G, "lr": LR,
                        "P_true": P.tolist(), "H_halluc": H.tolist(), "MISS": MISS.tolist(), "pi0": PI0.tolist(),
                        "strategies": NAMES, "q1": Q1, "q0": Q0, "votes": VOTES, "cap_flagged_per_group": 2,
                        "initial_true_success": round(float(PI0 @ P), 4)},
           "runs": {}, "expected_reward": {}}
    configs = [("oracle", 0, 0, 0.0)]
    for rho in [0.0, 0.5, 0.9]:
        for v in [3, 4, 5]:
            for M in [0, 1, 2]:
                configs.append(("vlm", v, M, rho))
    for reward, v, M, rho in configs:
        if reward == "vlm" and M == 0 and rho != 0.0:
            continue  # DNV가 없으면 rho는 영향이 없다
        key = "oracle" if reward == "oracle" else f"v={v}|M={M}|rho={rho}"
        succ, hack, agg = [], [], {}
        for s in range(N_SEEDS):
            a, b, st = run(v, M, rho, reward=reward, seed=SEED + s)
            succ.append(a)
            hack.append(b)
            for kk, vv in st.items():
                agg[kk] = agg.get(kk, 0) + vv
        row = {"final_true_success": summarize(succ), "final_pi_hack": summarize(hack)}
        if reward == "vlm":
            jp = max(agg["judged_pos"], 1)
            row.update({
                "discard_rate_of_positives": round(agg["flagged"] / jp, 4),
                "discarded_that_were_true_success": round(agg["flagged_true"] / max(agg["flagged"], 1), 4),
                "kept_positive_precision": round(agg["kept_pos_true"] / max(agg["kept_pos"], 1), 4),
                "first_pass_precision": round((agg["kept_pos_true"] + agg["flagged_true"]) / jp, 4),
                "extra_wm_generations_per_rollout": round(agg["extra_gen"] / agg["rollouts"], 4),
                "group_drop_cap_rate": round(agg["groups_dropped_cap"] / agg["groups"], 4),
                "group_drop_flat_rate": round(agg["groups_dropped_flat"] / agg["groups"], 4)})
            res["expected_reward"][key] = expected_reward(v, M, rho)
        res["runs"][key] = row
        print(f"{key:22s} 성공 {row['final_true_success']['mean']:.3f}±{row['final_true_success']['se']:.3f}  "
              f"해킹 {row['final_pi_hack']['mean']:.3f}  "
              + ("" if reward == "oracle" else
                 f"버림 {row['discard_rate_of_positives']:.3f} (실제 성공 {row['discarded_that_were_true_success']:.2f}) "
                 f"정밀도 {row['first_pass_precision']:.2f}->{row['kept_positive_precision']:.2f} "
                 f"추가생성 {row['extra_wm_generations_per_rollout']:.2f}  E[r] {res['expected_reward'][key]}"))
    # 논문 기본(v = 4, 재생성 1번)에서 환각 지속 비율 rho를 촘촘히 바꿔 DNV 없음(0.598 근처)과 만나는 곳을 찾는다
    base = res["runs"]["v=4|M=0|rho=0.0"]["final_true_success"]["mean"]
    cross = {}
    for rho in [0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        vals = [run(4, 1, rho, seed=SEED + 1000 + s)[0] for s in range(N_SEEDS)]
        cross[str(rho)] = summarize(vals)
        print(f"rho={rho}: v=4 M=1 성공 {cross[str(rho)]['mean']:.3f}±{cross[str(rho)]['se']:.3f} (DNV 없음 {base:.3f})")
    res["rho_sweep_v4_M1"] = {"no_dnv_v4": base, "rows": cross,
                              "note": "시드는 본 실험과 다르게 SEED+1000부터. DNV 없음 값은 본 실험(SEED부터)."}
    res["elapsed_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("elapsed", res["elapsed_sec"], "s")


if __name__ == "__main__":
    main()
