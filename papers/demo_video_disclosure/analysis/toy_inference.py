"""CPU toy: 이 논문의 설계(참가자 9,341명, 6개국, 참가자 단위 처치, 영상 16편 중 10편)에서 추론이 어떻게 달라지는지 본다.

T1 표준오차 군집 단위: 처치는 참가자 단위로 배정되고 한 사람이 영상 여러 편에 답한다. 영상 고정효과 회귀의 처치 계수에 대해
   (a) 관측 단위 강건 SE, (b) 참가자 군집, (c) 영상 군집(논문, 16군집, t(15)), (d) 나라 군집(6군집, t(5)), (e) 참가자·영상 이원 군집을
   귀무가설(효과 0)에서 반복해 5% 기각률과 SE 크기를 잰다. 시나리오: 참가자 상관 없음 / 참가자 상관 있음 / 참가자 상관 + 영상별 효과 이질성.
T2 참가자 고정효과와 참가자 단위 처치: 작은 예에서 설계 행렬 계수(rank)를 세어 식 (1)의 β1이 µ_i와 함께 식별되는지 확인한다.
T3 신호 탐지: 정확도가 50% 근처일 때 민감도 d′와 기준 c로 나누면 무엇이 보이는지, 기저율(CGI 1/3, 원격 조종 0.388)에서
   c만 바꿀 때 정확도가 어떻게 움직이는지 계산한다(논문 그림 2a·3a 판독 값의 d′, c는 recompute_results.json V10).

실행: python3 analysis/toy_inference.py  → analysis/toy_inference_results.json (numpy, scipy, 한 프로세스, 약 30–60초)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_inference_results.json"
SEED = 20261223
COUNTRY_N = [1550, 1732, 1528, 1528, 1493, 1510]
N = sum(COUNTRY_N)
J, M = 16, 10          # 진짜 영상 16편 중 참가자당 10편 (표 1 관측 93,410 = 10 x 9,341)
P0 = 0.46              # 표 1 환경 능력 대조 평균
REPS = 1000


def simulate(rng, sigma_u, tau, beta=0.0, sigma_v=0.12, sigma_c=0.03):
    country = np.repeat(np.arange(6), COUNTRY_N)
    T = (rng.random(N) < 0.5).astype(float)
    vids = np.argsort(rng.random((N, J)), axis=1)[:, :M]          # 참가자마다 16편 중 10편
    pid = np.repeat(np.arange(N), M)
    vid = vids.ravel()
    v = rng.normal(0, sigma_v, J)
    bj = rng.normal(0, tau, J) if tau > 0 else np.zeros(J)
    u = rng.normal(0, sigma_u, N) if sigma_u > 0 else np.zeros(N)
    cty = rng.normal(0, sigma_c, 6)
    p = P0 + v[vid] + u[pid] + cty[country[pid]] + (beta + bj[vid]) * T[pid]
    y = (rng.random(p.size) < np.clip(p, 0.02, 0.98)).astype(float)
    return y, T[pid], pid, vid, country[pid]


def estimate(y, t, pid, vid, cid):
    # 영상 고정효과: 영상 안에서 평균을 뺀다 (FWL)
    cnt = np.bincount(vid, minlength=J)
    ty = t - (np.bincount(vid, t, J) / cnt)[vid]
    yy = y - (np.bincount(vid, y, J) / cnt)[vid]
    sxx = ty @ ty
    b = (ty @ yy) / sxx
    e = yy - b * ty
    s = ty * e
    n = y.size

    def cr(g, G):
        sg = np.bincount(g, s, G)
        return (G / (G - 1)) * (sg @ sg) / sxx ** 2

    v_hc = (n / (n - J - 1)) * (s @ s) / sxx ** 2
    v_p = cr(pid, N)
    v_v = cr(vid, J)
    v_c = cr(cid, 6)
    v_2w = max(v_p + v_v - v_hc, v_p)
    return b, {"hc": v_hc, "participant": v_p, "video": v_v, "country": v_c, "twoway": v_2w}


DF = {"hc": None, "participant": None, "video": J - 1, "country": 5, "twoway": J - 1}


def reject(b, var, kind):
    z = abs(b) / np.sqrt(var)
    crit = stats.norm.ppf(0.975) if DF[kind] is None else stats.t.ppf(0.975, DF[kind])
    return z > crit


def t1():
    rng = np.random.default_rng(SEED)
    scen = {"no_person_corr": (0.0, 0.0), "person_corr_0.15": (0.15, 0.0), "person_corr_0.15_video_het_0.02": (0.15, 0.02)}
    out = {}
    for name, (su, tau) in scen.items():
        bs, rej, ses = [], {k: 0 for k in DF}, {k: [] for k in DF}
        for _ in range(REPS):
            y, t, pid, vid, cid = simulate(rng, su, tau)
            b, var = estimate(y, t, pid, vid, cid)
            bs.append(b)
            for k in DF:
                rej[k] += int(reject(b, var[k], k))
                ses[k].append(float(np.sqrt(var[k])))
        sd_b = float(np.std(bs))
        out[name] = {"sigma_u": su, "tau_video_effect": tau, "empirical_sd_beta": sd_b,
                     "icc_approx": su ** 2 / (P0 * (1 - P0)),
                     "reject_rate_5pct": {k: rej[k] / REPS for k in DF},
                     "mc_se_of_reject_rate_at_0.05": float(np.sqrt(0.05 * 0.95 / REPS)),
                     "mean_se": {k: float(np.mean(ses[k])) for k in DF},
                     "mean_se_over_empirical_sd": {k: float(np.mean(ses[k]) / sd_b) for k in DF}}
    return out


def t2():
    rng = np.random.default_rng(SEED + 1)
    n, j, m = 40, 6, 4
    T = (np.arange(n) % 2).astype(float)
    rows = []
    for i in range(n):
        for v in rng.choice(j, m, replace=False):
            rows.append((i, v))
    pid = np.array([r[0] for r in rows])
    vid = np.array([r[1] for r in rows])
    X_cols = {"const": np.ones(len(rows)), "T": T[pid]}
    P = np.eye(n)[pid][:, 1:]
    V = np.eye(j)[vid][:, 1:]
    X_full = np.column_stack([X_cols["const"], X_cols["T"], P, V])
    X_noT = np.column_stack([X_cols["const"], P, V])
    X_noP = np.column_stack([X_cols["const"], X_cols["T"], V])
    # 영상 종류 지시 I_j (영상 0, 1을 'CGI'로) 와 영상 FE
    I = np.isin(vid, [0, 1]).astype(float)
    X_I = np.column_stack([X_cols["const"], X_cols["T"], I, X_cols["T"] * I, V])
    X_I_noFE = np.column_stack([X_cols["const"], X_cols["T"], I, X_cols["T"] * I])
    r = np.linalg.matrix_rank
    return {"n_obs": len(rows), "cols_full": X_full.shape[1], "rank_full": int(r(X_full)), "rank_without_T": int(r(X_noT)),
            "cols_T_plus_videoFE": X_noP.shape[1], "rank_T_plus_videoFE": int(r(X_noP)),
            "eq2_cols_with_videoFE": X_I.shape[1], "eq2_rank_with_videoFE": int(r(X_I)),
            "eq2_cols_without_FE": X_I_noFE.shape[1], "eq2_rank_without_FE": int(r(X_I_noFE)),
            "reading": "rank_full == rank_without_T 이면 T는 참가자 고정효과에 흡수되어 식별되지 않는다. 식 (2)도 I_j가 영상 FE에 흡수된다"}


def t3():
    Phi = stats.norm.cdf
    cs = np.round(np.linspace(-1.5, 1.5, 61), 3)
    res = {}
    for label, pi_signal in (("visual_cgi_share_1_3", 1 / 3), ("behavioral_teleop_share_0_388", 0.388)):
        curves = {}
        for d in (0.0, 0.24, 0.32, 0.44, 0.59, 1.0):
            acc = pi_signal * Phi(d / 2 - cs) + (1 - pi_signal) * (1 - Phi(-d / 2 - cs))
            curves[str(d)] = {"acc": acc.round(4).tolist(), "best_c": float(cs[np.argmax(acc)]), "best_acc": float(acc.max()),
                              "acc_c0": float(pi_signal * Phi(d / 2) + (1 - pi_signal) * (1 - Phi(-d / 2)))}
        res[label] = {"pi_signal": pi_signal, "c_grid": cs.tolist(), "curves": curves,
                      "always_majority_acc": max(pi_signal, 1 - pi_signal)}
    # 논문 판독 값 (d', c)에서의 정확도와 같은 d'로 c만 0 또는 최적으로 옮긴 정확도
    rec = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))["V10_sdt"]
    pts = {}
    for k, pi_s in (("visual_control", 1 / 3), ("visual_treatment", 1 / 3), ("behav_control", 0.388), ("behav_treatment", 0.388)):
        d, c = rec[k]["d_prime"], rec[k]["c"]
        acc = pi_s * Phi(d / 2 - c) + (1 - pi_s) * (1 - Phi(-d / 2 - c))
        grid = pi_s * Phi(d / 2 - cs) + (1 - pi_s) * (1 - Phi(-d / 2 - cs))
        pts[k] = {"d_prime": d, "c": c, "acc_model": float(acc), "acc_c0": float(pi_s * Phi(d / 2) + (1 - pi_s) * (1 - Phi(-d / 2))),
                  "acc_best_c": float(grid.max()), "best_c": float(cs[np.argmax(grid)])}
    res["paper_points"] = pts
    return res


def main():
    t0 = time.time()
    out = {"seed": SEED, "reps_T1": REPS, "design": {"N": N, "countries": COUNTRY_N, "videos": J, "per_person": M, "p0": P0},
           "T1_cluster_se": t1()}
    out["T1_seconds"] = round(time.time() - t0, 1)
    out["T2_fe_identification"] = t2()
    out["T3_sdt"] = t3()
    out["total_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out["T1_cluster_se"].items():
        print(k, {a: round(b, 3) for a, b in v["reject_rate_5pct"].items()}, "SE/SD", {a: round(b, 2) for a, b in v["mean_se_over_empirical_sd"].items()}, round(v["empirical_sd_beta"], 5))
    print(out["T2_fe_identification"])
    for k, v in out["T3_sdt"]["paper_points"].items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    print("seconds", out["total_seconds"])


if __name__ == "__main__":
    main()
