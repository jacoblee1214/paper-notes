"""toy 1: '기본 정책이 실패한 에피소드'만으로 평가할 때 정책을 바꾸지 않아도 나오는 성공률 (numpy, 수 초).

질문: 표 1은 기본 정책이 실패한 에피소드에서만 성공률을 재고, 기본 정책 행은 정의상 0.0입니다.
증강이 전혀 효과가 없는 정책(같은 데이터로 시드만 바꿔 다시 학습한 정책)을 같은 실패 에피소드에서 다시 평가하면
성공률이 얼마나 나오는지, 그리고 표 1과 표 5를 합쳐 얻은 '기존 성공 에피소드 유지율'(약 79–83%, recompute V4)
범위에서 이 null 값이 표 1의 15.8–22.8%와 어떻게 견주어지는지 봅니다.

모형 (가정):
- 에피소드 i의 성공 확률 p_i: logit p_i = mu_g + tau * z_i, z_i ~ N(0, 1). 집단 g는 ID 134개·OOD 66개(시드당, recompute V3).
  mu_g는 집단 평균 성공률이 표 5 기본 정책(ID 52.2%, OOD 36.9%)이 되게 맞춥니다.
- 다시 학습한 null 정책: logit p'_i = logit p_i + sigma * e_i, e_i ~ N(0, 1) (시드 사이 에피소드별 변화).
  평균 성공률이 그대로가 되게 집단마다 절편을 다시 맞춥니다. 즉 증강 효과는 0입니다.
- 기본 정책을 한 번 평가해 실패 집합 F를 정하고, null 정책 3 시드를 같은 에피소드에서 한 번씩 평가해 평균합니다(표 1 방식).
실행: python3 analysis/toy_selection.py → analysis/toy_selection_results.json
"""
import json
from pathlib import Path

import numpy as np

SEED = 0
REPS = 2000          # 반복(가상의 논문 실험) 수
N_ID, N_OOD = 134, 66
BASE = {"ID": 0.522, "OOD": 0.369}
TAUS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
SIGMAS = [0.0, 0.5, 1.0, 2.0]
N_SEEDS = 3
OUT = Path(__file__).with_name("toy_selection_results.json")

rng = np.random.default_rng(SEED)
sig = lambda x: 1 / (1 + np.exp(-x))


def fit_mu(target, tau, sigma_extra=0.0, n=200_000):
    """평균 sigmoid(mu + sqrt(tau^2+sigma^2) z) = target 이 되는 mu (이분법, 고정 표본)."""
    z = np.random.default_rng(123).standard_normal(n)
    s = np.sqrt(tau ** 2 + sigma_extra ** 2)
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sig(mid + s * z).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


rows = []
for tau in TAUS:
    for sigma in SIGMAS:
        mu = {g: fit_mu(BASE[g], tau) for g in BASE}
        mu2 = {g: fit_mu(BASE[g], tau, sigma) for g in BASE}  # null 정책 절편(평균 유지)
        acc = {"fail_ID": [], "fail_OOD": [], "fail_all": [], "retain": [], "overall": [], "base_overall": []}
        for _ in range(REPS):
            out = {}
            fails, succ_fail, succ_keep, n_base_succ = {}, {}, {}, {}
            tot_base, tot_null = 0.0, 0.0
            for g, n in (("ID", N_ID), ("OOD", N_OOD)):
                z = rng.standard_normal(n)
                lp = mu[g] + tau * z
                base_succ = rng.random(n) < sig(lp)
                tot_base += base_succ.sum()
                F = ~base_succ
                rates_F, rates_S, rates_all = [], [], []
                for _s in range(N_SEEDS):
                    lp2 = (lp - mu[g]) + mu2[g] + sigma * rng.standard_normal(n)
                    null_succ = rng.random(n) < sig(lp2)
                    rates_all.append(null_succ.mean())
                    rates_F.append(null_succ[F].sum())
                    rates_S.append(null_succ[base_succ].sum())
                fails[g] = F.sum()
                succ_fail[g] = np.mean(rates_F)
                succ_keep[g] = np.mean(rates_S)
                n_base_succ[g] = base_succ.sum()
                tot_null += np.mean(rates_all) * n
            if fails["ID"] == 0 or fails["OOD"] == 0:
                continue
            acc["fail_ID"].append(succ_fail["ID"] / fails["ID"])
            acc["fail_OOD"].append(succ_fail["OOD"] / fails["OOD"])
            acc["fail_all"].append((succ_fail["ID"] + succ_fail["OOD"]) / (fails["ID"] + fails["OOD"]))
            acc["retain"].append((succ_keep["ID"] + succ_keep["OOD"]) / (n_base_succ["ID"] + n_base_succ["OOD"]))
            acc["overall"].append(tot_null / (N_ID + N_OOD))
            acc["base_overall"].append(tot_base / (N_ID + N_OOD))
        r = {"tau": tau, "sigma": sigma}
        for k, v in acc.items():
            v = np.asarray(v)
            r[k] = round(100 * float(v.mean()), 1)
            r[k + "_p05_p95"] = [round(100 * float(np.percentile(v, 5)), 1), round(100 * float(np.percentile(v, 95)), 1)]
        rows.append(r)

# 표에서 나온 유지율 범위(79–83%)에 드는 null 설정
band = [r for r in rows if 76.0 <= r["retain"] <= 86.0]
m0 = 0.472
res = {
    "seed": SEED, "reps": REPS, "n_seeds_per_method": N_SEEDS, "n_ID": N_ID, "n_OOD": N_OOD,
    "base_rates": BASE, "taus": TAUS, "sigmas": SIGMAS,
    "assumptions": [
        "에피소드별 성공 확률이 로짓 정규 분포를 따르고, 다시 학습하면 에피소드별 로짓이 sigma만큼 흔들린다고 가정했습니다.",
        "null 정책의 평균 성공률은 기본 정책과 같게 맞췄습니다(증강 효과 0).",
        "표 1의 실패 에피소드는 기본 정책 한 번의 평가에서 실패한 에피소드라고 가정했습니다.",
    ],
    "identity": "평균 성공률이 m으로 같고 기존 성공 유지율이 r이면 실패 집합 성공률 = m(1-r)/(1-m)",
    "identity_values_m_0.472": {f"{r:.2f}": round(100 * m0 * (1 - r) / (1 - m0), 1) for r in (0.794, 0.798, 0.827)},
    "table1_reported_fail_avg": {"MimicGen": 15.8, "VACE": 16.4, "Pose6DAug": 22.8},
    "table_implied_retain": {"MimicGen": 79.8, "VACE": 82.7, "Pose6DAug": 79.4},
    "rows": rows,
    "rows_in_retain_band_76_86": band,
}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for r in rows:
    print(r["tau"], r["sigma"], "fail_all", r["fail_all"], r["fail_all_p05_p95"], "retain", r["retain"], "OOD", r["fail_OOD"], "ID", r["fail_ID"])
