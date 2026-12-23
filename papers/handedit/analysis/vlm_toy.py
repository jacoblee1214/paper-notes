"""CPU toy 2: VLM 판정처럼 거친 1–5 정수 점수를 최솟값으로 묶고 sqrt(SC*PQ)로 합칠 때 모델 순위가 얼마나 흔들리는지 본다.

설정(논문 부록 C.1의 식 9–13과 공식 코드 vlm.py의 집계를 따름)
- 모델 11개. 모델마다 잠재 수준 mu(SC용), nu(PQ용)를 두고, 표 4(Hand-only)의 SC·PQ 평균이 나오도록 이분법으로 맞춘다.
- 이미지 i의 참 하위 점수 = 잠재 수준 + 이미지 편차(sd 0.8) + 하위 항목 편차(sd 0.5).
- 판정 한 번 = 참 하위 점수 + 판정 잡음(sd sigma_j)을 반올림해 1–5로 자른다. SC = (min - 1)/4, PQ도 같음.
- 같은 이미지를 다시 판정(잡음만 새로 뽑음)하거나, 이미지를 새로 뽑아(n=1000: 논문 4.1절 '1K images', n=130: 부록 F 사람 평가의
  편집기·트랙당 출력 수) 순위가 얼마나 같은지 Kendall tau로 잰다.
- 덧붙여 코드 summary.py처럼 지표별로 결측을 따로 빼고 평균을 내면 VLM 평균이 sqrt(평균 SC * 평균 PQ)를 넘을 수 있는지 본다.
출력: analysis/vlm_toy_results.json
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 7
MODELS = ["GPT-Image-2", "Nano-Banana-2", "GPT-Image-1.5", "Seedream-4.5", "Flux-2-Pro", "Hunyuan-Image-3.0",
          "Nano-Banana", "Qwen-Image-Edit-2511", "Flux-Kontext-Max", "Omnigen2", "FireRed-Image-Edit-1.1"]
SC_T = [0.785, 0.762, 0.862, 0.568, 0.729, 0.762, 0.463, 0.435, 0.357, 0.538, 0.228]
PQ_T = [0.590, 0.669, 0.698, 0.662, 0.654, 0.602, 0.521, 0.694, 0.598, 0.512, 0.754]
VLM_T = [0.663, 0.692, 0.765, 0.570, 0.672, 0.662, 0.432, 0.472, 0.363, 0.471, 0.292]
SD_IMG, SD_SUB = 0.8, 0.5
# 표 4에서 VLM 차이가 0.01 이하인 쌍: GPT-Image-2(0.663)–Hunyuan(0.662), Qwen(0.472)–Omnigen2(0.471),
# 그리고 Flux-2-Pro(0.672)–GPT-Image-2(0.663)
CLOSE_PAIRS = [(0, 5), (7, 9), (4, 0)]
TABLE_RATIO = [round(v / (a * b) ** 0.5, 3) for v, a, b in zip(VLM_T, SC_T, PQ_T)]
SIGMAS = [0.0, 0.4, 0.8]
N_CAL = 6000
R_REJUDGE = 30
R_RESAMPLE = 30


def judge(true_sub: np.ndarray, sigma: float, rng) -> np.ndarray:
    noisy = true_sub + (rng.normal(0, sigma, true_sub.shape) if sigma > 0 else 0)
    r = np.clip(np.rint(noisy), 1, 5)
    return (r.min(axis=-1) - 1) / 4


def draw_true(level: float, n: int, k: int, rng) -> np.ndarray:
    return level + rng.normal(0, SD_IMG, (n, 1)) + rng.normal(0, SD_SUB, (n, k))


def calibrate(target: float, k: int, sigma: float, seed: int) -> float:
    lo, hi = 0.0, 9.0
    for _ in range(40):
        mid = (lo + hi) / 2
        rng = np.random.default_rng(seed)  # 같은 난수로 비교(단조성 확보)
        v = judge(draw_true(mid, N_CAL, k, rng), sigma, rng).mean()
        lo, hi = (mid, hi) if v < target else (lo, mid)
    return (lo + hi) / 2


def main():
    t0 = time.time()
    out = {"seed": SEED, "sd_img": SD_IMG, "sd_sub": SD_SUB, "sigmas": SIGMAS, "n_cal": N_CAL,
           "r_rejudge": R_REJUDGE, "r_resample": R_RESAMPLE, "by_sigma": {}}
    true_rank = np.argsort(np.argsort(-np.array(VLM_T)))
    for sigma in SIGMAS:
        mu = [calibrate(t, 4, sigma, 100 + i) for i, t in enumerate(SC_T)]
        nu = [calibrate(t, 3, sigma, 200 + i) for i, t in enumerate(PQ_T)]
        res = {"mu": [round(x, 3) for x in mu], "nu": [round(x, 3) for x in nu]}
        rng = np.random.default_rng(SEED + int(sigma * 10))
        for n in [1000, 130]:
            # (가) 같은 이미지를 R번 다시 판정
            sc_true = [draw_true(mu[m], n, 4, rng) for m in range(11)]
            pq_true = [draw_true(nu[m], n, 3, rng) for m in range(11)]
            runs = []
            for _ in range(R_REJUDGE):
                v = [np.sqrt(judge(sc_true[m], sigma, rng) * judge(pq_true[m], sigma, rng)).mean() for m in range(11)]
                runs.append(v)
            runs = np.array(runs)
            taus = [stats.kendalltau(runs[0], runs[r]).statistic for r in range(1, R_REJUDGE)]
            top1 = np.bincount(runs.argmax(axis=1), minlength=11) / R_REJUDGE
            # (나) 이미지도 새로 뽑기
            runs2 = []
            for _ in range(R_RESAMPLE):
                v = [np.sqrt(judge(draw_true(mu[m], n, 4, rng), sigma, rng) *
                             judge(draw_true(nu[m], n, 3, rng), sigma, rng)).mean() for m in range(11)]
                runs2.append(v)
            runs2 = np.array(runs2)
            taus2 = [stats.kendalltau(runs2[0], runs2[r]).statistic for r in range(1, R_RESAMPLE)]
            top1b = np.bincount(runs2.argmax(axis=1), minlength=11) / R_RESAMPLE
            # 한 번 판정한 결과에서 인접 순위 쌍의 차이와 그 SD
            res[f"n{n}"] = {
                "rejudge_kendall_tau_mean": round(float(np.mean(taus)), 3),
                "rejudge_kendall_tau_min": round(float(np.min(taus)), 3),
                "rejudge_sd_of_model_mean": round(float(runs.std(axis=0).mean()), 4),
                "rejudge_top1_freq": {MODELS[i]: round(float(top1[i]), 2) for i in range(11) if top1[i] > 0},
                "resample_kendall_tau_mean": round(float(np.mean(taus2)), 3),
                "resample_kendall_tau_min": round(float(np.min(taus2)), 3),
                "resample_sd_of_model_mean": round(float(runs2.std(axis=0).mean()), 4),
                "resample_top1_freq": {MODELS[i]: round(float(top1b[i]), 2) for i in range(11) if top1b[i] > 0},
                "simulated_vlm_mean": [round(float(x), 3) for x in runs2.mean(axis=0)],
                "kendall_vs_table_vlm": round(float(stats.kendalltau(runs2.mean(axis=0), VLM_T).statistic), 3),
                "close_pair_swap_freq_resample": {
                    f"{MODELS[a]} vs {MODELS[b]} (table {VLM_T[a]} vs {VLM_T[b]})":
                        round(float(np.mean(np.sign(runs2[:, a] - runs2[:, b]) != np.sign(VLM_T[a] - VLM_T[b]))), 2)
                    for a, b in CLOSE_PAIRS},
                "simulated_ratio_vlm_over_sqrt_sc_pq": [round(float(x), 3) for x in
                    runs2.mean(axis=0) / np.sqrt(np.array(SC_T) * np.array(PQ_T))],
            }
        out["by_sigma"][str(sigma)] = res

    # 결측을 지표별로 따로 빼면 VLM 평균이 상한을 넘을 수 있는가 (의사 GT 행 SC 0.776, PQ 0.492 근처)
    sigma = 0.4
    mu_pg = calibrate(0.776, 4, sigma, 900)
    nu_pg = calibrate(0.492, 3, sigma, 901)
    rng = np.random.default_rng(SEED + 99)
    n = 20000
    sc = judge(draw_true(mu_pg, n, 4, rng), sigma, rng)
    pq = judge(draw_true(nu_pg, n, 3, rng), sigma, rng)
    vlm = np.sqrt(sc * pq)
    miss = {}
    full_ratio = float(vlm.mean() / np.sqrt(sc.mean() * pq.mean()))
    for frac in [0.0, 0.02, 0.05, 0.1, 0.2]:
        # PQ 응답이 빠진 이미지(파싱 실패 등)가 SC가 낮은 이미지에 몰렸다고 가정: SC는 전체 평균, PQ·VLM은 남은 이미지 평균
        k = int(frac * n)
        order = np.argsort(sc + rng.uniform(0, 1e-6, n))
        keep = np.ones(n, bool)
        keep[order[:k]] = False
        sc_m = sc.mean()
        pq_m = pq[keep].mean()
        vlm_m = vlm[keep].mean()
        miss[str(frac)] = {"SC_mean_all": round(float(sc_m), 3), "PQ_mean_kept": round(float(pq_m), 3),
                           "VLM_mean_kept": round(float(vlm_m), 3),
                           "ratio_VLM_over_sqrt": round(float(vlm_m / np.sqrt(sc_m * pq_m)), 4)}
    out["missing_mechanism"] = {"sigma": sigma, "n": n, "ratio_no_missing": round(full_ratio, 4), "by_frac": miss,
                                "paper_pseudo_gt_ratio": {"hand_only": 1.0083, "hand_arm": 1.049},
                                "paper_model_ratio_hand_only": TABLE_RATIO}
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(HERE, "vlm_toy_results.json"), "w"), ensure_ascii=False, indent=1)
    for s, r in out["by_sigma"].items():
        print("sigma", s, {k: {kk: r[k][kk] for kk in ["rejudge_kendall_tau_mean", "rejudge_kendall_tau_min", "rejudge_sd_of_model_mean",
                                                       "rejudge_top1_freq", "resample_kendall_tau_mean", "resample_top1_freq", "kendall_vs_table_vlm", "close_pair_swap_freq_resample", "simulated_ratio_vlm_over_sqrt_sc_pq"]}
                            for k in ["n1000", "n130"]})
    print("table ratio", TABLE_RATIO)
    print(json.dumps(out["missing_mechanism"]["by_frac"]))
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
