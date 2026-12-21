"""CPU toy: '전역 탐색'과 '영역 지정(VLM 점) + 잔차 탐색'의 학습 에피소드 수, 그리고 영역 지정 오차가 잔차 성공률에 주는 영향.

S2C(arXiv:2611.07532)의 1단계 주장("VLM이 탐색 부담을 줄이고 RL의 탐색 공간을 작업 공간 전체에서 작은 국소 부피로 줄인다", §4.1)을
2차원 삽입으로 작게 시험한다. 실로봇·이미지·SAC는 없고, 탐색과 성공 판정만 남긴 모형이다.

모형 (단위 mm)
- 작업 공간 450 x 300 (부록 표 8–10의 xyz bound 45 x 30 cm). 구멍 g. 한 에피소드는 목표점 x 하나를 고르는 시도다.
- 성공: |x + 실행 잡음 - g| < r_f. r_f = 5 mm는 힘 되먹임으로 마지막 정렬을 끝낼 수 있는 가로 오차(포획 반경)라는 가정이다.
  실행 잡음은 표준편차 1 mm.
- 학습기: 희소 보상(성공 0/1) 교차 엔트로피 방법(CEM). 한 번에 M = 10 에피소드를 뽑아 성공한 표본으로 평균·표준편차를 갱신하고,
  성공이 없으면 그대로 둔다(신호 없음). 실로봇에서 에피소드 하나가 곧 비용이라 '학습 에피소드 수'를 센다.
- 변형
  global_fixed     : 구멍 고정, 목표점을 작업 공간 절대 좌표로 탐색(초기 평균 = 작업 공간 가운데, 초기 표준편차 100 mm)
  global_varying   : 구멍이 미리 정한 네 위치 중 하나(에피소드마다 무작위, USB-Hard처럼), 절대 좌표 탐색. 상수 정책의 상한 25%
  demo_fixed       : 구멍 고정, 초기 평균 = 구멍 + 시연 오차 N(0, 10 mm), 초기 표준편차 10 mm (BC로 기반 정책을 둔 경우의 대용)
  local_sigma_*    : 기준점 = VLM 점 g + b + e (b는 체계 오차 8 mm, 방향은 시드마다 무작위, e ~ N(0, sigma^2)), 잔차 Δ를 탐색
                     (초기 평균 0, 초기 표준편차 10 mm). 구멍이 에피소드마다 바뀌어도 같은 문제다
- 측정: 현재 평균 정책의 성공 확률(해석식, 비중심 카이제곱)이 그 변형의 상한의 90%에 처음 닿을 때까지 쓴 에피소드 수(예산 5,000),
  첫 성공까지의 에피소드 수, 예산 끝의 성공 확률. 시드 50개.

실행: python3 analysis/toy_region_residual.py  (numpy, scipy; 약 10–30초, 프로세스 하나) → analysis/toy_region_residual_results.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_region_residual_results.json"

W, H = 450.0, 300.0
R_F = 5.0
SIG_EXEC = 1.0
M = 10
BUDGET = 5000
SEEDS = 50
BIAS = 8.0
SIGMAS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
ALPHA = 0.7
S_MIN = 0.5


def p_success(offset_norm, sigma_total):
    """|offset + N(0, sigma^2 I)| < R_F 일 확률 (2차원, Rice 분포)."""
    if sigma_total <= 0:
        return float(offset_norm < R_F)
    return float(stats.ncx2.cdf((R_F / sigma_total) ** 2, 2, (offset_norm / sigma_total) ** 2))


def run(variant, sigma, rng):
    g = np.array([rng.uniform(40, W - 40), rng.uniform(40, H - 40)])
    holes = None
    if variant == "global_varying":
        holes = g + np.array([[0, 0], [100, 0], [0, 80], [100, 80]]) - np.array([50, 40])
    ang = rng.uniform(0, 2 * math.pi)
    b = BIAS * np.array([math.cos(ang), math.sin(ang)])
    if variant.startswith("global"):
        mu, s = np.array([W / 2, H / 2]), 100.0
    elif variant == "demo_fixed":
        mu, s = g + rng.normal(0, 10.0, 2), 10.0
    else:
        mu, s = np.zeros(2), 10.0
    sig_tot = math.hypot(SIG_EXEC, sigma)

    def policy_success(mu_):
        if variant in ("global_fixed", "demo_fixed"):
            return p_success(np.linalg.norm(mu_ - g), SIG_EXEC)
        if variant == "global_varying":
            return float(np.mean([p_success(np.linalg.norm(mu_ - h), SIG_EXEC) for h in holes]))
        return p_success(np.linalg.norm(mu_ + b), sig_tot)

    if variant == "global_varying":
        ceiling = p_success(0.0, SIG_EXEC) / 4
    elif variant.startswith("local"):
        ceiling = p_success(0.0, sig_tot)
    else:
        ceiling = p_success(0.0, SIG_EXEC)
    used, first, reach = 0, None, None
    while used < BUDGET:
        x = mu + s * rng.normal(size=(M, 2))
        if variant in ("global_fixed", "demo_fixed"):
            err = x - g
        elif variant == "global_varying":
            err = x - holes[rng.integers(0, 4, M)]
        else:
            err = x + b + sigma * rng.normal(size=(M, 2))
        err = err + SIG_EXEC * rng.normal(size=(M, 2))
        ok = np.linalg.norm(err, axis=1) < R_F
        if first is None and ok.any():
            first = used + int(np.argmax(ok)) + 1
        used += M
        if ok.any():
            el = x[ok]
            mu = (1 - ALPHA) * mu + ALPHA * el.mean(axis=0)
            spread = float(el.std(axis=0).mean()) if len(el) > 1 else s * 0.7
            s = (1 - ALPHA) * s + ALPHA * max(spread, S_MIN)
        if reach is None and policy_success(mu) >= 0.9 * ceiling:
            reach = used
    return {"ceiling": ceiling, "first_success": first, "reach90": reach, "final_success": policy_success(mu)}


def summarize(rows):
    def q(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return {"median": float(np.median(vals)), "p25": float(np.percentile(vals, 25)), "p75": float(np.percentile(vals, 75))}
    return {
        "ceiling": round(float(np.mean([r["ceiling"] for r in rows])), 4),
        "first_success_episodes": q([r["first_success"] for r in rows]),
        "never_succeeded": sum(r["first_success"] is None for r in rows),
        "episodes_to_90pct_of_ceiling": q([r["reach90"] for r in rows]),
        "not_reached_within_budget": sum(r["reach90"] is None for r in rows),
        "final_policy_success_mean": round(float(np.mean([r["final_success"] for r in rows])), 4),
    }


def sigma_from_rate(p):
    """체계 오차를 잔차가 다 보정했다고 보고(Δ = -b), 성공률 p가 나오는 VLM 잡음 표준편차(실행 잡음 포함)를 푼다."""
    if p <= 0:
        return "inf"
    if p >= 1:
        return 0.0
    st = R_F / math.sqrt(-2 * math.log(1 - p))
    return round(math.sqrt(max(st ** 2 - SIG_EXEC ** 2, 0.0)), 2)


def main():
    t0 = time.time()
    res = {"settings": {"workspace_mm": [W, H], "capture_radius_mm": R_F, "exec_noise_sd_mm": SIG_EXEC, "episodes_per_iter": M,
                        "budget_episodes": BUDGET, "seeds": SEEDS, "seed_base": 0, "vlm_bias_mm": BIAS, "cem_alpha": ALPHA,
                        "init_sd_mm": {"global": 100.0, "demo_or_local": 10.0}},
           "variants": {}}
    variants = ["global_fixed", "global_varying", "demo_fixed"] + [f"local_sigma_{s:g}" for s in SIGMAS]
    for vi, v in enumerate(variants):
        sigma = float(v.split("_")[-1]) if v.startswith("local") else 0.0
        rows = [run(v, sigma, np.random.default_rng(1000 * vi + sd)) for sd in range(SEEDS)]
        res["variants"][v] = summarize(rows)
        print(v, res["variants"][v])
    # 포획 반경별 상한 곡선과, 표 4 성공률을 이 모형의 잡음 표준편차로 환산한 값(가정에 따른 참고값)
    grid = np.linspace(0, 12, 49)
    res["ceiling_curve"] = {f"r_f={rf:g}": [round(float(stats.ncx2.cdf((rf / math.hypot(SIG_EXEC, s)) ** 2, 2, 0)), 4) for s in grid]
                            for rf in (3.0, 5.0, 8.0)}
    res["ceiling_curve_sigma_grid"] = [round(float(s), 3) for s in grid]
    res["table4_rates_to_sigma_mm"] = {name: sigma_from_rate(p) for name, p in
                                       {"YOLOE 0/10": 0.0, "SAM 3 3/10": 0.3, "Qwen3-VL-8B 5/10": 0.5, "MolmoPoint-8B 10/10 (Wilson 하한 72.2%)": 0.7225}.items()}
    res["note"] = ("표 4의 성공률은 전체 파이프라인 성공이고 위치 오차만의 함수가 아니다. 환산값은 이 toy의 가정(r_f = 5 mm, 체계 오차 완전 보정, "
                   "가우스 잡음) 아래의 참고값이다")
    res["runtime_s"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("table4 ->", res["table4_rates_to_sigma_mm"], "runtime", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
