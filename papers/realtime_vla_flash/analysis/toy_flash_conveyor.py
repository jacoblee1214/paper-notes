"""CPU toy: FLASH식 추측 추론을 1차원 컨베이어 추종에서 작게 시험한다 (numpy, 프로세스 하나, 약 30초).

T1 검증기의 의미 (가우스 정책).
   주 정책의 행동 분포를 관측 조건부 N(mu, s^2)(정규화 단위)로 두면 흐름 매칭의 최적 속도장에서
   한 단계 끝점 복원 x_t − t·v(x_t, t)는 사후 평균 E[x0 | x_t]와 같다(openpi 표기 x_t = t·noise + (1 − t)·x0).
   초안 x_d를 x_t = t·eps + (1 − t)·x_d 로 섞어 복원하면
       x_hat − x_d = −a·(x_d − mu) + c·t·eps,  c = (1 − t)s^2 / ((1 − t)^2 s^2 + t^2),  a = 1 − c(1 − t) = t^2 / ((1 − t)^2 s^2 + t^2).
   거리(6차원 RMS)가 δ 이하인지가 수락 기준이므로, 실제 초안 오차 e에 대한 허용치는 대략 δ/a 이고 s가 t보다 크면 느슨해진다.
   Monte Carlo로 수락 확률을 구하고 닫힌 꼴(비중심 카이제곱, K = 1)과 맞춘다.
T2 동기 루프 컨베이어 추종.
   물체가 속도 v로 움직이고, 로봇은 추론하는 동안 멈춰 있고(동기 실행), 행동 12개(8 ms 간격)를 실행한 뒤 다시 추론한다.
   방법: 동기 full 58.0 ms, 동기 full 39.7 ms, FLASH(flash 7.8 ms / full 39.7 ms) 세 가지 검증 문맥
   (현재 관측을 쓰는 이상적 검증 / 마지막 full 라운드의 관측을 쓰는 검증 = 공식 코드처럼 KV 캐시 재사용 /
   같은 것 + 주기 갱신 PF = 2), 검증 없이 초안 12개를 모두 실행.
   정책 폭 s는 0.03(엄격)과 0.3(느슨) 두 가지. 성공, flash 비율 세 정의, 지연 두 정의, 행동당 지연을 기록한다.
T3 δ = 0 퇴화 사례: 모든 초안이 거부될 때 라운드 비율 FR은 약 50%, 실행 라운드 기준 FR은 0,
   호출당 지연은 (7.8 + 39.7)/2, 실행 라운드당 지연은 47.5 ms가 되는지 확인한다(논문 표 7·8의 δ = 0 행과 비교).

모형의 수치(정규화 폭 S = 5 cm, 허용 오차 1 cm, 쥐기 시간 80 ms, 초안 오차 0.5 cm 등)는 우리가 정한 것이다.
논문의 성공률을 재현하려는 것이 아니라 지연식과 검증 문맥의 효과를 보는 장치다.
실행: python3 analysis/toy_flash_conveyor.py → analysis/toy_flash_conveyor_results.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_flash_conveyor_results.json"
SEED = 20261226
T_LIST = (0.10, 0.05)  # 공식 코드 main_exp.json의 t_list (openpi 표기, 잡음 쪽이 1)
DELTA = 0.15
D = 6  # 거리 계산에 쓰는 연속 채널 수 (공식 코드: 위치 3 + 회전 3)


def coef(s, t):
    den = (1 - t) ** 2 * s ** 2 + t ** 2
    c = (1 - t) * s ** 2 / den
    a = t ** 2 / den
    return a, c


# ---------------------------------------------------------------- T1
def t1(rng, n_mc=20000):
    out = {"delta": DELTA, "t_list": list(T_LIST), "n_mc": n_mc, "rows": []}
    es = np.round(np.arange(0.0, 0.81, 0.05), 3)
    for s in (0.01, 0.03, 0.1, 0.3):
        row = {"s": s, "a": {str(t): round(coef(s, t)[0], 4) for t in T_LIST},
               "ct": {str(t): round(coef(s, t)[1] * t, 4) for t in T_LIST}, "e": es.tolist(), "p_accept_K2_mc": [],
               "p_accept_K1_t005_mc": [], "p_accept_K1_t005_exact": []}
        for e in es:
            eps = rng.standard_normal((n_mc, D))
            ok_all = np.ones(n_mc, bool)
            for t in T_LIST:
                a, c = coef(s, t)
                diff = -a * e + c * t * eps  # 모든 채널이 e만큼 벗어난 초안 (RMS 오차 = e)
                dist = np.sqrt((diff ** 2).mean(1))
                ok = dist <= DELTA
                ok_all &= ok
                if t == 0.05:
                    row["p_accept_K1_t005_mc"].append(round(float(ok.mean()), 4))
                    lam = D * (a * e) ** 2 / (c * t) ** 2
                    row["p_accept_K1_t005_exact"].append(round(float(stats.ncx2.cdf(D * DELTA ** 2 / (c * t) ** 2, D, lam)
                                                                     if lam > 0 else stats.chi2.cdf(D * DELTA ** 2 / (c * t) ** 2, D)), 4))
            row["p_accept_K2_mc"].append(round(float(ok_all.mean()), 4))
        p = np.array(row["p_accept_K2_mc"])
        idx = np.where(p < 0.5)[0]
        row["e50_K2"] = None if len(idx) == 0 else float(es[idx[0]])
        row["delta_over_a_max"] = round(DELTA / max(coef(s, t)[0] for t in T_LIST), 4)
        row["max_abs_mc_minus_exact"] = round(float(np.max(np.abs(np.array(row["p_accept_K1_t005_mc"]) - np.array(row["p_accept_K1_t005_exact"])))), 4)
        out["rows"].append(row)
    # 수락된 출력의 분포: 주 정책 표본은 N(mu, s^2), 수락된 초안은 mu + e (e는 초안 오차). 둘은 같은 분포가 아니다.
    s, sig_d = 0.03, 0.1
    e = rng.standard_normal((n_mc, D)) * sig_d
    eps = rng.standard_normal((n_mc, D))
    ok_all = np.ones(n_mc, bool)
    for t in T_LIST:
        a, c = coef(s, t)
        dist = np.sqrt(((-a * e + c * t * eps) ** 2).mean(1))
        ok_all &= dist <= DELTA
    acc = e[ok_all]
    out["accepted_distribution_example"] = dict(
        s=s, draft_err_sd=sig_d, accept_rate=round(float(ok_all.mean()), 4),
        accepted_rms_err=round(float(np.sqrt((acc ** 2).mean())), 4), main_sample_rms_dev=s,
        note="수락된 초안의 평균 제곱근 오차(주 정책 평균 기준)와 주 정책 표본의 폭 s를 비교. LLM 추측 샘플링과 달리 수락 규칙이 분포를 보존하지 않는다")
    return out


# ---------------------------------------------------------------- T2 / T3
DT = 0.008          # 행동 간격 8 ms (그림 1의 '12프레임 96 ms'로 읽은 값, 가정)
EXEC = 12           # 재계획 간격 (§4.1)
S_NORM = 5.0        # 행동 정규화 폭 (cm, 가정)
TOL = 1.0           # 쥐기 허용 오차 (cm, 가정)
CLOSE = 0.08        # 허용 오차 안에 머물러야 하는 시간 (s, 가정)
UMAX = 60.0         # 로봇 최대 속도 (cm/s, 가정)
SIG_OBS = 0.1       # 관측 잡음 (cm)
SIG_D = 0.5         # 초안 오차: 12번째 행동에서 표준편차 0.5 cm까지 선형 증가 (가정)
Y_END = 30.0        # 이 위치를 지나면 도달 범위를 벗어남 (cm)


def plan(x, y_obs, v):
    """주 정책의 평균 계획: 관측한 물체 위치에서 v로 외삽한 목표를 최대 속도 제한 안에서 따라간다(지연 보상 없음)."""
    out = np.empty(EXEC)
    p = x
    for h in range(EXEC):
        tgt = y_obs + v * (h + 1) * DT
        p = p + np.clip(tgt - p, -UMAX * DT, UMAX * DT)
        out[h] = p
    return out


def verify(rng, draft, mu_ref, s):
    """공식 코드의 수락 규칙: K개 t에서 끝점 복원, 단계별 거리 ≤ δ인 가장 긴 앞부분, K개 중 최소."""
    ud, um = draft / S_NORM, mu_ref / S_NORM
    eps = rng.standard_normal((EXEC, D))
    L = EXEC
    for t in T_LIST:
        a, c = coef(s, t)
        diff = -a * (ud - um)[:, None] + c * t * eps
        ok = np.sqrt((diff ** 2).mean(1)) <= DELTA_RUN[0]
        Lk = int(np.cumprod(ok).sum())
        L = min(L, Lk)
    return L


DELTA_RUN = [DELTA]


def episode(rng, method, v, s, F_full, f_flash=7.8, pf=0):
    y0 = rng.uniform(-20.0, -10.0)
    T, x = 0.0, 0.0
    y = lambda tt: y0 + v * tt
    stats_ = dict(rounds=0, flash_rounds=0, flash_exec_rounds=0, exec_rounds=0, lat_sum=0.0, actions=0, flash_actions=0, acc_sum=0,
                  sq_err=0.0, n_err=0)
    success, tracking = False, False
    in_tol, pending_full, since_full, y_full_obs, have_cache = 0.0, True, 0, None, False
    while y(T) < Y_END:
        y_obs = y(T) + rng.normal(0, SIG_OBS)
        full = (method in ("sync58", "sync39")) or pending_full or (not have_cache) or (pf > 0 and since_full >= pf)
        if full:
            lat = 58.0 if method == "sync58" else F_full
            mu = plan(x, y_obs, v)
            act = mu + rng.normal(0, s * S_NORM)  # 주 정책 표본(청크 전체에 같은 치우침)
            L = EXEC
            pending_full, since_full, y_full_obs, have_cache = False, 0, y_obs, True
        else:
            lat = f_flash
            mu = plan(x, y_obs, v)
            draft = mu + SIG_D * (np.arange(1, EXEC + 1) / EXEC) * rng.standard_normal()
            if method == "noverify":
                L = EXEC
            else:
                mu_ref = mu if method == "fresh" else plan(x, y_full_obs, v)  # 마지막 full 라운드 관측(오래된 문맥)
                L = verify(rng, draft, mu_ref, s)
            act = draft
            since_full += 1
            stats_["flash_rounds"] += 1
            stats_["acc_sum"] += L
            if L == 0:
                pending_full = True
        stats_["rounds"] += 1
        stats_["lat_sum"] += lat
        # 추론하는 동안 로봇은 멈춰 있고 물체는 움직인다
        e0, e1 = abs(x - y(T)), abs(x - y(T + lat / 1000))
        in_tol = in_tol + lat / 1000 if max(e0, e1) < TOL else 0.0
        T += lat / 1000
        success |= in_tol >= CLOSE
        if L == 0:
            continue
        stats_["exec_rounds"] += 1
        if not full:
            stats_["flash_exec_rounds"] += 1
            stats_["flash_actions"] += L
        for h in range(L):
            x = act[h]
            T += DT
            err = abs(x - y(T))
            in_tol = in_tol + DT if err < TOL else 0.0
            stats_["actions"] += 1
            success |= in_tol >= CLOSE
            tracking |= err < 3.0
            if tracking:
                stats_["sq_err"] += err * err
                stats_["n_err"] += 1
    return success, stats_


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def run(rng, method, v, s, n_ep, pf=0, F_full=39.7):
    succ, agg = 0, None
    for _ in range(n_ep):
        ok, st = episode(rng, method, v, s, F_full, pf=pf)
        succ += ok
        agg = st if agg is None else {k: agg[k] + st[k] for k in agg}
    R, E = agg["rounds"], max(agg["exec_rounds"], 1)
    return dict(method=method, v_cm_s=round(v, 2), s=s, pf=pf, n=n_ep, success=succ, sr=round(succ / n_ep, 4), wilson=wilson(succ, n_ep),
                FR_round=round(agg["flash_rounds"] / R, 4), FR_exec=round(agg["flash_exec_rounds"] / E, 4),
                FR_action=round(agg["flash_actions"] / max(agg["actions"], 1), 4),
                lat_per_call=round(agg["lat_sum"] / R, 3), lat_per_exec_round=round(agg["lat_sum"] / E, 3),
                lat_per_action=round(agg["lat_sum"] / max(agg["actions"], 1), 4),
                acc_ratio=round(agg["acc_sum"] / max(agg["flash_rounds"], 1) / EXEC, 4), rounds=R, exec_rounds=agg["exec_rounds"],
                track_rms_cm=round(math.sqrt(agg["sq_err"] / max(agg["n_err"], 1)), 4))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "params": dict(dt_s=DT, exec=EXEC, S_norm_cm=S_NORM, tol_cm=TOL, close_s=CLOSE, umax_cm_s=UMAX,
                                        sig_obs_cm=SIG_OBS, sig_draft_cm=SIG_D, delta=DELTA, t_list=list(T_LIST),
                                        lat_ms=dict(sync58=58.0, full_triton=39.7, flash=7.8))}
    res["T1"] = t1(rng)
    speeds = {"6 m/min": 10.0, "8 m/min": 13.333, "10 m/min": 16.667, "13 m/min": 21.667, "15 m/min": 25.0}
    n_ep = 200
    rows = []
    for name, v in speeds.items():
        rows.append(dict(speed=name, **run(rng, "sync58", v, 0.03, n_ep)))
        rows.append(dict(speed=name, **run(rng, "sync39", v, 0.03, n_ep)))
        rows.append(dict(speed=name, **run(rng, "noverify", v, 0.03, n_ep)))
        for s in (0.03, 0.3):
            rows.append(dict(speed=name, **run(rng, "fresh", v, s, n_ep)))
            rows.append(dict(speed=name, **run(rng, "stale", v, s, n_ep)))
            rows.append(dict(speed=name, **run(rng, "stale", v, s, n_ep, pf=2)))
    res["T2"] = dict(n_episodes=n_ep, rows=rows,
                     check_lat_call_identity=[dict(speed=r_["speed"], method=r_["method"], s=r_["s"], pf=r_["pf"],
                                                   lat_call=r_["lat_per_call"],
                                                   mix=round(r_["FR_round"] * 7.8 + (1 - r_["FR_round"]) * 39.7, 3))
                                              for r_ in rows if r_["method"] in ("fresh", "stale")])
    # T3: δ = 0
    DELTA_RUN[0] = 0.0
    t3 = [run(rng, "fresh", 16.667, 0.03, n_ep), run(rng, "stale", 16.667, 0.03, n_ep)]
    DELTA_RUN[0] = DELTA
    res["T3_delta0"] = dict(rows=t3, expect=dict(FR_round=0.5, FR_exec=0.0, lat_call=round((7.8 + 39.7) / 2, 2), lat_per_exec_round=47.5),
                            paper=dict(T7_K2_delta0=dict(Lat=47.9, FR=0.0, Acc=0.0), T8_avg_delta0=dict(Lat=47.5, FR=0.0)))
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r_ in res["T1"]["rows"]:
        print("T1 s", r_["s"], "a", r_["a"], "e50", r_["e50_K2"], "δ/a", r_["delta_over_a_max"], "mc-exact", r_["max_abs_mc_minus_exact"])
    print("T1 dist", res["T1"]["accepted_distribution_example"])
    for r_ in rows:
        print(f'{r_["speed"]:9s} {r_["method"]:8s} s={r_["s"]:<5} pf={r_["pf"]} SR={r_["sr"]:.3f} FRr={r_["FR_round"]:.3f} FRe={r_["FR_exec"]:.3f} '
              f'FRa={r_["FR_action"]:.3f} Lcall={r_["lat_per_call"]:.1f} Lexec={r_["lat_per_exec_round"]:.1f} /act={r_["lat_per_action"]:.2f} acc={r_["acc_ratio"]:.3f} rms={r_["track_rms_cm"]:.2f}')
    for r_ in t3:
        print("T3", r_)
    print("runtime", res["runtime_s"])


if __name__ == "__main__":
    main()
