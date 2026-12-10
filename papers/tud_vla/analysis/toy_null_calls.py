"""토이 T1: 정보가 없는 신호에서 TUD 호출 규칙의 호출 수 곡선.

질문: 백분위 p가 호출 수 곡선(그림 3의 x축)을 정하는 정도가 신호의 정보량과 무관한가?
방법: 에피소드 길이 L의 가상 에피소드에서 신호 u_t를 성공/실패와 무관한 난수열(i.i.d. 또는 AR(1))로 두고,
      공식 코드의 호출·건너뛰기 규칙(tud/eval_tud.py run_episode)과 논문 알고리즘 1의 규칙을 그대로 옮겨 호출 수를 센다.
      네트워크도 환경도 쓰지 않는다. 신호가 정보가 없으므로 이 곡선은 "p와 규칙만으로 정해지는 호출 수"이다.
코드 규칙(code): 결정마다 직전 결정 이후 구간의 신호 평균(ū)을 쓰고, 건너뛴 구간의 끝 (offset+2)*Δ 가 Δmax 이하일 때만 건너뜀.
                 따라서 호출 없이 실행하는 최대 길이는 18 단계(Δ=3, Δmax=20).
논문 규칙(alg1): ū = 마지막 호출 이후 모든 신호의 평균, 건너뛰기 조건 t - t_k < Δmax (최대 21 단계).
참고 값: 논문 그림 3 Safety 판독값(p10..p90 호출 수, 오차 ±1 정도)과 나란히 적는다. 에피소드 길이 L은 알 수 없어
         p = 10에서 호출 수가 L/3 에 가깝다는 점으로 L = 125 근방을 쓴다 (가정).
실행: python3 analysis/toy_null_calls.py   (numpy, 약 20초) → analysis/toy_null_calls_results.json
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_null_calls_results.json"

FREQ, DMAX, E, DS, N_BUF, WARM, HORIZON = 3, 20, 5, 2, 128, 16, 50
PAPER_SAFETY_CALLS = {10: 41.8, 20: 38.0, 30: 33.5, 40: 29.5, 50: 25.8, 60: 22.3, 70: 18.1, 80: 16.0, 90: 12.7}  # 그림 3 판독값


def signal_stream(rng, L, kind):
    if kind == "iid":
        return rng.lognormal(0.0, 0.5, size=L)
    rho = 0.9  # AR(1) 로그 신호
    z = np.empty(L)
    z[0] = rng.normal()
    for t in range(1, L):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
    return np.exp(0.5 * z)


def run(L, p, rule, kind, rng, online):
    u = signal_stream(rng, L, kind)
    calls = 0
    have_chunk = False
    chunk_offset = 0
    steps_since = FREQ
    plan_left = 0
    valid = 0
    s_sum, s_cnt = 0.0, 0          # 코드: 결정 구간 합 / 논문: 마지막 호출 이후 합
    tk = 0
    for t in range(L):
        is_prefix = False
        if plan_left == 0:
            recent = s_sum / s_cnt if s_cnt > 0 else np.inf
            theta = np.percentile(online, p) if len(online) >= WARM else -1.0
            if rule == "code":
                next_end = (chunk_offset + 2) * FREQ
                can_skip = have_chunk and next_end <= HORIZON and next_end <= DMAX and s_cnt > 0 and recent < theta
            else:
                can_skip = have_chunk and (t - tk) < DMAX and s_cnt > 0 and recent < theta
            if can_skip:
                chunk_offset += 1
            else:
                calls += 1
                have_chunk = True
                valid = 1
                steps_since = 0
                chunk_offset = 0
                is_prefix = True
                tk = t
                if rule == "alg1":
                    s_sum, s_cnt = 0.0, 0
            plan_left = FREQ
            if rule == "code":
                s_sum, s_cnt = 0.0, 0
        if (not is_prefix) and steps_since % DS == 0:
            valid = min(valid + 1, E)
        if valid >= 2:
            s_sum += u[t]
            s_cnt += 1
            online.append(u[t])
            if len(online) > N_BUF:
                del online[0]
        plan_left -= 1
        steps_since += 1
    return calls


def curve(L, rule, kind, episodes=400, seed=0):
    out = {}
    for p in range(10, 100, 10):
        rng = np.random.default_rng(seed + p)
        online = []  # 스위트 안에서 에피소드 사이로 이어지는 FIFO (논문 부록 C)
        cs = [run(L, p, rule, kind, rng, online) for _ in range(episodes)]
        out[p] = round(float(np.mean(cs)), 2)
    return out


def main():
    res = {"assumptions": {"L": 125, "episodes_per_p": 400, "Delta": FREQ, "Delta_max": DMAX, "E": E, "Delta_s": DS},
           "paper_safety_calls_fig3_read": PAPER_SAFETY_CALLS, "curves": {}}
    for rule in ("code", "alg1"):
        for kind in ("iid", "ar1"):
            res["curves"][f"{rule}/{kind}"] = curve(125, rule, kind)
    res["floor_calls"] = {"code_L/18": round(125 / 18, 2), "alg1_L/21": round(125 / 21, 2), "always_call_L/3": round(125 / 3, 2)}
    # 길이 민감도: L = 100, 150 (코드 규칙, i.i.d.)
    res["code_iid_by_L"] = {L: curve(L, "code", "iid", episodes=200) for L in (100, 150)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
