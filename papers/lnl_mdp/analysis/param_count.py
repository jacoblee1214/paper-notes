"""LARBRID-I와 FQL의 학습 가능 파라미터 수를 공식 코드의 구조 정의에서 손으로 센다(정적 추정, 코드 실행 없음).

기준: offline/agents/larbrid_i.py 의 get_config(), offline/agents/modules/diffsr.py, offline/utils/networks.py
      (ResidualMLP, RffRewardNet, Value, ActorVectorField), offline/agents/fql.py 의 get_config().
공식 저장소: 논문 폴더의 repo/ (git clone https://github.com/Maincode-Research/LARBRID repo
            && git -C repo checkout 6ada51bc17f6cf5788b2ffbdf52cb88f6a21b2da)
관측·행동 차원은 코드에 없고 OGBench 환경이 정한다. 아래 값은 일반적으로 알려진 값을 쓴 가정이므로
(antmaze 29/8, humanoidmaze 69/21, cube-single 28/5) 정확한 수가 아니라 규모 비교용이다.

실행: python3 analysis/param_count.py
결과: analysis/param_count_results.json
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "param_count_results.json"


def dense(i, o):
    return i * o + o


def ln(d):
    return 2 * d


def mlp(i, hidden, o, layer_norm=True):
    n, d = 0, i
    for h in hidden:
        n += dense(d, h) + (ln(h) if layer_norm else 0)
        d = h
    return n + dense(d, o)


def residual_mlp(i, hidden0, o):
    # Dense(i -> hidden0), 블록 1개(LN + Dense + Dense, 입력=출력=hidden0), Dense(hidden0 -> o)
    return dense(i, hidden0) + ln(hidden0) + 2 * dense(hidden0, hidden0) + dense(hidden0, o)


def counts(obs, act, F=512, E=256, rff=1024):
    phi = (dense(obs, 2 * E) + dense(2 * E, E)) + (dense(act, 2 * E) + dense(2 * E, E)) + residual_mlp(2 * E, 512, F)
    mu = (dense(E, 2 * E) + dense(2 * E, E)) + residual_mlp(obs + E, 512, F * obs)
    reward = ln(F) + dense(F, rff // 2) + dense(rff, 512) + ln(512) + dense(512, 1)
    critic_larbrid = 2 * mlp(F, [512, 512, 512], 1)             # 2개 앙상블, 입력은 phi 특징
    critic_fql = 2 * mlp(obs + act, [512] * 4, 1)               # 4층, 입력은 (s, a)
    actor_larbrid = mlp(obs + act + 1, [512] * 3, act, False) + mlp(obs + act, [512] * 3, act, False)  # BC 흐름 + 한 스텝
    actor_fql = mlp(obs + act + 1, [512] * 4, act, False) + mlp(obs + act, [512] * 4, act, False)
    live_l = phi + mu + reward + critic_larbrid + actor_larbrid
    targets_l = phi + mu + reward + critic_larbrid
    live_f = critic_fql + actor_fql
    targets_f = critic_fql
    return {
        "phi": phi, "mu": mu, "reward": reward, "critic": critic_larbrid, "actor": actor_larbrid,
        "larbrid_i_total_with_targets": live_l + targets_l,
        "fql_total_with_targets": live_f + targets_f,
        "ratio": round((live_l + targets_l) / (live_f + targets_f), 1),
        "mu_share_pct": round(100 * mu / live_l, 1),
        "approx_fp32_MB_larbrid_i": round((live_l + targets_l) * 4 / 1e6, 1),
        "approx_fp32_MB_fql": round((live_f + targets_f) * 4 / 1e6, 1),
    }


if __name__ == "__main__":
    res = {}
    for name, (obs, act) in {"antmaze(29,8)": (29, 8), "humanoidmaze(69,21)": (69, 21), "cube-single(28,5)": (28, 5)}.items():
        res[name] = counts(obs, act)
        print(name, res[name])
    OUT.write_text(json.dumps({"assumption": "obs/act dims assumed; static estimate", "results": res}, indent=2, ensure_ascii=False))
