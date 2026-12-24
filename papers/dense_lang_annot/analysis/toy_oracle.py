"""toy: 과제별 오라클(같은 시험 결과로 고르고 재는 최댓값)이 시행 수 잡음만으로 얼마나 위로 치우치는지.

DeMiAn 표 2의 "Per-task Best (oracle)"는 다섯 행(Baseline, 네 측면) 가운데 과제마다 가장 높은 시험 성공률을 고른 값이고,
고른 바로 그 시험 결과로 잽니다. 이 toy는 표 2 RoboCasa 17과제 x 5행(과제당 100회, 부록 B.2 가정)으로 다음을 계산합니다.

  T1 null: 다섯 행의 참 성공률이 과제마다 같을 때(참값 = 그 과제 다섯 행의 평균) 오라클 평균이 참 평균보다 얼마나 높게
     나오는지, "오라클 - 최고 고정 행", "오라클 - Baseline" 차이가 null에서 얼마나 나오는지, 관측값의 null 꼬리 확률.
     평가 시드 겹침(과제당 100회가 서로 다른 장면 24개, 저장소 run_robocasa_eval.py 규칙)과 장면 난이도 공유(행 사이 같은 장면)를
     로짓 임의 효과 sigma로 넣은 변형도 계산합니다.
  T2 정직한 선택: 개발 집합(과제당 측면당 20회, 표 6 Dev 규모)에서 고르고 시험 집합(100회)에서 잰 값과 시험 오라클의 차이.
     null과, 관측 이질성을 그대로 참으로 둔 경우(plug-in), 이질성을 이탈도로 줄인 경우(shrunk)를 봅니다.
  T3 모수 붓스트랩 편향 보정: 관측 표를 참으로 두고 다시 뽑아 오라클 편향을 추정해 관측 오라클에서 뺍니다.
  T4 "어느 측면도 모든 과제를 지배하지 않는다": null에서 한 행이 1위(동점 포함)인 과제 수의 최댓값 분포.

실행: python3 analysis/toy_oracle.py   (numpy; 시드 0, 약 20초)
출력: analysis/toy_oracle_results.json
"""
import json
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
SEED = 0
N_TEST, N_DEV = 100, 20
REPS_BIN, REPS_SCENE = 20000, 3000
rng = np.random.default_rng(SEED)
t0 = time.time()

# 표 2 값을 paper.txt에서 다시 읽는다(recompute.py와 같은 규칙)
TXT = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8").splitlines()
NUM = re.compile(r"(?<![\w.])\.\d\d\b")
LAB = [("Baseline", r"^\s*Baseline\b"), ("Physical Motion", r"^\s*Physical Motion\b"),
       ("Scene Composition", r"^\s*Scene Composition\b"), ("Arm Pose", r"^\s*Arm Pose\b"), ("Reasoning", r"^\s*Reasoning\b")]
i0 = next(i for i, l in enumerate(TXT) if l.startswith("Table 2: Success rate"))
i1 = next(i for i in range(i0, len(TXT)) if re.match(r"^4\.1\s+RQ1", TXT[i]))
T, cur = {}, None
for l in TXT[i0:i1]:
    if "DeMiAn VLA" in l and "Vision" not in l:
        cur = "VLA"; T[cur] = {}; continue
    if "DeMiAn WAM" in l and "World" not in l:
        cur = "WAM"; T[cur] = {}; continue
    if cur:
        for name, pat in LAB:
            if re.search(pat, l):
                v = [float(x) for x in NUM.findall(l)]
                if len(v) == 23:
                    T[cur][name] = v[:17]
                break
ROWS = [n for n, _ in LAB]

# 저장소 평가 규칙: 장면 시드 = base(42..46) + ep(0..19) -> 과제당 서로 다른 장면 24개
SCENE_OF_EP = np.array([s + e for s in range(42, 47) for e in range(20)]) - 42  # 0..23
N_SCENES = 24


def sample_binom(P, n, reps):
    """P: (tasks, arms) 참 성공률 -> (reps, tasks, arms) 성공률 표본(독립 이항)."""
    return rng.binomial(n, np.broadcast_to(P, (reps,) + P.shape)) / n


def sample_scene(P, sigma, reps):
    """장면 임의 효과를 공유하는 표본. 과제마다 장면 24개의 로짓 이동 u ~ N(0, sigma^2)을 모든 행이 공유한다."""
    logit = np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4)))
    out = np.empty((reps,) + P.shape)
    for r in range(reps):
        u = rng.normal(0, sigma, size=(P.shape[0], N_SCENES))[:, SCENE_OF_EP]  # (tasks, 100)
        pe = 1 / (1 + np.exp(-(logit[:, :, None] + u[:, None, :])))  # (tasks, arms, 100)
        out[r] = (rng.random(pe.shape) < pe).mean(-1)
    return out


def summarize(x):
    x = np.asarray(x)
    return {"mean": round(float(x.mean()), 4), "sd": round(float(x.std()), 4),
            "q05": round(float(np.quantile(x, 0.05)), 4), "q95": round(float(np.quantile(x, 0.95)), 4)}


def stats_of(S, truth_mean):
    """S: (reps, tasks, arms). 오라클 평균, 최고 고정 행 평균, Baseline 평균과 그 차이."""
    orc = S.max(2).mean(1)
    rowavg = S.mean(1)  # (reps, arms)
    best_fixed = rowavg.max(1)
    return {"oracle_minus_truth": orc - truth_mean, "oracle_minus_bestfixed": orc - best_fixed,
            "oracle_minus_baseline": orc - rowavg[:, 0], "oracle": orc}


res = {"seed": SEED, "n_test": N_TEST, "n_dev": N_DEV, "reps_binomial": REPS_BIN, "reps_scene": REPS_SCENE,
       "assumption": "과제당 100회(부록 B.2), 개발 20회(표 6 Dev), 행마다 정책 학습 1회의 변동은 넣지 않음"}

for b in ("VLA", "WAM"):
    P_obs = np.array([[T[b][r][t] for r in ROWS] for t in range(17)])  # (17, 5)
    obs_orc = P_obs.max(1).mean(); obs_rows = P_obs.mean(0)
    obs = {"oracle": round(float(obs_orc), 4), "best_fixed": round(float(obs_rows.max()), 4),
           "baseline": round(float(obs_rows[0]), 4), "oracle_minus_bestfixed": round(float(obs_orc - obs_rows.max()), 4),
           "oracle_minus_baseline": round(float(obs_orc - obs_rows[0]), 4)}
    out = {"observed": obs}

    # ---------------- T1 null
    P0 = np.repeat(P_obs.mean(1, keepdims=True), 5, axis=1)
    S = sample_binom(P0, N_TEST, REPS_BIN)
    st = stats_of(S, P0.mean())
    out["T1_null_binomial"] = {k: summarize(v) for k, v in st.items() if k != "oracle"}
    out["T1_null_binomial"]["p_tail_oracle_minus_bestfixed"] = round(float((st["oracle_minus_bestfixed"] >= obs["oracle_minus_bestfixed"] - 1e-9).mean()), 4)
    out["T1_null_binomial"]["p_tail_oracle_minus_baseline"] = round(float((st["oracle_minus_baseline"] >= obs["oracle_minus_baseline"] - 1e-9).mean()), 4)
    # 표 2 표기는 소수 둘째 자리: 반올림한 오라클 평균 분포
    out["T1_null_binomial"]["oracle_reported_like_mean"] = round(float(np.round(st["oracle"], 2).mean()), 4)
    sc = {}
    for sigma in (0.0, 1.0, 2.0):
        Ss = sample_scene(P0, sigma, REPS_SCENE)
        truth = None
        # 장면 효과가 있으면 참 평균이 P0와 다르므로, 참값을 큰 표본으로 다시 잰다
        lg = np.log(np.clip(P0, 1e-4, 1 - 1e-4) / (1 - np.clip(P0, 1e-4, 1 - 1e-4)))
        z = rng.normal(0, sigma, size=200000) if sigma > 0 else np.zeros(1)
        truth = float(np.mean([np.mean(1 / (1 + np.exp(-(lg[t, 0] + z)))) for t in range(17)]))
        st2 = stats_of(Ss, truth)
        sc[str(sigma)] = {"oracle_minus_truth": summarize(st2["oracle_minus_truth"]),
                          "oracle_minus_bestfixed": summarize(st2["oracle_minus_bestfixed"]),
                          "p_tail_oracle_minus_bestfixed": round(float((st2["oracle_minus_bestfixed"] >= obs["oracle_minus_bestfixed"] - 1e-9).mean()), 4)}
    out["T1_null_scene_shared"] = sc

    # ---------------- T4 1위 과제 수(동점 포함)의 최댓값
    W = (S >= S.max(2, keepdims=True) - 1e-12).sum(1).max(1)  # (reps,)
    obs_w = int((P_obs >= P_obs.max(1, keepdims=True) - 1e-12).sum(0).max())
    out["T4_max_wins_incl_ties"] = {"observed": obs_w, "null": summarize(W),
                                    "p_null_at_least_observed": round(float((W >= obs_w).mean()), 4),
                                    "p_null_some_row_wins_all17": round(float((W >= 17).mean()), 5)}

    # ---------------- T2 정직한 선택 (dev 20회로 고르고 test 100회로 잼)
    def honest(Ptrue, reps=REPS_BIN):
        D = sample_binom(Ptrue, N_DEV, reps)
        D = D + rng.random(D.shape) * 1e-6  # 동점은 무작위로
        pick = D.argmax(2)  # (reps, 17)
        S_t = sample_binom(Ptrue, N_TEST, reps)
        sel_test = np.take_along_axis(S_t, pick[..., None], 2)[..., 0].mean(1)
        sel_true = np.take_along_axis(np.broadcast_to(Ptrue, S_t.shape), pick[..., None], 2)[..., 0].mean(1)
        orc_t = S_t.max(2).mean(1)
        return {"true_per_task_best": round(float(Ptrue.max(1).mean()), 4),
                "test_oracle": summarize(orc_t), "honest_selected_on_test": summarize(sel_test),
                "honest_true_value": summarize(sel_true),
                "gap_test_oracle_minus_honest": summarize(orc_t - sel_test),
                "best_fixed_true": round(float(Ptrue.mean(0).max()), 4)}

    out["T2_null"] = honest(P0)
    out["T2_plugin_truth"] = honest(P_obs)
    # 이탈도(dispersion)로 상호작용 잔차를 줄인 참값
    disp = REC["V7_interaction"][f"robocasa_{b}_5rows"]["dispersion"]
    lam = max(0.0, 1 - 1 / disp)
    add = P_obs.mean(1, keepdims=True) + P_obs.mean(0, keepdims=True) - P_obs.mean()
    P_sh = np.clip(add + lam * (P_obs - add), 0.001, 0.999)
    out["T2_shrunk_truth"] = honest(P_sh)
    out["T2_shrunk_truth"]["lambda"] = round(lam, 3)

    # ---------------- T3 모수 붓스트랩 편향 보정
    Sb = sample_binom(P_obs, N_TEST, REPS_BIN)
    bias = float(Sb.max(2).mean(1).mean() - obs_orc)
    out["T3_bootstrap"] = {"bias_hat": round(bias, 4), "oracle_corrected": round(float(obs_orc - bias), 4),
                           "corrected_minus_instructor_robocasa": None}
    res[b] = out

inst = {"VLA": 0.49, "WAM": 0.19}
for b in ("VLA", "WAM"):
    res[b]["T3_bootstrap"]["corrected_minus_instructor_robocasa"] = round(res[b]["T3_bootstrap"]["oracle_corrected"] - inst[b], 4)
res["runtime_s"] = round(time.time() - t0, 1)
(ROOT / "analysis" / "toy_oracle_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])
