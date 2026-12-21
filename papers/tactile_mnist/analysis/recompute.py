"""Tactile MNIST (arXiv:2506.06361 v6) 수치 재계산.

입력
- 논문 v6 본문·부록의 숫자(아래 PAPER_* 상수, 위치는 주석)
- 공식 저장소에 들어 있는 기준선 학습 곡선 CSV (얕은 clone, 정적 읽기)
  repo/tactile-mnist/baseline-data, repo/active-perception-gym/baseline-data
  각 CSV는 시드 5개의 곡선을 가우시안 평활(학습 길이의 3%) 뒤 50점으로 다시 뽑은 값이다(저장소 README).
  다시 돌릴 때는 세 저장소를 repo/ 아래에 받아 둔다(main()의 meta.repo_commits에 적은 커밋):
  github.com/TimSchneider42/tactile-mnist, /active-perception-gym, /apple

출력: analysis/recompute_results.json

계산 원칙
- 그림 5의 "학습 전체 평균 손실"은 곡선 50점의 평균으로 근사한다. 논문은 에피소드마다 1에서 자른 뒤
  평균하지만 공개 곡선은 이미 평균·평활된 값이라 곡선 값을 1에서 자른다. min(x,1)은 오목하므로
  이 근사는 논문 값보다 크거나 같다(Jensen).
- 시드 표준편차는 ddof=0(저장소 README의 모집단 표준편차)과 ddof=1을 둘 다 적는다.
- 시드 5개 대 5개 비교는 Welch t 검정과 정확 순열 검정(252가지 나눔)을 쓰고, 여러 비교는 Holm으로 보정한다.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "repo"
TM = REPO / "tactile-mnist" / "baseline-data"
AP = REPO / "active-perception-gym" / "baseline-data"
OUT = HERE / "recompute_results.json"

RNG_SEED = 0

# ---------------------------------------------------------------- 논문 값 (v6)
# 3.4절·부록 D 표 3
PAPER_MNIST3D_SPLITS = {  # split: (per class, total, share %)
    "train": (1148, 11480, 84.5),
    "test": (100, 1000, 7.4),
    "holdout": (50, 500, 3.7),
    "printed_train": (50, 500, 3.7),
    "printed_test": (10, 100, 0.7),
}
PAPER_TOTAL_MODELS = 13580
# 3.5절, 부록 E
PAPER_REAL = dict(digits=600, touches_per_digit=256, touches=153600, gel_swap_after=76800,
                  train_share=0.90, test_share=0.10)
# 부록 C
PAPER_CYCLEGAN = dict(depth_images=20000, real_images=20000)
# 부록 F 표 13·15 (스텝 제한)
PAPER_STEP_LIMITS = {
    "TactileMNIST": 16, "Starstruck": 32, "PrimitiveGeometries": 32,
    "Toolbox": 64, "ABCCenterOfMass": 32, "TactileMNISTVolume": 32,
    "PrimitiveGeometriesVolume": 32, "ABCVolume": 32,
    # 표 7·9 (ap_gym 이미지 환경)
    "CircleSquare": 16, "MNIST": 16, "CIFAR10": 16, "TinyImageNet": 16,
    "CIFAR10Search": 16, "TinyImageNetSearch": 16,
}
# v1(2025-06) 표 14·16의 스텝 제한 (판 비교용)
PAPER_V1_STEP_LIMITS = {"TactileMNIST": 16, "Starstruck": 32, "Toolbox": 64, "TactileMNISTVolume": 32}

# 4절, 부록 G 본문 숫자 (학습 끝 값)
PAPER_END_VALUES = {
    "Starstruck final acc (best vs RND) [%]": {"paper": (35, 37), "where": "4절"},
    "Toolbox final lin [cm] crossq/sac/rand": {"paper": (3.6, 3.8, 4.4), "where": "4절, 부록 G Pose estimation"},
    "Toolbox final ang [deg] crossq/sac/rand": {"paper": (74, 85, 89), "where": "4절, 부록 G Pose estimation"},
    "ABCCenterOfMass avg loss sac vs rand": {"paper": (0.54, 0.66), "where": "부록 G Center of mass"},
    "ABCCenterOfMass final lin [cm] sac vs rand": {"paper": (1.1, 1.4), "where": "부록 G Center of mass"},
    "TactileMNISTVolume avg err [cm3] crossq/sac/rand": {"paper": (1.0, 1.1, 1.3), "where": "부록 G Volume"},
    "ABCVolume final err [cm3] sac/crossq/rand": {"paper": (9.0, 9.2, 9.1), "where": "부록 G Volume"},
}
# 부록 H (5 시드, 2.0M–2.5M 스텝 평균)
PAPER_SIM2REAL = {
    "sac_full_real_final": (67.0, 3.6), "sac_full_real_avg": (54.9, 2.1), "sac_full_sim_final": (79.6, 2.1),
    "sac_taxim_sim_final": (84.4, 1.6), "sac_taxim_real_final": (11.9, 2.8),
    "sac_nooverlay_real_final": (40.3, 1.7), "sac_nooverlay_sim_final": (81.1, 1.8),
    "sac_raweval_real_final": (18.1, 3.4), "crossq_raweval_real_final": (15.4, 4.2),
    "crossq_full_real_final": (60.5, 3.2), "crossq_full_sim_final": (74.4, 2.4),
}
PAPER_SIM2REAL_RETAIN = {"sac": 84, "crossq": 81}
PAPER_VOLUME_S2R = {
    "sac_real_final_cm3": (1.54, 0.05), "crossq_real_final_cm3": (1.51, 0.04),
    "sac_sim_final_cm3": 1.00, "crossq_sim_final_cm3": 1.06,
    "sac_real_ratio": 1.08, "sac_sim_ratio": 1.10, "crossq_real_ratio": 1.19, "crossq_sim_ratio": 1.09,
    "sac_raw_real_final_cm3": (5.20, 0.94), "sac_raw_ratio": 2.27,
}

# 판별 수치 (4절·부록 G·H). 판 비교 표의 근거. 출처: paper_v{n}.txt
VERSION_TABLE = {
    "TMBS 환경 수": {"v1": 4, "v2": 4, "v3": 8, "v4": 8, "v5": 8, "v6": 8},
    "ap_gym 환경 수(서론 문장)": {"v1": "nine", "v2": "nine", "v3": 11, "v4": 11, "v5": 11, "v6": 11},
    "초록의 합성 모델 수": {"v1": "13,500", "v2": "13,500", "v3": "13,580", "v4": "13,580", "v5": "13,580", "v6": "13,580"},
    "기준선 이름": {"v1": "TAP", "v2": "TAP", "v3": "APPLE", "v4": "APPLE", "v5": "APPLE", "v6": "APPLE"},
    "집계 손실(그림 5)": {"v1": "없음", "v2": "없음", "v3": "있음", "v4": "있음", "v5": "있음", "v6": "있음"},
    "Toolbox 학습 스텝": {"v1": "10M", "v2": "10M", "v3": "5M(+10M)", "v4": "5M(+10M)", "v5": "5M(+10M)", "v6": "5M(+10M)"},
    "Toolbox CrossQ 최종 오차": {"v1": "-", "v2": "-", "v3": "3.4 cm, 63°", "v4": "3.4 cm, 63°", "v5": "3.6 cm, 74°", "v6": "3.6 cm, 74°"},
    "Toolbox RND 최종 오차": {"v1": "-", "v2": "-", "v3": "4.5 cm, 90°", "v4": "4.5 cm, 90°", "v5": "4.4 cm, 89°", "v6": "4.4 cm, 89°"},
    "Toolbox 10M SAC(10M 끝)": {"v1": "-", "v2": "-", "v3": "2.1 cm", "v4": "2.1 cm", "v5": "1.6 cm, 20°", "v6": "1.6 cm, 20°"},
    "ABCCenterOfMass 평균 손실 SAC": {"v1": "-", "v2": "-", "v3": 0.53, "v4": 0.54, "v5": 0.54, "v6": 0.54},
    "ABCVolume 최종 오차 SAC/CrossQ/RND [cm3]": {"v1": "-", "v2": "-", "v3": "7.8/-/10.1", "v4": "9.0/10.2/9.1", "v5": "9.0/9.2/9.1", "v6": "9.0/9.2/9.1"},
    "이미지 탐색 최고 방법": {"v1": "-", "v2": "-", "v3": "APPLE-SAC", "v4": "APPLE-CrossQ", "v5": "APPLE-CrossQ", "v6": "APPLE-CrossQ"},
    "sim-to-real 부록 H": {"v1": "없음", "v2": "없음", "v3": "없음", "v4": "구성 4개", "v5": "구성 3개", "v6": "구성 3개"},
    "SAC 실제 최종 정확도 [%]": {"v1": "-", "v2": "-", "v3": "-", "v4": "65.7±4.3", "v5": "67.0±3.6", "v6": "67.0±3.6"},
    "SAC 시뮬 최종 정확도 [%]": {"v1": "-", "v2": "-", "v3": "-", "v4": "77.7±1.1", "v5": "79.6±2.1", "v6": "79.6±2.1"},
    "overlay 제거 실제 [%]": {"v1": "-", "v2": "-", "v3": "-", "v4": "31.9±7.7", "v5": "40.3±1.7", "v6": "40.3±1.7"},
    "CrossQ 실제 최종 [%]": {"v1": "-", "v2": "-", "v3": "-", "v4": "51.2±4.6", "v5": "60.5±3.2", "v6": "60.5±3.2"},
    "CrossQ 시뮬 최종 [%]": {"v1": "-", "v2": "-", "v3": "-", "v4": "60.2±4.2", "v5": "74.4±2.4", "v6": "74.4±2.4"},
    "부피 실제 오차 SAC/CrossQ [cm3]": {"v1": "-", "v2": "-", "v3": "-", "v4": "1.60/1.83", "v5": "1.54/1.51", "v6": "1.54/1.51"},
    "표 15 Toolbox·TactileMNISTVolume 스텝": {"v1": "64/32", "v2": "64/32", "v3": "64/32", "v4": "64/32", "v5": "64/32", "v6": "64/32"},
    "실제 데이터 분할 문장": {"v1": "90/10", "v2": "90/10", "v3": "90/10", "v4": "90/10", "v5": "90/10", "v6": "90/10"},
}

PAPER_ENVS_TMBS = ["TactileMNIST", "Starstruck", "PrimitiveGeometries", "Toolbox", "ABCCenterOfMass",
                   "TactileMNISTVolume", "PrimitiveGeometriesVolume", "ABCVolume"]
PAPER_ENVS_AP = ["CircleSquare", "MNIST", "CIFAR10", "TinyImageNet", "CIFAR10Search", "TinyImageNetSearch",
                 "LightDark", "LIDARLocRoomsStatic", "LIDARLocMazeStatic", "LIDARLocRooms", "LIDARLocMaze"]
AP_VISION = {"LIDARLocRooms", "LIDARLocMaze"}
CLASSIFICATION = {"CircleSquare", "MNIST", "CIFAR10", "TinyImageNet", "TactileMNIST", "Starstruck",
                  "PrimitiveGeometries"}


# ---------------------------------------------------------------- 읽기
def env_dir(env: str) -> Path:
    for root in (TM, AP):
        if (root / env).is_dir():
            return root / env
    raise FileNotFoundError(env)


def methods(env: str) -> list[str]:
    return sorted(p.name for p in env_dir(env).iterdir() if p.is_dir())


def split_prefix(env: str, method: str) -> str:
    d = env_dir(env) / method
    return "eval" if (d / "eval_mean_loss_detailed.csv").exists() else "train"


def detailed(env: str, method: str, metric: str, base: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    d = (base if base is not None else env_dir(env)) / method
    a = np.genfromtxt(d / f"{metric}_detailed.csv", delimiter=",", skip_header=1)
    return a[:, 0], a[:, 1:]


def aggregated(env: str, method: str, metric: str, base: Path | None = None) -> np.ndarray:
    d = (base if base is not None else env_dir(env)) / method
    return np.genfromtxt(d / f"{metric}.csv", delimiter=",", skip_header=1)


# ---------------------------------------------------------------- 통계 도구
def welch(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    dfree = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else float("nan")
    q = stats.t.ppf(0.975, dfree) if se > 0 else float("nan")
    diff = a.mean() - b.mean()
    return {"diff": diff, "ci95": [diff - q * se, diff + q * se], "t": float(t.statistic), "df": dfree,
            "p": float(t.pvalue)}


def perm_exact(a: np.ndarray, b: np.ndarray) -> float:
    """두 표본 평균 차이의 정확 순열 검정(양측)."""
    x = np.concatenate([a, b])
    n = len(a)
    obs = abs(a.mean() - b.mean())
    cnt = tot = 0
    for idx in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool)
        m[list(idx)] = True
        d = abs(x[m].mean() - x[~m].mean())
        cnt += d >= obs - 1e-12
        tot += 1
    return cnt / tot


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def sd(x, ddof):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.std(ddof=ddof)) if len(x) > ddof else float("nan")


# ---------------------------------------------------------------- A. 데이터셋 산술
def dataset_arithmetic() -> dict:
    s = PAPER_MNIST3D_SPLITS
    total = sum(v[1] for v in s.values())
    per_class = sum(v[0] for v in s.values())
    shares = {k: round(100 * v[1] / total, 2) for k, v in s.items()}
    r = PAPER_REAL
    printed = s["printed_train"][1] + s["printed_test"][1]
    out = {
        "mnist3d_total_from_splits": total, "paper_total": PAPER_TOTAL_MODELS,
        "per_class_sum": per_class, "per_class_x10": per_class * 10,
        "shares_recomputed_pct": shares,
        "shares_paper_pct": {k: v[2] for k, v in s.items()},
        "rounded_share_sum": round(sum(v[2] for v in s.values()), 1),
        "real_touches_600x256": r["digits"] * r["touches_per_digit"],
        "gel_swap_is_half": r["touches"] / 2 == r["gel_swap_after"],
        "gel_swap_digits": r["gel_swap_after"] / r["touches_per_digit"],
        "touches_per_class": r["touches"] / 10, "digits_per_class": r["digits"] / 10,
        "printed_digits_from_table3": printed,
        "printed_train_share": s["printed_train"][1] / printed,
        "printed_test_share": s["printed_test"][1] / printed,
        "paper_stated_real_split": [r["train_share"], r["test_share"]],
        "real_split_if_90_10_digits": [r["digits"] * 0.9, r["digits"] * 0.1],
        "real_touches_by_table3_split": [s["printed_train"][1] * 256, s["printed_test"][1] * 256],
        "hf_rows_checked_2026_12_20": {  # Hugging Face datasets-server size API (rounds = digits)
            "tactile-mnist-mnist3d": {"train": 11480, "test": 1000, "holdout": 500, "printed_train": 500,
                                      "printed_test": 100},
            "tactile-mnist-touch-real-single-t256-320x240": {"train": 500, "test": 100},
            "tactile-mnist-touch-real-single-t256-64x64": {"train": 500, "test": 100},
        },
        "hf_sizes_gb_2026_12_20": {"mnist3d": 1.031, "real_seq_320x240": 21.167, "real_single_320x240": 0.844,
                                   "real_single_64x64": 0.133, "abc_dataset_small": 52.869},
        "hf_license_tag_2026_12_20": {"mnist3d": "cc-by-2.0", "real_seq/single": "cc-by-2.0",
                                      "wrench": "cc-by-2.0", "abc-dataset-small": "other"},
        "cyclegan_real_share_of_touches": PAPER_CYCLEGAN["real_images"] / r["touches"],
        "cyclegan_weights_in_repo_mb": [42.2, 42.2],
    }
    return out


# ---------------------------------------------------------------- B. 에피소드 길이 (loss 합 / loss 평균)
def episode_lengths() -> dict:
    res = {}
    for env in PAPER_ENVS_TMBS + PAPER_ENVS_AP:
        for m in methods(env):
            pre = split_prefix(env, m)
            _, L = detailed(env, m, f"{pre}_loss")
            _, ML = detailed(env, m, f"{pre}_mean_loss")
            ratio = L / ML
            res.setdefault(env, {})[m] = float(np.nanmedian(ratio))
    table = {}
    for env, d in res.items():
        vals = sorted(set(round(v, 2) for v in d.values()))
        table[env] = {"data_episode_length": vals, "paper_step_limit": PAPER_STEP_LIMITS.get(env),
                      "v1_step_limit": PAPER_V1_STEP_LIMITS.get(env)}
    code = {"Toolbox": 32, "TactileMNISTVolume": 16, "ABCVolume": 32, "TactileMNIST": 16,
            "Starstruck": 32, "PrimitiveGeometries": 32, "ABCCenterOfMass": 32, "PrimitiveGeometriesVolume": 32}
    docs = {"Toolbox": 64, "TactileMNISTVolume": 16}
    for env, v in code.items():
        table[env]["code_step_limit_3c16a6a"] = v
        if env in docs:
            table[env]["docs_step_limit_3c16a6a"] = docs[env]
    mismatches = [env for env, t in table.items()
                  if t["paper_step_limit"] is not None and t["data_episode_length"] != [float(t["paper_step_limit"])]]
    return {"per_env": table, "mismatch_envs": mismatches,
            "history": {"ae7e5478a8 (2026-10-12)": "Reduced episode length of pose estimation envs to 32 steps",
                        "f72eac7085 (2026-10-12)": "Set step limit of all TactileMNIST environments to 16",
                        "e64f6396ea (2025-11-19)": "Toolbox 64, TactileMNISTVolume 32"}}


# ---------------------------------------------------------------- C. 학습 끝 값 (본문 숫자)
def end_values() -> dict:
    def last(env, m, metric, scale=1.0):
        a = aggregated(env, m, metric)
        return float(a[-1, 1] * scale), float(a[-1, 2] * scale)

    out = {}
    ss = {m: last("Starstruck", m, "eval_final", 100) for m in ["crossq", "sac", "rand_act"]}
    out["Starstruck final acc [%]"] = ss
    out["Toolbox final lin [cm]"] = {m: last("Toolbox", m, "train_final_lin", 100) for m in ["crossq", "sac", "rand_act"]}
    out["Toolbox final ang [deg]"] = {m: last("Toolbox", m, "train_final_ang", 180 / math.pi)
                                      for m in ["crossq", "sac", "rand_act"]}
    out["ABCCenterOfMass final lin [cm]"] = {m: last("ABCCenterOfMass", m, "eval_final_lin", 100)
                                             for m in ["crossq", "sac", "rand_act"]}
    out["TactileMNISTVolume avg err [cm3]"] = {m: last("TactileMNISTVolume", m, "eval_avg_cm3")
                                               for m in ["crossq", "sac", "rand_act"]}
    out["TactileMNISTVolume final err [cm3]"] = {m: last("TactileMNISTVolume", m, "eval_final_cm3")
                                                 for m in ["crossq", "sac", "rand_act"]}
    out["ABCVolume final err [cm3]"] = {m: last("ABCVolume", m, "eval_final_cm3") for m in ["crossq", "sac", "rand_act"]}
    out["PrimitiveGeometries final acc [%]"] = {m: last("PrimitiveGeometries", m, "eval_final", 100)
                                                for m in ["crossq", "sac", "rand_act"]}
    out["TactileMNIST final acc [%]"] = {m: last("TactileMNIST", m, "eval_final", 100)
                                         for m in ["crossq", "sac", "rand_act"]}
    out["TactileMNIST avg acc [%]"] = {m: last("TactileMNIST", m, "eval_avg", 100) for m in ["crossq", "sac", "rand_act"]}
    # 시드별 끝 값과 검정 (Starstruck: 최고 방법 대 RND)
    tests = {}
    for env, metric, scale in [("Starstruck", "eval_final", 100), ("PrimitiveGeometries", "eval_final", 100),
                               ("TactileMNIST", "eval_final", 100), ("Toolbox", "train_final_ang", 180 / math.pi),
                               ("Toolbox", "train_final_lin", 100), ("ABCVolume", "eval_final_cm3", 1.0),
                               ("TactileMNISTVolume", "eval_avg_cm3", 1.0), ("ABCCenterOfMass", "eval_final_lin", 100)]:
        per = {m: detailed(env, m, metric)[1][-1] * scale for m in ["crossq", "sac", "rand_act"]}
        for m in ["crossq", "sac"]:
            w = welch(per[m], per["rand_act"])
            tests[f"{env}:{metric}:{m}_vs_rand"] = {
                "seeds_" + m: per[m].round(4).tolist(), "seeds_rand": per["rand_act"].round(4).tolist(),
                **{k: (np.round(v, 4).tolist() if isinstance(v, list) else round(float(v), 5)) for k, v in w.items()},
                "perm_p": perm_exact(per[m], per["rand_act"])}
    out["seed_tests_end_of_training"] = tests
    out["paper"] = PAPER_END_VALUES
    return out


# ---------------------------------------------------------------- D. 그림 5 근사 (학습 평균 손실, 1에서 자름)
def fig5() -> dict:
    per_env = {}
    for env in PAPER_ENVS_AP + PAPER_ENVS_TMBS:
        for m in methods(env):
            pre = split_prefix(env, m)
            x, ML = detailed(env, m, f"{pre}_mean_loss")
            clipped = np.minimum(ML, 1.0)
            seed_vals = np.nanmean(clipped, axis=0)
            valid_pts = (~np.isnan(ML)).sum(axis=0).tolist()
            per_env.setdefault(env, {})[m] = {
                "split": pre, "seed_values": seed_vals.round(4).tolist(), "mean": float(np.mean(seed_vals)),
                "sd_ddof0": sd(seed_vals, 0), "sd_ddof1": sd(seed_vals, 1), "valid_points_per_seed": valid_pts,
                "unclipped_mean": float(np.mean(np.nanmean(ML, axis=0)))}
    # 묶음 집계: 과제 평균, sqrt(평균 분산)
    groups = {"ap_gym (all)": PAPER_ENVS_AP, "ap_gym (no vision)": [e for e in PAPER_ENVS_AP if e not in AP_VISION],
              "TMBS": PAPER_ENVS_TMBS}
    agg = {}
    for g, envs in groups.items():
        for m in ["crossq", "sac", "rand_act", "ppo", "ham"]:
            if not all(m in per_env[e] for e in envs):
                continue
            means = [per_env[e][m]["mean"] for e in envs]
            vars0 = [per_env[e][m]["sd_ddof0"] ** 2 for e in envs]
            agg.setdefault(g, {})[m] = {"mean": float(np.mean(means)), "sd_sqrt_mean_var": float(np.sqrt(np.mean(vars0))),
                                        "n_envs": len(envs)}
    # 본문 주장 점검
    claims = {}
    # (1) 이미지 탐색·TinyImageNet: 최고 방법이 RND보다 평균 손실을 0.05 이하로만 낮춤
    for env in ["TinyImageNet", "CIFAR10Search", "TinyImageNetSearch"]:
        best = min((per_env[env][m]["mean"], m) for m in per_env[env] if m != "rand_act")
        claims[f"{env}: RND - best"] = {"best": best[1], "gap": per_env[env]["rand_act"]["mean"] - best[0]}
    # (2) HAM이 분류 환경에서 RND보다 나은 곳 / PPO가 나은 곳
    for m in ["ham", "ppo"]:
        better = [e for e in PAPER_ENVS_AP if e in CLASSIFICATION and m in per_env[e]
                  and per_env[e][m]["mean"] < per_env[e]["rand_act"]["mean"]]
        claims[f"{m} better than RND (classification)"] = better
    # (3) off-policy(APPLE-SAC/CrossQ) 대 on-policy(HAM/PPO)
    rows = []
    for e in PAPER_ENVS_AP:
        if "ham" not in per_env[e]:
            continue
        on = min(per_env[e][m]["mean"] for m in ["ham", "ppo"])
        for m in ["crossq", "sac"]:
            rows.append({"env": e, "method": m, "off": per_env[e][m]["mean"], "best_on": on,
                         "off_better": per_env[e][m]["mean"] < on})
    claims["off-policy vs best on-policy"] = rows
    return {"per_env": per_env, "aggregates": agg, "claims": claims}


# ---------------------------------------------------------------- E. 시드 5개로 구분되는가 (학습 평균 손실)
def seed_tests(f5: dict) -> dict:
    rows = []
    for env in PAPER_ENVS_AP + PAPER_ENVS_TMBS:
        d = f5["per_env"][env]
        r = np.array(d["rand_act"]["seed_values"])
        for m in ["crossq", "sac"]:
            a = np.array(d[m]["seed_values"])
            w = welch(a, r)
            rows.append({"env": env, "method": m, "mean": d[m]["mean"], "rand_mean": d["rand_act"]["mean"],
                         "diff": w["diff"], "ci95": w["ci95"], "p_welch": w["p"], "p_perm": perm_exact(a, r)})
    adj_w = holm([x["p_welch"] for x in rows])
    adj_p = holm([x["p_perm"] for x in rows])
    for x, aw, ap in zip(rows, adj_w, adj_p):
        x["p_welch_holm"] = aw
        x["p_perm_holm"] = ap
    lower = [x for x in rows if x["diff"] < 0]
    summary = {
        "n_tests": len(rows),
        "active_lower_loss_than_rand": len(lower),
        "welch_p<0.05_raw": sum(x["p_welch"] < 0.05 and x["diff"] < 0 for x in rows),
        "welch_holm<0.05": sum(x["p_welch_holm"] < 0.05 and x["diff"] < 0 for x in rows),
        "perm_holm<0.05": sum(x["p_perm_holm"] < 0.05 and x["diff"] < 0 for x in rows),
        "perm_min_p_5v5": 2 / math.comb(10, 5),
        "active_higher_loss_than_rand": [f'{x["env"]}:{x["method"]}' for x in rows if x["diff"] > 0],
    }
    # 묶음별: 최고 능동 방법 대 RND, 환경 쌍을 단위로 한 부호 검정
    by_env = {}
    for x in rows:
        by_env.setdefault(x["env"], []).append(x)
    best_rows = []
    for env, xs in by_env.items():
        b = min(xs, key=lambda z: z["mean"])
        best_rows.append({"env": env, "best": b["method"], "diff": b["diff"], "p_welch_holm": b["p_welch_holm"]})
    k = sum(b["diff"] < 0 for b in best_rows)
    summary["best_active_better_envs"] = k
    summary["sign_test_p"] = float(stats.binomtest(k, len(best_rows), 0.5).pvalue)
    # 순위 안정성: 시드 5개를 복원 추출(부트스트랩)해 최고 방법이 그대로 1등인 비율
    rng = np.random.default_rng(RNG_SEED)
    stab = {}
    for env in PAPER_ENVS_TMBS + PAPER_ENVS_AP:
        d = f5["per_env"][env]
        ms = [m for m in ["crossq", "sac", "rand_act"] if m in d]
        vals = {m: np.array(d[m]["seed_values"]) for m in ms}
        top = min(ms, key=lambda m: d[m]["mean"])
        B = 4000
        hits = 0
        for _ in range(B):
            means = {m: rng.choice(vals[m], size=len(vals[m]), replace=True).mean() for m in ms}
            hits += min(means, key=means.get) == top
        stab[env] = {"top": top, "p_top_stays_top": hits / B}
    return {"rows": rows, "summary": summary, "best_per_env": best_rows, "rank_stability_bootstrap": stab,
            "bootstrap_B": 4000, "rng_seed": RNG_SEED}


# ---------------------------------------------------------------- F. sim-to-real (부록 H)
def window_mean(x, Y, lo=2.0e6, hi=2.5e6):
    m = (x >= lo) & (x <= hi)
    return np.nanmean(Y[m], axis=0), int(m.sum())


def sim2real() -> dict:
    out = {}
    base_c = TM / "TactileMNISTRealSnap-CycleGAN"
    abl = TM / "sim2real-ablations"
    specs = {
        "sac_full_real_final": (base_c, "sac", "eval_final"), "sac_full_real_avg": (base_c, "sac", "eval_avg"),
        "sac_full_sim_final": (base_c, "sac", "train_final"),
        "crossq_full_real_final": (base_c, "crossq", "eval_final"),
        "crossq_full_sim_final": (base_c, "crossq", "train_final"),
        "sac_nooverlay_real_final": (abl / "NoOverlay", "sac", "eval_final"),
        "sac_nooverlay_sim_final": (abl / "NoOverlay", "sac", "train_final"),
        "sac_raweval_real_final": (abl / "RawEval", "sac", "eval_final"),
        "sac_taxim_real_final": (abl / "TaximRawEval", "sac", "eval_final"),
        "sac_taxim_sim_final": (abl / "TaximRawEval", "sac", "train_final"),
    }
    for k, (b, m, metric) in specs.items():
        x, Y = detailed("", m, metric, base=b)
        w, n = window_mean(x, Y)
        lastv = Y[-1]
        out[k] = {"seeds_window": (100 * w).round(2).tolist(), "points_in_window": n,
                  "mean_window": float(100 * w.mean()), "sd0_window": 100 * sd(w, 0), "sd1_window": 100 * sd(w, 1),
                  "mean_last": float(100 * np.nanmean(lastv)), "sd0_last": 100 * sd(lastv, 0),
                  "paper": PAPER_SIM2REAL.get(k)}
    out["crossq_raweval_real_final"] = {"paper": PAPER_SIM2REAL["crossq_raweval_real_final"],
                                        "note": "저장소 sim2real-ablations에 CrossQ RawEval 곡선 없음"}
    for m in ["sac", "crossq"]:
        out[f"{m}_retention_pct"] = {"recomputed": 100 * out[f"{m}_full_real_final"]["mean_window"]
                                     / out[f"{m}_full_sim_final"]["mean_window"],
                                     "from_paper_numbers": 100 * PAPER_SIM2REAL[f"{m}_full_real_final"][0]
                                     / PAPER_SIM2REAL[f"{m}_full_sim_final"][0],
                                     "paper": PAPER_SIM2REAL_RETAIN[m]}
    # 실제 시험 표본 크기: 시험 숫자 100개(10/class), 에피소드마다 숫자 하나. 시드별 평가 에피소드 수는 논문에 없음.
    out["real_test_digits"] = 100
    out["wilson_if_n100_at_67pct"] = wilson(67, 100)
    # 부피 (TactileMNISTVolumeRealSnap-CycleGAN)
    bv = TM / "TactileMNISTVolumeRealSnap-CycleGAN"
    vol = {}
    for m in ["sac", "crossq"]:
        for metric in ["eval_final_cm3", "train_final_cm3", "eval_final_rel", "train_final_rel"]:
            x, Y = detailed("", m, metric, base=bv)
            w, n = window_mean(x, Y)
            vol[f"{m}:{metric}"] = {"mean_last": float(np.nanmean(Y[-1])), "sd0_last": sd(Y[-1], 0),
                                    "sd1_last": sd(Y[-1], 1), "mean_window": float(w.mean()), "sd0_window": sd(w, 0)}
    vol["paper"] = PAPER_VOLUME_S2R
    vol["raw_eval_note"] = "부피 RawEval(왕복 없이 원본 실제 이미지) 곡선은 저장소에 없음"
    out["volume"] = vol
    # 시뮬과 실제의 간격을 시드 단위로: SAC 실제 대 시뮬 (같은 시드의 쌍)
    a = np.array(out["sac_full_real_final"]["seeds_window"])
    b = np.array(out["sac_full_sim_final"]["seeds_window"])
    t = stats.ttest_rel(a, b)
    out["sac_real_minus_sim_paired"] = {"diff_mean": float((a - b).mean()), "t": float(t.statistic), "p": float(t.pvalue)}
    # 구성 요소 제거 효과 (실제 정확도, 전체 대비)
    full = np.array(out["sac_full_real_final"]["seeds_window"])
    abl_rows = {}
    for k in ["sac_nooverlay_real_final", "sac_raweval_real_final", "sac_taxim_real_final"]:
        v = np.array(out[k]["seeds_window"])
        w = welch(full, v)
        abl_rows[k] = {"drop_pp": w["diff"], "ci95": w["ci95"], "p": w["p"], "p_perm": perm_exact(full, v)}
    out["ablation_drop_vs_full"] = abl_rows
    return out


# ---------------------------------------------------------------- G. 그림 28 (접촉 수에 따른 정확도)
def fig28() -> dict:
    out = {}
    for m in ["sac", "crossq", "rand_act"]:
        acc = aggregated("TactileMNIST", m, "eval_acc_vec")
        clp = aggregated("TactileMNIST", m, "eval_clp_vec")
        a = acc[:, 1]
        reach50 = int(np.argmax(a >= 0.5)) + 1 if np.any(a >= 0.5) else None
        out[m] = {"acc_by_touch": a.round(4).tolist(), "acc_sd": acc[:, 2].round(4).tolist(),
                  "p_correct_by_touch": clp[:, 1].round(4).tolist(), "final": float(a[-1]),
                  "mean_over_steps": float(a.mean()), "touches_to_50pct": reach50}
    out["gap_final_sac_minus_rand_pp"] = 100 * (out["sac"]["final"] - out["rand_act"]["final"])
    out["gap_mean_sac_minus_rand_pp"] = 100 * (out["sac"]["mean_over_steps"] - out["rand_act"]["mean_over_steps"])
    return out


# ---------------------------------------------------------------- H. 실패한 시드·시드 수
def seed_counts() -> dict:
    out = {}
    for env in PAPER_ENVS_AP + PAPER_ENVS_TMBS:
        for m in methods(env):
            pre = split_prefix(env, m)
            x, ML = detailed(env, m, f"{pre}_mean_loss")
            nan = np.isnan(ML).sum(axis=0)
            if nan.any():
                last_x = [float(x[~np.isnan(ML[:, i])].max()) for i in range(ML.shape[1])]
                out[f"{env}:{m}"] = {"nan_points_per_seed": nan.tolist(), "last_step_per_seed": last_x}
    return out


# ---------------------------------------------------------------- I. 코드에서 나온 물리 상수
def code_constants() -> dict:
    # tactile_perception_vector_env.py __calculate_max_distance_scalar (전이 시간 0.2 s, 가속 4 m/s^2, 최고 속도 0.2 m/s)
    T, a, v = 0.2, 4.0, 0.2
    half = T / 2
    ta = min(v / a, half)
    dmax = (half - ta) * v + 0.5 * a * ta ** 2
    cell = np.array([0.12, 0.12])
    pad = np.array([0.003, 0.003]) + np.array([0.032, 0.028]) / 2 + 0.005 / 2
    reach = cell - 2 * pad
    surf = np.array([0.01888, 0.01416])
    return {"max_linear_move_per_step_m": dmax, "full_symmetric_profile_m": 2 * dmax,
            "reachable_xy_m": reach.round(4).tolist(), "sensor_surface_m": surf.tolist(),
            "touch_area_share_of_cell": float(surf.prod() / cell.prod()),
            "max_coverage_16_touches": float(16 * surf.prod() / cell.prod()),
            "action_reg_code": "-1e-3 * mean(a^2) (성분 평균)", "action_reg_paper": "-1e-3 * ||a||^2 (표 12·14)"}


def realsnap_exhaustion_mc(n=200000) -> dict:
    """RealSnap: 첫 창 0–15에서 고르고 이후 다음 16개 중 하나. 창 안 위치가 i.i.d.면 고른 순번은 균등.
    에피소드 중 남은 터치가 창 하나보다 적어지면(로그에서 빠짐) 끝나는 확률."""
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, 16, n)
    hit = np.zeros(n, bool)
    for step in range(16):
        idx = idx + rng.integers(1, 17, n)
        exhausted = idx + 1 + 16 > 256
        hit |= exhausted & (step < 15)
    return {"p_exhausted_before_step16": float(hit.mean()), "mean_final_index": float(idx.mean()), "n": n,
            "rng_seed": RNG_SEED}


def main():
    res = {"meta": {"paper": "arXiv:2506.06361v6", "repo_commits": {
        "tactile-mnist": "3c16a6a726ad566e64646cd27bebf11d8cd7a221",
        "active-perception-gym": "65799372eed247d3d890269b4f28d9660e27efe0",
        "apple": "b1792d947c3c17dc0af0fb91d314a36ce8c31bff"},
        "note": "기준선 곡선은 저장소의 평활·재표집 CSV. 그림 5 값은 곡선을 1에서 자른 근사(상한 쪽)."}}
    res["A_dataset"] = dataset_arithmetic()
    res["B_episode_lengths"] = episode_lengths()
    res["C_end_values"] = end_values()
    f5 = fig5()
    res["D_fig5"] = f5
    res["E_seed_tests"] = seed_tests(f5)
    res["F_sim2real"] = sim2real()
    res["G_fig28"] = fig28()
    res["H_seed_counts"] = seed_counts()
    res["I_code_constants"] = code_constants()
    res["J_realsnap_mc"] = realsnap_exhaustion_mc()
    res["K_version_table"] = VERSION_TABLE

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=conv), encoding="utf-8")
    # 짧은 요약
    e = res["E_seed_tests"]["summary"]
    print("episode length mismatches:", res["B_episode_lengths"]["mismatch_envs"])
    print("seed tests:", e)
    s = res["F_sim2real"]
    for k in ["sac_full_real_final", "sac_full_sim_final", "crossq_full_real_final", "crossq_full_sim_final",
              "sac_nooverlay_real_final", "sac_raweval_real_final", "sac_taxim_real_final", "sac_taxim_sim_final"]:
        print(k, round(s[k]["mean_window"], 1), round(s[k]["sd0_window"], 1), round(s[k]["sd1_window"], 1),
              "paper", s[k]["paper"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
