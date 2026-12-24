"""RoboAlign-R1 (arXiv:2605.03821 v2) 표·본문 수치 재계산과 일관성 검사.

논문 수치는 원문 v2(paper/paper.txt)에서 옮겨 적었다. v1과 표 값은 같다(01 §6).
결과: analysis/recompute_results.json
실행: python3 analysis/recompute.py   (numpy, scipy, 1초 안팎)

V1  표 1: 여섯 차원 합 = 합계, 합계 표준편차와 차원 표준편차의 관계(암시 평균 상관), 머리 수치(+10.1%, +7.5%, +4.6%)의 단위,
    표본 수 가정별 Welch 검정
V2  표 2: 2위 대비 개선률, PSNR과 10log10(1/MSE)의 관계, 표본 수 가정별 Welch, p < 0.05에 필요한 표본 수
V3  표 3(a): SWR 품질 차이(+2.8%, -9.8% 등)와 300 에피소드 가정 Welch·Holm
V4  표 3(b)·23·24·25: 시간·처리량·메모리·재인코딩 횟수·프롬프트 길이 공식, 학습 시퀀스 길이와의 관계
V5  표 4: 일회 증류 대 온라인 반복 증류
V6  표 31: 판정기 상관의 Fisher 95% 구간(n = 50), 쌍 정확도의 분모, 의존 상관 차이(Steiger, 판정기 사이 상관 가정)
V7  표 32: 사람 평가 비율의 분모 탐색, 승·무·패, 부호 검정, Wilson 구간, Holm
V8  표 27과 부록 J.2 본문: 벤치마크 구성
V9  학생 보상 모델 매개변수(약 98M, 학습 40.6M)와 교사 LoRA 매개변수(약 160M), 비용 표 21·22
V10 세계 모델 매개변수(약 1.38억), 토큰 수와 학습 시간
V11 교사 LoRA 학습 31분이 요구하는 연산 효율(토큰 수 가정)
V12 명제 1·따름정리 1–2: 같은 가정에서 AR 상한과 SWR 상한, 2차 도함수 부호, W* 예시
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
R = {}

DIMS = ["Instr", "Manip", "ActOut", "Temp", "Contact", "Phys"]
RUBRIC_MAX = [3, 2, 1, 1, 1, 2]

# 표 1 (mean, std) 여섯 차원 + 합계, 묶음
T1 = {
    "Kling 2.6": ([(2.42, .09), (1.38, .10), (.46, .08), (.58, .07), (.82, .06), (1.18, .11)], (6.84, .22), "closed"),
    "Runway Gen-4.5": ([(2.34, .10), (1.29, .09), (.43, .07), (.55, .08), (.79, .06), (1.12, .10)], (6.52, .24), "closed"),
    "MiniMax Hailuo 02": ([(2.18, .11), (1.17, .10), (.38, .07), (.47, .09), (.71, .08), (1.01, .12)], (5.92, .28), "closed"),
    "Luma Dream Machine": ([(2.03, .12), (1.08, .11), (.35, .08), (.44, .09), (.69, .08), (.92, .12)], (5.51, .30), "closed"),
    "HunyuanVideo-I2V": ([(1.20, .28), (.40, .22), (.24, .08), (.56, .15), (.96, .08), (1.56, .15)], (4.92, .63), "open"),
    "LTX-Video": ([(2.28, .07), (1.32, .07), (.52, .07), (.26, .05), (.28, .10), (1.00, .18)], (5.66, .36), "open"),
    "Stable Video Diffusion XT": ([(1.84, .15), (.98, .13), (.46, .08), (.06, .08), (.36, .20), (.58, .20)], (4.28, .74), "open"),
    "Mochi-1": ([(1.83, .12), (.91, .10), (.31, .07), (.39, .08), (.61, .07), (.82, .11)], (4.87, .29), "open"),
    "I2VGen-XL": ([(1.56, .15), (.66, .14), (.32, .04), (.00, .00), (.44, .19), (.56, .16)], (3.54, .57), "open"),
    "CogVideoX-I2V": ([(1.94, .21), (1.00, .14), (.40, .18), (.42, .16), (.92, .07), (1.24, .19)], (5.92, .75), "open"),
    "OpenSora-I2V": ([(1.58, .13), (.82, .11), (.27, .06), (.31, .07), (.53, .08), (.71, .10)], (4.22, .30), "open"),
    "OpenSora-Plan-I2V": ([(1.79, .12), (.89, .10), (.30, .07), (.37, .08), (.60, .08), (.81, .11)], (4.76, .29), "open"),
    "RLVR-World": ([(2.29, .10), (1.31, .09), (.44, .07), (.43, .08), (.84, .06), (1.19, .10)], (6.54, .23), "embodied"),
    "iVideoGPT": ([(2.60, .11), (1.60, .11), (.70, .11), (.74, .14), (.56, .10), (1.54, .15)], (7.74, .62), "embodied"),
    "RoboDreamer": ([(2.02, .16), (1.02, .16), (.34, .05), (.32, .12), (.04, .05), (.70, .17)], (4.44, .56), "embodied"),
    "Vid2World": ([(2.18, .10), (1.08, .04), (.40, .09), (.22, .07), (.98, .04), (1.04, .14)], (5.90, .30), "embodied"),
    "Wan2.2-TI2V-5B (LoRA)": ([(2.40, .09), (1.02, .11), (.41, .08), (.24, .10), (.98, .05), (.96, .12)], (6.01, .24), "extra"),
    "RoboAlign-R1": ([(2.72, .06), (1.72, .07), (.72, .05), (.78, .05), (1.00, .04), (1.58, .07)], (8.52, .15), "ours"),
}
N_GRID = [3, 5, 10, 20, 30, 50, 100, 300]


def welch(m1, s1, n1, m2, s2, n2):
    se = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    if se == 0:
        return None
    t = (m1 - m2) / se
    df = (s1 ** 2 / n1 + s2 ** 2 / n2) ** 2 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1))
    return {"t": round(t, 3), "df": round(df, 1), "p": float(2 * stats.t.sf(abs(t), df))}


def n_needed(m1, s1, m2, s2, alpha=0.05):
    """같은 n의 두 집단 Welch 양측 p < alpha가 되는 가장 작은 n (2..100000)."""
    for n in range(2, 100001):
        w = welch(m1, s1, n, m2, s2, n)
        if w and w["p"] < alpha:
            return n
    return None


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


# ---------------- V1 표 1 ----------------
v1 = {"rows": {}}
for name, (dims, (tm, ts), grp) in T1.items():
    means = [m for m, _ in dims]
    sds = [s for _, s in dims]
    ssum = sum(means)
    var_ind = sum(s * s for s in sds)
    cross = ((sum(sds)) ** 2 - var_ind) / 2
    rho = (ts ** 2 - var_ind) / (2 * cross) if cross > 0 else None
    v1["rows"][name] = {
        "sum_of_dims": round(ssum, 3), "reported_total": tm, "sum_minus_total": round(ssum - tm, 3),
        "sd_if_independent": round(math.sqrt(var_ind), 3), "sd_upper_bound_sum_sd": round(sum(sds), 3),
        "reported_total_sd": ts, "implied_mean_corr_between_dims": None if rho is None else round(rho, 3),
        "total_sd_within_bounds": ts <= sum(sds) + 1e-9,
    }
ours, ivg = T1["RoboAlign-R1"], T1["iVideoGPT"]
head = {}
for idx, lab in [(None, "Total"), (1, "Manip"), (0, "Instr")]:
    if idx is None:
        (m1, s1), (m2, s2), rng = ours[1], ivg[1], 10
    else:
        (m1, s1), (m2, s2), rng = ours[0][idx], ivg[0][idx], RUBRIC_MAX[idx]
    head[lab] = {
        "ours": m1, "ivideogpt": m2, "abs_diff": round(m1 - m2, 3),
        "relative_pct": round(100 * (m1 - m2) / m2, 2),
        "pct_points_of_rubric_range": round(100 * (m1 - m2) / rng, 2),
        "welch_p_by_n_per_arm": {n: welch(m1, s1, n, m2, s2, n)["p"] for n in N_GRID},
        "n_needed_p05": n_needed(m1, s1, m2, s2),
    }
head["Total"]["sd_reduction_pct"] = round(100 * (1 - ours[1][1] / ivg[1][1]), 2)
# 여섯 차원 + 합계, n = 5 / 30 가정에서 Holm
for n in (5, 30):
    ps = [welch(ours[0][i][0], ours[0][i][1], n, ivg[0][i][0], ivg[0][i][1], n)["p"] for i in range(6)]
    ps.append(welch(ours[1][0], ours[1][1], n, ivg[1][0], ivg[1][1], n)["p"])
    head[f"holm_7_tests_n{n}"] = dict(zip(DIMS + ["Total"], [round(x, 5) for x in holm(ps)]))
# 차원별로 R1이 1위인지와 2위와의 차이
best = {}
for i, d in enumerate(DIMS):
    vals = sorted(((v[0][i][0], k) for k, v in T1.items()), reverse=True)
    best[d] = {"first": vals[0][1], "first_val": vals[0][0], "second": vals[1][1], "second_val": vals[1][0],
               "gap": round(vals[0][0] - vals[1][0], 3)}
head["per_dim_top2"] = best
head["kling_gap"] = round(ours[1][0] - T1["Kling 2.6"][1][0], 3)
head["rlvr_minus_ivideogpt_total"] = round(T1["RLVR-World"][1][0] - ivg[1][0], 3)
v1["headline"] = head
v1["all_sums_match"] = all(abs(r["sum_minus_total"]) < 0.0051 for r in v1["rows"].values())
v1["note"] = "표 1의 표본 수(에피소드 수·반복 수)는 논문에 없다. Welch는 두 집단 같은 n 가정."
R["V1_table1"] = v1

# ---------------- V2 표 2 ----------------
T2 = {  # (MSE, PSNR, SSIM, LPIPS) each (m, s); RT-1 then Bridge
    "RLVR-World": [[(.0125, .0017), (19.47, 1.30), (.736, .035), (.182, .014)], [(.0139, .0021), (19.06, 1.38), (.721, .040), (.178, .014)]],
    "iVideoGPT": [[(.0128, .0018), (19.36, 1.32), (.732, .036), (.188, .015)], [(.0438, .0025), (15.98, 1.52), (.558, .042), (.435, .021)]],
    "RoboDreamer": [[(.0171, .0024), (18.12, 1.56), (.671, .046), (.231, .019)], [(.0184, .0027), (17.86, 1.69), (.649, .051), (.224, .018)]],
    "Vid2World": [[(.0138, .0019), (19.03, 1.37), (.721, .038), (.196, .016)], [(.0145, .0022), (18.92, 1.43), (.711, .041), (.188, .015)]],
    "Wan2.2-TI2V-5B (LoRA)": [[(.0131, .0018), (19.31, 1.29), (.729, .037), (.184, .015)], [(.0141, .0021), (19.02, 1.39), (.718, .040), (.182, .014)]],
    "RoboAlign-R1": [[(.0121, .0016), (19.72, 1.26), (.745, .032), (.173, .013)], [(.0127, .0019), (20.00, 1.31), (.731, .037), (.175, .013)]],
}
METRICS = ["MSE", "PSNR", "SSIM", "LPIPS"]
LOWER = {"MSE": True, "PSNR": False, "SSIM": False, "LPIPS": True}
v2 = {"columns": {}, "psnr_vs_mean_mse": {}}
for di, ds in enumerate(["RT-1", "Bridge"]):
    for mi, met in enumerate(METRICS):
        rows = sorted(((T2[k][di][mi][0], k) for k in T2), reverse=not LOWER[met])
        (b, bk), (s2_, sk) = rows[0], rows[1]
        sb, ss = T2[bk][di][mi][1], T2[sk][di][mi][1]
        rel = (s2_ - b) / s2_ if LOWER[met] else (b - s2_) / s2_
        v2["columns"][f"{ds}/{met}"] = {
            "best": bk, "second": sk, "best_val": b, "second_val": s2_, "relative_pct": round(100 * rel, 2),
            "cohen_d": round(abs(b - s2_) / math.sqrt((sb ** 2 + ss ** 2) / 2), 3),
            "welch_p_n5": welch(b, sb, 5, s2_, ss, 5)["p"], "welch_p_n30": welch(b, sb, 30, s2_, ss, 30)["p"],
            "n_needed_p05": n_needed(b, sb, s2_, ss),
        }
    for k in T2:
        mse, psnr = T2[k][di][0][0], T2[k][di][1][0]
        v2["psnr_vs_mean_mse"][f"{ds}/{k}"] = {"psnr_reported": psnr, "psnr_of_mean_mse": round(10 * math.log10(1 / mse), 2),
                                               "gap_db": round(psnr - 10 * math.log10(1 / mse), 2)}
v2["text_claims"] = {
    "RT-1 LPIPS -4.9% vs runner-up": round(100 * (0.182 - 0.173) / 0.182, 2),
    "Bridge MSE -8.7% vs runner-up": round(100 * (0.0139 - 0.0127) / 0.0139, 2),
}
v2["all_psnr_above_mean_mse_psnr"] = all(x["gap_db"] > 0 for x in v2["psnr_vs_mean_mse"].values())
v2["note"] = "PSNR 평균은 10log10(1/평균 MSE)보다 크거나 같아야 한다(Jensen). 표 2의 표본 수는 논문에 없다."
R["V2_table2"] = v2

# ---------------- V3 표 3(a) ----------------
T3 = {"SSIM": ((.7526, .084), (.7735, .072), False), "PSNR": ((20.49, 3.22), (21.11, 3.23), False),
      "LPIPS": ((.2078, .071), (.1875, .064), True), "ROI-PSNR": ((16.86, 3.49), (17.48, 3.53), False),
      "ROI-LPIPS": ((.1027, .042), (.0902, .039), True)}
v3 = {}
ps = []
for k, ((am, asd), (sm, ssd), low) in T3.items():
    w = welch(sm, ssd, 300, am, asd, 300)
    v3[k] = {"AR": am, "SWR": sm, "delta": round(sm - am, 4), "relative_pct": round(100 * (sm - am) / am, 2),
             "welch_unpaired_n300": w, "cohen_d": round((sm - am) / math.sqrt((asd ** 2 + ssd ** 2) / 2), 3)}
    ps.append(w["p"])
for k, h in zip(T3, holm(ps)):
    v3[k]["holm_p"] = h
v3["note"] = "300 에피소드를 한 집단 n으로 본 비대응 Welch. 같은 에피소드의 대응 비교라면 p는 더 작다. 창 크기별 품질 수치는 논문에 없다."
R["V3_table3a"] = v3

# ---------------- V4 효율 표 3(b)·23·24·25 ----------------
T23 = {"AR": dict(t=5.646, fps=5.31, peak=34206, mean_p=2722, max_p=4070, ms=182.2, nre=0, re=0.0),
       4: dict(t=5.863, fps=5.12, peak=32066, mean_p=1506, max_p=1652, ms=174.7, nre=7, re=99.8),
       6: dict(t=5.709, fps=5.26, peak=32781, mean_p=1606, max_p=1838, ms=175.7, nre=4, re=73.8),
       8: dict(t=5.858, fps=5.13, peak=33493, mean_p=1680, max_p=2024, ms=181.5, nre=3, re=68.3),
       10: dict(t=5.740, fps=5.23, peak=34214, mean_p=1792, max_p=2210, ms=180.7, nre=2, re=48.3),
       15: dict(t=5.732, fps=5.23, peak=34209, mean_p=2024, max_p=2675, ms=181.7, nre=1, re=87.0)}
FR, NC, PER = 30, 1280, 80 + 13
S_TRAIN, MAXPOS = 1280 + 7 * 93, 8192


def prompt_lengths(W, T=FR):
    """프레임 t를 만들 때의 프롬프트 길이: [ctx | dyn0 | a0] + 창 안에서 앞서 만든 프레임(각 80 + 13)."""
    out = []
    j = 0
    for t in range(T):
        if W != "AR" and j == W:
            j = 0
        out.append(NC + PER * (j + 1))
        j += 1
    return out


v4 = {"per_W": {}}
for W, d in T23.items():
    L = prompt_lengths(W)
    nre = 0 if W == "AR" else math.ceil(FR / W) - 1
    v4["per_W"][str(W)] = {
        "max_prompt_formula": max(L), "max_prompt_reported": d["max_p"],
        "mean_prompt_formula": round(float(np.mean(L)), 1), "mean_prompt_reported": d["mean_p"],
        "n_reencode_formula": nre, "n_reencode_reported": d["nre"],
        "frames_x_fps_s": round(FR / d["fps"], 3), "total_time_s": d["t"],
        "frames_x_mean_ms_s": round(FR * d["ms"] / 1000, 3),
        "time_not_in_per_frame_ms": round(1000 * d["t"] - FR * d["ms"], 1),
        "reenc_pct_of_total": round(100 * d["re"] / (1000 * d["t"]), 2) if d["nre"] else 0.0,
        "reenc_per_step_ms": round(d["re"] / d["nre"], 2) if d["nre"] else None,
        "peak_GiB": round(d["peak"] / 1024, 2),
        "time_vs_AR_pct": round(100 * (d["t"] / T23["AR"]["t"] - 1), 2),
        "seq_end_of_window_positions": max(L) + 80 + 13,
        "frames_beyond_train_len": int(sum(1 for x in L if x + 80 > S_TRAIN)),
    }
v4["train_sequence_len_S"] = S_TRAIN
v4["train_predicted_frames_per_clip"] = 6
v4["largest_W_within_train_len"] = max(W for W in range(1, 31) if NC + PER * W + 80 <= S_TRAIN)
v4["AR_frames_until_maxpos_8192"] = (MAXPOS - NC) // PER
v4["table25"] = {}
for frames, ar_rep, drop_rep in [(30, 4070, 54.8), (100, 12673, 85.5), (300, 37273, 95.1)]:
    ar_f = NC + PER * frames
    v4["table25"][frames] = {"AR_reported": ar_rep, "AR_formula": ar_f, "drop_reported": drop_rep,
                             "drop_from_reported": round(100 * (1 - 1838 / ar_rep), 1),
                             "drop_formula": round(100 * (1 - 1838 / ar_f), 1)}
v4["table25_slope_tokens_per_frame"] = round((37273 - 12673) / 200, 2)
v4["headline"] = {"infer_time_pct": round(100 * (5.709 / 5.646 - 1), 2), "fps_pct": round(100 * (5.26 / 5.31 - 1), 2),
                  "peak_mem_pct": round(100 * (32781 / 34206 - 1), 2), "max_seq_pct": round(100 * (1838 / 4070 - 1), 2),
                  "reenc_pct": round(100 * 73.8 / 5709, 2)}
R["V4_swr_efficiency"] = v4

# ---------------- V5 표 4 ----------------
v5 = {}
for k, (a, b) in {"Total": ((8.09, .23), (8.52, .15)), "Manip": ((1.58, .09), (1.72, .07)), "LPIPS": ((.176, .014), (.173, .013))}.items():
    v5[k] = {"one_shot": a[0], "online": b[0], "relative_pct": round(100 * (b[0] - a[0]) / a[0], 2),
             "welch_p_n5": welch(b[0], b[1], 5, a[0], a[1], 5)["p"], "welch_p_n30": welch(b[0], b[1], 30, a[0], a[1], 30)["p"],
             "n_needed_p05": n_needed(b[0], b[1], a[0], a[1])}
v5["note"] = "두 행 모두 같은 RoboAlign-Judge로 잰 값. 표본 수는 논문에 없다."
R["V5_table4"] = v5

# ---------------- V6 표 31 ----------------
J = {"GPT-4o": (.72, .68, .82, 71.3), "GPT-4.1": (.75, .71, .76, 73.8), "Gemini 2.5 Pro": (.70, .66, .85, 69.5),
     "Claude 3.7 Sonnet": (.68, .64, .89, 67.2), "Qwen3-VL-8B-Thinking": (.58, .54, 1.12, 62.4), "Qwen2.5-VL-7B": (.52, .48, 1.28, 58.1),
     "InternVL2.5-8B": (.49, .45, 1.35, 56.7), "LLaVA-OneVision-7B": (.44, .40, 1.48, 53.2), "RoboAlign-Judge": (.89, .86, .41, 87.6)}
n = 50
pairs = n * (n - 1) // 2


def fisher_ci(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return [round(math.tanh(z - 1.959964 * se), 3), round(math.tanh(z + 1.959964 * se), 3)]


def steiger(r1, r2, r12, n):
    """같은 n개 표본에서 사람 점수와의 상관 r1, r2 (두 판정기 사이 상관 r12)의 차이 검정 (Steiger 1980, z)."""
    z1, z2 = math.atanh(r1), math.atanh(r2)
    rm = (r1 + r2) / 2
    psi = r12 * (1 - 2 * rm ** 2) - 0.5 * rm ** 2 * (1 - 2 * rm ** 2 - r12 ** 2)
    c = psi / (1 - rm ** 2) ** 2
    zz = (z1 - z2) * math.sqrt((n - 3) / (2 - 2 * c))
    return {"z": round(zz, 3), "p": float(2 * stats.norm.sf(abs(zz)))}


v6 = {"judges": {}}
for k, (pr, sp, mae, pa) in J.items():
    kk = round(pa / 100 * pairs)
    v6["judges"][k] = {"pearson": pr, "pearson_ci95": fisher_ci(pr, n), "spearman": sp,
                       "spearman_ci95_bonett_wright": [round(math.tanh(math.atanh(sp) - 1.959964 * math.sqrt((1 + sp ** 2 / 2) / (n - 3))), 3),
                                                       round(math.tanh(math.atanh(sp) + 1.959964 * math.sqrt((1 + sp ** 2 / 2) / (n - 3))), 3)],
                       "pair_acc_pct": pa, "pairs_correct_of_1225": kk, "pair_acc_from_count": round(100 * kk / pairs, 2)}
v6["judge_vs_gpt41_steiger"] = {str(r12): steiger(.89, .75, r12, n) for r12 in (0.5, 0.7, 0.8, 0.9)}
v6["judge_vs_base_steiger"] = {str(r12): steiger(.89, .58, r12, n) for r12 in (0.5, 0.7, 0.8, 0.9)}
v6["relative_gain_over_base_pct"] = round(100 * (.89 - .58) / .58, 1)
v6["figure22_legend"] = {"ours": 0.98, "gpt41": 0.92, "table31_ours": 0.89, "table31_gpt41": 0.75}
v6["stability_std_text_vs_fig25"] = {"text_pct": 1.5, "figure_pct": 1.4}
v6["labeling_time_10k_h"] = {"GPT-4.1": round(10000 * 7.2 / 3600, 1), "GPT-4o": round(10000 * 8.5 / 3600, 1),
                             "RoboAlign-Judge_serial": round(10000 * 2.8 / 3600, 1)}
v6["note"] = ("표 31은 판정기끼리 사람 점수(50개)와의 일치를 비교한다. 세계 모델들을 외부 VLM으로 다시 채점한 표는 논문에 없다. "
              "Steiger 검정은 두 판정기 점수 사이 상관 r12를 모르므로 0.5–0.9를 가정했다.")
R["V6_table31"] = v6

# ---------------- V7 표 32 ----------------
T32 = {"vs iVideoGPT": dict(win=66.7, task=69.3, phys=71.3, temp=63.3, tie=10.0, pref=3.96),
       "vs Wan2.2-TI2V-5B (LoRA)": dict(win=62.0, task=64.7, phys=66.7, temp=59.3, tie=12.7, pref=3.82),
       "vs RLVR-World": dict(win=59.3, task=61.3, phys=63.3, temp=57.3, tie=14.0, pref=3.74)}
vals = [v for d in T32.values() for k, v in d.items() if k != "pref"]


def consistent(nn):
    return all(any(abs(round(100 * k / nn, 1) - v) < 1e-9 for k in range(nn + 1)) for v in vals)


dens = [nn for nn in range(1, 601) if consistent(nn)]
v7 = {"consistent_denominators_upto600": dens[:12], "smallest": dens[0] if dens else None}
tests = []
for nn in (150, 50):
    res = {}
    for comp, d in T32.items():
        tie = round(d["tie"] / 100 * nn)
        for ax in ("win", "task", "phys", "temp"):
            w = round(d[ax] / 100 * nn)
            loss = nn - w - tie
            p = float(stats.binomtest(w, w + loss, 0.5).pvalue) if loss >= 0 else None
            res[f"{comp}/{ax}"] = {"wins": w, "ties": tie, "losses": loss, "win_rate_wilson95": wilson(w, nn),
                                   "win_share_excl_ties": round(w / (w + loss), 3), "sign_test_p": p}
            if nn == 150:
                tests.append(p)
    v7[f"n{nn}"] = res
for key, h in zip(v7["n150"], holm(tests)):
    v7["n150"][key]["holm_p_12"] = h
v7["loss_rate_overall_pct"] = {c: round(100 - d["win"] - d["tie"], 1) for c, d in T32.items()}
v7["note"] = ("평가자 수, 표본 수, 비교 수는 논문에 없다. 열두 비율이 모두 k/150과 맞아 n = 150(예: 영상 50개 × 평가자 3명)을 가정했고, "
              "같은 영상을 여러 평가자가 본 경우의 군집을 고려하면 실효 n은 50에 가까울 수 있다. 축별 무승부 비율은 전체 무승부 비율을 썼다.")
R["V7_table32"] = v7

# ---------------- V8 표 27과 부록 J.2 ----------------
T27 = {"RT-1": (150, 450, 600, 1200), "BridgeData V2": (450, 1050, 1500, 3000), "CALVIN": (300, 700, 1000, 2000), "LIBERO": (550, 1350, 1900, 3800)}
v8 = {"rows": {k: {"sum": a + b + c, "reported": t, "synthetic_per_gt": round(b / a, 2), "generated_share": round(c / t, 3)}
               for k, (a, b, c, t) in T27.items()},
      "col_totals": [sum(v[i] for v in T27.values()) for i in range(4)], "reported_totals": [1450, 3550, 5000, 10000],
      "partA_text": {"rt1_gt_episodes": 500, "variants_per_gt": 2, "augmented": 994, "perfect_refs": 100},
      "partA_vs_table27_rt1": {"gt": [100, 150], "synthetic": [994, 450]},
      "partB_text": "RT-1 프롬프트에서 I2V 모델 10개 출력, 사람 주석. 다른 세 데이터셋의 Generated 4,400개의 생성 방식은 본문에 없음",
      "human_annotation_details_in_paper": {"annotator_count": None, "agreement": None, "per_item_raters": None}}
R["V8_benchmark"] = v8

# ---------------- V9 학생·교사 매개변수와 비용 ----------------
d, L_vit, mlp = 768, 12, 3072
blk = (d * 3 * d + 3 * d) + (d * d + d) + (d * mlp + mlp) + (mlp * d + d) + 4 * d
vit = (16 * 16 * 3 * d + d) + d + 197 * d + L_vit * blk + 2 * d
txt_layer = 4 * (256 * 256 + 256) + (256 * 1024 + 1024) + (1024 * 256 + 256) + 4 * 256
txt = 30522 * 256 + 65 * 256 + 256 + 4 * txt_layer + 2 * 256
proj = 2 * d + d * d + d
head_p = (1024 * 512 + 512) + 2 * 512 + (512 * 256 + 256) + 2 * 256 + (256 * 6 + 6)
total_student = vit + txt + proj + head_p
trainable = 4 * blk + 2 * d + txt + proj + head_p
qcfg = dict(h=4096, inter=12288, layers=36, heads=32, kv=8, hd=128)
r_lora = 64
q_out, kv_out = qcfg["heads"] * qcfg["hd"], qcfg["kv"] * qcfg["hd"]
per_layer = r_lora * ((qcfg["h"] + q_out) + 2 * (qcfg["h"] + kv_out) + (q_out + qcfg["h"]) + 3 * (qcfg["h"] + qcfg["inter"]))
lora_total = per_layer * qcfg["layers"]
v9 = {"student": {"vit_b16_params": vit, "text_branch_params": txt, "proj_params": proj, "head_params": head_p,
                  "total": total_student, "trainable_last4_vit_text_head": trainable, "paper_total": "~98M", "paper_trainable": "~40.6M"},
      "teacher_lora": {"assumed_text_config": qcfg, "rank": r_lora, "params": lora_total, "paper": "~160M",
                       "hf_total_params_safetensors": 8767123696, "paper_total": "8.3B"},
      "cost": {"latency_ratio": round(2800 / 20, 1), "teacher_throughput_from_latency": round(1000 / 2800, 3), "teacher_throughput_table": 0.5,
               "16_videos_teacher_serial_s": round(16 * 2.8, 1), "16_videos_teacher_4way_s": round(16 * 2.8 / 4, 1),
               "16_videos_student_s": round(16 * 0.020, 2), "1000_steps_student_s": round(1000 * 16 * 0.020, 0)},
      "table20_student_corr_with_teacher": 0.88,
      "implied_lpips_reward_total_fig6": round(8.52 / 1.338, 2)}
R["V9_reward_models"] = v9

# ---------------- V10 세계 모델 ----------------
dm, nl, ffn, V = 768, 12, 3072, 9008
layer = 4 * dm * dm + 3 * dm * ffn + 2 * dm
wm = nl * layer + 2 * V * dm + dm
v10 = {"params_formula_untied": wm, "params_paper": 1.38e8, "ratio": round(1.38e8 / wm, 3),
       "vocab": 2 * 4375 + 256 + 2, "seq_len": 1280 + 7 * (80 + 13), "supervised": 6 * 80, "tokens_per_clip": 1280 + 7 * 80,
       "compression": round(8 * 3 * 256 * 320 / (1280 + 7 * 80), 1), "stage2_hours_at_3.5its": round(1e6 / 3.5 / 3600, 1),
       "uses_language_tokens": False,
       "note": "부록 B.4 표 12는 언어 지시를 'unused here'로 적고, B.3 시퀀스에는 문맥·동역학·행동 토큰만 있다."}
R["V10_world_model"] = v10

# ---------------- V11 교사 LoRA 학습 시간 ----------------
N_PARAMS, samples, minutes, gpus, peak = 8.77e9, 10000 * 5, 31, 8, 312e12
sec_per_sample_gpu = minutes * 60 * gpus / samples
v11 = {"sec_per_sample_per_gpu": round(sec_per_sample_gpu, 3), "steps": round(samples / 32),
       "required_mfu_by_tokens": {L: round(6 * N_PARAMS * L / (sec_per_sample_gpu * peak), 3) for L in (800, 1000, 1500, 2000, 3000)},
       "assumption": "LoRA라 가중치 기울기는 없지만 활성 기울기(약 2NL)와 그래디언트 체크포인팅 재계산(2NL)을 더해 표본당 약 6NL FLOPs, A100 bf16 정점 312 TFLOPS"}
R["V11_teacher_training_time"] = v11

# ---------------- V12 명제 1과 따름정리 ----------------


def f_swr(W, eps, dq, a):
    return W * eps + (W * eps + dq) / (1 - a ** W)


grid = []
for a in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
    for r in (0.0, 1.0, 10.0):
        ar = 1 / (1 - a)
        best = min(f_swr(W, 1.0, r, a) for W in range(1, 61))
        grid.append({"alpha": a, "dq_over_eps": r, "AR_bound_contractive": round(ar, 3), "SWR_bound_best_W": round(best, 3),
                     "SWR_over_AR": round(best / ar, 3)})


def w_star(a, r):
    arg = (-math.log(a)) * r / 2
    return None if arg <= 1 else round(math.log(arg) / (-math.log(a)), 2)


v12 = {"same_assumption_grid": grid, "SWR_bound_always_above_AR": all(g["SWR_over_AR"] > 1 for g in grid),
       "second_derivative_text": "본문 식은 -(ln α)^2 α^W (Wε+δq) > 0 (부호가 음수인 양을 양수라 적음). 직접 미분하면 +(ln α)^2 α^W (Wε+δq) + 2 α^W ln α · ε",
       "W_star_examples": {f"a{a}_r{r}": w_star(a, r) for a in (0.5, 0.8, 0.9) for r in (10, 34, 100)},
       "alphaW_at_W6": {a: round(a ** 6, 3) for a in (0.5, 0.8, 0.9)},
       "note": "A1을 AR에도 그대로 적용하면 AR 상한은 ε/(1-α)이고, 이는 같은 (ε, α)에서 SWR 상한보다 항상 작다. 따름정리 2는 SWR에는 α < 1, AR에는 α = 1(Tε)을 써서 비교한다."}
R["V12_prop1"] = v12

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT.relative_to(ROOT))
for k in ("V1_table1", "V4_swr_efficiency"):
    pass
print("V1 sums match:", v1["all_sums_match"], "| headline:", {k: head[k]["relative_pct"] for k in ("Total", "Manip", "Instr")})
print("V1 n_needed:", {k: head[k]["n_needed_p05"] for k in ("Total", "Manip", "Instr")})
print("V2 claims:", v2["text_claims"])
print("V4 largest W in train len:", v4["largest_W_within_train_len"], "table25:", v4["table25"])
print("V6 CI ours/gpt41:", v6["judges"]["RoboAlign-Judge"]["pearson_ci95"], v6["judges"]["GPT-4.1"]["pearson_ci95"])
print("V7 denominators:", v7["consistent_denominators_upto600"][:6])
print("V9 student:", total_student, trainable, "lora:", lora_total)
print("V10 wm params:", wm, "V11 mfu:", v11["required_mfu_by_tokens"])
