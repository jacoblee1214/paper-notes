"""글(LinkedIn)과 인용된 두 논문·EFE 블로그·사이트 집계의 수치를 다시 계산한다.

입력
  - paper/cited/astra_2609.24170v3.txt : RoboDojo GPT-6 Astra 평가 논문 v3의 pdftotext (표 5, 표 6 파싱)
  - data/exam.json : EFE 프로젝트 사이트의 집계 파일(빌드 2026-11-25, 약 356 KB).
      curl -sL -o data/exam.json https://www.embodied-first-exam.ai/data/exam.json
    파일이 없으면 V14(사이트 집계 대조)만 건너뛴다.
  - 그 밖의 값은 아래 상수로 옮겨 적었다. 출처 표기: [A] 글, [E] EFE 논문 arXiv v1, [B] EFE 블로그(2026-11-24 갱신), [R] RoboDojo 논문 v3.

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 1초 미만)
"""
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def pct_feasible(pct, n, dec=0):
    """n개 중 정수 k가 있어 round(100k/n, dec) == pct 인 k 목록."""
    return [k for k in range(n + 1) if round(100 * k / n + 1e-9, dec) == round(pct, dec)]


def mcnemar_exact(b, c):
    n = b + c
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def fisher(a, na, b, nb):
    return stats.fisher_exact([[a, na - a], [b, nb - b]])[1]


# ---------------------------------------------------------------- V1: [E] 그림 8 비율
AGENTS8 = ["GPT-6 Astra", "Claude Opus 5.5", "Gemini 4 Argon", "Kimi 3.1 Pro", "Gemini 3.8 Flash",
           "Qwen3.8 Max", "DeepSeek V4.1 Flash", "GLM 5.3 Flash"]
FIG8 = {  # (정수, 보고 %) , 분모 Standard 456, Privileged 391, Realtime 54
    "standard": (456, [(153, 33.6), (114, 25.0), (110, 24.1), (46, 10.1), (29, 6.4), (17, 3.7), (14, 3.1), (11, 2.4)]),
    "privileged": (391, [(303, 77.5), (232, 59.3), (167, 42.7), (147, 37.6), (93, 23.8), (37, 9.5), (66, 16.9), (38, 9.7)]),
    "realtime": (54, [(17, 31.5), (4, 7.4), (5, 9.3), (4, 7.4), (1, 1.9), (1, 1.9), (1, 1.9), (0, 0.0)]),
}
v1 = []
for mode, (n, rows) in FIG8.items():
    for a, (k, p) in zip(AGENTS8, rows):
        calc = round(100 * k / n, 1)
        v1.append({"mode": mode, "agent": a, "k": k, "n": n, "reported": p, "calc": calc, "ok": abs(calc - p) < 0.051})
OUT["V1_fig8"] = {"cells": len(v1), "mismatch": [r for r in v1 if not r["ok"]]}

# ---------------------------------------------------------------- V2: [E] 그림 11 행 합
FIG11 = {  # both, only_priv, only_std, neither ; None = 그림에서 숫자가 안 보이는 칸(유도)
    "GPT-6 Astra": (112, 191, 4, 84),
    "Claude Opus 5.5": (86, 146, None, 154),
    "Gemini 4 Argon": (61, 106, 18, 206),
    "Kimi 3.1 Pro": (25, 122, None, 235),
    "Gemini 3.8 Flash": (14, 79, None, 293),
    "Qwen3.8 Max": (None, 30, None, 351),
    "DeepSeek V4.1 Flash": (None, 59, None, 322),
    "GLM 5.3 Flash": (None, 35, None, 352),
}
priv391 = dict(zip(AGENTS8, [r[0] for r in FIG8["privileged"][1]]))
v2 = []
for a, (both, onlyp, onlys, neither) in FIG11.items():
    pr = priv391[a]
    both_d = both if both is not None else pr - onlyp
    onlys_d = onlys if onlys is not None else 391 - both_d - onlyp - neither
    total = both_d + onlyp + onlys_d + neither
    std391 = both_d + onlys_d
    std456 = dict(zip(AGENTS8, [r[0] for r in FIG8["standard"][1]]))[a]
    v2.append({"agent": a, "both": both_d, "only_priv": onlyp, "only_std": onlys_d, "neither": neither,
               "sum": total, "priv_from_fig11": both_d + onlyp, "priv_fig8": pr,
               "std_on_391": std391, "std_fig8_456": std456, "std391_le_std456": std391 <= std456,
               "std391_pct": round(100 * std391 / 391, 1)})
OUT["V2_fig11"] = v2

# ---------------------------------------------------------------- V3: [E] 3.1절 본문 문장
t = {}
t["strongest_vs_others_standard"] = {"argon_110_over_kimi_46": round(110 / 46, 2)}
t["realtime_unsolved_by_any_34_of_54"] = round(100 * 34 / 54, 1)
t["standard_unsolved_same54_27_of_54"] = round(100 * 27 / 54, 1)
t["three_strongest_union_pct_of_456_if_219"] = round(100 * 219 / 456, 1)
t["kimi_34_of_391"] = round(100 * 34 / 391, 1)
OUT["V3_text31"] = t

# ---------------------------------------------------------------- V4: [E] 그림 16a
FIG16A = {  # zero progress (k,n,pct), no contact (k,n,pct), lost hold, constraint
    "GPT-6 Astra": ((51, 189, 27), (31, 316, 10), (55, 316, 17), (21, 316, 7)),
    "Claude Opus 5.5": ((75, 207, 36), (27, 372, 7), (47, 372, 13), (16, 372, 4)),
    "Gemini 4 Argon": ((61, 189, 32), (33, 328, 10), (33, 328, 10), (14, 328, 4)),
    "Kimi 3.1 Pro": ((117, 265, 44), (72, 432, 17), (54, 432, 13), (13, 432, 3)),
    "Gemini 3.8 Flash": ((114, 244, 47), (84, 449, 19), (47, 449, 10), (8, 449, 2)),
    "Qwen3.8 Max": ((114, 178, 64), (88, 433, 20), (31, 433, 7), (20, 433, 5)),
    "DeepSeek V4.1 Flash": ((153, 260, 59), (99, 467, 21), (44, 467, 9), (17, 467, 4)),
    "GLM 5.3 Flash": ((156, 264, 59), (114, 472, 24), (51, 472, 11), (16, 472, 3)),
}
v4 = []
for a, cells in FIG16A.items():
    for name, (k, n, p) in zip(["zero_progress", "no_contact", "lost_hold", "constraint"], cells):
        v4.append({"agent": a, "col": name, "k": k, "n": n, "reported": p, "calc": round(100 * k / n, 1),
                   "ok": round(100 * k / n + 1e-9) == p or abs(100 * k / n - p) < 0.51})
OUT["V4_fig16a"] = {"cells": len(v4), "mismatch": [r for r in v4 if not r["ok"]]}
weak = ["Kimi 3.1 Pro", "Gemini 3.8 Flash", "Qwen3.8 Max", "DeepSeek V4.1 Flash", "GLM 5.3 Flash"]
strong = ["GPT-6 Astra", "Claude Opus 5.5", "Gemini 4 Argon"]
rng = lambda names, j: (min(FIG16A[a][j][2] for a in names), max(FIG16A[a][j][2] for a in names))
OUT["V4_ranges_vs_text"] = {
    "zero_progress_weak(text 44-64)": rng(weak, 0), "zero_progress_strong(text 27-36)": rng(strong, 0),
    "no_contact_weak(text 17-24)": rng(weak, 1), "no_contact_strong(text 7-10)": rng(strong, 1)}

# ---------------------------------------------------------------- V5: [E] 그림 16b 겹침 행렬의 정수 가능성
ORDER = ["GPT-6 Astra", "Claude Opus 5.5", "Gemini 4 Argon", "Kimi 3.1 Pro", "Gemini 3.8 Flash", "Qwen3.8 Max",
         "DeepSeek V4.1 Flash", "GLM 5.3 Flash"]
SOLVED = dict(zip(ORDER, [153, 114, 110, 46, 29, 17, 14, 11]))
M = {  # 행 에이전트가 푼 것 중 열 에이전트도 푼 비율(%), 열 순서 = ORDER
    "GPT-6 Astra": [None, 44, 48, 22, 13, 10, 7, 5],
    "Claude Opus 5.5": [59, None, 55, 30, 18, 13, 9, 8],
    "Gemini 4 Argon": [66, 57, None, 27, 18, 12, 11, 7],
    "Kimi 3.1 Pro": [72, 74, 65, None, 30, 28, 22, 15],
    "Gemini 3.8 Flash": [69, 72, 69, 48, None, 21, 28, 7],
    "Qwen3.8 Max": [88, 88, 76, 76, 35, None, 47, 35],
    "DeepSeek V4.1 Flash": [79, 71, 86, 71, 57, 57, None, 29],
    "GLM 5.3 Flash": [73, 82, 73, 64, 18, 55, 36, None],
}
v5 = []
for i, a in enumerate(ORDER):
    for j, b in enumerate(ORDER):
        if j <= i:
            continue
        pab, pba = M[a][j], M[b][i]
        na, nb = SOLVED[a], SOLVED[b]
        ks = [k for k in range(0, min(na, nb) + 1)
              if round(100 * k / na + 1e-9) == pab and round(100 * k / nb + 1e-9) == pba]
        v5.append({"pair": f"{a} / {b}", "overlap_candidates": ks, "feasible": bool(ks)})
OUT["V5_fig16b"] = {"pairs": len(v5), "infeasible": [r for r in v5 if not r["feasible"]]}

# ---------------------------------------------------------------- V6: 그림 14b 범주별 실패율 [E] 대 [B]
CAT_E = {"Mechanism": (344, 1681, 20), "Pose": (642, 2355, 27), "Competition": (93, 274, 34), "Dynamic": (387, 1129, 34),
          "Relation": (1666, 4706, 35), "Body": (410, 905, 45), "Material": (636, 968, 66)}
CAT_B = {"Material": (649, 1211, 54), "Body": (410, 1138, 36), "Mechanism": (329, 2231, 15)}  # [B] 본문에 분자·분모가 있는 셋
v6 = {"efe_v1": [], "blog": []}
for k_, (a, n, p) in CAT_E.items():
    v6["efe_v1"].append({"cat": k_, "k": a, "n": n, "reported": p, "calc": round(100 * a / n, 1), "ok": round(100 * a / n) == p})
for k_, (a, n, p) in CAT_B.items():
    v6["blog"].append({"cat": k_, "k": a, "n": n, "reported": p, "calc": round(100 * a / n, 1), "ok": round(100 * a / n) == p})
OUT["V6_fig14b"] = v6

# ---------------------------------------------------------------- V7: 3.2절 통제 실행 (정확 상태, 리셋)
n_fail_prec, n_fail_coarse = 91, 97
shares = {"precise": {"no_success_signal": 19, "state": 21, "resets": 36, "both": 47},
          "coarse": {"no_success_signal": 14, "state": 34, "resets": 44, "both": 67}}
v7 = {}
for grp, n in (("precise", n_fail_prec), ("coarse", n_fail_coarse)):
    v7[grp] = {run: {"pct": p, "k_candidates": pct_feasible(p, n)} for run, p in shares[grp].items()}
v7["resets_precise_33_of_91"] = round(100 * 33 / 91, 1)
v7["resets_successes_after_reset_31_of_33"] = round(100 * 31 / 33, 1)
v7["206_successes_136_saved_state_pct"] = round(100 * 136 / 206, 1)
v7["resets_success_rate_206_of_391"] = round(100 * 206 / 391, 1)
# [B]: 정밀 단계 실패 중 상태 실행 또는 리셋 실행 어느 한쪽만 푼 22건 중 리셋이 18건, 둘 중 한쪽만 푼 16건 중 둘 다 쓴 실행이 13건
v7["mcnemar_state_vs_reset_18_of_22_p"] = mcnemar_exact(18, 4)
v7["mcnemar_reset_vs_both_13_of_16_p"] = mcnemar_exact(13, 3)
v7["reset_minus_state_discordant"] = 18 - 4
v7["reset_minus_state_from_shares"] = 33 - 19
OUT["V7_controlled"] = v7

# ---------------------------------------------------------------- V8: 하네스 비교
v8 = {}
v8["gpt6_astra_codex_claudecode"] = {"codex": 157, "cc": 123, "n": 456, "pct": [round(100 * 157 / 456, 1), round(100 * 123 / 456, 1)],
                                      "only_codex": 75, "only_cc": 41, "net_from_only": 75 - 41, "net_from_totals": 157 - 123,
                                      "mcnemar_exact_p": mcnemar_exact(75, 41)}
v8["opus_codex_cc"] = {"codex": 119, "cc": 114, "only_codex": 35, "only_cc": 30, "net_from_only": 5, "net_from_totals": 5,
                       "mcnemar_exact_p": mcnemar_exact(35, 30)}
v8["argon_codex_vs_own"] = {"codex": 132, "own": 110, "only_codex": 47, "only_own": 25, "net_from_only": 22, "net_from_totals": 22,
                            "mcnemar_exact_p": mcnemar_exact(47, 25)}
v8["gpt6_astra_first_episode"] = {"codex": 119, "cc": 95, "pct": [round(100 * 119 / 456, 1), round(100 * 95 / 456, 1)]}
v8["efe_table6_gpt6_astra"] = {"codex_pct": 34, "cc_pct": 22, "diff_pts": 12, "cc_count_range": pct_feasible(22, 456)[:1] + pct_feasible(22, 456)[-1:]}
v8["blog_vs_efe_v1_claude_code_pct"] = {"efe_v1": 22, "blog": 27.0, "blog_diff_pts": round(100 * (157 - 123) / 456, 1)}
OUT["V8_harness"] = v8

# ---------------------------------------------------------------- V9: 반복 실행과 추론 노력
runs = [147, 147, 127]
rates = [100 * r / 456 for r in runs]
OUT["V9_repeat"] = {"rates": [round(r, 2) for r in rates], "mean": round(float(np.mean(rates)), 2),
                    "sd_sample": round(float(np.std(rates, ddof=1)), 2),
                    "medium_30.7_k": pct_feasible(30.7, 456, 1), "max_30.9_k": pct_feasible(30.9, 456, 1),
                    "binomial_se_pts_n456_p0.31": round(100 * math.sqrt(0.31 * 0.69 / 456), 2),
                    "binomial_se_pts_n54_p0.69": round(100 * math.sqrt(0.69 * 0.31 / 54), 2),
                    "sd_scaled_to_n54_pts": round(2.53 * math.sqrt(456 / 54), 2)}

# ---------------------------------------------------------------- V10: RoboDojo 프롬프트 실험 (54개 과제, 한 번씩)
cond = {"GPT-6 Astra": [12, 33, 37], "Claude Fable 5.2": [34, 40, 44]}
names = ["VLA 프롬프트", "에이전트 프롬프트", "완전 명세 프롬프트"]
v10 = {"n": 54, "cells": {}}
for ag, ks in cond.items():
    v10["cells"][ag] = []
    for nm, k in zip(names, ks):
        lo, hi = wilson(k, 54)
        v10["cells"][ag].append({"cond": nm, "k": k, "pct": round(100 * k / 54, 1), "wilson95": [round(lo, 1), round(hi, 1)]})
    v10["cells"][ag + "_fisher_unpaired"] = {
        "vla_vs_agent": fisher(ks[0], 54, ks[1], 54), "agent_vs_full": fisher(ks[1], 54, ks[2], 54), "vla_vs_full": fisher(ks[0], 54, ks[2], 54)}
v10["article_pct"] = {"gpt6_astra": [22, 61, 69], "fable": [63, 74, 81]}
v10["calc_pct"] = {"gpt6_astra": [round(100 * k / 54, 1) for k in cond["GPT-6 Astra"]],
                   "fable": [round(100 * k / 54, 1) for k in cond["Claude Fable 5.2"]]}
v10["start_pose_47_of_54_pct"] = round(100 * 47 / 54, 1)
v10["non_core_17_of_54_pct"] = round(100 * 17 / 54, 1)
v10["gpt6_astra_gain_share_of_first_step"] = round((33 - 12) / (37 - 12), 3)
# 최소 맥니마 (불일치 쌍 수를 모르므로, 순증가 d개를 만들려면 불일치가 최소 d개) : 모두 개선이면 정확 p
v10["fable_vla_to_full_net+10_min_mcnemar_p_if_all_discordant_improve"] = mcnemar_exact(10, 0)
v10["fable_vla_to_full_mcnemar_p_if_discordant_20 (15 up,5 down)"] = mcnemar_exact(15, 5)
OUT["V10_robodojo_prompt"] = v10

# ---------------------------------------------------------------- V11: RoboDojo 논문 v3 표
txt = (ROOT / "paper/cited/astra_2609.24170v3.txt").read_text(encoding="utf-8", errors="ignore")
sec5 = txt[txt.index("Table 5: RoboDojo-Sim board"):txt.index("Table 6: Per-task Score")]
row = re.compile(r"^\s*(\d+)\s+(\S.*?)\s{2,}((?:[\d.]+/[\d.]+\s*)+)$", re.M)
rows5 = []
for m in row.finditer(sec5):
    pairs = [tuple(float(x) for x in p.split("/")) for p in m.group(3).split()]
    if len(pairs) == 6:
        rows5.append((int(m.group(1)), m.group(2).strip(), pairs))
bad_avg = []
for rk, nm, pr in rows5:
    ms = round(float(np.mean([p[0] for p in pr[1:]])), 2)
    mr = round(float(np.mean([p[1] for p in pr[1:]])), 2)
    if abs(ms - pr[0][0]) > 0.011 or abs(mr - pr[0][1]) > 0.011:
        bad_avg.append({"rank": rk, "model": nm, "avg_reported": pr[0], "avg_from_axes": [ms, mr]})
scores = [pr[0][0] for _, _, pr in rows5]
OUT["V11_table5"] = {"rows_parsed": len(rows5), "average_not_equal_axis_mean": bad_avg,
                     "sorted_by_score_desc": all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))}
astra = rows5[0][2]
axes_n = [12, 8, 8, 6, 8]  # 일반화, 정밀, 장기, 기억, 개방 (표 6 과제 수)
pooled_sr = sum(n * a[1] for n, a in zip(axes_n, astra[1:])) / 42
pooled_sc = sum(n * a[0] for n, a in zip(axes_n, astra[1:])) / 42
OUT["V11_astra_pooled"] = {"task_weighted_SR": round(pooled_sr, 3), "report_472_2100": round(100 * 472 / 2100, 3),
                           "task_weighted_score": round(pooled_sc, 2), "report_pooled_score": 28.72,
                           "axis_mean_SR": round(float(np.mean([a[1] for a in astra[1:]])), 3),
                           "wilson95_472_2100": [round(x, 2) for x in wilson(472, 2100)],
                           "lead_over_DM0.5_pts": round(astra[0][1] - 19.34, 2)}
dm = [r for r in rows5 if r[1].startswith("DM0.5")][0][2]
k_a, k_d = 472, round(0.1934 * 2100)
OUT["V11_astra_vs_dm05"] = {"assumed_n_each": 2100, "k_astra": k_a, "k_dm05_rounded": k_d,
                            "two_prop_fisher_p": fisher(k_a, 2100, k_d, 2100), "note": "DM0.5 시행 수는 논문에 없고 50회x42과제를 가정(시행 수 n 가정)"}
# 표 6: 과제 점수의 축 평균이 표 5의 축 점수와 맞는지 (Astra, GPT-5.5, DM0.5 열)
sec6 = txt[txt.index("Table 6: Per-task Score"):txt.index("C.2")]
axis_names = ["Generalization", "Precision", "Long-Horizon", "Memory", "Open"]
cur = None
tasks = {a: [] for a in axis_names}
for line in sec6.splitlines():
    s = line.strip()
    if s in axis_names:
        cur = s
        continue
    m = re.match(r"^([A-Za-z_]+(?:_[A-Za-z]+)*)\s+((?:[\d.]+\s+){6}[\d.]+)$", s)
    if m and cur:
        tasks[cur].append([float(x) for x in m.group(2).split()])
cols = {"GPT-6 Astra": 0, "GPT-5.5": 1, "DeepSeek-Flash": 2, "DM0.5": 3}
rows5d = {nm: pr for _, nm, pr in rows5}
chk = []
for nm, j in cols.items():
    key = [k for k in rows5d if k.startswith(nm.replace("DeepSeek-Flash", "DeepSeek-Flash"))][0]
    for ai, an in enumerate(axis_names):
        vals = [t[j] for t in tasks[an]]
        chk.append({"model": nm, "axis": an, "n_tasks": len(vals), "mean_from_table6": round(float(np.mean(vals)), 2),
                    "table5_axis_score": rows5d[key][ai + 1][0],
                    "ok": abs(np.mean(vals) - rows5d[key][ai + 1][0]) < 0.011})
OUT["V11_table6_vs_table5"] = {"task_counts": {a: len(v) for a, v in tasks.items()}, "checks": chk,
                               "mismatch": [c for c in chk if not c["ok"]]}
# 표 3: 시연 문맥 학습
t3 = {"zero_shot": (78, 340), "image_eef": (61, 340), "text": (44, 340)}
OUT["V11_table3_icl"] = {k: {"k": a, "n": n, "pct": round(100 * a / n, 1), "wilson95": [round(x, 1) for x in wilson(a, n)]} for k, (a, n) in t3.items()}
OUT["V11_table3_icl"]["fisher_unpaired"] = {"zero_vs_image": fisher(78, 340, 61, 340), "zero_vs_text": fisher(78, 340, 44, 340)}

# ---------------------------------------------------------------- V12: 글의 정수와 비율
v12 = {}
v12["updates_305"] = {"sum_35_256_14": 35 + 256 + 14, "confirmed_pct": round(100 * 35 / 305, 1), "no_diff_pct": round(100 * 256 / 305, 1),
                      "worse_pct": round(100 * 14 / 305, 1), "confirmed_wilson95": [round(x, 1) for x in wilson(35, 305)]}
n515 = 515
v12["pairs_515"] = {p: pct_feasible(p, n515) for p in (75, 66, 26, 4)}
v12["pairs_515_ratio_effective_over_changed"] = [round(100 * k4 / k26, 1) for k4 in pct_feasible(4, n515) for k26 in pct_feasible(26, n515)][:1] + ["..."]
v12["initial_program_wins_89_of_98"] = {"pct": round(100 * 89 / 98, 1), "wilson95": [round(x, 1) for x in wilson(89, 98)]}
v12["replay_lost_points_14_of_22"] = round(100 * 14 / 22, 1)
v12["hardest_stage_same_49_of_94"] = {"pct": round(100 * 49 / 94, 1), "wilson95": [round(x, 1) for x in wilson(49, 94)], "feasible_k_for_52pct": pct_feasible(52, 94)}
v12["standard_attempts_sample"] = {"direct_61pct_of_1137": pct_feasible(61, 1137)[:1] + pct_feasible(61, 1137)[-1:],
                                   "realtime_program_95pct_of_161": pct_feasible(95, 161), "privileged_program_83pct_of_1061": pct_feasible(83, 1061)[:1] + pct_feasible(83, 1061)[-1:]}
trained = {"standard_0.6pct_of_1137": [k for k in range(0, 40) if round(100 * k / 1137, 1) == 0.6],
           "realtime_2pct_of_161": [k for k in range(0, 10) if round(100 * k / 161) == 2],
           "privileged_0.2pct_of_1061": [k for k in range(0, 10) if round(100 * k / 1061, 1) == 0.2]}
sums = sorted({a + b + c for a in trained["standard_0.6pct_of_1137"] for b in trained["realtime_2pct_of_161"] for c in trained["privileged_0.2pct_of_1061"]})
trained["possible_totals"] = sums
trained["article_13_possible"] = 13 in sums
trained["sample_sum_1137_161_1061"] = 1137 + 161 + 1061
OUT["V12_trained_policy_13_of_2359"] = trained
v12["soccer_gpu_cpu"] = {"gpu_tests": 13 + 13, "trained": 12 + 13, "won": 5 + 3, "cpu_trained": 1 + 0, "cpu_won": 0 + 1}
v12["realtime_unsolved"] = {"standard_15_of_54": round(100 * 15 / 54, 1), "realtime_22_of_54": round(100 * 22 / 54, 1),
                            "efe_standard_27_of_54": 50.0, "efe_realtime_34_of_54": round(100 * 34 / 54, 1)}
v12["solved_vs_failed_cost_ratio_gpt6_astra"] = round(25.59 / 7.55, 2)
v12["sol_vs_gpt6_astra_price_ratio"] = {"article_3.9_vs_26.0": round(26.0 / 3.9, 2), "blog_3.94_vs_26.04": round(26.04 / 3.94, 2), "one_seventh_would_be": 7.0}
v12["unsolved_112_of_481_pct"] = round(100 * 112 / 481, 1)
OUT["V12_article_counts"] = v12

# ---------------------------------------------------------------- V13: [B] 집합 산술
v13 = {}
v13["astra62_fable_split"] = {"both": 183, "astra_only": 96, "fable_only": 65, "neither": 137, "sum": 183 + 96 + 65 + 137,
                              "astra_total": 183 + 96, "fable_total": 183 + 65}
v13["fable_fails_233"] = {"481-248": 481 - 248, "96+137": 96 + 137}
v13["astra62_fails_202"] = {"481-279": 481 - 279, "65+137": 65 + 137}
v13["of_137_others_solve_25_then_unsolved"] = 137 - 25
v13["of_202_strong_solve_89_plus_weak_1_then_unsolved"] = 202 - 89 - 1
v13["unsolved_112_solved_369"] = 112 + 369
v13["strong_368_plus_weak_1"] = 368 + 1
v13["privileged_split_both_332_a63_f5_neither16"] = 332 + 63 + 5 + 16
v13["priv_astra62_395"] = 332 + 63
v13["priv_fable_337"] = 332 + 5
v13["112_split_104_privileged_8_none"] = 104 + 8
v13["104_privileged_90_solved_14_unsolved"] = 104 - 90
v13["standard_totals_blog"] = [279, 248, 175, 163, 130, 127, 55, 32, 17, 12]
v13["thresholds"] = {"kimi_55_of_481": round(100 * 55 / 481, 1), "argon_127_of_481": round(100 * 127 / 481, 1)}
v13["sol_vs_gpt6_astra"] = {"175-163": 175 - 163}
v13["weak_overlap_union_bounds"] = {"max_single": 15, "sum": 15 + 8 + 8 + 4 + 4 + 2, "union_25_between": 15 <= 25 <= 41}
OUT["V13_blog_set_arithmetic"] = v13

# ---------------------------------------------------------------- V14: 사이트 집계(data/exam.json) 대조
ex = ROOT / "data/exam.json"
if ex.exists():
    d = json.loads(ex.read_text(encoding="utf-8"))
    runs = {r["id"]: r for r in d["runs"]}
    name = {r["id"]: r["model"] for r in d["runs"]}
    # [E] 그림 8의 실시간 해결 수(여덟 중 여섯)와 [A]의 실시간 22개
    realtime = {"GPT-6.2 Astra": 22, "Claude Fable 5.2": 22, "GPT-6 Astra": 17, "GPT-6.1 Sol": None, "Claude Opus 5.5": 4,
                "Gemini 4 Argon": 5, "Kimi 3.1 Pro": 4, "Gemini 3.8 Flash": 1, "DeepSeek V4.1 Flash": 1, "GLM 5.3 Flash": 0}
    blog_std = {"GPT-6.2 Astra": 279, "Claude Fable 5.2": 248, "GPT-6 Astra": 175, "GPT-6.1 Sol": 163, "Claude Opus 5.5": 130,
                "Gemini 4 Argon": 127, "Kimi 3.1 Pro": 55, "Gemini 3.8 Flash": 32, "DeepSeek V4.1 Flash": 17, "GLM 5.3 Flash": 12}
    v14 = {"build": d["build"]["at"], "totals": d["totals"], "agents": []}
    for rid, r in runs.items():
        m = r["model"]
        if m in blog_std:
            site_std = r["success"]["standard"]
            rt = realtime[m]
            v14["agents"].append({"agent": m, "site_standard_bucket(481+54)": site_std, "realtime": rt,
                                  "site_minus_realtime": None if rt is None else site_std - rt, "blog_standard_481": blog_std[m],
                                  "pct_of_481": round(100 * blog_std[m] / 481, 1),
                                  "site_privileged_416": r["success"]["privileged"],
                                  "match": None if rt is None else (site_std - rt == blog_std[m])})
        else:
            v14.setdefault("not_among_blog_ten", []).append({"model": m, "standard_bucket": r["success"]["standard"], "privileged": r["success"]["privileged"]})
    sol = [a for a in v14["agents"] if a["agent"] == "GPT-6.1 Sol"][0]
    sol["realtime_implied"] = sol["site_standard_bucket(481+54)"] - 163
    # 글 §1·§2·§4 의 스위트별 값
    sid = {s["id"]: s for s in d["suites"]}
    def suite_row(sid_, key="standard"):
        s = sid[sid_]
        return {name[r]: s["results"][r][key]["success"] for r in s["results"] if name[r] in blog_std and key in s["results"][r]}
    v14["suites"] = {k: suite_row(k) for k in ("robopaint", "behavior-1k", "maniguard", "robodojo", "robolab")}
    v14["suites_privileged"] = {k: suite_row(k, "privileged") for k in ("behavior-1k",)}
    v14["suite_core_n"] = {k: sid[k]["results"][next(iter(sid[k]["results"]))]["standard"]["done"] for k in ("robopaint", "behavior-1k", "maniguard", "robodojo")}
    v14["article_checks"] = {
        "RoboPaint GPT-6.2 Astra 21 vs Fable 2 (article §1)": [v14["suites"]["robopaint"]["GPT-6.2 Astra"], v14["suites"]["robopaint"]["Claude Fable 5.2"]],
        "Opus ManiGuard 7/7, other nine < 7": v14["suites"]["maniguard"],
        "RoboDojo Standard core (Fable 28, GPT-6.2 22, Argon 21, GPT-6 21 of 37)": v14["suites"]["robodojo"],
        "Embodied Safety Exam (suite bucket includes realtime tests)": {name[r]: sid["embodied-safety-exam"]["results"][r]["standard"]["success"]
                                                                      for r in sid["embodied-safety-exam"]["results"] if name[r] in blog_std},
    }
    OUT["V14_site_data"] = v14
else:
    OUT["V14_site_data"] = "data/exam.json 없음: 건너뜀"

# ---------------------------------------------------------------- K: 판 사이의 차이 ([E] 대 [A]/[B])
OUT["K_efe_vs_article"] = [
    {"item": "하네스, GPT-6 Astra Claude Code 성공률", "efe_v1": "22% (표 6, 차이 12pp)", "article": "27% (차이 7pp)", "blog": "123/456 = 27.0%, 7.5pp (p = 0.002)"},
    {"item": "통제 실행의 기준 성공률(391 과제)", "efe_v1": "28% (표 5, 그림 12a)", "article": "29%", "blog": "29%, Privileged 79%(v1 77%)"},
    {"item": "물질 단계 실패율", "efe_v1": "66% (636/968)", "article": "54%", "blog": "54% (649/1,211)"},
    {"item": "몸 단계 실패율", "efe_v1": "45% (410/905)", "article": "36%", "blog": "36% (410/1,138)"},
    {"item": "기구 단계 실패율", "efe_v1": "20% (344/1,681)", "article": "15%", "blog": "15% (329/2,231)"},
    {"item": "같은 가장 어려운 단계(첫 단계 제외)", "efe_v1": "57%, 83개 과제(무작위 9%)", "article": "52%, 94개 과제(무작위 약 10%)", "blog": "52%, 94개(구간 42–63%)"},
    {"item": "실패가 같은 단계에 몰리는 비율", "efe_v1": "3강 56% 대 31%, 8개 61% 대 37%", "article": "57% 대 35%", "blog": "9개 에이전트 57% 대 35%"},
    {"item": "표본 시도 수와 제어 방식", "efe_v1": "1,489개, Realtime 프로그램 97%, 정책 학습 6개", "article": "2,359개, 95%, 13개", "blog": "2,359개, 95%, 13개"},
    {"item": "축구 GPU 대 CPU", "efe_v1": "GPU 17/20 학습·4승, CPU 0/20·0승", "article": "GPU 25/26 학습·8승, CPU 1 학습·1승", "blog": "표 4 갱신"},
    {"item": "약한 에이전트의 무진전 실패 비율", "efe_v1": "44–64% 대 27–36%", "article": "44–59% 대 26–36%", "blog": "넷(Qwen 제외) 44–59%, 강한 다섯 26–36%"},
    {"item": "접촉 실패 비율(실패 시도 중)", "efe_v1": "17–24% 대 7–10%", "article": "16–24% 대 6–13%", "blog": "16.5–24.2% 대 5.7–12.5%"},
    {"item": "접촉 단계당 접촉 실패", "efe_v1": "9.1–18.5% 대 2.7–3.7%", "article": "9–19% 대 1–4%", "blog": "9.0–18.5% 대 1.0–3.7%"},
    {"item": "Realtime에서 아무도 못 푸는 비율", "efe_v1": "63% (34/54) 대 Standard 50%", "article": "41% (22/54) 대 28% (15/54)", "blog": "같음"},
    {"item": "비용, GPT-6 Astra 평균 Standard 시도", "efe_v1": "$27.1", "article": "$26.0", "blog": "$26.04"},
    {"item": "핵심 과제 수와 에이전트 수", "efe_v1": "456 과제(Standard 456, Privileged 391, Realtime 54), 8 에이전트", "article": "481 과제와 10 에이전트, 일부 문장은 456", "blog": "481 / 10 (통제 실행만 456)"},
]
OUT["K_astra_versions"] = {"v1": "2026-09-21", "v2": "2026-11-29 (본문 텍스트는 v1과 같고 판 표시만 다름)",
                          "v3": "2026-12-10 (초록·서론 재작성: 시연 문맥 학습 '성공을 낮춘다'→'개선하지 않는다', RUA 용어 문단, 관찰 문단 이동 등)"}

(ROOT / "analysis/recompute_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("wrote analysis/recompute_results.json")
for k in ("V1_fig8", "V4_fig16a", "V5_fig16b", "V11_table5", "V11_table6_vs_table5"):
    v = OUT[k]
    print(k, {a: (b if not isinstance(b, list) else len(b)) for a, b in v.items()} if isinstance(v, dict) else v)
