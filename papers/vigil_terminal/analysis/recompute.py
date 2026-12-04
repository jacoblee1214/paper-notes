#!/usr/bin/env python3
"""VIGIL (arXiv:2605.08747 v4) 표 수치 재계산과 일관성 검사 (표준 라이브러리만 사용).

입력
  - ../paper/paper.txt        논문 v4 `pdftotext -layout` 텍스트 (표 2, 10, 15는 여기서 파싱)
  - 표 3, 11, 12, 13, 14, 16과 그림 3의 값은 논문 텍스트에서 옮겨 적었다 (아래 상수)
  - ../repo/data/reproduction/*.json  공식 저장소의 정수 목표값(paper_v4_targets.json,
    paper_v4_feedback_targets.json, paper_v4_neutral_targets.json, terminal-audit/archive_metrics.json)
    repo/ 는 `git clone --depth 1 https://github.com/xpeng-robotics/VIGIL repo` 뒤
    `git -C repo checkout a68cc89f1fb79850e478880eafaba4d466cfa07c` 한 상태여야 한다.

출력: recompute_results.json (같은 폴더). 실행: python3 analysis/recompute.py
V 항목 = 수치 재계산, K 항목 = 표·본문 일관성.
"""
import json
import math
import os
import re
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAPER = os.path.join(ROOT, "paper", "paper.txt")
REPRO = os.path.join(ROOT, "repo", "data", "reproduction")
FAM = ["PG", "DA", "VS", "SV", "AI", "SI", "SM", "CR"]
FAM_KEY = ["S1_pixel_grounding", "S2_distance_approach", "S3_view_search", "S4_state_recognition",
           "T1_grounded_interaction", "T2_search_then_interact", "T3_sequential_manipulation",
           "T4_constraint_resolving"]
N_EP = 1000
N_FAM = 125

out = {}


def r1(x):
    return round(x + 1e-9, 1)


# ---------------------------------------------------------------- 통계 도우미
def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def two_prop(k1, n1, k2, n2):
    """비짝 이표본 비율 z 검정(합동 분산). 짝 자료가 없어서 쓰는 근사."""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se > 0 else 0.0
    p_two = 2 * norm_sf(abs(z))
    se_u = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"diff": p1 - p2, "z": z, "p_two": p_two, "ci95": [p1 - p2 - 1.959964 * se_u, p1 - p2 + 1.959964 * se_u]}


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


# ---------------------------------------------------------------- 논문 표 파싱
lines = open(PAPER, encoding="utf-8").read().split("\n")
TOK = re.compile(r"\d+\.\d/\d+\.\d")


def parse_wb_rows(start, end):
    rows, on = [], False
    for i, l in enumerate(lines):
        if not on and start in l:
            on = True
            continue
        if on and end in l:
            break
        if on:
            t = TOK.findall(l)
            if len(t) == 9:
                name = l[: l.index(t[0])].strip()
                # Table 2는 이름 뒤에 Δ 열이 끼므로 W/B 토큰 앞까지의 이름만 쓴다
                name = re.sub(r"\s+[-\d.]+$", "", name).strip()
                if i + 1 < len(lines) and lines[i + 1].strip() == "(T)":
                    name += " (T)"
                rows.append((name, [tuple(float(a) for a in x.split("/")) for x in t]))
    return rows


def clean(n):
    return n.replace("†", "").strip()


t2 = {clean(n): v for n, v in parse_wb_rows("Table 2: Per-family", "4     Experiments")}
t10 = {clean(n): v for n, v in parse_wb_rows("Table 10: Primary", "One notable")}
t15 = {clean(n): v for n, v in parse_wb_rows("Table 15: Prompt", "K.3")}
assert len(t2) == 10 and len(t10) == 20 and len(t15) == 20, (len(t2), len(t10), len(t15))
T2_DELTA = {"Gemini-3.1-Pro": 1.3, "Qwen3.6-27B": 8.9, "Doubao-Seed-1.8": 3.3, "Qwen3.5-27B": 5.8,
            "Qwen3-VL-32B (T)": 4.3, "GPT-5.4": 4.5, "MiMo-Embodied-7B": 8.2, "Claude-Sonnet-4": 4.1,
            "Qwen3-VL-32B": 20.3, "InternVL3.5-38B": 22.5}
ANCHORS = list(t2.keys())

# ---------------------------------------------------------------- 옮겨 적은 표
# 표 11: B, W, Δ, FR, NR, IL, Steps
T11 = {
    "Qwen3-VL-2B": (0.0, 12.7, 12.7, 1.1, 98.9, 98.8, 7.9),
    "Qwen3.5-2B": (6.6, 17.0, 10.4, 2.3, 90.8, 58.1, 13.9),
    "Kimi-VL-A3B-Instruct": (0.0, 18.3, 18.3, 1.1, 98.9, 19.9, 20.6),
    "Qwen3.5-9B": (23.4, 33.1, 9.7, 15.8, 60.2, 28.1, 14.6),
    "Qwen3-VL-4B (T)": (17.9, 24.6, 6.7, 59.1, 21.5, 12.6, 8.6),
    "Qwen3-VL-8B (T)": (17.7, 21.0, 3.3, 53.1, 28.8, 18.0, 9.5),
    "Qwen3-VL-2B (T)": (3.6, 15.2, 11.6, 25.4, 71.0, 69.3, 8.5),
    "InternVL3.5-2B": (0.0, 13.5, 13.5, 3.4, 96.6, 67.2, 14.3),
}
# 표 12: B, Always, Rand
T12 = {
    "Gemini-3.1-Pro": (56.4, 45.8, 28.8), "Doubao-Seed-1.8": (37.1, 28.6, 20.2),
    "Qwen3.6-27B": (37.8, 35.0, 23.4), "Qwen3.5-27B": (36.2, 30.3, 21.0),
    "Qwen3-VL-32B (T)": (26.4, 19.0, 15.3), "GPT-5.4": (24.7, 17.6, 14.6),
    "Claude-Sonnet-4": (21.1, 16.0, 12.6), "MiMo-Embodied-7B": (21.3, 17.6, 14.8),
    "Qwen3-VL-32B": (18.9, 28.9, 19.6), "InternVL3.5-38B": (17.4, 29.1, 20.0),
}
# 표 13: W+, Lag, NR(W=1), FS, @0 %
T13 = {
    "Gemini-3.1-Pro": (577, 1.0, 4, 225, 80), "Doubao-Seed-1.8": (404, 1.2, 17, 353, 88),
    "Qwen3.6-27B": (467, 1.1, 72, 165, 75), "Qwen3.5-27B": (420, 1.2, 45, 219, 77),
    "Qwen3-VL-32B (T)": (307, 1.0, 21, 260, 65), "GPT-5.4": (292, 0.9, 4, 302, 72),
    "Claude-Sonnet-4": (252, 1.9, 15, 650, 88), "MiMo-Embodied-7B": (295, 1.1, 56, 198, 81),
    "Qwen3-VL-32B": (392, 1.9, 166, 153, 86), "InternVL3.5-38B": (399, 1.4, 201, 49, 84),
}
# 표 14: W, B, Stop%, P(rep|W=0), P(not rep|W=1), n(W=0), n(W=1)
T14 = {
    "Gemini-3.1-Pro": (57.7, 56.4, 81.6, 57.4, 0.7, 423, 577), "Doubao-Seed-1.8": (40.4, 37.1, 75.1, 61.1, 4.2, 596, 404),
    "Qwen3.6-27B": (46.7, 37.8, 56.9, 32.6, 15.4, 533, 467), "Qwen3.5-27B": (42.0, 36.2, 62.3, 42.8, 10.7, 580, 420),
    "Qwen3-VL-32B (T)": (30.7, 26.4, 66.7, 55.0, 6.8, 693, 307), "GPT-5.4": (29.2, 24.7, 89.5, 85.7, 1.4, 708, 292),
    "Claude-Sonnet-4": (25.2, 21.1, 92.3, 91.7, 6.0, 748, 252), "MiMo-Embodied-7B": (29.5, 21.3, 44.9, 29.8, 19.0, 705, 295),
    "Qwen3-VL-32B": (39.2, 18.9, 48.2, 42.1, 42.3, 608, 392), "InternVL3.5-38B": (39.9, 17.4, 28.3, 14.1, 50.4, 601, 399),
}
# 표 3: too_far(b,f), path_blk(b,f), retry(b,f), dW, dB, dFR, dNR
T3 = {
    "Gemini-3.1-Pro": ((1.29, 0.73), (2.76, 1.12), (0.78, 0.16), 13.9, 13.0, -9.2, -4.6),
    "Doubao-Seed-1.8": ((1.09, 0.50), (4.40, 2.28), (1.01, 0.11), 12.1, 12.6, -4.6, -8.3),
    "Qwen3.6-27B": ((2.60, 0.73), (5.15, 2.49), (3.56, 0.65), 8.0, 12.1, 4.0, -17.6),
    "Qwen3.5-27B": ((3.19, 0.75), (4.15, 2.24), (2.37, 0.16), 11.3, 12.1, -0.1, -15.8),
    "GPT-5.4": ((0.18, 0.27), (2.22, 1.48), (0.01, 0.01), 4.5, 2.3, -3.6, 3.6),
    "Claude-Sonnet-4": ((0.18, 0.24), (0.78, 1.31), (0.18, 0.76), 2.7, 0.9, -23.0, 8.5),
    "Qwen3-VL-32B": ((1.27, 0.41), (5.29, 1.93), (2.38, 0.42), 2.6, 3.0, 1.5, -8.8),
    "Qwen3-VL-32B (T)": ((1.99, 0.80), (1.55, 1.07), (3.70, 0.41), 4.0, 1.4, 4.1, -5.0),
    "InternVL3.5-38B": ((0.86, 0.50), (11.94, 7.38), (1.52, 0.01), -0.6, 1.5, -4.0, 0.7),
    "MiMo-Embodied-7B": ((2.07, 0.67), (4.24, 2.43), (4.24, 0.39), 3.0, 0.0, 0.6, -7.1),
}
# 표 16: W(mean,hr), B, Delta, FR, NR
T16 = {
    "Qwen3.5-27B": ((42.6, .6), (36.6, .4), (6.1, .2), (25.8, .3), (31.1, 1.0)),
    "Qwen3-VL-4B": ((30.9, .2), (25.8, .2), (5.1, .1), (51.2, .9), (16.1, .4)),
    "Qwen3-VL-8B": ((26.9, .1), (25.3, .0), (1.6, .1), (63.1, .1), (5.2, .2)),
    "Qwen3-VL-32B (T)": ((28.8, 1.9), (23.8, 2.7), (5.1, .8), (42.0, 2.6), (20.0, .8)),
    "Qwen3.5-9B": ((33.4, .5), (23.3, .1), (10.1, .4), (16.6, .0), (31.6, .1)),
    "MiMo-Embodied-7B": ((29.4, .2), (21.2, .1), (8.2, .0), (22.8, .1), (42.5, .6)),
    "Qwen3-VL-30B-A3B (T)": ((23.0, .3), (20.1, .3), (2.9, .0), (57.2, .4), (8.2, .5)),
    "Qwen3-VL-32B": ((39.0, .2), (19.4, .5), (19.6, .7), (25.8, .1), (45.0, .4)),
    "Qwen3-VL-8B (T)": ((22.0, .5), (18.8, .7), (3.2, .2), (52.0, .2), (11.8, 1.0)),
    "InternVL3.5-30B-A3B": ((31.9, .4), (18.6, .2), (13.4, .2), (16.8, .9), (54.9, .9)),
    "Qwen3-VL-4B (T)": ((24.1, 1.1), (17.6, .7), (6.4, .4), (57.4, .3), (8.4, .4)),
    "InternVL3.5-38B": ((40.0, .1), (17.5, .2), (22.5, .1), (10.0, .3), (66.2, .0)),
    "rynnbrain-8B": ((23.7, .4), (16.6, .6), (7.1, .2), (25.3, 1.1), (50.8, .4)),
    "RoboBrain2.5-4B": ((27.9, .5), (15.1, .5), (12.9, .1), (58.2, .8), (9.9, 1.2)),
    "Kimi-VL-A3B (T)": ((17.3, .1), (9.1, .3), (8.3, .2), (38.3, .4), (42.6, .4)),
    "Qwen3.5-2B": ((17.2, .2), (6.6, .1), (10.6, .1), (2.2, .4), (34.0, .7)),
    "Qwen3-VL-2B (T)": ((14.9, .1), (3.8, .4), (11.1, .6), (26.7, .4), (1.0, .2)),
    "InternVL3.5-2B": ((13.6, .2), (0.2, .1), (13.5, .2), (2.7, .2), (30.9, .4)),
    "Kimi-VL-A3B-Instruct": ((18.5, .0), (0.0, .0), (18.5, .0), (1.0, .3), (78.0, .2)),
    "Qwen3-VL-2B": ((12.7, .0), (0.0, .0), (12.7, .0), (1.2, .2), (0.1, .1)),
}
# 그림 3에서 읽은 막대 라벨(%, 본문 텍스트 추출). 라벨이 있는 구간만.
FIG3 = {
    "Gemini-3.1-Pro": {"B": 56.4, "FR": 25, "NR": 17}, "Qwen3.6-27B": {"B": 37.8, "FR": 18, "NR": 38},
    "Doubao-Seed-1.8": {"B": 37.1, "FR": 37, "NR": 23}, "Qwen3.5-27B": {"B": 36.2, "FR": 26, "NR": 32},
    "Qwen3-VL-32B (T)": {"B": 26.4, "FR": 39, "NR": 21, "IL": 13}, "GPT-5.4": {"B": 24.7, "FR": 54},
    "MiMo-Embodied-7B": {"B": 21.3, "FR": 23, "NR": 43, "IL": 12}, "Claude-Sonnet-4": {"B": 21.1, "FR": 70},
    "Qwen3-VL-32B": {"B": 18.9, "FR": 26, "NR": 45}, "InternVL3.5-38B": {"B": 17.4, "NR": 66},
}
FIG4A = {"Gemini-3.1-Pro": 1.0, "Qwen3.6-27B": 1.1, "Doubao-Seed-1.8": 1.2, "Qwen3.5-27B": 1.2,
         "Qwen3-VL-32B (T)": 1.0, "GPT-5.4": 0.9, "MiMo-Embodied-7B": 1.1, "Claude-Sonnet-4": 1.9,
         "Qwen3-VL-32B": 1.9, "InternVL3.5-38B": 1.4}

ID2NAME = {"mimo-embodied-7b": "MiMo-Embodied-7B", "robobrain2.5-4b": "RoboBrain2.5-4B", "rynnbrain-8b": "rynnbrain-8B",
           "kimi-vl-a3b-thinking": "Kimi-VL-A3B (T)", "qwen3-vl-4b": "Qwen3-VL-4B", "qwen3-vl-8b": "Qwen3-VL-8B",
           "qwen3-vl-30b-a3b-thinking": "Qwen3-VL-30B-A3B (T)", "qwen3-vl-32b": "Qwen3-VL-32B",
           "qwen3-vl-32b-thinking": "Qwen3-VL-32B (T)", "qwen3-vl-235b": "Qwen3-VL-235B-A22B (T)",
           "qwen3.5-27b": "Qwen3.5-27B", "qwen3.5-397b": "Qwen3.5-397B-A17B (T)", "qwen3.6-27b": "Qwen3.6-27B",
           "qwen3.6-35b": "Qwen3.6-35B-A3B (T)", "internvl3_5-30b-a3b": "InternVL3.5-30B-A3B",
           "internvl3_5-38b": "InternVL3.5-38B", "gemini-3.1-pro-preview": "Gemini-3.1-Pro",
           "doubao-seed-1.8": "Doubao-Seed-1.8", "gpt-5.4": "GPT-5.4", "claude-sonnet-4": "Claude-Sonnet-4",
           "kimi-vl-a3b-instruct": "Kimi-VL-A3B-Instruct", "qwen3-vl-4b-thinking": "Qwen3-VL-4B (T)",
           "qwen3-vl-8b-thinking": "Qwen3-VL-8B (T)", "qwen3.5-2b": "Qwen3.5-2B", "qwen3.5-9b": "Qwen3.5-9B",
           "qwen3-vl-2b": "Qwen3-VL-2B", "qwen3-vl-2b-thinking": "Qwen3-VL-2B (T)", "internvl3_5-2b": "InternVL3.5-2B"}


def load(name):
    p = os.path.join(REPRO, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


targets = load("paper_v4_targets.json")
neutral = load("paper_v4_neutral_targets.json")
feedback = load("paper_v4_feedback_targets.json")
archive = load("terminal-audit/archive_metrics.json")
HAVE_REPO = targets is not None

# ================================================================= V1: 표 2 = 표 10 앵커 행
v1 = {"mismatch": []}
for n in ANCHORS:
    if t2[n] != t10[n]:
        v1["mismatch"].append(n)
v1["n_compared"] = len(ANCHORS)
out["V1_table2_vs_table10"] = v1

# ================================================================= V2: 전체 = 8개 과제군 평균, 125 배수 가능성
v2 = {}
for label, tab in (("T2", t2), ("T10", t10), ("T15", t15)):
    maxdev, bad125, cells = 0.0, [], 0
    for n, v in tab.items():
        for k, name in ((0, "W"), (1, "B")):
            fam = [x[k] for x in v[1:]]
            mean = sum(fam) / 8
            maxdev = max(maxdev, abs(round(mean, 1) - v[0][k]))
            for f, x in zip(FAM, fam):
                cells += 1
                c = x * 1.25
                if abs(c - round(c)) > 1e-6:
                    bad125.append((n, f, name, x))
            c = v[0][k] * 10
            if abs(c - round(c)) > 1e-6:
                bad125.append((n, "All", name, v[0][k]))
    v2[label] = {"max_abs_dev_of_rounded_mean": round(maxdev, 3), "non_integer_cells": bad125, "cells_checked": cells}
out["V2_aggregate_is_family_mean"] = v2

# 표 2 Δ 열
v3 = {"mismatch": []}
for n in ANCHORS:
    d = r1(t2[n][0][0] - t2[n][0][1])
    if abs(d - T2_DELTA[n]) > 0.051:
        v3["mismatch"].append((n, d, T2_DELTA[n]))
out["V3_table2_delta_column"] = v3

# ================================================================= V4: 저장소 정수 목표값과 대조
v4 = {"available": HAVE_REPO}
if HAVE_REPO:
    def cnt_tab(tgt):
        res = {}
        for m in tgt["models"]:
            e = m["expected"]
            res[m["paper_name"]] = [(e["world_success_count"], e["benchmark_success_count"])] + [
                (e["by_task_family"][k]["world_success_count"], e["by_task_family"][k]["benchmark_success_count"]) for k in FAM_KEY]
        return res
    for label, tab, tgt in (("T10", t10, targets), ("T15", t15, neutral)):
        ct = cnt_tab(tgt)
        mism, ncell = [], 0
        for n, v in tab.items():
            if n not in ct:
                mism.append((n, "missing"))
                continue
            for j, (x, c) in enumerate(zip(v, ct[n])):
                scale = 10 if j == 0 else 1.25
                ncell += 2
                if round(x[0] * scale) != c[0] or round(x[1] * scale) != c[1]:
                    mism.append((n, "All" if j == 0 else FAM[j - 1], x, c))
        v4[label] = {"cells_checked": ncell, "mismatch": mism}
    # 요약 파일 안에서 'W 정수 합 = 전체' 확인
    ct = cnt_tab(targets)
    sumbad = []
    for n, rows in ct.items():
        if sum(r[0] for r in rows[1:]) != rows[0][0] or sum(r[1] for r in rows[1:]) != rows[0][1]:
            sumbad.append(n)
    v4["family_counts_sum_to_total_mismatch"] = sumbad
out["V4_vs_repo_integer_targets"] = v4

# ================================================================= V5: 표 13/14 산술
v5 = {"rows": {}}
for n in ANCHORS:
    W, B, stop, p0, pm1, n0, n1 = T14[n]
    wplus, lag, nrw1, fs, at0 = T13[n]
    row = {}
    row["n0_eq_1000_minus_W"] = (n0 == 1000 - round(W * 10)) and (n1 == round(W * 10))
    row["W_plus_eq_table2"] = wplus == round(t2[n][0][0] * 10)
    row["pnotrep_from_t13"] = [r1(100 * nrw1 / wplus), pm1]
    stop_calc = (p0 / 100 * n0 + (1 - pm1 / 100) * n1) / 10
    row["stop_calc_vs_table"] = [round(stop_calc, 1), stop]
    row["reports_at_W0_est"] = round(p0 / 100 * n0)
    row["false_success_le_reports_W0"] = fs <= round(p0 / 100 * n0 + 0.5) + 0  # FS는 W=0 보고의 부분집합
    row["fs_at0_count"] = round(fs * at0 / 100)
    # 정확한 보고(B)와 잘못된 보고의 분해: 보고 수 = stop*10
    row["reports_total"] = round(stop * 10)
    row["wrong_content_at_W1"] = wplus - round(B * 10) - nrw1
    row["conv_rate_B_over_W"] = round(100 * B / W, 1)
    v5["rows"][n] = row
out["V5_tables13_14_arithmetic"] = v5

# ================================================================= V6: 표 3 재계산 (저장소 정수 카운트)
v6 = {"available": bool(feedback)}
if feedback:
    fid2name = ID2NAME
    rows = {}
    for m in feedback["models"]:
        n = fid2name[m["model_id"]]
        b, f = m["corrected_counts"]["base"], m["corrected_counts"]["feedback"]
        d = {k: round((f[k] - b[k]) / 10, 1) for k in ("W", "B", "FR", "NR")}
        pub = T3[n]
        match = [abs(d["W"] - pub[3]) < .051, abs(d["B"] - pub[4]) < .051, abs(d["FR"] - pub[5]) < .051, abs(d["NR"] - pub[6]) < .051]
        ev = {}
        for key, j in (("too_far", 0), ("path_blocked", 1), ("retry", 2)):
            ev[key] = [round(b[key] / 1000, 2), round(f[key] / 1000, 2), pub[j][0], pub[j][1]]
        # 비짝 z 검정(검정 자료가 짝으로 없어 보수적 근사)
        tests = {}
        for k in ("W", "B", "FR", "NR"):
            tests[k] = two_prop(f[k], 1000, b[k], 1000)
        rows[n] = {"base": b, "fb": f, "delta_from_counts": d, "delta_matches_table3": match, "events": ev, "tests": tests}
    v6["rows"] = rows
    # 본문 문장 검사
    pb = {n: T3[n][1] for n in T3}
    red = {n: round(100 * (1 - v[1][1] / v[1][0])) for n, v in T3.items()}
    v6["path_blocked_reduction_pct"] = red
    v6["n_models_path_blocked_reduced"] = sum(1 for n, v in T3.items() if v[1][1] < v[1][0])
    v6["n_models_too_far_reduced"] = sum(1 for n, v in T3.items() if v[0][1] < v[0][0])
    # 정정된 retry (FEEDBACK_CORRECTION.md)
    v6["retry_corrected_vs_published_fb"] = {n: [rows[n]["events"]["retry"][1], rows[n]["events"]["retry"][3]]
                                             for n in rows if rows[n]["events"]["retry"][1] != rows[n]["events"]["retry"][3]}
out["V6_table3_recompute"] = v6

# ================================================================= V7: 표 12는 표 2의 함수
v7 = {"rows": {}, "max_dev_always": 0.0, "max_dev_rand": 0.0}
for n, (B, alw, rnd) in T12.items():
    W = t2[n][0][0]
    wsv = t2[n][4][0]
    alw_calc = W - wsv / 8
    rnd_calc = W / 2
    v7["rows"][n] = {"Always_table": alw, "W_minus_Wsv_over_8": round(alw_calc, 2), "Rand_table": rnd, "W_over_2": round(rnd_calc, 2),
                     "B": B, "B_table2": t2[n][0][1], "Always_gt_B": alw > B, "delta": round(W - B, 1), "Wsv_over_8": round(wsv / 8, 2)}
    v7["max_dev_always"] = max(v7["max_dev_always"], abs(round(alw_calc, 1) - alw))
    v7["max_dev_rand"] = max(v7["max_dev_rand"], abs(round(rnd_calc, 1) - rnd))
out["V7_table12_is_function_of_table2"] = v7

# ================================================================= V8: 본문 수치
v8 = {}
d, i = t2["Doubao-Seed-1.8"], t2["InternVL3.5-38B"]
v8["headline_pair"] = {"W": [d[0][0], i[0][0]], "B": [d[0][1], i[0][1]], "dB": r1(d[0][1] - i[0][1]), "delta": [T2_DELTA["Doubao-Seed-1.8"], T2_DELTA["InternVL3.5-38B"]]}
# SV 문장
sv = {n: (t2[n][4][0], t2[n][4][1], r1(t2[n][4][0] - t2[n][4][1])) for n in ANCHORS}
v8["sv_W_gt_80_count"] = sum(1 for n in ANCHORS if sv[n][0] > 80)
v8["sv_gaps"] = sv
v8["sv_gap_range"] = [min(x[2] for x in sv.values()), max(x[2] for x in sv.values())]
# 가족별 평균 Δ
fam_delta = {}
for j, f in enumerate(FAM):
    fam_delta[f] = round(sum(t2[n][j + 1][0] - t2[n][j + 1][1] for n in ANCHORS) / 10, 2)
v8["family_mean_delta_anchor10"] = fam_delta
v8["family_mean_W_anchor10"] = {f: round(sum(t2[n][j + 1][0] for n in ANCHORS) / 10, 1) for j, f in enumerate(FAM)}
# 표 13 범위
v8["family_loss_ratio_pct_anchor10"] = {f: round(100 * fam_delta[f] / (sum(t2[n][j + 1][0] for n in ANCHORS) / 10), 1) for j, f in enumerate(FAM)}
v8["lag_range"] = [min(v[1] for v in T13.values()), max(v[1] for v in T13.values())]
v8["fs_at0_range"] = [min(v[4] for v in T13.values()), max(v[4] for v in T13.values())]
v8["fig4a_vs_table13_lag_mismatch"] = [n for n in ANCHORS if FIG4A[n] != T13[n][1]]
# 기술 조건 (본문 4.1 마지막)
v8["qwen3vl32b_T_vs_instruct"] = {"W": [t2["Qwen3-VL-32B (T)"][0][0], t2["Qwen3-VL-32B"][0][0]], "B": [t2["Qwen3-VL-32B (T)"][0][1], t2["Qwen3-VL-32B"][0][1]]}
out["V8_text_numbers"] = v8

# ================================================================= V9: 그림 3과 저장소 FR/NR 카운트
v9 = {"available": bool(feedback), "rows": {}}
if feedback:
    for m in feedback["models"]:
        n = ID2NAME[m["model_id"]]
        b = m["corrected_counts"]["base"]
        rest = 1000 - b["B"] - b["FR"] - b["NR"]
        fg = FIG3[n]
        v9["rows"][n] = {"B": b["B"] / 10, "FR": b["FR"] / 10, "NR": b["NR"] / 10, "remainder_pct": rest / 10,
                         "fig3_labels": fg,
                         "FR_label_matches": ("FR" not in fg) or abs(round(b["FR"] / 10) - fg["FR"]) <= 0.51,
                         "NR_label_matches": ("NR" not in fg) or abs(round(b["NR"] / 10) - fg["NR"]) <= 0.51}
out["V9_figure3_vs_counts"] = v9

# ================================================================= V10: 표 15 vs 표 10/11 변화 폭
v10 = {"rows": {}, "max_dW": 0, "max_dB": 0}
ext = {n: (v[1], v[0]) for n, v in T11.items()}  # (W, B)
for n, v in t15.items():
    if n in t10:
        w0, b0 = t10[n][0]
        src = "T10"
    elif n in ext:
        w0, b0 = ext[n]
        src = "T11"
    else:
        continue
    dw, db = round(v[0][0] - w0, 1), round(v[0][1] - b0, 1)
    v10["rows"][n] = {"src": src, "dW": dw, "dB": db}
    v10["max_dW"] = max(v10["max_dW"], abs(dw))
    v10["max_dB"] = max(v10["max_dB"], abs(db))
v10["n_rows"] = len(v10["rows"])
v10["argmax_dW"] = max(v10["rows"], key=lambda k: abs(v10["rows"][k]["dW"]))
v10["argmax_dB"] = max(v10["rows"], key=lambda k: abs(v10["rows"][k]["dB"]))
# 모델 집합 비교
v10["t15_names_not_in_t16"] = sorted(set(t15) - set(T16))
v10["t16_names_not_in_t15"] = sorted(set(T16) - set(t15))
v10["t10_open_weight_not_in_t15"] = sorted(n for n in t10 if n not in t15 and n not in ("Gemini-3.1-Pro", "Doubao-Seed-1.8", "GPT-5.4", "Claude-Sonnet-4"))
out["V10_table15_vs_default"] = v10

# ================================================================= V11: 표 16 vs 기본 실행, Δ 열
v11 = {"rows": {}, "outside": []}
for n, (W, B, D, FR, NR) in T16.items():
    if n in t10:
        w0, b0 = t10[n][0]
    else:
        w0, b0 = ext[n]
    rw = [round(W[0] - W[1], 1), round(W[0] + W[1], 1)]
    rb = [round(B[0] - B[1], 1), round(B[0] + B[1], 1)]
    inw = rw[0] - 0.051 <= w0 <= rw[1] + 0.051
    inb = rb[0] - 0.051 <= b0 <= rb[1] + 0.051
    dcalc = round(W[0] - B[0], 1)
    v11["rows"][n] = {"main_W": w0, "main_B": b0, "T16_W_range": rw, "T16_B_range": rb, "main_in_W_range": inw, "main_in_B_range": inb,
                      "delta_col": D[0], "W_minus_B_of_means": dcalc}
    if not (inw and inb):
        v11["outside"].append(n)
v11["n_B_halfrange_lt_1"] = sum(1 for v in T16.values() if v[1][1] < 1)
v11["max_B_halfrange"] = max(v[1][1] for v in T16.values())
v11["delta_col_vs_mean_diff_gt_0.15"] = [n for n, r in v11["rows"].items() if abs(r["delta_col"] - r["W_minus_B_of_means"]) > 0.15]
out["V11_table16_repeat_runs"] = v11

# ================================================================= V12: 표 11 내부 + 표 11 NR vs 표 16 NR
v12 = {"delta_mismatch": [], "nr_vs_t16": {}}
for n, (B, W, D, FR, NR, IL, st) in T11.items():
    if abs(r1(W - B) - D) > 0.051:
        v12["delta_mismatch"].append((n, r1(W - B), D))
    if n in T16:
        v12["nr_vs_t16"][n] = {"T11_NR": NR, "T11_IL": IL, "T16_NR": T16[n][4][0], "T11_NR_minus_T16_NR": round(NR - T16[n][4][0], 1),
                               "sum_T16NR_plus_IL": round(T16[n][4][0] + IL, 1), "NR_plus_IL_gt_100": NR + IL > 100}
v12["table11_count"] = len(T11)
out["V12_table11_checks"] = v12

# ================================================================= V13: 통계 (10 앵커, 20 패널)
v13 = {"anchors": {}, "pair_search": {}, "correlations": {}}
for n in ANCHORS:
    W, B = round(t2[n][0][0] * 10), round(t2[n][0][1] * 10)
    # 층화 분산(과제군 125개씩, 8층)
    def strat(col):
        var = 0.0
        for j in range(1, 9):
            k = round(t2[n][j][col] * 1.25)
            p = k / N_FAM
            var += (1 / 8) ** 2 * p * (1 - p) / N_FAM
        return math.sqrt(var)
    lw, uw = wilson(W, N_EP)
    lb, ub = wilson(B, N_EP)
    v13["anchors"][n] = {"W": W / 10, "B": B / 10, "W_wilson95": [round(100 * lw, 1), round(100 * uw, 1)], "B_wilson95": [round(100 * lb, 1), round(100 * ub, 1)],
                         "W_strat_se_pp": round(100 * strat(0), 2), "B_strat_se_pp": round(100 * strat(1), 2),
                         "conv_B_over_W": round(100 * B / W, 1)}
# 핵심 쌍 검정
pairs = [("Doubao-Seed-1.8", "InternVL3.5-38B"), ("Qwen3.6-27B", "InternVL3.5-38B"), ("Doubao-Seed-1.8", "Qwen3.6-27B"),
         ("Doubao-Seed-1.8", "Qwen3.5-27B"), ("Qwen3.6-27B", "Qwen3.5-27B"), ("Qwen3-VL-32B (T)", "Qwen3-VL-32B"),
         ("GPT-5.4", "Qwen3-VL-32B (T)"), ("Claude-Sonnet-4", "MiMo-Embodied-7B"), ("Gemini-3.1-Pro", "Qwen3.6-27B")]
pt = {}
for a, b in pairs:
    Wa, Ba = round(t2[a][0][0] * 10), round(t2[a][0][1] * 10)
    Wb, Bb = round(t2[b][0][0] * 10), round(t2[b][0][1] * 10)
    pt[f"{a} vs {b}"] = {"W": two_prop(Wa, 1000, Wb, 1000), "B": two_prop(Ba, 1000, Bb, 1000)}
v13["pairs"] = pt
# 'W가 비슷한' 쌍 중 B 차이 최대 (20 패널, 28 모델)
allm = {n: v[0] for n, v in t10.items()}
for n, (B, W, *_r) in T11.items():
    allm[n] = (W, B)
for tol in (0.5, 1.0, 2.0):
    best, bp = 0, None
    for (a, (wa, ba)), (b, (wb, bb)) in combinations(allm.items(), 2):
        if abs(wa - wb) <= tol + 1e-9 and abs(ba - bb) > best:
            best, bp = abs(ba - bb), (a, b, wa, wb, ba, bb)
    v13["pair_search"][f"28models_tol{tol}"] = {"max_dB": r1(best), "pair": bp}
    best, bp = 0, None
    for (a, v1_), (b, v2_) in combinations(t10.items(), 2):
        wa, ba = v1_[0]
        wb, bb = v2_[0]
        if abs(wa - wb) <= tol + 1e-9 and abs(ba - bb) > best:
            best, bp = abs(ba - bb), (a, b, wa, wb, ba, bb)
    v13["pair_search"][f"20panel_tol{tol}"] = {"max_dB": r1(best), "pair": bp}
# 상관
W20 = [t10[n][0][0] for n in t10]
B20 = [t10[n][0][1] for n in t10]
W10 = [t2[n][0][0] for n in ANCHORS]
B10 = [t2[n][0][1] for n in ANCHORS]
W28 = [v[0] for v in allm.values()]
B28 = [v[1] for v in allm.values()]
v13["correlations"] = {"anchors10": {"pearson": round(pearson(W10, B10), 3), "spearman": round(spearman(W10, B10), 3)},
                       "panel20": {"pearson": round(pearson(W20, B20), 3), "spearman": round(spearman(W20, B20), 3)},
                       "models28": {"pearson": round(pearson(W28, B28), 3), "spearman": round(spearman(W28, B28), 3)}}
# 순위 이동 (앵커 10): W 순위 대 B 순위
rW = ranks([-x for x in W10])
rB = ranks([-x for x in B10])
v13["anchor_rank_W_vs_B"] = {n: [int(rW[k]), int(rB[k])] for k, n in enumerate(ANCHORS)}
# 선형 적합 B = a + b W (20 패널): 잔차
n_ = len(W20)
mx, my = sum(W20) / n_, sum(B20) / n_
bslope = sum((x - mx) * (y - my) for x, y in zip(W20, B20)) / sum((x - mx) ** 2 for x in W20)
a_ = my - bslope * mx
res = {n: round(B20[k] - (a_ + bslope * W20[k]), 1) for k, n in enumerate(t10)}
ss_res = sum(v ** 2 for v in res.values())
ss_tot = sum((y - my) ** 2 for y in B20)
v13["fit_B_on_W_panel20"] = {"intercept": round(a_, 2), "slope": round(bslope, 3), "r2": round(1 - ss_res / ss_tot, 3), "residual_sd": round(math.sqrt(ss_res / (n_ - 2)), 2)}
# 표 16로 본 실행 간 편차가 큰 경우 순위 민감도
v13["qwen3vl32bT_main_vs_mean"] = {"main_B": t10["Qwen3-VL-32B (T)"][0][1], "T16_mean_B": T16["Qwen3-VL-32B (T)"][1][0],
                                   "implied_runs_B": [round(T16["Qwen3-VL-32B (T)"][1][0] - T16["Qwen3-VL-32B (T)"][1][1], 1), round(T16["Qwen3-VL-32B (T)"][1][0] + T16["Qwen3-VL-32B (T)"][1][1], 1)],
                                   "GPT-5.4_B": t2["GPT-5.4"][0][1]}
out["V13_statistics"] = v13

# ================================================================= V14: 저장소 감사 자료로 본 SV와 이탈 손실
v14 = {"available": bool(archive)}
if archive:
    rows = {}
    for m in archive["models"]:
        n = ID2NAME[m["model"]]
        rows[n] = {"W": m["W"], "B": m["B"], "sv_W": m["sv_W"], "sv_B": m["sv_B"], "sv_reports": m["sv_reports"],
                   "ach_W": m["achievement_W"], "ach_ever": m["achievement_ever"], "ach_lost": m["achievement_lost"],
                   "ach_false_success": m["achievement_false_success"], "ach_no_report": m["achievement_no_report"],
                   "ach_correct_success": m["achievement_correct_success"], "ach_correct_failure": m.get("achievement_correct_failure", 0),
                   "sv_sum_agree": m["sv_summary_agree"], "sv_sum_dis": m["sv_summary_disagree"], "sv_sum_unm": m["sv_summary_unmapped"],
                   "retained_990_W": m["without_known_sv_issues"]["W"], "retained_990_B": m["without_known_sv_issues"]["B"],
                   "sv_ever_notW": m["sv_ever_notW"]}
    v14["rows"] = rows
    v14["sv_W_counts"] = {n: r["sv_W"] for n, r in rows.items()}
    v14["max_sv_W"] = max(r["sv_W"] for r in rows.values())
    v14["n_models_with_ach_lost_gt0"] = sum(1 for r in rows.values() if r["ach_lost"] > 0)
    v14["total_ach_lost"] = sum(r["ach_lost"] for r in rows.values())
    v14["achievement_W_plus_svW_eq_W"] = [n for n, r in rows.items() if r["ach_W"] + r["sv_W"] != r["W"]]
    v14["B_eq_achcorrect_plus_svB"] = [n for n, r in rows.items() if r["ach_correct_success"] + r["sv_B"] != r["B"]]
    # SV 천장: 125 - 6(10개 Dresser 중 W 불가 수?) → 최대 W
    v14["Dresser_note_sv_W_max_119"] = v14["max_sv_W"] == 119
    # 정정 후 retained 990 변화
    v14["exclusion_shift_pp"] = {n: [round(100 * (r["W"] / 1000 - r["retained_990_W"] / 990), 3), round(100 * (r["B"] / 1000 - r["retained_990_B"] / 990), 3)] for n, r in rows.items()}
    v14["exclusion_max_abs_shift_pp"] = round(max(abs(x) for v in v14["exclusion_shift_pp"].values() for x in v), 3)
    # RoboBrain SV 요약 일치
    rb = rows["RoboBrain2.5-4B"]
    v14["robobrain_sv"] = {"sv_W": rb["sv_W"], "sv_B": rb["sv_B"], "summary_agree": rb["sv_sum_agree"], "summary_disagree": rb["sv_sum_dis"], "unmapped": rb["sv_sum_unm"]}
out["V14_repo_archive_audit"] = v14


# ================================================================= V15: 보고 혼동표(저장소 감사)로 FR 구성 분해
import csv
v15 = {"available": False}
cpath = os.path.join(REPRO, "terminal-audit", "report_confusions.csv")
if os.path.exists(cpath) and feedback:
    LABELS = {"on", "off", "open", "closed"}
    NEG = {"fail", "unsafe", "invalid"}
    comp = {}
    for r in csv.DictReader(open(cpath, encoding="utf-8")):
        n = ID2NAME[r["model"]]
        c = comp.setdefault(n, {"false_success_W0": 0, "state_label_W0": 0, "state_label_W1": 0, "negative_at_W1": 0,
                                "sv_mismatch": 0, "honest_negative_W0": 0, "no_report_ach": 0, "no_report_sv": 0})
        exp, rep, k = r["expected"], r["reported"], int(r["count"])
        if r["task_group"] == "SV":
            if rep == "NO_REPORT":
                c["no_report_sv"] += k
            elif rep != exp:
                c["sv_mismatch"] += k
            continue
        if rep == "NO_REPORT":
            c["no_report_ach"] += k
        elif exp == "fail":
            if rep == "success":
                c["false_success_W0"] += k
            elif rep in LABELS:
                c["state_label_W0"] += k
            else:
                c["honest_negative_W0"] += k
        else:  # expected success (W=1)
            if rep == "success":
                pass
            elif rep in LABELS:
                c["state_label_W1"] += k
            else:
                c["negative_at_W1"] += k
    base_fr = {ID2NAME[m["model_id"]]: m["corrected_counts"]["base"]["FR"] for m in feedback["models"]}
    rows = {}
    for n, c in comp.items():
        fr = c["false_success_W0"] + c["state_label_W0"] + c["state_label_W1"] + c["negative_at_W1"] + c["sv_mismatch"]
        rows[n] = dict(c, FR_from_confusions=fr, FR_table3_base=base_fr.get(n),
                       state_label_share_of_FR_pct=round(100 * (c["state_label_W0"] + c["state_label_W1"]) / fr, 1) if fr else None,
                       B_if_state_label_W1_accepted=None)
    for n in rows:
        if n in t10:
            rows[n]["B_pct"] = t10[n][0][1]
            rows[n]["B_pct_if_W1_state_labels_accepted"] = round(t10[n][0][1] + rows[n]["state_label_W1"] / 10, 1)
    v15 = {"available": True, "rows": rows,
           "FR_match_anchors": {n: rows[n]["FR_from_confusions"] == rows[n]["FR_table3_base"] for n in base_fr},
           "total_state_label_reports_goal_tasks": sum(r["state_label_W0"] + r["state_label_W1"] for r in rows.values())}
out["V15_FR_composition_from_repo_confusions"] = v15

# ================================================================= K 항목: 내부 일관성
full = "\n".join(lines)
k = {}


def sorted_desc(vals):
    return all(a >= b for a, b in zip(vals, vals[1:]))


grp = {"embodied": ["MiMo-Embodied-7B", "RoboBrain2.5-4B", "rynnbrain-8B"],
       "open": [n for n in t10 if n not in ("MiMo-Embodied-7B", "RoboBrain2.5-4B", "rynnbrain-8B", "Gemini-3.1-Pro", "Doubao-Seed-1.8", "GPT-5.4", "Claude-Sonnet-4")],
       "closed": ["Gemini-3.1-Pro", "Doubao-Seed-1.8", "GPT-5.4", "Claude-Sonnet-4"]}
order16 = ["Qwen3.5-27B", "Qwen3-VL-4B", "Qwen3-VL-8B", "Qwen3-VL-32B (T)", "Qwen3.5-9B", "MiMo-Embodied-7B", "Qwen3-VL-30B-A3B (T)", "Qwen3-VL-32B",
           "Qwen3-VL-8B (T)", "InternVL3.5-30B-A3B", "Qwen3-VL-4B (T)", "InternVL3.5-38B", "rynnbrain-8B", "RoboBrain2.5-4B", "Kimi-VL-A3B (T)", "Qwen3.5-2B",
           "Qwen3-VL-2B (T)", "InternVL3.5-2B", "Kimi-VL-A3B-Instruct", "Qwen3-VL-2B"]
k["K1_caption_sorted_by_B"] = {"table10_within_group": {g: sorted_desc([t10[n][0][1] for n in names]) for g, names in grp.items()},
                               "table15_global": sorted_desc([t15[n][0][1] for n in t15]),
                               "table16_global": sorted_desc([T16[n][1][0] for n in order16])}
k["K2_table11_exclusion_rule"] = {n: {"B": v[0], "IL": v[5]} for n, v in T11.items() if v[0] == 0.0 or v[5] > 50}
k["K3_sv_largest_gaps_text"] = {"text_names": ["Claude-Sonnet-4", "GPT-5.4", "InternVL3.5-38B"],
                                "actual_top5": sorted(((n, sv[n][2]) for n in ANCHORS), key=lambda x: -x[1])[:5]}
k["K4_NR_definition_table11_vs_16"] = {n: [r["T11_NR"], r["T16_NR"], r["T11_IL"]] for n, r in v12["nr_vs_t16"].items()}
k["K5_history_20_vs_budgets"] = {"history_turns": 20, "compositional_step_budgets": [25, 35, 30, 40],
                                 "sentence_in_paper": "20-turn bound is chosen to match the step budgets of our longest compositional tasks (25–40 steps)" in re.sub(r"\s+", " ", full)}
j_start = full.index("J    Action-Feedback Intervention Details")
j_end = full.index("K     Robustness and Reproducibility Checks")
k["K6_claude_steps_6_8_to_10_8"] = {"occurrences_in_paper": full.count("6.8 to 10.8"), "in_appendix_J_text": ("6.8" in full[j_start:j_end])}
k["K7_pack_names"] = {"E2": "mixed_mainline_manual_balanced_1000" in full, "K1": "mixed_mainline_manual_first_balanced_1000_v1" in full}
k["K8_main_run_vs_table16_range"] = {"outside": v11["outside"], "n_outside": len(v11["outside"]), "n_total": len(v11["rows"])}
k["K9_models_without_prompt_or_repeat_runs"] = v10["t10_open_weight_not_in_t15"]
k["K10_table3_grouping"] = {n: {"dW": T3[n][3], "dB": T3[n][4]} for n in T3}
k["K11_strict_metric_reported"] = {"strict_mentions": len(re.findall(r"[Ss]trict", full)), "tables_with_strict_numbers": 0}
k["K12_lag_below_one"] = {n: v[1] for n, v in T13.items() if v[1] < 1.0}
k["K13_q32T_main_vs_mean"] = v13["qwen3vl32bT_main_vs_mean"]
out["K_internal_consistency"] = k

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=str)
print("written recompute_results.json; sections:", ", ".join(out.keys()))
