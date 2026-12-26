"""ActQuant (arXiv:2605.24011 v4) 표·본문 수치 재계산과 검정.

- 표 1 행 평균·Δ, 스위트당 500회(합 2,000회) 격자 검사, Wilson 구간, Fisher 정확 검정, Holm 보정,
  전정밀도 대비 비열등성(Newcombe 차이 구간)
- 메모리 열 역산(파라미터 수·GiB 가능성), bpw 산술(GGUF 블록 형식의 척도·최솟값 오버헤드)
- 표 2 지연 배율, 표 3(v1 ↔ v4) 실로봇, 표 4 양팔, 표 5 절제, 표 6–15 부록 수치
실행: python3 analysis/recompute.py  → analysis/recompute_results.json
numpy, scipy만 쓴다. 시행 수를 가정한 곳은 결과 JSON의 assumptions에 적는다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")
Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def newcombe(k1, n1, k2, n2):
    """p1 - p2 의 Newcombe(하이브리드 Wilson) 95% 구간, %p 단위."""
    l1, u1 = [v / 100 for v in wilson(k1, n1)]
    l2, u2 = [v / 100 for v in wilson(k2, n2)]
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return [round(100 * lo, 2), round(100 * hi, 2)]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return [float(a) for a in adj]


def r(x, d=3):
    return float(round(x, d))


SUITES = ["Spatial", "Object", "Goal", "Long"]

# ---------------------------------------------------------------- 표 1 (v4 = v1, 같은 값)
# (model, method, backbone bpw) -> (Spatial, Object, Goal, Long, Avg, Delta, VLA bpw, Mem GB)
T1 = {
    ("OFT", "fp16", 16.0): (97.6, 98.4, 96.8, 95.1, 96.9, 0.00, 16.0, 14.3),
    ("OFT", "AWQ", 4.0): (94.6, 98.6, 96.8, 94.4, 96.1, -0.8, 4.3, 4.1),
    ("OFT", "AWQ", 3.0): (86.4, 98.0, 90.2, 91.4, 91.5, -5.4, 3.4, 3.2),
    ("OFT", "AWQ", 2.0): (0.0, 0.0, 0.0, 0.0, 0.0, -96.9, 2.7, 2.4),
    ("OFT", "GPTQ", 4.0): (90.8, 98.8, 96.4, 92.6, 94.6, -2.3, 4.3, 4.1),
    ("OFT", "GPTQ", 3.0): (82.4, 98.0, 88.8, 87.2, 89.0, -7.9, 3.4, 3.2),
    ("OFT", "GPTQ", 2.0): (0.0, 0.0, 0.0, 0.0, 0.0, -96.9, 2.7, 2.4),
    ("OFT", "QVLA", 4.0): (96.0, 98.7, 97.4, 95.2, 96.8, -0.1, 4.8, 4.5),
    ("OFT", "QVLA", 3.5): (82.9, 97.2, 91.4, 93.6, 91.3, -5.6, 4.3, 4.1),
    ("OFT", "QVLA", 3.0): (40.8, 56.8, 20.2, 31.8, 37.4, -59.5, 3.9, 3.7),
    ("OFT", "QVLA", 2.5): (0.0, 0.2, 0.0, 0.0, 0.0, -96.9, 3.4, 3.1),
    ("OFT", "ActQuant", 4.0): (96.0, 98.2, 97.2, 95.0, 96.6, -0.3, 4.4, 4.2),
    ("OFT", "ActQuant", 3.5): (95.8, 98.4, 96.0, 95.6, 96.5, -0.4, 3.8, 3.4),
    ("OFT", "ActQuant", 3.0): (92.8, 97.4, 94.0, 95.6, 95.0, -1.9, 3.5, 3.2),
    ("OFT", "ActQuant", 2.5): (86.4, 98.2, 84.8, 91.0, 90.1, -6.8, 3.0, 2.7),
    ("pi05", "fp16", 16.0): (98.4, 98.4, 97.6, 93.6, 97.0, 0.00, 16.0, 6.7),
    ("pi05", "AWQ", 4.0): (96.6, 98.0, 96.8, 93.0, 96.1, -0.9, 5.6, 2.4),
    ("pi05", "AWQ", 3.0): (93.4, 97.0, 91.4, 90.2, 93.0, -4.0, 5.0, 2.1),
    ("pi05", "AWQ", 2.0): (0.0, 0.0, 0.0, 0.0, 0.0, -97.0, 4.1, 1.7),
    ("pi05", "GPTQ", 4.0): (97.2, 96.8, 97.0, 91.8, 95.7, -1.3, 5.6, 2.4),
    ("pi05", "GPTQ", 3.0): (92.2, 95.4, 88.6, 89.0, 91.3, -5.7, 5.0, 2.1),
    ("pi05", "GPTQ", 2.0): (0.0, 0.0, 0.0, 0.0, 0.0, -97.0, 4.1, 1.7),
    ("pi05", "QVLA", 4.0): (98.0, 97.2, 96.4, 91.8, 95.8, -1.2, 6.3, 2.7),
    ("pi05", "QVLA", 3.5): (97.8, 96.2, 91.4, 92.6, 94.5, -2.5, 6.0, 2.5),
    ("pi05", "QVLA", 3.0): (97.4, 97.8, 87.8, 86.8, 92.5, -4.5, 5.6, 2.4),
    ("pi05", "QVLA", 2.5): (93.0, 97.6, 71.0, 55.0, 79.2, -17.8, 5.3, 2.2),
    ("pi05", "QVLA", 2.0): (0.0, 0.0, 0.0, 0.0, 0.0, -97.0, 4.7, 2.0),
    ("pi05", "ActQuant", 4.0): (98.4, 99.4, 96.8, 91.8, 96.6, -0.4, 6.2, 2.7),
    ("pi05", "ActQuant", 3.5): (99.0, 99.6, 94.0, 92.4, 96.3, -0.7, 5.8, 2.5),
    ("pi05", "ActQuant", 3.0): (98.2, 98.8, 95.0, 87.2, 94.8, -2.2, 5.6, 2.4),
    ("pi05", "ActQuant", 2.5): (96.6, 98.4, 74.0, 73.6, 85.7, -11.3, 5.2, 2.2),
    ("pi05", "ActQuant", 2.0): (61.2, 80.0, 25.0, 25.0, 48.0, -49.0, 4.8, 2.0),
}
N_SUITE = 500  # 부록 I·L: 표 1은 2,000회(4 스위트 × 10 과제 × 50회)


def key(k):
    return f"{k[0]}|{k[1]}|{k[2]}"


def counts(row):
    """스위트별 성공 수(500회 기준). 정수가 아니면 반올림하고 격자 밖으로 표시."""
    out, off = [], []
    for s, v in zip(SUITES, row[:4]):
        x = v * N_SUITE / 100
        out.append(int(round(x)))
        if abs(x - round(x)) > 1e-6:
            off.append(f"{s} {v} = {x:.1f}/500")
    return out, off


def table1():
    res = {"rows": {}, "grid_off": [], "avg_mismatch": [], "delta_mismatch": []}
    for k, row in T1.items():
        mean4 = sum(row[:4]) / 4
        base = T1[(k[0], "fp16", 16.0)][4]
        c, off = counts(row)
        tot = sum(c)
        res["rows"][key(k)] = {
            "mean_of_4": r(mean4, 3), "reported_avg": row[4],
            "delta_recomputed": r(row[4] - base, 2), "reported_delta": row[5],
            "pooled_k_of_2000": tot, "wilson95_pooled": wilson(tot, 4 * N_SUITE),
            "implied_params_B_from_mem": r(row[7] * 8 / row[6], 3),
        }
        if off:
            res["grid_off"].append({"row": key(k), "cells": off})
        if abs(mean4 - row[4]) > 0.05 + 1e-9:  # 반올림으로 설명되지 않는 차이만
            res["avg_mismatch"].append({"row": key(k), "mean_of_4": r(mean4, 3), "reported": row[4]})
        if abs((row[4] - base) - row[5]) > 0.051:
            res["delta_mismatch"].append({"row": key(k), "recomputed": r(row[4] - base, 2), "reported": row[5]})

    # 비교: ActQuant 대 fp16, ActQuant 대 같은 bpw의 가장 높은 기준선 (합 2,000회)
    comps = []
    for model in ("OFT", "pi05"):
        fp = T1[(model, "fp16", 16.0)]
        cf, _ = counts(fp)
        for b in (4.0, 3.5, 3.0, 2.5, 2.0):
            if (model, "ActQuant", b) not in T1:
                continue
            aq = T1[(model, "ActQuant", b)]
            ca, _ = counts(aq)
            ka, kf = sum(ca), sum(cf)
            comps.append({"cmp": f"{model} ActQuant {b} vs fp16", "k1": ka, "k2": kf, "n": 2000,
                          "diff_pp": r(100 * (ka - kf) / 2000, 2), "newcombe95": newcombe(ka, 2000, kf, 2000),
                          "p": fisher(ka, 2000, kf, 2000)})
            bases = [(m, T1[(model, m, b)]) for m in ("AWQ", "GPTQ", "QVLA") if (model, m, b) in T1]
            if bases:
                m, best = max(bases, key=lambda t: t[1][4])
                cb, _ = counts(best)
                kb = sum(cb)
                comps.append({"cmp": f"{model} ActQuant {b} vs {m} {b}", "k1": ka, "k2": kb, "n": 2000,
                              "diff_pp": r(100 * (ka - kb) / 2000, 2), "newcombe95": newcombe(ka, 2000, kb, 2000),
                              "p": fisher(ka, 2000, kb, 2000)})
    adj = holm([c["p"] for c in comps])
    for c, a in zip(comps, adj):
        c["p_holm"] = a
        c["p"] = float(f"{c['p']:.3g}")
        c["p_holm"] = float(f"{a:.3g}")
    res["comparisons_pooled"] = comps

    # 스위트별: OFT ActQuant 3.0 대 fp16 (초록의 95.0% 행)
    suite = []
    fp = counts(T1[("OFT", "fp16", 16.0)])[0]
    aq = counts(T1[("OFT", "ActQuant", 3.0)])[0]
    ps = [fisher(a, 500, f, 500) for a, f in zip(aq, fp)]
    for s, a, f, p, ph in zip(SUITES, aq, fp, ps, holm(ps)):
        suite.append({"suite": s, "actquant": a, "fp16": f, "diff_pp": r((a - f) / 5, 2),
                      "newcombe95": newcombe(a, 500, f, 500), "p": float(f"{p:.3g}"), "p_holm": float(f"{ph:.3g}")})
    res["oft_3bpw_vs_fp16_by_suite"] = suite

    # "95.0% 유지"의 두 읽기
    res["retain_reading"] = {
        "OFT_3.0_absolute": 95.0, "OFT_3.0_relative_to_fp16": r(100 * 95.0 / 96.9, 2),
        "pi05_3.0_absolute": 94.8, "pi05_3.0_relative_to_fp16": r(100 * 94.8 / 97.0, 2),
        "OFT_2.5_absolute": 90.1, "OFT_2.5_relative": r(100 * 90.1 / 96.9, 2),
    }
    # 기준선이 3.0 bpw에서 동작하는지 (v1 초록 "at or below 3 bpw 유일" 문장 대조)
    res["baselines_at_3bpw"] = {key(k): v[4] for k, v in T1.items() if k[2] == 3.0 and k[1] != "ActQuant"}
    return res


# ---------------------------------------------------------------- 메모리·bpw 산술
# GGUF 블록 형식(QK_K = 256): 블록 하나의 바이트 수 (llama.cpp ggml-common.h 구조체 크기)
GGUF_BLOCK_BYTES = {
    "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "Q2_K": 84, "IQ3_XXS": 98, "IQ3_S": 110, "Q3_K": 110,
    "IQ4_XS": 136, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210,
}
# 저장소 tools/hsic/allocate.py의 메뉴 값
ALLOC_MENU_BPW = {"IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5625, "Q2_K": 2.625, "IQ3_XXS": 3.0625,
                  "IQ3_S": 3.4375, "Q3_K": 3.4375, "IQ4_XS": 4.25, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625}
# 형식별 '부호(코드) 비트'와 '척도·최솟값 비트' 분해 (256개 묶음 기준, 구조체 필드)
K_BREAKDOWN = {
    "Q2_K": {"codes": 2 * 256, "scales_mins_4bit": 16 * 8, "superblock_fp16": 2 * 16},
    "Q3_K": {"codes": 3 * 256, "scales_6bit": 16 * 6, "superblock_fp16": 16},
    "Q4_K": {"codes": 4 * 256, "scales_mins_6bit": 8 * 12, "superblock_fp16": 2 * 16},
    "Q5_K": {"codes": 5 * 256, "scales_mins_6bit": 8 * 12, "superblock_fp16": 2 * 16},
    "Q6_K": {"codes": 6 * 256, "scales_8bit": 16 * 8, "superblock_fp16": 16},
}


def gemma2b_layer():
    """PaliGemma(Gemma 2B) 한 층: hidden 2048, 헤드 8, KV 헤드 1, head_dim 256, MLP 16384 (공개 config)."""
    h, kv, ff = 2048, 256, 16384
    return {"Q": h * h, "K": h * kv, "V": h * kv, "O": h * h, "gate": h * ff, "up": h * ff, "down": ff * h}


def llama7b_layer():
    h, ff = 4096, 11008
    return {"Q": h * h, "K": h * h, "V": h * h, "O": h * h, "gate": h * ff, "up": h * ff, "down": ff * h}


def memory():
    res = {}
    # GGUF 형식 bpw = 블록 바이트 × 8 / 256 : 메뉴 값과 같은지
    res["gguf_bpw_check"] = {t: {"from_struct": b * 8 / 256, "menu": ALLOC_MENU_BPW[t],
                                 "match": abs(b * 8 / 256 - ALLOC_MENU_BPW[t]) < 1e-9}
                             for t, b in GGUF_BLOCK_BYTES.items()}
    res["k_quant_breakdown_bpw"] = {t: {kk: v / 256 for kk, v in d.items()} | {"total": sum(d.values()) / 256}
                                    for t, d in K_BREAKDOWN.items()}
    # 표 1 메모리 열: 14.3 GB를 GiB로 읽으면
    res["fp16_OFT"] = {"reported": 14.3, "as_GiB_to_GB": r(14.3 * 2 ** 30 / 1e9, 2),
                       "params_B_if_GB": r(14.3 / 2, 3), "params_B_if_GiB": r(14.3 * 2 ** 30 / 2e9, 3),
                       "bitvla_table2_OFT_fp16_GB": 15.4, "bitvla_table1_OFT_params_B": 7.7}
    res["ratios"] = {
        "OFT_14.3_over_2.7": r(14.3 / 2.7, 3),
        "OFT_backbone_only_(14.3-0.4)/(2.7-0.4)": r((14.3 - 0.4) / (2.7 - 0.4), 3),
        "pi05_6.7_over_2.7_(Table3)": r(6.7 / 2.7, 3),
        "pi05_6.7_over_2.4_(Table1_ActQuant_3.0)": r(6.7 / 2.4, 3),
        "peak_vram_15.3_over_3.8_(Table13)": r(15.3 / 3.8, 3),
    }
    # 메모리 열 = P × VLA bpw / 8 로 보면 P (OFT)
    imp = {key(k): r(v[7] * 8 / v[6], 2) for k, v in T1.items() if k[0] == "OFT"}
    res["OFT_implied_params_B_by_row"] = imp
    res["OFT_implied_params_range"] = [min(imp.values()), max(imp.values())]
    imp_pi = {key(k): r(v[7] * 8 / v[6], 2) for k, v in T1.items() if k[0] == "pi05"}
    res["pi05_implied_params_B_by_row"] = imp_pi
    # 표 1 VLA bpw에서 '양자화한 몫' f 역산: VLA = f·b + (1-f)·16
    fr = {}
    for k, v in T1.items():
        if k[1] == "fp16":
            continue
        b, vla = k[2], v[6]
        fr[key(k)] = r((16 - vla) / (16 - b), 3)
    res["quantized_fraction_from_VLA_bpw"] = fr
    # 표 13: 가중치 대 최대 VRAM
    t13 = {"fp16": (14.3, 15.3), "4.0": (4.2, 5.3), "3.5": (3.4, 4.5), "3.0": (3.2, 4.3), "2.5": (2.7, 3.8)}
    res["table13_overhead"] = {k: r(b - a, 2) for k, (a, b) in t13.items()}
    res["table13_vs_table1_ActQuant_mem"] = {"4.0": (4.2, T1[("OFT", "ActQuant", 4.0)][7]),
                                             "3.5": (3.4, T1[("OFT", "ActQuant", 3.5)][7]),
                                             "3.0": (3.2, T1[("OFT", "ActQuant", 3.0)][7]),
                                             "2.5": (2.7, T1[("OFT", "ActQuant", 2.5)][7])}

    # 부록 H·I 일관성: π0.5 언어 백본 2.35 bpw, K ≈ 4.5, V ≈ 4.2, FFN 2.3125(IQ2_XS) 이면 Q·O 평균은?
    L = gemma2b_layer()
    tot = sum(L.values())
    ffn = L["gate"] + L["up"] + L["down"]
    bits_kv_ffn = L["K"] * 4.5 + L["V"] * 4.2 + ffn * 2.3125
    qo = (2.35 * tot - bits_kv_ffn) / (L["Q"] + L["O"])
    res["appendixHI_pi05"] = {
        "layer_params_M": {k: r(v / 1e6, 3) for k, v in L.items()},
        "KV_share_pct": r(100 * (L["K"] + L["V"]) / tot, 3), "FFN_share_pct": r(100 * ffn / tot, 2),
        "LLM_blocks_params_B_18_layers": r(18 * tot / 1e9, 3),
        "implied_QO_avg_bpw_for_2.35": r(qo, 3),
        "all_at_IQ2_XS_floor_bpw": 2.3125,
        "if_floor_were_Q2_K_2.625_min_avg": r((L["K"] * 4.5 + L["V"] * 4.2 + (tot - L["K"] - L["V"]) * 2.625) / tot, 3),
    }
    # π0.5 비전 Q3_K(3.4375) + 언어 2.35 의 합산 bpw (SigLIP So400m 비전 약 0.40B 가정)
    p_llm = 18 * tot
    for pv in (0.40e9, 0.43e9):
        comb = (p_llm * 2.35 + pv * 3.4375) / (p_llm + pv)
        res.setdefault("appendixI_combined_bpw", {})[f"vision_{pv/1e9:.2f}B"] = r(comb, 3)
    # OFT: Llama-2 7B 블록 32층
    Ll = llama7b_layer()
    res["oft_llm_blocks_params_B"] = r(32 * sum(Ll.values()) / 1e9, 3)
    res["oft_224_tensors"] = 32 * 7
    return res


# ---------------------------------------------------------------- 표 2 지연
def table2():
    t = {"PyTorch": (233, 1319, 598.5), "F16": (260, 1269, 668), "Q8_0": (189, 1052, 529), "Q4_K_M": (153, 999, 465)}
    plat = ["A6000", "M4Pro", "AGXThor"]
    out = {}
    for b in ("F16", "Q8_0", "Q4_K_M"):
        out[b] = {p: r(t["PyTorch"][i] / t[b][i], 3) for i, p in enumerate(plat)}
    out["note"] = "표 2의 C/C++ 빌드는 F16, Q8_0, Q4_K_M 세 가지이고 ActQuant 4비트 미만 행은 없다"
    out["M4Pro_50_50_F16_cv"] = r(1822 / 3511, 3)
    return out


# ---------------------------------------------------------------- 표 3 (v1: 10회, v4: 20회)
def table3():
    v1 = {"fp16": [9, 7, 8, 7], "ActQuant3.0": [7, 7, 8, 8], "n": 10}
    v4 = {"fp16": [18, 14, 16, 14], "ActQuant3.0": [14, 14, 16, 16], "n": 20}
    res = {}
    for name, d in (("v1", v1), ("v4", v4)):
        n = d["n"]
        kf, ka = sum(d["fp16"]), sum(d["ActQuant3.0"])
        N = 4 * n
        res[name] = {"fp16": f"{kf}/{N}", "ActQuant": f"{ka}/{N}", "fp16_pct": r(100 * kf / N, 2),
                     "act_pct": r(100 * ka / N, 2), "wilson_fp16": wilson(kf, N), "wilson_act": wilson(ka, N),
                     "diff_newcombe95": newcombe(ka, N, kf, N), "p_fisher": r(fisher(ka, N, kf, N), 4),
                     "per_task_p": [r(fisher(a, n, f, n), 4) for a, f in zip(d["ActQuant3.0"], d["fp16"])]}
    res["v4_equals_2x_v1_every_cell"] = all(2 * a == b for a, b in zip(v1["fp16"] + v1["ActQuant3.0"],
                                                                       v4["fp16"] + v4["ActQuant3.0"]))
    # 차이 구간 폭을 ±5%p로 좁히려면 필요한 과제당 시행 수(p≈0.76, 두 군 같은 n)
    p = 0.76
    n_needed = (Z95 ** 2) * 2 * p * (1 - p) / (0.05 ** 2)
    res["n_total_per_arm_for_halfwidth_5pp"] = int(math.ceil(n_needed))
    return res


# ---------------------------------------------------------------- 표 4 양팔 (과제당 20회)
def table4():
    rows = {"fp16": [18, 7, 10], "AWQ3.0": [15, 5, 5], "ActQuant3.0": [17, 7, 8], "ActQuant2.5": [17, 6, 7]}
    tasks = ["place_screwdriver", "disassemble_screwdriver", "screw_handoff"]
    res = {"avg_pct": {k: r(100 * sum(v) / 60, 2) for k, v in rows.items()}}
    comps = []
    for a, b in (("ActQuant3.0", "AWQ3.0"), ("ActQuant2.5", "AWQ3.0"), ("ActQuant3.0", "fp16")):
        for i, t in enumerate(tasks):
            comps.append({"cmp": f"{a} vs {b} {t}", "k": f"{rows[a][i]}/20 vs {rows[b][i]}/20",
                          "p": fisher(rows[a][i], 20, rows[b][i], 20)})
        ka, kb = sum(rows[a]), sum(rows[b])
        comps.append({"cmp": f"{a} vs {b} pooled", "k": f"{ka}/60 vs {kb}/60", "p": fisher(ka, 60, kb, 60),
                      "newcombe95": newcombe(ka, 60, kb, 60)})
    for c, a in zip(comps, holm([c["p"] for c in comps])):
        c["p"] = r(c["p"], 4)
        c["p_holm"] = r(a, 4)
    res["tests"] = comps
    res["wilson"] = {k: [wilson(x, 20) for x in v] for k, v in rows.items()}
    return res


# ---------------------------------------------------------------- 표 5 절제 (시행 수가 표에 없어 스위트당 500회 가정)
def table5():
    t5 = [("fp16", 16.0, (97.6, 98.4, 96.8, 95.1), 96.9), ("RTN", 2.6, (0.0, 17.8, 0.0, 0.0), 4.5),
          ("+magnitude", 2.6, (69.4, 89.6, 19.0, 52.6), 57.7), ("+ActionOnlyFisher", 2.6, (87.6, 98.4, 77.2, 90.4), 88.4),
          ("+ActionMixedFisher", 2.6, (88.8, 98.0, 81.2, 91.4), 89.9), ("+HSIC", 2.7, (92.0, 98.4, 85.8, 92.2), 92.1)]
    res = {"rows": [], "steps": []}
    prev = None
    for name, b, s, avg in t5:
        c = [int(round(v * 5)) for v in s]
        res["rows"].append({"row": name, "bpw": b, "mean_of_4": r(sum(s) / 4, 3), "reported": avg, "k_of_2000": sum(c)})
        if prev is not None and name != "RTN":
            k1, k0 = sum(c), prev
            res["steps"].append({"step": name, "gain_pp": r(100 * (k1 - k0) / 2000, 2),
                                 "newcombe95": newcombe(k1, 2000, k0, 2000), "p": float(f"{fisher(k1, 2000, k0, 2000):.3g}")})
        prev = sum(c)
    res["note"] = "마지막 행만 2.7 bpw(나머지 2.6). HSIC 몫 +2.2%p에는 0.1 bpw 예산 차이가 섞여 있다"
    res["table1_OFT_2.5_vs_table5_full_2.7"] = (90.1, 92.1)
    return res


# ---------------------------------------------------------------- 부록 표
def appendix():
    res = {}
    t6 = {"paper": (96.6, 98.4, 74.0, 73.6, 85.7), "s43": (95.5, 96.5, 77.0, 75.0, 86.0),
          "s44": (93.0, 96.0, 78.0, 79.0, 86.5), "s45": (93.0, 96.5, 85.0, 81.0, 88.9)}
    avgs = np.array([v[4] for v in t6.values()])
    res["table6"] = {
        "mean": r(avgs.mean(), 3), "sd_sample": r(avgs.std(ddof=1), 3), "sd_pop": r(avgs.std(ddof=0), 3),
        "mean_of_4_each": {k: r(sum(v[:4]) / 4, 3) for k, v in t6.items()},
        "grid_200_per_suite": {k: all(abs(x * 2 - round(x * 2)) < 1e-9 for x in v[:4]) for k, v in t6.items()},
        "grid_500_per_suite": {k: all(abs(x * 5 - round(x * 5)) < 1e-9 for x in v[:4]) for k, v in t6.items()},
        "tensors_identical": {"pct": 95.2, "of": 126, "k": round(0.952 * 126), "check": r(100 * 120 / 126, 2)},
    }
    res["table7"] = {"diff": r(85.7 - 84.4, 2), "mean40": r((92.0 + 96.5 + 75.5 + 73.5) / 4, 3)}
    t8 = {0.0: (96.0, 96.0), 0.3: (95.3, 95.9), 0.4: (95.3, 95.9), 0.5: (95.4, 95.7), 0.7: (95.2, 96.2), 1.0: (95.1, 96.0)}
    sd = 100 * math.sqrt(0.954 * 0.046 / 2000)
    res["table8"] = {"binom_sd_pp_at_p0.954_n2000": r(sd, 3), "sd_of_difference_two_runs": r(sd * math.sqrt(2), 3),
                     "range_3.0": r(max(v[0] for v in t8.values()) - min(v[0] for v in t8.values()), 2),
                     "range_3.5": r(max(v[1] for v in t8.values()) - min(v[1] for v in t8.values()), 2),
                     "best_alpha_3.0": max(t8, key=lambda a: t8[a][0]),
                     "alpha0.5_vs_table1": {"3.0": (95.4, 95.0, r(95.4 - 95.0, 2)), "3.5": (95.7, 96.5, r(95.7 - 96.5, 2))},
                     "alpha0_vs_alpha1_3.0_p": r(fisher(1920, 2000, 1902, 2000), 4)}
    t10 = {"llama_heuristic": 0.01271, "per_linear_proxy": 0.01110, "hsic": 0.00879}
    res["table10"] = {"reduction_vs_heuristic_pct": r(100 * (1 - t10["hsic"] / t10["llama_heuristic"]), 2),
                      "reduction_vs_proxy_pct": r(100 * (1 - t10["hsic"] / t10["per_linear_proxy"]), 2)}
    h = (93.0, 95.5, 76.0, 68.0)
    s = (96.0, 98.0, 75.5, 74.5)
    ch, cs = [int(round(v * 2)) for v in h], [int(round(v * 2)) for v in s]
    ps = [fisher(a, 200, b, 200) for a, b in zip(cs, ch)]
    res["table11"] = {"avg_heuristic": r(sum(h) / 4, 3), "avg_hsic": r(sum(s) / 4, 3),
                      "per_suite_p": [r(p, 4) for p in ps], "per_suite_p_holm": [r(p, 4) for p in holm(ps)],
                      "pooled_p": r(fisher(sum(cs), 800, sum(ch), 800), 4),
                      "pooled_newcombe95": newcombe(sum(cs), 800, sum(ch), 800),
                      "hsic_86.0_vs_table1_85.7": True}
    t12 = {"fp16": (469, 511), "AWQ3": (374, 377), "AWQ2": (123, 95), "GPTQ3": (395, 412), "GPTQ2": (2, 5),
           "ActQuant3": (400, 425), "ActQuant2": (412, 419)}
    res["table12"] = {
        "avg_check": {k: r((a + b) / 20, 2) for k, (a, b) in t12.items()},
        "ActQuant3_vs_GPTQ3_pooled_p": r(fisher(825, 2000, 807, 2000), 4),
        "ActQuant3_vs_AWQ3_pooled_p": r(fisher(825, 2000, 751, 2000), 4),
        "ActQuant2_vs_ActQuant3_pooled_p": r(fisher(831, 2000, 825, 2000), 4),
        "ActQuant3_vs_fp16_pooled_p": float(f"{fisher(825, 2000, 980, 2000):.3g}"),
        "ActQuant3_vs_fp16_diff_pp": r(100 * (825 - 980) / 2000, 2),
        "paired_gain_randomized_vs_AWQ": r(42.5 - 37.7, 2),
        "note": "1,000회를 50과제 × 20회로 보고 성공 수를 비율 × 10으로 둠(가정)",
    }
    aq3 = (92.8, 97.4, 94.0, 95.6)
    q512 = (43.0, 58.0, 23.0, 36.4)
    res["table14"] = {"gap_3.0_by_suite": {s_: r(a - b, 2) for s_, a, b in zip(SUITES, aq3, q512)},
                      "claim_range": "35–70 points", "mean_512_3.0": r(sum(q512) / 4, 3),
                      "mean_512_4.0": r((96.6 + 97.4 + 98.0 + 96.0) / 4, 3),
                      "mean_512_3.5": r((87.2 + 97.4 + 92.4 + 92.6) / 4, 3),
                      "ratio_512_over_60": r(512 / 60, 3), "frames_over_128": r(84915 / 128, 1)}
    # 표 14 캡션: ActQuant 행과 QVLA 60 ep 행은 표 1에서 옮김 -> 칸별 대조 (K7)
    t14_act = {4.0: (96.0, 98.2, 97.2, 95.0), 3.5: (95.8, 98.4, 96.0, 95.8), 3.0: (92.8, 97.4, 94.0, 95.6),
               2.5: (86.4, 98.2, 84.8, 91.0)}
    t14_q60 = {4.0: (96.0, 98.7, 97.4, 95.2), 3.5: (82.9, 97.2, 91.4, 93.6), 3.0: (40.8, 56.8, 20.2, 31.8),
               2.5: (0.0, 0.2, 0.0, 0.0)}
    diffs = []
    for meth, tab in (("ActQuant", t14_act), ("QVLA", t14_q60)):
        for b, vals in tab.items():
            for s_, v14, v1 in zip(SUITES, vals, T1[("OFT", meth, b)][:4]):
                if abs(v14 - v1) > 1e-9:
                    diffs.append({"method": meth, "bpw": b, "suite": s_, "table14": v14, "table1": v1})
    res["table14"]["cells_differing_from_table1"] = diffs
    res["table15"] = {"ratios": {"early": r(0.086 / 0.076, 3), "mid": r(0.147 / 0.102, 3), "late": r(0.131 / 0.116, 3)},
                      "act_38_50_wilson": wilson(38, 50), "rtn_6_50_wilson": wilson(6, 50),
                      "p": float(f"{fisher(38, 50, 6, 50):.3g}"),
                      "table1_goal_2.5": {"OFT": 84.8, "pi05": 74.0}, "table5_RTN_goal_2.6": 0.0,
                      "note": "표 15의 모델 이름이 본문·캡션에 없다"}
    res["appendixL_512_of_1700_pct"] = r(100 * 512 / 1700, 2)
    return res


def main():
    out = {
        "paper": "arXiv:2605.24011 v4 (2026-11-05); v1–v3 표 1·2·5 값은 v4와 같음, 표 3은 v1 10회 → v4 20회",
        "assumptions": [
            "표 1: 스위트당 500회(부록 I·L의 2,000회 = 4 스위트 × 10 과제 × 50회). 성공 수 = 비율 × 5를 반올림",
            "표 5: 시행 수가 표에 없어 스위트당 500회로 가정",
            "표 6·7·11: 스위트당 200회(과제당 20회 × 10 과제, 부록 F·I)",
            "표 12: 설정당 1,000회(50 과제 × 20회), 성공 수 = 비율 × 10",
            "검정은 모두 독립 이항 가정(같은 초기 상태 쌍체 정보 없음)",
        ],
        "table1": table1(),
        "memory_bpw": memory(),
        "table2": table2(),
        "table3": table3(),
        "table4": table4(),
        "table5": table5(),
        "appendix": appendix(),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    t1 = out["table1"]
    print("grid_off:", t1["grid_off"])
    print("avg_mismatch:", t1["avg_mismatch"])
    print("delta_mismatch:", t1["delta_mismatch"])
    for c in t1["comparisons_pooled"]:
        print(c)
    print(t1["oft_3bpw_vs_fp16_by_suite"])
    print(json.dumps(out["memory_bpw"]["ratios"]), out["memory_bpw"]["OFT_implied_params_range"])
    print(out["memory_bpw"]["appendixHI_pi05"], out["memory_bpw"]["appendixI_combined_bpw"])
    print(out["table3"])
    print(out["table4"]["tests"])
    print(out["table5"]["steps"])
    print(json.dumps(out["appendix"], ensure_ascii=False)[:3000])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
