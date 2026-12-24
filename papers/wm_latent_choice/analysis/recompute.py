"""Reconstruction or Semantics? (arXiv:2605.06388 v1) 표·본문 수치 재계산과 검정.

V1  합의 성공률(Consensus SR)이 k/160 격자에 맞는지, ±가 이항 표준오차(n=160 또는 80)인지
V2  ID SR·OOD SR이 k/80 격자에 맞는지와 ±
V3  Borda 순위 합이 "두 평가자 순위의 합"으로 나올 수 있는 범위인지
V4  표 11(DiT-L 과제별 8회 성공 수) 재계산: 평가자별 성공률, 난이도 평균, 표 10 ID SR(10과제) 재현, 합의 ≤ 평가자별 최소
V5  과제 군집을 반영한 표준오차(표 11)와 표 10의 ±(독립 시행 가정) 비교
V6  표 12 재계산: OOD 풀링, 계열 차이, Wilson 구간
V7  "V-JEPA 2.1이 정책에서 가장 강하다"의 Fisher 정확 검정과 Holm (DiT-S, DiT-L)
V8  세 평가 축의 순위와 순위 상관 (DiT-S 9개·6개, DiT-L 8개·5개)
V9  크기별(S, B, L) 계열 우위 집계: 각 지표에서 의미 계열 최고가 재구성 계열 최고보다 나은지
V10 표 3 ↔ 표 8 ↔ 표 9 ↔ 표 15 ↔ 표 16 같은 칸 대조, 재구성 상한(ceiling) 역산
V11 표 2 ↔ 표 13 ↔ 표 14, 탐침 정확도 감소 재계산, 다수 클래스 기준선
V12 다중 시점(표 15) 변화량과 순위
V13 표 4 GFLOPs 합, 식 (8) 시간 이동 γ
V14 본문 서술(§4.1, §4.3, §4.4, 부록 D.6) 대조

실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 1초 안)
가정: 시행 수는 논문 부록 C.1의 "20 에피소드 × 8 시행"(합의 SR)과 "10 에피소드 × 8 시행"(ID·OOD)을 쓴다.
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
R = {}

REC_FAM = {"VAE", "VA-VAE", "Cosmos"}


def fam(name):
    return "rec" if name in REC_FAM else "sem"


# ---------------------------------------------------------------- 표 1·10 (정책·행동 지표)
# 열: cons, cons_sd, borda, iq, instr, pck, id, id_sd, oodd, oodd_sd, oodi, oodi_sd, cem1, cem1_sd, cem4, cem4_sd
COLS10 = ["cons", "cons_sd", "borda", "iq", "instr", "pck", "id", "id_sd", "oodd", "oodd_sd", "oodi", "oodi_sd",
          "cem1", "cem1_sd", "cem4", "cem4_sd"]
N = None
T10 = {
    "S": {
        "VAE": [.169, .030, 31, 3.26, 3.48, .719, .375, .054, .287, .051, .200, .045, .111, .009, .612, .023],
        "VA-VAE": [.175, .030, 28, 3.22, 3.42, .715, .350, .053, .250, .048, .200, .045, .097, .005, .543, .023],
        "Cosmos": [.244, .034, 20, 3.32, 3.51, .707, .425, .055, .362, .054, .275, .050, .112, .009, .661, .033],
        "V-JEPA 2.1": [.344, .038, 7, 3.43, 3.78, .735, .600, .055, .575, .055, .400, .055, .084, .008, .424, .014],
        "V-JEPA 2.1-96": [.362, .038, 9, 3.52, 3.84, .735, .600, .055, .537, .056, .250, .048, .089, .007, .548, .017],
        "Web-DINO": [.212, .032, 26, 3.34, 3.58, .735, .550, .056, .512, .056, .250, .048, .090, .007, .474, .026],
        "Web-DINO-16": [.256, .035, 13, 3.51, 3.85, .721, .500, .056, .500, .056, .300, .051, .104, .008, .555, .020],
        "Web-DINO-64": [.281, .036, 16, 3.34, 3.50, .734, .550, .056, .487, .056, .325, .052, N, N, N, N],
        "Web-DINO-96": [.300, .036, 13, 3.44, 3.77, .732, .600, .055, .512, .056, .275, .050, .090, .007, .531, .025],
        "Web-DINO-256": [.194, .031, 21, 3.31, 3.56, .735, .512, .056, .500, .056, .287, .051, N, N, N, N],
        "SigLIP 2": [.325, .037, 10, 3.43, 3.58, .730, .537, .056, .500, .056, .263, .049, .082, .006, .523, .030],
        "SigLIP 2-96": [.331, .037, 16, 3.42, 3.71, .731, .625, .054, .588, .055, .312, .052, .086, .005, .537, .026],
    },
    "B": {
        "VAE": [.256, .035, 11, 3.31, 3.62, .723, .463, .056, .438, .055, .225, .047, .113, .010, N, N],
        "V-JEPA 2.1": [.319, .037, 4, 3.51, 3.77, .739, .625, .054, .475, .056, .325, .052, .096, .008, N, N],
        "V-JEPA 2.1-96": [.325, .037, 6, 3.52, 3.69, .737, .575, .055, .525, .056, .200, .045, .097, .009, N, N],
        "Web-DINO": [.287, .036, 8, 3.44, 3.75, .736, .600, .055, .550, .056, .300, .051, .084, .006, N, N],
    },
    "L": {
        "VAE": [.350, .038, 11, 3.60, 3.95, .737, .688, .052, .675, .052, .350, .053, .120, .009, N, N],
        "Cosmos": [.406, .039, 9, 3.57, 4.01, .722, .637, .054, .500, .056, .438, .055, .132, .011, N, N],
        "V-JEPA 2.1": [.350, .038, 21, 3.52, 3.84, .740, .575, .055, .562, .055, .312, .052, .093, .008, N, N],
        "V-JEPA 2.1-96": [.388, .039, 8, 3.44, 3.80, .737, .688, .052, .550, .056, .287, .051, .106, .008, N, N],
        "Web-DINO": [.325, .037, 14, 3.39, 3.69, .737, .588, .055, .500, .056, .325, .052, .087, .007, N, N],
        "Web-DINO-96": [.344, .038, 14, 3.59, 3.90, .735, .550, .056, .588, .055, .225, .047, .091, .006, N, N],
        "SigLIP 2": [.356, .038, 8, 3.42, 3.75, .734, .625, .054, .588, .055, .300, .051, .088, .007, N, N],
        "SigLIP 2-96": [.381, .038, 11, 3.43, 3.75, .733, .575, .055, .613, .054, .388, .054, .092, .007, N, N],
    },
}
# 표 1은 표 10 DiT-S와 같은 값이고 Borda만 다르다(9개 모델).
T1_BORDA = {"VAE": 25, "VA-VAE": 23, "Cosmos": 16, "V-JEPA 2.1": 6, "V-JEPA 2.1-96": 8, "Web-DINO": 21,
            "Web-DINO-96": 11, "SigLIP 2": 9, "SigLIP 2-96": 15}
T1_MODELS = list(T1_BORDA)


def g(size, model, col):
    return T10[size][model][COLS10.index(col)]


# ---------------------------------------------------------------- 표 3 (시각 지표, DiT-S·L)
COLS3 = ["ssim", "lpips", "fid", "imgq", "aesq", "jepa", "subj", "depth", "dyn", "flow", "fvd", "tlpips"]
T3 = {
    "S": {
        "VAE": [.688, .218, 17.428, .592, .467, .871, .810, .390, .767, 1.186, 6.829, .0264],
        "VA-VAE": [.633, .226, 15.488, .585, .464, .783, .817, .455, .765, 1.204, 8.531, .0253],
        "Cosmos": [.608, .245, 16.947, .558, .463, .517, .793, .638, .813, 1.511, 8.195, .0223],
        "V-JEPA 2.1": [.725, .176, 6.771, .578, .473, .929, .841, .404, .832, 1.587, 5.459, .0197],
        "V-JEPA 2.1-96": [.729, .179, 6.302, .579, .474, .928, .841, .363, .843, 1.653, 5.224, .0212],
        "Web-DINO": [.722, .199, 7.626, .576, .472, .938, .849, .350, .794, 1.408, 6.656, .0234],
        "Web-DINO-96": [.728, .181, 5.998, .574, .473, .944, .841, .375, .835, 1.634, 5.510, .0195],
        "SigLIP 2": [.713, .205, 7.858, .566, .471, .931, .839, .394, .827, 1.602, 6.902, .0228],
        "SigLIP 2-96": [.738, .179, 6.881, .573, .472, .938, .843, .372, .827, 1.547, 6.005, .0223],
    },
    "L": {
        "VAE": [.729, .168, 5.351, .598, .475, .980, .827, .281, .844, 1.635, 3.495, .0202],
        "Cosmos": [.657, .186, 9.234, .578, .469, .760, .817, .465, .843, 1.650, 6.536, .0199],
        "V-JEPA 2.1": [.741, .172, 6.944, .578, .474, .926, .844, .330, .832, 1.573, 5.371, .0195],
        "V-JEPA 2.1-96": [.743, .165, 6.186, .581, .474, .929, .842, .346, .831, 1.558, 5.223, .0201],
        "Web-DINO": [.729, .192, 6.918, .573, .472, .945, .847, .343, .823, 1.557, 6.014, .0219],
        "Web-DINO-96": [.741, .189, 14.259, .578, .466, .709, .852, .352, .833, 1.568, 13.107, .0189],
        "SigLIP 2": [.730, .188, 7.574, .569, .472, .937, .845, .344, .822, 1.562, 6.688, .0207],
        "SigLIP 2-96": [.743, .171, 6.740, .573, .472, .937, .844, .326, .830, 1.580, 5.780, .0193],
    },
}
LOWER_BETTER = {"lpips", "fid", "depth", "fvd", "tlpips", "cem1", "cem4", "borda", "photo"}

# ---------------------------------------------------------------- 표 8 (WM 값, 괄호 안 상한과의 차)
# 열: psnr, psnr_gap, ssim, ssim_gap, lpips, lpips_gap, pck, tlpips, tlpips_gap, fid, fid_gap, fvd, fvd_gap
COLS8 = ["psnr", "psnr_gap", "ssim", "ssim_gap", "lpips", "lpips_gap", "pck", "tlpips", "tlpips_gap", "fid", "fid_gap",
         "fvd", "fvd_gap"]
T8 = {
    "S": {
        "VAE": [17.43, 16.65, .688, .251, .218, .207, .565, .0264, .0252, 17.43, 16.63, 6.8, 6.5],
        "VA-VAE": [16.98, 13.24, .633, .256, .226, .201, .559, .0253, .0228, 15.49, 13.24, 8.5, 7.0],
        "Cosmos": [16.97, 10.06, .608, .210, .245, .197, .544, .0223, .0184, 16.95, 11.37, 8.2, 4.5],
        "V-JEPA 2.1": [18.10, 11.09, .725, .190, .176, .141, .580, .0197, .0161, 6.77, 2.75, 5.5, 2.3],
        "V-JEPA 2.1-96": [18.20, 10.99, .729, .186, .179, .143, .575, .0212, .0176, 6.30, 2.27, 5.2, 2.1],
        "Web-DINO": [17.42, 10.87, .722, .188, .199, .160, .575, .0234, .0190, 7.63, 3.37, 6.7, 3.1],
        "Web-DINO-16": [17.82, 8.54, .711, .171, .196, .139, .563, .0200, .0144, 8.37, 2.55, 7.6, 2.4],
        "Web-DINO-64": [18.26, 9.54, .738, .168, .196, .124, .575, .0185, .0118, 14.18, 1.39, 10.9, 1.5],
        "Web-DINO-96": [17.99, 10.26, .728, .180, .181, .142, .572, .0195, .0151, 6.00, 2.16, 5.5, 2.2],
        "Web-DINO-256": [17.63, 10.74, .725, .187, .214, .148, .574, .0231, .0170, 14.25, 2.16, 10.4, 2.1],
        "SigLIP 2": [17.48, 9.29, .713, .181, .205, .156, .555, .0228, .0173, 7.86, 2.89, 6.9, 2.4],
        "SigLIP 2-96": [18.06, 8.69, .738, .152, .179, .131, .578, .0223, .0168, 6.88, 2.40, 6.0, 1.8],
    },
    "B": {
        "VAE": [17.47, 16.60, .682, .257, .206, .196, .565, .0236, .0226, 10.64, 9.84, 5.1, 4.7],
        "V-JEPA 2.1": [18.43, 10.81, .740, .178, .171, .135, .584, .0205, .0169, 7.31, 2.81, 5.9, 2.5],
        "V-JEPA 2.1-96": [18.06, 11.07, .726, .186, .185, .150, .573, .0206, .0171, 5.99, 2.40, 5.0, 2.1],
        "Web-DINO": [17.76, 10.40, .716, .185, .190, .151, .571, .0233, .0189, 5.96, 2.81, 5.5, 2.7],
    },
    "L": {
        "VAE": [18.44, 15.63, .729, .210, .168, .157, .575, .0202, .0191, 5.35, 4.56, 3.5, 3.1],
        "Cosmos": [18.01, 9.02, .657, .162, .186, .138, .563, .0199, .0159, 9.23, 3.65, 6.5, 2.9],
        "V-JEPA 2.1": [18.53, 10.70, .741, .177, .172, .136, .583, .0195, .0159, 6.94, 2.44, 5.4, 1.9],
        "V-JEPA 2.1-96": [18.65, 10.54, .743, .171, .165, .130, .584, .0201, .0166, 6.19, 2.16, 5.2, 2.1],
        "Web-DINO": [17.72, 10.56, .729, .181, .192, .153, .581, .0219, .0176, 6.92, 2.65, 6.0, 2.5],
        "Web-DINO-96": [18.62, 9.62, .741, .154, .189, .117, .577, .0189, .0123, 14.26, 1.33, 13.1, 1.3],
        "SigLIP 2": [17.94, 8.83, .730, .163, .188, .140, .581, .0207, .0153, 7.57, 2.60, 6.7, 2.2],
        "SigLIP 2-96": [18.30, 8.45, .743, .147, .171, .123, .580, .0193, .0138, 6.74, 2.24, 5.8, 1.6],
    },
}

# ---------------------------------------------------------------- 표 9 (WorldArena 지표)
COLS9 = ["imgq", "aesq", "subj", "bg", "photo", "dyn", "flow", "depth", "jepa"]
T9 = {
    "S": {
        "VAE": [.592, .467, .810, .950, 96.26, .767, 1.186, .390, .871],
        "VA-VAE": [.585, .464, .817, .949, 94.93, .765, 1.204, .455, .783],
        "Cosmos": [.558, .463, .793, .946, 73.29, .813, 1.511, .638, .517],
        "V-JEPA 2.1": [.578, .473, .841, .955, 80.49, .832, 1.587, .404, .929],
        "V-JEPA 2.1-96": [.579, .474, .841, .955, 76.30, .843, 1.653, .363, .928],
        "Web-DINO": [.576, .472, .849, .957, 94.03, .794, 1.408, .350, .938],
        "Web-DINO-16": [.546, .469, .838, .952, 76.85, .824, 1.532, .399, .905],
        "Web-DINO-64": [.575, .466, .854, .960, 84.95, .823, 1.532, .358, .774],
        "Web-DINO-96": [.574, .473, .841, .955, 76.82, .835, 1.634, .375, .944],
        "Web-DINO-256": [.581, .467, .861, .961, 103.86, .782, 1.325, .357, .785],
        "SigLIP 2": [.566, .471, .839, .953, 74.93, .827, 1.602, .394, .931],
        "SigLIP 2-96": [.573, .472, .843, .955, 77.30, .827, 1.547, .372, .938],
    },
    "L": {
        "VAE": [.598, .475, .827, .952, 75.16, .844, 1.635, .281, .980],
        "Cosmos": [.578, .469, .817, .952, 71.22, .843, 1.650, .465, .760],
        "V-JEPA 2.1": [.578, .474, .844, .956, 80.05, .832, 1.573, .330, .926],
        "V-JEPA 2.1-96": [.581, .474, .842, .956, 81.48, .831, 1.558, .346, .929],
        "Web-DINO": [.573, .472, .847, .957, 84.57, .823, 1.557, .343, .945],
        "Web-DINO-96": [.578, .466, .852, .959, 79.79, .833, 1.568, .352, .709],
        "SigLIP 2": [.569, .472, .845, .956, 79.16, .822, 1.562, .344, .937],
        "SigLIP 2-96": [.573, .472, .844, .956, 76.98, .830, 1.580, .326, .937],
    },
}

# ---------------------------------------------------------------- 표 2·13·14 (잠재 품질)
# IDM: real k1, wm k1, real k4, wm k4
T13 = {
    "S": {"VAE": [.507, .476, .478, .464], "VA-VAE": [.549, .545, .744, .719], "Cosmos": [.626, .581, .673, .651],
          "V-JEPA 2.1": [.829, .781, .865, .840], "Web-DINO": [.820, .729, .845, .794], "SigLIP 2": [.772, .697, .793, .757]},
    "B": {"VAE": [.507, .495, .478, .470], "V-JEPA 2.1": [.829, .779, .865, .834], "Web-DINO": [.820, .778, .845, .824]},
    "L": {"VAE": [.507, .510, .478, .483], "Cosmos": [.626, .617, .673, .671], "V-JEPA 2.1": [.829, .797, .865, .848],
          "Web-DINO": [.820, .705, .845, .785], "SigLIP 2": [.772, .705, .793, .762]},
}
T2_IDM = {"VAE": [.507, .478, .476, .464], "VA-VAE": [.549, .744, .545, .719], "Cosmos": [.626, .673, .581, .651],
          "V-JEPA 2.1": [.829, .865, .781, .840], "Web-DINO": [.820, .845, .729, .794], "SigLIP 2": [.772, .793, .697, .757]}
T2_CLS = {"VAE": [.835, .716], "VA-VAE": [.868, .744], "Cosmos": [.851, .723], "V-JEPA 2.1": [.905, .789],
          "Web-DINO": [.906, .788], "SigLIP 2": [.903, .823]}
# 표 14: enc acc, enc auc, (S acc, S drop), (B acc, B drop), (L acc, L drop)
T14 = {"VAE": [.835, .917, (.716, .119), (.716, .119), (.685, .150)],
       "VA-VAE": [.868, .938, (.744, .124), None, None],
       "Cosmos": [.851, .925, (.723, .128), None, (.732, .119)],
       "V-JEPA 2.1": [.905, .963, (.789, .116), (.791, .114), (.796, .109)],
       "Web-DINO": [.906, .963, (.788, .118), (.789, .117), (.797, .109)],
       "SigLIP 2": [.903, .961, (.823, .080), None, (.827, .076)]}

# ---------------------------------------------------------------- 표 11 (DiT-L, 과제별 8회 중 성공 수)
T11_MODELS = ["VAE", "Cosmos", "V-JEPA 2.1-96", "Web-DINO-96", "SigLIP 2-96"]
T11 = [  # (과제, 난이도, Qwen 3.6 다섯 칸, InternVL 3.5 다섯 칸)
    ("close oven", 1, [6, 6, 7, 8, 6], [8, 8, 8, 8, 8]),
    ("open the drawer", 1, [8, 8, 8, 8, 8], [8, 8, 8, 8, 8]),
    ("pick up sponge and wipe plate", 1, [8, 7, 8, 8, 8], [8, 8, 7, 5, 8]),
    ("sweep into pile", 1, [7, 7, 7, 8, 6], [8, 8, 7, 4, 5]),
    ("Move the can behind the blue fork", 2, [2, 3, 2, 6, 7], [7, 4, 7, 7, 6]),
    ("Move the red spoon to the left of the pot", 2, [7, 6, 5, 6, 7], [6, 8, 7, 8, 8]),
    ("close brown1fbox flap", 2, [1, 2, 2, 0, 2], [7, 4, 8, 2, 6]),
    ("moved the blue scrubber onto the lower right burner", 2, [4, 5, 5, 6, 3], [2, 3, 4, 4, 2]),
    ("pick up the green object above the drawer and place it on the table", 2, [0, 0, 1, 2, 1], [1, 1, 1, 3, 1]),
    ("place the silver pot in the middle of the table", 2, [1, 4, 4, 3, 0], [2, 1, 2, 0, 0]),
    ("put banana in pot or pan", 2, [5, 6, 5, 3, 5], [4, 4, 1, 0, 0]),
    ("pick up blue towel from the grey thing and placed it to the right of the white basket", 3, [4, 5, 5, 5, 8], [6, 5, 7, 6, 6]),
    ("pour almonds in pot", 3, [4, 2, 1, 1, 8], [0, 1, 0, 0, 2]),
    ("put cucumber in cup", 3, [4, 3, 4, 7, 3], [1, 1, 3, 3, 3]),
    ("put the covering lid on top of the silver pot", 3, [3, 4, 1, 3, 3], [1, 0, 0, 2, 1]),
    ("turn lever vertical to front", 3, [4, 1, 2, 1, 1], [0, 0, 0, 0, 0]),
    ("fold the cloth from the bottom to the top", 4, [7, 8, 7, 8, 7], [5, 6, 5, 0, 2]),
    ("move the red rectangle from one tower to another", 4, [0, 0, 0, 0, 0], [1, 0, 0, 2, 1]),
    ("put the rectangular block on top of the yellow and blue cubes", 4, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
    ("unfold the cloth from bottom right to top left", 4, [6, 8, 7, 6, 5], [8, 8, 7, 6, 5]),
]
T11_LEVEL_MEANS = {  # 논문 표 11 "mean" 행 (Qwen 다섯, InternVL 다섯)
    1: ([7.2, 7.0, 7.5, 8.0, 7.0], [8.0, 8.0, 7.5, 6.2, 7.2]),
    2: ([2.9, 3.7, 3.4, 3.7, 3.6], [4.1, 3.6, 4.3, 3.4, 3.3]),
    3: ([3.8, 3.0, 2.6, 3.4, 4.6], [1.6, 1.4, 2.0, 2.2, 2.4]),
    4: ([3.2, 4.0, 3.5, 3.5, 3.0], [3.5, 3.5, 3.0, 2.0, 2.0]),
}
# 표 7의 OOD 지시문 원 과제 10개 (= ID·OOD 부분집합)
OOD10 = ["close oven", "open the drawer", "fold the cloth from the bottom to the top", "sweep into pile",
         "pick up sponge and wipe plate", "Move the can behind the blue fork",
         "pick up blue towel from the grey thing and placed it to the right of the white basket",
         "put the covering lid on top of the silver pot", "moved the blue scrubber onto the lower right burner",
         "place the silver pot in the middle of the table"]

# ---------------------------------------------------------------- 표 12
T12 = {"VAE": (.169, (.113, .231), .303, (.244, .366), .111, (.096, .129)),
       "VA-VAE": (.175, (.119, .237), .225, (.163, .294), .097, (.095, .120)),
       "Cosmos": (.244, (.181, .312), .319, (.250, .388), .112, (.096, .130)),
       "V-JEPA 2.1": (.344, (.269, .419), .487, (.412, .569), .084, (.070, .100)),
       "Web-DINO": (.212, (.150, .275), .388, (.319, .456), .090, (.078, .103)),
       "SigLIP 2": (.325, (.256, .400), .381, (.306, .456), .082, (.071, .094))}
T12_FAMILY = {"vla": (.098, (.025, .177), .0129), "ood": (.136, (.088, .184), 5e-5), "cem": (-.0266, (-.0412, -.0122), .00015)}

# ---------------------------------------------------------------- 표 15 (다중 시점), 표 16 (어댑터 차원)
T15 = {"VAE": [(17.43, 16.65, .218, .207, 17.43, 6.8, .111), (16.67, 18.90, .234, .226, 22.03, 12.9, .047)],
       "Cosmos": [(16.97, 10.06, .245, .197, 16.95, 8.2, .112), (16.07, 12.02, .266, .223, 27.65, 13.8, .050)],
       "V-JEPA 2.1": [(18.10, 11.09, .176, .141, 6.77, 5.5, .084), (17.50, 11.10, .186, .145, 9.18, 6.2, .056)],
       "Web-DINO": [(17.42, 10.87, .199, .160, 7.63, 6.7, .090), (17.43, 9.77, .191, .141, 10.12, 7.3, .052)]}
T16 = {"d16": {"vla": .256, "ssim": .711, "lpips": .196, "fid": 8.37, "fvd": 7.65},
       "d96": {"vla": .269, "ssim": .728, "lpips": .181, "fid": 6.00, "fvd": 5.51},
       "D1024": {"vla": .181, "ssim": .722, "lpips": .199, "fid": 7.63, "fvd": 6.66}}
T16_MAP = {"d16": "Web-DINO-16", "d96": "Web-DINO-96", "D1024": "Web-DINO"}

# ---------------------------------------------------------------- 표 4 (GFLOPs/frame)
T4 = {"SD-VAE": (16, 270.8, None, 316.5, 620.2, 1207.5), "Cosmos-CI16x16": (16, 47.6, None, 316.5, 101.7, 465.9),
      "VA-VAE": (32, 137.9, None, 316.5, 252.2, 706.6), "V-JEPA 2.1-96": (96, 154.7, 10.6, 316.5, 428.3, 910.1),
      "V-JEPA 2.1": (1024, 154.7, None, 318.7, 428.3, 901.7), "Web-DINO-96": (96, 155.8, 10.6, 316.5, 428.3, 911.2),
      "Web-DINO": (1024, 155.8, None, 318.7, 428.3, 902.8), "SigLIP 2-96": (96, 211.9, 12.8, 316.5, 428.3, 969.5),
      "SigLIP 2": (1152, 211.9, None, 318.8, 428.3, 959.0)}


# ================================================================ 함수
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def grid_fit(v, n, tol=0.0006):
    k = round(v * n)
    return k, abs(k / n - v) <= tol


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def ranks(values, lower_better):
    """1이 최고. 동률은 평균 순위."""
    v = np.array(values, dtype=float)
    return stats.rankdata(v if lower_better else -v, method="average")


# ---------------------------------------------------------------- V1 합의 SR 격자와 ±
def v1():
    rows, fit160, fit80, sd160, sd80 = [], 0, 0, 0, 0
    for size, tab in T10.items():
        for m in tab:
            v, sd = g(size, m, "cons"), g(size, m, "cons_sd")
            k160, ok160 = grid_fit(v, 160)
            k80, ok80 = grid_fit(v, 80)
            p = k160 / 160
            se160, se80 = math.sqrt(p * (1 - p) / 160), math.sqrt(v * (1 - v) / 80)
            fit160 += ok160
            fit80 += ok80
            sd160 += abs(round(se160, 3) - sd) <= 0.0011
            sd80 += abs(round(se80, 3) - sd) <= 0.0011
            rows.append(dict(size=size, model=m, cons=v, k160=k160, fit160=ok160, fit80=ok80, sd=sd,
                             se_binom160=round(se160, 4), se_binom80=round(se80, 4)))
    n = len(rows)
    R["V1_consensus_grid"] = dict(
        n_values=n, fit_k_over_160=fit160, fit_k_over_80=fit80, sd_matches_binomSE_n160=sd160,
        sd_matches_binomSE_n80=sd80,
        chance_fit_160_per_value=round(0.0012 / (1 / 160), 3), chance_fit_80_per_value=round(0.0012 / (1 / 80), 3),
        note="부록 C.1은 '20 에피소드 × 8 시행 (N = 80)'이라 적었지만 20×8=160. 값은 k/160에, ±는 n=160 이항 표준오차에 맞음",
        rows=rows)


# ---------------------------------------------------------------- V2 ID·OOD 격자
def v2():
    rows, cnt, fit, sdok = [], 0, 0, 0
    for size, tab in T10.items():
        for m in tab:
            for col, sdc in (("id", "id_sd"), ("oodd", "oodd_sd"), ("oodi", "oodi_sd")):
                v, sd = g(size, m, col), g(size, m, sdc)
                k, ok = grid_fit(v, 80)
                p = k / 80
                se = math.sqrt(p * (1 - p) / 80)
                cnt += 1
                fit += ok
                sdok += abs(round(se, 3) - sd) <= 0.0011
                k160, ok160 = grid_fit(v, 160)
                rows.append(dict(size=size, model=m, col=col, v=v, k80=k, fit80=ok, odd_k160=(k160 % 2 == 1) and ok160,
                                 sd=sd, se80=round(se, 4)))
    odd160 = sum(r["odd_k160"] for r in rows)
    R["V2_id_ood_grid"] = dict(n_values=cnt, fit_k_over_80=fit, sd_matches_binomSE_n80=sdok,
                               values_needing_odd_k_over_160=odd160,
                               note="모두 k/80. 두 평가자 평균(부록 C.1 D)이라면 k/160의 홀수 k가 나올 수 있는데 0개. "
                                    "표 1·10 캡션의 'InternVL 3.5 only'와 맞음", rows=rows)


# ---------------------------------------------------------------- V3 Borda 범위
def v3():
    out = {}
    groups = {"표 1 (DiT-S 9개)": list(T1_BORDA.values())}
    for size in T10:
        groups[f"표 10 DiT-{size} ({len(T10[size])}개)"] = [g(size, m, "borda") for m in T10[size]]
    for name, b in groups.items():
        m = len(b)
        out[name] = dict(models=m, max_observed=max(b), min_observed=min(b), sum_observed=sum(b),
                         max_possible_two_raters=2 * m, sum_two_raters_no_ties=m * (m + 1),
                         sum_three_raters_no_ties=3 * m * (m + 1) // 2,
                         exceeds_two_rater_max=max(b) > 2 * m)
    # 표 1과 표 10 DiT-S의 같은 모델 Borda
    out["표1_vs_표10_DiT-S"] = {m: [T1_BORDA[m], g("S", m, "borda")] for m in T1_BORDA}
    R["V3_borda"] = out


# ---------------------------------------------------------------- V4 표 11
def v4():
    q = np.array([r[2] for r in T11])
    it = np.array([r[3] for r in T11])
    lv = np.array([r[1] for r in T11])
    names = [r[0] for r in T11]
    res = {"per_rater_SR": {}, "level_means": {}, "id10": {}, "consensus_le_min": {}}
    for j, m in enumerate(T11_MODELS):
        sq, si = q[:, j].sum(), it[:, j].sum()
        cons = g("L", m, "cons")
        res["per_rater_SR"][m] = dict(qwen=f"{sq}/160={sq / 160:.3f}", internvl=f"{si}/160={si / 160:.3f}",
                                      consensus_table10=cons, consensus_le_min=bool(cons <= min(sq, si) / 160 + 1e-9))
        ids = [names.index(t) for t in OOD10]
        k = int(it[ids, j].sum())
        res["id10"][m] = dict(internvl_10tasks=f"{k}/80={k / 80:.4f}", table10_id=g("L", m, "id"),
                              match=abs(k / 80 - g("L", m, "id")) <= 0.0006)
    mism = []
    for L in (1, 2, 3, 4):
        sel = lv == L
        for rater, arr, ref in (("Qwen", q, T11_LEVEL_MEANS[L][0]), ("InternVL", it, T11_LEVEL_MEANS[L][1])):
            mean = arr[sel].mean(axis=0)
            for j, m in enumerate(T11_MODELS):
                exact = mean[j]
                ok = abs(exact - ref[j]) <= 0.051
                res["level_means"][f"L{L}-{rater}-{m}"] = dict(recomputed=round(float(exact), 4), paper=ref[j], ok=bool(ok))
                if not ok:
                    mism.append(f"L{L}-{rater}-{m}")
    res["level_mean_mismatches"] = mism
    lvl_counts = {f"L{L}": int(sum(1 for t in OOD10 if lv[names.index(t)] == L)) for L in (1, 2, 3, 4)}
    res["ood10_level_counts"] = lvl_counts
    res["ood10_note"] = "부록 C.5는 10과제를 '난이도에서 고르게' 뽑았다고 적었지만 표 7의 10과제는 L1 4, L2 3, L3 2, L4 1"
    # 평가자 차이: 과제별 Qwen-InternVL 차
    d = (q - it).astype(float)
    res["rater_gap_by_level"] = {f"L{L}": round(float(d[lv == L].mean()), 3) for L in (1, 2, 3, 4)}
    sq, si = q.sum(axis=0) / 160, it.sum(axis=0) / 160
    res["rater_model_order"] = dict(qwen=[T11_MODELS[i] for i in np.argsort(-sq, kind="stable")],
                                    internvl=[T11_MODELS[i] for i in np.argsort(-si, kind="stable")],
                                    spearman=round(float(stats.spearmanr(sq, si)[0]), 3))
    res["rater_cell_corr"] = round(float(np.corrcoef(q.ravel(), it.ravel())[0, 1]), 3)
    res["rater_abs_gap_mean"] = round(float(np.abs(d).mean()), 3)
    R["V4_table11"] = res
    return q, it, lv, names


# ---------------------------------------------------------------- V5 과제 군집 표준오차
def v5(q, it, names):
    out = {}
    ids = [names.index(t) for t in OOD10]
    for j, m in enumerate(T11_MODELS):
        for rater, arr in (("qwen", q), ("internvl", it)):
            p_i = arr[:, j] / 8.0
            p = p_i.mean()
            se_iid = math.sqrt(p * (1 - p) / 160)
            se_cl = p_i.std(ddof=1) / math.sqrt(20)
            # 일원 분산분석 ICC (과제 = 군집, 시행 8)
            msb = 8 * p_i.var(ddof=1)
            msw = (8 * (p_i * (1 - p_i)).sum() / (20 * 7)) * 8 / 8 if True else 0
            msw = sum(8 * pi * (1 - pi) for pi in p_i) / (20 * 7)
            icc = (msb - msw) / (msb + 7 * msw) if (msb + 7 * msw) > 0 else 0.0
            out[f"{m}|{rater}"] = dict(sr=round(p, 4), se_iid_n160=round(se_iid, 4), se_cluster_20tasks=round(se_cl, 4),
                                       ratio=round(se_cl / se_iid, 2), icc=round(icc, 3),
                                       design_effect=round(1 + 7 * icc, 2), n_eff=round(160 / (1 + 7 * icc), 1))
        p_i = it[ids, j] / 8.0
        p = p_i.mean()
        out[f"{m}|internvl_id10"] = dict(sr=round(p, 4), se_iid_n80=round(math.sqrt(p * (1 - p) / 80), 4),
                                         se_cluster_10tasks=round(p_i.std(ddof=1) / math.sqrt(10), 4),
                                         table10_sd=g("L", m, "id_sd"))
    ratios = [v["ratio"] for k, v in out.items() if "ratio" in v]
    R["V5_cluster_se"] = dict(rows=out, ratio_range=[min(ratios), max(ratios)], ratio_median=float(np.median(ratios)),
                              note="표 11 과제별 성공 수(DiT-L 다섯 모델, 평가자별)로 과제 군집 표준오차를 냈다. "
                                   "표 10의 ±는 시행 독립을 가정한 이항 값과 같다")


# ---------------------------------------------------------------- V6 표 12
def v6():
    out = {"ood_pooled_check": {}, "wilson_vs_bootstrap": {}}
    for m, (vla, vci, ood, oci, cem, cci) in T12.items():
        mean2 = (g("S", m, "oodd") + g("S", m, "oodi")) / 2
        out["ood_pooled_check"][m] = dict(table12=ood, mean_of_table1=round(mean2, 4), diff=round(ood - mean2, 4))
        k = round(vla * 160)
        out["wilson_vs_bootstrap"][m] = dict(vla=vla, bootstrap_ci=list(vci), wilson_n160=wilson(k, 160))
    sem = [m for m in T12 if fam(m) == "sem"]
    rec = [m for m in T12 if fam(m) == "rec"]
    fm = lambda idx, ms: float(np.mean([T12[m][idx] for m in ms]))  # noqa: E731
    fam_res = dict(vla_diff=round(fm(0, sem) - fm(0, rec), 4), ood_diff=round(fm(2, sem) - fm(2, rec), 4),
                   cem_diff=round(fm(4, sem) - fm(4, rec), 4), paper=T12_FAMILY)
    sem_all = [m for m in T10["S"] if fam(m) == "sem" and g("S", m, "cem1") is not None and m in T1_MODELS]
    fam_res["cem_diff_incl_adapters"] = round(float(np.mean([g("S", m, "cem1") for m in sem_all])) - fm(4, rec), 4)
    fam_res["cem_note"] = "표 12 행의 계열 평균 차는 -0.0213(어댑터 포함 -0.0198)인데 표 12와 본문은 -0.0266"
    out["family"] = fam_res
    # OOD 풀링값을 표 1의 두 값 평균으로 바꿨을 때의 계열 차
    ood_fixed = {m: (g("S", m, "oodd") + g("S", m, "oodi")) / 2 for m in T12}
    out["family"]["ood_diff_if_mean_of_table1"] = round(float(np.mean([ood_fixed[m] for m in sem]) -
                                                              np.mean([ood_fixed[m] for m in rec])), 4)
    # 부호 뒤집기 검정의 최소 p (20 과제)
    out["signflip_min_p_20tasks"] = 2.0 ** -20
    R["V6_table12"] = out


# ---------------------------------------------------------------- V7 Fisher, Holm
def v7():
    out = {}
    for size, ref in (("S", "V-JEPA 2.1"), ("S", "V-JEPA 2.1-96"), ("L", "Cosmos"), ("L", "V-JEPA 2.1")):
        kr = round(g(size, ref, "cons") * 160)
        rows, ps = [], []
        for m in T10[size]:
            if m == ref:
                continue
            km = round(g(size, m, "cons") * 160)
            p = stats.fisher_exact([[kr, 160 - kr], [km, 160 - km]])[1]
            rows.append(dict(model=m, k=km, diff=round((kr - km) / 160, 4), p_fisher=round(p, 5)))
            ps.append(p)
        for r, a in zip(rows, holm(ps)):
            r["p_holm"] = round(a, 5)
        out[f"DiT-{size} {ref} ({kr}/160, Wilson {wilson(kr, 160)})"] = rows
    # 과제 군집 설계효과(표 11 중앙값)로 n_eff를 줄였을 때 V-JEPA 2.1 대 Cosmos (DiT-S)
    de = R["V5_cluster_se"]["rows"]
    deffs = [v["design_effect"] for k, v in de.items() if "design_effect" in v]
    deff = float(np.median(deffs))
    kr, kc = round(.344 * 160), round(.244 * 160)
    neff = 160 / deff
    pr, pc = kr / 160, kc / 160
    se = math.sqrt(pr * (1 - pr) / neff + pc * (1 - pc) / neff)
    z = (pr - pc) / se
    out["design_effect_adjusted"] = dict(design_effect_median_from_table11=round(deff, 2), n_eff=round(neff, 1),
                                         vjepa_vs_cosmos_DiT_S_z=round(z, 3),
                                         p_two_sided=round(2 * (1 - stats.norm.cdf(abs(z))), 4),
                                         note="DiT-L 표 11에서 얻은 설계효과를 DiT-S에 옮겨 쓴 근사(가정)")
    R["V7_fisher"] = out


# ---------------------------------------------------------------- V8 축별 순위와 순위 상관
AX_VIS = [("ssim", False), ("lpips", True), ("fid", True), ("fvd", True), ("psnr", False)]
AX_POL = [("cons", False), ("id", False), ("oodd", False), ("oodi", False), ("cem1", True), ("cem4", True)]
AX_LAT = [("idm_wm1", False), ("idm_wm4", False), ("cls_wm", False)]


def metric(size, m, col):
    if col == "psnr":
        return T8[size][m][0]
    if col in COLS3:
        if size in T3 and m in T3[size]:
            return T3[size][m][COLS3.index(col)]
        if col in COLS8 and m in T8.get(size, {}):  # 표 3에 없는 행(DiT-B, 어댑터 차원 변형)은 표 8 값
            return T8[size][m][COLS8.index(col)]
        return None
    if col in ("idm_wm1", "idm_wm4"):
        r = T13[size].get(m)
        return None if r is None else (r[1] if col == "idm_wm1" else r[3])
    if col == "cls_wm":
        r = T14.get(m)
        idx = {"S": 2, "B": 3, "L": 4}[size]
        return None if r is None or r[idx] is None else r[idx][0]
    return g(size, m, col)


def axis_rank(size, models, axis):
    cols = [(c, lb) for c, lb in axis if all(metric(size, m, c) is not None for m in models)]
    rk = np.array([ranks([metric(size, m, c) for m in models], lb) for c, lb in cols])
    return cols, rk.mean(axis=0), rk


def v8():
    out = {}
    sets = {
        "DiT-S 9개 (시각·정책)": ("S", T1_MODELS, [("vis", AX_VIS), ("pol", AX_POL)]),
        "DiT-S 6개 (세 축)": ("S", ["VAE", "VA-VAE", "Cosmos", "V-JEPA 2.1", "Web-DINO", "SigLIP 2"],
                            [("vis", AX_VIS), ("pol", AX_POL), ("lat", AX_LAT)]),
        "DiT-L 8개 (시각·정책)": ("L", list(T10["L"]), [("vis", AX_VIS), ("pol", AX_POL)]),
        "DiT-L 5개 (세 축)": ("L", ["VAE", "Cosmos", "V-JEPA 2.1", "Web-DINO", "SigLIP 2"],
                            [("vis", AX_VIS), ("pol", AX_POL), ("lat", AX_LAT)]),
    }
    for name, (size, models, axes) in sets.items():
        comp, used = {}, {}
        for an, ax in axes:
            cols, mean_rank, _ = axis_rank(size, models, ax)
            comp[an] = mean_rank
            used[an] = [c for c, _ in cols]
        corr = {}
        for a, b in combinations(comp, 2):
            rho, p = stats.spearmanr(comp[a], comp[b])
            tau, pt = stats.kendalltau(comp[a], comp[b])
            corr[f"{a}-{b}"] = dict(spearman=round(float(rho), 3), p=round(float(p), 4), kendall=round(float(tau), 3),
                                    p_kendall=round(float(pt), 4))
        # 지표 하나씩: 정책 지표와 시각 지표의 쌍별 Spearman
        pair = {}
        for c1, lb1 in AX_VIS:
            for c2, lb2 in AX_POL:
                x = [metric(size, m, c1) for m in models]
                y = [metric(size, m, c2) for m in models]
                if None in x or None in y:
                    continue
                rho = stats.spearmanr(ranks(x, lb1), ranks(y, lb2))[0]
                pair[f"{c1}~{c2}"] = round(float(rho), 3)
        out[name] = dict(models=models, metrics_used=used,
                         mean_rank={an: {m: round(float(v), 2) for m, v in zip(models, comp[an])} for an in comp},
                         axis_corr=corr, vis_pol_metric_pairs=pair)
    R["V8_axis_ranks"] = out


# ---------------------------------------------------------------- V9 크기별 계열 우위
def v9():
    out = {}
    for size in ("S", "B", "L"):
        models = list(T10[size])
        rows = {}
        for col, lb in AX_POL + [("iq", False), ("instr", False), ("pck", False), ("borda", True)] + AX_VIS + AX_LAT:
            vals = {m: metric(size, m, col) if col not in ("iq", "instr", "pck", "borda") else g(size, m, col)
                    for m in models}
            vals = {m: v for m, v in vals.items() if v is not None}
            rec = {m: v for m, v in vals.items() if fam(m) == "rec"}
            sem = {m: v for m, v in vals.items() if fam(m) == "sem"}
            if not rec or not sem:
                continue
            best = (min if col in LOWER_BETTER else max)
            br, bs = best(rec.values()), best(sem.values())
            winner = "sem" if (bs < br if col in LOWER_BETTER else bs > br) else ("tie" if bs == br else "rec")
            top = best(vals, key=vals.get)
            rows[col] = dict(best_rec=br, best_sem=bs, winner=winner, top_model=top)
        out[f"DiT-{size}"] = dict(models=models, rows=rows,
                                  sem_wins=sum(r["winner"] == "sem" for r in rows.values()),
                                  rec_wins=sum(r["winner"] == "rec" for r in rows.values()),
                                  ties=sum(r["winner"] == "tie" for r in rows.values()))
    # VLA SR 크기별 (그림 5 오른쪽과 같은 세 모델)
    out["fig5_right_from_table10"] = {m: {s: g(s, m, "cons") for s in ("S", "B", "L") if m in T10[s]}
                                      for m in ("VAE", "V-JEPA 2.1", "Web-DINO")}
    out["fig5_right_ssim_from_table8"] = {m: {s: T8[s][m][2] for s in ("S", "B", "L") if m in T8[s]}
                                          for m in ("VAE", "V-JEPA 2.1", "Web-DINO")}
    out["encoders_per_size"] = {s: len(T10[s]) for s in T10}
    R["V9_scale"] = out


# ---------------------------------------------------------------- V10 표 사이 대조와 상한 역산
def v10():
    out = {"t3_vs_t8": [], "t3_vs_t9": [], "ceiling": {}, "ceiling_consistency": [], "t16_vs_t10_t8": {}}
    pairs38 = [("ssim", "ssim"), ("lpips", "lpips"), ("fid", "fid"), ("fvd", "fvd"), ("tlpips", "tlpips")]
    for size in ("S", "L"):
        for m in T3[size]:
            for c3, c8 in pairs38:
                a = T3[size][m][COLS3.index(c3)]
                b = T8[size][m][COLS8.index(c8)]
                tol = 0.051 if c3 == "fvd" else (0.0051 if c3 == "fid" else 1e-4)
                if abs(a - b) > tol:
                    out["t3_vs_t8"].append(dict(size=size, model=m, col=c3, t3=a, t8=b))
            for c in ("imgq", "aesq", "subj", "dyn", "flow", "depth", "jepa"):
                a = T3[size][m][COLS3.index(c)]
                b = T9[size][m][COLS9.index(c)]
                if abs(a - b) > 1e-4:
                    out["t3_vs_t9"].append(dict(size=size, model=m, col=c, t3=a, t9=b))
    # PSNR와 FID가 같은 값인 행
    out["psnr_equals_fid"] = [dict(size=s, model=m, psnr=T8[s][m][0], fid=T8[s][m][9]) for s in T8 for m in T8[s]
                              if abs(T8[s][m][0] - T8[s][m][9]) < 0.005]
    # 상한(인코더-디코더만) 역산: 높을수록 좋은 지표는 WM + gap, 낮을수록 좋은 지표는 WM - gap
    for s in T8:
        for m in T8[s]:
            v = T8[s][m]
            out["ceiling"][f"{s}|{m}"] = dict(psnr=round(v[0] + v[1], 2), ssim=round(v[2] + v[3], 3),
                                             lpips=round(v[4] - v[5], 3), fid=round(v[9] - v[10], 2),
                                             fvd=round(v[11] - v[12], 1))
    base = {}
    for key, c in out["ceiling"].items():
        s, m = key.split("|")
        enc = m.replace("-96", "").replace("-16", "").replace("-64", "").replace("-256", "")
        base.setdefault(m, {})[s] = c
    for m, by in base.items():
        if len(by) < 2:
            continue
        for metric_name in ("psnr", "ssim", "lpips", "fid"):
            vals = [by[s][metric_name] for s in by]
            spread = max(vals) - min(vals)
            out["ceiling_consistency"].append(dict(model=m, metric=metric_name, values=vals, spread=round(spread, 3)))
    # native와 96 변형의 상한(같은 픽셀 디코더 경로, 부록 B.4)
    out["native_vs_96_ceiling_S"] = {enc: [out["ceiling"][f"S|{enc}"]["psnr"], out["ceiling"][f"S|{enc}-96"]["psnr"]]
                                    for enc in ("V-JEPA 2.1", "Web-DINO", "SigLIP 2")}
    # 표 16과 표 10·8
    for k, mname in T16_MAP.items():
        out["t16_vs_t10_t8"][k] = dict(t16_vla=T16[k]["vla"], t10_vla=g("S", mname, "cons"),
                                       t16_ssim=T16[k]["ssim"], t8_ssim=T8["S"][mname][2],
                                       t16_fid=T16[k]["fid"], t8_fid=T8["S"][mname][9],
                                       t16_fvd=T16[k]["fvd"], t3_fvd=T3["S"].get(mname, [None] * 12)[10]
                                       if mname in T3["S"] else T8["S"][mname][11])
    # PCK: 표 1 대 표 8
    out["pck_t1_vs_t8"] = {m: [g("S", m, "pck"), T8["S"][m][6]] for m in T1_MODELS}
    # 표 15 단일 시점 행 = 표 8 DiT-S 행인지
    out["t15_single_vs_t8"] = {m: dict(t15=T15[m][0][:6], t8=(T8["S"][m][0], T8["S"][m][1], T8["S"][m][4],
                                                               T8["S"][m][5], T8["S"][m][9], T8["S"][m][11]),
                                       cem_t15=T15[m][0][6], cem_t10=g("S", m, "cem1")) for m in T15}
    R["V10_cross_table"] = out


# ---------------------------------------------------------------- V11 잠재 품질
def v11():
    out = {"t2_vs_t13": [], "t2_vs_t14": [], "t14_drop": [], "wm_above_real": []}
    for m, v in T2_IDM.items():
        r13 = T13["S"][m]
        mapped = [r13[0], r13[2], r13[1], r13[3]]
        if any(abs(a - b) > 1e-9 for a, b in zip(v, mapped)):
            out["t2_vs_t13"].append(m)
        c = T2_CLS[m]
        if abs(c[0] - T14[m][0]) > 1e-9 or abs(c[1] - T14[m][2][0]) > 1e-9:
            out["t2_vs_t14"].append(m)
    for m, v in T14.items():
        for idx, s in ((2, "S"), (3, "B"), (4, "L")):
            if v[idx] is None:
                continue
            d = round(v[0] - v[idx][0], 3)
            out["t14_drop"].append(dict(model=m, size=s, recomputed=d, paper=v[idx][1], ok=abs(d - v[idx][1]) < 0.0011))
    for s, tab in T13.items():
        for m, v in tab.items():
            if v[1] > v[0] or v[3] > v[2]:
                out["wm_above_real"].append(dict(size=s, model=m, k1=(v[0], v[1]), k4=(v[2], v[3])))
    out["idm_r_squared_S_real_k1"] = {m: round(v[0] ** 2, 3) for m, v in T13["S"].items()}
    # SOAR 1:2 → 다수 클래스 정확도 2/3
    out["majority_class_acc"] = round(2 / 3, 4)
    out["wm_acc_minus_majority"] = {f"{m}|{s}": round(v[idx][0] - 2 / 3, 3) for m, v in T14.items()
                                    for idx, s in ((2, "S"), (3, "B"), (4, "L")) if v[idx] is not None}
    out["drop_S"] = {m: v[2][1] for m, v in T14.items()}
    R["V11_latent"] = out


# ---------------------------------------------------------------- V12 다중 시점
def v12():
    out = {}
    for m, (s1, mv) in T15.items():
        out[m] = dict(fvd_change=round(mv[5] - s1[5], 2), fid_change=round(mv[4] - s1[4], 2),
                      psnr_change=round(mv[0] - s1[0], 2), cem_single=s1[6], cem_multi=mv[6],
                      cem_rel_change=round((mv[6] - s1[6]) / s1[6], 3))
    order_single = sorted(T15, key=lambda m: T15[m][0][6])
    order_multi = sorted(T15, key=lambda m: T15[m][1][6])
    R["V12_multiview"] = dict(rows=out, cem_order_single=order_single, cem_order_multi=order_multi,
                              note="단일 시점 CEM은 의미 계열이 낮지만(좋음) 다중 시점에서는 VAE 0.047, Cosmos 0.050이 가장 낮음")


# ---------------------------------------------------------------- V13 표 4와 식 (8)
def v13():
    out = {"gflops_sum": {}, "gamma": {}}
    for k, (d, enc, ad, dit, dec, tot) in T4.items():
        s = enc + (ad or 0) + dit + dec
        out["gflops_sum"][k] = dict(sum=round(s, 1), total=tot, diff=round(tot - s, 1))
    for name, d, p in (("VAE (shift 미적용)", 16, 2), ("Cosmos", 16, 1), ("VA-VAE", 32, 1), ("adapter 96", 96, 1),
                       ("V-JEPA 2.1/Web-DINO 1024", 1024, 1), ("SigLIP 2 1152", 1152, 1)):
        out["gamma"][name] = round(math.sqrt((256 / p ** 2) * d / 4096), 4)
    out["native_adapter_note"] = ("부록 B.4: native 의미 DiT도 시각화는 native 잠재 → 어댑터 인코더 → 픽셀 디코더. "
                                  "표 4 native 행 합계에는 어댑터 GFLOPs(10.6–12.8)가 빠져 있음")
    R["V13_compute"] = out


# ---------------------------------------------------------------- V14 본문 서술 대조
def v14():
    def best(size, col, models=None, tab="3"):
        models = models or list(T3[size] if tab == "3" else T10[size])
        vals = {m: metric(size, m, col) for m in models if metric(size, m, col) is not None}
        f = min if col in LOWER_BETTER else max
        b = f(vals.values())
        return sorted([m for m, v in vals.items() if v == b]), b

    claims = []

    def add(text, ok, detail):
        claims.append(dict(claim=text, ok=bool(ok), detail=detail))

    b = best("S", "cem4", T1_MODELS, "10")
    add("§4.1 DiT-S에서 V-JEPA 2.1이 k=4 CEM 최저", b[0] == ["V-JEPA 2.1"], b)
    b = best("S", "cem1", T1_MODELS, "10")
    add("§4.1 DiT-S에서 SigLIP 2가 k=1 CEM 최저", b[0] == ["SigLIP 2"], b)
    lmax = max(g("L", m, "cem1") for m in T10["L"] if fam(m) == "sem")
    add("§4.1 DiT-L에서 VAE·Cosmos의 k=1 CEM이 모든 의미 인코더보다 큼",
        min(g("L", "VAE", "cem1"), g("L", "Cosmos", "cem1")) > lmax, dict(sem_max=lmax))
    for col, exp in (("ssim", ["SigLIP 2-96"]), ("fvd", ["V-JEPA 2.1-96"]), ("jepa", ["Web-DINO-96"]),
                     ("subj", ["Web-DINO"]), ("depth", ["Web-DINO"]), ("tlpips", ["Web-DINO-96"])):
        b = best("S", col)
        add(f"§4.3 DiT-S 최고 {col} = {exp[0]}", b[0] == exp, b)
    for col in ("fid", "imgq", "aesq", "jepa", "depth", "dyn", "fvd"):
        b = best("L", col)
        add(f"§4.3 DiT-L에서 VAE가 {col} 최고", "VAE" in b[0], b)
    for col in ("lpips", "flow"):
        vals = sorted(T3["L"], key=lambda m: T3["L"][m][COLS3.index(col)], reverse=col not in LOWER_BETTER)
        add(f"§4.3 DiT-L에서 VAE가 {col} 2위", vals[1] == "VAE", vals[:3])
    b = best("L", "ssim")
    add("§4.3 DiT-L에서 V-JEPA 2.1-96이 SSIM 최고", "V-JEPA 2.1-96" in b[0], b)
    b = best("L", "lpips")
    add("§4.3 DiT-L에서 V-JEPA 2.1-96이 LPIPS 최고", b[0] == ["V-JEPA 2.1-96"], b)
    # §4.1 Table 1 "VAE와 VA-VAE가 합의 SR 최저, Borda 최악"
    low = sorted(T1_MODELS, key=lambda m: g("S", m, "cons"))[:2]
    worst_b = sorted(T1_MODELS, key=lambda m: -T1_BORDA[m])[:2]
    add("§4.1 DiT-S에서 VAE·VA-VAE가 합의 SR 최저이고 Borda 최악", set(low) == {"VAE", "VA-VAE"} and
        set(worst_b) == {"VAE", "VA-VAE"}, dict(lowest_sr=low, worst_borda=worst_b))
    # 초록 "V-JEPA 2.1 (strongest overall on policy)" — 크기별 합의 SR 1위
    top = {s: sorted(T10[s], key=lambda m: -g(s, m, "cons"))[:3] for s in T10}
    add("초록: V-JEPA 2.1이 정책에서 가장 강함 (크기별 합의 SR 상위 3)", top["S"][0].startswith("V-JEPA"), top)
    # 부록 D.6 "d96이 VLA SR·LPIPS·FID·FVD 최고" (표 16 안에서)
    t16best = {c: (min if c in LOWER_BETTER else max)(T16, key=lambda k: T16[k][c]) for c in ("vla", "lpips", "fid", "fvd")}
    add("부록 D.6 표 16 안에서 d96이 VLA·LPIPS·FID·FVD 최고", all(v == "d96" for v in t16best.values()), t16best)
    # 표 8 전체로 보면 d64가 SSIM·PSNR 최고
    wd = ["Web-DINO-16", "Web-DINO-64", "Web-DINO-96", "Web-DINO-256", "Web-DINO"]
    add("표 8의 Web-DINO 다섯 변형 가운데 d96이 SSIM 최고 (표 16에 없는 d64·d256 포함)",
        max(wd, key=lambda m: T8["S"][m][2]) == "Web-DINO-96", {m: T8["S"][m][2] for m in wd})
    # 그림 8 κ: 두 평가자 선택
    kappa = {"InternVL3.5-Qwen3.5": 0.33, "InternVL3.5-Qwen3.6": 0.47, "Qwen3.5-Qwen3.6": 0.40}
    add("부록 C.5: InternVL3.5·Qwen3.6 쌍의 κ가 가장 높음", max(kappa, key=kappa.get) == "InternVL3.5-Qwen3.6", kappa)
    R["V14_text_claims"] = dict(n=len(claims), n_ok=sum(c["ok"] for c in claims), claims=claims)


def main():
    v1()
    v2()
    v3()
    q, it, lv, names = v4()
    v5(q, it, names)
    v6()
    v7()
    v8()
    v9()
    v10()
    v11()
    v12()
    v13()
    v14()
    R["_meta"] = dict(paper="arXiv:2605.06388v1", assumptions=[
        "합의 SR: 20 에피소드 × 8 시행 = 160 (부록 C.1의 'N = 80'과 다름, V1)",
        "ID·OOD SR: 10 에피소드 × 8 시행 = 80 (InternVL 3.5)",
        "표 11은 DiT-L 다섯 모델의 과제별 8회 중 성공 수(평가자별)",
        "Fisher 검정은 시행 독립을 가정. 과제 군집 효과는 V5·V7에서 따로 근사"])
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    # 요약 출력
    v = R["V1_consensus_grid"]
    print("V1", v["n_values"], "k/160", v["fit_k_over_160"], "k/80", v["fit_k_over_80"], "sd~n160", v["sd_matches_binomSE_n160"],
          "sd~n80", v["sd_matches_binomSE_n80"])
    v = R["V2_id_ood_grid"]
    print("V2", v["n_values"], "k/80", v["fit_k_over_80"], "sd", v["sd_matches_binomSE_n80"], "odd160", v["values_needing_odd_k_over_160"])
    for k, x in R["V3_borda"].items():
        print("V3", k, x)
    print("V4", R["V4_table11"]["per_rater_SR"], R["V4_table11"]["id10"], R["V4_table11"]["level_mean_mismatches"],
          R["V4_table11"]["ood10_level_counts"], R["V4_table11"]["rater_gap_by_level"])
    print("V5", R["V5_cluster_se"]["ratio_range"], R["V5_cluster_se"]["ratio_median"])
    for k, x in R["V5_cluster_se"]["rows"].items():
        print("   ", k, x)
    print("V6", json.dumps(R["V6_table12"], ensure_ascii=False))
    for k, x in R["V7_fisher"].items():
        print("V7", k, x)
    for k, x in R["V8_axis_ranks"].items():
        print("V8", k, x["axis_corr"], x["mean_rank"])
    for k, x in R["V9_scale"].items():
        print("V9", k, x if not isinstance(x, dict) or "rows" not in x else
              (x["sem_wins"], x["rec_wins"], x["ties"], {c: (r["winner"], r["top_model"]) for c, r in x["rows"].items()}))
    v = R["V10_cross_table"]
    print("V10 t3vs8", v["t3_vs_t8"], "t3vs9", v["t3_vs_t9"], "psnr=fid", v["psnr_equals_fid"])
    print("V10 ceilS", {k: c for k, c in v["ceiling"].items() if k.startswith("S|")})
    print("V10 ceil spread>", [c for c in v["ceiling_consistency"] if c["spread"] > (0.05 if c["metric"] in ("psnr", "fid") else 0.005)])
    print("V10 t16", v["t16_vs_t10_t8"], "pck", v["pck_t1_vs_t8"], "t15", v["t15_single_vs_t8"])
    print("V11", R["V11_latent"]["t2_vs_t13"], R["V11_latent"]["t2_vs_t14"], [d for d in R["V11_latent"]["t14_drop"] if not d["ok"]],
          R["V11_latent"]["wm_above_real"], R["V11_latent"]["wm_acc_minus_majority"])
    print("V12", R["V12_multiview"])
    print("V13", R["V13_compute"])
    print("V14", R["V14_text_claims"]["n_ok"], "/", R["V14_text_claims"]["n"])
    for c in R["V14_text_claims"]["claims"]:
        if not c["ok"]:
            print("   X", c["claim"], c["detail"])


if __name__ == "__main__":
    main()
