"""SimVLA(arXiv:2602.18224 v3) 표 재계산과 일관성 검사. 결과는 recompute_results.json 에 저장한다.

검사 항목(번호는 03_analysis.md 의 V 번호)
  V1  표 2 LIBERO 평균 열(행마다 네 스위트 평균), 굵은 글씨(최고) 표시
  V2  표 3 LIBERO-PRO 본문 주장(의미 강건성 1위, 위치 강건성, 긴 과제 약세) 셀 단위 대조
  V3  표 4 CALVIN 평균 길이 = SR1..SR5 합 / 100, 표 11·17 포함
  V4  표 5·6 평균 열, 표 12·16 WidowX 시행 수(24) 격자, 표 7·15·18·19 LIBERO 격자(500 시행 = 0.2 단위)
  V5  표 7·11–13·15–19 평균 열과 ablation Δ, 티어(훈련 동역학, 과제 구성, 구조)별 Δ 범위
  V6  표 24·20 세 시드: 평균 열, 평균 열 표준편차의 하한, 시드 0 값(표 7)과의 양립성
  V7  표 15 두 행(웜업 1000, Florence-2)이 네 칸 모두 같은 값
  V8  H.1–H.4 본문 숫자(Δ 54.4/40.5/47.0, 9.1, 4.0 등)
  V9  유의성: SimVLA 대 X-VLA(LIBERO 세 시드, 단일 값), CALVIN, 실로봇 SimVLA 대 π0.5(그림 판독, n = 50 가정)
  V10 표 1 메모리: 공개 체크포인트 크기로 매개변수 수를 세고 AdamW 상태 하한을 계산
  V11 v1 대 v2 표 값 변화(Google Robot, 표 6 기본 행 등)
  V12 한 샘플 연산량 어림과 150K 스텝 총량 (V10 안의 flops 항목)

입력: 본문에서 옮긴 표 값(아래 딕셔너리). 외부 파일 없음. numpy, scipy 만 쓴다. 실행: python3 analysis/recompute.py (수 초)
공식 코드 저장소(repo/)는 이 스크립트가 읽지 않는다.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def avg(xs):
    return sum(xs) / len(xs)


def r1(x):
    return round(x + 1e-9, 1)


# ----------------------------------------------------------------------------------------------
# 표 값 (본문 Table 번호). LIBERO: Spatial, Object, Goal, Long, Avg
# ----------------------------------------------------------------------------------------------
T2 = {  # 표 2 LIBERO (B, S, O, G, L, Avg). GraspVLA Spatial = None
    "UniVLA": (9, 96.5, 96.8, 95.6, 92.0, 95.2), "FlowVLA": (8.5, 93.2, 95.0, 91.6, 72.6, 88.1),
    "UnifiedVLA": (8.5, 95.4, 98.8, 93.6, 94.0, 95.5), "OpenVLA": (7, 84.7, 88.4, 79.2, 53.7, 76.5),
    "OpenVLA-OFT": (7, 97.6, 98.4, 97.9, 94.5, 97.1), "DD-VLA": (7, 97.2, 98.6, 97.4, 92.0, 96.3),
    "MemoryVLA": (7, 98.4, 98.4, 96.4, 93.4, 96.7), "PD-VLA": (7, 95.5, 96.7, 94.9, 91.7, 94.7),
    "MolmoAct": (7, 87.0, 95.4, 87.6, 77.2, 86.6), "ThinkAct": (7, 88.3, 91.4, 87.1, 70.9, 84.4),
    "CoT-VLA": (7, 87.5, 91.6, 87.6, 69.0, 83.9), "WorldVLA": (7, 87.6, 96.2, 83.4, 60.0, 81.8),
    "TraceVLA": (7, 84.6, 85.2, 75.1, 54.1, 74.8), "FPC-VLA": (7, 87.0, 92.0, 86.2, 82.2, 86.9),
    "4D-VLA": (4, 88.9, 95.2, 90.9, 79.1, 88.6), "SpatialVLA": (4, 88.2, 89.9, 78.6, 55.5, 78.1),
    "pi0": (3, 96.8, 98.8, 95.8, 85.2, 94.2), "pi0-FAST": (3, 96.4, 96.8, 88.6, 60.2, 85.5),
    "pi0.5": (3, 98.8, 98.2, 98.0, 92.4, 96.9), "NORA": (3, 92.2, 95.4, 89.4, 74.6, 87.9),
    "SmolVLA": (2.2, 93.0, 94.0, 91.0, 77.0, 88.8), "VLANeXt": (2, 99.0, 99.2, 96.6, 94.6, 97.4),
    "GR00T-N1": (2, 94.4, 97.6, 93.0, 90.6, 93.9), "GraspVLA": (1.8, None, 94.1, 91.2, 82.0, 89.1),
    "FLOWER": (1, 97.5, 99.1, 96.1, 94.9, 96.9), "X-VLA": (0.9, 98.2, 98.6, 97.8, 97.6, 98.1),
    "VLA-Adapter": (0.5, 97.8, 99.2, 97.2, 95.0, 97.3), "VLA-OS": (0.5, 87.0, 96.5, 92.7, 66.0, 85.6),
    "UniAct": (0.5, 77.0, 87.0, 77.0, 70.0, 77.8), "SimVLA": (0.5, 99.6, 99.8, 98.6, 96.4, 98.6),
}

T3 = {  # 표 3 LIBERO-PRO: suite -> method -> (Ori, Obj, Pos, Sem, Task)
    "Spatial": {"OpenVLA": (98, 97, 0, 97, 0), "pi0.5": (98, 97, 20, 97, 1), "SimVLA": (99, 98, 29, 98, 0)},
    "Object": {"OpenVLA": (99, 98, 0, 98, 0), "pi0.5": (98, 98, 17, 96, 1), "SimVLA": (100, 85, 1, 100, 4)},
    "Goal": {"OpenVLA": (98, 96, 0, 98, 0), "pi0.5": (97, 97, 38, 97, 0), "SimVLA": (99, 82, 0, 99, 10)},
    "Long": {"OpenVLA": (93, 81, 0, 96, 0), "pi0.5": (93, 92, 8, 93, 1), "SimVLA": (96, 61, 3, 98, 10)},
}

T4 = {  # 표 4 CALVIN ABC->D: SR1..5, 표기 평균 길이
    "UniVLA": ((95.5, 85.8, 75.4, 66.9, 56.5), 3.80), "UnifiedVLA": ((98.9, 94.8, 89.0, 82.8, 75.1), 4.41),
    "OpenVLA": ((91.3, 77.8, 62.0, 52.1, 43.5), 3.27), "OpenVLA-OFT": ((96.3, 89.1, 82.4, 75.8, 66.5), 4.10),
    "HiF-VLA": ((98.5, 94.1, 88.1, 81.4, 73.1), 4.35), "Seer": ((96.3, 91.6, 86.1, 80.3, 74.0), 4.28),
    "VLA-Adapter": ((99.1, 94.6, 88.8, 82.8, 76.5), 4.42), "X-VLA": ((97.1, 92.6, 88.5, 84.4, 78.8), 4.43),
    "SimVLA": ((99.4, 96.4, 89.8, 83.7, 77.2), 4.47),
}
T11 = {  # 표 11 CALVIN 절제(큰 헤드 기준)
    "default": ((99.4, 96.4, 89.8, 83.7, 77.2), 4.47), "H=10": ((96.9, 86.7, 76.6, 66.7, 56.8), 3.84),
    "shuffle off": ((14.7, 2.2, 0.4, 0.1, 0.0), 0.17), "norm off": ((95.4, 84.7, 73.7, 63.5, 53.7), 3.73),
    "lr 5e-5": ((98.4, 92.4, 83.5, 71.8, 63.3), 4.10), "warmup 1000": ((97.7, 91.3, 82.2, 71.0, 62.2), 4.05),
    "no cosine": ((97.8, 90.7, 80.3, 68.7, 58.6), 3.96), "VLM LR 1.0": ((14.8, 1.4, 0.0, 0.0, 0.0), 0.16),
    "small head": ((95.7, 90.3, 78.1, 68.1, 59.2), 3.91),
}
T17 = {  # 표 17 CALVIN 작은 헤드 기준
    "default": ((95.7, 90.3, 78.1, 68.1, 59.2), 3.91), "H=10": ((88.5, 79.0, 69.8, 60.9, 51.8), 3.50),
    "shuffle off": ((18.6, 2.1, 0.3, 0.0, 0.0), 0.21), "norm off": ((89.0, 79.0, 68.7, 59.2, 50.1), 3.46),
    "lr 5e-5": ((99.4, 95.8, 90.2, 85.0, 76.6), 4.47), "warmup 1000": ((99.0, 94.4, 86.6, 79.2, 68.0), 4.27),
    "no cosine": ((98.6, 95.8, 91.0, 85.2, 75.8), 4.46), "VLM LR 1.0": ((16.9, 1.1, 0.0, 0.0, 0.0), 0.18),
}
T23_CALVIN_3SEED = ((99.3, 96.1, 89.1, 82.9, 73.7), 4.4)

T5 = {  # 표 5 WidowX: spoon, carrot, stack, eggplant, 표기 평균
    "RT-1-X": ((0.0, 4.2, 0.0, 0.0), 1.1), "Octo-Base": ((12.5, 8.3, 0.0, 43.1), 16.0),
    "OpenVLA": ((0.0, 0.0, 0.0, 4.1), 1.0), "OpenVLA-OFT": ((12.5, 4.2, 8.3, 37.5), 15.6),
    "DD-VLA": ((29.2, 29.2, 20.8, 70.8), 37.5), "RoboVLM": ((29.2, 25.0, 12.5, 58.3), 31.3),
    "SpatialVLA": ((16.7, 25.0, 29.2, 100.0), 42.7), "MemoryVLA": ((75.0, 75.0, 37.5, 100.0), 71.9),
    "ThinkAct": ((58.3, 37.5, 8.7, 70.8), 43.8), "FPC-VLA": ((79.2, 58.3, 45.8, 75.0), 64.6),
    "Octo-Small": ((47.2, 9.7, 4.2, 56.9), 29.5), "pi0": ((29.1, 0.0, 16.7, 62.5), 27.1),
    "pi0-FAST": ((29.1, 21.9, 10.8, 66.6), 32.1), "GR00T-N1": ((62.5, 45.8, 16.7, 20.8), 36.5),
    "FLOWER": ((71.0, 13.0, 8.0, 88.0), 45.0), "X-VLA": ((100.0, 91.7, 95.8, 95.8), 95.8),
    "SimVLA": ((100.0, 100.0, 91.7, 91.7), 95.8),
}
T6 = {  # 표 6 Google Robot: pick, move, open, 표기 평균
    "RT-1-X": ((49.0, 32.3, 29.4), 36.9), "RT-2-X": ((82.3, 79.2, 35.3), 65.6), "Octo-Base": ((0.6, 3.1, 1.1), 1.6),
    "OpenVLA": ((54.5, 47.7, 17.7), 40.0), "OpenVLA-OFT": ((65.3, 59.0, 12.2), 45.5),
    "RoboVLM": ((75.6, 60.0, 10.6), 48.7), "TraceVLA": ((60.0, 56.4, 31.0), 49.1),
    "DD-VLA": ((82.5, 64.6, 23.6), 56.9), "SpatialVLA": ((88.0, 72.7, 41.8), 67.5),
    "ThinkAct": ((84.0, 63.8, 47.6), 65.1), "pi0": ((75.2, 63.7, 25.6), 54.8), "pi0-FAST": ((77.6, 68.2, 31.3), 59.0),
    "GR00T-N1": ((78.8, 62.5, 13.2), 51.5), "X-VLA": ((85.5, 79.8, 61.9), 75.7), "SimVLA": ((82.3, 81.0, 67.7), 77.0),
}
T12 = {  # 표 12 WidowX 절제(큰 헤드)
    "default": ((100.0, 100.0, 91.7, 91.7), 95.8), "H=10": ((95.8, 83.3, 70.8, 21.7), 67.9),
    "shuffle off": ((54.2, 50.0, 29.2, 16.7), 37.5), "norm off": ((79.2, 95.8, 79.2, 34.8), 72.3),
    "lr 5e-5": ((95.8, 91.7, 91.7, 75.0), 88.6), "warmup 1000": ((95.8, 95.8, 91.7, 75.0), 89.6),
    "cosine": ((95.8, 95.8, 91.7, 79.2), 90.6), "VLM LR 1.0": ((29.2, 16.7, 0.0, 0.0), 11.5),
    "small head": ((70.8, 95.8, 100.0, 54.2), 80.2),
}
T16 = {  # 표 16 WidowX 작은 헤드 기준
    "default": ((70.8, 95.8, 100.0, 54.2), 80.2), "H=10": ((70.8, 79.2, 83.3, 16.7), 62.5),
    "shuffle off": ((41.7, 50.0, 33.3, 0.0), 31.3), "norm off": ((66.7, 95.8, 83.3, 0.0), 61.5),
    "lr 5e-5": ((95.8, 95.8, 100.0, 58.3), 87.5), "warmup 1000": ((91.7, 100.0, 87.5, 20.8), 75.0),
    "cosine": ((83.3, 95.8, 95.8, 41.7), 79.2), "VLM LR 1.0": ((16.7, 16.7, 4.2, 0.0), 9.4),
}
T13 = {  # 표 13 Google Robot 절제: pick, move, open, 평균
    "default": ((82.3, 81.0, 67.7), 77.0), "H=10": ((29.0, 32.2, 41.3), 34.2), "shuffle off": ((61.2, 53.8, 43.9), 53.0),
    "norm off": ((72.5, 67.8, 64.8), 68.4), "lr 5e-5": ((81.3, 73.3, 67.7), 74.1),
    "warmup 1000": ((75.0, 78.2, 66.1), 73.1), "cosine": ((79.8, 77.0, 67.9), 74.9),
    "VLM LR 1.0": ((62.8, 50.3, 54.8), 56.0), "small head": ((81.9, 78.3, 66.1), 75.4),
}

# LIBERO 절제표: (S, O, G, L, Avg)
T7 = {
    "default": (99.6, 99.8, 98.6, 96.4, 98.6), "H=20": (99.2, 89.6, 92.4, 88.4, 92.4), "H=30": (95.4, 93.8, 80.6, 79.2, 87.3),
    "shuffle off": (6.2, 0.0, 13.6, 0.0, 5.0), "norm off": (22.6, 3.2, 23.2, 0.0, 12.3),
    "lr 5e-5": (98.0, 97.6, 96.2, 70.4, 90.6), "lr 1e-4": (99.6, 98.2, 98.4, 85.6, 95.5), "lr 5e-4": (84.4, 91.8, 76.0, 38.4, 72.7),
    "warmup 1000": (97.4, 99.6, 96.4, 93.8, 96.8), "cosine": (99.2, 99.4, 98.4, 93.0, 97.5), "VLM LR 1.0": (41.2, 80.8, 46.4, 8.2, 44.2),
    "small head": (98.8, 99.6, 98.6, 94.8, 98.0), "AdaLN": (99.2, 98.0, 96.6, 70.4, 91.1), "cross-attn": (98.4, 96.6, 94.8, 76.2, 91.5),
    "Florence-2": (99.8, 99.2, 98.0, 93.8, 97.7), "DDPM": (96.6, 99.4, 96.2, 89.8, 95.5), "MSE": (97.2, 96.2, 96.4, 91.2, 95.3),
}
T15 = {  # 작은 헤드 기준
    "default": (98.8, 99.6, 98.6, 94.8, 98.0), "H=20": (96.4, 96.6, 93.4, 79.8, 91.6), "H=30": (97.4, 99.2, 78.6, 75.4, 87.7),
    "shuffle off": (10.8, 0.0, 14.2, 0.0, 6.3), "norm off": (13.4, 8.6, 23.8, 0.0, 11.4),
    "lr 5e-5": (99.4, 99.4, 95.4, 70.4, 91.2), "lr 1e-4": (98.8, 99.6, 98.6, 94.2, 97.8), "lr 5e-4": (89.0, 99.0, 59.0, 64.0, 77.8),
    "warmup 1000": (99.4, 99.0, 98.0, 90.8, 96.8), "cosine": (99.0, 98.2, 97.2, 91.6, 96.5), "VLM LR 1.0": (64.4, 78.2, 73.8, 13.6, 57.5),
    "AdaLN": (98.2, 99.2, 96.7, 80.0, 93.5), "cross-attn": (98.2, 98.6, 92.4, 82.4, 92.9), "Florence-2": (99.4, 99.0, 98.0, 90.8, 96.8),
}
T18 = {  # Florence-2 + 큰 헤드 기준
    "default": (99.8, 99.2, 98.0, 93.8, 97.7), "H=20": (97.4, 95.4, 90.6, 87.2, 92.6), "H=30": (97.2, 91.6, 88.2, 68.8, 86.5),
    "shuffle off": (7.8, 0.0, 26.4, 0.0, 8.6), "norm off": (20.8, 0.0, 26.4, 0.0, 11.8),
    "lr 5e-5": (95.1, 99.2, 93.4, 82.6, 92.6), "lr 1e-4": (99.0, 98.2, 97.2, 91.6, 96.5), "lr 5e-4": (95.8, 84.6, 84.4, 49.2, 78.5),
    "warmup 1000": (99.4, 98.0, 97.0, 90.2, 96.1), "cosine": (99.8, 99.2, 98.0, 93.0, 97.5), "VLM LR 1.0": (76.4, 99.2, 13.8, 13.4, 50.7),
    "AdaLN": (98.6, 96.0, 92.2, 74.4, 90.3), "cross-attn": (98.6, 96.2, 96.0, 72.4, 90.8), "small head": (98.2, 98.4, 98.4, 94.6, 97.4),
}
T19 = {  # 자기회귀 헤드 기준
    "default": (94.8, 99.4, 92.6, 94.8, 95.4), "H=20": (98.2, 95.6, 93.8, 82.0, 92.4), "H=30": (96.0, 97.0, 81.6, 87.0, 90.4),
    "shuffle off": (0.0, 0.0, 0.0, 0.0, 0.0), "lr 5e-5": (97.4, 96.2, 91.6, 81.8, 91.8), "lr 1e-4": (97.2, 95.2, 91.6, 92.2, 94.0),
    "lr 5e-4": (0.0, 0.0, 0.0, 0.0, 0.0), "warmup 1000": (97.8, 99.8, 90.0, 86.6, 93.5), "no cosine": (94.4, 93.0, 65.8, 63.8, 79.2),
    "VLM LR 1.0": (39.8, 60.4, 47.2, 0.0, 36.9), "small head": (94.6, 98.2, 88.0, 89.0, 92.5),
}

# 세 시드 (표 24): 평균, 표준편차 (S, O, G, L, Avg)
T24 = {
    "default": [(99.4, .5), (99.6, .4), (98.0, .6), (95.4, .8), (98.1, .5)],
    "H=20": [(99.4, .7), (88.0, 1.3), (92.0, 1.4), (87.8, 2.1), (91.8, 1.0)],
    "H=30": [(95.8, 1.8), (92.6, .9), (81.4, 2.6), (77.8, 4.2), (86.9, 1.6)],
    "shuffle off": [(5.4, 5.1), (0.0, 0.0), (12.2, 7.3), (0.0, 0.0), (4.4, 0.0)],
    "norm off": [(21.4, 6.8), (2.6, 2.9), (24.0, 5.4), (0.0, 0.0), (12.0, 3.2)],
    "lr 5e-5": [(97.6, .6), (98.2, 1.1), (95.4, .8), (69.6, 3.7), (90.2, 1.2)],
    "lr 1e-4": [(99.2, .4), (97.6, .7), (98.0, .5), (84.4, 2.6), (94.8, 1.0)],
    "lr 5e-4": [(83.8, 3.5), (92.4, 1.6), (75.2, 4.8), (37.8, 7.1), (72.3, 3.4)],
    "warmup 1000": [(97.0, 1.2), (99.4, .3), (96.8, .9), (92.8, 1.5), (96.5, .7)],
    "cosine": [(99.0, .4), (99.0, .6), (98.0, .5), (92.0, 1.3), (97.0, .6)],
    "VLM LR 1.0": [(40.4, 8.3), (81.2, 3.2), (45.8, 6.9), (7.8, 3.6), (43.8, 4.1)],
    "small head": [(98.4, .7), (99.2, .3), (98.0, .4), (93.6, 1.6), (97.3, .6)],
    "AdaLN": [(99.0, .5), (97.6, .9), (96.2, .7), (69.2, .9), (90.5, .8)],
    "cross-attn": [(98.6, .6), (96.2, 1.1), (95.2, 1.0), (75.2, 1.3), (91.3, .9)],
    "Florence-2": [(99.4, .3), (99.0, .5), (97.6, .4), (92.0, 1.1), (97.0, .5)],
    "DDPM": [(96.2, 1.4), (99.0, .4), (96.4, .9), (89.2, 1.7), (95.2, .8)],
    "MSE": [(96.6, .8), (95.8, 1.5), (96.0, .6), (89.6, 2.0), (94.5, 1.1)],
}
T20_XVLA = [(98.2, .8), (98.5, .5), (97.2, .4), (96.3, .5), (97.5, .4)]


# ----------------------------------------------------------------------------------------------
def v1_table2():
    rows, bad = [], []
    for name, v in T2.items():
        b, *s, a = v
        vals = [x for x in s if x is not None]
        calc = avg(vals)
        ok = abs(calc - a) <= 0.051
        rows.append({"model": name, "listed": a, "calc": round(calc, 3), "n_suites": len(vals), "ok": ok})
        if not ok:
            bad.append(name)
    best = {}
    for j, suite in enumerate(["Spatial", "Object", "Goal", "Long", "Avg"]):
        col = {n: (v[1 + j] if v[1 + j] is not None else -1) for n, v in T2.items()}
        top = max(col.values())
        best[suite] = {"best": top, "who": [n for n, x in col.items() if x == top]}
    others = {s: max(v[1 + j] for n, v in T2.items() if n != "SimVLA" and v[1 + j] is not None)
              for j, s in enumerate(["Spatial", "Object", "Goal", "Long", "Avg"])}
    # 정수 격자: 500 시행 -> 0.2 단위
    sim = T2["SimVLA"][1:5]
    grid = [abs(x * 5 - round(x * 5)) < 1e-6 for x in sim]
    counts = [round(x * 5) for x in sim]
    R["V1"] = {"rows_bad_avg": bad, "n_rows": len(rows), "best_per_column": best, "best_other_per_column": others,
               "simvla_counts_of_500": counts, "simvla_total_over_2000": sum(counts), "simvla_total_pct": sum(counts) / 20,
               "grid_ok": grid, "graspvla_avg_uses_3_suites": True}
    return rows


def v2_table3():
    names = ["Ori", "Obj", "Pos", "Sem", "Task"]
    out = {"sem_first_all_suites": all(T3[s]["SimVLA"][3] > max(T3[s]["OpenVLA"][3], T3[s]["pi0.5"][3]) for s in T3),
           "pos_spatial_best": T3["Spatial"]["SimVLA"][2] > T3["Spatial"]["pi0.5"][2]}
    cells = {}
    for kind, idx in (("Obj", 1), ("Pos", 2), ("Task", 4)):
        lower = [s for s in T3 if T3[s]["SimVLA"][idx] < T3[s]["pi0.5"][idx]]
        higher = [s for s in T3 if T3[s]["SimVLA"][idx] > T3[s]["pi0.5"][idx]]
        equal = [s for s in T3 if T3[s]["SimVLA"][idx] == T3[s]["pi0.5"][idx]]
        cells[kind] = {"simvla_lower_than_pi05": lower, "higher": higher, "equal": equal}
    out["cells_vs_pi05"] = cells
    # n = 100 가정: Task 교란 Goal/Long 10/100 대 pi0.5 0/100, 1/100
    fish = {}
    for s in ("Goal", "Long"):
        a, b = T3[s]["SimVLA"][4], T3[s]["pi0.5"][4]
        fish[s] = {"simvla": a, "pi05": b, "fisher_p_n100": stats.fisher_exact([[a, 100 - a], [b, 100 - b]])[1]}
    out["task_fisher_n100_assumed"] = fish
    R["V2"] = out


def v3_calvin():
    rows = []
    for tab, d in (("T4", T4), ("T11", T11), ("T17", T17)):
        for k, (sr, listed) in d.items():
            calc = sum(sr) / 100
            rows.append({"table": tab, "row": k, "listed": listed, "calc": round(calc, 3), "ok": abs(calc - listed) <= 0.0051 + 1e-9,
                         "mono": all(sr[i] >= sr[i + 1] for i in range(4)), "grid_0.1": all(abs(x * 10 - round(x * 10)) < 1e-6 for x in sr)})
    sr, listed = T23_CALVIN_3SEED
    rows.append({"table": "T23", "row": "3-seed mean", "listed": listed, "calc": round(sum(sr) / 100, 3),
                 "ok": abs(sum(sr) / 100 - listed) <= 0.05, "mono": True, "grid_0.1": True})
    R["V3"] = rows


def v4_avgs():
    out = {}
    # WidowX / Google baselines
    for tab, d, n in (("T5", T5, 4), ("T6", T6, 3), ("T12", T12, 4), ("T16", T16, 4), ("T13", T13, 3)):
        rows = []
        for k, (vals, listed) in d.items():
            c = avg(vals)
            ok = abs(c - listed) <= 0.051
            rows.append({"row": k, "listed": listed, "calc": round(c, 3), "ok": ok})
        out[tab] = {"bad": [r["row"] for r in rows if not r["ok"]], "n": len(rows), "rows": rows}
    # LIBERO 절제표
    for tab, d in (("T7", T7), ("T15", T15), ("T18", T18), ("T19", T19)):
        rows = []
        for k, v in d.items():
            c = avg(v[:4])
            rows.append({"row": k, "listed": v[4], "calc": round(c, 3), "ok": abs(c - v[4]) <= 0.051,
                         "grid_0.2": all(abs(x * 5 - round(x * 5)) < 1e-6 for x in v[:4])})
        out[tab] = {"bad": [r["row"] for r in rows if not r["ok"]], "bad_grid": [r["row"] for r in rows if not r["grid_0.2"]], "rows": rows}
    # WidowX 24 시행 격자 (표 12, 16, 5): 값이 k/24 인가, 아니면 어떤 분모에 맞나
    def grid_report(d):
        res = []
        for k, (vals, _) in d.items():
            for j, x in enumerate(vals):
                ok24 = any(abs(x - 100 * m / 24) <= 0.051 for m in range(25))
                if not ok24:
                    cands = [(n, m) for n in range(20, 31) for m in range(n + 1) if abs(x - 100 * m / n) <= 0.051]
                    res.append({"row": k, "task_idx": j, "value": x, "fits_denominators": sorted({n for n, _ in cands})})
        return res
    out["T12_not_on_24_grid"] = grid_report(T12)
    out["T16_not_on_24_grid"] = grid_report(T16)
    out["T5_simvla_not_on_24_grid"] = grid_report({"SimVLA": T5["SimVLA"], "X-VLA": T5["X-VLA"]})
    R["V4"] = out


def tiers():
    """티어별 Δ (기본 대비 하락, 퍼센트포인트). TD = {shuffle off, norm off, VLM LR 1.0}, TC = {H}, AR = {small, AdaLN, cross, backbone, objective}."""
    def d_lib(tab, key):
        return round(tab["default"][4] - tab[key][4], 1)
    def d_cal(tab, key):  # 길이 단위, 상대 %, 5 대비 pp
        a, b = tab["default"][1], tab[key][1]
        return {"len": round(a - b, 2), "rel_pct": round(100 * (a - b) / a, 1), "pp_of_5": round(20 * (a - b), 1)}
    def d_avg(tab, key):
        return round(tab["default"][1] - tab[key][1], 1)
    res = {}
    for name, tab, keys in (("LIBERO_main", T7, None), ("LIBERO_small_base", T15, None), ("LIBERO_florence_base", T18, None)):
        res[name] = {
            "TD": {k: d_lib(tab, k) for k in ("shuffle off", "norm off", "VLM LR 1.0")},
            "TC": {k: d_lib(tab, k) for k in ("H=20", "H=30")},
            "OPT_other": {k: d_lib(tab, k) for k in ("lr 5e-5", "lr 1e-4", "lr 5e-4", "warmup 1000", "cosine")},
            "AR": {k: d_lib(tab, k) for k in tab if k in ("small head", "AdaLN", "cross-attn", "Florence-2", "DDPM", "MSE")},
        }
    res["WidowX_main"] = {
        "TD": {k: d_avg(T12, k) for k in ("shuffle off", "norm off", "VLM LR 1.0")}, "TC": {"H=10": d_avg(T12, "H=10")},
        "OPT_other": {k: d_avg(T12, k) for k in ("lr 5e-5", "warmup 1000", "cosine")}, "AR": {"small head": d_avg(T12, "small head")}}
    res["Google_main"] = {
        "TD": {k: d_avg(T13, k) for k in ("shuffle off", "norm off", "VLM LR 1.0")}, "TC": {"H=10": d_avg(T13, "H=10")},
        "OPT_other": {k: d_avg(T13, k) for k in ("lr 5e-5", "warmup 1000", "cosine")}, "AR": {"small head": d_avg(T13, "small head")}}
    res["CALVIN_main"] = {
        "TD": {k: d_cal(T11, k) for k in ("shuffle off", "norm off", "VLM LR 1.0")}, "TC": {"H=10": d_cal(T11, "H=10")},
        "OPT_other": {k: d_cal(T11, k) for k in ("lr 5e-5", "warmup 1000", "no cosine")}, "AR": {"small head": d_cal(T11, "small head")}}
    res["WidowX_small_base"] = {
        "TD": {k: round(T16["default"][1] - T16[k][1], 1) for k in ("shuffle off", "norm off", "VLM LR 1.0")},
        "TC": {"H=10": round(T16["default"][1] - T16["H=10"][1], 1)},
        "OPT_other": {k: round(T16["default"][1] - T16[k][1], 1) for k in ("lr 5e-5", "warmup 1000", "cosine")}}
    res["CALVIN_small_base"] = {
        "TD": {k: d_cal(T17, k) for k in ("shuffle off", "norm off", "VLM LR 1.0")}, "TC": {"H=10": d_cal(T17, "H=10")},
        "OPT_other": {k: d_cal(T17, k) for k in ("lr 5e-5", "warmup 1000", "no cosine")}}
    res["AR_head_LIBERO"] = {
        "TD": {k: d_lib(T19, k) for k in ("shuffle off", "lr 5e-4", "VLM LR 1.0")}, "TC": {k: d_lib(T19, k) for k in ("H=20", "H=30")},
        "OPT_other": {k: d_lib(T19, k) for k in ("lr 5e-5", "lr 1e-4", "warmup 1000", "no cosine")}, "AR": {"small head": d_lib(T19, "small head")}}
    # 벤치마크별 티어 최댓값과 순서
    summary = {}
    for k, v in res.items():
        def mx(d):
            vals = [x["pp_of_5"] if isinstance(x, dict) else x for x in d.values()]
            return max(vals) if vals else None
        td, tc, ar = mx(v["TD"]), mx(v["TC"]), mx(v.get("AR", {})) if v.get("AR") else None
        summary[k] = {"TD_max": td, "TC_max": tc, "AR_max": ar, "OPT_other_max": mx(v["OPT_other"]),
                      "order_TD>TC": td > tc, "order_TC>AR": (tc > ar) if ar is not None else None,
                      "ratio_TD_over_TC": round(td / tc, 2)}
    R["V5_tiers"] = {"detail": res, "summary": summary}
    # 본문 범위 54-94 / 11-43 / 0.6-15.6 대조
    td_vals = {"LIBERO": max(res["LIBERO_main"]["TD"].values()), "LIBERO_vlmlr": res["LIBERO_main"]["TD"]["VLM LR 1.0"],
               "WidowX": max(res["WidowX_main"]["TD"].values()), "Google": max(res["Google_main"]["TD"].values())}
    tc_vals = {"LIBERO": res["LIBERO_main"]["TC"]["H=30"], "WidowX": res["WidowX_main"]["TC"]["H=10"],
               "Google": res["Google_main"]["TC"]["H=10"], "CALVIN_pp_of_5": res["CALVIN_main"]["TC"]["H=10"]["pp_of_5"]}
    ar_vals = {"LIBERO_min": min(res["LIBERO_main"]["AR"].values()), "LIBERO_max": max(res["LIBERO_main"]["AR"].values()),
               "WidowX": res["WidowX_main"]["AR"]["small head"], "Google": res["Google_main"]["AR"]["small head"],
               "CALVIN_pp_of_5": res["CALVIN_main"]["AR"]["small head"]["pp_of_5"]}
    R["V5_claimed_ranges"] = {"claim_TD": "54-94", "claim_TC": "11-43", "claim_AR": "0.6-15.6",
                              "TD_by_benchmark_max": td_vals, "TC_by_benchmark_max": tc_vals, "AR_by_benchmark": ar_vals}
    # 작은 헤드 기준 CALVIN: LR 5e-5 가 큰 헤드 기본과 같은 점수
    R["V5_head_gap_calvin"] = {"large_default": T11["default"][1], "small_default": T17["default"][1], "small_lr5e-5": T17["lr 5e-5"][1],
                               "small_no_cosine": T17["no cosine"][1]}
    R["V5_head_gap_widowx"] = {"large_default": T12["default"][1], "small_default": T16["default"][1], "small_lr5e-5": T16["lr 5e-5"][1]}


def v6_seeds():
    out = {"avg_of_means_bad": [], "std_lower_bound_violation": [], "seed0_infeasible": []}
    seed0 = {k: T7[k][:5] for k in T24}
    def tri_feasible(x0, m, s, step, tol_m=0.05, tol_s=0.05):
        """x0를 포함하는 세 값(step 격자, 0..100)이 반올림 평균 m, 반올림 표준편차 s에 맞는가."""
        grid = np.arange(0, 100 + step / 2, step)
        B, C = np.meshgrid(grid, grid, indexing="ij")
        mean = (x0 + B + C) / 3
        sd = np.sqrt(((x0 - mean) ** 2 + (B - mean) ** 2 + (C - mean) ** 2) / 2)
        ok = (np.abs(mean - m) <= tol_m + 1e-9) & (np.abs(sd - s) <= tol_s + 1e-9)
        return bool(ok.any())
    rows = []
    for k, cells in T24.items():
        means = [c[0] for c in cells[:4]]
        calc = avg(means)
        if abs(calc - cells[4][0]) > 0.051:
            out["avg_of_means_bad"].append(k)
        # 평균 열 표준편차의 하한: 합의 표준편차 >= max(0, 2*max_sigma - sum_sigma) (반올림 허용 0.05씩)
        sig = [c[1] for c in cells[:4]]
        lb = max(0.0, 2 * (max(sig) - 0.05) - sum(s + 0.05 for s in sig) + (max(sig) - 0.05) * 0) / 4
        lb = max(0.0, (2 * (max(sig) - 0.05) - sum(s + 0.05 for s in sig))) / 4
        listed = cells[4][1]
        viol = listed + 0.05 < lb - 1e-9
        rows.append({"row": k, "listed_avg_std": listed, "lower_bound": round(lb, 2), "violation": viol})
        if viol:
            out["std_lower_bound_violation"].append({"row": k, "listed": listed, "lower_bound": round(lb, 2)})
        # 시드 0 값(표 7)이 세 시드 중 하나라는 가정에서 양립성 (스위트 열: 0.2 격자)
        for j, nm in enumerate(["Spatial", "Object", "Goal", "Long"]):
            x0 = seed0[k][j]
            m, s = cells[j]
            if not tri_feasible(x0, m, s, 0.2):
                out["seed0_infeasible"].append({"row": k, "suite": nm, "table7": x0, "mean": m, "std": s})
        # 평균 열: 시드 0 평균은 네 스위트 평균(0.05 격자)
        x0avg = avg(seed0[k][:4])
        m, s = cells[4]
        if not tri_feasible(x0avg, m, s, 0.05, tol_m=0.05, tol_s=0.05):
            out["seed0_infeasible"].append({"row": k, "suite": "Avg", "table7": round(x0avg, 3), "mean": m, "std": s})
    out["rows"] = rows
    # 세 시드 평균과 표 7(시드 0, 최고 체크포인트) 차이
    diffs = {k: round(T7[k][4] - T24[k][4][0], 2) for k in T24}
    out["table7_minus_3seed_mean_avg"] = diffs
    out["mean_diff_over_rows"] = round(avg(list(diffs.values())), 3)
    out["n_rows_table7_ge_mean"] = sum(1 for v in diffs.values() if v >= 0)
    # X-VLA 표 20
    out["xvla_avg_of_means"] = round(avg([c[0] for c in T20_XVLA[:4]]), 3)
    R["V6"] = out


def v7_duplicates():
    dup = []
    tabs = {"T7": T7, "T15": T15, "T18": T18, "T19": T19}
    entries = [(t, k, v[:4]) for t, d in tabs.items() for k, v in d.items()]
    for (t1, k1, v1), (t2, k2, v2) in itertools.combinations(entries, 2):
        same = sum(1 for a, b in zip(v1, v2) if a == b)
        if same == 4 and t1 == t2 and k1 != k2 and not (v1 == [0.0] * 4):
            dup.append({"table": t1, "rows": [k1, k2], "cells": v1, "same_cells": 4})
        elif same >= 3 and t1 != t2 and not (set(v1) == {0.0}):
            dup.append({"tables": [t1, t2], "rows": [k1, k2], "cells_a": v1, "cells_b": v2, "same_cells": same})
        elif same >= 3 and t1 == t2 and k1 != k2 and not (set(v1) == {0.0}):
            dup.append({"table": t1, "rows": [k1, k2], "cells_a": v1, "cells_b": v2, "same_cells": same})
    R["V7"] = dup


def v8_text_numbers():
    d = {}
    d["vlmlr_deltas_default_small_florence"] = [round(T7["default"][4] - T7["VLM LR 1.0"][4], 1),
                                                 round(T15["default"][4] - T15["VLM LR 1.0"][4], 1),
                                                 round(T18["default"][4] - T18["VLM LR 1.0"][4], 1)]
    d["shuffle_deltas_default_small_florence"] = [round(T7["default"][4] - T7["shuffle off"][4], 1),
                                                   round(T15["default"][4] - T15["shuffle off"][4], 1),
                                                   round(T18["default"][4] - T18["shuffle off"][4], 1)]
    d["H30_deltas_default_small_florence"] = [round(T7["default"][4] - T7["H=30"][4], 1), round(T15["default"][4] - T15["H=30"][4], 1),
                                               round(T18["default"][4] - T18["H=30"][4], 1)]
    d["calvin_small_ratio_TDmax_over_TCmax"] = round(max(T17["default"][1] - T17["shuffle off"][1], T17["default"][1] - T17["VLM LR 1.0"][1]) /
                                                      (T17["default"][1] - T17["H=10"][1]), 2)
    d["widowx_small_ratio"] = round(max(T16["default"][1] - T16["VLM LR 1.0"][1], T16["default"][1] - T16["shuffle off"][1],
                                         T16["default"][1] - T16["norm off"][1]) / (T16["default"][1] - T16["H=10"][1]), 2)
    d["h3_deltas_3seed"] = {k: round(T24["default"][4][0] - T24[k][4][0], 1)
                            for k in ("small head", "Florence-2", "AdaLN", "cross-attn", "DDPM", "MSE", "shuffle off", "VLM LR 1.0")}
    d["table25"] = {"Florence-2": round(98.6 - 97.7, 1), "Qwen3-VL-2B": round(98.6 - 97.1, 1), "qwen_avg": avg([99.0, 98.2, 96.6, 94.4])}
    d["ar_head"] = {"default_minus_continuous": round(98.6 - 95.4, 1), "largest_TC_drop": round(95.4 - 90.4, 1),
                    "largest_AR_drop": round(95.4 - 92.5, 1), "no_cosine_drop": round(95.4 - 79.2, 1),
                    "no_cosine_drop_vs_TC": "no cosine (-16.2) exceeds H=30 (-5.0) and is not in the text's TD list"}
    R["V8"] = d


def v9_significance():
    out = {}
    # (a) LIBERO: SimVLA 3-seed 대 X-VLA 3-seed (표 20, 평균 열)
    t = stats.ttest_ind_from_stats(98.1, 0.5, 3, 97.5, 0.4, 3, equal_var=False)
    out["libero_3seed_welch_avg"] = {"simvla": "98.1+-0.5", "xvla": "97.5+-0.4", "t": round(t.statistic, 3), "p": round(t.pvalue, 3)}
    # 스위트별
    suite = {}
    for j, nm in enumerate(["Spatial", "Object", "Goal", "Long"]):
        s, x = T24["default"][j], T20_XVLA[j]
        tt = stats.ttest_ind_from_stats(s[0], s[1], 3, x[0], x[1], 3, equal_var=False)
        suite[nm] = {"simvla": s, "xvla": x, "p": round(tt.pvalue, 3)}
    out["libero_3seed_welch_suites"] = suite
    # (b) 단일 값(표 2)의 이항 구간: 2000 에피소드 가정
    n = 2000
    for nm, p in (("simvla_98.6", 0.986), ("xvla_98.1_reported", 0.981), ("simvla_3seed_98.1", 0.981)):
        k = round(p * n)
        lo, hi = stats.beta.ppf(0.025, k, n - k + 1), stats.beta.ppf(0.975, k + 1, n - k)
        out.setdefault("binom_2000", {})[nm] = {"k": k, "wilson_like_cp95": [round(100 * lo, 2), round(100 * hi, 2)]}
    a, b = 1972, 1962
    out["fisher_986_vs_981_n2000"] = round(stats.fisher_exact([[a, n - a], [b, n - b]])[1], 3)
    # (c) CALVIN: 3-seed SR 합으로 평균 길이, X-VLA 4.43 / VLA-Adapter 4.42 (단일 값)
    out["calvin_3seed_len_from_SR"] = round(sum(T23_CALVIN_3SEED[0]) / 100, 3)
    out["calvin_single_run_len"] = 4.47
    # (d) 실로봇 SimVLA 대 pi0.5, 그림 3 판독 (n = 50 가정)
    tasks = ["Store Dolls", "Arrange Egg", "Put Flower", "Put Pen", "Wipe Desktop", "Fold Clothes", "Pick Garbage", "Open Drawer"]
    sim = [84.8, 78.1, 51.8, 55.9, 83.0, 10.9, 81.9, 88.0]
    pi = [79.9, 83.9, 46.8, 62.0, 79.0, 8.8, 74.9, 81.0]
    n50 = 50
    rows = []
    for t_, s_, p_ in zip(tasks, sim, pi):
        ks, kp = int(math.floor(s_ * n50 / 100 + 0.5)), int(math.floor(p_ * n50 / 100 + 0.5))
        pv = stats.fisher_exact([[ks, n50 - ks], [kp, n50 - kp]])[1]
        rows.append({"task": t_, "simvla_read": s_, "pi05_read": p_, "k_simvla": ks, "k_pi05": kp, "fisher_p": round(pv, 3)})
    out["real_robot_rows"] = rows
    ks_all, kp_all = sum(r["k_simvla"] for r in rows), sum(r["k_pi05"] for r in rows)
    out["real_robot_pooled"] = {"simvla": f"{ks_all}/400", "pi05": f"{kp_all}/400",
                                "fisher_p": round(stats.fisher_exact([[ks_all, 400 - ks_all], [kp_all, 400 - kp_all]])[1], 3),
                                "mean_diff_pp": round(avg(sim) - avg(pi), 2)}
    diffs = np.array(sim) - np.array(pi)
    tt = stats.ttest_rel(sim, pi)
    out["real_robot_paired"] = {"mean_diff": round(float(diffs.mean()), 2), "t_p": round(float(tt.pvalue), 3),
                                "wins": int((diffs > 0).sum()), "n": 8, "sign_test_p": round(float(stats.binomtest(int((diffs > 0).sum()), 8, 0.5).pvalue), 3),
                                "read_error_note": "막대 높이는 픽셀에서 읽었고 오차는 약 +-1 pp. 50회 가정의 정수 격자(2 pp)에 맞추려고 가장 가까운 정수 횟수로 반올림"}
    # 검출 한계: n = 50 대 50에서 80% 검정력의 최소 차이 (p = 0.8 근방)
    def mde(p0, n_, alpha=0.05, power=0.8):
        za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
        d = 0.0
        for d in np.arange(0.01, 0.6, 0.005):
            p1 = min(p0 + d, 0.999)
            pb = (p0 + p1) / 2
            se0 = math.sqrt(2 * pb * (1 - pb) / n_)
            se1 = math.sqrt(p0 * (1 - p0) / n_ + p1 * (1 - p1) / n_)
            if (d - za * se0) / se1 >= zb:
                return round(float(d), 3)
        return None
    out["mde_pp_n50_p0.8"] = mde(0.8, 50)
    out["mde_pp_n400_p0.65"] = mde(0.65, 400)
    R["V9"] = out


def v10_memory():
    size_bytes = 3_245_529_028  # HF API 메타데이터: model.safetensors 크기 (fp32)
    params = size_bytes / 4
    def head_params(h, depth, vlm=576, dim_a=7, dim_p=8, dim_t=32, L=512):
        per = (3 * h * h + 3 * h) + (h * h + h) + (h * 4 * h + 4 * h) + (4 * h * h + h) + 4 * h
        return depth * per + vlm * h + h + L * h + 2 * h + (dim_a + dim_p + dim_t) * h + h + h * dim_a + dim_a
    big, small = head_params(1024, 24), head_params(768, 12)
    out = {"ckpt_params_M_from_file_size": round(params / 1e6, 1), "head_large_M": round(big / 1e6, 1), "head_small_M": round(small / 1e6, 1),
           "vlm_M_by_difference": round((params - big) / 1e6, 1)}
    for nm, bpp in (("fp32 weights+grads+AdamW(fp32) = 16 B/param", 16), ("bf16 weights+grads, AdamW fp32 = 12 B/param", 12),
                    ("bf16 weights+grads+AdamW bf16 = 8 B/param", 8)):
        out[nm] = {"GB": round(params * bpp / 1e9, 2), "GiB": round(params * bpp / 2 ** 30, 2)}
    out["paper_table1_vram_GB"] = 9.3
    out["note"] = "활성화·CUDA 문맥·VLM 입력 메모리는 제외한 하한. 공개 코드는 VLM을 float32로 불러 학습하고 DDP(복제)라 16 B/param 경우에 해당(정적 읽기)."
    # 한 샘플의 연산량 어림 (V12): SigLIP 약 93M x 이미지 2장 x 576 패치, 언어 모델 약 360M x (72 이미지 + 50 언어) 토큰, 헤드 303M x (10+72+50) 토큰
    vis = 2 * 93e6 * 576 * 2
    lm = 2 * 360e6 * (72 + 50)
    hd = 2 * big * (10 + 72 + 50)
    fwd = vis + lm + hd
    per_sample = 3 * fwd  # 순전파 + 역전파 = 약 3배
    samples = 150_000 * 256
    out["flops"] = {"fwd_GFLOP_per_sample": round(fwd / 1e9, 1), "train_TFLOP_per_sample": round(per_sample / 1e12, 2),
                    "total_samples": samples, "total_EFLOP": round(per_sample * samples / 1e18, 1),
                    "days_at_3_TFLOPS": round(per_sample * samples / 3e12 / 86400, 0), "days_at_6_TFLOPS": round(per_sample * samples / 6e12 / 86400, 0),
                    "assumption": "SigLIP 93M(이미지 576 패치 x 2장), 언어 모델 360M, 토큰 수 72+50은 코드 읽기(384 px, 시점 2, 언어 최대 50), 유효 처리량 3–6 TFLOPS는 가정(미측정)"}
    R["V10"] = out


def v11_versions():
    R["V11"] = {
        "Google_robot_SimVLA": {"v1": {"pick": 87.4, "move": 65.2, "open": 75.9, "avg": 76.1}, "v2_v3": {"pick": 82.3, "move": 81.0, "open": 67.7, "avg": 77.0}},
        "WidowX_SimVLA_per_task": {"v1": {"spoon": 100.0, "carrot": 91.7, "stack": 91.7, "eggplant": 100.0, "avg": 95.8},
                                    "v2_v3": {"spoon": 100.0, "carrot": 100.0, "stack": 91.7, "eggplant": 91.7, "avg": 95.8}},
        "LIBERO_default_row_Spatial": {"v1_table6": 99.4, "v1_table2": 99.6, "v2_v3_table7_and_2": 99.6},
        "LIBERO_shuffle_off_avg": {"v1_listed": 9.9, "cells": [6.2, 0.0, 13.6, 0.0], "calc": round(avg([6.2, 0.0, 13.6, 0.0]), 2), "v2_v3": 5.0},
        "WidowX_baseline_avgs_v1_vs_v2": {"RT-1-X": (6.3, 1.1), "Octo-Base": (31.3, 16.0), "OpenVLA": (7.8, 1.0), "OpenVLA-OFT": (39.6, 15.6)},
    }
    chk = {}
    for k, (vals, v2_avg) in {"RT-1-X": ((0.0, 4.2, 0.0, 0.0), 1.1), "Octo-Base": ((12.5, 8.3, 0.0, 43.1), 16.0),
                              "OpenVLA": ((0.0, 0.0, 0.0, 4.1), 1.0), "OpenVLA-OFT": ((12.5, 4.2, 8.3, 37.5), 15.6)}.items():
        chk[k] = round(avg(vals), 2)
    R["V11"]["WidowX_baseline_calc_avg"] = chk


def main():
    v1_table2()
    v2_table3()
    v3_calvin()
    v4_avgs()
    tiers()
    v6_seeds()
    v7_duplicates()
    v8_text_numbers()
    v9_significance()
    v10_memory()
    v11_versions()
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    # 요약 출력
    print("V1 bad avg rows:", R["V1"]["rows_bad_avg"], "| simvla counts", R["V1"]["simvla_counts_of_500"])
    print("V2:", R["V2"]["sem_first_all_suites"], R["V2"]["cells_vs_pi05"])
    print("V3 not ok:", [(r["table"], r["row"], r["listed"], r["calc"]) for r in R["V3"] if not r["ok"]])
    for t in ("T5", "T6", "T12", "T16", "T13", "T7", "T15", "T18", "T19"):
        print(t, "bad avg:", R["V4"][t]["bad"], "grid:", R["V4"][t].get("bad_grid"))
    print("T12 off-grid:", R["V4"]["T12_not_on_24_grid"])
    print("T16 off-grid:", R["V4"]["T16_not_on_24_grid"])
    print("tier summary:")
    for k, v in R["V5_tiers"]["summary"].items():
        print("  ", k, v)
    print("claimed ranges:", R["V5_claimed_ranges"])
    print("V6:", {k: v for k, v in R["V6"].items() if k not in ("rows",)})
    print("V7:", R["V7"])
    print("V8:", R["V8"])
    print("V9:", json.dumps(R["V9"], ensure_ascii=False))
    print("V10:", R["V10"])


if __name__ == "__main__":
    main()
