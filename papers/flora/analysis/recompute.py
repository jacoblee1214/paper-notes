"""FLORA (arXiv:2610.31779 v1) 표·본문 수치 재계산.

입력은 모두 논문 v1에서 옮겨 적은 값이다(표 1–6, 8, 9, 그림 2–4, 부록 C·D). 표·그림 번호는 v1 기준.
  V1  표 2·3·8·9의 평균 열을 하위 집합 값으로 다시 계산 (부록 B.3·B.5의 반올림 규칙)
  V2  표 1·그림 3·그림 4와 부록 표 2·3·4·5·8·9의 같은 칸 비교
  V3  본문 서술의 차이·비율·순위 서술 재계산
  V4  초록 주장의 범위: 표 1 행마다 Flora의 순위, GPT-6 Astra와의 행 수 비교
  V5  비용 식 (9)와 "약 125배", 가정별 민감도
  V6  처리량 식 (11)과 "GB300 512장으로 하루 20만 시간"
  V7  DenseRewardBench: 실패 재현율의 정수 가능성, 실패 라벨 정밀도 상한, 혼동 행렬 가능 영역
  V8  RubricBench: GPT-6 Astra 40편 값 3.6과 응답한 39편 값 3.7의 관계
  V9  비용 표본의 작업량 가정(창 660, 캡션 890) 점검
  V10 DenseRewardBench 창 508개와 시간 단계 4,861개
실행: python3 analysis/recompute.py  → analysis/recompute_results.json  (numpy, scipy, 수 초)
"""
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"


def half_up(x, nd=1):
    return float(Decimal(repr(x)).quantize(Decimal(10) ** -nd, rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------- 표 옮겨 적기 (v1)
# 표 2 WGO-Bench: (HomER, DROID, Galaxea, Avg) × (분할 F1@0.75, 골드 창 정확도, 결합 F1@0.75)
T2 = {
    "GPT-6 Astra": [(25.2, 65.5, 47.2, 46.0), (64.0, 82.0, 86.2, 77.4), (19.3, 54.5, 43.1, 39.0)],
    "GPT-5.6 Sol": [(23.5, 44.0, 33.5, 33.7), (48.7, 62.7, 58.5, 56.6), (16.9, 33.6, 23.4, 24.6)],
    "GPT-5.6 Luna": [(20.6, 32.3, 37.8, 30.2), (46.8, 55.3, 57.7, 53.3), (13.3, 22.3, 24.0, 19.9)],
    "Gemini 3.8 Flash": [(23.9, 30.8, 24.5, 26.4), (63.0, 70.0, 79.7, 70.9), (20.6, 23.7, 20.9, 21.7)],
    "Gemini 3.1 Pro": [(12.0, 27.0, 38.1, 25.7), (57.7, 58.7, 56.9, 57.8), (7.5, 14.9, 29.4, 17.3)],
    "Claude Opus 5": [(10.6, 38.8, 27.2, 25.5), (45.1, 50.0, 52.8, 49.3), (7.4, 20.1, 18.7, 15.4)],
    "Claude Sonnet 5": [(3.2, 29.5, 29.6, 20.8), (36.8, 31.3, 37.4, 35.2), (2.6, 10.9, 19.4, 11.0)],
    "Qwen3.5-27B": [(12.7, 28.8, 25.7, 22.4), (42.3, 39.3, 49.6, 43.7), (5.4, 15.8, 20.0, 13.7)],
    "Qwen3.5-397B-A17B": [(10.5, 28.7, 19.4, 19.5), (47.0, 44.7, 46.3, 46.0), (8.2, 14.0, 11.5, 11.2)],
    "Kimi K3": [(18.9, 28.2, 31.1, 26.1), (44.0, 57.3, 50.4, 50.6), (12.7, 17.9, 19.6, 16.7)],
    "Flora": [(23.9, 56.1, 70.8, 50.3), (64.0, 55.3, 74.8, 64.7), (17.9, 32.5, 53.1, 34.5)],
}
# 표 3 DenseCaptionBench: (Human, Grip., Dex., Robot Avg) × (분할 F1@0.5, 오라클 캡션 점 품질, 결합 점 F1@0.5)
T3 = {
    "GPT-6 Astra": [(44.2, 70.7, 73.1, 71.9), (60.3, 79.6, 80.8, 80.2), (29.7, 57.7, 58.1, 57.9)],
    "GPT-5.6 Sol": [(32.6, 32.4, 59.2, 45.8), (36.4, 68.8, 70.3, 69.6), (14.6, 22.8, 44.3, 33.6)],
    "GPT-5.6 Luna": [(21.4, 23.8, 51.9, 37.9), (28.5, 54.2, 52.1, 53.2), (8.1, 13.7, 31.5, 22.6)],
    "Gemini 3.8 Flash": [(33.5, 33.7, 57.9, 45.8), (46.7, 64.4, 67.5, 66.0), (17.7, 22.6, 41.7, 32.2)],
    "Gemini 3.1 Pro": [(20.7, 29.0, 43.3, 36.2), (39.1, 44.7, 48.0, 46.4), (9.3, 11.5, 21.1, 16.3)],
    "Claude Opus 5": [(22.7, 42.5, 49.2, 45.9), (31.0, 50.0, 49.3, 49.7), (8.2, 23.2, 24.0, 23.6)],
    "Claude Sonnet 5": [(13.8, 33.6, 42.1, 37.9), (23.0, 31.9, 40.4, 36.2), (4.4, 13.1, 17.8, 15.5)],
    "Qwen3.5-27B": [(13.3, 21.5, 54.8, 38.2), (29.3, 44.2, 47.4, 45.8), (5.3, 11.0, 27.7, 19.4)],
    "Qwen3.5-397B-A17B": [(19.6, 26.3, 47.6, 37.0), (29.1, 46.2, 52.7, 49.5), (7.8, 13.9, 25.7, 19.8)],
    "Kimi K3": [(21.1, 28.7, 53.6, 41.2), (30.3, 45.6, 50.3, 48.0), (7.9, 15.0, 29.4, 22.2)],
    "Flora": [(54.6, 71.0, 62.7, 66.9), (66.5, 74.3, 73.1, 73.7), (37.4, 52.6, 49.4, 51.0)],
}
# 표 8 (Gemini 3.5 Flash 공통 백본)과 표 9 (Gemini 3.8 Flash): 표 2와 같은 열 구성
T8 = {
    "Common pipeline": [(13.2, 28.6, 34.0, 25.3), (55.7, 56.7, 59.3, 57.2), (10.7, 19.7, 26.4, 18.9)],
    "Refiner": [(22.0, 31.4, 46.9, 33.4), (57.7, 65.3, 69.9, 64.3), (15.8, 26.5, 39.4, 27.2)],
    "LeRobot annotate": [(14.2, 28.3, 31.0, 24.5), (47.9, 34.7, 41.5, 41.4), (8.0, 20.3, 22.9, 17.1)],
    "Pegasus 1.5": [(10.7, 44.8, 28.1, 27.9), (48.1, 52.7, 49.6, 50.1), (8.8, 34.0, 27.1, 23.3)],
    "Flora": [(23.9, 56.1, 70.8, 50.3), (64.0, 55.3, 74.8, 64.7), (17.9, 32.5, 53.1, 34.5)],
}
T9 = {
    "Common pipeline (G3.8)": [(23.9, 30.8, 24.5, 26.4), (63.0, 70.0, 79.7, 70.9), (20.6, 23.7, 20.9, 21.7)],
    "Refiner (G3.8)": [(26.3, 48.2, 51.5, 42.0), (60.0, 72.7, 88.6, 73.8), (20.7, 41.0, 47.6, 36.4)],
    "LeRobot annotate (G3.8)": [(18.7, 35.2, 48.9, 34.3), (58.7, 49.3, 52.0, 53.3), (14.1, 28.7, 40.9, 27.9)],
    "Flora (API, G3.8)": [(12.3, 18.1, 33.1, 21.2), (56.6, 72.7, 87.0, 72.1), (9.9, 13.2, 26.1, 16.4)],
    "Pegasus 1.5": [(10.7, 44.8, 28.1, 27.9), (48.1, 52.7, 49.6, 50.1), (8.8, 34.0, 27.1, 23.3)],
    "Flora": [(23.9, 56.1, 70.8, 50.3), (64.0, 55.3, 74.8, 64.7), (17.9, 32.5, 53.1, 34.5)],
}
# 표 4: (RoboReward MAE ↓, Robometer OOD Kendall ↑, ID VOC ↑, OOD VOC ↑). None은 표의 "—"
T4 = {
    "GPT-6 Astra": (55.4, 82.3, 98.9, 99.7), "GPT-5.6 Sol": (78.0, 64.2, 97.1, 99.3),
    "GPT-5.6 Luna": (77.9, 59.3, 95.7, 98.7), "Gemini 3.8 Flash": (83.3, 63.3, 96.9, 98.6),
    "Gemini 3.1 Pro": (99.6, 57.2, 85.3, 96.8), "Claude Opus 5": (88.2, 63.1, 91.8, 98.6),
    "Claude Sonnet 5": (96.6, 48.3, 86.1, 89.7), "Qwen3.5-27B": (84.8, 53.4, 91.4, 94.1),
    "Qwen3.5-397B-A17B": (87.1, 48.8, 91.5, 97.1), "Kimi K3": (68.2, 63.5, 97.2, 99.7),
    "RoboDopamine": (None, 45.0, 79.0, 80.0), "RynnValue": (None, 67.5, None, None),
    "LLM-as-a-Verifier": (72.0, None, None, None), "RoboReward": (66.5, 47.0, 82.0, 88.0),
    "Robometer": (75.0, 65.5, 92.0, 94.0), "Flora": (40.0, 72.0, 98.9, 99.6),
}
SPECIALIZED = ["RoboDopamine", "RynnValue", "LLM-as-a-Verifier", "RoboReward", "Robometer"]
# 표 5: (매크로 F1 ↑, 균형 정확도 ↑, 나쁜 행동 F1 ↑, 실패 재현율 ↑, 루브릭 L1 ↓)
T5 = {
    "GPT-6 Astra": (40.7, 44.1, 44.8, 0.0, 3.6), "GPT-5.6 Sol": (36.3, 37.8, 26.4, 1.0, 8.4),
    "GPT-5.6 Luna": (34.7, 34.9, 17.6, 2.3, 22.6), "Gemini 3.8 Flash": (38.8, 40.2, 31.2, 11.7, 32.6),
    "Gemini 3.1 Pro": (32.8, 33.2, 16.0, 3.0, 15.1), "Claude Opus 5": (33.9, 35.1, 22.9, 0.3, 17.1),
    "Claude Sonnet 5": (31.5, 32.4, 13.3, 0.3, 22.4), "Qwen3.5-27B": (30.8, 32.4, 7.7, 5.7, 15.4),
    "Qwen3.5-397B-A17B": (34.7, 39.2, 31.3, 3.3, 8.9), "Kimi K3": (31.2, 32.3, 17.6, 0.3, 15.6),
    "Flora": (46.2, 54.2, 47.7, 53.3, 6.5),
}
# 표 1 (요약표): 열 순서 Flora, Astra, Sol, Gemini 3.8 Flash, Opus 5, Kimi K3, Qwen3.5-397B
T1_COLS = ["Flora", "GPT-6 Astra", "GPT-5.6 Sol", "Gemini 3.8 Flash", "Claude Opus 5", "Kimi K3", "Qwen3.5-397B-A17B"]
T1 = [  # (묶음, 지표, 높을수록 좋음, 값들, 공개/내부 벤치마크)
    ("WGO-Bench", "Segmentation F1@0.75", True, (50.3, 46.0, 33.7, 26.4, 25.5, 26.1, 19.5), "공개"),
    ("WGO-Bench", "Gold-window accuracy", True, (64.7, 77.4, 56.6, 70.9, 49.3, 50.6, 46.0), "공개"),
    ("WGO-Bench", "Joint semantic F1@0.75", True, (34.5, 39.0, 24.6, 21.7, 15.4, 16.7, 11.2), "공개"),
    ("DenseCaptionBench Human100", "Segmentation F1@0.5", True, (54.6, 44.2, 32.6, 33.5, 22.7, 21.1, 19.6), "내부"),
    ("DenseCaptionBench Human100", "Caption point quality", True, (66.5, 60.3, 36.4, 46.7, 31.0, 30.3, 29.1), "내부"),
    ("DenseCaptionBench Human100", "Joint point F1@0.5", True, (37.4, 29.7, 14.6, 17.7, 8.2, 7.9, 7.8), "내부"),
    ("DenseCaptionBench Robot200", "Segmentation F1@0.5", True, (66.9, 71.9, 45.8, 45.8, 45.9, 41.2, 37.0), "내부"),
    ("DenseCaptionBench Robot200", "Caption point quality", True, (73.7, 80.2, 69.6, 66.0, 49.7, 48.0, 49.5), "내부"),
    ("DenseCaptionBench Robot200", "Joint point F1@0.5", True, (51.0, 57.9, 33.6, 32.2, 23.6, 22.2, 19.8), "내부"),
    ("RoboRewardBench", "MAE", False, (40.0, 55.4, 78.0, 83.3, 88.2, 68.2, 87.1), "공개"),
    ("RobometerBench", "OOD Kendall", True, (72.0, 82.3, 64.2, 63.3, 63.1, 63.5, 48.8), "공개"),
    ("RobometerBench", "ID VOC", True, (98.9, 98.9, 97.1, 96.9, 91.8, 97.2, 91.5), "공개"),
    ("RobometerBench", "OOD VOC", True, (99.6, 99.7, 99.3, 98.6, 98.6, 99.7, 97.1), "공개"),
    ("DenseRewardBench", "Macro F1", True, (46.2, 40.7, 36.3, 38.8, 33.9, 31.2, 34.7), "내부"),
    ("DenseRewardBench", "Balanced accuracy", True, (54.2, 44.1, 37.8, 40.2, 35.1, 32.3, 39.2), "내부"),
    ("DenseRewardBench", "Bad-action F1", True, (47.7, 44.8, 26.4, 31.2, 22.9, 17.6, 31.3), "내부"),
    ("DenseRewardBench", "Failure recall", True, (53.3, 0.0, 1.0, 11.7, 0.3, 0.3, 3.3), "내부"),
    ("RubricBench", "Pooled L1", False, (6.5, 3.6, 8.4, 32.6, 17.1, 15.6, 8.9), "내부"),
]
# 그림 3의 막대 값(본문 6개 패널)과 그림 4(파이프라인 평균)
FIG3 = {
    ("WGO-Bench", "Joint semantic F1@0.75"): {"GPT-6 Astra": 39.0, "Flora": 34.5, "GPT-5.6 Sol": 24.6, "Gemini 3.8 Flash": 21.7, "Kimi K3": 16.7},
    ("DenseCaptionBench Human100", "Joint point F1@0.5"): {"Flora": 37.4, "GPT-6 Astra": 29.7, "Gemini 3.8 Flash": 17.7, "GPT-5.6 Sol": 14.6, "Kimi K3": 7.9},
    ("DenseCaptionBench Robot200", "Joint point F1@0.5"): {"GPT-6 Astra": 57.9, "Flora": 51.0, "GPT-5.6 Sol": 33.6, "Gemini 3.8 Flash": 32.2, "Kimi K3": 22.2},
    ("RoboRewardBench", "MAE"): {"Flora": 40.0, "GPT-6 Astra": 55.4, "Kimi K3": 68.2, "GPT-5.6 Sol": 78.0, "Gemini 3.8 Flash": 83.3},
    ("DenseRewardBench", "Macro F1"): {"Flora": 46.2, "GPT-6 Astra": 40.7, "Gemini 3.8 Flash": 38.8, "GPT-5.6 Sol": 36.3, "Kimi K3": 31.2},
    ("RubricBench", "Pooled L1"): {"GPT-6 Astra": 3.6, "Flora": 6.5, "GPT-5.6 Sol": 8.4, "Kimi K3": 15.6, "Gemini 3.8 Flash": 32.6},
}
FIG4 = {"Flora": (50.3, 64.7, 34.5), "Refiner": (33.4, 64.3, 27.2), "Pegasus 1.5": (27.9, 50.1, 23.3),
        "Common pipeline": (25.3, 57.2, 18.9), "LeRobot annotate": (24.5, 41.4, 17.1)}
# 그림 2 (최대 추론 설정): 품질 %, 비용 $/원본 영상 시간
FIG2 = {"Flora": (57.1, 0.72), "GPT-6 Astra": (53.7, 88.49), "Claude Opus 5": (30.4, 41.70), "Gemini 3.8 Flash": (38.3, 8.48)}
# 표 6: DenseCaptionBench 구성 (편 수, 기준 구간 수)
T6 = {"Human": (100, 3220), "Grip": (100, 1266), "Dex": (100, 391)}


def v1_averages():
    """표 2·8·9는 세 하위 집합의 산술 평균(반올림된 하위 값 기준), 표 3의 Robot Avg는 Grip·Dex 평균(반올림 half-up)."""
    out = {"checked": 0, "mismatch": []}
    for name, table, kind in (("표 2", T2, 3), ("표 8", T8, 3), ("표 9", T9, 3), ("표 3", T3, 2)):
        for model, metrics in table.items():
            for mi, row in enumerate(metrics):
                parts = row[:3] if kind == 3 else row[1:3]
                calc = half_up(sum(parts) / len(parts))
                out["checked"] += 1
                if abs(calc - row[3]) > 1e-9:
                    out["mismatch"].append({"table": name, "model": model, "metric": mi, "reported": row[3], "calc": calc,
                                            "raw_mean": round(sum(parts) / len(parts), 4)})
    return out


def v2_cross_tables():
    rows = []
    t2avg = {m: tuple(r[3] for r in v) for m, v in T2.items()}
    t3h = {m: tuple(r[0] for r in v) for m, v in T3.items()}
    t3r = {m: tuple(r[3] for r in v) for m, v in T3.items()}
    src = {"WGO-Bench": lambda m, i: t2avg[m][i], "DenseCaptionBench Human100": lambda m, i: t3h[m][i],
           "DenseCaptionBench Robot200": lambda m, i: t3r[m][i]}
    metric_idx = {"Segmentation F1@0.75": 0, "Gold-window accuracy": 1, "Joint semantic F1@0.75": 2,
                  "Segmentation F1@0.5": 0, "Caption point quality": 1, "Joint point F1@0.5": 2}
    reward_idx = {"MAE": ("T4", 0), "OOD Kendall": ("T4", 1), "ID VOC": ("T4", 2), "OOD VOC": ("T4", 3),
                  "Macro F1": ("T5", 0), "Balanced accuracy": ("T5", 1), "Bad-action F1": ("T5", 2),
                  "Failure recall": ("T5", 3), "Pooled L1": ("T5", 4)}
    n = 0
    for group, metric, _, vals, _ in T1:
        for model, v in zip(T1_COLS, vals):
            if group in src:
                ref = src[group](model, metric_idx[metric])
            else:
                t, i = reward_idx[metric]
                ref = (T4 if t == "T4" else T5)[model][i]
            n += 1
            if ref != v:
                rows.append({"group": group, "metric": metric, "model": model, "table1": v, "appendix": ref})
    fig3_bad = []
    for (group, metric), d in FIG3.items():
        row = next(r for r in T1 if r[0] == group and r[1] == metric)
        for model, v in d.items():
            if row[3][T1_COLS.index(model)] != v:
                fig3_bad.append({"panel": f"{group} {metric}", "model": model, "fig3": v})
    fig4_bad = [m for m, v in FIG4.items() if tuple(r[3] for r in T8[m]) != v]
    t9_same = {"Pegasus 1.5": T9["Pegasus 1.5"] == T8["Pegasus 1.5"], "Flora": T9["Flora"] == T8["Flora"],
               "Common(G3.8) = 표 2 Gemini 3.8 Flash": T9["Common pipeline (G3.8)"] == T2["Gemini 3.8 Flash"]}
    return {"table1_cells_checked": n, "table1_mismatch": rows, "fig3_cells_checked": sum(len(d) for d in FIG3.values()),
            "fig3_mismatch": fig3_bad, "fig4_mismatch_vs_table8": fig4_bad, "table9_rows_equal": t9_same}


def v3_text_claims():
    f, a = T3["Flora"], T3["GPT-6 Astra"]
    refiner = T8["Refiner"]
    t4f, t4a = T4["Flora"], T4["GPT-6 Astra"]
    claims = {
        "Human joint F1 Flora - Astra (본문 7.7)": round(f[2][0] - a[2][0], 2),
        "WGO seg F1 Flora - Refiner (본문 16.9)": round(T8["Flora"][0][3] - refiner[0][3], 2),
        "WGO joint F1 Flora - Refiner (본문 7.3)": round(T8["Flora"][2][3] - refiner[2][3], 2),
        "RoboReward MAE 상대 감소 vs Astra (본문 27.8%)": round(100 * (t4a[0] - t4f[0]) / t4a[0], 2),
        "Refiner joint F1 G3.5→G3.8 (본문 27.2→36.4)": (T8["Refiner"][2][3], T9["Refiner (G3.8)"][2][3]),
    }

    def rank(table, metric_i, col_i, model, higher=True):
        vals = sorted(((v[metric_i][col_i], m) for m, v in table.items()), reverse=higher)
        return [m for _, m in vals].index(model) + 1

    claims["WGO 분할 F1 Flora 순위 (본문: 선두)"] = rank(T2, 0, 3, "Flora")
    claims["WGO 결합 F1 Flora 순위 (본문: Astra 다음)"] = rank(T2, 2, 3, "Flora")
    claims["WGO 캡션 정확도 Flora 순위 (본문: Astra, Gemini 3.8 Flash 아래)"] = rank(T2, 1, 3, "Flora")
    claims["Robot200 세 지표 Flora 순위 (본문: Astra 다음)"] = [rank(T3, i, 3, "Flora") for i in range(3)]
    claims["Human100 세 지표 Flora 순위 (본문: 셋 모두 선두)"] = [rank(T3, i, 0, "Flora") for i in range(3)]
    claims["Dex 분할 F1 Flora 순위"] = rank(T3, 0, 2, "Flora")
    dense_best = {name: max(T5, key=lambda m: T5[m][i]) for i, name in enumerate(["macro", "balanced", "bad_action", "failure"])}
    claims["DenseRewardBench 네 지표 최고 (본문: 모두 Flora)"] = dense_best
    claims["실패 재현율 기준선 최대 (본문: 11.7 이하)"] = max(v[3] for m, v in T5.items() if m != "Flora")
    better = sum(1 for m, v in T5.items() if m != "Flora" and v[4] > T5["Flora"][4])
    claims["RubricBench L1에서 Flora가 앞선 일반 모델 수 (본문: 10개 중 9)"] = f"{better}/{len(T5) - 1}"
    spec = {}
    for i, name in enumerate(["MAE", "OOD Kendall", "ID VOC", "OOD VOC"]):
        vals = [T4[m][i] for m in SPECIALIZED if T4[m][i] is not None]
        best = min(vals) if i == 0 else max(vals)
        spec[name] = {"best_specialized": best, "flora": T4["Flora"][i],
                      "flora_better": (T4["Flora"][i] < best) if i == 0 else (T4["Flora"][i] > best)}
    claims["표 4 전용 보상 모델 대비 (본문: 모두 넘음)"] = spec
    return claims


def v4_abstract_scope():
    rows, vs_astra = [], {"Flora": 0, "Astra": 0, "tie": 0}
    split = {"공개": {"Flora": 0, "Astra": 0, "tie": 0}, "내부": {"Flora": 0, "Astra": 0, "tie": 0}}
    best_excl_astra = 0
    for group, metric, higher, vals, kind in T1:
        d = dict(zip(T1_COLS, vals))
        best_val = (max if higher else min)(d.values())
        leaders = [m for m in d if d[m] == best_val]
        fa, aa = d["Flora"], d["GPT-6 Astra"]
        w = "tie" if fa == aa else ("Flora" if ((fa > aa) == higher) else "Astra")
        vs_astra[w] += 1
        split[kind][w] += 1
        others = {m: v for m, v in d.items() if m not in ("Flora", "GPT-6 Astra")}
        best_other = (max if higher else min)(others.values())
        beats = (fa > best_other) if higher else (fa < best_other)
        best_excl_astra += int(beats)
        rows.append({"group": group, "metric": metric, "kind": kind, "leaders": leaders, "flora": fa, "astra": aa,
                     "vs_astra": w, "best_other_non_astra": best_other, "flora_beats_all_non_astra": beats})
    full = {}
    for mi, name in enumerate(["Segmentation F1@0.75", "Gold-window accuracy", "Joint semantic F1@0.75"]):
        ahead = [m for m in T2 if T2[m][mi][3] > T2["Flora"][mi][3]]
        full[f"WGO {name}"] = {"rank": 1 + len(ahead), "ahead_of_flora": ahead}
    for i, name in enumerate(["MAE", "OOD Kendall", "ID VOC", "OOD VOC"]):
        vals = {m: v[i] for m, v in T4.items() if v[i] is not None}
        ahead = [m for m in vals if (vals[m] < vals["Flora"] if i == 0 else vals[m] > vals["Flora"])]
        ties = [m for m in vals if m != "Flora" and vals[m] == vals["Flora"]]
        full[f"표 4 {name}"] = {"rank": 1 + len(ahead), "ahead_of_flora": ahead, "tied": ties}
    return {"rows": rows, "flora_vs_astra_rows": vs_astra, "by_kind": split,
            "rows_flora_beats_all_non_astra": f"{best_excl_astra}/{len(T1)}", "full_table_ranks": full}


def v5_cost():
    N, H, g, p, S = 50, 4483.54 / 3600, 8, 10.0, 1.23495
    S_lo, S_hi, astra = 0.70804, 1.74862, 88.4922

    def cost(S_, p_=p):
        return p_ * g * N / (3600 * H * S_)

    c, c_lo, c_hi = cost(S), cost(S_hi), cost(S_lo)
    sens = {f"p={pp:g}": {"cost": round(cost(S, pp), 4), "ratio": round(astra / cost(S, pp), 1)} for pp in (5, 10, 15, 20)}
    return {
        "H_hours": round(H, 5), "cost_reference": round(c, 4), "cost_scenarios": [round(c_lo, 4), round(c_hi, 4)],
        "ratio_vs_astra": round(astra / c, 2), "ratio_scenario_range": [round(astra / c_hi, 1), round(astra / c_lo, 1)],
        "ratio_label_in_paper": 125, "label_over_calc_percent": round(100 * (125 / (astra / c) - 1), 1),
        "ratio_from_rounded_fig2": round(88.49 / 0.72, 1),
        "S_needed_for_exact_125x": round(p * g * N * 125 / (3600 * H * astra), 5),
        "gpu_price_sensitivity": sens,
        "api_cost_ratio_vs_flora_fig2": {m: round(v[1] / FIG2["Flora"][1], 1) for m, v in FIG2.items() if m != "Flora"},
        "quality_minus_astra_rounded": round(FIG2["Flora"][0] - FIG2["GPT-6 Astra"][0], 1),
        "unpriced_attempt_share": round(106 / 7062, 4),
    }


def v6_throughput():
    N, H, S, S_lo, S_hi = 50, 4483.54 / 3600, 1.23495, 0.70804, 1.74862
    per_rep = lambda s: 60 * H * s / N  # 원본 영상 시간/분, 8장 한 벌 (식 11, r = 1)
    reps = 512 // 8
    day = lambda s: per_rep(s) * 60 * 24 * reps
    S_for_200k = 200000 / (60 * 24 * reps) * N / (60 * H)
    return {
        "per_replica_h_per_min": round(per_rep(S), 4), "12_replicas_h_per_min": round(12 * per_rep(S), 2),
        "12_replicas_usd_per_min": round(96 * 10 / 60, 2),
        "512_gpus_h_per_day_reference": round(day(S)), "512_gpus_h_per_day_scenarios": [round(day(S_lo)), round(day(S_hi))],
        "claim_h_per_day": 200000, "claim_over_reference_percent": round(100 * (200000 / day(S) - 1), 1),
        "S_needed_for_200k": round(S_for_200k, 4), "S_reference": S, "S_scenarios": [S_lo, S_hi],
        "gpu_cost_per_day_512_at_10usd": 512 * 24 * 10, "cost_per_h_at_200k": round(512 * 24 * 10 / 200000, 4),
        "source_seconds_per_gpu_second_reference": round(per_rep(S) * 60 / 8, 2),
    }


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def v7_dense():
    n_norm, n_sub, n_fail = 3942, 619, 300
    total = n_norm + n_sub + n_fail
    feas = {m: [k for k in range(n_fail + 1) if half_up(100 * k / n_fail) == v[3]] for m, v in T5.items()}
    assert feas["Flora"] == [160], feas["Flora"]
    tp_f = 160
    # "about 11% of normal steps as failures"(부록 E): 10.5% 이상 11.5% 미만으로 둔다
    b_lo, b_hi = math.ceil(0.105 * n_norm), math.ceil(0.115 * n_norm) - 1
    bound = {"normal_to_failure_range": [b_lo, b_hi],
             "failure_precision_upper": [round(tp_f / (tp_f + b_hi), 4), round(tp_f / (tp_f + b_lo), 4)],
             "failure_base_rate": round(n_fail / total, 4)}
    # 혼동 행렬 가능 영역. 가정: '나쁜 행동 F1' = 정상 대 비정상(준최적+실패) 이진 F1 (논문에 정의 없음)
    # 변수 a=n→s, b=n→f, c=s→n, d=s→f, e=f→n (f→s = 140-e, f→f = 160)
    BA, MF, BF = (0.5415, 0.5425), (0.4615, 0.4625), (0.4765, 0.4775)
    cc = np.arange(0, n_sub + 1)[:, None] * np.ones((1, 141), dtype=int)
    ee = np.ones((n_sub + 1, 1), dtype=int) * np.arange(0, 141)[None, :]
    sols = []
    for b in range(b_lo, b_hi + 1):
        T = 919 - cc - ee
        a_lo = np.ceil(2 * T / BF[1] - 2 * T - b - cc - ee + 1e-9).astype(int)
        a_hi = np.floor(2 * T / BF[0] - 2 * T - b - cc - ee).astype(int)
        for k in range(0, 12):
            a = a_lo + k
            ok_a = (a <= a_hi) & (a >= 0) & (a <= n_norm - b)
            if not ok_a.any():
                continue
            r_n = (n_norm - a - b) / n_norm
            r_f = tp_f / n_fail
            ss_lo = np.ceil((3 * BA[0] - r_n - r_f) * n_sub - 1e-9).astype(int)
            ss_hi = np.floor((3 * BA[1] - r_n - r_f) * n_sub - 1e-9).astype(int)
            for j in range(0, 4):
                ss = ss_lo + j
                d = n_sub - cc - ss
                ok = ok_a & (ss <= ss_hi) & (ss >= 0) & (d >= 0)
                if not ok.any():
                    continue
                tp_n = n_norm - a - b
                f1_n = 2 * tp_n / (2 * tp_n + (cc + ee) + (a + b))
                fp_s = a + (140 - ee)
                f1_s = 2 * ss / np.maximum(1, 2 * ss + fp_s + (cc + d))
                f1_f = 2 * tp_f / (2 * tp_f + (b + d) + 140)
                mf = (f1_n + f1_s + f1_f) / 3
                ok &= (mf >= MF[0]) & (mf < MF[1])
                for ci, ei in zip(*np.nonzero(ok)):
                    sols.append((int(a[ci, ei]), b, int(ci), int(d[ci, ei]), int(ei)))
    out = {"failure_recall_feasible_k_of_300": feas, "precision_bound": bound,
           "assumption": "나쁜 행동 F1 = 정상 대 비정상 이진 F1, 정상→실패 비율 10.5–11.5%", "n_solutions": len(sols)}
    if sols:
        A, B, C, D, E = np.array(sols).T
        ss = n_sub - C - D
        out.update({
            "failure_precision_range": [round(float((tp_f / (tp_f + B + D)).min()), 4), round(float((tp_f / (tp_f + B + D)).max()), 4)],
            "predicted_failure_steps_range": [int((tp_f + B + D).min()), int((tp_f + B + D).max())],
            "suboptimal_recall_range": [round(float((ss / n_sub).min()), 4), round(float((ss / n_sub).max()), 4)],
            "suboptimal_precision_range": [round(float((ss / np.maximum(1, ss + A + 140 - E)).min()), 4),
                                           round(float((ss / np.maximum(1, ss + A + 140 - E)).max()), 4)],
            "normal_recall_range": [round(float(((n_norm - A - B) / n_norm).min()), 4), round(float(((n_norm - A - B) / n_norm).max()), 4)],
            "normal_to_suboptimal_share_range": [round(float((A / n_norm).min()), 4), round(float((A / n_norm).max()), 4)],
        })
    out["wilson_failure_recall_step_level"] = {m: wilson(feas[m][0], n_fail) for m in ("Flora", "Gemini 3.8 Flash", "Qwen3.5-27B")}
    out["fisher_flora_vs_gemini_step_level_p"] = float(stats.fisher_exact([[160, 140], [35, 265]])[1])
    out["note"] = "시간 단계는 40개 일화 안에서 서로 독립이 아니므로 단계 단위 구간과 검정은 불확실성을 작게 잡는다"
    return out


def v8_rubric():
    lo40, hi40, lo39, hi39 = 3.55, 3.65, 3.65, 3.75
    return {"unserved_episode_error_range_x100": [round(max(0.0, 40 * lo40 - 39 * hi39), 3), round(40 * hi40 - 39 * lo39, 3)],
            "zero_error_imputation_value": round(39 * 3.7 / 40, 4),
            "if_unserved_scored_error_25": round((39 * 3.7 + 25) / 40, 3),
            "note": "일화 평균이라고 보면, 응답하지 못한 1편이 더한 오차는 0 이상 3.65 미만이어야 40편 값 3.6이 나온다"}


def v9_workload():
    total_s, core = 4483.54, 12.0
    lb = total_s / core
    exp_refs = sum(n * T6[k][1] / T6[k][0] for k, n in (("Human", 20), ("Grip", 15), ("Dex", 15)))
    return {"mean_episode_s": round(total_s / 50, 2), "core_windows_bounds": [round(lb, 1), math.ceil(lb) + 50],
            "assumed_windows": 660, "assumed_over_bounds": [round(660 / (math.ceil(lb) + 50), 2), round(660 / lb, 2)],
            "expected_reference_intervals_in_cohort": round(exp_refs, 1), "assumed_captions": 890}


def v10_windows():
    steps, eps = 4861, 40
    base = (steps - eps * 9.75) / 10
    return {"reported_windows": 508, "expected_range": [round(base + eps, 1), round(base + 2 * eps, 1)],
            "midpoint": round(base + 1.5 * eps, 1), "mean_episode_s_approx": round(steps / eps, 1),
            "note": "일화마다 창 수 = ceil((T-9.75)/10) + 1 (T > 9.75 s). ceil이 0–1을 더하므로 합은 위 범위 안"}


def v11_quality_on_table3():
    """부록 D.1: 품질 = 몸체마다 (분할 F1, 오라클 점 품질, 결합 점 F1) 평균 → 세 몸체 평균. 표 3의 설정(표 7)과 비용 연구의 설정은 다르다."""
    q = {}
    for m, (seg, cap, joint) in T3.items():
        per = [(seg[i] + cap[i] + joint[i]) / 3 for i in range(3)]  # Human, Grip, Dex
        q[m] = round(sum(per) / 3, 2)
    order = sorted(q, key=lambda m: -q[m])
    return {"quality_full_table3": {m: q[m] for m in order}, "flora_rank": order.index("Flora") + 1,
            "fig2_cohort_values": {m: v[0] for m, v in FIG2.items()},
            "note": "그림 2는 50편 부분 표본, 최대 추론 설정, 다른 기준 스냅숏. 표 3의 Astra는 xhigh(표 7)"}


def main():
    res = {"V1_averages": v1_averages(), "V2_cross_tables": v2_cross_tables(), "V3_text_claims": v3_text_claims(),
           "V4_abstract_scope": v4_abstract_scope(), "V5_cost": v5_cost(), "V6_throughput": v6_throughput(),
           "V7_dense": v7_dense(), "V8_rubric": v8_rubric(), "V9_workload": v9_workload(), "V10_windows": v10_windows(), "V11_quality_table3": v11_quality_on_table3()}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        s = json.dumps(v, ensure_ascii=False)
        print(k, s[:1500] + (" ..." if len(s) > 1500 else ""))


if __name__ == "__main__":
    main()
