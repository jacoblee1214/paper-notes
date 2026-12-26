"""Realtime-VLA FLASH (arXiv:2605.13778 v1) 표·본문 수치 재계산.

입력은 모두 논문 v1에서 옮겨 적은 값이다(표 1–4, 6–8, 본문 §4.2·§4.3, 부록 A·C).
  V1  표 1 평균 열, ΔSR, 속도비(58.0 / Lat), 행동당 지연 비 2.63
  V2  표 2 평균 행과 표 1의 같은 칸, 표 6 단계 합
  V3  지연 혼합식 Lat ≈ FR·(flash 라운드) + (1 − FR)·(full 라운드)와 역산한 flash 비율
  V4  라운드당 실행 행동 수 Lat / (/Act) 와 FR·Acc로 예측한 값
  V5  성공률이 스위트당 500회(과제 10개 × 50회)로 나올 수 있는 값인지
  V6  표 7(K = 2)과 표 8(LIBERO-10 열, 평균 열) 대조, 표 3과 표 1·2·7 대조
  V7  표 1: FLASH+Triton 대 Torch-π0 Fisher, 합동 차이의 Newcombe 구간(비열등성 관점)
  V8  표 3 절제: 인접 구성 사이 Fisher, 선택한 구성과 다른 구성의 차이
  V9  표 4 실로봇(조건당 10회): Wilson 구간, 칸별 Fisher + Holm, 6칸 층화 Mantel–Haenszel
  V10 그림 2 균형 연산 강도 145.79와 4090D 사양, 표 6 구성비
  V11 초안 모델 파라미터 수: 공식 코드의 Gemma 2B 한 층 크기로 계산, 공개 체크포인트 파일 크기와 비교
실행: python3 analysis/recompute.py  → analysis/recompute_results.json  (numpy, scipy, 수 초)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
SUITES = ["Spatial", "Object", "Goal", "10"]
N_SUITE = 500  # 과제 10개 × 과제당 50회 (§4.1)

# ---------------------------------------------------------------- 표 옮겨 적기 (v1)
# 표 1: 스위트별 성공률, 평균 SR, Lat(ms), /Act(ms), ΔSR, Speedup
T1 = {
    "Torch-pi0": dict(sr=[96.8, 98.8, 95.8, 85.2], avg=94.1, lat=58.0, act=5.0, dsr=None, spd=1.00),
    "Triton-pi0": dict(sr=[96.4, 98.8, 95.0, 86.6], avg=94.2, lat=39.7, act=3.5, dsr=0.1, spd=1.46),
    "FLASH-pi0": dict(sr=[96.4, 99.2, 94.6, 83.4], avg=93.4, lat=34.9, act=3.0, dsr=-0.7, spd=1.66),
    "FLASH+Triton-pi0": dict(sr=[96.8, 99.2, 94.4, 84.6], avg=93.8, lat=19.1, act=1.9, dsr=-0.3, spd=3.04),
}
# 표 2: 스위트별 (Acc %, FR %, Lat ms, /Act ms), 키는 FLASH / +Tri
T2 = {
    "FLASH": dict(acc=[75.8, 78.1, 81.4, 82.4], fr=[71.6, 72.4, 63.7, 57.5], lat=[34.3, 34.6, 37.5, 33.2],
                  act=[3.0, 3.0, 3.3, 2.8], avg=dict(acc=79.4, fr=66.3, lat=34.9, act=3.0)),
    "+Tri": dict(acc=[60.2, 89.3, 66.9, 62.5], fr=[68.9, 86.4, 62.4, 49.6], lat=[19.2, 12.6, 20.5, 24.1],
                 act=[2.1, 1.2, 2.1, 2.3], avg=dict(acc=69.7, fr=66.8, lat=19.1, act=1.9)),
}
# 표 6: 단계별 지연(ms)
T6 = {
    "Torch-pi0": dict(full=[11.3, 26.7, 20.0], full_total=58.0),
    "Triton-pi0": dict(full=[4.7, 22.4, 12.6], full_total=39.7),
    "FLASH-pi0": dict(full=[11.3, 26.7, 20.0], full_total=58.0, flash=[11.0, 3.5, 3.4], flash_total=17.9),
    "FLASH+Triton-pi0": dict(full=[4.7, 22.4, 12.6], full_total=39.7, flash=[4.7, 0.9, 2.2], flash_total=7.8),
}
# 표 3: LIBERO-10 절제 (SR %, Lat ms)
T3 = {
    "Baseline (flash only)": (58.4, 13.3), "PF=2": (80.6, 21.0), "PF=3": (82.0, 18.6), "PF=4": (75.4, 17.2),
    "FB": (66.8, 17.7), "FB&PF=2": (84.6, 24.1), "FB&PF=3": (81.6, 21.9), "FB&PF=4": (78.4, 20.2),
}
# 표 7: 검증기 단독 절제, LIBERO-10. K → 검증기 지연, δ → (SR, Lat, /Act, Acc, FR)
T7 = {
    4: dict(vlat=4.3, rows={0.20: (82.6, 35.7, 4.2, 13.9, 18.8), 0.15: (86.2, 39.9, 4.4, 6.8, 9.2),
                            0.10: (85.0, 47.5, 4.5, 1.8, 2.1), 0.05: (84.4, 52.4, 4.5, 0.0, 0.0),
                            0.00: (86.4, 52.3, 4.5, 0.0, 0.0)}),
    2: dict(vlat=2.2, rows={0.20: (54.3, 10.3, 0.9, 91.8, 94.3), 0.15: (58.4, 13.3, 1.5, 65.6, 83.0),
                            0.10: (79.4, 21.1, 3.3, 23.3, 40.9), 0.05: (93.5, 44.9, 4.5, 2.0, 2.5),
                            0.00: (85.6, 47.9, 4.1, 0.0, 0.0)}),
    1: dict(vlat=1.4, rows={0.20: (54.9, 13.5, 1.2, 99.7, 95.4), 0.15: (53.8, 12.5, 1.1, 99.4, 95.4),
                            0.10: (51.0, 12.9, 1.2, 84.8, 92.4), 0.05: (84.2, 28.5, 4.0, 11.4, 19.6),
                            0.00: (86.8, 49.8, 4.2, 0.0, 0.0)}),
}
# 표 8: K = 2, δ별 스위트 SR, 스위트 Lat, 평균 (SR, Lat, /Act, Acc, FR)
T8 = {
    0.30: ([95.8, 99.2, 86.6, 53.8], [12.0, 11.1, 11.8, 9.9], (83.9, 11.1, 1.0, 99.7, 91.3)),
    0.25: ([93.6, 98.4, 87.6, 53.8], [11.9, 11.3, 11.8, 10.0], (83.4, 11.1, 1.0, 98.8, 91.4)),
    0.20: ([94.8, 98.6, 86.4, 54.3], [11.8, 11.3, 11.9, 10.3], (83.5, 11.2, 1.0, 95.1, 90.9)),
    0.15: ([96.0, 99.2, 90.8, 58.4], [12.3, 12.6, 12.5, 13.3], (86.1, 12.7, 1.4, 77.5, 84.9)),
    0.10: ([97.2, 98.8, 92.6, 79.4], [19.5, 20.7, 19.5, 21.1], (92.0, 20.4, 3.0, 30.5, 46.6)),
    0.05: ([93.8, 98.8, 94.4, 87.2], [41.0, 40.2, 40.9, 41.6], (93.5, 41.0, 4.1, 2.0, 2.5)),
    0.00: ([97.0, 97.6, 96.2, 85.6], [47.4, 47.2, 47.2, 47.9], (94.1, 47.5, 4.1, 0.0, 0.0)),
}
# 표 4: 실로봇 컨베이어 성공률(%), 조건당 10회. (속도, 물체) 순서
T4_COLS = [("10 m/min", "toy dog"), ("10 m/min", "hairbrush"), ("13 m/min", "toy dog"), ("13 m/min", "hairbrush"),
           ("15 m/min", "toy dog"), ("15 m/min", "hairbrush")]
T4 = {"JAX-pi0": [20, 50, 0, 0, 0, 0], "Triton-pi0": [80, 40, 30, 10, 0, 0], "FLASH+Triton-pi0": [80, 90, 50, 30, 20, 10]}
N_REAL = 10


# ---------------------------------------------------------------- 통계 도구
def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def newcombe(k1, n1, k2, n2):
    """p1 − p2의 Newcombe(Wilson 혼성) 95% 구간."""
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    return [d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def mantel_haenszel(tables):
    """2×2 표 묶음 [[a, b], [c, d]]의 MH 공통 오즈비와 연속성 보정 카이제곱 p."""
    num = den = 0.0
    sa = sea = sva = 0.0
    for (a, b), (c, d) in tables:
        n = a + b + c + d
        if n == 0:
            continue
        num += a * d / n
        den += b * c / n
        r1, c1 = a + b, a + c
        sa += a
        sea += r1 * c1 / n
        sva += r1 * (c + d) * c1 * (b + d) / (n * n * (n - 1))
    chi = (abs(sa - sea) - 0.5) ** 2 / sva
    return dict(or_mh=(num / den if den > 0 else float("inf")), chi2=chi, p=float(stats.chi2.sf(chi, 1)))


def r(x, nd=3):
    return None if x is None else round(float(x), nd)


res = {"source": "arXiv:2605.13778 v1 표 1–4, 6–8, 본문 §4", "assumption_trials": "LIBERO 스위트당 500회(§4.1), 실로봇 조건당 10회(§4.1)"}

# ---------------------------------------------------------------- V1
v1 = {}
for m, d in T1.items():
    mean = sum(d["sr"]) / 4
    v1[m] = dict(avg_recomputed=r(mean, 3), avg_table=d["avg"], speedup_recomputed=r(58.0 / d["lat"], 3),
                 speedup_table=d["spd"], dsr_from_table_avg=r(d["avg"] - 94.1, 2),
                 dsr_from_unrounded=r(mean - sum(T1["Torch-pi0"]["sr"]) / 4, 3), dsr_table=d["dsr"])
v1["per_action_ratio_torch_over_flash_triton"] = r(5.0 / 1.9, 3)
v1["speculative_gain_on_triton_lat"] = r(39.7 / 19.1, 3)
v1["speculative_gain_on_torch_lat"] = r(58.0 / 34.9, 3)
v1["product_of_separate_gains"] = r((58.0 / 39.7) * (58.0 / 34.9), 3)
v1["note"] = "3.04배 = 58.0/19.1. 같은 Triton 커널 위에서 추측 추론이 더한 몫은 39.7/19.1 = 2.08배"
res["V1_table1"] = v1

# ---------------------------------------------------------------- V2
v2 = {}
for k, d in T2.items():
    v2[k] = {c: dict(mean_of_suites=r(np.mean(d[c]), 3), table_avg=d["avg"][c]) for c in ("acc", "fr", "lat", "act")}
v2["table1_vs_table2"] = dict(FLASH=(T1["FLASH-pi0"]["lat"], T2["FLASH"]["avg"]["lat"], T1["FLASH-pi0"]["act"], T2["FLASH"]["avg"]["act"]),
                              Tri=(T1["FLASH+Triton-pi0"]["lat"], T2["+Tri"]["avg"]["lat"], T1["FLASH+Triton-pi0"]["act"], T2["+Tri"]["avg"]["act"]))
v2["table6_sums"] = {m: dict(full=r(sum(d["full"]), 2), full_table=d["full_total"],
                             flash=(r(sum(d["flash"]), 2) if "flash" in d else None), flash_table=d.get("flash_total"))
                     for m, d in T6.items()}
v2["flash_encoder_vs_full_encoder_torch"] = [11.0, 11.3]
res["V2_table2_table6"] = v2

# ---------------------------------------------------------------- V3 지연 혼합식
v3 = {}
for k, (f, F) in {"FLASH": (17.9, 58.0), "+Tri": (7.8, 39.7)}.items():
    rows = []
    for i, s in enumerate(SUITES + ["Avg"]):
        fr = (T2[k]["fr"][i] if i < 4 else T2[k]["avg"]["fr"]) / 100
        lat = T2[k]["lat"][i] if i < 4 else T2[k]["avg"]["lat"]
        pred = fr * f + (1 - fr) * F
        p_inv = (F - lat) / (F - f)
        rows.append(dict(suite=s, FR=fr, lat_table=lat, lat_mix=r(pred, 2), resid=r(lat - pred, 2), flash_share_from_lat=r(p_inv, 3)))
    v3[k] = dict(flash_ms=f, full_ms=F, rows=rows)
# 브리프처럼 full 라운드를 58.0으로 두면
v3["using_58_for_full_with_7p8_flash"] = dict(p=r((58.0 - 19.1) / (58.0 - 7.8), 3),
                                              note="FLASH+Triton의 full 라운드는 표 6에서 39.7 ms이다. 58.0을 쓰면 p = 0.775로 표 2 FR 66.8%와 맞지 않는다")
res["V3_latency_mixture"] = v3

# ---------------------------------------------------------------- V4 라운드당 실행 행동
v4 = {}
for k in T2:
    rows = []
    for i, s in enumerate(SUITES + ["Avg"]):
        g = (lambda c: T2[k][c][i]) if i < 4 else (lambda c: T2[k]["avg"][c])
        lat, act, fr, acc = g("lat"), g("act"), g("fr") / 100, g("acc") / 100
        lo, hi = (lat - 0.05) / (act + 0.05), (lat + 0.05) / (act - 0.05)
        pred_round = 12 * ((1 - fr) + fr * acc)  # FR = 라운드 비율(캡션 정의)로 읽을 때
        # 해석 B(공식 analyze_sweep.py의 정의와 맞춘 읽기): Lat = 행동을 실행한 라운드 E 하나당 지연(거부된 flash 시간 포함),
        # FR = E 가운데 flash 라운드 몫, Acc = 모든 flash 라운드(거부 포함)의 평균 수락 길이 / 12.
        # A/E = Lat/(/Act) = 12((1 − FR) + Acc·n_d/E) 에서 n_d/E를 풀고 지연을 예측한다.
        f, F = {"FLASH": (17.9, 58.0), "+Tri": (7.8, 39.7)}[k]
        nd_over_e = (lat / act / 12 - (1 - fr)) / acc
        lat_b = nd_over_e * f + (1 - fr) * F
        rows.append(dict(suite=s, actions_per_round=r(lat / act, 2), range_by_rounding=[r(lo, 2), r(hi, 2)],
                         pred_if_FR_is_round_share=r(pred_round, 2), lat_mix_round_share=r(fr * f + (1 - fr) * F, 2),
                         B_flash_rounds_per_exec_round=r(nd_over_e, 3), B_accept_share_of_flash_rounds=r(fr / nd_over_e, 3),
                         B_lat_pred=r(lat_b, 2), lat_table=lat))
    v4[k] = rows
v4["baselines"] = {m: r(T1[m]["lat"] / T1[m]["act"], 2) for m in ("Torch-pi0", "Triton-pi0")}
v4["delta0_rows"] = dict(K2=r(47.9 / 4.1, 2), K4=r(52.3 / 4.5, 2), K1=r(49.8 / 4.2, 2),
                         flash_plus_full_triton=r(7.8 + 39.7, 2), with_K4_verifier=r(4.7 + 0.9 + 4.3 + 39.7, 2),
                         with_K1_verifier=r(4.7 + 0.9 + 1.4 + 39.7, 2),
                         note="δ = 0이면 모든 초안이 거부되어 flash 라운드(행동 0개) 뒤에 full 라운드가 온다. "
                              "Lat가 7.8 + 39.7 = 47.5 근처이고 FR = 0이면, Lat는 행동을 실행한 라운드당 지연이고 FR은 라운드 비율이 아니다")
res["V4_actions_per_round"] = v4

# ---------------------------------------------------------------- V5 500회 정수성
def feasible(p, n=N_SUITE):
    k = p / 100 * n
    return abs(k - round(k)) < 1e-6


bad = []
for m, d in T1.items():
    for s, p in zip(SUITES, d["sr"]):
        if not feasible(p):
            bad.append(("T1", m, s, p))
for kk, d in T3.items():
    if not feasible(d[0]):
        bad.append(("T3", kk, "10", d[0]))
for K, d in T7.items():
    for dl, row in d["rows"].items():
        if not feasible(row[0]):
            bad.append(("T7", f"K={K}", f"delta={dl}", row[0]))
for dl, (srs, _, _) in T8.items():
    for s, p in zip(SUITES, srs):
        if not feasible(p):
            bad.append(("T8", f"delta={dl}", s, p))
res["V5_integer_500"] = dict(infeasible=bad, note="스위트당 500회면 성공률은 0.2%p 단위. 54.3, 54.9, 93.5는 500회에서 나올 수 없다")

# ---------------------------------------------------------------- V6 표 7 ↔ 표 8, 표 3 ↔ 표 1·2·7
v6 = []
for dl, row in T7[2]["rows"].items():
    srs, lats, avg = T8[dl]
    v6.append(dict(delta=dl, T7=row, T8_libero10=(srs[3], lats[3]), T8_avg=avg,
                   sr_match_l10=row[0] == srs[3], lat_match_l10=row[1] == lats[3], sr_match_avg=row[0] == avg[0]))
t8avg = []
for dl, (srs, lats, avg) in T8.items():
    t8avg.append(dict(delta=dl, sr_mean=r(np.mean(srs), 3), sr_table=avg[0], lat_mean=r(np.mean(lats), 3), lat_table=avg[1]))
cross = dict(
    T3_baseline_vs_T7_K2_d015=(T3["Baseline (flash only)"], T7[2]["rows"][0.15][:2]),
    T3_FB_PF2_vs_T1_T2_libero10=(T3["FB&PF=2"], (T1["FLASH+Triton-pi0"]["sr"][3], T2["+Tri"]["lat"][3])),
    T1_T2_object_vs_T8_d015_object=((T1["FLASH+Triton-pi0"]["sr"][1], T2["+Tri"]["lat"][1]), (T8[0.15][0][1], T8[0.15][1][1])),
    T8_d0_avg_vs_T1_torch_avg=(T8[0.00][2][0], T1["Torch-pi0"]["avg"]),
)
res["V6_table7_vs_table8"] = dict(K2_rows=v6, T8_avg_check=t8avg, cross=cross)

# ---------------------------------------------------------------- V7 표 1 검정
v7 = {}
base = T1["Torch-pi0"]["sr"]
for m in ("Triton-pi0", "FLASH-pi0", "FLASH+Triton-pi0"):
    rows = []
    for s, pb, pm in zip(SUITES, base, T1[m]["sr"]):
        kb, km = round(pb * 5), round(pm * 5)
        rows.append(dict(suite=s, k_base=kb, k=km, diff_pp=r(pm - pb, 2), fisher_p=r(fisher(km, 500, kb, 500), 4),
                         newcombe95_pp=[r(100 * x, 2) for x in newcombe(km, 500, kb, 500)]))
    kb = sum(round(p * 5) for p in base)
    km = sum(round(p * 5) for p in T1[m]["sr"])
    tabs = [[[round(pm * 5), 500 - round(pm * 5)], [round(pb * 5), 500 - round(pb * 5)]] for pb, pm in zip(base, T1[m]["sr"])]
    v7[m] = dict(rows=rows, pooled=dict(k=km, k_base=kb, n=2000, diff_pp=r(100 * (km - kb) / 2000, 3),
                                        fisher_p=r(fisher(km, 2000, kb, 2000), 4),
                                        newcombe95_pp=[r(100 * x, 2) for x in newcombe(km, 2000, kb, 2000)],
                                        mh=mantel_haenszel(tabs)))
# 같은 Triton 커널 위에서: FLASH+Triton 대 Triton-π0
tri = T1["Triton-pi0"]["sr"]
kt = sum(round(p * 5) for p in tri)
kf = sum(round(p * 5) for p in T1["FLASH+Triton-pi0"]["sr"])
v7["FLASH+Triton_vs_Triton"] = dict(k=kf, k_base=kt, diff_pp=r(100 * (kf - kt) / 2000, 3), fisher_p=r(fisher(kf, 2000, kt, 2000), 4),
                                    newcombe95_pp=[r(100 * x, 2) for x in newcombe(kf, 2000, kt, 2000)],
                                    libero10=dict(k=423, k_base=433, fisher_p=r(fisher(423, 500, 433, 500), 4),
                                                  newcombe95_pp=[r(100 * x, 2) for x in newcombe(423, 500, 433, 500)]))
# 비열등성: 하한이 -m보다 크려면 필요한 시행 수(차이 0, p = 0.94 가정, 단측 2.5%, 검정력 80%)
p0 = 0.94
for margin in (0.01, 0.02):
    n_need = math.ceil(2 * p0 * (1 - p0) * (1.959964 + 0.841621) ** 2 / margin ** 2)
    v7[f"n_per_arm_noninferiority_margin_{int(margin*100)}pp"] = n_need
res["V7_table1_tests"] = v7

# ---------------------------------------------------------------- V8 표 3 절제 검정
v8 = {}
k = {kk: round(v[0] * 5) for kk, v in T3.items()}
pairs = [("FB", "Baseline (flash only)"), ("PF=2", "Baseline (flash only)"), ("FB&PF=2", "PF=2"), ("FB&PF=3", "PF=3"),
         ("FB&PF=4", "PF=4"), ("FB&PF=2", "PF=3"), ("FB&PF=2", "FB&PF=3")]
ps = [fisher(k[a], 500, k[b], 500) for a, b in pairs]
v8["pairs"] = [dict(a=a, b=b, ka=k[a], kb=k[b], diff_pp=r((k[a] - k[b]) / 5, 2), fisher_p=r(p, 4), holm_p=r(h, 4))
               for (a, b), p, h in zip(pairs, ps, holm(ps))]
v8["selected_equals_table1"] = "표 1 LIBERO-10 FLASH+Triton 84.6 / 표 2 24.1 ms는 표 3 'FB & PF = 2' 행과 같은 값"
res["V8_table3_ablation"] = v8

# ---------------------------------------------------------------- V9 표 4 실로봇
v9 = {"cells": []}
ps_tri, ps_jax = [], []
for j, (spd, obj) in enumerate(T4_COLS):
    kf, kt, kj = (T4[m][j] // 10 for m in ("FLASH+Triton-pi0", "Triton-pi0", "JAX-pi0"))
    pt, pj = fisher(kf, 10, kt, 10), fisher(kf, 10, kj, 10)
    ps_tri.append(pt)
    ps_jax.append(pj)
    v9["cells"].append(dict(speed=spd, obj=obj, k_flash=kf, k_triton=kt, k_jax=kj, wilson_flash=[r(x, 3) for x in wilson(kf, 10)],
                            wilson_triton=[r(x, 3) for x in wilson(kt, 10)], fisher_vs_triton=r(pt, 4), fisher_vs_jax=r(pj, 4)))
for c, h1, h2 in zip(v9["cells"], holm(ps_tri), holm(ps_jax)):
    c["holm_vs_triton"], c["holm_vs_jax"] = r(h1, 4), r(h2, 4)
tot = {m: sum(v // 10 for v in T4[m]) for m in T4}
v9["pooled"] = {m: dict(k=tot[m], n=60, wilson=[r(x, 3) for x in wilson(tot[m], 60)]) for m in T4}
v9["pooled_fisher_flash_vs_triton"] = r(fisher(tot["FLASH+Triton-pi0"], 60, tot["Triton-pi0"], 60), 5)
v9["pooled_fisher_flash_vs_jax"] = r(fisher(tot["FLASH+Triton-pi0"], 60, tot["JAX-pi0"], 60), 6)
v9["mh_flash_vs_triton"] = mantel_haenszel([[[T4["FLASH+Triton-pi0"][j] // 10, 10 - T4["FLASH+Triton-pi0"][j] // 10],
                                              [T4["Triton-pi0"][j] // 10, 10 - T4["Triton-pi0"][j] // 10]] for j in range(6)])
v9["extra_high_15mmin_pooled"] = dict(k_flash=3, k_other=0, n=20, fisher_p=r(fisher(3, 20, 0, 20), 4))
v9["hairbrush_10mmin"] = dict(k_flash=9, k_triton=4, fisher_p=r(fisher(9, 10, 4, 10), 4))
# 같은 차이를 칸별로 검출하려면(80% 검정력, 양측 5%, 정규 근사) 필요한 시행 수
def n_two_prop(p1, p2):
    pb = (p1 + p2) / 2
    za, zb = 1.959964, 0.841621
    return math.ceil(((za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / (p1 - p2)) ** 2)
v9["n_needed_example"] = {"0.5_vs_0.3": n_two_prop(0.5, 0.3), "0.2_vs_0.0(근사 0.01)": n_two_prop(0.2, 0.01)}
res["V9_table4_realworld"] = v9

# ---------------------------------------------------------------- V10 루프라인, 구성비
res["V10_roofline"] = dict(
    balanced_intensity_from_147TF_1008GBs=r(147e12 / 1008e9, 3), paper=145.79,
    bandwidth_implied_GBs=r(147e12 / 145.79 / 1e9, 2),
    full_shares_torch={n: r(v / 58.0, 3) for n, v in zip(["encoder", "prefill", "denoise"], T6["Torch-pi0"]["full"])},
    full_shares_triton={n: r(v / 39.7, 3) for n, v in zip(["encoder", "prefill", "denoise"], T6["Triton-pi0"]["full"])},
    flash_over_full=dict(torch=r(17.9 / 58.0, 3), triton=r(7.8 / 39.7, 3)),
    encoder_share_of_flash=dict(torch=r(11.0 / 17.9, 3), triton=r(4.7 / 7.8, 3)),
    note="flash 라운드에서 가장 큰 몫은 이미지 인코더다(Triton 4.7/7.8 = 60%)",
)

# ---------------------------------------------------------------- V11 파라미터 수
w, heads, kv, hd, mlp = 2048, 8, 1, 256, 16384  # 공식 코드 src/openpi/models/gemma.py 'gemma_2b'
attn = w * heads * hd + 2 * w * kv * hd + heads * hd * w
ffn = 3 * w * mlp
norms = 2 * w
layer = attn + ffn + norms
extra = (32 * w + w) + 50 * w + (w * 7 + 7)  # 상태 선형층, 행동 질의 50개, 행동 머리
total = layer + extra
res["V11_draft_params"] = dict(
    gemma2b_layer=layer, extras=extra, total=total, total_M=r(total / 1e6, 2),
    fp32_bytes_without_bf16_norm=total * 4 - norms * 2,
    hf_file_bytes=dict(draft_libero_10=441154745, draft_libero_goal=441154745, draft_libero_object=441154889, draft_libero_spatial=441154813),
    ratio_file_over_params=r(441154745 / (total * 4 - norms * 2), 6),
    vlm_layers18_plus_embed_B=r((layer * 18 + 257152 * w) / 1e9, 3),
    note="논문 '약 110M'과 맞다. 초안 블록은 VLM 첫 층과 같은 크기(MLP 16,384)이고 FP32로 저장되어 파일이 약 441 MB",
)

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k in ("V1_table1",)}, ensure_ascii=False)[:1500])
print("V3", json.dumps(res["V3_latency_mixture"], ensure_ascii=False)[:2500])
print("V4", json.dumps(res["V4_actions_per_round"], ensure_ascii=False)[:2500])
print("V5", res["V5_integer_500"]["infeasible"])
print("V6", json.dumps(res["V6_table7_vs_table8"], ensure_ascii=False)[:3000])
print("V7", json.dumps(res["V7_table1_tests"], ensure_ascii=False)[:3000])
print("V8", json.dumps(res["V8_table3_ablation"], ensure_ascii=False))
print("V9", json.dumps(res["V9_table4_realworld"], ensure_ascii=False)[:3500])
print("V10", res["V10_roofline"])
print("V11", res["V11_draft_params"])
