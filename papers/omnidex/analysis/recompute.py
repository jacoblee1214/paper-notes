"""OmniDex (arXiv:2610.11194 v2) 표·본문 수치 재계산. numpy, scipy만 쓰고 수 초 안에 끝난다.

V1  표 2 장면 수: 분할 합, 학습 비율(본문 "8/2"), 전체 2.6M, 밀도 단계별 0.6M, 절제 mini-split 크기(부록 B "약 90K")
V2  정답 파지 산술: 0.4B / 2.6M, 장면 안 물체 수(2–7개)로 나눈 값, 표 1과 DexGraspNet 2.0 원 논문 수치(8,270 장면, 4.27억 파지)
V3  계산 비용: seed 최적화(4,000 후보 × 물체, 500개에 A800 약 15분)와 부록 D의 5K·17K GPU 시간, 장면별 최적화를 했을 때의 비용
V4  표 3 내부 일관성: SR_any ≤ SR_scene ≤ SR_one, SR ≤ SR*, 본문 수치(55.80, 14.81, 2.68, 59.74)가 어느 열인지
V5  표 3 SR과 CFR의 결합 범위(Fréchet): "성공이면서 충돌 없음"의 하한·상한. SR이 충돌 없음을 요구하지 않는다는 근거
V6  표 3 유의성: 시험 장면 수(표 2)를 시행 수로 둔 Wilson 구간과 두 비율 z 검정, 차이가 p<0.05가 되는 최소 n
V7  표 3 다시점-단일 시점 차이, 보지 않은 물체-본 물체 차이(부록 B의 난이도 배정)
V8  절제 표 4–6, D1: 같은 값이 여러 표에 나오는지, 본문 "30%에서 40%", "strictly", CFR 81.54→83.66, 최소 n, Holm(시행 수 가정)
V9  절제 기준값 44.41과 표 3 Dstd Ego 값의 관계
V10 표 D1 추론 시간: M에 따른 지연 배율, 가설 하나당 추가 시간, TTP 대비, "negligible"
V11 표 D2·D3를 전체 대비 비율로 바꾸기, IK까지 넣은 성공률
LOC 본문 인용 문장의 paper/paper.txt 행 번호

실행: python3 analysis/recompute.py
결과: analysis/recompute_results.json
시행 수 가정: 논문에 시행 수가 없다. 표 3은 장면 하나에 파지 하나를 평가했다고 보고 표 2의 시험 장면 수를 n으로 둔다.
절제(mini-split)는 부록 B의 "시험 장면의 약 10%"로 n = 22,500을 둔다. 두 가정 모두 문장과 JSON에 적는다.
"""
import json
import math
import re
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
TXT = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8")
Z = stats.norm.ppf(0.975)

# ---------------------------------------------------------------- 원문 값 (v2, v1과 같음)
# 표 2: 장면 수(M), 학습, 본 물체 시험, 보지 않은 물체 시험(K)
T2 = {
    "Dstd": dict(total_M=1.14, train=919, seen=62, unseen=163),
    "Dmix": dict(total_M=0.94, train=706, seen=80, unseen=152),
    "Dbox": dict(total_M=0.14, train=112, seen=12, unseen=16),
    "Dgrid": dict(total_M=0.28, train=246, seen=11, unseen=24),
    "Dshelf": dict(total_M=0.14, train=107, seen=11, unseen=28),
}
COLS = ["SR", "SRs", "SRany", "SRanys", "SRone", "SRones", "CFR"]  # s = finger-force trick (*)
T3 = {  # (방법, 분할, 시점): (본 물체 7열, 보지 않은 물체 7열)
    ("Ours", "Dstd", "Ego"): ([33.60, 55.80, 18.87, 36.79, 65.15, 79.35, 84.12], [40.15, 59.74, 27.18, 40.77, 65.54, 81.77, 84.61]),
    ("Ours", "Dmix", "Ego"): ([32.05, 52.21, 17.12, 34.04, 58.51, 74.52, 73.12], [37.90, 55.10, 24.13, 35.19, 62.41, 78.02, 83.22]),
    ("Ours", "Dbox", "Ego"): ([32.34, 35.83, 17.06, 19.79, 55.15, 56.52, 99.12], [33.48, 36.50, 17.80, 20.17, 56.77, 58.11, 95.72]),
    ("Ours", "Dgrid", "Ego"): ([55.01, 79.60, 33.68, 55.02, 91.91, 93.70, 95.46], [43.11, 68.05, 33.97, 52.67, 87.50, 92.09, 94.86]),
    ("Ours", "Dshelf", "Ego"): ([29.49, 39.46, 18.31, 25.25, 55.17, 60.57, 81.95], [14.96, 24.08, 11.58, 15.08, 34.26, 37.89, 63.57]),
    ("Ours", "Dstd", "Multi"): ([37.35, 60.65, 22.18, 41.18, 68.01, 82.60, 85.11], [45.05, 64.08, 30.79, 43.76, 68.48, 84.50, 87.24]),
    ("Ours", "Dmix", "Multi"): ([35.41, 56.02, 20.54, 38.31, 62.47, 78.06, 75.31], [42.56, 60.34, 28.36, 40.12, 65.83, 82.61, 85.04]),
    ("Ours", "Dbox", "Multi"): ([27.89, 28.52, 19.11, 19.53, 41.20, 42.06, 97.91], [31.14, 31.71, 21.17, 21.79, 43.33, 44.30, 97.64]),
    ("Ours", "Dgrid", "Multi"): ([60.37, 84.28, 38.44, 58.95, 95.14, 96.52, 96.49], [46.68, 73.14, 37.42, 56.82, 91.21, 95.31, 95.71]),
    ("Ours", "Dshelf", "Multi"): ([34.06, 44.63, 22.27, 29.61, 59.88, 64.31, 83.42], [18.21, 28.86, 15.24, 19.37, 39.54, 42.21, 65.29]),
    ("DexGraspVLA", "Dstd", "Ego"): ([24.30, 40.99, 11.87, 24.42, 53.83, 67.05, 81.44], [39.42, 54.97, 29.95, 41.02, 54.89, 71.55, 42.86]),
    ("DexGraspNet 2.0", "Dstd", "Ego"): ([28.03, 43.64, 13.16, 25.59, 56.04, 68.47, 81.06], [32.40, 47.60, 18.83, 27.39, 58.77, 73.73, 85.15]),
    ("Grasp-as-You-Say", "Dstd", "Ego"): ([0.24, 1.68, 0.09, 0.15, 20.91, 27.45, 38.57], [0.44, 2.55, 0.10, 0.42, 19.46, 25.57, 64.25]),
}
T4 = {"frac": [20, 40, 60, 80, 100], "SR": [40.50, 41.04, 43.84, 44.32, 44.41], "CFR": [81.54, 82.64, 82.13, 84.15, 83.66]}
T5 = [  # RGB, Depth, Cam, TableH, Multi, SR, CFR
    ("RGB만 (깊이 없음)", 31.89, 79.97), ("깊이만 (RGB 없음)", 36.80, 82.81), ("카메라 매개변수 없음", 43.68, 84.09),
    ("테이블 높이 없음", 40.64, 84.04), ("다시점", 49.87, 82.11), ("기준 (단일 시점, 전부)", 44.41, 83.66),
]
T6 = [
    ("L_stand + 순위", 37.79, 81.37), ("L_WTA + 순위", 38.07, 81.31), ("+ L_SDF", 41.93, 84.06),
    ("+ L_thumb, L_opp", 43.19, 84.40), ("전부 + 무작위 표본(순위 없음)", 36.08, 79.71), ("전부 + TTP", 36.16, 2.56),
    ("전부 + 순위 (기준)", 44.41, 83.66),
]
TD1 = {"M": [1, 2, 4, 8, 16, 32, 64], "SR": [36.08, 38.02, 41.06, 42.47, 43.41, 44.37, 44.41],
       "CFR": [79.71, 80.81, 81.58, 82.26, 82.62, 83.09, 83.66],
       "ms": [219.14, 233.35, 266.39, 325.20, 543.93, 948.33, 1598.41], "TTP": dict(SR=36.16, CFR=2.56, ms=6044.60)}
TD2 = {"SR_fail": {"insufficient_contact": 4.29, "stability": 95.71}, "CFR_fail": {"support_collision": 61.26, "non_target": 38.74}}
TD3 = [(0.0, 2.5, 87.98), (0.0, 5.0, 87.94), (2.5, 5.0, 86.68), (5.0, 2.5, 85.63), (7.5, 5.0, 83.75)]
DGN2 = dict(scenes=8270, grasps=427e6, objects=1319)  # DexGraspNet 2.0 초록(arXiv:2410.23004)
N_MINI_TEST_ASSUMED = 22500


def loc(fragment):
    """paper.txt에서 fragment가 처음 나오는 행 번호(1부터). 줄바꿈을 넘는 문장은 앞부분만 찾는다."""
    for i, line in enumerate(TXT.split("\n"), 1):  # grep -n과 같은 행 번호(쪽 나눔 \f를 행으로 세지 않음)
        if fragment in line:
            return i
    return None


def wilson(p, n):
    if n <= 0:
        return [float("nan")] * 2
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def ztest(p1, n1, p2, n2):
    pp = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se > 0 else float("inf")
    return z, 2 * stats.norm.sf(abs(z))


def min_n_equal(p1, p2):
    """같은 n의 두 독립 비율에서 양측 p < 0.05가 되는 최소 n (합동 분산 근사)."""
    d = abs(p1 - p2)
    if d == 0:
        return None
    pp = (p1 + p2) / 2
    return int(math.ceil(2 * Z**2 * pp * (1 - pp) / d**2))


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def v1():
    rows, tot = {}, 0.0
    for k, d in T2.items():
        s = d["train"] + d["seen"] + d["unseen"]
        rows[k] = dict(sum_K=s, table_total_K=1000 * d["total_M"], train_share_pct=100 * d["train"] / s,
                       test_share_pct=100 * (d["seen"] + d["unseen"]) / s, unseen_share_of_test_pct=100 * d["unseen"] / (d["seen"] + d["unseen"]))
        tot += s
    dstd = T2["Dstd"]
    mini_train, mini_test = 0.1 * dstd["train"], 0.1 * (dstd["seen"] + dstd["unseen"])
    return dict(rows=rows, total_K=tot, total_from_table_M=sum(d["total_M"] for d in T2.values()),
                density_tiers=dict(std_plus_mix_K=rows["Dstd"]["sum_K"] + rows["Dmix"]["sum_K"],
                                   per_tier_if_equal_K=(rows["Dstd"]["sum_K"] + rows["Dmix"]["sum_K"]) / 3, paper_per_tier_K=600,
                                   three_tiers_x_0p6M_K=1800),
                mini_split=dict(train_K=mini_train, test_K=mini_test, total_K=mini_train + mini_test, paper="roughly 90K"),
                note="본문 5.1 '8/2 split'과 표 2의 학습 비율 비교")


def v2():
    scenes, grasps = 2.6e6, 0.4e9
    per_scene = grasps / scenes
    obj_mean_std = (2 + 7) / 2  # Dstd, Dmix: 2–7개 균등이라고 가정
    return dict(grasps_per_scene=per_scene, grasps_per_object_in_scene_if_all_objects_targets=per_scene / obj_mean_std,
                assumption="Dstd·Dmix 장면의 물체 수를 2–7개 균등(평균 4.5)으로 둠",
                dgn2=dict(grasps_per_scene=DGN2["grasps"] / DGN2["scenes"], grasps_total=DGN2["grasps"],
                          table1_scenes="8K", table1_objects="1K", abstract_objects=DGN2["objects"]),
                ratio_scenes_omnidex_over_dgn2=scenes / DGN2["scenes"], ratio_grasps_omnidex_over_dgn2=grasps / DGN2["grasps"],
                ratio_grasps_per_scene_dgn2_over_omnidex=(DGN2["grasps"] / DGN2["scenes"]) / per_scene)


def v3():
    per_init_min = 15 / 500
    out = {}
    for n_obj, label in ((6000, "본문 '6,000개 이상'"), (6741, "공개 STD 자산의 고유 물체 이름 수(release_audit)")):
        h = n_obj * 4000 * per_init_min / 60
        out[label] = dict(objects=n_obj, seed_opt_A800_h=h)
    geo_h, vis_h, scenes = 5000, 17000, 2.6e6
    per_scene_scene_opt_h = 4.5 * 15 / 60  # 장면마다 물체 4.5개를 500개 초기값으로 최적화한다고 가정
    return dict(seed_opt=out, appendixD_geometry_h=geo_h, appendixD_visual_h=vis_h,
                geometry_gpu_s_per_scene=geo_h * 3600 / scenes, visual_gpu_s_per_scene=vis_h * 3600 / scenes,
                visual_gpu_s_per_view=vis_h * 3600 / scenes / 5,
                scene_level_opt_h_if_500_inits_per_object=scenes * per_scene_scene_opt_h,
                ratio_scene_opt_over_geometry=scenes * per_scene_scene_opt_h / geo_h,
                note="seed 최적화만으로 12,000 A800 시간(6,000개 기준)이라 부록 D의 기하 DB 5K 시간에 seed 단계가 들어 있는지 원문에 없음. "
                     "15분은 '물체 하나, 초기값 500개' 예시이고 여러 물체를 한 GPU에 묶었는지는 원문에 없음")


def v4():
    viol = []
    for key, (seen, unseen) in T3.items():
        for track, r in (("seen", seen), ("unseen", unseen)):
            d = dict(zip(COLS, r))
            for a, b, tag in (("SRany", "SR", "any<=scene"), ("SR", "SRone", "scene<=one"), ("SRanys", "SRs", "any*<=scene*"),
                              ("SRs", "SRones", "scene*<=one*"), ("SR", "SRs", "SR<=SR*"), ("SRany", "SRanys", "any<=any*"),
                              ("SRone", "SRones", "one<=one*")):
                if d[a] > d[b] + 1e-9:
                    viol.append(dict(row=" / ".join(key), track=track, rule=tag, values=[d[a], d[b]]))
    ours = dict(zip(COLS, T3[("Ours", "Dstd", "Ego")][0]))
    vla = dict(zip(COLS, T3[("DexGraspVLA", "Dstd", "Ego")][0]))
    ours_u = dict(zip(COLS, T3[("Ours", "Dstd", "Ego")][1]))
    text = dict(
        claim_55_80=dict(text="55.80 SRscene", equals_column="SR*scene (finger-force trick)", SRscene_actual=ours["SR"], SRs=ours["SRs"],
                         line=loc("OmniDex achieves 55.80 SRscene")),
        claim_14_81=dict(diff_SRs=round(ours["SRs"] - vla["SRs"], 2), diff_SR=round(ours["SR"] - vla["SR"], 2)),
        claim_2_68=dict(diff_CFR=round(ours["CFR"] - vla["CFR"], 2)),
        claim_59_74=dict(unseen_SRs=ours_u["SRs"], unseen_SR=ours_u["SR"], line=loc("59.74 SRscene")),
    )
    return dict(ordering_violations=viol, n_rows=len(T3) * 2, text_vs_table=text)


def v5():
    rows = {}
    for key, (seen, unseen) in T3.items():
        for track, r in (("seen", seen), ("unseen", unseen)):
            d = dict(zip(COLS, r))
            rows[" / ".join(key) + " / " + track] = dict(
                SR=d["SR"], CFR=d["CFR"], joint_low=max(0.0, d["SR"] + d["CFR"] - 100), joint_high=min(d["SR"], d["CFR"]),
                joint_low_star=max(0.0, d["SRs"] + d["CFR"] - 100), SRone_star_minus_CFR=round(d["SRones"] - d["CFR"], 2))
    exceed = {k: v for k, v in rows.items() if v["SRone_star_minus_CFR"] > 0}
    vla_u = dict(zip(COLS, T3[("DexGraspVLA", "Dstd", "Ego")][1]))
    return dict(rows=rows, rows_SRone_star_gt_CFR=exceed,
                dexgraspvla_unseen_min_success_and_collision_pct=dict(SRs_minus_CFR=round(vla_u["SRs"] - vla_u["CFR"], 2),
                                                                      SRones_minus_CFR=round(vla_u["SRones"] - vla_u["CFR"], 2)),
                note="SR(지지면을 치운 상태의 중력 시험)과 CFR(지지면·다른 물체 충돌 없음)은 따로 셈. 둘을 함께 만족하는 비율은 표에 없고 Fréchet 범위만 낼 수 있음")


def v6():
    out = {}
    n_seen, n_unseen = 1000 * T2["Dstd"]["seen"], 1000 * T2["Dstd"]["unseen"]
    ours = T3[("Ours", "Dstd", "Ego")]
    for base in ("DexGraspVLA", "DexGraspNet 2.0", "Grasp-as-You-Say"):
        b = T3[(base, "Dstd", "Ego")]
        res = {}
        for ti, (track, n) in enumerate((("seen", n_seen), ("unseen", n_unseen))):
            for col in ("SR", "SRs", "CFR"):
                i = COLS.index(col)
                p1, p2 = ours[ti][i] / 100, b[ti][i] / 100
                z, p = ztest(p1, n, p2, n)
                res[f"{track}_{col}"] = dict(ours=ours[ti][i], base=b[ti][i], diff=round(ours[ti][i] - b[ti][i], 2), n_assumed=n,
                                             z=z, p=p, min_n_for_p05=min_n_equal(p1, p2))
        out[base] = res
    ci = {track: {col: wilson(ours[ti][COLS.index(col)] / 100, n) for col in ("SR", "SRs", "CFR")}
          for ti, (track, n) in enumerate((("seen", n_seen), ("unseen", n_unseen)))}
    # 시험 물체 수가 단위일 때(보지 않은 물체 163개, release_audit) 표준오차의 크기
    obj_level = {"n_unseen_objects": 163, "SR_wilson_if_n163": wilson(ours[1][0] / 100, 163)}
    beat = []
    for base in ("DexGraspVLA", "DexGraspNet 2.0", "Grasp-as-You-Say"):
        b = T3[(base, "Dstd", "Ego")]
        for ti, track in enumerate(("seen", "unseen")):
            for ci, col in enumerate(COLS):
                if b[ti][ci] >= ours[ti][ci]:
                    beat.append(dict(baseline=base, track=track, col=col, base=b[ti][ci], ours=ours[ti][ci]))
    return dict(vs_baselines=out, ours_wilson=ci, object_level=obj_level, cells_baseline_ge_ours=beat,
                assumption="장면 하나에 파지 하나를 평가하고 장면끼리 독립이라고 둠(표 2의 시험 장면 수 = n). 같은 물체가 여러 장면에 나오므로 실제 유효 표본은 더 작을 수 있음")


def v7():
    mv = {}
    for sub in ("Dstd", "Dmix", "Dbox", "Dgrid", "Dshelf"):
        e, m = T3[("Ours", sub, "Ego")], T3[("Ours", sub, "Multi")]
        mv[sub] = {f"{tr}_{c}": round(m[ti][COLS.index(c)] - e[ti][COLS.index(c)], 2)
                   for ti, tr in enumerate(("seen", "unseen")) for c in ("SR", "SRs", "CFR")}
    su = {}
    for key, (seen, unseen) in T3.items():
        su[" / ".join(key)] = dict(SR=round(unseen[0] - seen[0], 2), SRs=round(unseen[1] - seen[1], 2), CFR=round(unseen[6] - seen[6], 2))
    return dict(multi_minus_ego=mv, unseen_minus_seen=su,
                appendixB="보지 않은 물체 쪽이 평균적으로 쉽게 배정되어 두 트랙의 난이도가 맞지 않는다(부록 B)",
                appendixB_line=loc("intentionally assigned more"))


def v8():
    n = N_MINI_TEST_ASSUMED
    t4 = dict(SR_monotone=all(a < b for a, b in zip(T4["SR"], T4["SR"][1:])),
              CFR_monotone=all(a < b for a, b in zip(T4["CFR"], T4["CFR"][1:])),
              SR_steps=[round(b - a, 2) for a, b in zip(T4["SR"], T4["SR"][1:])],
              CFR_steps=[round(b - a, 2) for a, b in zip(T4["CFR"], T4["CFR"][1:])],
              CFR_20_to_100=round(T4["CFR"][-1] - T4["CFR"][0], 2), CFR_max_at=T4["frac"][int(np.argmax(T4["CFR"]))],
              min_n_80_vs_100_SR=min_n_equal(T4["SR"][3] / 100, T4["SR"][4] / 100),
              min_n_20_vs_100_SR=min_n_equal(T4["SR"][0] / 100, T4["SR"][4] / 100),
              min_n_20_vs_100_CFR=min_n_equal(T4["CFR"][0] / 100, T4["CFR"][4] / 100),
              lines=dict(strictly=loc("scales strictly with data volume"), surges=loc("CFR surges from 81.54%")))
    base = 44.41
    t6 = []
    pairs = [(0, 1, "L_stand → L_WTA"), (1, 2, "+ L_SDF"), (2, 3, "+ L_thumb, L_opp"), (3, 6, "+ L_closure"), (4, 6, "무작위 표본 → 순위"),
             (5, 6, "TTP → 순위")]
    ps = []
    for i, j, name in pairs:
        a, b = T6[i][1] / 100, T6[j][1] / 100
        z, p = ztest(b, n, a, n)
        ps.append(p)
        t6.append(dict(step=name, from_=T6[i][1], to=T6[j][1], diff=round(T6[j][1] - T6[i][1], 2), z=z, p=p, min_n_for_p05=min_n_equal(a, b)))
    for r, h in zip(t6, holm(ps)):
        r["holm"] = h
    t5 = [dict(row=name, SR=sr, CFR=cfr, diff_SR_vs_base=round(sr - base, 2), min_n_SR=min_n_equal(sr / 100, base / 100)) for name, sr, cfr in T5]
    same = dict(base_44_41=["표 4 100%", "표 5 기준 행", "표 6 마지막 행", "표 D1 M=64"],
                naive_36_08=["표 6 무작위 표본 행", "표 D1 M=1"], ttp_36_16=["표 6 TTP 행", "표 D1 TTP"])
    text30_40 = dict(text="from 30% to 40%", line=loc("elevating SRscene from"), table_naive=T6[4][1], table_rank=T6[6][1])
    wta = dict(text="L_WTA ... substantially boosting SRscene", line=loc("manifold issue, substantially"), diff=round(T6[1][1] - T6[0][1], 2),
               cfr_diff=round(T6[1][2] - T6[0][2], 2), min_n=min_n_equal(T6[0][1] / 100, T6[1][1] / 100))
    return dict(table4=t4, table6_steps=t6, table5=t5, identical_values=same, text_30_to_40=text30_40, wta_claim=wta, n_assumed=n,
                assumption=f"mini-split 시험 장면 수를 표 2 Dstd 시험 225K의 10%인 {n}으로, 행마다 독립 표본으로 둠(같은 장면이면 쌍체 검정이 맞지만 원자료가 없음)")


def v9():
    seen, unseen = T3[("Ours", "Dstd", "Ego")]
    w_seen, w_unseen = T2["Dstd"]["seen"], T2["Dstd"]["unseen"]
    mix = lambda a, b: (a * w_seen + b * w_unseen) / (w_seen + w_unseen)  # noqa: E731
    return dict(ablation_base=44.41, table3_SR_seen=seen[0], table3_SR_unseen=unseen[0], table3_SR_weighted=mix(seen[0], unseen[0]),
                table3_SRs_seen=seen[1], table3_SRs_unseen=unseen[1], table3_SRs_weighted=mix(seen[1], unseen[1]),
                table3_CFR_weighted=mix(seen[6], unseen[6]), ablation_CFR=83.66,
                table4_line=loc("evaluate it on the full test set"),
                note="44.41은 표 3 Dstd Ego의 SR(33.60–40.15)과 SR*(55.80–59.74) 어느 범위에도 들지 않음. 표 4가 '전체 시험 세트'로 평가했다는 서술과 절제가 mini-split이라는 서술(5.3절)이 함께 있음")


def v10():
    ms = TD1["ms"]
    sr = TD1["SR"]
    lin = np.polyfit(TD1["M"], ms, 1)
    return dict(ratio_M64_over_M1=ms[-1] / ms[0], ratio_TTP_over_M64=TD1["TTP"]["ms"] / ms[-1], ratio_TTP_over_M1=TD1["TTP"]["ms"] / ms[0],
                per_extra_hypothesis_ms=(ms[-1] - ms[0]) / 63, linear_fit_ms=dict(slope=lin[0], intercept=lin[1]),
                sr_gain_per_doubling=[round(b - a, 2) for a, b in zip(sr, sr[1:])],
                M32_vs_M64=dict(SR_diff=round(sr[-1] - sr[-2], 2), ms_ratio=ms[-2] / ms[-1], min_n=min_n_equal(sr[-2] / 100, sr[-1] / 100)),
                hz_M64=1000 / ms[-1], hz_M1=1000 / ms[0],
                negligible_line=loc("negligible sac"),
                note="표 D1의 지연은 M=1 219 ms → M=64 1,598 ms로 7.3배. 본문은 'only a negligible sacrifice in inference latency'")


def v11():
    base_sr, base_cfr = 44.41, 83.66
    fail_sr, fail_cfr = 100 - base_sr, 100 - base_cfr
    ik = [r[2] for r in TD3]
    return dict(of_all=dict(insufficient_contact=fail_sr * TD2["SR_fail"]["insufficient_contact"] / 100,
                            stability=fail_sr * TD2["SR_fail"]["stability"] / 100,
                            support_collision=fail_cfr * TD2["CFR_fail"]["support_collision"] / 100,
                            non_target=fail_cfr * TD2["CFR_fail"]["non_target"] / 100),
                sums=dict(SR_fail=sum(TD2["SR_fail"].values()), CFR_fail=sum(TD2["CFR_fail"].values())),
                ik_range=[min(ik), max(ik)], SR_with_ik=[base_sr * min(ik) / 100, base_sr * max(ik) / 100],
                assumption="표 D2·D3이 절제 기준(SR 44.41, CFR 83.66)과 같은 mini-split·모델이라고 둠")


def main():
    res = dict(paper="OmniDex arXiv:2610.11194 v2 (v1과 본문 같음)",
               V1_table2=v1(), V2_grasp_arithmetic=v2(), V3_compute=v3(), V4_table3_consistency=v4(), V5_sr_cfr_joint=v5(),
               V6_table3_significance=v6(), V7_table3_deltas=v7(), V8_ablations=v8(), V9_ablation_base=v9(), V10_latency=v10(),
               V11_failure_ik=v11(),
               LOC={k: loc(v) for k, v in dict(
                   eight_two="adopt an 8/2 split", seed4000="we first optimize 4,000 candidates", fifteen_min="500 initializations for one object",
                   gpu_hours="consumed about 5K and 17K GPU hours", M64="hypotheses to M = 64", sta="STA loss", ttp="TTP denotes Test-Time",
                   tolerance="tolerated up to 2cm", retrained="All baselines in", mini="For the ablation mini-split",
                   density="each density level contributing").items()})
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    v1r, v2r, v3r, v4r, v5r, v8r, v9r, v10r = (res[k] for k in ("V1_table2", "V2_grasp_arithmetic", "V3_compute", "V4_table3_consistency",
                                                               "V5_sr_cfr_joint", "V8_ablations", "V9_ablation_base", "V10_latency"))
    print("V1 train share:", {k: round(v["train_share_pct"], 1) for k, v in v1r["rows"].items()}, "total", v1r["total_K"])
    print("V1 mini:", v1r["mini_split"], "tiers", v1r["density_tiers"]["per_tier_if_equal_K"])
    print("V2 per scene", round(v2r["grasps_per_scene"], 1), "DGN2", round(v2r["dgn2"]["grasps_per_scene"]), "ratio", round(v2r["ratio_grasps_per_scene_dgn2_over_omnidex"]))
    print("V3", {k: round(v["seed_opt_A800_h"]) for k, v in v3r["seed_opt"].items()}, round(v3r["ratio_scene_opt_over_geometry"]))
    print("V4 violations", v4r["ordering_violations"], v4r["text_vs_table"])
    print("V5 SR1*>CFR", list(v5r["rows_SRone_star_gt_CFR"]))
    print("V8 t6", [(r["step"], r["diff"], r["min_n_for_p05"], round(r["holm"], 4)) for r in v8r["table6_steps"]])
    print("V8 t4", v8r["table4"])
    print("V9", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in v9r.items()})
    print("V10", round(v10r["ratio_M64_over_M1"], 2), round(v10r["ratio_TTP_over_M64"], 2), round(v10r["per_extra_hypothesis_ms"], 1), v10r["M32_vs_M64"])
    print("LOC", res["LOC"])


if __name__ == "__main__":
    main()
