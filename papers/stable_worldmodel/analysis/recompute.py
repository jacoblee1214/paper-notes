"""stable-worldmodel (arXiv:2605.21800v1) 표·그림 수치 재계산.

입력 값은 모두 논문 본문(paper/paper.txt), 공식 저장소 README·docs(커밋 21446f1),
LeWorldModel 분석(leworldmodel/analysis/recompute.py의 그림 6 값)에서 옮겨 적었다.
그림 3·8의 값은 그림 안에 인쇄된 라벨을 pdftotext로 읽은 것이다(막대 길이 판독 아님).

실행: /opt/anaconda3/bin/python3 analysis/recompute.py  → analysis/recompute_results.json
"""

import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name('recompute_results.json')
res = {}

# ---------------------------------------------------------------------------
# V1. 데이터 로딩 벤치마크 (그림 3 Push-T, 저장소 README 표, 그림 8 TwoRoom)
# ---------------------------------------------------------------------------
# README 표 (scripts/benchmark/compare_h5_lance.py 출력): samples/s, ms/step
pusht = {
    'HDF5 local no-cache': (1416.1, 45.2),
    'HDF5 local cached': (1474.0, 43.4),
    'Lance local no-cache': (4814.8, 13.3),
    'Lance local cached': (4431.3, 14.4),
    'Video local': (1330.6, 48.1),
    'Lance S3 no-cache': (3183.7, 20.1),
    'Lance S3 cached': (3253.2, 19.7),
    'HDF5 S3 no-cache': (9.1, 7032.5),
    'HDF5 S3 cached': (756.5, 84.6),
}
# 그림 8 TwoRoom 라벨 값 (throughput 'k'는 천 단위, 반올림된 라벨)
tworoom_thr = {
    'HDF5 local no-cache': 1100, 'HDF5 local cached': 1100,
    'HDF5 S3 no-cache': 27, 'HDF5 S3 cached': 788,
    'Lance local no-cache': 5200, 'Lance local cached': 5000,
    'Lance S3 no-cache': 3400, 'Lance S3 cached': 3600,
}
tworoom_ms = {
    'HDF5 local no-cache': 57, 'HDF5 local cached': 55,
    'HDF5 S3 no-cache': 2400, 'HDF5 S3 cached': 81,
    'Lance local no-cache': 12, 'Lance local cached': 12,
    'Lance S3 no-cache': 19, 'Lance S3 cached': 17,
    'MP4 local': 42,
}
# 벤치마크 설정 (scripts/benchmark/configs/benchmark.yaml)
BATCH, STEPS, WARMUP, WORKERS = 64, 100, 5, 4

v1 = {}
v1['pusht_implied_batch'] = {
    k: round(s * ms / 1000, 2) for k, (s, ms) in pusht.items()
}
v1['tworoom_implied_batch'] = {
    k: round(tworoom_thr[k] * tworoom_ms[k] / 1000, 1) for k in tworoom_thr
}
v1['tworoom_mp4_implied_samples_per_s'] = round(BATCH / 0.042, 0)
P = {k: s for k, (s, _) in pusht.items()}
v1['pusht_ratios'] = {
    'Lance local / HDF5 local (no-cache)': P['Lance local no-cache'] / P['HDF5 local no-cache'],
    'Lance local / Video local': P['Lance local no-cache'] / P['Video local'],
    'Lance S3 / HDF5 local (no-cache)': P['Lance S3 no-cache'] / P['HDF5 local no-cache'],
    'Lance S3 / HDF5 S3 (no-cache)': P['Lance S3 no-cache'] / P['HDF5 S3 no-cache'],
    'Lance S3 / HDF5 S3 (cached)': P['Lance S3 cached'] / P['HDF5 S3 cached'],
    'Lance local cached / no-cache - 1': P['Lance local cached'] / P['Lance local no-cache'] - 1,
    'HDF5 local cached / no-cache - 1': P['HDF5 local cached'] / P['HDF5 local no-cache'] - 1,
    'HDF5 S3 cached / no-cache': P['HDF5 S3 cached'] / P['HDF5 S3 no-cache'],
}
v1['pusht_ratios'] = {k: round(v, 3) for k, v in v1['pusht_ratios'].items()}
T = tworoom_thr
v1['tworoom_ratios'] = {
    'Lance local / HDF5 local (no-cache)': round(T['Lance local no-cache'] / T['HDF5 local no-cache'], 2),
    'Lance S3 / HDF5 S3 (no-cache)': round(T['Lance S3 no-cache'] / T['HDF5 S3 no-cache'], 1),
    'Lance S3 / HDF5 S3 (cached)': round(T['Lance S3 cached'] / T['HDF5 S3 cached'], 2),
    'MP4 implied / HDF5 local (no-cache)': round(BATCH / 0.042 / T['HDF5 local no-cache'], 2),
}
v1['storage'] = {
    'pusht HDF5/Lance': round(43.12 / 13.31, 2),
    'pusht Lance/MP4': round(13.31 / (496.29 / 1024), 1),
    'tworoom HDF5/Lance': round(11.90 / 3.87, 2),
    'tworoom Lance/MP4': round(3.87 / (220 / 1024), 1),
}
# 단일 실행의 측정 시간: 100 step × ms/step
v1['measured_seconds_per_row'] = {
    k: round(STEPS * ms / 1000, 1) for k, (_, ms) in pusht.items()
}
v1['samples_per_row'] = BATCH * STEPS
# 단일 실행 잡음 가정: 실행 사이 변동계수 c면 두 형식 비의 로그 표준편차 ≈ sqrt(2)·c
v1['ratio_95pct_band_if_run_cv'] = {
    str(c): [round(3.40 * math.exp(-1.96 * math.sqrt(2) * c), 2),
             round(3.40 * math.exp(1.96 * math.sqrt(2) * c), 2)]
    for c in (0.04, 0.08)
}
res['V1_loader'] = v1

# ---------------------------------------------------------------------------
# V2. 표 1 기준선 성공률: 50회 격자, LeWM 논문 그림 6·저장소 docs와 비교
# ---------------------------------------------------------------------------
tab1 = {
    'Push-T': {'TD-MPC2': 12, 'GCBC': 75, 'LeWM': 94, 'PLDM': 78, 'DINO-WM': 92},
    'OGB-Cube': {'TD-MPC2': 4, 'GCBC': 84, 'LeWM': 72, 'PLDM': 62, 'DINO-WM': 86},
}
# LeWorldModel(arXiv:2603.19312v3) 그림 6 (leworldmodel/analysis/recompute.py)
lewm_fig6 = {
    'Push-T': {'LeWM': 96, 'DINO-WM+prop': 92, 'PLDM': 78, 'DINO-WM': 74, 'GCBC': 75},
    'OGB-Cube': {'LeWM': 74, 'PLDM': 65, 'DINO-WM': 86, 'GCBC': 84},
}
# 저장소 docs/baselines.md (HEAD와 0.1.0 같음)
docs = {
    'Push-T': {'DINO-WM': 74, 'PLDM': 78, 'LeWM': 96, 'TD-MPC2': 12, 'GCBC': 75},
    'OGB-Cube': {'DINO-WM': 86, 'PLDM': 65, 'LeWM': 74, 'TD-MPC2': 4, 'GCBC': 84},
}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


v2 = {'grid50': {}, 'wilson50': {}, 'vs_lewm_fig6': {}, 'vs_docs': {}}
for env, d in tab1.items():
    for m, v in d.items():
        v2['grid50'][f'{env}/{m}'] = (v * 50) % 100 == 0
        v2['wilson50'][f'{env}/{m}'] = wilson(round(v / 2), 50) if v % 2 == 0 else None
        ref = lewm_fig6[env].get('DINO-WM+prop' if (m == 'DINO-WM' and env == 'Push-T') else m)
        if ref is not None:
            v2['vs_lewm_fig6'][f'{env}/{m}'] = [v, ref, v - ref]
        if m in docs[env]:
            v2['vs_docs'][f'{env}/{m}'] = [v, docs[env][m], v - docs[env][m]]
same = sum(1 for x in v2['vs_lewm_fig6'].values() if x[2] == 0)
v2['same_as_lewm_fig6'] = f'{same}/{len(v2["vs_lewm_fig6"])}'

# 표 1(50회, expert train) 대 그림 4·10 Expert(train) 열(256회)
# 256회 정수 가정: 88% → 225, 73% → 187
fis = {}
for m, k50, k256 in [('LeWM', 47, 225), ('PLDM', 39, 187)]:
    tb = [[k50, 50 - k50], [k256, 256 - k256]]
    fis[m] = {
        'table1': f'{k50}/50', 'fig': f'{k256}/256 ({100*k256/256:.1f}%)',
        'fisher_p': round(stats.fisher_exact(tb)[1], 3),
    }
v2['table1_vs_fig4_expert_train'] = fis
res['V2_table1'] = v2

# ---------------------------------------------------------------------------
# V3. 그림 4·10 백분율의 분모(256 궤적) 검사와 LeWM·PLDM 같은 값
# ---------------------------------------------------------------------------
fig4 = {'LeWM': [88, 84, 51, 30], 'PLDM': [73, 68, 51, 30]}
v3 = {}
for m, vals in fig4.items():
    v3[m] = []
    for v in vals:
        ks = [k for k in range(257) if round(100 * k / 256) == v]
        v3[m].append({'pct': v, 'k_candidates_256': ks})
v3['identical_cells'] = ['Random 51%', 'Variation 30%', 'Table4 None 50.8']
v3['50.8_candidates'] = {
    'k/256': [k for k in range(257) if round(1000 * k / 256) == 508],
    'k/250': [k for k in range(251) if round(1000 * k / 250) == 508],
    'k/50': [k for k in range(51) if round(1000 * k / 50) == 508],
}
res['V3_fig4_fig10'] = v3

# ---------------------------------------------------------------------------
# V4. 표 4 (= 그림 5b의 부분집합) FoV별 성공률: 분모, None 대비 검정, 순위 안정성
# ---------------------------------------------------------------------------
tab4 = [  # (FoV, entity, LeWM, PLDM, DINO-WM)
    ('None', '', 50.8, 50.8, 20.0),
    ('Color', 'Anchor', 14.0, 10.0, 20.0),
    ('Color', 'Agent', 12.0, 8.0, 18.0),
    ('Color', 'Block', 22.0, 18.0, 18.0),
    ('Color', 'Canvas', 6.0, 6.0, 10.0),
    ('Size', 'Anchor', 26.0, 18.0, 14.0),
    ('Size', 'Agent', 22.0, 18.0, 4.0),
    ('Size', 'Block', 20.0, 18.0, 16.0),
    ('Angle', 'Anchor', 20.0, 24.0, 12.0),
    ('Angle', 'Agent', 14.0, 22.0, 12.0),
    ('Position', 'Anchor', 32.0, 18.0, 4.0),
    ('Shape', 'Agent', 26.0, 52.0, 18.0),
    ('Shape', 'Block', 12.0, 14.0, 8.0),
    ('Velocity', 'Agent', 16.0, 16.0, 14.0),
]
fig5b_rows = {('None', ''), ('Color', 'Agent'), ('Color', 'Block'), ('Color', 'Canvas'),
              ('Size', 'Agent'), ('Size', 'Block'), ('Shape', 'Agent'), ('Shape', 'Block')}
methods = ['LeWM', 'PLDM', 'DINO-WM']
v4 = {'grid50_nonNone_all_even': all(
    all(v % 2 == 0 for v in r[2:]) for r in tab4[1:])}
# None 행 분모 가정: LeWM·PLDM 130/256, DINO-WM 10/50
none_counts = {'LeWM': (130, 256), 'PLDM': (130, 256), 'DINO-WM': (10, 50)}
tests = []
for r in tab4[1:]:
    for j, m in enumerate(methods):
        k = round(r[2 + j] / 2)
        k0, n0 = none_counts[m]
        p = stats.fisher_exact([[k, 50 - k], [k0, n0 - k0]])[1]
        tests.append({'row': f'{r[0]} {r[1]}', 'method': m, 'k': k, 'n': 50,
                      'none': f'{k0}/{n0}', 'drop_pp': round(100 * k0 / n0 - 2 * k, 1),
                      'p': p})
# Holm
order = np.argsort([t['p'] for t in tests])
mmax = 0.0
L = len(tests)
for rank, i in enumerate(order):
    adj = min(1.0, (L - rank) * tests[i]['p'])
    mmax = max(mmax, adj)
    tests[i]['p_holm'] = mmax
for t in tests:
    t['p'] = round(t['p'], 5)
    t['p_holm'] = round(t['p_holm'], 4)
v4['fisher_vs_none'] = tests
for m in methods:
    v4[f'n_sig_holm_{m}'] = sum(1 for t in tests if t['method'] == m and t['p_holm'] < 0.05)
v4['n_tests'] = L
# DINO-WM: None 20% 대비 FoV 13칸 중 None 이하인 칸
v4['dinowm_cells_ge_none'] = [f'{r[0]} {r[1]}' for r in tab4[1:] if r[4] >= 20.0]
# PLDM Shape Agent 52 vs None 50.8, LeWM 26 (본문 "remarkably robust")
k_pldm, k_lewm = 26, 13
v4['shape_agent_pldm_vs_lewm_fisher_p'] = round(
    stats.fisher_exact([[k_pldm, 24], [k_lewm, 37]])[1], 4)

# 순위 안정성: 칸마다 n=50(None 행은 위 분모) 이항 재표집, 관측 1위가 유지될 확률
rng = np.random.default_rng(20261224)
B = 20000
stab = []
for r in tab4:
    ks, ns = [], []
    for j, m in enumerate(methods):
        if r[0] == 'None':
            k0, n0 = none_counts[m]
            ks.append(k0)
            ns.append(n0)
        else:
            ks.append(round(r[2 + j] / 2))
            ns.append(50)
    ph = np.array(ks) / np.array(ns)
    draws = rng.binomial(np.array(ns), ph, size=(B, 3)) / np.array(ns)
    obs_max = ph.max()
    top_set = set(np.flatnonzero(np.isclose(ph, obs_max)))
    # 재표집에서 단독 1위가 관측 1위 집합 안에 있을 확률
    arg = draws.argmax(axis=1)
    uniq = (draws == draws.max(axis=1, keepdims=True)).sum(axis=1) == 1
    keep = np.mean([(a in top_set) and u for a, u in zip(arg, uniq)])
    stab.append({'row': f'{r[0]} {r[1]}'.strip(),
                 'observed_top': [methods[i] for i in sorted(top_set)],
                 'p_top_kept': round(float(keep), 3)})
v4['rank_stability_bootstrap'] = stab
v4['rank_stability_seed'] = 20261224
v4['rank_stability_B'] = B
v4['fig5b_rows_same_as_tab4'] = sorted(f'{a} {b}'.strip() for a, b in fig5b_rows)
res['V4_table4'] = v4

# ---------------------------------------------------------------------------
# V5. 표 5 (DMC 온라인, 평가 에피소드 25) 평균·표준편차·최솟값·최댓값의 양립
# ---------------------------------------------------------------------------
tab5 = {  # env: (TD mean, sd, min, max, SAC mean, sd, min, max)
    'cartpole_swingup': (767, 1, 766, 768, 764, 4, 760, 766),
    'cheetah_run': (2397, 9, 2356, 2405, 2369, 20, 2308, 2387),
    'finger_turn_hard': (897, 262, 0, 1000, 893, 264, 0, 1000),
    'hopper_hop': (355, 8, 340, 370, 265, 16, 222, 284),
    'humanoid_walk': (749, 30, 685, 800, 543, 283, 2, 898),
    'pendulum_swingup': (870, 86, 686, 1000, 839, 91, 698, 988),
    'quadruped_walk': (956, 24, 876, 990, 959, 22, 893, 992),
    'reacher_hard': (969, 12, 943, 997, 976, 13, 939, 994),
    'walker_walk': (977, 9, 960, 990, 975, 19, 893, 994),
}
N5 = 25


def sd_bounds(mu, lo, hi, n=N5):
    """min·max가 각각 한 번 이상 나오고 평균이 mu인 n개 값의 표본 SD 범위."""
    if not (lo <= mu <= hi):
        return None
    vmax = (hi - mu) * (mu - lo)  # 모집단 분산 상한 (Bhatia-Davis)
    rest = (n * mu - lo - hi) / (n - 2)
    if not (lo <= rest <= hi):
        return None
    vmin = ((lo - mu) ** 2 + (hi - mu) ** 2 + (n - 2) * (rest - mu) ** 2) / n
    f = math.sqrt(n / (n - 1))
    return f * math.sqrt(vmin), f * math.sqrt(vmax)


v5 = {}
for env, row in tab5.items():
    for name, (mu, sd, lo, hi) in (('TD-MPC2', row[:4]), ('SAC', row[4:])):
        ok_exact = None
        b = sd_bounds(mu, lo, hi)
        ok_exact = b is not None and b[0] <= sd <= b[1]
        ok_round = False
        for dm, dl, dh in product(np.linspace(-0.5, 0.5, 11), repeat=3):
            bb = sd_bounds(mu + dm, lo + dl, hi + dh)
            if bb and bb[0] <= sd + 0.5 and bb[1] >= sd - 0.5:
                ok_round = True
                break
        v5[f'{env}/{name}'] = {
            'sd_range_exact': [round(x, 2) for x in b] if b else None,
            'reported_sd': sd, 'ok_exact': ok_exact, 'ok_with_rounding': ok_round,
        }
v5['cheetah_note'] = ('swm CheetahDMControl-v0: time_limit 25 s, 물리 시간 간격 0.01 s → '
                      '2500 제어 단계, action_repeat 2에서 보상 합산 → 에피소드 보상 상한 2500 '
                      '(표준 DMC cheetah는 10 s, 상한 1000)')
res['V5_table5'] = v5

# ---------------------------------------------------------------------------
# V6. 개수 대조 (논문 표기 ↔ 저장소 HEAD 21446f1 정적 읽기)
# ---------------------------------------------------------------------------
res['V6_counts'] = {
    'visual_wrappers_table2': 11,
    'visual_wrappers_code': 11,
    'solvers_table3': 9,
    'solvers_code': 8,
    'solver_missing_in_code': ['GRASP'],
    'baselines_appD_says': 6,
    'baselines_appD_lists': ['GCBC', 'GCIQL', 'GCIVL', 'DINO-WM', 'PLDM', 'LeWM', 'TD-MPC2'],
    'baselines_code_only': ['HILP', 'Genie'],
    'swm_env_ids_registered': {
        'PushT/TwoRoom/SimplePointMaze/Piecewise/PFRocketLanding': 5,
        'OGB Cube/Scene/Maze': 3, 'DMC': 12, 'Gym control': 5,
        'Fetch (4 tasks x 3 variants)': 12, 'PushT-Discrete': 1, 'Craftax (2 x 2)': 4,
    },
    'swm_env_ids_total': 42,
    'fig1_claim': '~150 environments (swm/* 42 + ALE 100+ 게임)',
    'tests_def_count_HEAD': 1165,
    'test_files_HEAD': 50,
    'ci_python': ['3.10', '3.11', '3.12'],
}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: (v if k != 'V4_table4' else {kk: vv for kk, vv in v.items() if kk != 'fisher_vs_none'})
                  for k, v in res.items()}, ensure_ascii=False, indent=1)[:12000])
