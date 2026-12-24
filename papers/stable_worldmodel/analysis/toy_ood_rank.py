"""CPU toy: FoV(변화 요인)별 OOD 평가에서 방법 순위가 평가 에피소드 수·학습 시드 수에 따라 얼마나 안정적인가.

설계
- 참값: 논문 표 4의 13개 FoV 행 × 3개 방법(LeWM, PLDM, DINO-WM) 성공률을 '모집단 성공률'로 둔다.
  (표 값 자체를 참값으로 쓰는 가정이다. 표 값은 50회 한 번의 추정치라 실제 참값과 다를 수 있다.)
- 학습 시드 효과: 시드마다 방법·요인별 로짓 오프셋 ~ N(0, sigma^2). sigma = 0이면 평가 잡음만 있다.
- 평가: 요인마다 n 에피소드 이항 표본, 시드 S개의 성공률 평균으로 순위를 매긴다.
- 지표
  (a) top1: 추정 1위가 참 1위 집합에 드는 비율(요인 13개 평균, 동점은 실패로 센다)
  (b) pair: 참값이 다른 방법 쌍의 순서가 맞는 비율(요인 13개 평균)
  (c) shape_agent: 'Shape Agent에서 PLDM이 1위'(참 차이 26 %p)가 유지될 확률
  (d) size_block: 'Size Block에서 LeWM이 1위'(참 차이 2 %p)가 유지될 확률
- 한 번 실행에 프로세스 하나, numpy만 사용.

실행: /opt/anaconda3/bin/python3 analysis/toy_ood_rank.py → analysis/toy_ood_rank_results.json
"""

import json
import time
from pathlib import Path

import numpy as np

SEED = 20261224
TRIALS = 4000
NS = [25, 50, 100, 256, 1000]
SEEDS = [1, 3, 5]
SIGMAS = [0.0, 0.3, 0.6]
METHODS = ['LeWM', 'PLDM', 'DINO-WM']
ROWS = [
    ('Color Anchor', 14, 10, 20), ('Color Agent', 12, 8, 18), ('Color Block', 22, 18, 18),
    ('Color Canvas', 6, 6, 10), ('Size Anchor', 26, 18, 14), ('Size Agent', 22, 18, 4),
    ('Size Block', 20, 18, 16), ('Angle Anchor', 20, 24, 12), ('Angle Agent', 14, 22, 12),
    ('Position Anchor', 32, 18, 4), ('Shape Agent', 26, 52, 18), ('Shape Block', 12, 14, 8),
    ('Velocity Agent', 16, 16, 14),
]
P = np.clip(np.array([r[1:] for r in ROWS], dtype=float) / 100, 0.02, 0.98)  # (F, M)
F, M = P.shape
LOGIT = np.log(P / (1 - P))
TOP = P == P.max(axis=1, keepdims=True)  # 참 1위 집합 (F, M)
PAIRS = [(i, j) for i in range(M) for j in range(i + 1, M)]
i_shape = [r[0] for r in ROWS].index('Shape Agent')
i_sizeb = [r[0] for r in ROWS].index('Size Block')


def run(rng, n, S, sigma):
    # (T, S, F, M)
    off = rng.normal(0.0, sigma, size=(TRIALS, S, F, M)) if sigma > 0 else 0.0
    p = np.broadcast_to(1 / (1 + np.exp(-(LOGIT + off))), (TRIALS, S, F, M))
    k = rng.binomial(n, p)
    est = (k / n).mean(axis=1)  # (T, F, M)
    mx = est.max(axis=2, keepdims=True)
    is_max = est == mx
    uniq = is_max.sum(axis=2) == 1
    hit = (is_max & TOP[None]).any(axis=2) & uniq  # (T, F)
    pair_ok, pair_cnt = np.zeros((TRIALS, F)), np.zeros(F)
    for a, b in PAIRS:
        d_true = P[:, a] - P[:, b]
        valid = d_true != 0
        pair_cnt += valid
        pair_ok += (np.sign(est[:, :, a] - est[:, :, b]) == np.sign(d_true)[None]) & valid[None]
    pair = (pair_ok / np.maximum(pair_cnt, 1)[None]).mean()
    shape = (np.argmax(est[:, i_shape], axis=1) == 1) & uniq[:, i_shape]
    sizeb = (np.argmax(est[:, i_sizeb], axis=1) == 0) & uniq[:, i_sizeb]
    return {
        'top1': round(float(hit.mean()), 4),
        'top1_min_factor': round(float(hit.mean(axis=0).min()), 4),
        'pair': round(float(pair), 4),
        'shape_agent_PLDM_top': round(float(shape.mean()), 4),
        'size_block_LeWM_top': round(float(sizeb.mean()), 4),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {'seed': SEED, 'trials': TRIALS, 'ns': NS, 'seeds': SEEDS, 'sigmas': SIGMAS,
           'assumption': '표 4 값을 모집단 성공률로 둠, 시드 효과는 방법·요인별 독립 로짓 정규',
           'results': []}
    for sigma in SIGMAS:
        for S in SEEDS:
            for n in NS:
                r = run(rng, n, S, sigma)
                r.update({'sigma': sigma, 'S': S, 'n': n})
                out['results'].append(r)
    # 참 차이 2 %p를 1위로 가르려면 몇 회가 필요한가 (sigma=0, S=1, 정규 근사)
    p1, p2 = 0.20, 0.18
    out['n_for_80pct_power_2pp'] = int(np.ceil((1.96 + 0.84) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / 0.02 ** 2))
    out['elapsed_s'] = round(time.time() - t0, 2)
    Path(__file__).with_name('toy_ood_rank_results.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    for r in out['results']:
        print(r)
    print('n_for_80pct_power_2pp', out['n_for_80pct_power_2pp'], 'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
