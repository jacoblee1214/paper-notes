"""토이: 밀집 보상의 창 배치와 이어 붙이기(논문 §4.2, 부록 G.2 식 (22))를 논문 서술만으로 다시 구현해 성질을 확인한다.

공식 코드는 import하거나 실행하지 않는다. 확인하는 것
  T1  창 수 = ceil((T - 9.75)/10) + 1 (T > 9.75 s)인지, 창을 직접 늘어놓은 결과와 비교
  T2  각 프레임이 라벨을 받은 그룹 뒤로 영상이 얼마나 남는지. 에피소드 끝 14 s 밖에서는 4 s 이상인지
  T3  모든 프레임이 라벨을 받는지(빈칸 없음)
  T4  창이 정답을 그대로 내도(그룹 = 두 프레임 중 더 심한 라벨) 1 Hz 비교에서 생기는 어긋남 (합성 라벨, 우리가 정한 분포)
  T5  라벨이 정해지기까지의 지연: 시각 t의 라벨을 내는 창이 끝나는 시각 - t
실행: python3 analysis/toy_dense_window.py  → analysis/toy_dense_window_results.json  (numpy, 수 초)
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_dense_window_results.json"
FPS, FPS_MODEL, FRAMES, GROUPS = 30.0, 4.0, 64, 32
KEEP = GROUPS - int(4.0 * FPS_MODEL / 2)  # 비마지막 창은 그룹 1–24만 남김


def layout(T):
    n = int(round(T * FPS))
    t_last = (n - 1) / FPS
    a_max = t_last - 9.75
    anchors = [10.0 * k for k in range(int(a_max // 10) + 2) if 10.0 * k < a_max] if a_max > 0 else []
    anchors.append(max(0.0, a_max))
    return n, t_last, anchors


def stitch(T):
    """프레임마다 (창, 그룹, 그 그룹 뒤로 남은 영상 s, 창 끝 시각)을 돌려준다. 식 (22)의 사전식 최소."""
    n, t_last, anchors = layout(T)
    cand = []  # (원본 프레임, -내부성, 창, 그룹, 그룹 끝 시각, 창 끝 시각)
    for k, a in enumerate(anchors):
        last = k == len(anchors) - 1
        pos = a + (np.arange(1, FRAMES + 1) - 9) / FPS_MODEL
        win_end = min(pos[-1], t_last)
        for g in range(1, (GROUPS if last else KEEP) + 1):
            tt = pos[2 * g - 2: 2 * g]
            real = [x for x in tt if 0 <= x <= t_last + 1e-9]
            if not real:
                continue
            for x in real:
                cand.append((int(round(x * FPS)), -min(g - 1, GROUPS - g), k, g, min(tt[1], t_last), win_end))
    cand = np.array(cand)
    frames = np.arange(n)
    # 프레임마다 가장 가까운 후보 거리 → 같은 거리 안에서 (내부성, 창, 그룹) 사전식 최소
    order = np.lexsort((cand[:, 3], cand[:, 2], cand[:, 1]))
    cand = cand[order]
    src = cand[:, 0]
    us = np.unique(src)
    idx = np.searchsorted(us, frames)
    lo = np.clip(idx - 1, 0, len(us) - 1)
    hi = np.clip(idx, 0, len(us) - 1)
    d_lo, d_hi = np.abs(us[lo] - frames), np.abs(us[hi] - frames)
    dmin = np.minimum(d_lo, d_hi)
    first = {}
    for i, f in enumerate(src):
        first.setdefault(int(f), i)  # 정렬 순서에서 프레임별 첫 후보 = 동점 규칙상 최선
    pick = np.empty(n, dtype=int)
    for f in range(n):
        opts = [int(us[lo[f]])] if d_lo[f] == dmin[f] else []
        if d_hi[f] == dmin[f] and int(us[hi[f]]) not in opts:
            opts.append(int(us[hi[f]]))
        pick[f] = min((first[o] for o in opts))  # 같은 거리면 정렬 순서가 앞선 후보
    chosen = cand[pick]
    return n, t_last, anchors, chosen


def synthetic_labels(T, rng):
    """우리가 정한 분포: 정상 구간 평균 10 s, 비정상 구간 평균 2 s (지수 분포), 비정상 중 실패 1/3."""
    t, segs = 0.0, []
    while t < T:
        L = rng.exponential(10.0)
        segs.append((t, t + L, 3)); t += L
        L = rng.exponential(2.0)
        segs.append((t, t + L, 1 if rng.random() < 1 / 3 else 2)); t += L
    return segs


def label_at(segs, t):
    for s, e, l in segs:
        if s <= t < e:
            return l
    return segs[-1][2]


def main():
    rng = np.random.default_rng(0)
    res = {}
    ok = 0
    Ts = np.arange(8.0, 300.0, 0.37)
    for T in Ts:
        n, t_last, anchors = layout(T)
        formula = (math.ceil(round((t_last - 9.75) / 10, 9)) + 1) if t_last > 9.75 else 1
        ok += len(anchors) == formula
    res["T1_window_formula_matches"] = f"{ok}/{len(Ts)}"
    fut_far, fut_all, cov = [], [], {}
    for T in (12.0, 37.3, 121.5, 240.2):
        n, t_last, anchors, ch = stitch(T)
        fut = ch[:, 5] - ch[:, 4]
        t = np.arange(n) / FPS
        fut_far.append(float(fut[t < t_last - 14.0].min()) if (t < t_last - 14.0).any() else None)
        fut_all.append(float(np.mean(fut < 4.0 - 1e-9)))
        cov[f"T={T}"] = bool(len(ch) == n)
    res["T2_future_evidence"] = {"min_s_outside_last_14s": [round(x, 3) if x is not None else None for x in fut_far],
                                 "share_of_frames_below_4s": [round(x, 3) for x in fut_all]}
    res["T3_all_frames_labeled"] = cov
    mism, steps, per_class = 0, 0, {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for _ in range(300):
        T = float(rng.uniform(30, 200))
        segs = synthetic_labels(T, rng)
        n, t_last, anchors, ch = stitch(T)
        # 그룹 라벨 = 그 그룹 두 프레임 중 더 심한 라벨(부록 G.2), 프레임은 고른 그룹의 라벨을 받음
        glab = {}
        for k, a in enumerate(anchors):
            pos = a + (np.arange(1, FRAMES + 1) - 9) / FPS_MODEL
            for g in range(1, GROUPS + 1):
                tt = [min(max(x, 0.0), t_last) for x in pos[2 * g - 2: 2 * g]]
                glab[(k, g)] = min(label_at(segs, tt[0]), label_at(segs, tt[1]))
        for sec in range(int(t_last) + 1):
            f = int(round(sec * FPS))
            pred = glab[(int(ch[f, 2]), int(ch[f, 3]))]
            true = label_at(segs, sec)
            steps += 1
            per_class[true][0] += 1
            if pred != true:
                mism += 1
                per_class[true][1] += 1
    res["T4_perfect_window_floor_1Hz"] = {"steps": steps, "mismatch_share": round(mism / steps, 4),
                                          "mismatch_share_by_true_label": {str(k): round(v[1] / max(1, v[0]), 4) for k, v in per_class.items()},
                                          "assumption": "합성 라벨: 정상 평균 10 s, 비정상 평균 2 s, 실패 1/3. 우리가 정한 분포"}
    n, t_last, anchors, ch = stitch(121.5)
    lat = ch[:, 5] - np.arange(n) / FPS
    res["T5_label_latency_s_T121.5"] = {"min": round(float(lat.min()), 2), "median": round(float(np.median(lat)), 2),
                                        "max": round(float(lat.max()), 2)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
