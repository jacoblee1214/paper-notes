"""토이: FAMI 스케줄 라벨(식 2-4)이 접촉 직전에 올라가는가, 그리고 σ에 얼마나 민감한가.

논문 3.2-3.3절의 식을 그대로 옮겨 합성 힘 궤적에 적용한다. 학습된 예측기는 없다. 라벨은 미래 창(W = 32 프레임,
표 5의 청크 크기)의 분산이라서, 이 토이는 "라벨이 만드는 스케줄의 상한"만 본다. 예측기가 라벨을 얼마나
따라가는지는 이 토이가 말하지 않는다.

논문에 없는 값(가정): EMA 계수 alpha, tanh의 σ, 합성 궤적. alpha는 0.3으로 고정하고 σ를 1, 2, 4, 8로 바꾼다.
고정 값(논문): 가중치 [1,1,1,.5,.5,.5](부록 A.5), W = 32(표 5), N_max = 4(부록 A.5), 지연 VLM 47 ms와 AE 27 ms(부록 A.5),
데이터 30 Hz(부록 A.2), 현재 힘 분산 휴리스틱은 최근 10 프레임 창에서 분산 > 4.0(부록 A.6.1, 창 길이는 표 5의 이력 10을 가정).

실행: python3 analysis/toy_fami_schedule.py  → analysis/toy_fami_schedule_results.json (numpy, 수 초)
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "toy_fami_schedule_results.json"

W = 32
HZ = 30
NMAX = 4
WEIGHTS = np.array([1, 1, 1, 0.5, 0.5, 0.5])
ALPHA = 0.3
SIGMAS = [1.0, 2.0, 4.0, 8.0]
VLM_MS, AE_MS = 47.0, 27.0
HEUR_WIN, HEUR_THR = 10, 4.0
T = 720


def make_trace(rng, onsets):
    """6축 힘/토크 합성 궤적. Fz는 정지 상태에서도 약 60 N(그림 6a의 오프셋 수준)이다.
    각 접촉 사건은 (시작 프레임, 길이, 진폭 N)이며 부드러운 종 모양 증가 + 약한 떨림이다."""
    f = np.zeros((T, 6))
    f[:, 2] = 60.0
    f[:, 0] = 15.0
    f += rng.normal(0, 0.15, f.shape) * np.array([1, 1, 1, 0.05, 0.05, 0.05])
    for s, length, amp in onsets:
        t = np.arange(T)
        env = np.exp(-0.5 * ((t - (s + length / 2)) / (length / 4.0)) ** 2)
        f[:, 2] += amp * env + 0.4 * amp * env * np.sin((t - s) / 3.0) * 0.2
        f[:, 0] += 0.25 * amp * env
        f[:, 3] += 0.02 * amp * env
    return f


def label(f, sigma):
    """식 2 (가중 분산), EMA, tanh 정규화, 식 4의 n_t"""
    nu = np.zeros(T)
    for t in range(T):
        seg = f[t:t + W]
        if len(seg) < 2:
            seg = f[-2:]
        nu[t] = float((WEIGHTS * seg.var(axis=0)).sum())
    bar = np.zeros(T)
    bar[0] = nu[0]
    for t in range(1, T):
        bar[t] = ALPHA * nu[t] + (1 - ALPHA) * bar[t - 1]
    nt = np.tanh(np.sqrt(bar) / sigma)
    n = np.maximum(1, np.ceil(nt * NMAX - 1e-9)).astype(int)
    return nu, bar, nt, n


def heuristic_n(f, thr=HEUR_THR):
    """부록 A.6.1의 현재 힘 분산 스케줄러: 최근 10 프레임의 가중 분산이 thr을 넘으면 최대 비율"""
    n = np.ones(T, dtype=int)
    for t in range(HEUR_WIN, T):
        seg = f[t - HEUR_WIN + 1:t + 1]
        if float((WEIGHTS * seg.var(axis=0)).sum()) > thr:
            n[t] = NMAX
    return n


def first_frame(mask, start=0):
    idx = np.where(mask[start:])[0]
    return int(idx[0]) + start if len(idx) else None


def avg_rates(n_seq):
    """주기마다 현재 프레임의 n을 읽어 VLM 1회 + AE n회를 돌린다(지연 모델). 평균 VLM Hz와 AE Hz."""
    ms, total_ae, cycles = 0.0, 0, 0
    end_ms = T / HZ * 1000
    while ms < end_ms:
        n = int(n_seq[min(T - 1, int(ms / 1000 * HZ))])
        ms += VLM_MS + n * AE_MS
        total_ae += n
        cycles += 1
    return round(cycles / (ms / 1000), 2), round(total_ae / (ms / 1000), 2)


def main():
    rng = np.random.default_rng(0)
    traces = []
    for _ in range(30):
        s1 = int(rng.integers(250, 330))
        s2 = int(rng.integers(470, 560))
        onsets = [(s1, int(rng.integers(50, 80)), float(rng.uniform(6, 12))),
                  (s2, int(rng.integers(60, 100)), float(rng.uniform(10, 20)))]
        f = make_trace(rng, onsets)
        onset = [first_frame(np.abs(f[:, 2] - 60.0) > 3.0, o[0] - 5) for o in onsets]
        traces.append((f, onsets, onset))
    fixed = {f"1:{n}": avg_rates(np.full(T, n)) for n in (1, 2, 3, 4)}

    def summ(x):
        x = [v for v in x if v is not None]
        if not x:
            return None
        return {"mean": round(float(np.mean(x)), 2), "min": round(float(np.min(x)), 2), "max": round(float(np.max(x)), 2)}

    def run_label(sigma):
        st = {"lead": [], "frac": [], "vlm": [], "ae": [], "n_free": [], "n_contact": []}
        for f, onsets, onset in traces:
            nu, bar, nt, n = label(f, sigma)
            for o, oo in zip(onset, onsets):
                fr = first_frame(n > 1, oo[0] - 60)
                if fr is not None and o is not None:
                    st["lead"].append(o - fr)
            st["frac"].append([float((n == k).mean()) for k in (1, 2, 3, 4)])
            v, a = avg_rates(n)
            st["vlm"].append(v)
            st["ae"].append(a)
            free = np.ones(T, bool)
            for oo in onsets:
                free[oo[0] - 40: oo[0] + oo[1] + 40] = False
            st["n_free"].append(float(n[free].mean()))
            st["n_contact"].append(float(n[~free].mean()))
        return st

    def run_heur(thr):
        st = {"lead": [], "frac4": [], "vlm": [], "ae": []}
        for f, onsets, onset in traces:
            hn = heuristic_n(f, thr)
            for o, oo in zip(onset, onsets):
                fr = first_frame(hn > 1, oo[0] - 60)
                if fr is not None and o is not None:
                    st["lead"].append(o - fr)
            st["frac4"].append(float((hn == NMAX).mean()))
            v, a = avg_rates(hn)
            st["vlm"].append(v)
            st["ae"].append(a)
        return st

    result = {
        "setup": {"traces": 30, "frames_per_trace": T, "hz": HZ, "W": W, "alpha_assumed": ALPHA, "sigmas_assumed": SIGMAS,
                  "nmax": NMAX, "weights": WEIGHTS.tolist(), "events_per_trace": 2, "heuristic_window_assumed": HEUR_WIN,
                  "note": "합성 궤적(가정). 라벨은 미래 창을 쓰는 오라클이며 학습된 예측기가 아니다. lead는 접촉 시작(|Fz-60|>3 N)보다 몇 프레임 먼저 n>1이 되었는가(음수는 늦음)."},
        "fixed_ratio_rates_VLM_AE_Hz": fixed, "label_schedule": {}, "heuristic_current_variance": {}}
    label_runs = {}
    for s in SIGMAS:
        st = run_label(s)
        label_runs[s] = st
        result["label_schedule"][f"sigma={s}"] = {
            "lead_before_onset_frames": summ(st["lead"]),
            "frac_time_n1_n2_n3_n4": [round(float(x), 3) for x in np.mean(np.array(st["frac"]), axis=0)],
            "mean_n_free_space": summ(st["n_free"]), "mean_n_near_contact": summ(st["n_contact"]),
            "avg_VLM_Hz": summ(st["vlm"]), "avg_AE_Hz": summ(st["ae"])}
    # 휴리스틱: 논문의 4.0, 그리고 평균 AE 빈도를 sigma=2 라벨에 맞춘 임계값(부록 A.6.1의 "비슷한 평균 빈도"를 가정)
    target = float(np.mean(label_runs[2.0]["ae"]))
    best = None
    for thr in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0):
        st = run_heur(thr)
        gap = abs(float(np.mean(st["ae"])) - target)
        result["heuristic_current_variance"][f"thr={thr}"] = {
            "lead_before_onset_frames": summ(st["lead"]), "frac_time_at_n4": summ(st["frac4"]),
            "avg_VLM_Hz": summ(st["vlm"]), "avg_AE_Hz": summ(st["ae"]), "events_triggered_of_60": len(st["lead"])}
        if best is None or gap < best[0]:
            best = (gap, thr)
    result["heuristic_matched_to_sigma2_threshold"] = best[1]
    rep = None
    f, onsets, onset = traces[0]
    rep = {"onsets": onsets, "Fz": np.round(f[:, 2], 2).tolist()}
    for s in (2.0, 4.0):
        nu, bar, nt, n = label(f, s)
        rep[f"nu_tilde_sigma{s}"] = np.round(nt, 3).tolist()
        rep[f"n_sigma{s}"] = n.tolist()
    rep["n_heuristic_matched"] = heuristic_n(f, best[1]).tolist()
    result["representative_trace"] = rep
    OUT.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)
    for k, v in result["heuristic_current_variance"].items():
        print("heur", k, v)
    print("matched thr", best[1])
    for k, v in result["label_schedule"].items():
        print(k, v)
    print("fixed:", fixed)


if __name__ == "__main__":
    main()
