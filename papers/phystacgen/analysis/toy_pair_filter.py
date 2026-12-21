"""T2: 목표(촉각) 영상까지 쓰는 교차 모달 유사도로 쌍을 고른 뒤 분할하면 시험 SSIM이 예측 방식마다 얼마나 바뀌는가 (CPU, numpy·scipy).

합성 쌍(값은 우리가 정함): 환경 10개 x 150쌍 = 1,500쌍. 환경마다 직물 종류 4개(결 주기 4-12화소, 진폭)를 둔다.
  RGB(회색조) 영상 x : 결 무늬(반사율) + 조명 기울기 + 잡음 SD 4
  촉각 영상 y        : 같은 결을 세 LED 방향 음영으로 그린 3채널 64x64 영상
                       + 공간 어긋남(축마다 평균 0, SD 2화소) + 접촉 범위(원 반지름, 범위 0.3-1.0의 넓이 비) + 잡음 SD 1.5
  어긋난 쌍(20%)     : 촉각이 다른 곳의 결(같은 환경의 다른 종류, 다른 방향)
"DINO 비슷한" 점수: 방향 8칸 x 주파수 4칸의 푸리에 에너지 기술자(이동 불변, 촉각은 채널별 에너지 합)를 두 영상에서 뽑은 코사인.
고르기: 점수 하위 30%를 버림(논문 §3.2와 같은 비율). 그 뒤 9:1 무작위 분할을 20번 반복.
예측 네 가지(시험 SSIM, 7x7 균일 창, data_range 255):
  번역기      : x의 결 매개변수를 정확히 아는 생성기(어긋남 0, 평균 접촉 범위) - RGB를 쓰는 조건부 생성 흉내
  흐린 번역기 : 번역기 출력을 가우스 SD 1.5화소로 흐림
  문구만      : 직물 종류(주기)만 알고 방향과 위상은 모르는 생성기 - 문구만 쓰는 생성 흉내
  평균 영상   : 학습 분할 촉각 영상의 평균
실행: python3 analysis/toy_pair_filter.py  -> analysis/toy_pair_filter_results.json (수 초)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

OUT = Path(__file__).resolve().parent / "toy_pair_filter_results.json"
SEED = 0
N_ENV, PER_ENV, N_FAM = 10, 150, 4
S = 64
P_MISMATCH = 0.20
SHIFT_SD = 2.0
DROP = 0.30
N_SPLITS = 20
L = 255.0
C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
LED = np.array([[1.0, 0.0], [-0.5, 0.866], [-0.5, -0.866]])
BASE = np.array([118.0, 146.0, 168.0])
YY, XX = np.mgrid[0:S, 0:S].astype(float)
PRED = ["translator", "blurred_translator", "text_only", "mean_image"]
SCORE_NOISE = [0.0, 0.5, 1.0, 2.0]  # 점수에 더하는 잡음 SD(점수 SD의 배수). 0은 기술자 그대로


def height(theta, lam, phase, dx=0.0, dy=0.0):
    u = (XX + dx) * np.cos(theta) + (YY + dy) * np.sin(theta)
    v = -(XX + dx) * np.sin(theta) + (YY + dy) * np.cos(theta)
    return np.sin(2 * np.pi * u / lam + phase) + 0.5 * np.sin(2 * np.pi * v / (1.3 * lam) + 0.7 * phase)


def background():
    bg = np.empty((S, S, 3))
    for c in range(3):
        bg[..., c] = BASE[c] + 28.0 * ((XX / (S - 1) - 0.5) * LED[c, 0] + (YY / (S - 1) - 0.5) * LED[c, 1])
    return bg


BG = background()


def tactile(h, amp, coverage):
    gy, gx = np.gradient(h)
    shade = np.stack([gx * LED[c, 0] + gy * LED[c, 1] for c in range(3)], -1)
    shade /= shade.std() + 1e-12
    rad = np.sqrt(coverage) * 0.62 * S
    rr = np.hypot(XX - S / 2, YY - S / 2)
    mask = 1 / (1 + np.exp((rr - rad) / 1.5))
    return BG + amp * mask[..., None] * shade - 0.4 * amp * mask[..., None]


def visual(h, rng):
    return 128 + 40 * h + 20 * (XX / (S - 1) - 0.5) + rng.normal(0, 4, (S, S))


def descriptor(img):
    if img.ndim == 2:
        img = img[..., None]
    win = np.outer(np.hanning(S), np.hanning(S))
    fy, fx = np.meshgrid(np.fft.fftfreq(S), np.fft.fftfreq(S), indexing="ij")
    rad = np.hypot(fx, fy)
    ang = np.mod(np.arctan2(fy, fx), np.pi)
    e = 0
    for c in range(img.shape[-1]):
        z = (img[..., c] - img[..., c].mean()) * win
        e = e + np.abs(np.fft.fft2(z)) ** 2
    bands = [(1 / 20, 1 / 11), (1 / 11, 1 / 7), (1 / 7, 1 / 4.5), (1 / 4.5, 1 / 3)]
    feat = []
    for lo, hi in bands:
        for k in range(8):
            sel = (rad >= lo) & (rad < hi) & (ang >= k * np.pi / 8) & (ang < (k + 1) * np.pi / 8)
            feat.append(e[sel].sum())
    f = np.log1p(np.array(feat))
    f -= f.mean()
    return f / (np.linalg.norm(f) + 1e-12)


def ssim(x, y):
    f = lambda z: ndimage.uniform_filter(z, size=(7, 7, 1))
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    ux, uy = f(x), f(y)
    cov = 49 / 48
    vx, vy, vxy = cov * (f(x * x) - ux * ux), cov * (f(y * y) - uy * uy), cov * (f(x * y) - ux * uy)
    s = ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2))
    return float(s[3:-3, 3:-3, :].mean())


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = []
    for env in range(N_ENV):
        fams = [dict(lam=rng.uniform(4, 12), amp=rng.uniform(8, 30)) for _ in range(N_FAM)]
        for _ in range(PER_ENV):
            fi = int(rng.integers(N_FAM))
            fam = fams[fi]
            th, ph = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
            amp = fam["amp"] * np.exp(rng.normal(0, 0.3))
            cov_ = rng.uniform(0.3, 1.0)
            dx, dy = rng.normal(0, SHIFT_SD, 2)
            mism = bool(rng.random() < P_MISMATCH)
            h_vis = height(th, fam["lam"], ph)
            if mism:
                fj = int((fi + rng.integers(1, N_FAM)) % N_FAM)
                h_tac = height(rng.uniform(0, np.pi), fams[fj]["lam"], rng.uniform(0, 2 * np.pi))
                amp_t = fams[fj]["amp"] * np.exp(rng.normal(0, 0.3))
            else:
                h_tac = height(th, fam["lam"], ph, dx, dy)
                amp_t = amp
            x = visual(h_vis, rng)
            y = np.clip(np.round(tactile(h_tac, amp_t, cov_) + rng.normal(0, 1.5, (S, S, 3))), 0, 255)
            trans = tactile(h_vis, fam["amp"], 0.65)
            text = tactile(height(rng.uniform(0, np.pi), fam["lam"], rng.uniform(0, 2 * np.pi)), fam["amp"], 0.65)
            rows.append(dict(env=env, mism=mism, shift=float(np.hypot(dx, dy)), coverage=float(cov_), y=y,
                             score=float(descriptor(x) @ descriptor(y)),
                             s_translator=ssim(trans, y),
                             s_blurred_translator=ssim(ndimage.gaussian_filter(trans, sigma=(1.5, 1.5, 0)), y),
                             s_text_only=ssim(text, y)))
    n = len(rows)
    score = np.array([r["score"] for r in rows])
    mism = np.array([r["mism"] for r in rows])
    shift = np.array([r["shift"] for r in rows])
    Y = np.stack([r["y"] for r in rows])
    out = dict(seed=SEED, n_pairs=n, n_env=N_ENV, p_mismatch=P_MISMATCH, shift_sd_px=SHIFT_SD, drop_fraction=DROP,
               n_splits=N_SPLITS, image_size=S, predictors=PRED, score_noise_levels=SCORE_NOISE)
    split_rng = np.random.default_rng(SEED + 1)
    noise_rng = np.random.default_rng(SEED + 2)

    def evaluate(idx):
        per = {p: [] for p in PRED}
        mrate = []
        for _ in range(N_SPLITS):
            perm = split_rng.permutation(idx)
            n_test = int(round(0.1 * len(perm)))
            te, tr = perm[:n_test], perm[n_test:]
            mean_img = Y[tr].mean(axis=0)
            per["mean_image"].append(float(np.mean([ssim(mean_img, Y[i]) for i in te])))
            for p in PRED[:3]:
                per[p].append(float(np.mean([rows[i]["s_" + p] for i in te])))
            mrate.append(float(mism[te].mean()))
        return dict(n_test_per_split=int(round(0.1 * len(idx))), mismatch_rate_test=round(float(np.mean(mrate)), 4),
                    **{p: dict(mean=round(float(np.mean(v)), 4), sd_over_splits=round(float(np.std(v, ddof=1)), 4))
                       for p, v in per.items()})

    base = evaluate(np.arange(n))
    out["all_pairs"] = base
    out["filtered"] = {}
    for lev in SCORE_NOISE:
        sc = score + noise_rng.normal(0, lev * score.std(), n)
        keep = sc >= np.quantile(sc, DROP)
        auc = float(stats.mannwhitneyu(sc[~mism], sc[mism]).statistic / ((~mism).sum() * mism.sum()))
        res = evaluate(np.flatnonzero(keep))
        res["filter"] = dict(
            mismatch_auc=round(auc, 4), kept=int(keep.sum()),
            mismatch_rate_all=round(float(mism.mean()), 4), mismatch_rate_kept=round(float(mism[keep].mean()), 4),
            mismatch_removed_share=round(float((~keep & mism).sum() / mism.sum()), 4),
            matched_removed_share=round(float((~keep & ~mism).sum() / (~mism).sum()), 4),
            shift_mean_matched_all=round(float(shift[~mism].mean()), 3), shift_mean_matched_kept=round(float(shift[~mism & keep].mean()), 3),
            spearman_score_vs_translator_ssim=round(float(stats.spearmanr(sc, [r["s_translator"] for r in rows])[0]), 4),
        )
        res["gain_from_filter"] = {p: round(res[p]["mean"] - base[p]["mean"], 4) for p in PRED}
        res["gap_translator_minus_mean"] = round(res["translator"]["mean"] - res["mean_image"]["mean"], 4)
        res["gap_translator_minus_text"] = round(res["translator"]["mean"] - res["text_only"]["mean"], 4)
        out["filtered"][str(lev)] = res
    out["all_pairs_gaps"] = dict(translator_minus_mean=round(base["translator"]["mean"] - base["mean_image"]["mean"], 4),
                                 translator_minus_text=round(base["translator"]["mean"] - base["text_only"]["mean"], 4))
    out["runtime_s"] = round(time.time() - t0, 1)
    out["note"] = ("합성 쌍의 생성 규칙, 어긋남 비율 20%, 이동 SD 2화소, 기술자는 우리가 정한 것. 방향과 크기를 보는 결과이며 SSVTP 수치가 아님. "
                   "번역기·문구만 예측은 쌍마다 한 번 계산하고, 평균 영상만 분할마다 학습 쪽에서 다시 구함")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("all_pairs", "all_pairs_gaps", "filtered", "runtime_s")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
