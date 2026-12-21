"""T1: 접촉 결의 대비가 낮은 광학 촉각 영상에서 SSIM이 입력을 보지 않는 기준에 얼마나 높게 나오는가 (CPU, numpy·scipy).

합성 영상(DIGIT 비슷한 꼴, 모양과 값은 우리가 정함):
  세 색 LED 조명의 매끄러운 배경 + 타원 접촉 영역 안 직물 결(두 격자 높이장)의 LED 방향 음영 + 눌린 영역의 색 변화
  + 센서 잡음(SD 1.5 회색조) + 8비트 양자화.
결 음영의 SD(진폭 A, 회색조 단위)를 1-32로 바꾸며 아래 예측과 GT의 SSIM을 잰다.
  평균 영상        : 학습용 200장의 평균 (입력을 보지 않음)
  무접촉 프레임    : 접촉 없는 평균 배경 (입력을 보지 않음)
  다른 영상        : 같은 센서의 다른 시험 영상 (엉뚱한 결)
  흐린 GT(1, 2)    : GT를 가우스 SD 1, 2화소(원 해상도)로 흐림 (흐린 회귀 출력 흉내)
  밀린 GT(1, 3)    : GT를 1, 3화소(원 해상도) 밀기 (공간 어긋남 흉내)
  GT 다시 찍기     : 같은 접촉에서 잡음만 새로 뽑음 (잡음 아래의 상한)
SSIM: scikit-image 기본값과 같은 계산(7x7 균일 창, 표본 공분산, K1 = 0.01, K2 = 0.03, data_range = 255, 채널 평균).
원 해상도 128x128과, 논문의 학습 해상도 512x512로 겹선형 확대한 영상에서 각각 잰다. 원 해상도에서는
가우스 창(SD 1.5, 11x11) SSIM도 잰다. 결의 구조 일치는 접촉 영역 안 채널별 고주파 성분의 피어슨 상관으로 따로 잰다
(세 LED 방향의 합이 0이라 회색조에는 결 음영이 남지 않으므로 채널별로 잰다).
실행: python3 analysis/toy_ssim_flat.py  -> analysis/toy_ssim_flat_results.json (한 번, 약 1분)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

OUT = Path(__file__).resolve().parent / "toy_ssim_flat_results.json"
SEED = 0
N_TRAIN = 200
N_TEST = 20
AMPS = [1, 2, 4, 8, 16, 32]
H = W = 128
UP = 4
NOISE = 1.5
L = 255.0
C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
LED = np.array([[1.0, 0.0], [-0.5, 0.866], [-0.5, -0.866]])  # R, G, B 조명 방향 (가정)
BASE = np.array([118.0, 146.0, 168.0])
YY, XX = np.mgrid[0:H, 0:W] / (H - 1)
NAMES = ["mean_image", "no_contact_frame", "other_image", "blurred_gt_s1", "blurred_gt_s2", "shifted_gt_1px", "shifted_gt_3px",
         "gt_recapture"]


def background(rng=None):
    bg = np.empty((H, W, 3))
    for c in range(3):
        dx, dy = LED[c]
        grad = 28.0 * ((XX - 0.5) * dx + (YY - 0.5) * dy)
        vign = -56.0 * ((XX - 0.5) ** 2 + (YY - 0.5) ** 2)
        b = BASE[c] + (rng.normal(0, 3) if rng is not None else 0.0)
        g = 1 + (rng.normal(0, 0.05) if rng is not None else 0.0)
        bg[..., c] = b + g * grad + vign
    return bg


def contact(rng, amp):
    cx, cy = rng.uniform(0.35, 0.65, 2)
    ax_, ay_ = rng.uniform(0.25, 0.45, 2)
    rot = rng.uniform(0, np.pi)
    u = (XX - cx) * np.cos(rot) + (YY - cy) * np.sin(rot)
    v = -(XX - cx) * np.sin(rot) + (YY - cy) * np.cos(rot)
    mask = 1 / (1 + np.exp(((u / ax_) ** 2 + (v / ay_) ** 2 - 1) / 0.08))
    th = rng.uniform(0, np.pi)
    lam1 = rng.uniform(5, 14) / (H - 1)
    lam2 = lam1 * rng.uniform(0.8, 1.3)
    ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
    h = (np.sin(2 * np.pi * (XX * np.cos(th) + YY * np.sin(th)) / lam1 + ph1)
         + 0.6 * np.sin(2 * np.pi * (-XX * np.sin(th) + YY * np.cos(th)) / lam2 + ph2))
    gy, gx = np.gradient(h)
    shade = np.stack([gx * LED[c, 0] + gy * LED[c, 1] for c in range(3)], -1)
    shade /= shade.std() + 1e-12
    tex = amp * mask[..., None] * shade
    press = -0.5 * amp * mask[..., None] * np.array([1.0, 0.8, 0.6])
    return tex + press, mask


def finish(clean, rng):
    return np.clip(np.round(clean + rng.normal(0, NOISE, clean.shape)), 0, 255)


def ssim_map(x, y, gaussian=False):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if gaussian:
        f = lambda z: ndimage.gaussian_filter(z, sigma=(1.5, 1.5, 0), truncate=3.5)
        cov, pad = 1.0, 5
    else:
        f = lambda z: ndimage.uniform_filter(z, size=(7, 7, 1))
        cov, pad = 49 / 48, 3
    ux, uy = f(x), f(y)
    vx = cov * (f(x * x) - ux * ux)
    vy = cov * (f(y * y) - uy * uy)
    vxy = cov * (f(x * y) - ux * uy)
    s = ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2))
    return s, pad


def ssim(x, y, gaussian=False):
    s, pad = ssim_map(x, y, gaussian)
    return float(s[pad:-pad, pad:-pad, :].mean())


def up(img):
    return ndimage.zoom(img, (UP, UP, 1), order=1)


def texcorr(pred, gt, mask):
    def hp(z):
        z = z.astype(np.float64)
        return z - ndimage.gaussian_filter(z, sigma=(3, 3, 0))
    m = mask > 0.5
    a, b = hp(pred)[m].ravel(), hp(gt)[m].ravel()
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def local_sd(img):
    z = img.astype(np.float64)
    f = lambda q: ndimage.uniform_filter(q, size=(7, 7, 1))
    return np.sqrt(np.maximum(f(z * z) - f(z) ** 2, 0))


def stat(v):
    return dict(mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v, ddof=1)), 4))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    no_contact = np.clip(np.round(background()), 0, 255)
    res = dict(seed=SEED, n_train=N_TRAIN, n_test=N_TEST, amps=AMPS, native=[H, W], upsampled=[H * UP, W * UP], noise_sd=NOISE,
               sqrt_C2=round(float(np.sqrt(C2)), 3), predictors=NAMES, by_amp={})
    for amp in AMPS:
        train = []
        for _ in range(N_TRAIN):
            tex, _ = contact(rng, amp)
            train.append(finish(background(rng) + tex, rng))
        mean_img = np.mean(train, axis=0)
        tests = []
        for _ in range(N_TEST):
            tex, mask = contact(rng, amp)
            clean = background(rng) + tex
            tests.append((clean, finish(clean, rng), mask))
        rec = {k: dict(native=[], native_gauss=[], up512=[], texcorr=[]) for k in NAMES}
        lsd_n, lsd_u, in_c, out_c, frac_c = [], [], [], [], []
        for i, (clean, gt, mask) in enumerate(tests):
            preds = dict(
                mean_image=mean_img,
                no_contact_frame=no_contact,
                other_image=tests[(i + 1) % N_TEST][1],
                blurred_gt_s1=ndimage.gaussian_filter(gt, sigma=(1, 1, 0)),
                blurred_gt_s2=ndimage.gaussian_filter(gt, sigma=(2, 2, 0)),
                shifted_gt_1px=ndimage.shift(gt, (0, 1, 0), order=0, mode="nearest"),
                shifted_gt_3px=ndimage.shift(gt, (0, 3, 0), order=0, mode="nearest"),
                gt_recapture=finish(clean, rng),
            )
            gt_up = up(gt)
            mask_up = up(mask[..., None])[..., 0] > 0.5
            lsd_n.append(float(np.median(local_sd(gt)[mask > 0.5])))
            lsd_u.append(float(np.median(local_sd(gt_up)[mask_up])))
            for k, p in preds.items():
                rec[k]["native"].append(ssim(p, gt))
                rec[k]["native_gauss"].append(ssim(p, gt, gaussian=True))
                if k == "mean_image":
                    s, pad = ssim_map(up(p), gt_up)
                    sm = s.mean(axis=-1)[pad:-pad, pad:-pad]
                    mc = mask_up[pad:-pad, pad:-pad]
                    in_c.append(float(sm[mc].mean()))
                    out_c.append(float(sm[~mc].mean()))
                    frac_c.append(float(mc.mean()))
                    rec[k]["up512"].append(float(sm.mean()))
                else:
                    rec[k]["up512"].append(ssim(up(p), gt_up))
                rec[k]["texcorr"].append(texcorr(p, gt, mask))
        res["by_amp"][str(amp)] = dict(
            gt_local_sd_median_in_contact=dict(native=round(float(np.median(lsd_n)), 3), up512=round(float(np.median(lsd_u)), 3)),
            mean_image_up512_split=dict(in_contact=stat(in_c), outside_contact=stat(out_c), contact_fraction=stat(frac_c)),
            **{k: {kk: stat(v) for kk, v in d.items()} for k, d in rec.items()},
        )
        print(f"A={amp:>2}: " + ", ".join(f"{k} {np.mean(rec[k]['native']):.3f}/{np.mean(rec[k]['up512']):.3f}" for k in NAMES),
              f"({time.time() - t0:.1f}s)", flush=True)
    res["runtime_s"] = round(time.time() - t0, 1)
    res["note"] = ("합성 영상과 값(LED 방향, 배경, 결 주기 5-14화소, 잡음 SD 1.5)은 우리가 정한 것이라 SSVTP 수치가 아니라 "
                   "SSIM이 결의 대비와 해상도에 따라 어떻게 움직이는지를 보는 결과. 확대 영상은 GT와 예측을 같은 겹선형 확대로 만듦")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.name, res["runtime_s"], "s")


if __name__ == "__main__":
    main()
