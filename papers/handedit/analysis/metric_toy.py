"""CPU toy 1: 합성 이미지에서 일반 유사도 지표와 손가락 관절 각도 오차의 순위가 얼마나 맞는지 본다.

HandEdit 표 3–6의 지표(PSNR·SSIM·LPIPS, 구조 충실도, 상호작용, 사람 손 제거)를 numpy로 흉내 낸다.
- 장면: 96x96 배경 무늬 + 원판 물체 + 2D 관절 손(손바닥 사각형, 손가락 4개 x 마디 2개)
- 원본 x: 사람 손(살색, 두꺼운 손가락), 의사 GT y: 같은 자세의 로봇 손(회색, 얇은 손가락)
- 편집 후보 y_hat: 관절 오차 delta, 배경 변화 b, 로봇 색 변화 c의 격자 + 특수 후보 3개
  (편집 안 함 = x 그대로, 손만 지움, 다른 몸체(손가락 길이·두께가 다른 로봇) + 같은 자세)
- LPIPS는 가중치가 없어 그래디언트 방향 특징 거리로 대신한다(LPIPS 대용). DINOv2 구조 충실도도
  같은 특징의 (1+cos)/2로 대신한다. 사람 손 제거 지표는 공식 코드(handedit_eval/metrics/handedit.py)의
  HSV 살색 임계값을 그대로 옮겼다.
출력: analysis/metric_toy_results.json
"""
from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage, stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261221
H = W = 96
N_SCENES = 40
DELTAS = [0, 10, 20, 35, 50]  # 관절마다 더하는 오차 크기(도)
BG_LEVELS = [0, 1, 2]
COLOR_LEVELS = [0, 1]


def seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy + 1e-9), 0, 1)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy))


YY, XX = np.mgrid[0:H, 0:W].astype(np.float64)


def hand_mask(base, angles, link, thick, palm_w):
    """손바닥(사각형)과 손가락 4개(마디 2개)의 부드러운 마스크."""
    bx, by = base
    m = np.zeros((H, W))
    # 손바닥: 아래쪽에서 위로 뻗는 사각형
    palm = (np.abs(XX - bx) <= palm_w / 2) & (YY >= by) & (YY <= by + 14)
    m = np.maximum(m, palm.astype(float))
    for f in range(4):
        x0 = bx - palm_w / 2 + (f + 0.5) * palm_w / 4
        y0 = by
        a1 = np.deg2rad(angles[f, 0])
        a2 = a1 + np.deg2rad(angles[f, 1])
        x1, y1 = x0 + link[0] * np.sin(a1), y0 - link[0] * np.cos(a1)
        x2, y2 = x1 + link[1] * np.sin(a2), y1 - link[1] * np.cos(a2)
        for (sx, sy, ex, ey) in [(x0, y0, x1, y1), (x1, y1, x2, y2)]:
            d = seg_dist(XX, YY, sx, sy, ex, ey)
            m = np.maximum(m, np.clip(thick / 2 + 0.5 - d, 0, 1))
    return np.clip(m, 0, 1)


def background(rng):
    img = np.zeros((H, W, 3))
    for _ in range(6):
        fx, fy = rng.uniform(0.02, 0.15, 2)
        ph = rng.uniform(0, 2 * np.pi)
        col = rng.uniform(-0.12, 0.12, 3)
        img += np.sin(2 * np.pi * (fx * XX + fy * YY) + ph)[..., None] * col
    img += rng.uniform(0.35, 0.65, 3)
    img += ndimage.gaussian_filter(rng.normal(0, 0.06, (H, W, 3)), (1, 1, 0))
    return np.clip(img, 0, 1)


def composite(bg, layers):
    out = bg.copy()
    for mask, color in layers:
        out = out * (1 - mask[..., None]) + mask[..., None] * np.asarray(color)
    return out


def grad_features(img):
    """LPIPS·DINOv2 대용: 3개 척도의 그래디언트 방향 히스토그램(셀 8x8, 방향 8개)과 색 평균."""
    feats = []
    g = img.mean(axis=2)
    for s in [0.8, 1.6, 3.2]:
        gs = ndimage.gaussian_filter(g, s)
        gx, gy = ndimage.sobel(gs, 1), ndimage.sobel(gs, 0)
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8
        b = np.minimum(ang.astype(int), 7)
        hh, ww = g.shape
        cs = 8
        ny, nx = max(1, hh // cs), max(1, ww // cs)
        hist = np.zeros((ny, nx, 8))
        for k in range(8):
            mk = mag * (b == k)
            hist[..., k] = mk[: ny * cs, : nx * cs].reshape(ny, cs, nx, cs).sum(axis=(1, 3))
        hist /= np.linalg.norm(hist, axis=2, keepdims=True) + 1e-6
        feats.append(hist.ravel())
    colors = ndimage.uniform_filter(img, (8, 8, 1))[::8, ::8].ravel()
    return np.concatenate(feats + [colors])


def feat_dist(a, b):
    fa, fb = grad_features(a), grad_features(b)
    return float(np.mean((fa - fb) ** 2)) * 10


def cos01(a, b):
    fa, fb = grad_features(a), grad_features(b)
    c = float(fa @ fb / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-9))
    return 0.5 * (1 + c)


def ssim(a, b):
    a, b = a.mean(axis=2), b.mean(axis=2)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = ndimage.gaussian_filter(a, 1.5), ndimage.gaussian_filter(b, 1.5)
    saa = ndimage.gaussian_filter(a * a, 1.5) - mu_a ** 2
    sbb = ndimage.gaussian_filter(b * b, 1.5) - mu_b ** 2
    sab = ndimage.gaussian_filter(a * b, 1.5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(m.mean())


def psnr(a, b, mask=None):
    e = (a - b) ** 2
    mse = e.mean() if mask is None else e[mask > 0.5].mean()
    return float(10 * np.log10(1 / max(mse, 1e-10)))


def skin_mask(img):
    """공식 코드 _skin_mask의 HSV 임계값."""
    hsv = rgb_to_hsv(np.clip(img, 0, 1))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 0.12) | (h >= 0.90)) & (s >= 0.20) & (s <= 0.75) & (v >= 0.20) & (v <= 0.98)


def bbox(mask, pad=8):
    ys, xs = np.where(mask > 0.5)
    return max(0, ys.min() - pad), min(H, ys.max() + 1 + pad), max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)


def crop(img, bb):
    return img[bb[0]:bb[1], bb[2]:bb[3]]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = []
    for s in range(N_SCENES):
        bg = background(rng)
        base = (rng.uniform(38, 58), rng.uniform(52, 62))
        angles = np.stack([rng.uniform(-25, 25, 4), rng.uniform(0, 50, 4)], axis=1)
        obj_c = (base[0] + rng.uniform(-14, 14), base[1] - rng.uniform(26, 34))
        obj_mask = np.clip(9.5 - np.hypot(XX - obj_c[0], YY - obj_c[1]), 0, 1)
        obj_col = rng.uniform(0.1, 0.9, 3)
        skin = np.array([0.85, 0.62, 0.50]) + rng.uniform(-0.05, 0.05, 3)
        robot_col = np.array([0.72, 0.74, 0.78])
        human = hand_mask(base, angles, (12, 10), 7.0, 26)
        robot = hand_mask(base, angles, (13, 11), 4.5, 22)
        x = composite(bg, [(obj_mask, obj_col), (human, skin)])
        y = composite(bg, [(obj_mask, obj_col), (robot, robot_col)])
        roi = np.maximum(human, robot) > 0.5
        bgm = ~roi
        obj_dil = ndimage.binary_dilation(obj_mask > 0.5, iterations=12)
        obj_bb = bbox(obj_dil)
        roi_bb = bbox(roi)

        def bg_variant(level):
            if level == 0:
                return bg
            if level == 1:
                return np.clip(ndimage.gaussian_filter(bg, (0.7, 0.7, 0)) + 0.04, 0, 1)
            r2 = np.random.default_rng(SEED + 1000 + s)
            regen = ndimage.gaussian_filter(r2.normal(0, 0.06, (H, W, 3)), (1, 1, 0))
            return np.clip(ndimage.gaussian_filter(bg, (1.2, 1.2, 0)) + 0.08 + regen, 0, 1)

        cands = []
        for d, b, c in itertools.product(DELTAS, BG_LEVELS, COLOR_LEVELS):
            sign = rng.choice([-1, 1], size=(4, 2))
            ang = angles + d * sign
            ang[:, 1] = np.clip(ang[:, 1], -10, 90)
            err = float(np.mean(np.abs(ang - angles)))
            col = robot_col if c == 0 else robot_col * 0.55
            rm = hand_mask(base, ang, (13, 11), 4.5, 22)
            img = composite(bg_variant(b), [(obj_mask, obj_col), (rm, col)])
            cands.append({"kind": "grid", "delta": d, "bg": b, "color": c, "joint_err": err, "img": img})
        cands.append({"kind": "no_edit", "delta": None, "bg": 0, "color": 0, "joint_err": None, "img": x})
        cands.append({"kind": "removed_only", "delta": None, "bg": 0, "color": 0, "joint_err": None,
                      "img": composite(bg, [(obj_mask, obj_col)])})
        other = hand_mask(base, angles, (9, 7), 7.5, 28)  # 손가락이 짧고 두꺼운 다른 로봇
        cands.append({"kind": "wrong_embodiment", "delta": 0, "bg": 0, "color": 0, "joint_err": 0.0,
                      "img": composite(bg, [(obj_mask, obj_col), (other, [0.15, 0.15, 0.17])])})
        for cd in cands:
            im = cd.pop("img")
            cd.update({
                "scene": s,
                "PSNR_Full": psnr(im, y), "PSNR_ROI": psnr(im, y, roi), "PSNR_BG": psnr(im, y, bgm),
                "SSIM_Full": ssim(im, y),
                "LPIPSproxy_Full": feat_dist(im, y),
                "LPIPSproxy_ROI": feat_dist(crop(im, roi_bb), crop(y, roi_bb)),
                "Struct": cos01(crop(im, roi_bb), crop(y, roi_bb)),
                "Interaction": 1 - feat_dist(crop(x, obj_bb), crop(im, obj_bb)),
                "Removal": 1 - float((skin_mask(im) & roi).sum()) / float(roi.sum()),
            })
            rows.append(cd)
        # 배경 자체의 살색 오탐
        rows[-1]["bg_skin_false_pos_in_roi"] = float((skin_mask(y) & roi).sum()) / float(roi.sum())

    metrics = ["PSNR_Full", "PSNR_ROI", "PSNR_BG", "SSIM_Full", "LPIPSproxy_Full", "LPIPSproxy_ROI",
               "Struct", "Interaction", "Removal"]
    lower = {"LPIPSproxy_Full", "LPIPSproxy_ROI"}
    grid = [r for r in rows if r["kind"] == "grid"]

    def spearman_vs_err(sub):
        out = {}
        err = np.array([r["joint_err"] for r in sub])
        for m in metrics:
            v = np.array([r[m] for r in sub]) * (-1 if m in lower else 1)
            # 지표가 좋을수록 오차가 작아야 하므로, 좋은 지표와 오차의 상관이 -1에 가까우면 이상적
            out[m] = round(float(stats.spearmanr(v, err).statistic), 3)
        return out

    res = {"seed": SEED, "n_scenes": N_SCENES, "deltas_deg": DELTAS, "bg_levels": BG_LEVELS,
           "candidates_per_scene": len(DELTAS) * len(BG_LEVELS) * len(COLOR_LEVELS) + 3}
    # 장면 안에서 순위 상관을 구해 장면 평균
    per_scene = {"all_grid": [], "bg0_color0": []}
    for s in range(N_SCENES):
        g = [r for r in grid if r["scene"] == s]
        per_scene["all_grid"].append(spearman_vs_err(g))
        per_scene["bg0_color0"].append(spearman_vs_err([r for r in g if r["bg"] == 0 and r["color"] == 0]))
    res["spearman_good_metric_vs_joint_err"] = {
        k: {m: round(float(np.mean([d[m] for d in v])), 3) for m in metrics} for k, v in per_scene.items()}

    # 쌍 비교: 같은 장면 안 두 후보 중 관절 오차가 작은 쪽을 지표가 더 좋게 매기는 비율
    def concord(sub_pairs_filter):
        out = {}
        for m in metrics:
            ok = tot = 0
            for s in range(N_SCENES):
                g = [r for r in grid if r["scene"] == s]
                for a, b in itertools.combinations(g, 2):
                    if a["joint_err"] == b["joint_err"] or not sub_pairs_filter(a, b):
                        continue
                    better = a if a["joint_err"] < b["joint_err"] else b
                    worse = b if better is a else a
                    va, vb = better[m], worse[m]
                    if m in lower:
                        va, vb = -va, -vb
                    tot += 1
                    ok += int(va > vb)
            out[m] = round(ok / tot, 3)
        return out

    res["pair_concordance"] = {
        "same_bg_same_color": concord(lambda a, b: a["bg"] == b["bg"] and a["color"] == b["color"]),
        "same_bg_color0": concord(lambda a, b: a["bg"] == b["bg"] and a["color"] == b["color"] == 0),
        "same_bg_color1": concord(lambda a, b: a["bg"] == b["bg"] and a["color"] == b["color"] == 1),
        "pose_better_but_bg_worse": concord(lambda a, b: (a["joint_err"] < b["joint_err"]) == (a["bg"] > b["bg"]) and a["bg"] != b["bg"]),
    }

    # 평균 지표 값: 관절 오차 0/50도, 배경 0/2, 특수 후보
    def mean_of(filt):
        sub = [r for r in rows if filt(r)]
        return {m: round(float(np.mean([r[m] for r in sub])), 4) for m in metrics}

    res["means"] = {
        "exact(d0,bg0,c0)": mean_of(lambda r: r["kind"] == "grid" and r["delta"] == 0 and r["bg"] == 0 and r["color"] == 0),
        "pose_err_35(d35,bg0,c0)": mean_of(lambda r: r["kind"] == "grid" and r["delta"] == 35 and r["bg"] == 0 and r["color"] == 0),
        "pose_err_50(d50,bg0,c0)": mean_of(lambda r: r["kind"] == "grid" and r["delta"] == 50 and r["bg"] == 0 and r["color"] == 0),
        "bg_change_1(d0,bg1,c0)": mean_of(lambda r: r["kind"] == "grid" and r["delta"] == 0 and r["bg"] == 1 and r["color"] == 0),
        "bg_change_2(d0,bg2,c0)": mean_of(lambda r: r["kind"] == "grid" and r["delta"] == 0 and r["bg"] == 2 and r["color"] == 0),
        "color_shift(d0,bg0,c1)": mean_of(lambda r: r["kind"] == "grid" and r["delta"] == 0 and r["bg"] == 0 and r["color"] == 1),
        "no_edit": mean_of(lambda r: r["kind"] == "no_edit"),
        "removed_only": mean_of(lambda r: r["kind"] == "removed_only"),
        "wrong_embodiment": mean_of(lambda r: r["kind"] == "wrong_embodiment"),
    }
    # 특수 후보가 격자 후보 전체(30개) 가운데 몇 등인지(장면 평균, 1 = 가장 좋음)
    ranks = {}
    for kind in ["no_edit", "removed_only", "wrong_embodiment"]:
        ranks[kind] = {}
        for m in metrics:
            rs = []
            for s in range(N_SCENES):
                g = [r[m] for r in grid if r["scene"] == s]
                v = [r[m] for r in rows if r["scene"] == s and r["kind"] == kind][0]
                if m in lower:
                    rs.append(1 + sum(1 for q in g if q < v))
                else:
                    rs.append(1 + sum(1 for q in g if q > v))
            ranks[kind][m] = round(float(np.mean(rs)), 1)
    res["special_rank_among_30_grid"] = ranks
    res["bg_skin_false_pos_in_roi_mean"] = round(float(np.mean([r.get("bg_skin_false_pos_in_roi", np.nan) for r in rows if "bg_skin_false_pos_in_roi" in r])), 4)
    res["psnr_cap_note"] = "MSE 하한 1e-10이라 완전히 같은 이미지의 PSNR은 100 dB로 적힌다"
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(HERE, "metric_toy_results.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ["spearman_good_metric_vs_joint_err", "pair_concordance", "means",
                                          "special_rank_among_30_grid", "bg_skin_false_pos_in_roi_mean", "seconds"]}, indent=1))


if __name__ == "__main__":
    main()
