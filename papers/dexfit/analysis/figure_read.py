"""원문 PDF의 그림 3(관절 추종)과 그림 7(b)(토크·누적 회전각)에서 곡선 값을 읽는다 (그림 판독 값).

두 그림 모두 곡선은 PDF 안의 비트맵이고 눈금 숫자는 PDF 글자다. 눈금 글자의 위치로 축을 맞추고,
비트맵에서 곡선 색(그림 3: 파랑·빨강, 그림 7(b): 초록·빨강)의 화소를 열마다 중앙값으로 모아 곡선으로 바꾼다.

그림 3: 관절 8개(엄지·검지 J1–J4)마다 두 곡선의 RMSE, 시간 지연(RMSE를 가장 작게 하는 이동), 지연을 보정한 뒤의
        RMSE, 평균 차이를 낸다. 어느 색이 늦는지로 장갑(먼저)과 로봇 손(나중)을 가른다. 검지 굽힘 관절 J2–J4로
        평면 손끝 위치 오차도 낸다(마디 길이 45·25·20 mm 가정, 논문에 없음).
그림 7(b): 누적 회전각이 100–430°를 처음 넘는 시각, 구간별 평균 회전 속도, 1초 창 속도가 10 deg/s 아래로
        처음 내려가는 시각, 음영 구간(벡터 사각형)의 시작·끝, 구간별 토크 중앙값을 낸다.

실행: python3 analysis/figure_read.py   (PyMuPDF, numpy. paper/paper.pdf 필요: README의 curl 줄로 받음)
결과: analysis/figure_read_results.json
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "analysis" / "figure_read_results.json"
NAMES = ["thumb J1", "thumb J2", "thumb J3", "thumb J4", "index J1", "index J2", "index J3", "index J4"]
LINK_MM = (45.0, 25.0, 20.0)  # 검지 근위·중간·원위 마디 길이 가정
DT = 0.002  # 판독 곡선을 다시 표본화하는 간격 (s)


def spans(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                x0, y0, x1, y1 = s["bbox"]
                t = s["text"].strip()
                if t:
                    out.append(((x0 + x1) / 2, (y0 + y1) / 2, t))
    return out


def num(t):
    try:
        return float(t.replace("\u2212", "-"))
    except ValueError:
        return None


def image_on(page, box):
    """페이지 좌표 box를 가장 많이 덮는 그림의 (xref, rect)."""
    best = None
    for img in page.get_images(full=True):
        for rc in page.get_image_rects(img[0]):
            w = min(rc.x1, box[2]) - max(rc.x0, box[0])
            h = min(rc.y1, box[3]) - max(rc.y0, box[1])
            a = max(w, 0) * max(h, 0)
            if best is None or a > best[0]:
                best = (a, img[0], rc)
    return best[1], best[2]


def pixels(doc, xref):
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n < 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(int)


def column_median(mask, rowy):
    out = np.full(mask.shape[1], np.nan)
    for j in range(mask.shape[1]):
        k = np.nonzero(mask[:, j])[0]
        if len(k):
            out[j] = np.median(rowy[k])
    return out


def best_lag(a, b, max_steps=75):
    """b가 a보다 lag만큼 늦다고 보고 RMSE를 가장 작게 하는 lag(s)와 그때의 RMSE."""
    best = None
    for k in range(-max_steps, max_steps + 1):
        d = a[: len(a) - k] - b[k:] if k >= 0 else a[-k:] - b[: len(b) + k]
        e = float(np.sqrt(np.mean(d ** 2)))
        if best is None or e < best[1]:
            best = (k * DT, e)
    return best


def fingertip(q2, q3, q4):
    l1, l2, l3 = LINK_MM
    a1, a2, a3 = np.radians(q2), np.radians(q2 + q3), np.radians(q2 + q3 + q4)
    return np.stack([l1 * np.cos(a1) + l2 * np.cos(a2) + l3 * np.cos(a3), l1 * np.sin(a1) + l2 * np.sin(a2) + l3 * np.sin(a3)], 1)


def fig3(doc):
    page = doc[1]
    sp = spans(page)
    xt = sorted((num(t), cx) for cx, cy, t in sp if 395 < cx < 560 and 261 < cy < 272 and t in list("012345"))
    tfit = np.polyfit([c for _, c in xt], [v for v, _ in xt], 1)
    yt = sorted((cy, num(t)) for cx, cy, t in sp if 395 < cx < 407.5 and 50 < cy < 262 and num(t) is not None)
    groups = [yt[i:i + 3] for i in range(0, len(yt), 3)]
    assert len(groups) == 8, len(groups)
    xref, rc = image_on(page, (407, 52, 557, 262))
    a = pixels(doc, xref)
    H, W, _ = a.shape
    colx = rc.x0 + (np.arange(W) + 0.5) * rc.width / W
    rowy = rc.y0 + (np.arange(H) + 0.5) * rc.height / H
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    masks = {"blue": (B > 140) & (R < 110) & (B - R > 60), "red": (R > 140) & (G < 120) & (B < 120) & (R - G > 60)}
    dark = a.mean(2) < 110
    plot_cols = (colx > 410) & (colx < 555)
    frac = dark[:, plot_cols].mean(1)
    lines = rowy[frac > 0.3]
    centers, cur = [], [lines[0]] if len(lines) else []
    for y in lines[1:]:
        if y - cur[-1] > 2:
            centers.append(float(np.mean(cur)))
            cur = [y]
        else:
            cur.append(y)
    if cur:
        centers.append(float(np.mean(cur)))
    bands = [(lo, hi) for lo, hi in zip(centers[:-1], centers[1:]) if hi - lo > 15]
    band_source = "그림 안 가로 테두리 검출"
    if len(bands) != 8:  # 테두리를 못 찾으면 v1 PDF에서 읽어 둔 부분 그림 경계(페이지 좌표)를 쓴다
        bands = [(54.3, 80.2), (80.6, 106.7), (107.1, 132.0), (133.4, 158.3), (159.8, 184.7), (186.2, 211.1),
                 (212.5, 237.5), (238.9, 262.1)]
        band_source = "v1 PDF에서 읽어 둔 경계"
    t_col = np.polyval(tfit, colx)
    ok = (t_col >= 0) & (t_col <= 5)
    tt = np.arange(0, 5, DT)
    curves, out = {}, {}
    for (lo, hi), nm, grp in zip(bands, NAMES, groups):
        afit = np.polyfit([c for c, _ in grp], [v for _, v in grp], 1)
        rows = (rowy > lo + 0.6) & (rowy < hi - 0.6)
        cv = {}
        for cname, m in masks.items():
            ys = column_median(m[rows], rowy[rows])
            ang = np.polyval(afit, ys)
            good = ok & ~np.isnan(ang)
            cv[cname] = (np.interp(tt, t_col[good], ang[good]), float(good.sum() / ok.sum()))
        curves[nm] = cv
    # 어느 색이 늦는가: 움직임이 20° 넘는 관절에서 red가 blue보다 늦는 지연의 중앙값
    lags = [best_lag(curves[n]["blue"][0], curves[n]["red"][0])[0] for n in NAMES
            if np.ptp(curves[n]["blue"][0]) > 20]
    glove_color = "blue" if np.median(lags) > 0 else "red"
    robot_color = "red" if glove_color == "blue" else "blue"
    for nm in NAMES:
        g, cg = curves[nm][glove_color]
        rb, cr = curves[nm][robot_color]
        lag, e_lag = best_lag(g, rb)
        out[nm] = {"rmse_raw": round(float(np.sqrt(np.mean((g - rb) ** 2))), 2), "lag_ms": round(1000 * lag),
                   "rmse_lag_comp": round(e_lag, 2), "mean_offset": round(float(np.mean(g - rb)), 2),
                   "glove_range": [round(float(g.min()), 1), round(float(g.max()), 1)],
                   "robot_range": [round(float(rb.min()), 1), round(float(rb.max()), 1)],
                   "coverage_glove": round(cg, 3), "coverage_robot": round(cr, 3)}
    # 검지 손끝(평면, J2–J4)
    qg = [curves[f"index J{i}"][glove_color][0] for i in (2, 3, 4)]
    qr = [curves[f"index J{i}"][robot_color][0] for i in (2, 3, 4)]
    pg, pr = fingertip(*qg), fingertip(*qr)
    raw = float(np.sqrt(np.mean(np.sum((pg - pr) ** 2, 1))))
    lag = int(round(np.median([out[f"index J{i}"]["lag_ms"] for i in (2, 3, 4)]) / 1000 / DT))
    pr_shift = fingertip(*[q[lag:] for q in qr])
    comp = float(np.sqrt(np.mean(np.sum((pg[: len(pg) - lag] - pr_shift) ** 2, 1))))
    reach = float(np.ptp(np.linalg.norm(pg, axis=1)))
    return {"image_xref": xref, "image_rect": [round(v, 1) for v in rc], "glove_color": glove_color,
            "bands_page_y": [[round(lo, 1), round(hi, 1)] for lo, hi in bands], "band_source": band_source,
            "time_axis_s_per_pt": round(float(tfit[0]), 5), "joints": out,
            "index_fingertip_mm": {"links_mm_assumed": LINK_MM, "rmse_raw": round(raw, 1),
                                   "rmse_after_common_lag": round(comp, 1), "common_lag_ms": round(lag * DT * 1000),
                                   "glove_tip_radius_range_mm": round(reach, 1)},
            "note": "그림 판독 값. 곡선이 겹친 열은 아래 곡선이 가려 보간함. 시간 0–5 s 구간 전체로 계산"}


def fig7b(doc):
    page = doc[5]
    sp = spans(page)
    xt = sorted((num(t), cx) for cx, cy, t in sp if 80 < cx < 275 and 289 < cy < 300 and num(t) is not None)
    ang = sorted((cy, num(t)) for cx, cy, t in sp if 278 < cx < 289 and 210 < cy < 292 and num(t) is not None)
    tor = sorted((cy, num(t)) for cx, cy, t in sp if 64 < cx < 78 and 205 < cy < 292 and num(t) is not None)
    tfit = np.polyfit([c for _, c in xt], [v for v, _ in xt], 1)
    afit = np.polyfit([c for c, _ in ang], [v for _, v in ang], 1)
    qfit = np.polyfit([c for c, _ in tor], [v for _, v in tor], 1)
    shade = [d["rect"] for d in page.get_drawings()
             if d.get("fill") and tuple(round(c, 2) for c in d["fill"]) == (1.0, 0.0, 0.0)
             and (d.get("fill_opacity") or 1) < 0.9 and d["rect"].width > 30]
    assert len(shade) == 1, shade
    s0, s1 = float(np.polyval(tfit, shade[0].x0)), float(np.polyval(tfit, shade[0].x1))
    xref, rc = image_on(page, (80, 208, 270, 290))
    a = pixels(doc, xref)
    H, W, _ = a.shape
    colx = rc.x0 + (np.arange(W) + 0.5) * rc.width / W
    rowy = rc.y0 + (np.arange(H) + 0.5) * rc.height / H
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    legend = (colx[None, :] < 165) & (rowy[:, None] < 223)  # 왼쪽 위 범례 상자
    green = (G > 100) & (R < 90) & (B < 90) & (G - R > 50) & ~legend
    red = (R > 120) & (G < 90) & (B < 90) & ~legend
    t = np.polyval(tfit, colx)
    angv = np.polyval(afit, column_median(green, rowy))
    torq = np.polyval(qfit, column_median(red, rowy))
    ok = ~np.isnan(angv) & (t >= 0)
    tt = np.arange(0, float(t[ok].max()), 0.01)
    A = np.interp(tt, t[ok], angv[ok])
    cross = {}
    for thr in (100, 200, 300, 350, 400, 430):
        idx = np.nonzero(A >= thr)[0]
        cross[str(thr)] = round(float(tt[idx[0]]), 2) if len(idx) else None
    seg = {}
    edges = [0.0, cross["300"], cross["350"], cross["400"], cross["430"]]
    labels = ["0-300", "300-350", "350-400", "400-430"]
    for lab, e0, e1 in zip(labels, edges[:-1], edges[1:]):
        a0 = 0.0 if e0 == 0 else float(lab.split("-")[0])
        seg[lab] = round((float(lab.split("-")[1]) - a0) / (e1 - e0), 2)
    # 1초 창 속도
    win = 100
    vel = np.array([np.polyfit(tt[i:i + win], A[i:i + win], 1)[0] for i in range(0, len(tt) - win)])
    tv = tt[: len(vel)] + 0.5
    below = np.nonzero((tv > 5) & (vel < 10))[0]
    okq = ~np.isnan(torq) & (t >= 0)
    tq = {}
    for lab, e0, e1 in (("0-10", 0, 10), ("10-20", 10, 20), ("20-shade", 20, s0), ("shade-30", s0, 30), ("30-end", 30, 40)):
        m = okq & (t >= e0) & (t < e1)
        tq[lab] = {"median": round(float(np.median(torq[m])), 1), "p90": round(float(np.percentile(torq[m], 90)), 1)}
    at = {}
    for ts in (s0, 26.45, 30.0):
        at[f"{ts:.2f}" if ts != s0 else "shade_start"] = round(float(np.interp(ts, tt, A)), 1)
    at["26.45"] = at.pop("26.45")
    return {"image_xref": xref, "image_rect": [round(v, 1) for v in rc], "shade_s": [round(s0, 2), round(s1, 2)],
            "crossing_s": cross, "segment_velocity_deg_s": seg,
            "first_time_vel_below_10_after_5s": round(float(tv[below[0]]), 2) if len(below) else None,
            "angle_at": at, "angle_max": round(float(A.max()), 1), "t_end": round(float(tt[-1]), 2),
            "torque_mNm": tq, "note": "그림 판독 값. 초록 = 누적 회전각(오른쪽 축), 빨강 = Z축 토크(왼쪽 축), 범례 상자는 뺌"}


def main():
    doc = pymupdf.open(PDF)
    res = {"paper": "arXiv:2612.10136 v1", "fig3": fig3(doc), "fig7b": fig7b(doc)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
