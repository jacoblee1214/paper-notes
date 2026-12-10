"""그림 2·3(온라인 미세조정 곡선)의 평균 곡선 끝값을 원문 PDF의 래스터 그림에서 읽는다.

입력: paper/paper.pdf (arXiv:2611.07275v1), 8쪽의 그림 2 세 패널과 그림 3 네 패널.
방법: 내장 래스터 이미지를 꺼내 축 눈금 위치로 y축을 보정하고, 방법별 선 색(빨강 LARBRID,
      파랑 DSRL, 주황 IDQL, 초록 DPPO)에 가까운 픽셀의 평균 y를 구한다. 음영(표준오차 띠)은 읽지 않는다.
출력: analysis/digitize_results.json (끝 지점 값, 마지막 10% 구간 평균)

이 값은 그림에서 읽은 값이라 눈금 수준의 오차(그래프 눈금 간격의 1~2%)가 있다.
실행: python3 analysis/digitize_curves.py   (pymupdf, Pillow, numpy)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "analysis" / "digitize_results.json"

# (이미지 순번, 패널 이름, 눈금 값(위에서 아래), 단위 배율, 보고할 방법)
PANELS = [
    (0, "Halfcheetah", [6.0, 5.4, 4.8, 4.2, 3.6], 1e3, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
    (1, "Walker", [4.0, 3.2, 2.4, 1.6, 0.8], 1e3, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
    (2, "Hopper", [3.0, 2.4, 1.8, 1.2, 0.6], 1e3, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
    (3, "Lift", [1.0, 0.75, 0.5, 0.25, 0.0], 1.0, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
    (4, "Can", [1.0, 0.75, 0.5, 0.25, 0.0], 1.0, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
    (5, "Square", [1.0, 0.75, 0.5, 0.25, 0.0], 1.0, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
    (6, "Transport", [1.0, 0.75, 0.5, 0.25, 0.0], 1.0, ["LARBRID", "DSRL", "IDQL", "DPPO"]),
]
COLORS = {"LARBRID": (255, 0, 0), "DSRL": (0, 0, 255), "IDQL": (255, 165, 0), "DPPO": (0, 128, 0)}


def load_images():
    doc = pymupdf.open(PDF)
    imgs = []
    for img in doc[7].get_images(full=True):
        xref, smask = img[0], img[1]
        pix = pymupdf.Pixmap(doc, xref)
        if smask:
            pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, smask))
        png = pix.tobytes("png")
        from io import BytesIO
        im = Image.open(BytesIO(png)).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        imgs.append(np.array(bg.convert("RGB")).astype(int))
    return imgs


def axes_box(im):
    h, w, _ = im.shape
    dark = im.sum(2) < 150
    rows = np.where(dark.sum(1) > 0.3 * w)[0]
    cols = np.where(dark.sum(0) > 0.4 * h)[0]
    return cols[0], cols[-1], rows[0], rows[-1]


def tick_rows(im, x0, y0, y1):
    dark = im.sum(2) < 250
    best = []
    for x in range(x0 - 12, x0 - 1):
        ys = np.where(dark[y0 - 5:y1 + 25, x])[0] + (y0 - 5)
        # 연속 구간의 중앙값
        groups, cur = [], []
        for y in ys:
            if cur and y - cur[-1] > 1:
                groups.append(np.mean(cur)); cur = []
            cur.append(y)
        if cur:
            groups.append(np.mean(cur))
        if len(groups) == 5:
            best = groups
            break
    return best


def main():
    imgs = load_images()
    res = {}
    for idx, name, tick_vals, scale, methods in PANELS:
        im = imgs[idx]
        x0, x1, y0, y1 = axes_box(im)
        ticks = tick_rows(im, x0, y0, y1)
        if len(ticks) != 5:
            print("눈금 검출 실패", name, ticks, file=sys.stderr)
            continue
        slope = (tick_vals[0] - tick_vals[-1]) / (ticks[0] - ticks[-1])

        def val(y):
            return (tick_vals[0] + (y - ticks[0]) * slope) * scale

        per = {}
        span = x1 - x0
        for m in methods:
            c = np.array(COLORS[m])

            def at(xs):
                vals = []
                for x in xs:
                    sub = im[y0 + 3:y1 - 2, x - 1:x + 2, :]
                    d = np.abs(sub - c).sum(2)
                    ys = np.where(d.min(1) < 70)[0]
                    if len(ys):
                        vals.append(val(ys.mean() + y0 + 3))
                return vals

            last = at(range(int(x1 - 0.03 * span), int(x1 - 0.005 * span)))
            tail = at(range(int(x1 - 0.10 * span), int(x1 - 0.005 * span)))
            per[m] = {
                "end": round(float(np.mean(last)), 4) if last else None,
                "tail10_mean": round(float(np.mean(tail)), 4) if tail else None,
            }
        res[name] = per
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()


# ---- 분리 비평가(SC) 소거 곡선: 그림 4(d) = 그림 9(a)(xref 837), 그림 9(b)(xref 842) ----
SC_PANELS = [
    (837, "Halfcheetah_SC", [6.0, 5.4, 4.8, 4.2], 1e3),
    (842, "Walker_SC", [4.0, 3.6, 3.2, 2.8], 1e3),
]


def load_xref(doc, xref):
    from io import BytesIO
    # 이미지 객체 번호로 래스터를 꺼낸다(마스크가 있으면 흰 배경에 합성)
    for page in doc:
        for img in page.get_images(full=True):
            if img[0] == xref:
                pix = pymupdf.Pixmap(doc, xref)
                if img[1]:
                    pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, img[1]))
                im = Image.open(BytesIO(pix.tobytes("png"))).convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                bg.alpha_composite(im)
                return np.array(bg.convert("RGB")).astype(int)
    raise KeyError(xref)


def tick_rows_n(im, x0, y0, y1, n):
    dark = im.sum(2) < 250
    for x in range(x0 - 12, x0 - 1):
        ys = np.where(dark[y0 - 5:y1 + 25, x])[0] + (y0 - 5)
        groups, cur = [], []
        for y in ys:
            if cur and y - cur[-1] > 1:
                groups.append(np.mean(cur)); cur = []
            cur.append(y)
        if cur:
            groups.append(np.mean(cur))
        if len(groups) == n:
            return groups
    return []


def sc_main():
    doc = pymupdf.open(PDF)
    res = {}
    for xref, name, tick_vals, scale in SC_PANELS:
        im = load_xref(doc, xref)
        x0, x1, y0, y1 = axes_box(im)
        ticks = tick_rows_n(im, x0, y0, y1, len(tick_vals))
        if len(ticks) != len(tick_vals):
            print("눈금 검출 실패", name, ticks, file=sys.stderr)
            continue
        slope = (tick_vals[0] - tick_vals[-1]) / (ticks[0] - ticks[-1])
        span = x1 - x0
        per = {}
        for label, c in (("LARBRID", (255, 0, 0)), ("LARBRID-SC", (165, 42, 42))):
            vals = []
            for x in range(int(x1 - 0.10 * span), int(x1 - 0.005 * span)):
                sub = im[y0 + 3:y1 - 2, x - 1:x + 2, :]
                d = np.abs(sub - np.array(c)).sum(2)
                ys = np.where(d.min(1) < 50)[0]
                if len(ys):
                    vals.append((tick_vals[0] + (ys.mean() + y0 + 3 - ticks[0]) * slope) * scale)
            per[label] = {"tail10_mean": round(float(np.mean(vals)), 1) if vals else None, "n_cols": len(vals)}
        res[name] = per
        print(name, per)
    return res


if __name__ == "__main__":
    sc = sc_main()
    r = json.loads(OUT.read_text())
    r["SC_ablation"] = sc
    OUT.write_text(json.dumps(r, indent=2, ensure_ascii=False))
