"""논문 그림 한 조각을 원문 PDF에서 잘라 report/figures/paper_fig2_dit.png 로 저장한다.

  paper_fig2_dit.png : 그림 2(SyncWorld 구조)의 오른쪽 'DiT Block' 도식 부분(원문 4쪽). 글자와 블록만 있는 도식이다.

고른 이유: 그림 2의 왼쪽(보정 에피소드·이력 프레임)과 오른쪽 끝(미래 영상)에는 로봇 사진과 렌더 프레임이 있어서 잘라 냈다.
라이선스: arXiv abs 페이지 CC BY 4.0(2026-12-05 확인), 원문 PDF에 저작권 표시 없음. 출처 표기: © 저자(Yang 외), CC BY 4.0, arXiv:2609.09155.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {"paper_fig2_dit.png": (3, (334, 91, 419, 218))}  # 0-based 쪽, 영역(pt)


def trim(img):
    bg = Image.new("RGB", img.size, (255, 255, 255))
    box = ImageChops.difference(img.convert("RGB"), bg).getbbox()
    return img.crop(box) if box else img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    for name, (page_idx, (x0, y0, x1, y1)) in JOBS.items():
        pix = doc[page_idx].get_pixmap(dpi=300, clip=pymupdf.Rect(x0, y0, x1, y1))
        tmp = OUT / (name + ".tmp.png")
        pix.save(tmp)
        img = trim(Image.open(tmp))
        img.save(OUT / name)
        tmp.unlink()
        print("wrote", OUT / name, img.size)


if __name__ == "__main__":
    main()
