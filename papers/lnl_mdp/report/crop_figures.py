"""논문 그림을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (잡음 에일리어싱과 LNL-MDP 도식, 원문 2쪽)
  paper_fig2.png : 그림 2 (Gymnasium 온라인 미세조정 곡선, 원문 8쪽)
  paper_fig3.png : 그림 3 (Robomimic 온라인 미세조정 곡선, 원문 8쪽)
  paper_fig4.png : 그림 4 (π0 미세조정과 분리 비평가 소거, 원문 10쪽)
  paper_fig9.png : 그림 9 (소거와 민감도 곡선, 원문 26쪽)

고른 이유: 저작자 본인이 만든 도식과 학습 곡선이며 사진, 사람, 시뮬레이터·렌더 화면, 상표 이미지가 아니다.
라이선스: arXiv abs 페이지의 링크가 CC BY 4.0(creativecommons.org/licenses/by/4.0/)이고 원문 PDF 첫쪽·끝쪽에
저작권 표시나 'All rights reserved' 문구가 없다. 공개본에도 넣되 출처와 라이선스를 적는다.
잘라낸 영역은 이미지 객체의 경계 상자 주변이며 캡션 글자는 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (1, (130, 62, 482, 175)),    # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig2.png": (7, (104, 168, 510, 264)),
    "paper_fig3.png": (7, (104, 292, 510, 398)),
    "paper_fig4.png": (9, (104, 68, 510, 180)),
    "paper_fig9.png": (25, (104, 452, 510, 561)),
}


def trim(img: Image.Image) -> Image.Image:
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
