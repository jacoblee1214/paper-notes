"""논문 그림에서 차트와 도식만 잘라 report/figures/에 저장한다 (원문 PDF의 벡터 영역을 300 dpi로 래스터화).

  paper_fig2.png   : 그림 2 선형 LAM 개요 도식 (원문 4쪽)
  paper_fig3bc.png : 그림 3의 (b) PSNR 막대와 (c) 분산·NMSE 곡선만 (원문 6쪽). (a)는 Bridge V2 데이터셋 프레임이라 뺌
  paper_fig5.png   : 그림 5 보조 목적 효과 차트 (원문 8쪽)
  paper_fig6.png   : 그림 6 격자 세계 도식과 결과 차트 (원문 9쪽)

고른 이유: 저자가 만든 도식과 그래프다. 그림 1(데이터셋 프레임 썸네일), 그림 3(a), 그림 4(a)(Bridge V2 프레임)는 제외했다.
라이선스: arXiv abs 페이지 CC BY 4.0, 원문 PDF에 저작권 표시 없음. 공개본에 넣을 때 출처를 적는다(© 저자, CC BY 4.0, 출처 arXiv:2605.20223).
자른 영역에는 캡션 글자를 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow). paper/paper.pdf가 필요하다(README의 curl 명령).
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig2.png": (3, (108, 78, 500, 195)),      # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3bc.png": (5, (250, 70, 505, 188)),
    "paper_fig5.png": (7, (108, 70, 505, 169)),
    "paper_fig6.png": (8, (108, 70, 512, 200)),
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
