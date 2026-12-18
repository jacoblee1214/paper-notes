# DexFIT (arXiv:2612.10136, IROS 2026) 분석 노트

*DexFIT: Force Informed Transfer for Dexterous Manipulation using Kinematically Isomorphic Tactile Glove* (arXiv v1, 2026-12-07, IROS 2026, DOI 10.1109/IROS61738.2026.11777583)를 표 재계산과 유의성, 원문 그림의 곡선 판독, 식의 단위 분석, 직접 짠 1D U-Net 확인, 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2612.10136에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 결과의 재현에는 하드웨어가 필요합니다.** DexFIT 장갑, 16자유도 로봇 손과 그 센서, 힘·토크 센서, 카메라와 전구 소켓이 필요하고, 저장소(https://github.com/JayLee00/Dex-FIT)에는 프로젝트 페이지 파일만 있어 데이터와 학습·제어 코드가 없습니다(2026-12-18 확인).
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 수 초, 그림 판독은 수 초(원문 PDF 필요), U-Net 확인은 약 15초입니다. GPU가 필요 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 시스템, 방법, 실험, 주장과 증거의 틈 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 표 재계산 V1–V14, 그림 3·그림 7(b) 판독, 식 (1)–(3) 단위, U-Net 확인 T1–T2, 일관성 검사 K1–K12, 검정력 |
| `analysis/04_claim_verification.md` | 주장 C1–C20 판정, 프로젝트 페이지와의 차이 D1–D9, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy). `figure_read_results.json`이 있으면 판독 값을 함께 씀 |
| `analysis/figure_read.py` | 그림 3과 그림 7(b)의 비트맵 곡선 판독 (PyMuPDF, numpy). 원문 PDF가 `paper/paper.pdf`에 있어야 돕니다 |
| `analysis/check_unet.py` | 직접 짠 1D U-Net으로 채널 (64, 127, 256)과 GroupNorm 확인, CPU 학습·추론 시간 측정 (torch) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf torch
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2612.10136v1   # figure_read.py에만 필요
python3 analysis/figure_read.py
python3 analysis/recompute.py
python3 analysis/check_unet.py
python3 analysis/plot_figures.py
```

`recompute.py`는 원문 행 번호를 찾으려고 `paper/paper.txt`(`pdftotext -layout paper/paper.pdf`)를 읽습니다.

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0)이고 원문 1쪽에 IEEE 저작권 표시가 있어 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치와 그림 판독 값으로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. `check_unet.py`의 U-Net은 Diffusion Policy가 설명한 구조를 따라 직접 짠 모듈이고 공식 코드가 아닙니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
