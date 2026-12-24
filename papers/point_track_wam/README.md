# JOPAT (arXiv:2605.23856, NeurIPS 2026) 분석 노트

*Point Tracking Improves World Action Models* (arXiv v1, 2026-05-22, NeurIPS 2026 포스터)를 표 재계산과 시행 수 격자 검사, 실로봇 층화 검정, 그림 5 벡터 판독, 직접 짠 CPU 토이(픽셀 목표 대 궤적 목표의 표현), 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.23856에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 수치의 재현에는 코드와 GPU, 로봇이 필요합니다.** 공식 코드와 프로젝트 페이지는 2026-12-24 기준 확인하지 못했고, 사전학습(H200 4장 약 5일), 과제별 미세조정(H200 1장 약 1일), LIBERO 평가, LeRobot SO-101 실로봇이 필요합니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 수 초(그림 5 판독에는 원문 PDF 필요), 토이는 CPU 4스레드에서 약 2분입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험, 주장과 증거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 표 재계산 V1–V11, 토큰 수 추정, 토이 T1, 일관성 검사 K1–K12, 검정력 |
| `analysis/04_claim_verification.md` | 주장 C1–C14 판정, 원문에 없는 자료, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy, 그림 5 판독에 PyMuPDF). 원문 PDF가 없으면 저장된 판독 값을 씀 |
| `analysis/toy_track_vs_pixel.py` | 픽셀 목표 대 궤적 목표의 표현 토이 (torch, CPU) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf torch
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2605.23856v1   # 그림 5 판독과 행 번호에만 필요
pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/toy_track_vs_pixel.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0)라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치와 토이 결과로 다시 그렸고, 그림 5에서 읽은 값은 "(그림 판독 값)"으로 표시했습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 토이의 MLP는 JOPAT 구현이 아닙니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
