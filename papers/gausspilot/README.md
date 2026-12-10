# GaussPilot (arXiv:2612.05215) 분석 노트

*GaussPilot: Querying Gaussian Futures for End-to-End Autonomous Driving* (arXiv v1, 2026-12-03, 학회 표기 없음)을 표 재계산, 검정, 그림 판독, 식 점검으로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2612.05215에서 받을 수 있습니다). 논문 그림은 그림 3과 4 두 장만 넣었고 출처를 적었습니다. 공식 코드는 확인하지 못했습니다(2026-12-10 기준).

## 구현 가능성 (요약)

- **논문 수치의 재현은 불가능합니다.** 코드와 체크포인트가 없고 모델과 평가 데이터가 큽니다.
- **수치 재계산, 검정, 그림 판독, 식 S5 난수 점검은 가능하며 완료했습니다.** 각각 수 초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 버전 기록 |
| `analysis/02_prior_work.md` | 선행 계보, 저장소 표 |
| `analysis/03_analysis.md` | 재계산 V, 일관성 K, 토이 T |
| `analysis/04_claim_verification.md` | 주장 C와 구현 가능성 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy) |
| `analysis/digitize_fig3_4.py` | 그림 3, 4 벡터 선 읽기 (PyMuPDF, 원문 PDF 필요) |
| `analysis/toy_attention_bound.py` | 식 S5 난수 점검 (numpy) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 |
| `report/figures/` | 그래프 세 장(우리가 그림)과 논문 그림 두 장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
python3 analysis/recompute.py
python3 analysis/toy_attention_bound.py
python3 analysis/plot_figures.py
```

`digitize_fig3_4.py`와 `recompute.py`의 일부 검사는 `paper/paper.pdf`(`curl -L -o paper/paper.pdf https://arxiv.org/pdf/2612.05215v1`)와 프로젝트 페이지 사본(`data/project_page.html`)이 있을 때만 수행됩니다.

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 링크 확인). 원문 PDF에서 충돌하는 저작권 표시는 찾지 못했습니다.
- 논문 그림 두 장은 "© 저자, CC BY 4.0, 출처 arXiv:2612.05215"로 실었습니다. 사진, 센서 영상, 소속 로고가 있는 그림은 넣지 않았습니다.
- 프로젝트 페이지는 https://gausspilot.github.io/ 입니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 가중치와 데이터셋은 받지 않았습니다.
