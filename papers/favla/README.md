# FAVLA (arXiv:2602.23648, NeurIPS 2026 포스터) 분석 노트

*FAVLA: A Force-Adaptive Multi-Rate VLA Model for Contact-Rich Robotic Manipulation* (arXiv v3, 2026-11-25)을 표 재계산, 통계 검정, 그림 판독, 작은 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2602.23648에서 받을 수 있습니다). 논문 그림은 네 장만 넣었고 출처를 적었습니다. 공식 코드는 2026-12-05 기준 확인하지 못했습니다.

## 구현 가능성 (요약)

- **논문 결과 재현은 이 맥(Apple M4 Pro, CUDA 없음)에서 불가입니다.** 실로봇, 힘 센서, 시연 310개, A100 학습이 필요하고 공식 코드가 없습니다.
- **구성 요소 구현은 가능합니다.** 스케줄 라벨 토이는 `analysis/toy_fami_schedule.py`(numpy, 약 1초)로 구현했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 코드와 프로젝트 표 |
| `analysis/03_analysis.md` | 재계산, 일관성 검사, 그림 판독, 토이 |
| `analysis/04_claim_verification.md` | 주장 판정, 비어 있는 값, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_fami_schedule.py` | 토이: 식 2-4 라벨이 만드는 스케줄 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 그래프 네 장(우리가 그림)과 논문 그림 네 장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_fami_schedule.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 링크 확인). 원문 PDF 저작권 표시는 찾지 못했습니다.
- 논문 그림 네 장(그림 3, 5, 6, 7)은 저작자 표기와 함께 실었습니다("© 저자, CC BY 4.0, 출처 arXiv:2602.23648"). 로봇 사진이 있는 그림은 넣지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 가중치와 데이터셋은 받지 않았습니다.
