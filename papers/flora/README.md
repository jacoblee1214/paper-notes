# FLORA (arXiv:2610.31779, NVIDIA 기술 보고서) 분석 노트

*FLORA: An Open Model Suite for Scaling Robotics Data Engines* (arXiv v1, 2026-10-22)를 표·본문 재계산, 비용·처리량 식 재계산, 공식 추론 코드와 모델 카드의 정적 대조, 작은 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2610.31779에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 추론은 CUDA와 80 GB급 GPU가 필요합니다.** 공식 코드가 CUDA를 요구하고, 가중치는 분할 경로 19.7 GB, 캡션 모델 109.45 GB, 보상 모델 55.59 GB입니다.
- **모델 밖의 규칙은 CPU에서 바로 구현할 수 있습니다.** 밀집 보상 창 배치와 이어 붙이기, 점수 분포 기댓값, 루브릭 medoid, 비용 모형. 이 폴더의 계산은 numpy, scipy로 수 초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 평가 설정, 보고 결과, 주장과 증거의 틈(C1–C10) |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산 V1–V11, 정적 계산 K1–K3, 토이 T1–T5, 주장 판정 |
| `analysis/04_code_verification.md` | 공식 코드·모델 카드 대조(D1–D14), 구현 가능성 |
| `analysis/recompute.py` | 표·본문·비용·처리량·DenseRewardBench 재계산 (numpy, scipy) |
| `analysis/param_count.py` | 공개 설정으로 LoRA·MTP·시각 토큰 다시 세기 (표준 라이브러리) |
| `analysis/toy_dense_window.py` | 밀집 보상 창 배치 토이 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장 (numpy, matplotlib) |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/param_count.py
python3 analysis/toy_dense_window.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스 링크는 CC BY 4.0이지만 원문 PDF 1쪽에 "© 2026 NVIDIA. All rights reserved." 표시가 있어 논문 그림은 넣지 않았습니다. 그림은 모두 논문 수치로 다시 그린 그래프입니다.
- 공식 코드는 `github.com/NVlabs/Flora`(Apache-2.0)에 있습니다. 이 저장소에는 코드를 넣지 않았고 실행하거나 설치하지 않았습니다. 대조한 커밋은 `8a75bf46f9181848ba8c022bcef40eb69e3d5a05`입니다.
- 가중치와 데이터셋은 받지 않았습니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
