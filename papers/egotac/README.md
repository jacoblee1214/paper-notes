# EgoTac (arXiv:2608.15060, NeurIPS 2026) 분석 노트

*EgoTac: In-the-wild Tactile Prediction from Egocentric Vision* (arXiv v2, 2026-10-16, v1 2026-08-15와 비교, NeurIPS 2026 포스터)를 표 재계산과 산술 경계 검사, 공식 코드 정적 대조, 합성 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2608.15060에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 수치의 재현에는 GPU와 대규모 데이터가 필요합니다.** 처리된 학습 원천 여섯(EgoTac-SC만 458 GB)과 GPU가 필요하고, 학습 길이가 논문에 없으며, 논문 표를 만든 평가 코드는 공식 저장소(https://github.com/Mr-Zwkid/EgoTac, 커밋 87ba7059)에 없습니다(2026-12-20 확인).
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안쪽, 토이 T1·T3은 약 11초, 토이 T2(torch)는 1분 30초 안팎입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판·라이선스, 데이터, 방법, 실험, 주장과 증거의 틈, 판 이력 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V11, 합성 토이 T1–T3, 주장 판정 |
| `analysis/04_code_verification.md` | 논문 ↔ 공식 코드 대조, 차이 D1–D12, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산 (numpy, scipy). `paper/paper.txt`와 `paper/paper_v1.txt`가 있으면 V4가 두 판을 직접 비교하고, 없으면 기록한 비교 결과를 씀 |
| `analysis/toy_metrics_split.py` | 합성 토이 T1(동역학 지표의 기준)과 T3(조각 단위 분할) (numpy, scipy) |
| `analysis/toy_mixed_supervision.py` | 합성 토이 T2(힘·접촉 혼합 감독) (torch CPU) |
| `analysis/plot_figures.py` | 그래프 여섯 장 (numpy, matplotlib), 글자 겹침 계산 검사 포함 |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 여섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_metrics_split.py
python3 analysis/toy_mixed_supervision.py
python3 analysis/plot_figures.py
```

V4의 판 비교를 직접 돌리려면 `mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2608.15060v2 && curl -L -o paper/paper_v1.pdf https://arxiv.org/pdf/2608.15060v1` 뒤 `pdftotext -layout`으로 `paper/paper.txt`와 `paper/paper_v1.txt`를 만듭니다.

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0)라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 공식 코드 설정, 합성 토이 결과로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. `toy_mixed_supervision.py`의 손실은 논문 식과 공식 코드의 기본값을 따라 직접 짰고, 공식 코드를 가져오지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다. 공식 저장소에는 라이선스 파일이 없고, 체크포인트와 데이터의 카드는 Apache-2.0을 적습니다.
