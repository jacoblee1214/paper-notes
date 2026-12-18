# Who Moved the Robot? (UNVEIL, arXiv:2612.08583, NeurIPS 2026) 분석 노트

*Who Moved the Robot? Humanoid Datasets Remember Their Operators* (arXiv v1, 2026-12-05, NeurIPS 2026 포스터)를 표·본문 재계산, 그림 벡터 판독, 공식 코드의 정적 대조, CPU 비용 탐침, 합성 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2612.08583에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 수치를 다시 내려면 BONES-SEED의 G1 궤적과 GPU가 필요합니다.** 데이터는 Hugging Face `bones-studio/seed`의 `g1.tar.gz`(23.5 GB)이고, 논문은 RTX 4090 한 장에서 에폭당 약 2000초를 적습니다. 같은 크기로 다시 짠 망은 Apple M4 Pro CPU에서 한 에폭 약 3.4시간입니다(추정).
- **이 폴더의 계산은 CPU에서 수 초에서 1분 안팎입니다.** 그림 판독은 원문 PDF, 비용 탐침은 torch가 필요합니다. 분할 검사와 상수 기준선은 메타데이터 파일(`seed_metadata_v004.parquet`, 4.5 MB)로 넓힐 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 평가 설정, 보고 결과, 주장과 증거의 틈(C1–C11), 판 이력 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 공식 저장소와 데이터 표 |
| `analysis/03_analysis.md` | 재계산 V1–V12, CPU 비용 K1–K3, 토이 T1–T5, 주장 판정 |
| `analysis/04_code_verification.md` | 공식 코드 대조(D1–D17), 구현 가능성 |
| `analysis/digitize_figures.py` | 그림 3·A.1 벡터 판독 (PyMuPDF, 원문 PDF 필요) |
| `analysis/recompute.py` | 표·본문·그림 판독 값 재계산 (numpy, scipy) |
| `analysis/toy_leakage.py` | 평가 설계 합성 토이 (numpy) |
| `analysis/cost_probe.py` | 같은 크기 망의 파라미터·CPU 학습 시간·메모리 추정 (torch) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 위 스크립트의 결과 |
| `report/figures/` | 직접 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf torch
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2612.08583v1   # 그림 판독에만 필요
python3 analysis/digitize_figures.py
python3 analysis/recompute.py
python3 analysis/toy_leakage.py
python3 analysis/cost_probe.py
python3 analysis/plot_figures.py
```

`digitize_results.json`이 들어 있으므로 원문 PDF 없이 `recompute.py`부터 돌릴 수 있습니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0으로 배포됩니다. 이 자료의 그림은 모두 논문 수치, 그림 판독 값, 합성 토이로 다시 그린 그래프이고 논문 그림은 넣지 않았습니다.
- 공식 코드는 `github.com/unveil-humanoid-operators/UNVEIL`에 있습니다. 라이선스 표기가 없어 이 자료에는 코드를 넣지 않았고, 실행하거나 설치하지 않았습니다. 대조한 커밋은 `36a243274423e6fca975f37a81497e54c2bac22a`입니다.
- BONES-SEED 데이터(Hugging Face `bones-studio/seed`, 데이터 전용 라이선스)는 받지 않았습니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
