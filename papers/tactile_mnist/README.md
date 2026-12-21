# Tactile MNIST (arXiv:2506.06361, NeurIPS 2026) 분석 노트

*Tactile MNIST: Benchmarking Active Tactile Perception* (arXiv v6, 2026-12-16, NeurIPS 2026 평가·데이터 트랙)을 공식 저장소의 기준선 곡선으로 한 재계산과 검정, 원문 그림 5의 벡터 판독, 논문과 코드의 정적 대조, CPU 장난감으로 분석한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2506.06361, https://github.com/TimSchneider42/tactile-mnist 에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **기준선 학습 재현에는 GPU가 필요합니다.** APPLE 기준선은 JAX로 학습 루프를 GPU에서 돌리고, 시각 인코더 구성은 실행 하나에 RTX A5000 40–50시간입니다(논문 부록 I).
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산 약 3초(공식 저장소의 곡선 CSV 필요), 그림 판독 수 초(원문 PDF 필요), 장난감 약 85초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 판 비교, 과제·환경 설계, 데이터셋, CycleGAN, 평가 규약, 결과, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V14, 일관성 검사 K1–K11, CPU 장난감 T1 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드·문서·데이터 대조 D1–D12, 구현 가능성 |
| `analysis/recompute.py` | 데이터셋 산술, 스텝 제한, 본문 끝 값, 시드 검정, sim-to-real 재계산 (numpy, scipy) |
| `analysis/figure_read.py` | 그림 5 막대와 오차 막대의 PDF 벡터 판독 (PyMuPDF). 원문 PDF가 `paper/paper.pdf`에 있어야 돕니다 |
| `analysis/toy_active_touch.py` | 8x8 숫자 국소 접촉 분류에서 탐색 전략과 시드 수 비교 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf scikit-learn
mkdir -p paper repo && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2506.06361v6   # figure_read.py에만 필요
git clone https://github.com/TimSchneider42/tactile-mnist repo/tactile-mnist && git -C repo/tactile-mnist checkout 3c16a6a726ad566e64646cd27bebf11d8cd7a221
git clone https://github.com/TimSchneider42/active-perception-gym repo/active-perception-gym && git -C repo/active-perception-gym checkout 65799372eed247d3d890269b4f28d9660e27efe0
python3 analysis/recompute.py
python3 analysis/figure_read.py
python3 analysis/toy_active_touch.py
python3 analysis/plot_figures.py
```

`toy_active_touch.py`는 scikit-learn 패키지 안에 들어 있는 digits.csv.gz를 numpy로 읽습니다(다운로드 없음).

## 출처와 라이선스

- 논문은 CC BY 4.0입니다. 이 폴더에는 논문 그림을 넣지 않았고, 그래프는 모두 논문 수치, 그림 판독 값, 공식 저장소의 기준선 곡선(MIT)으로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 공식 코드는 정적으로만 읽었고 실행하지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
