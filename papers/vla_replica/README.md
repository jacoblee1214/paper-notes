# VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models (arXiv:2605.20774, NeurIPS 2026) 분석 노트

*VLA-REPLICA* (arXiv v2, 2026-12-03)를 부록 G의 장면별 결과로 표를 다시 계산하고, 공식 코드를 정적으로 읽고, 작은 numpy 토이를 더해 분석한 자료입니다. 논문 원문과 논문 그림은 넣지 않았습니다(논문은 arXiv에 CC BY 4.0으로 공개되어 있으나, 모든 그림에 실로봇 사진과 화면이 들어 있어 이 폴더에서는 쓰지 않았습니다). 이 폴더의 그래프 네 장은 우리가 만든 것입니다.

## 구현 가능성 (요약)

- **실세계 평가의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 불가능합니다.** 로봇과 카메라, 라이트박스, 물체(표 2 합 1,007.96달러)가 필요하고, 정책 학습은 H200 1개 또는 A6000 Ada 4개로 했으며 저장소 README는 추론에 24 GB 이상 VRAM GPU를 권장합니다. 정책 하나의 평가는 270시행이고 정책 시간만 6.75시간입니다(장면 세팅 60–120초를 가정하면 11–16시간).
- **CPU에서 끝낸 것:** 본문 표 4–7 전부의 재계산, 같은 장면을 짝지은 쌍 비교, 순위 안정성 토이, 공식 코드 정적 대조(모두 수 초).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 주장과 증거의 틈, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, GitHub와 자료 표 |
| `analysis/03_analysis.md` | 부록 G 장면별 결과로 표 재계산(V1–V13), 구간과 쌍 비교, 순위 안정성 토이, 재현성, 어블레이션, 교정 스케일 |
| `analysis/04_code_verification.md` | 논문과 공식 코드의 대조(D1–D18), 구현 가능성, 저자 질문 |
| `analysis/extract_tables.py` | 부록 G의 장면별 이진 결과와 본문 표 4·5를 `paper/paper.txt`에서 읽어 `paper_tables.json`으로 저장 |
| `analysis/recompute.py` | 표 재계산, 구간, 쌍 비교, 재현 환경, 어블레이션, 교정 스케일 (numpy, scipy) |
| `analysis/toy_rank_stability.py` | 토이: 같은 장면 재평가의 순위 안정성 (numpy, 약 6초) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2605.20774v2
curl -L -o paper/paper_v1.pdf https://arxiv.org/pdf/2605.20774v1
pdftotext -layout paper/paper.pdf paper/paper.txt
pdftotext -layout paper/paper_v1.pdf paper/paper_v1.txt
python3 analysis/extract_tables.py
# 교정 스케일(V13)은 공식 저장소가 필요합니다. 없으면 이 항목만 건너뜁니다.
git clone https://github.com/IRVLUTD/VLAReplica repo && git -C repo checkout bbbc36445c4bea9dc59e577ab8689cda6ddf8ad5
python3 analysis/recompute.py
python3 analysis/toy_rank_stability.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0(abs 페이지의 license 링크, 2026-12-05 확인)으로 공개되어 있습니다. 원문과 논문 그림은 이 폴더에 넣지 않았습니다.
- 공식 코드(https://github.com/IRVLUTD/VLAReplica)는 저장소 `LICENSE`가 MIT입니다. 이 분석에서는 실행하거나 복사하지 않고 정적으로만 읽었습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 모델 가중치와 데이터셋은 받지 않았습니다.
