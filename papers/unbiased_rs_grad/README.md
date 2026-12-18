# Unbiased First-Order Randomized Smoothing (arXiv:2612.22624, NeurIPS 2026 포스터) 분석 노트

*Unbiased First-Order Randomized Smoothing for Differentiable Simulators* (arXiv v1, 2026-12-14)를 정리 유도, 논문 식으로 새로 짠 토이, 원문 벡터 그림 판독, 표 재계산, 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2612.22624에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **방법 전체(정리 1의 보정, CFoBG, QFoBG)는 CPU 규모입니다.** 이 폴더의 토이와 재계산은 numpy, scipy, torch로 합계 약 30초이고 GPU가 필요 없습니다.
- **논문 수치(표 1, 표 2, 그림 3의 시간) 그대로의 재현은 할 수 없습니다.** 원문과 저장소 검색에서 코드 링크를 찾지 못했고, 표 1 AUC의 정의, 그림 2의 표본 수, §4.1의 σ, 호퍼와 Platformer의 설정이 본문에 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·라이선스, 문제 설정, 방법, 실험, 주장과 증거의 틈 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_derivations.md` | 정리 1·명제 1–3 유도, CFoBG의 정확한 분산식, 토이 T1–T6, 그림 판독 F2–F10, 표 재계산 V1–V8 |
| `analysis/04_claim_verification.md` | 주장 C1–C18 판정, 구현 가능성 |
| `analysis/toy_step.py` | T1–T3: 계단이 있는 1차원·n차원 함수 (numpy) |
| `analysis/toy_bounce.py` | T4: 튀는 공 세 접촉 모형과 dt 스윕 (torch, CPU) |
| `analysis/toy_wall2d.py` | T5: 2차원 벽, 굽은 불연속 곡선 (numpy) |
| `analysis/toy_qfobg.py` | T6: 볼록 다면체 QFoBG와 ZoBG (numpy, scipy) |
| `analysis/figure_read.py` | 그림 2, 3, 7–10 벡터 판독 (PyMuPDF). 원문 PDF가 `paper/paper.pdf`에 있어야 돕니다 |
| `analysis/recompute.py` | 표 1·2, 닫힌 식, N 의존성 재계산 (numpy, scipy). `figure_read_results.json`을 읽습니다 |
| `analysis/plot_figures.py` | 그래프 네 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (시드와 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy torch matplotlib pymupdf
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2612.22624v1   # figure_read.py에만 필요
python3 analysis/figure_read.py
python3 analysis/recompute.py
python3 analysis/toy_step.py
python3 analysis/toy_bounce.py
python3 analysis/toy_wall2d.py
python3 analysis/toy_qfobg.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스는 비독점 배포 라이선스(nonexclusive-distrib 1.0)라 논문 그림은 넣지 않았습니다. 그림은 모두 토이 결과와 논문 수치로 다시 그린 그래프입니다.
- 원문, arXiv 페이지, neurips.cc 페이지와 GitHub 검색에서 이 논문의 코드 링크를 찾지 못했습니다(2026-12-18). 스크립트는 모두 논문 식으로 새로 짠 코드입니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
