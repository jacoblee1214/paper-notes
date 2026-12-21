# VHyDRO (arXiv:2605.16398, NeurIPS 2026 포스터) 분석 노트

*Support-Safe Variational Hybrid Filtering for Contact-Mode and Sparse-Law Recovery* (arXiv v1, 2026-05-12)를 증명 재추적, 논문 식으로 새로 짠 토이 네 개, 표 재계산, 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.16398에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **방법의 핵심(혼합 제안 입자 필터, 이산·연속 결합 가중, 모드별 희소 회귀)은 CPU 규모입니다.** 이 폴더의 토이와 재계산은 numpy·scipy로 합계 약 50초이고 GPU가 필요 없습니다.
- **논문 수치(표 1–14) 그대로의 재현은 할 수 없습니다.** 원문과 학회 페이지에서 코드 링크를 찾지 못했고, 입자 수, λ, τ, ρ̄ 규칙, 대리 라벨 문턱, 실험 3의 계·라이브러리가 본문에 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·라이선스, 모형, 정리 요약, 실험, 한계, 주장과 증거의 틈 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_derivations.md` | 정리 1–3 증명 재추적, 토이 T1–T4, 오차 분해, 표 재계산 V1–V14, 일관성 검사 K1–K10 |
| `analysis/04_claim_verification.md` | 주장 C1–C16 판정, 구현 가능성 |
| `analysis/recompute.py` | 표 1–14 재계산 (numpy, scipy) |
| `analysis/toy_defensive_is.py` | T1: 한 걸음 방어 혼합과 정리 1 (numpy) |
| `analysis/toy_hybrid_pf.py` | T2: 자유·충돌·고착-미끄럼 1차원 블록 입자 필터 (numpy, scipy) |
| `analysis/toy_sparse_law.py` | T3: 모드별 Lasso와 정리 3 점수 (numpy, `toy_hybrid_pf.py`를 불러 씀) |
| `analysis/toy_mode_concentration.py` | T4: 정리 2 상한 확인 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (시드와 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_defensive_is.py
python3 analysis/toy_hybrid_pf.py
python3 analysis/toy_sparse_law.py
python3 analysis/toy_mode_concentration.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스는 CC BY 4.0입니다. 이 폴더에는 논문 그림을 넣지 않았고, 그래프는 모두 토이 결과와 논문 표 값으로 다시 그린 것입니다.
- 원문, arXiv 페이지, neurips.cc 페이지에서 이 논문의 코드 링크를 찾지 못했습니다(2026-12-21). 스크립트는 모두 논문 식과 표에서 새로 짠 코드입니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
