# Counterfactual Debugging the World Model Transfer Gap (arXiv:2611.35226, NeurIPS 2026) 분석 노트

*Counterfactual Debugging the World Model Transfer Gap* (Mingxuan Li, Kai-Zhan Lee, Michael Dennis, Elias Bareinboim; arXiv v1, 2026-11-25, NeurIPS 2026 포스터)를 식 유도, 표 재계산, RECURSIVE-ϕ 롤아웃 수 재현, 직접 짠 CPU toy(1차원 공받기), 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.35226에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **핵심 계산은 원문 의사코드만으로 다시 짤 수 있고, 이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 약 2초, toy는 약 40초이고 GPU가 필요 없습니다.
- **논문 실험의 재현에는 환경 패키지와 정책·세계 모델 체크포인트가 필요합니다.** Pong·CoinRun·MiniGrid는 CPU 규모로 보이고(측정 전), 휴머노이드·운전 사례는 GPU가 필요합니다. 공식 코드 저장소는 2026-12-24 기준 확인하지 못했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 정의, 방법, 실험, 주장과 증거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 인용되지 않은 가까운 대안, 코드 자료 |
| `analysis/03_derivations.md` | 식 (1)·정리 3.3·정리 E.6 손계산, 비용 세기와 롤아웃 수 재현, 표 재계산 V1–V12, CPU toy T1–T3, 일관성 검사 K1–K14 |
| `analysis/04_claim_verification.md` | 주장 C1–C21 판정, 프로젝트 페이지와의 차이 K15–K20, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 롤아웃 수 세기 (numpy, scipy). 원문 행 번호를 찾으려고 `paper/paper.txt`가 있으면 읽습니다 |
| `analysis/toy_recursive_phi.py` | CPU toy: 반사실 롤아웃(알고리즘 2), RECURSIVE-ϕ(알고리즘 4), 커널 중요도 표본 FLAT, 기준선 (numpy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2611.35226v1 && pdftotext -layout paper/paper.pdf paper/paper.txt   # 행 번호용, 선택
python3 analysis/recompute.py
python3 analysis/toy_recursive_phi.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY-SA 4.0입니다. plain CC BY 4.0이 아니어서 논문 그림은 넣지 않았고, 그래프는 모두 논문 수치와 우리 계산으로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. toy의 RECURSIVE-ϕ와 반사실 롤아웃은 원문 알고리즘 2·4를 따라 짰고 공식 구현이 아닙니다. FLAT은 커널 중요도 표본으로 짜서 원문의 최적 제안 분포와 다릅니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
