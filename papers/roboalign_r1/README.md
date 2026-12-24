# RoboAlign-R1 (arXiv:2605.03821, NeurIPS 2026) 분석 노트

*RoboAlign-R1: Distilled Multimodal Reward Alignment for Robot Video World Models* (Hao Wu, Yuqi Li, Yuan Gao 외 10명; arXiv v2 2026-09-27, v1 2026-05-05와 비교; NeurIPS 2026 포스터, 본 트랙)를 표·본문 수치 재계산, 주장 검증, 직접 짠 CPU toy 둘(판정기 점수 최적화의 격차, SWR 창 크기별 오차)로 분석한 자료입니다. 학습·평가 코드는 2026-12-24 기준 확인하지 못해 코드 대조 대신 주장 검증(C1–C18)을 썼습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.03821에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산과 toy 둘 모두 몇 초이고 GPU가 필요 없습니다.
- **작은 토큰 자기회귀 영상 모델로 학습 길이와 창 크기의 관계를 보는 실험은 CPU에서 될 것으로 봅니다(측정 전).** 표 1·2·4의 재채점과 GRPO 사후학습 재현은 데이터, 가중치, 학습 코드와 GPU가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험, 주장과 근거의 틈, 본문·표 불일치, v1–v2 비교 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V12, 일관성 검사 K1–K14, CPU toy T1–T2, 판정 요약 |
| `analysis/04_claim_verification.md` | 주장 C1–C18 판정, 논문에 없는 설정, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy) |
| `analysis/toy_judge_goodhart.py` | CPU toy: 증류 판정기 점수로 best-of-N 선택할 때 교사·독립 판정기·실제 품질의 향상 (numpy) |
| `analysis/toy_swr_window.py` | CPU toy: 세 오차 모형에서 창 재시작 크기별 오차 (numpy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_judge_goodhart.py
python3 analysis/toy_swr_window.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0입니다. 논문 그림은 넣지 않았고, 그래프는 모두 논문 수치와 우리 계산으로 다시 그렸습니다.
- 교사 LoRA 매개변수 계산에는 Qwen3-VL-8B-Thinking(Apache-2.0)의 config.json 설정값만 썼습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
