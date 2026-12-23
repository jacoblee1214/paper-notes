# Pose6DAug (arXiv:2606.20118, NeurIPS 2026) 분석 노트

*Pose6DAug: Physically Plausible Multi-view Object Swapping for Robot Data Augmentation* (arXiv v3, 2026-11-18, v1 2026-06-18과 비교, NeurIPS 2026 포스터)를 표·본문 재계산, 판 사이 비교, CPU toy 둘, 주장 검증으로 분석한 자료입니다. 2026-12-23 기준 공식 코드를 확인하지 못해 논문 ↔ 코드 대조는 하지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2606.20118에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 표의 재현에는 GPU와 실로봇이 필요합니다.** 시뮬 표는 GR00T-1.5 미세조정(한 번에 A100 약 8시간, 3 시드 × 조건), 실로봇 표는 Franka FR3 + Robotiq 2F-85 + ZED 2·ZED Mini와 사람 시연이 필요합니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안, toy 1은 약 12초, toy 2는 약 18초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판·학회·라이선스, 방법, 실험 설정, 표, 주장과 근거의 틈, 한계, v1 → v3 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 코드와 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V15, toy T1–T2, 일관성 검사 K1–K12, 검정력 |
| `analysis/04_claim_verification.md` | 주장 판정 C1–C18, 프로젝트 페이지 차이 D1–D4, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산 (numpy, scipy) |
| `analysis/toy_selection.py` | toy 1: 기본 정책 실패 에피소드만 평가할 때 증강 효과 0인 정책의 성공률 (numpy) |
| `analysis/toy_grasp_swap.py` | toy 2: 원래 파지 궤적을 크기·모양이 다른 물체에 쓸 때 기하 판정 통과 비율 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장과 글자 상자 검사 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_selection.py
python3 analysis/toy_grasp_swap.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0이지만 그림이 모두 로봇·시뮬레이션 장면 렌더 프레임이나 사진이라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 재계산, toy 결과로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
