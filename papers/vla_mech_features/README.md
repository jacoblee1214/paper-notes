# Not All Features Are Created Equal (arXiv:2603.19233, NeurIPS 2026) 분석 노트

*Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models* (Bryce Grant, Xijia Zhao, Peng Wang; arXiv v7 2026-11-23, v1과 대조; NeurIPS 2026 포스터, 본 트랙)를 표·부록 재계산과 검정(Wilson, Fisher, Holm, ANOVA), 공식 코드(CWRU-AISM/action-atlas, 커밋 `6025c47658d4f63891daf4be66757489db0e0949`) 정적 대조, 직접 짠 CPU toy(작은 MLP 정책에서 주입 층 위치와 학습 위치 다양성이 주입 결과를 어떻게 바꾸는지)로 분석한 자료입니다. 공식 코드는 실행하지 않았고 SAE 가중치와 활성은 받지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2603.19233에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 수 초, toy는 약 57초이고 GPU가 필요 없습니다.
- **논문의 롤아웃 실험은 GPU와 로봇이 필요합니다.** 다섯 VLA 롤아웃은 약 10,000 A100 GPU 시간과 활성 4.3 TB, π0.5 LIBERO 주입은 CUDA GPU, UR10e 실험은 로봇이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판 이력·학회·라이선스, 방법, 실험 설정, 결과, 주장과 증거 사이, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 동시 연구, 코드와 자료, 학회 근거 |
| `analysis/03_analysis.md` | 재계산 V1–V22, 불일치 K1–K10, 주장 판정, toy T1–T4 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조표, 차이 D1–D14, 구현할 수 있는지 |
| `analysis/recompute.py` | 표 2–25와 부록 수치 재계산과 검정 (numpy, scipy) |
| `analysis/toy_injection_binding.py` | CPU toy: 2차원 도달 과제 MLP 정책의 층별 활성 주입, 학습 위치 다양성, 코사인 override와 끝점 지표 (torch) |
| `analysis/plot_figures.py` | 그래프 네 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_injection_binding.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스입니다(arXiv:2603.19233). 논문 그림은 넣지 않았고, 그래프는 모두 논문 표의 값과 우리 계산으로 다시 그렸습니다.
- 표 값은 인용과 재계산을 위해 옮겨 적었습니다(출처 arXiv:2603.19233).
- 공식 코드(Apache-2.0)의 파일 이름, 함수 이름, 설정 값은 대조를 위해 인용했습니다. 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
