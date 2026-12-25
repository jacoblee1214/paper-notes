# Feedback World Model (arXiv:2605.15705, NeurIPS 2026) 분석 노트

*Feedback World Model Enables Precise Guidance of Diffusion Policy* (Tuo An, Jindou Jia, Gen Li 외 8명; arXiv v2 2026-10-21, v1 2026-05-15와 비교; NeurIPS 2026 포스터, 본 트랙)를 보정식 유도, 표·본문 수치 재계산과 검정, 공식 코드(https://github.com/NTUMARS/Feedback_World_Model , MIT, 커밋 46450f0ec298dca27a38bd48c2957c22f16156f0) 정적 대조, 직접 짠 CPU toy(잔차 종류·잡음·폐루프에서 피드백 이득의 효과)로 분석한 자료입니다. 공식 코드는 실행하지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.15705에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산과 toy 모두 몇 초이고 GPU가 필요 없습니다.
- **피드백 보정 자체는 torch 몇 줄이라 다른 월드 모델에 바로 옮길 수 있습니다.** 논문 수치의 재현은 CUDA GPU, robosuite·LIBERO·LIBERO-Plus, 시연 데이터, 정책·월드 모델 학습(부록 F.3 기준 400–700 GPU-시간)이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험, 주장과 근거 사이, 본문·표 불일치, v1–v2 비교 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 코드 자료 |
| `analysis/03_analysis.md` | 보정식 유도, 재계산 V1–V12, CPU toy T1–T3, 불일치 K1–K13, 재현에 필요한데 원문에 없는 것 |
| `analysis/04_code_verification.md` | 논문 ↔ 공식 코드 대조 D1–D13, 구현 가능성, 주장 판정 C1–C11 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy) |
| `analysis/toy_feedback_observer.py` | CPU toy: 피드백 보정의 이득별 예측 오차, 정상 상태, 폐루프 안정성 (numpy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_feedback_observer.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스입니다. 논문 그림은 넣지 않았고, 그래프는 모두 논문 수치와 우리 계산으로 다시 그렸습니다.
- 공식 코드(MIT)는 대조를 위해 읽기만 했고 이 폴더에 포함하지 않았습니다. 설정값과 함수 이름은 인용입니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
