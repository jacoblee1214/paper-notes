# Hide-and-Seek in Trajectories (arXiv:2605.30834, NeurIPS 2026) 분석 노트

*Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring* (Seongheon Park, Wendi Li, Changdae Oh, Samuel Yeh, Zsolt Kira, Michael Hagenow, Sharon Li; arXiv v2 2026-09-25, v1과 대조; NeurIPS 2026 포스터, 본 트랙)를 표·본문 재계산과 검정(Welch, Fisher, Holm, 이항 근사), 공식 코드(deeplearning-wisc/hide_and_seek, 커밋 `1d786e0c64ca55c091a658c906d0fcdf074796de`) 정적 대조, 직접 짠 CPU toy 두 개(궤적 표지만으로 시점 점수를 배우는 다섯 방식 비교, 공식 코드의 등각 띠 규칙과 하이퍼파라미터 선택 편향)로 분석한 자료입니다. 공식 코드는 실행하지 않았고 롤아웃 자료와 정책 가중치는 받지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.30834에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 미만, toy는 numpy 약 18초와 torch CPU 약 35초이고 GPU가 필요 없습니다.
- **검출기 자체는 작은 LSTM이라 특징만 있으면 CPU로 학습·평가할 수 있습니다.** 다만 OpenVLA·π0 LIBERO-10 롤아웃 기록은 저장소와 논문에 없습니다.
- **논문 수치의 재현은 GPU와 로봇이 필요합니다.** 롤아웃 생성(OpenVLA 7B, π0, VLABench π0.5)은 NVIDIA GPU, 실로봇 실험은 xArm 6이 필요합니다. 공통 하이퍼파라미터 격자 18,000개를 그대로 돌리면 수백–천 GPU 시간입니다(추정, 측정 전).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판 이력·학회·라이선스, 방법, 실험 설정, 결과, 주장과 증거 사이, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 코드와 자료, 학회 근거 |
| `analysis/03_analysis.md` | 재계산 V1–V9, 불일치 K1–K8, 주장 판정, toy T1–T7 |
| `analysis/04_code_verification.md` | 논문 ↔ 공식 코드 대조표, 차이 D1–D14, 구현할 수 있는지 |
| `analysis/recompute.py` | 표 1–15와 본문·부록 수치 재계산과 검정 (numpy, scipy) |
| `analysis/toy_conformal.py` | CPU toy: 공식 띠 규칙의 오경보율, 과제 이동, 시험 분할로 고를 때의 선택 편향 (numpy) |
| `analysis/toy_coarse_supervision.py` | CPU toy: 합성 궤적에서 균일 표지, 최댓값 MIL, 식 2, 식 2 + 식 3, 참 onset 표지 비교 (torch) |
| `analysis/plot_figures.py` | 그래프 네 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_conformal.py
python3 analysis/toy_coarse_supervision.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0입니다(arXiv:2605.30834). 논문 그림은 넣지 않았고, 그래프는 모두 논문 표의 값과 우리 계산으로 다시 그렸습니다.
- 표 값은 인용과 재계산을 위해 출처를 밝혀 옮겼습니다(출처 arXiv:2605.30834).
- 공식 코드(저장소 라이선스 파일 없음)의 파일 이름, 함수 이름, 설정 값은 대조를 위해 인용만 했습니다. 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
