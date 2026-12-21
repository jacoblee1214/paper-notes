---
title: "능동 촉각 벤치마크를 시드 5개로 읽기: Tactile MNIST 다시 보기"
date: 2026-12-21
venue: "NeurIPS 2026"
venue_note: "스포트라이트 (neurips.cc 공식 목록, id 139796, 평가·데이터 트랙)"
tags: [tactile-sensing, active-perception, benchmark, reinforcement-learning, sim-to-real, gelsight, paper-review]
paper: https://arxiv.org/abs/2506.06361
code: https://github.com/TimSchneider42/tactile-mnist
project: https://timschneider42.github.io/tactile-mnist/
summary: "NeurIPS 2026 평가·데이터 트랙 논문 Tactile MNIST(v6)를 공식 저장소의 기준선 곡선, 그림 5의 벡터 판독, 코드 정적 대조, CPU 장난감으로 읽었습니다. TactileMNIST에서는 능동 탐색이 무작위보다 분명히 낫지만(최종 87.4% 대 53.2%), 38개 비교 중 시드 5개로 Holm 보정 뒤 구분되는 것은 21–27개이고 TMBS의 Starstruck·PrimitiveGeometries·Toolbox는 세 방법 모두 blind 근처입니다. 표 15의 스텝 제한 두 개(Toolbox 64, TactileMNISTVolume 32)는 코드·곡선의 32·16과 다르고, 실제 데이터 분할은 본문 90/10과 표 3의 500/100이 다릅니다. 부록 H의 sim-to-real 수치는 저장소 곡선으로 소수 첫째 자리까지 다시 나옵니다."
---

> **논문:** Tim Schneider, Guillaume Duret, Cristiana de Farias, Roberto Calandra, Liming Chen, Jan Peters. *Tactile MNIST: Benchmarking Active Tactile Perception.* NeurIPS 2026 Evaluations & Datasets Track, arXiv:2506.06361 (v6, 2026-12-16).
> 계산은 공식 저장소(tactile-mnist `3c16a6a`, active-perception-gym `6579937`, apple `b1792d9`)에 들어 있는 기준선 곡선 CSV, 원문 그림 5의 벡터 좌표, 직접 짠 CPU 코드로 했습니다. 기준선 학습은 다시 돌리지 않았습니다. 논문은 CC BY 4.0이지만 이 글의 그래프는 모두 우리가 그린 것이고, 그림에서 읽은 값은 "(그림 판독 값)"으로 표시했습니다.

## 논문이 하는 것

촉각은 닿은 곳만 알려 주므로 에이전트가 어디를 만질지 골라야 합니다. 논문은 이 "능동 촉각 인식"을 재는 벤치마크를 내놓습니다. Gymnasium 호환 틀 ap_gym(장난감 환경 11개)과, 시뮬레이션 GelSight Mini로 하는 TMBS 환경 8개입니다. TMBS 과제는 분류(TactileMNIST, Starstruck, PrimitiveGeometries), 렌치 자세 추정(Toolbox), CAD 모델 질량 중심 추정(ABCCenterOfMass), 부피 추정(세 가지)입니다.

에이전트는 매 스텝 64×64 촉각 영상, 정규화 센서 위치, 시간 단계를 받고, 센서 상대 이동과 함께 예측을 냅니다. 보상은 행동 정규화에서 예측 손실을 뺀 값이라 일찍 맞힐수록 보상이 큽니다. 손실은 blind 예측이 1이 되게 정규화하고, 에피소드마다 1에서 자른 뒤 학습 전체에 걸쳐 평균한 값을 실행 하나의 점수로 씁니다(그림 5). 자료로는 3D 프린트용 숫자 메시 13,580개(MNIST 3D)와, 3D 프린트 숫자 600개를 Franka 팔과 GelSight Mini로 256번씩 눌러 모은 실제 촉각 153,600개를 냅니다. 실제 자료로 깊이 영상과 촉각 영상 사이의 CycleGAN을 학습해 렌더러로 씁니다.

기준선은 APPLE-SAC, APPLE-CrossQ, APPLE-PPO, HAM, 그리고 무작위 행동 기준선 APPLE-RND이고 모두 시드 5개, 대개 5M 환경 스텝입니다.

## 능동이 무작위보다 나은가: 환경마다 다릅니다

그림 5의 막대와 오차 막대를 PDF 벡터 좌표에서 읽으면, 세 묶음의 막대는 환경 막대의 평균, 오차 막대는 환경 분산 평균의 제곱근과 넷째 자리까지 같습니다. 논문이 적은 집계 규칙대로 그려진 그림입니다. TMBS 묶음은 CrossQ 0.670, SAC 0.666, RND 0.737입니다(그림 판독 값).

![그림 5 다시 그리기](images/own_fig5_loss.png)

19개 환경 × CrossQ·SAC 대 RND로 38개 비교를 했습니다. 그림 판독 값으로 오차 막대를 표본 표준편차, 시드 5개로 가정하면 Welch t로 Holm 보정 뒤 27개가 구분됩니다. 저장소의 시드별 곡선으로 다시 하면 21개입니다. 시드 5 대 5의 정확 순열 검정은 나눔이 252가지뿐이라 최소 p가 0.0079이고, 38개를 Holm으로 묶으면 하나도 남지 않습니다.

TMBS 8개에서 최고 능동 방법이 두 자료 모두에서 RND와 구분되는 곳은 TactileMNIST, ABCCenterOfMass, TactileMNISTVolume, PrimitiveGeometriesVolume입니다. Starstruck·PrimitiveGeometries는 그림 판독 값으로 구분되지만 세 방법 모두 0.96–0.98이라 blind 수준이고, Toolbox(CrossQ 0.949 ± 0.041)와 ABCVolume은 구분되지 않습니다. 논문 본문도 Starstruck·PrimitiveGeometries에서 "no method clearly outperforms APPLE-RND"라 적고, Toolbox를 "far from solved"라 적습니다.

![능동 대 무작위 차이와 구간](images/own_seed_ci.png)

시드를 복원 추출해 1등이 유지되는 비율을 보면 Starstruck 68%, PrimitiveGeometriesVolume 68%, ABCVolume 80%라 CrossQ와 SAC의 순위는 시드 표집에 따라 자주 바뀝니다. 부록 A의 "neither was consistently better"와 맞습니다.

## TactileMNIST: 차이가 분명한 곳

저장소 곡선의 최종 정확도는 SAC 87.4%, CrossQ 81.4%, RND 53.2%입니다(SAC − RND의 Welch 95% 구간 27.1–41.3 %p). 정확도 50%에 SAC·CrossQ는 4번째 접촉, RND는 16번째 접촉에 닿습니다. 코드 기본값으로 센서 면은 12 × 12 cm 칸의 1.9%이고 스텝당 최대 1.5 cm를 움직이므로, 16번 접촉은 겹치지 않아도 칸의 30%까지만 덮습니다.

같은 질문을 CPU 장난감으로 작게 해 봤습니다. 8×8 손글씨 숫자를 16×16 판의 81가지 위치 중 하나에 두고, 2×2 창(판의 1.6%)으로 10% 잡음 속에서 만지며, 한 걸음에 2화소까지 움직입니다. 판단은 (숫자, 위치) 810가지 가설의 베이즈 사후확률입니다. 16번 접촉에서 정보 이득으로 다음 칸을 고르면 60.2%, 무작위 걸음은 18.6%였습니다(시드 20개). 4번 접촉에서는 차이가 3.1 %p라 시드 5개로 Welch 검출이 45%에 그쳤습니다. 접촉 예산이 짧아 모든 전략이 우연 근처인 환경에서는 시드 5개로 전략을 가르기 어렵다는 쪽과 같은 방향입니다. 장난감에는 물체 흔들림, 연속 행동, 학습된 정책이 없어 TMBS 값을 예측하지는 않습니다.

![접촉 수에 따른 정확도](images/own_touch_curve.png)

## 표와 코드가 다른 곳

- **스텝 제한.** 표 15는 Toolbox 64, TactileMNISTVolume 32입니다. 등록 코드와 기준선 곡선의 에피소드 길이는 32, 16입니다(Toolbox 문서는 64, TactileMNISTVolume 문서는 16). 저장소 기록에는 2026-10-12 커밋 두 개("Reduced episode length of pose estimation envs to 32 steps", "Set step limit of all TactileMNIST environments to 16")가 있고 표 15는 v1부터 v6까지 같습니다.
- **실제 데이터 분할.** 3.5절은 학습 90%, 시험 10%라 적고, 표 3의 인쇄 숫자 분할은 500/100(83.3%/16.7%)이며 Hugging Face 데이터셋도 500/100입니다. 153,600 = 600 × 256과 기질 교체 76,800번(숫자 300개째)은 맞습니다.
- **행동 정규화.** 표 12·14는 −10⁻³·‖a‖², 코드는 성분 평균 −10⁻³·mean(a²)라 3차원 행동이면 1/3 크기입니다.
- **Starstruck 데이터.** 부록 D.2는 색인으로 생성하는 분할당 300,000개, F.3.1은 "prearranged and provided in a small dataset"이라 적습니다. 코드는 D.2와 같습니다.
- **학습 예산.** 학습률 일정과 갱신 비율이 전체 스텝 수에 맞춰져 있어, 같은 5M 시점의 Toolbox SAC가 5M 학습이면 3.8 cm·85°, 10M 학습이면 2.4 cm·26°입니다(부록 G). 3.6절 규약은 학습 전체 평균을 보고하라고 하지만 학습 예산과 일정은 정하지 않습니다.

## CycleGAN과 sim-to-real

CycleGAN은 깊이 영상 20,000장과 실제 영상 20,000장(실제 접촉의 13%)으로 학습했고, 영상 품질 지표 없이 정성 예시와 하류 정확도로 평가합니다. 가중치 두 개(각 42.2 MB)는 저장소에 있고 학습 코드는 2026-12-21 기준 확인하지 못했습니다.

부록 H는 실제 촉각 기록을 "다음 16개 기록 중 가장 가까운 것"으로 재생하는 평가(RealSnap)에서 정책을 시험합니다. 방법은 학습 때 CycleGAN 렌더링, 시험 때 실제 영상의 깊이 왕복, 접촉 없는 실제 영상의 추정 깊이 덧씌움입니다. 저장소 곡선의 2.0M–2.5M 스텝 평가를 시드마다 평균하면 SAC 실제 67.02 ± 3.57%, 시뮬 79.56 ± 2.05%(유지율 84.2%), CrossQ 60.52%와 74.38%로 논문 값과 소수 첫째 자리까지 같고, ±는 표본 표준편차와 맞습니다. 왕복 없음(논문 18.1%, 곡선 17.85%)과 Taxim 시뮬(84.4%, 84.59%)은 조금 다릅니다. 덧씌움을 빼면 실제 정확도가 26.7 %p, 왕복을 빼면 49.2 %p, CycleGAN을 빼면 55.1 %p 떨어집니다. 실제 시험 숫자는 100개이고 평가 한 번의 에피소드 수는 논문에 없습니다.

![sim-to-real 구성별 정확도](images/own_sim2real.png)

## 판 사이의 변화

v1·v2(2025-06)는 TMBS 4개 환경과 학습 곡선 그림 한 장이었고, 초록은 합성 모델을 13,500개, 본문은 13,580개로 적었습니다. v3(2026-10)에서 8개 환경, ap_gym 11개, 그림 5의 집계 손실이 들어왔고 기준선 이름이 TAP에서 APPLE로 바뀌었습니다. v4에서 sim-to-real 부록이 구성 요소 4개로 들어왔고, v5에서 3개가 되며 수치가 모두 바뀌었습니다(SAC 실제 65.7 → 67.0%, CrossQ 51.2 → 60.5%). v5에서는 Toolbox CrossQ 최종 오차도 3.4 cm·63°에서 3.6 cm·74°로 바뀌었습니다. v6은 체크리스트와 사사만 바뀌었습니다. v1 4절의 "on-policy methods generally being more sample-efficient than off-policy methods"는 뒤 판에서 "off-policy methods being generally more sample-efficient"로 고쳐졌습니다.

## 구현 가능성

기준선 학습은 JAX로 학습 루프를 GPU에서 돌리고, 시각 인코더 구성은 실행 하나에 RTX A5000 40–50시간이 걸려(부록 I) CPU 맥에서 재현할 수 없습니다. 이 글의 재계산(약 3초), 그림 판독(수 초), 장난감(85초)은 CPU에서 끝납니다. 실제 촉각 64×64판(0.133 GB)으로 수동 분류기를 학습해 접촉 선택의 상한을 보는 일은 CPU로 할 수 있습니다. 표 15의 스텝 제한, 실제 데이터 분할, 행동 정규화의 형태, 그림 5 오차 막대의 종류, 부록 H 평가의 에피소드 수, CycleGAN 학습 절차는 저자 확인이 필요합니다.

분석 문서와 재계산·그림 판독·장난감 스크립트는 같은 저장소의 `git/` 폴더에 있습니다.

## 자료

- [통합 리포트 PDF](report/report_public.pdf)
- [01. 논문 분석: Tactile MNIST (arXiv:2506.06361 v6)](analysis/01_paper_analysis.md)
- [02. 선행 연구와 관계](analysis/02_prior_work.md)
- [03. 수치 재계산과 해석](analysis/03_analysis.md)
- [04. 논문 ↔ 코드 대조](analysis/04_code_verification.md)
