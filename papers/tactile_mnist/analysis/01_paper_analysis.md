# 01. 논문 분석: Tactile MNIST (arXiv:2506.06361 v6)

## 0. 서지, 학회, 판

- **제목:** Tactile MNIST: Benchmarking Active Tactile Perception
- **저자:** Tim Schneider, Guillaume Duret, Cristiana de Farias, Roberto Calandra, Liming Chen, Jan Peters (TU Darmstadt, LIRIS·Ecole Centrale de Lyon, TU Dresden, DFKI·Hessian.AI)
- **학회:** NeurIPS 2026 평가·데이터 트랙, 스포트라이트(neurips.cc 공식 목록, id 139796). arXiv Comments와 원문 2쪽 각주가 같은 트랙을 적습니다.
- **라이선스:** arXiv CC BY 4.0. PDF에 상충 권리 표시가 없습니다. 이 분석의 그래프는 모두 논문 수치와 공식 저장소의 기준선 곡선으로 다시 그린 것입니다.
- **판:** v1 2025-06-03, v2 2025-06-14, v3 2026-10-30, v4 2026-11-08, v5 2026-11-26, v6 2026-12-16. 분석은 v6 기준입니다.

### 0.1 판 비교

v1과 v5를 v6과 자세히 비교했고, v2–v4는 표·본문 수치가 바뀌었는지만 봤습니다. 판별 수치는 `recompute.py`의 `VERSION_TABLE`에 있습니다.

| 항목 | v1 (2025-06) | v2 | v3 (2026-10-30) | v4 | v5 (2026-11-26) | v6 (2026-12-16) |
|---|---|---|---|---|---|---|
| TMBS 환경 수 | 4 | 4 | 8 | 8 | 8 | 8 |
| ap_gym 환경 수(서론) | nine | nine | 11 | 11 | 11 | 11 |
| 초록의 합성 모델 수 | 13,500 (본문은 13,580) | 13,500 | 13,580 | 13,580 | 13,580 | 13,580 |
| 기준선 이름 | TAP | TAP | APPLE | APPLE | APPLE | APPLE |
| 그림 5의 집계 손실 | 없음 (그림 5는 4개 환경 학습 곡선) | 없음 | 있음 | 있음 | 있음 | 있음 |
| Toolbox 학습 스텝 | 10M | 10M | 5M (+10M 별도) | 같음 | 같음 | 같음 |
| Toolbox CrossQ 최종 오차 | - | - | 3.4 cm, 63° | 3.4 cm, 63° | 3.6 cm, 74° | 3.6 cm, 74° |
| Toolbox RND 최종 오차 | - | - | 4.5 cm, 90° | 4.5 cm, 90° | 4.4 cm, 89° | 4.4 cm, 89° |
| Toolbox SAC 10M 끝 | - | - | 2.1 cm | 2.1 cm | 1.6 cm, 20° | 1.6 cm, 20° |
| ABCCenterOfMass SAC 평균 손실 | - | - | 0.53 | 0.54 | 0.54 | 0.54 |
| ABCVolume 최종 오차 SAC/CrossQ/RND (cm³) | - | - | 7.8/-/10.1 | 9.0/10.2/9.1 | 9.0/9.2/9.1 | 9.0/9.2/9.1 |
| 이미지 탐색 최고 방법 | - | - | APPLE-SAC | APPLE-CrossQ | APPLE-CrossQ | APPLE-CrossQ |
| sim-to-real 부록 H | 없음 | 없음 | 없음 | 구성 요소 4개 | 구성 요소 3개 | 3개 |
| SAC 실제/시뮬 최종 정확도 (%) | - | - | - | 65.7 ± 4.3 / 77.7 ± 1.1 | 67.0 ± 3.6 / 79.6 ± 2.1 | 같음 |
| 덧씌움 없음, 실제 (%) | - | - | - | 31.9 ± 7.7 | 40.3 ± 1.7 | 같음 |
| CrossQ 실제/시뮬 (%) | - | - | - | 51.2 ± 4.6 / 60.2 ± 4.2 | 60.5 ± 3.2 / 74.4 ± 2.4 | 같음 |
| 부피 실제 오차 SAC/CrossQ (cm³) | - | - | - | 1.60/1.83 | 1.54/1.51 | 같음 |
| 표 15 Toolbox·TactileMNISTVolume 스텝 | 64/32 | 64/32 | 64/32 | 64/32 | 64/32 | 64/32 |
| 실제 데이터 분할 문장 | 90/10 | 90/10 | 90/10 | 90/10 | 90/10 | 90/10 |

판 사이 주요 변화는 다음과 같습니다.

- **v1 → v2:** 서식만 바뀌었습니다("Appendix" → "Section", "GelSight" → "GelSight Mini", LightDark·LIDAR 표의 칸 배치). 수치 변화는 없습니다.
- **v2 → v3:** 사실상 새 논문입니다. TMBS가 4개에서 8개 환경(PrimitiveGeometries, ABCCenterOfMass, PrimitiveGeometriesVolume, ABCVolume 추가)으로, ap_gym이 9개에서 11개로 늘었고, 기준선 이름이 TAP에서 APPLE로 바뀌었고, 그림 5가 4개 환경 학습 곡선에서 19개 환경과 세 묶음의 "학습 전체 평균 손실" 막대로 바뀌었습니다. Toolbox 기본 학습이 10M에서 5M 스텝이 되고 10M은 별도 실험이 됐습니다.
- **v3 → v4:** 부록 H(sim-to-real, 구성 요소 4개: CycleGAN, 실제 영상 왕복, 배경 깊이 덧씌움, 접촉 형상 변화)가 들어왔고 ABCVolume·이미지 탐색의 숫자가 바뀌었습니다.
- **v4 → v5:** 부록 H의 구성 요소가 3개가 됐고(접촉 형상 변화 제거, 저장소 커밋 `12cbd03768` 2026-11-26 "Remove the contact geometry variation from the DR variants"), 모든 sim-to-real 수치가 바뀌었습니다. v4는 CrossQ가 "already fails to learn the task well in the randomized simulation (60.2 ± 4.2%)"라고 적었고 v5는 "already reaches a lower accuracy in the randomized simulation (74.4 ± 2.4%)"로 적습니다. Toolbox CrossQ·RND의 최종 오차와 10M SAC 값도 바뀌었습니다.
- **v5 → v6:** NeurIPS 체크리스트가 빠지고 소속(TU Dresden "& CeTI" 삭제)과 사사가 바뀌었습니다. 수치 변화는 없습니다.
- **v1과 v6의 서술 차이:** v1 4절은 "This gap is likely due to on-policy methods generally being more sample-efficient than off-policy methods, as on-policy methods cannot reuse previously collected samples"라고 적어 앞뒤가 맞지 않았고, v6은 "off-policy methods being generally more sample-efficient than on-policy methods"로 고쳤습니다. 부록 A에서 v1은 "TAP-CrossQ to be much more robust to unseen environments", v6은 "neither was consistently better on unseen environments"입니다.

## 1. 문제와 기여

촉각은 접촉한 곳의 정보만 주므로 에이전트가 어디를 만질지 골라야 합니다(능동 인식). 논문은 이 분야에 표준 벤치마크가 없다고 보고 네 가지를 내놓습니다.

1. **ap_gym:** Gymnasium 호환 능동 인식 틀과 장난감 환경 11개(이미지 분류 4, 이미지 탐색 2, LightDark, LIDAR 위치 추정 4).
2. **TMBS:** 시뮬레이션 GelSight Mini로 하는 촉각 환경 8개.
3. **MNIST 3D:** 고해상도 MNIST 변형에서 자동 생성한 3D 프린트용 메시 13,580개.
4. **Real Tactile MNIST:** 3D 프린트 숫자 600개에서 모은 실제 촉각 153,600개, 그리고 이 자료로 학습한 CycleGAN 렌더러.

## 2. 틀: 능동 인식을 POMDP로 (3.1, 3.2, 3.6절)

- 은닉 상태 S = S_base × Y\*, 행동 A = A_base × Y. 에이전트는 매 스텝 센서 이동과 함께 예측을 내고, 예측은 환경 상태를 바꾸지 않습니다.
- 보상 R = R_base(s, a_base) − ℓ(y\*, y). R_base는 행동 정규화 −10⁻³·‖a‖²이고(표 12, 14), ℓ은 미분 가능한 손실입니다(분류는 교차 엔트로피, 회귀는 MSE, 부피는 표준화 부피의 Huber, δ = 1). 매 스텝 예측 손실이 보상에서 빠지므로 일찍 맞힐수록 보상이 큽니다.
- **정규화 손실:** ℓ̄ = ℓ/ℓ_blind. 분류는 ℓ_blind = log N, MSE는 목표의 평균 분산, Huber는 학습 객체에서 가장 좋은 상수 예측의 손실입니다.
- **평가 지표 두 층:** 에피소드 안에서는 평균 정확도(얼마나 빨리)와 최종 정확도(얼마나 철저히)를, 학습 전체에서는 표본 효율을 봅니다. 3.6절은 둘 다 "over the course of the training"으로 보고하라고 정합니다.
- **집계 손실(그림 5):** 에피소드마다 스텝 평균 정규화 손실을 1에서 자르고, 학습 전체 스텝에 걸쳐 평균한 값을 실행 하나의 점수로 씁니다. 시드 사이 평균과 분산으로 과제 점수를 내고, 과제 묶음은 평균과 "평균 분산의 제곱근"을 씁니다.

## 3. TMBS 설계 (3.3절, 부록 F.3)

### 3.1 과제

| 과제 유형 | 환경 | 예측 | 스텝 (표 13·15) | 물체 흔들림 | 센서 회전 |
|---|---|---|---|---|---|
| 분류 | TactileMNIST | 숫자 10종 | 16 | 있음 | 없음 |
| 분류 (세기) | Starstruck | 별 1–3개 | 32 | 없음 | 없음 |
| 분류 | PrimitiveGeometries | 원기둥·직육면체·삼각기둥·반원기둥 | 32 | 있음 | 있음 |
| 자세 추정 | Toolbox | 렌치의 2D 위치와 sin·cos (4차원) | 64 | 있음 | 없음 |
| 위치 추정 | ABCCenterOfMass | CAD 모델 질량 중심의 평면 투영 (2차원) | 32 | 있음 | 있음 |
| 부피 추정 | TactileMNISTVolume | 표준화 부피 | 32 | 있음 | 없음 |
| 부피 추정 | PrimitiveGeometriesVolume | 표준화 부피 | 32 | 있음 | 있음 |
| 부피 추정 | ABCVolume | 표준화 부피 | 32 | 있음 | 있음 |

표 15의 Toolbox 64와 TactileMNISTVolume 32는 공식 코드와 기준선 곡선(각 32, 16)과 다릅니다(`03` V3, `04` D1–D2).

### 3.2 관측과 행동 (표 12, 14)

- **관측:** `sensor_img` ∈ [−1, 1]^(64×64×3) 촉각 영상, `sensor_pos` ∈ [−1, 1]³ 정규화 센서 위치, `time_step` ∈ [−1, 1].
- **행동:** `sensor_target_pos_rel` ∈ [−1, 1]³ 정규화 상대 이동, 센서 회전이 있는 환경은 `sensor_target_rot_rel` ∈ [−1, 1]³ 회전 벡터를 더합니다. 예측(로짓 또는 회귀값)은 행동의 일부입니다.
- **시뮬레이션:** 센서와 물체의 물리 접촉은 시뮬레이션하지 않고, 물체를 무작위로 조금 옮겨 의도치 않은 움직임을 흉내 냅니다. 렌더링은 Taxim, CycleGAN(TactileMNIST 계열만), 깊이(겔 두께 4.25 mm에서 자름) 세 가지입니다.
- 한 스텝 최대 이동, 도달 가능한 범위, 센서 면적은 논문에 없고 코드에서 읽었습니다: 스텝당 최대 직선 이동 1.5 cm, 12 × 12 cm 칸에서 센서 중심이 닿는 범위 7.7 × 8.1 cm, 센서 면 1.89 × 1.42 cm(칸 넓이의 1.9%). 16번 접촉으로 덮을 수 있는 넓이는 많아야 칸의 29.7%입니다(`03` V13).

### 3.3 sim-to-real 변형 (F.3.3, 부록 H)

- **RealSnap:** 기록된 실제 촉각을 상호작용식으로 재생합니다. 매 스텝 명령 위치를 현재 숫자의 "다음 16개 기록 접촉" 중 가장 가까운 것에 맞추고 그 실제 영상을 돌려줍니다. 기록 순서로만 앞으로 갑니다.
- **Snap:** 시뮬에서 같은 행동 의미를 주려고 매 스텝 칸 안 무작위 위치 16개 중 가장 가까운 곳으로 센서를 옮깁니다. **DR** 변형은 배경 깊이 덧씌움을 더합니다. 모든 변형의 스텝 제한은 16입니다.

### 3.4 CycleGAN 렌더링 (부록 C)

- 짝 없는 깊이 영상 20,000장과 실제 촉각 영상 20,000장으로 학습했고, 접촉 없는 영상의 비율을 줄였습니다. 실제 영상 20,000장은 Real Tactile MNIST 153,600개의 13.0%입니다.
- 전처리: 접촉 없음을 뜻하는 깊이 0을 1로 바꾸고, 1채널 깊이를 (x, y, z) 3채널 높이 지도로 바꿔 무작위 자르기를 해도 위치 정보가 남게 했습니다.
- **평가:** 그림 7의 정성 예시뿐이고 FID·SSIM 같은 영상 지표는 없습니다. 성능 근거는 부록 H의 하류 결과입니다(CycleGAN 없이 Taxim으로 학습하면 실제 11.9%, 전체 방법으로 67.0%).

## 4. 데이터셋 (3.4, 3.5절, 부록 D, E)

- **MNIST 3D:** 13,580개. 숫자 영상을 커널 크기를 키우며 반복 침식하고, 쌓고, 깊이 방향으로 거울 대칭해 마칭 큐브로 메시를 만든 뒤 평활합니다. 5화소 = 1 mm, 대략 10 × 10 cm 상자. 분할(표 3)은 train 11,480 / test 1,000 / holdout 500 / printed_train 500 / printed_test 100이고 클래스당 1,148 / 100 / 50 / 50 / 10입니다.
- **Real Tactile MNIST:** 숫자 600개 × 256번 = 153,600번 접촉. 숫자 하나를 12 × 12 cm 칸에 두고 Franka Research 3이 칸 안 무작위 위치로 GelSight Mini를 내려 법선 힘이 5 N을 넘으면 멈춥니다. 힘은 관절 토크와 동역학 모델로 추정해 자세에 따라 정확도가 다르다고 적습니다. 기질 패드는 76,800번(절반) 뒤에 바꿨습니다. 영상판(seq)과 접촉 순간 한 장판(single, 320×240과 64×64)이 있습니다. 본문은 학습 90%, 시험 10%라 적지만 표 3의 인쇄 분할은 500/100입니다(`03` V2).
- **Starstruck:** 별 1–3개와 방해물 0–5개를 판에 배치합니다. 부록 D.2는 색인으로 재현되는 절차적 생성(분할마다 300,000개)이라 적고, F.3.1은 "prearranged and provided in a small dataset"이라 적습니다(`03` K4).
- **PrimitiveGeometries:** 분할마다 400,000개 절차적 생성. 높이 20–40 mm, 크기 범위가 클래스 사이에서 겹치도록 뽑아 윤곽으로만 갈리게 했습니다.

## 5. 기준선과 결과 (4절, 부록 A, G, I)

- **기준선:** APPLE-SAC, APPLE-CrossQ(트랜스포머 + 비정책 RL), APPLE-PPO, HAM(REINFORCE + LSTM), APPLE-RND(APPLE의 인식 모듈에 무작위 행동). HAM과 PPO는 시각 인코더가 필요 없는 ap_gym 환경에서만 돌렸습니다.
- **학습:** 시드 5개, 대부분 5M 환경 스텝(부록 H는 2.5M). 하이퍼파라미터는 HEBO로 CircleSquare(시각 인코더 없음)와 TactileMNIST(시각 인코더 있음)에서 시드 하나로 찾았고, CrossQ는 시각 인코더용 값을 모든 환경에 썼습니다.
- **계산:** RTX A5000 또는 3090. 시각 인코더 구성은 실행 하나에 GPU 한 장, 5M 스텝에 40–50시간. 재생 버퍼 3M 전이를 GPU 메모리에 둡니다.
- **본문 결과:**
  - APPLE의 비정책 방법이 HAM·PPO보다 일관되게 낫다(LIDARLocMazeStatic의 SAC는 PPO와 비슷).
  - Starstruck·PrimitiveGeometries에서는 어떤 방법도 RND를 분명히 넘지 못한다(Starstruck 최종 35% 대 37%, 세 클래스).
  - TinyImageNet, CIFAR10Search, TinyImageNetSearch에서 최고 방법이 RND보다 평균 손실을 많아야 0.05 낮춘다.
  - Toolbox는 최고 방법(CrossQ)도 최종 3.6 cm, 74°다. 10M 스텝으로 학습하면 SAC가 1.6 cm, 20°에 닿는데, 학습률 일정과 갱신 비율이 전체 스텝 수에 맞춰져 있어 5M 학습과 처음부터 다르게 학습된다.
  - CircleSquare, MNIST, LightDark는 일부러 쉬운 입구 과제다.
- **그림 28:** TactileMNIST에서 접촉 수에 따른 정확도와 정답 확률.

## 6. sim-to-real (부록 H)

- **방법 세 요소:** (1) 학습 중 CycleGAN 깊이→RGB 렌더링, (2) 시험 때 실제 영상을 RGB→깊이→RGB로 왕복, (3) 접촉 없는 실제 영상의 추정 깊이를 시뮬 깊이에 덧씌움(접촉하면 0.65–0.95배). 영상 공간 무작위화는 쓰지 않습니다.
- **설정:** APPLE-SAC(전체와 제거 실험), APPLE-CrossQ(전체), 2.5M 스텝, 시드 5개. 시드마다 2.0M–2.5M 스텝 평가를 평균하고 시드 평균 ± 표준편차를 보고합니다.
- **결과:** SAC 실제 67.0 ± 3.6%(에피소드 평균 54.9 ± 2.1%), 시뮬 79.6 ± 2.1%, 유지율 84%. Taxim 학습·원본 실제 평가 11.9 ± 2.8%(시뮬 84.4 ± 1.6%). 덧씌움 없음 40.3 ± 1.7%(시뮬 81.1 ± 1.8%). 왕복 없음 18.1 ± 3.4%. CrossQ 실제 60.5 ± 3.2%, 시뮬 74.4 ± 2.4%, 유지율 81%.
- **부피:** 실제 최종 절대 오차 SAC 1.54 ± 0.05 cm³, CrossQ 1.51 ± 0.04 cm³(시뮬 1.00, 1.06). 둘 다 과대 추정(추정/참 부피 비 1.08, 1.19). 왕복 없이 원본 실제 영상이면 5.20 ± 0.94 cm³, 2.27배.

## 7. 한계와 주장·증거의 틈

- **논문이 밝힌 한계:** 정적 데이터셋 말고는 온라인 실세계 평가가 없습니다. sim-to-real은 개념 증명이고 실제 평가는 기록된 접촉에 묶입니다.
- **우리가 본 틈:**
  1. "능동 인식이 필요하다"는 서술에 비해 최고 능동 방법이 시드 5개로 RND와 Holm 보정 뒤 구분되는 환경은 TMBS 8개 중 저장소 곡선으로 4개, 그림 판독 값으로 6개입니다. 그림 판독으로 구분되는 Starstruck·PrimitiveGeometries도 평균 손실이 0.96 대 0.97–0.98로 blind 수준입니다(`03` V6).
  2. 표 15 스텝 제한 두 개, 실제 데이터 분할, Starstruck 데이터 서술이 코드·표와 다릅니다(`03` V2–V3, K4).
  3. 집계 손실은 학습 길이와 일정에 달려 있는데, 규약이 학습 스텝 예산을 고정하지 않습니다. Toolbox에서 같은 5M 시점의 SAC가 5M 학습 3.8 cm·85°, 10M 학습 2.4 cm·26°입니다(`03` K10).
  4. 하이퍼파라미터를 찾은 TactileMNIST가 평가 환경이기도 합니다. 다른 환경은 옮겨 쓴 값입니다(`03` K10).
  5. CycleGAN의 영상 품질은 정량 평가가 없습니다.
  6. sim-to-real 실제 시험은 시험 숫자 100개이고, 시드별 평가 에피소드 수가 논문에 없습니다(`03` V10).
