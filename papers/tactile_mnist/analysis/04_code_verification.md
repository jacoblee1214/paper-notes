# 04. 논문 ↔ 코드 대조

대조 대상은 공식 저장소 세 개의 얕은 clone입니다: `tactile-mnist` `3c16a6a726ad566e64646cd27bebf11d8cd7a221`(2026-11-26), `active-perception-gym` `65799372eed247d3d890269b4f28d9660e27efe0`(2026-11-08), `apple` `b1792d947c3c17dc0af0fb91d314a36ce8c31bff`(2026-11-05). 정적으로만 읽었고 설치·import·실행은 하지 않았습니다. 저장소 기록은 GitHub 커밋 목록과 `registration.py`의 과거 판을 받아 비교했습니다.

## 1. 대조 요약

| 항목 | 논문 (v6) | 코드·문서·데이터 | 판정 |
|---|---|---|---|
| 관측 공간 | `sensor_img` 64×64×3, `sensor_pos` 3, `time_step` 1 (표 12, 14) | `tactile_perception_vector_env.py` 279–289행 같은 키 | 일치 |
| 행동 공간 | 상대 이동 3, 회전 있는 환경은 회전 벡터 3 | `sensor_target_pos_rel`, `sensor_target_rot_rel`, 단위 구로 투영 뒤 최대 이동 거리로 스케일 | 일치 (스케일은 논문에 없음, D6) |
| 행동 정규화 | −10⁻³·‖a‖² | −10⁻³·mean(a²) | 다름 (D3) |
| 스텝 제한 | 표 13·15 | 등록 코드 | Toolbox·TactileMNISTVolume 다름 (D1, D2) |
| 부피 손실 | 표준화 부피의 Huber, δ = 1, blind = 최적 상수 | `DEFAULT_HUBER_DELTA = 1.0`, `HuberLossFn.from_data(...).normalized` | 일치 |
| 덧씌움 크기 | 접촉 시 𝒰(0.65, 0.95) | `DR_BASE_DEPTH_CONTACT_SCALE_RANGE = (0.65, 0.95)` | 일치 |
| DR 변형 구성 | 덧씌움만, 영상 공간 무작위화 없음 | 덧씌움 + 판 관통 한계 0(`DR_MAX_PLATFORM_PENETRATION = 0.0`) | 코드에 하나 더 (D10) |
| RealSnap 창 | 다음 16개, 스텝 16 | 커밋 `03ac049ae5` "Fix the touch window of all snap environments to 16", 스텝 16 | 일치 |
| 실제 데이터 분할 | 90/10 | Hugging Face 500/100 | 다름 (D5) |
| CycleGAN | 학습·전처리 서술 | 가중치 npz 두 개만, 학습 코드 없음 | 학습 재현 불가 (D9) |
| 기준선 곡선 | 그림 5, 26–42 | `baseline-data/` CSV (시드 5개, 평활·재표집) | 재계산 가능 (D11) |

## 2. 차이 D1–D12

**D1. Toolbox 스텝 제한.** 표 15는 64, `registration.py` 721–722행의 등록 반복은 `("Toolbox", "wrench", ..., 32, False)`로 32입니다. 문서 `docs/Toolbox.md`와 `docs/TactileRegressionEnv.md` 표는 64입니다. 기준선 곡선의 에피소드 길이는 32입니다. 커밋 `ae7e5478a8`(2026-10-12) "Reduced episode length of pose estimation envs to 32 steps"에서 바뀌었고, 그 전 판(`e64f6396ea`, 2025-11-19)은 64였습니다. 그림 5의 Toolbox 값은 32스텝 에피소드의 결과로 보입니다.

**D2. TactileMNISTVolume 스텝 제한.** 표 15는 32, 코드는 16(`registration.py` 350행 `step_limit = 16`을 TactileMNIST 계열 등록 반복이 분류 379행과 부피 421–449행에서 함께 씀), 문서도 16, 곡선도 16입니다. 커밋 `f72eac7085`(2026-10-12) "Set step limit of all TactileMNIST environments to 16".

**D3. 행동 정규화의 크기.** 표 12·14는 −10⁻³·‖aₜ‖²이고, `tactile_perception_vector_env.py` 742–744행은 `np.mean(-(sensor_target_pos_rel**2) * action_regularization, axis=-1)`로 성분 평균입니다. 3차원 행동이면 논문 식의 1/3이고, 회전이 있으면 이동·회전 각각의 평균을 더합니다. RealSnap(`tactile_real_snap_env.py` 542행)도 같습니다. ap_gym의 LIDAR 환경은 `0.1 − 1e-3 * np.sum(action**2)`로 합을 쓰고, 이미지 분류 환경 문서 문자열은 10⁻³·‖a‖(제곱 없음)라 적습니다. 예측 손실(0–수 단위)보다 훨씬 작아 결과에 주는 영향은 작을 것으로 보지만 수식과 다릅니다.

**D4. Starstruck 데이터와 흔들림.** F.3.1은 "the scenes are prearranged and provided in a small dataset"이라 적고, 부록 D.2는 색인으로 생성하는 분할당 300,000개라 적습니다. `registration.py` 535행 주석("Starstruck and PrimitiveGeometries are generated procedurally")과 `StarstruckMeshDataset`은 D.2와 같습니다. 물체 흔들림은 표 13(No)과 코드(`perturb_object_pose=False`, 586행)가 같습니다.

**D5. 실제 데이터 분할.** 3.5절 90/10, 표 3과 Hugging Face touch-real-single 두 판은 500/100(83.3/16.7)입니다(`03` V2).

**D6. 스텝당 이동 거리와 도달 범위.** 논문은 행동을 "normalized relative linear target movement"로만 적습니다. 코드의 기본값(전이 0.2 s, 가속 4 m/s², 최고 속도 0.2 m/s)으로 스텝당 최대 1.5 cm, 센서 중심의 도달 범위는 7.7 × 8.1 cm입니다(`03` V13). 탐색 효율을 비교하려면 필요한 값인데 논문에 없습니다.

**D7. 평가 분할.** 3.6절은 가능하면 시험 분할에서 재라고 하고, 그림 26 캡션은 CircleSquare만 예외라 적습니다. 저장소 곡선은 Toolbox만 `train_` 접두어(시험 분할 곡선 없음)이고 나머지 TMBS는 `eval_`입니다. Toolbox는 렌치 하나라 시험 분할이 따로 없는 것으로 보이지만 캡션에 적혀 있지 않습니다.

**D8. 그림 5 오차 막대의 종류.** 저장소 README는 곡선 음영을 모집단 표준편차로 적고, 부록 H의 ±는 표본 표준편차와 맞습니다(`03` V10). 그림 5 캡션은 종류를 적지 않습니다.

**D9. CycleGAN 가중치와 학습 코드.** `tactile_mnist/resources/`에 `cycle_gan_tactile_mnist_v0.npz`(42,230,586 B)와 `cycle_gan_inverse_tactile_mnist_v0.npz`(42,246,711 B)가 있고(`git ls-tree -l`), 렌더러와 깊이 추정기가 이것을 읽습니다(torch, JAX 둘 다). CycleGAN 학습 코드, 학습에 쓴 깊이 20,000장·실제 20,000장의 목록, 학습 설정은 세 저장소에 없습니다. 그래서 부록 C의 렌더러는 쓸 수 있지만 다시 학습해 볼 수는 없습니다.

**D10. DR 변형의 판 관통 한계.** 부록 H는 방법을 세 요소로 적고 "no image-space randomization"이라 합니다. 코드의 DR 변형은 덧씌움 외에 센서 회전이 없는 환경에서 `max_platform_penetration=0.0`(겔이 판 표면에서 멈춤)을 켭니다(`registration.py` 54–57, 153–172행). 영상 공간 무작위화는 아니지만 부록 H에 적히지 않은 시뮬 설정입니다. v4의 네 번째 요소(접촉 형상 변화)는 커밋 `12cbd03768`(2026-11-26)에서 지워져 v5와 맞습니다.

**D11. 기준선 곡선과 논문 수치.** 저장소 곡선으로 본문 끝 값(`03` V5), 부록 H 표(V10, V11), 그림 28(V9)이 다시 나옵니다. 저장소에 없는 것: CrossQ 왕복 없음(15.4%), 부피 왕복 없음(5.20 cm³), 에피소드별 손실(그래서 그림 5의 "에피소드마다 자르기"는 근사만 가능, V12). LightDark의 HAM 두 시드는 곡선이 3.06M, 3.87M 스텝에서 끝납니다(`H_seed_counts`).

**D12. 데이터 라이선스 표기.** Hugging Face 데이터 카드 태그는 cc-by-2.0(mnist3d, touch-real-seq·single, wrench), abc-dataset-small은 other입니다. v5 체크리스트는 MNIST 3D·Starstruck·Real Tactile MNIST가 CC-BY 4.0이라 적었고 v6에는 해당 문장이 없습니다. 세 코드 저장소는 MIT입니다.

## 3. 하이퍼파라미터와 학습 절차

- 부록 A: HEBO로 CircleSquare(250K 스텝, HAM·PPO는 1M)와 TactileMNIST(2.5M 스텝)에서 시드 하나, 학습 전체 평균 반환을 목적값으로 했습니다. 학습률, 학습률 일정(없음·코사인·선형)과 워밍업, 옵티마이저(ADAM·ADAMW·SGD), 비정책 방법은 갱신-자료 비율 일정과 워밍업을 탐색했습니다. CrossQ는 시각 인코더용 값을 모든 환경에 씁니다.
- APPLE 저장소의 `config/`에 agent, algorithm, optimizer, schedule, transformer, experiments 설정이 있습니다. 표 2의 값과 설정 파일의 일대일 대조는 하지 않았습니다(설정이 계층으로 합쳐져 실행 없이 최종 값을 확정하기 어려움).
- 학습률 일정과 갱신 비율 증가가 전체 스텝 수에 맞춰져 있다는 부록 G의 서술(Toolbox 10M 실험)은 3.6절의 "학습 전체 평균" 지표가 학습 예산에 따라 달라진다는 뜻입니다(`03` K10).

## 4. 구현할 수 있는지

| 수준 | 판정 | 근거 |
|---|---|---|
| 표·본문 재계산, 그림 5 판독, 시드 검정, sim-to-real 표 재계산 | 가능 (완료) | `recompute.py` 약 3초, `figure_read.py` 수 초. numpy·scipy·PyMuPDF |
| CPU 장난감 (정보 이득 대 무작위 걸음, 시드 수) | 가능 (완료) | `toy_active_touch.py` 85초, numpy |
| 코드 정적 대조 | 가능 (완료) | 이 문서 §1–§2 |
| 환경을 설치해 CPU에서 몇 스텝 돌려 관측·행동·스텝 제한을 실행으로 확인 | 조건부 (승인) | `pip install tactile-mnist ap_gym`과 torch 또는 JAX 렌더러, 설치 크기 미확인. CycleGAN 모드는 npz 84 MB를 씀 |
| Real Tactile MNIST 64x64(0.133 GB)로 수동 분류기 학습, 접촉 k개 무작위 대 선택의 상한 | 가능 (미실행) | 1 GB 미만 다운로드, 직접 짠 torch 코드(CPU). 학습 시간은 측정 전 |
| MNIST 3D 메시(1.03 GB)로 장난감을 3D 높이 지도로 확장 | 조건부 (승인) | 1 GB 이상 다운로드 |
| APPLE 기준선 학습 재현 (그림 5, 26–42) | 불가 | JAX GPU, 시각 인코더 구성 실행당 RTX A5000 40–50시간, TMBS만 120회 약 5,400 GPU 시간(손 계산) |
| sim-to-real 방법 재현 (부록 H) | 불가 | 2.5M 스텝 × 시드 5개 × 구성 5개 GPU 학습 |
| CycleGAN 재학습 | 불가 | 학습 코드와 학습 영상 목록이 저장소에 없음 |
| 실물 촉각 수집 | 불가 | Franka Research 3, GelSight Mini, 3D 프린트 숫자 600개 |

이 맥(Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음)에서 GPU가 필요한 부분은 기준선 학습입니다. 노력 추정은 모두 측정 전입니다.
