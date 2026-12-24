# 04. 공식 코드 대조와 주장 판정

공식 저장소 두 개를 얕게 받아(`--depth 1 --filter=blob:limit=1m`) 코드·설정·README만 꺼내 정적으로 읽었습니다. 실행, import, 설치는 하지 않았고 체크포인트(`.pth`)와 데이터(`.npz`)는 받지 않았습니다. 확인일 2026-12-24.

## 1. 저장소

| 저장소 | 커밋 | 내용 | 라이선스 |
|---|---|---|---|
| `world-action-verifier/wav_minigrid` | `3c8c16ba14a4afbbdfb44fb8f9908b12973e9fa3` (2026-11-16 "update config") | MiniGrid 실험 여섯 개(`exps/idm_comparison.py`, `data_efficiency_gap.py`, `state_complexity_gap.py`, `noise_robustness.py`, `wm_active_learning.py`, `afs_active_learning.py`), 모델(`src/wav_minigrid/models/wm.py`, `idm.py`), 선택 전략(`al_utils.py`), 설정(`config.py`). 저장소 안에 체크포인트 5개(각 0.1–1.1 MB)와 데이터 `.npz` 19개(합계 약 1.6 MB)가 있음 | 저장소 라이선스 파일 없음 |
| `world-action-verifier/wav_robot` | `cbe437a9698699e18414a684bdacef8d2070db82` (2026-11-07 "Update README.md") | 확산 정책 궤적 수집, 풀 구성(`datasets/build_pools.py`), 선택 전략(`datasets/data_selection.py`), Dreamer 기반 월드 모델(`wav/dreamer/`), SAILOR 학습(`wav/sailor_trainer.py`), CLAM 기반 IDM(`IDM/udrm/`), MMBench2 실험(`mmbench2/`) | 저장소 라이선스 파일 없음. `mmbench2/upstream/LICENSE`는 MMBench2 원 코드의 MIT 라이선스(Copyright 2026 Nicklas Hansen) |

로봇 README는 체크포인트를 Hugging Face(`huggingface.co/ffeng1017/WAV-MMBench-Checkpoint`)에 둔다고 적습니다. MiniGrid README의 arXiv 배지 글자는 "2510.10125"이고 링크는 2604.01985입니다.

## 2. 논문 ↔ 코드 차이 (D)

### MiniGrid

- **D1. 부목표는 상태마다 하나입니다.** 논문(식 4)은 "diverse set of K plausible future subgoals"를 뽑는다고 적습니다. 코드의 `select_and_collect_consistency_data`는 영상 모델을 `mode='inference'`로 한 번 돌려(잠재 코드 하나를 온도 0.5로 표집) 다음 상태 하나를 만들고 argmax로 이산화합니다. 설정 `NUMS_SAMPLES_PER_STATE = 1`입니다.
- **D2. 점수는 격자 전체의 교차 엔트로피입니다.** 점수 = (물체·색·상태 채널의 칸별 교차 엔트로피 평균) + 10 × (들고 있는 물체 색·종류 MSE). 월드 모델 예측을 영상 모델의 argmax 부목표에 맞춰 잰 값이고, 마스크나 변하는 칸만 고르는 처리는 없습니다. 잡음 바닥이 있는 환경이라면 바닥 칸의 불일치도 점수에 들어가는 구조입니다(활성 학습 실험 자체는 잡음 없는 3물체 풀).
- **D3. 고른 뒤 라벨을 붙이는 행동은 점수를 낸 행동이 아닙니다.** 기본 설정 `CONSISTENCY_MODE = "oracle"`에서 코드는 고른 풀 표본의 **원래 행동**(`sample['action']`)을 손으로 짠 물리 오라클(`MiniGridPhysicsOracle`)로 실행해 다음 상태를 만듭니다. 역모델이 추론한 â(점수 계산에 쓴 행동)는 `data_mode="model"`일 때만 씁니다. 알고리즘 1의 `env.step(a[idx])`와 달리, 실험은 "풀의 상태를 고르고 그 상태의 원래 전이를 라벨로 받는" 풀 기반 선택입니다.
- **D4. 기준선은 30%를 무작위로 섞고 WAV는 섞지 않습니다.** `ORACLE_RANDOM_MIX_RATIO`, `UNCERTAINTY_RANDOM_MIX_RATIO`, `PROGRESS_RANDOM_MIX_RATIO`, `RLIR_RANDOM_MIX_RATIO`가 모두 0.3이라 Hard-Oracle·Uncertainty·Progress·RLIR은 라운드마다 예산의 30%를 무작위로 고릅니다. WAV 호출은 `use_random_mix=False`라 100%를 점수 상위에서 고릅니다. 논문은 Oracle을 "상한"으로 설명하지만 코드의 Oracle은 70%만 손실 상위에서 고릅니다. 그림 4 가운데에서 Ours(1.317)가 Oracle(1.296)에 가까운 이유의 일부일 수 있습니다.
- **D5. 불확실성과 Progress의 구현.** Uncertainty는 월드 모델의 MC 드롭아웃 5회(`compute_uncertainty_via_mcdropout`)이고 논문이 인용한 앙상블 불일치 방식(문헌 [100])과 다릅니다. Progress는 첫 라운드에 이전 모델이 없어 참 행동·참 다음 상태로 계산한 손실(오라클과 같은 신호)로 대신합니다(`al_utils.py` "Fallback to loss-based (oracle-like) in round 1").
- **D6. 시드.** 그림 3에 해당하는 `data_efficiency_gap.py`, `state_complexity_gap.py`, `noise_robustness.py`는 `SEED = 42` 하나입니다. `idm_comparison.py`(그림 4 왼쪽)는 시드를 고정하지 않은 `np.random.default_rng()`로 시드 5개를 뽑아 실행마다 다릅니다. 활성 학습은 시드 52–56, AFS는 201–205입니다.
- **D7. 집계 방식과 AFS 정의.** 논문은 "세 라운드, 라운드당 100개, 둘째 라운드를 보고"입니다. README와 설정은 라운드 5개(`NUM_ROUNDS = 5`), "Rounds 1–5 averaged per seed, five-seed mean ± sample SD"입니다. AFS는 논문 식 (13)이 "예측 상태 쌍의 칸 차이 합 / 참 상태 쌍의 칸 차이 합"인데, 코드 `calculate_afs`는 행동 3·5·6(줍기, toggle, swap)에 대해 "참 결과가 다른 행동 쌍 가운데 두 예측이 모두 정확한 쌍의 비율"(strict-pair AFS)이고, 라운드당 30개 × 9라운드를 씁니다.
- **D8. 잡음 강건성 실험의 시험 집합.** 부록 E.2.2는 "잡음 수준마다 학습·시험 집합을 만든다"고 적습니다. 설정 `NOISE_ROBUSTNESS`는 잡음 바닥 1–4칸의 학습 집합을 쓰고 시험은 모두 잡음 없는 `MiniGrid-Empty-Interact-6x6-o6-v0_test.npz`입니다. 그림 3 오른쪽은 "잡음 있는 데이터로 학습하고 잡음 없는 상태에서 시험"한 결과입니다.
- **D9. MiniGrid 희소 역모델의 입력.** `SparseIDM`은 (s, s') 두 프레임에서 칸마다 Gumbel hard 마스크를 만들고(`MaskGenerator`, 초기 바이어스로 대부분 켜진 상태에서 시작), 마스크된 특징을 공간 합한 뒤, 에이전트 칸(물체 번호 10)에서 꺼낸 위치 변화와 방향 변화의 sin·cos를 따로 붙입니다. 마스크 ℓ1 가중치는 0.1입니다. 즉 에이전트 중심 특징이 손으로 주어지고, 학습 마스크는 그 위에 더해집니다. 부록 E.2.4의 "explicit geometric cues"가 이것입니다. 두 칸(에이전트와 앞 칸)만 보는 `OracleSparseIDM`도 있지만 실험 스크립트에서는 쓰지 않습니다.
- **D10. RLIR 기준선.** 설정의 전략 목록에 RLIR(순방향 먼저 도는 순환, [127])이 있고 구현도 있습니다. 논문 그림 4에는 RLIR이 없습니다.

### 로봇 (RoboMimic·ManiSkill)

- **D11. 로봇 선택 점수에는 부목표 생성기가 없습니다.** `score_idm`은 후보 궤적의 실제 연속 관측으로 IDM 행동 â를 추론하고, 월드 모델의 사후 상태 post_t에서 `img_step(post_t, â)`로 한 걸음 굴린 잠재 특징을 다음 시점의 사후 특징 post_{t+1}과 MSE로 비교한 뒤 궤적에서 평균합니다. post_{t+1}은 `wm.dynamics.observe(embed, data["action"], ...)`로 **기록된 참 행동**과 관측을 함께 넣어 만든 값입니다. 즉 "부목표"는 생성기 표본이 아니라 후보 궤적의 실제 다음 관측이고, 목표 쪽 잠재에는 참 행동 정보가 들어 있습니다. 논문 §4.2는 로봇 실험의 부목표 생성기를 설명하지 않습니다.
- **D12. 선택 일정.** 기본 설정은 월드 모델 반복 5,000에서 선택을 시작하고 5,000반복마다 120궤적을 다시 고르며, 총 200,000반복(`WM_ONLY_TRAIN_ITRS`)입니다. 배치의 50%는 전문가 데이터, 나머지의 30% 확률로 선택 풀에서 뽑아 선택 데이터는 학습 표본의 약 15%라고 README가 적습니다. 논문은 "200 epochs, 2 exploration rounds"입니다. 이 설정으로 "2라운드"를 어떻게 맞췄는지는 저장소에 없습니다. 후보 궤적은 확산 정책으로 미리 모은 것(행동 포함)이라 MiniGrid처럼 풀 기반입니다.
- **D13. IDM 하이퍼파라미터.** 표 5와 저장소 기본값이 다릅니다.

| 항목 | 표 5 | 저장소 |
|---|---|---|
| 희소성(ℓ1) 가중치 | 0.1 | `clam.yaml` `la_l1_weight: 0.0`. `train_wav_can_joint.yaml`은 "두 실행이 la_l1_weight 0과 0.1만 다르다"는 시험용 설정이고 파일 값은 0.0 |
| 잠재 행동 차원 | 16 | `clam.yaml` 8, 시험용 설정 16 |
| 갱신 횟수 | 500,000 | 시험용 설정 100,000, README 예시 50,000 |
| 영상 크기 | 256 × 256(16 × 16 패치, 16토큰) | `wav/configs.yaml` `image_size: 64` (16 × 16 패치면 16토큰) |

- **D14. 로봇 선택 방법은 넷입니다.** `random`, `progress`(첫 갱신에는 무작위로 대신), `curiosity`(README가 "uncertainty proxy"라 부르며, 최근 월드 모델 스냅숏 체크포인트들의 사전 잠재 특징 분산), `idm`. 그림 5·표 1의 Oracle과 RND에 해당하는 전략은 저장소에 없습니다. Vanilla IDM과 Sparse IDM은 IDM의 ℓ1 가중치로 나뉘는 것으로 보입니다.
- **D15. 논문에 없는 실험.** `mmbench2/`에는 MMBench2 20과제(본 10 + 새 10)에서 오프라인 WAV(250궤적 가운데 50개 선택, 지평 4), 온라인 WAV(행동 순환 CEM으로 50궤적 수집), u_s·u_r·u_f 기준선이 있습니다. v2 논문에는 이 실험이 없습니다. 온라인 버전 `wav_action_cycle.py`는 "offline state-cycle WAV와 다르다"고 적힌 행동 순환 점수입니다.

## 3. 주장 판정 (C)

| # | 주장 (위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | "2× higher sample efficiency" (초록, §1, §6) | 부분 지지 | RND 대비 200 예산에서 중앙값 2.2배. Uncertainty·Progress 대비 1.4–1.9배, Vanilla IDM 대비 1.2–1.5배(`03` V3). 측정 기준이 논문에 없음 |
| C2 | "improving downstream policy performance by over 22%" (초록), "approximately 22% … new objects and interactions" (§4.2.2) | 정의 불명 | 그림 6 물체·상호작용 보상에서 Vanilla IDM 대비 13.4%, Uncertainty 대비 20.2%, 기준선 평균 대비 23.7%. v1의 18%는 분포 안 그림 7 값(`03` V4–V5, K1) |
| C3 | 인자 검증이 순방향 예측보다 "significantly more tractable" (초록), 이론으로 보였다 (§1) | 조건부 | 명제 3.1의 계산은 맞음. 확률성 항은 잡음이 행동 관련 차원 밖에 있을 때만 큼. 명제는 크기 비이고 순위 품질은 다루지 않음(`03` §3) |
| C4 | 희소 IDM이 분포 밖 조합에서 더 강건 (RQ2, 그림 4 왼쪽) | 지지 | toggle 71.8 → 98.5%, swap 49.0 → 71.8%(그림 판독 값). 다만 MiniGrid 희소 IDM은 에이전트 위치·방향 변화를 손으로 입력받음(D9), 시드는 고정되지 않음(D6) |
| C5 | MiniGrid에서 WAV와 Oracle이 예측 오차 최저, AFS 최고 (그림 4) | 부분 지지 | Ours 대 Progress 예측 오차 p ≈ 0.044(막대=SD 가정), AFS p ≈ 0.0007. AFS 최고는 Oracle(K7). 기준선은 30% 무작위를 섞음(D4), AFS 정의가 식 (13)과 다름(D7) |
| C6 | 로봇에서 "consistently outperforms all baselines" (§4.2.1, 표 1) | 방향 지지 | 열두 비교 모두 Ours가 낮음. Vanilla IDM 대비는 Holm 뒤 과제별 유의 없음(`03` V1) |
| C7 | Wilcoxon 5%에서 유의 (부록 A.2, 표 1 †) | 확인 불가 | 과제별 시드 3이면 최소 양측 p 0.25. 쌍의 단위가 논문에 없음(`03` V2) |
| C8 | 물체·상호작용 이동에서 이득이 더 커짐 (§4.2.2) | 부분 지지 | Uncertainty·Progress 대비 오차 이득은 커지지만 Vanilla IDM 대비 보상 11.9 → 13.4%, 오차 4.1 → 4.8%(`03` V5) |
| C9 | 잡음 바닥이 σ_s만 키우고 IDM은 강건 (그림 3 오른쪽) | 지지(범위 좁음) | IDM 95.6 → 93.8%, WM 81.4 → 58.2%. 시험은 잡음 없는 집합(D8), 시드 하나(D6). 순환 점수의 순위 품질은 재지 않음 |
| C10 | WAV 점수가 오라클 순위와 가장 잘 맞음 (그림 9, 10) | 지지 | 로봇 Spearman Ours 0.73–0.89, 여섯 과제 모두 Progress와 구간 겹치지 않음(`03` V9). MiniGrid 그림 10과 v1 그림 4의 기준선 순서는 다름(`03` V10) |
| C11 | 희소 역모델이 분포 밖 전이에 올바른 행동 라벨을 줌 (정리 F.8) | 조건부 | 결정론적 동역학과 식별 조건 세 개를 가정. 실험은 라벨을 역모델로 붙이지 않고 풀의 원래 행동을 씀(D3, D11) |
| C12 | 로봇 실험의 부목표–행동–순방향 순환 (§2.3, §4.2) | 코드와 다름 | 로봇 선택 코드는 실제 다음 관측을 목표로 쓰고 목표 잠재에 참 행동이 들어감(D11) |
| C13 | 희소 IDM = 상태 특징 마스크 (식 5) | 영역마다 다름 | MiniGrid는 칸 마스크 + 에이전트 특징(D9), 로봇은 잠재 행동 ℓ1이고 저장소 기본값은 0(D13) |

## 4. 구현할 수 있는지

**판정: 논문 결과의 재현은 이 맥에서 일부만 됩니다. MiniGrid는 CPU로 시작할 수 있고, 로봇 실험은 GPU가 필요해 할 수 없습니다.** 노력 추정은 모두 측정 전입니다.

| 범위 | 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 | 필요한 것 |
|---|---|---|
| 표·그림 재계산, 그림 판독, 이론 대수, toy | **끝냄**(재계산 1초 안, 그림 판독 약 3초, toy 17초) | 없음 |
| MiniGrid 실험 여섯 개 | **승인 뒤 가능성 높음.** 모델이 작고(체크포인트 0.1–1.1 MB) 데이터가 저장소 안에 있음(합계 약 1.6 MB). 논문은 RTX 4090에서 실행당 2–3 GPU 시간이라 CPU에서는 더 걸릴 것(측정 전). `exps/wm_active_learning.py --seeds 52` 한 시드부터 | 공식 코드 실행과 패키지 설치 승인(torch 외 `requirements.txt`), 2분 넘는 계산 허가 |
| MiniGrid에서 D3·D4의 영향 보기 | 승인 뒤 가능. `CONSISTENCY_MODE="model"`(IDM 행동으로 라벨), 기준선 무작위 섞기 0 | 위와 같음 |
| 로봇 월드 모델·IDM 학습, SAILOR 정책 개선 | **불가.** 환경당 약 40 GPU 시간(L40S 6장 또는 H100 3장), robosuite·ManiSkill 시뮬레이터, 확산 정책 궤적 수집 | CUDA GPU, 시뮬레이터, 수십 GB 데이터 |
| MMBench2 실험 | 불가 | NVIDIA GPU(README가 Linux·NVIDIA 요구), 체크포인트 |
