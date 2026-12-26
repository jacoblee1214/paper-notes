# 04 논문과 공식 코드의 대조 (Realtime-VLA FLASH, arXiv:2605.13778)

대상 저장소는 https://github.com/dexmal/realtime-vla-flash , 커밋 `da6ceccad603695a8a3d6fa14dd410c3aadb536f`(2026-05-27)입니다. `repo/`에 `--depth 1 --filter=blob:limit=1m`로 받아 코드·설정·README·LICENSE만 꺼냈고, 실행·import·설치는 하지 않았습니다. 하위 모듈(LIBERO, ALOHA)은 받지 않았습니다. 확인 2026-12-26.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `src/openpi/models_pytorch/draft.py` | 초안 모델 `DraftChunkHead`: Gemma 디코더 층 하나, 상태 선형층(32 → 폭), 행동 질의 `nn.Embedding(50, 폭)`, 7차원 선형 머리 |
| `src/openpi/models_pytorch/spec_pi0_pytorch.py` | 추측 런타임: full/flash 경로 선택, 초안 계산, 여러 시점 검증, 앞부분 수락, 그리퍼 대체, 주기 갱신 |
| `scripts/spec/triton/pi0_spec_infer.py`, `triton_pi0_runtime.py` | Triton 커널판 같은 런타임 |
| `scripts/spec/enc_cache.py`, `spec_draft_train.py` | 초안 학습용 접두 임베딩·교사 출력 캐시 생성, 초안 학습 |
| `scripts/spec/spec_serve_policy.py`, `spec_client_libero.py` | 정책 서버, LIBERO 평가 클라이언트 |
| `scripts/spec/exp/config/{main_exp,k_ablation,threshold_ablation}.json`, `run_sweep.py`, `analyze_sweep.py` | 실험 설정, 일괄 실행, 집계 |
| `scripts/spec/pi0_benchmark.py`, `exp/plot_pi0_roofline_4090d.py` | 지연 측정, 루프라인 그림 |
| `src/openpi/training/config.py`, `src/openpi/policies/ur5_policy.py` | openpi 학습 설정(실로봇 `pg_pi0_ur5_conveyor_lora`, `..._hairbrush` 포함), UR5 입출력 변환 |
| `scripts/spec/test/*.py` | 검증 규칙·Triton 커널 단위 테스트 |

학습 코드(초안)와 평가 코드(LIBERO)가 모두 있어 이 문서는 코드 대조(D1–D15)로 씁니다.

## 2. 논문 ↔ 코드 대조표

| 항목 | 논문 | 코드 | 판정 |
|---|---|---|---|
| 청크, 재계획 | H = 50, 12개 실행 | `chunk_m = 50`, `max_exec_steps = 12`, 클라이언트 `replan_steps = 12` | 일치 |
| 초안 구조 | Gemma 블록 하나 + 선형 머리, 약 110M | Gemma 2B 한 층(MLP 16,384) + 상태 선형 + 질의 50 + 머리, 110.3M(`03` V11) | 일치 |
| 초안 입력 | 현재 이미지 특징 + 언어 + 상태 토큰 + 질의 | 이미지 인코더·언어 임베딩 출력(prefill 전) + 상태 토큰 + 질의. `last_actions` 인자는 받은 뒤 버림 | 일치 |
| 블록 마스크 | 접두·상태·행동 블록, 질의끼리 봄 | `_build_attention_mask`: 질의 → 접두+상태, 질의 ↔ 질의 | 일치 |
| 초안 목표 | 동결한 full 경로 출력 | `enc_cache.py` 기본 `target_source = "teacher_zero_noise"`(영 잡음에서 적분한 full 경로 출력) | 일치(영 잡음은 논문에 없음, D7) |
| 초안 손실 | 가중 Smooth L1 β = 1, 앞부분 최대 16, γ_prefix 0.9, 꼬리 가중 0.1 | `huber_beta = 1.0`, `loss_prefix_cap = 16`, `loss_gamma_prefix = 0.9`, `loss_tail_weight = 0.1`, `loss_gamma_tail = 1.0` | 일치(꼬리 감쇠 1.0은 논문에 없음) |
| 옵티마이저 | AdamW 2e-3, 감쇠 0.01, 배치 64, 100 에폭 | AdamW(가중 감쇠 인자 없음 = PyTorch 기본 0.01), `lr = 2e-3`, `batch_size = 64`, **`epochs = 500`**, 조기 종료(20 에폭마다 평가, 3회 개선 없으면 멈춤) | 에폭 다름(D7) |
| 체크포인트 | 앞 12단계 검증 RMS 최고 | `eval_exec_steps = 12`, 최고 검증 RMS 저장 | 일치 |
| 검증 시점 | 본문에 값 없음, K = 2 | `t_list = (0.10, 0.05)`(openpi 표기, 논문 τ로 0.90, 0.95). K = 4는 (0.4, 0.2, 0.1, 0.05), K = 1은 (0.05) | 코드에만 있음(D1) |
| 끝점 복원 | Â = Ã + (1 − τ)v | `x0_hat = x_t − t·v_t`(표기만 다르고 같은 식) | 일치 |
| 공유 잡음 | 모든 시점 같은 ε | 같은 `noise` 텐서를 K개에 펼침 | 일치 |
| 거리 | Dist_cont, 위치·회전 채널 | 정규화 행동 6채널의 L2 / √6(RMS), 실행할 앞 12단계만 | 코드에만 있음(D2) |
| 문턱 | δ = 0.15 | 실험 설정 `tau_radius = 0.15`(클래스 기본값은 0.3) | 일치 |
| 앞부분 길이 | 모든 시점에서 통과한 가장 긴 앞부분, K개 최소 | `cumprod` 후 합, K개 `min` | 일치 |
| L = 0 | 즉시 full로 | 그 라운드는 행동 0개, **다음 라운드**가 full | 표현 차이(D3) |
| 그리퍼 대체 | 검증 가지 어디든 후보 청크에 전환 → full | (a) K개 복원값의 앞 12단계에서 전환 → L = 0, (b) 초안의 수락 앞부분에서 전환 → 그 직전까지 실행, 다음 라운드 full | 범위·동작 세부 다름(D4) |
| 주기 갱신 | 표 3 PF = n | `periodic_full_every_n_draft_rounds` | 일치 |
| 스위트별 설정 | LIBERO-10만 FB & PF = 2라고 적음 | `main_exp.json`: Spatial FB·PF 0, Object FB 끔·PF 0, Goal FB·PF 4, 10 FB·PF 2 | 논문에 없음(D5) |
| 지표 | Lat, /Act, Acc, FR(캡션 정의) | 실행 라운드당 지연, 행동 가중 flash 비율, 성공 에피소드만 집계(기본) | 정의 확인 필요(D6) |
| LIBERO 평가 | 과제당 50회 | `num_trials_per_task = 50`, `seed = 7`, 스위트별 최대 단계 220/280/300/520, 시작 대기 10단계 | 일치 |
| 실로봇 학습 | LoRA, 20k, 배치 128, 코사인(예열 500), 1e-4 → 1e-5 | `pg_pi0_ur5_conveyor_lora(_hairbrush)` 같은 값, H20 8장 주석 | 일치 |
| 실로봇 평가 | UR5, 동기 루프, 세 속도 | 로봇 제어·평가 루프, 컨베이어 설정은 저장소에 없음 | D10 |

## 3. 차이와 빈칸

### D1. 검증 시점은 코드에만 있다
`SpecArgs.t_list = (0.10, 0.05)`이고 실험 설정도 같습니다. openpi 표기 x_t = t·잡음 + (1 − t)·x₀에서 t가 작을수록 행동 쪽이므로, 논문 표기 τ로는 0.90과 0.95입니다. 잡음이 작은 끝쪽 두 점만 쓰므로 정책의 조건부 폭이 이 잡음 수준보다 넓은 구간에서는 검사가 느슨해집니다(`03` T1). 표 7의 K = 4는 (0.4, 0.2, 0.1, 0.05), K = 1은 (0.05)입니다(`k_ablation.json`). 본문과 부록에는 이 값이 없습니다.

### D2. 거리는 정규화 6채널 RMS이고, 실행할 앞 12단계만 본다
`_compute_radius_prefix_acceptance`는 위치 3 + 회전 3 채널의 차이를 L2 노름으로 재고 √6으로 나눕니다. 값은 정책의 정규화(LIBERO `pi0_libero` 설정의 정규화 통계) 공간에서 계산되므로 δ = 0.15는 정규화 단위입니다. 알고리즘 1은 h = 1…H(50단계)를 도는데 코드는 `eval_h = max_exec_steps = 12`까지만 봅니다. 실행하지 않을 꼬리는 검증하지 않으므로 계산은 줄지만, Acc가 12를 넘을 수 없습니다. Triton 커널(`pi0_spec_infer.py`)도 같은 규칙입니다(`tl.sqrt(ss) / sqrt(eval_d)`).

### D3. "즉시 full로"는 다음 라운드다
L = 0이면 그 flash 라운드는 행동을 내보내지 않고(`exec_len = 0`) 클라이언트가 곧바로 다시 추론을 부르며, 대기 중인 대체 표시 때문에 그 호출이 full 경로가 됩니다. 실행 시간으로 보면 거부 한 번의 비용은 flash 라운드 + full 라운드(Triton 7.8 + 39.7 = 47.5 ms)입니다. 표 7·8의 δ = 0 행이 이 값과 맞습니다(`03` V4).

### D4. 그리퍼 대체의 범위
논문은 "검증 가지 어느 것이든 후보 청크 안에 전환이 보이면 full로"라고 씁니다. 코드는 두 단계입니다. (a) `enable_gripper_verify`: K개 복원값의 앞 12단계(청크 50단계가 아님)에서 직전 실행 그리퍼 값 대비 0 교차가 있으면 L = 0. (b) `enable_gripper_post_verify`: 실행할 초안 앞부분 안에서 전환이 있으면 전환 직전까지만 실행하고 다음 라운드를 full로 예약(`gripper_full_window = 1`). 그리퍼 채널은 검증 거리에 들어가지 않으므로, 초안의 그리퍼 값 자체는 (b)에서만 검사됩니다.

### D5. 스위트마다 다른 런타임 설정
`main_exp.json`의 표 1 구성은 다음과 같습니다.

| 스위트 | δ | 시점 | PF | 그리퍼 대체 |
|---|---|---|---|---|
| Spatial | 0.15 | 0.10, 0.05 | 0(없음) | 켬 |
| Object | 0.15 | 0.10, 0.05 | 0(없음) | **끔** |
| Goal | 0.15 | 0.10, 0.05 | **4** | 켬 |
| 10 | 0.15 | 0.10, 0.05 | **2** | 켬 |

논문은 §4.2에서 LIBERO-10의 선택(FB & PF = 2)만 설명하고 나머지 스위트의 PF와 FB는 적지 않습니다. Object 값이 표 8의 검증기 단독 값과 같은 것은 이 설정과 맞습니다(`03` V6). "phase-aware fallback으로 성능을 유지"라는 서술은 Object에는 해당하지 않고, Goal과 LIBERO-10에는 주기 갱신도 함께 들어 있습니다.

### D6. 지표 정의와 집계 범위
`analyze_sweep.py`의 정의는 다음과 같습니다.
- `effective_infer_latency_mean_ms` = 지연 합 / 행동을 실행한 라운드 수. 거부된 flash 라운드의 시간이 다음 실행 라운드에 얹힙니다.
- `infer_latency_mean_ms` = 에피소드별 호출당 평균의 평균.
- `draft_ratio` = 실행된 행동 가운데 flash 라운드에서 나온 몫(행동 가중). 행동 기록이 없을 때만 호출 비율 `draft_infer_ratio`를 씁니다.
- `accepted_action_len_mean` = flash 라운드(거부 포함)의 평균 수락 길이. 표 2의 Acc는 이것을 12로 나눈 값으로 보입니다.
- `avg_latency_per_action_ms` = 지연 합 / 실행 행동 수.
- 지연 지표는 기본으로 **성공한 에피소드만**으로 냅니다(`metric_scope = "successful_episodes"`). 명령줄 기본값은 과제마다 처음 3개 에피소드를 지연 집계에서 뺍니다(`warmup_episodes = 3`).

표 2 캡션의 FR 정의("모든 재계획 라운드 가운데 flash 라운드 비율")는 호출 비율이고, 표 7·8의 δ = 0 행(FR 0.0)은 행동 가중 비율이나 실행 라운드 기준이어야 나옵니다. 논문 표가 어느 키를 썼는지는 저자 확인이 필요합니다. 성공 에피소드만으로 지연을 내면 실패 에피소드의 대체 빈도가 빠집니다.

### D7. 초안 학습의 세부
- 목표는 영(0) 잡음에서 full 경로를 적분한 결정적 출력입니다(`teacher_zero_noise`). 따라서 초안은 주 정책 분포의 한 점(영 잡음 표본)을 흉내 내고, 검증은 무작위 잡음으로 합니다.
- 에폭 기본값은 500이고 논문 표 5는 100입니다. 조기 종료가 있어 실제 학습 길이는 데이터에 따라 정해집니다. 실험에 쓴 명령줄 값은 저장소에 없습니다.
- 학습률 일정은 LIBERO 초안에 없고(표 5와 같음), 실로봇 초안은 표 9에 코사인 일정(예열 1 에폭, 최소 1e-5)과 전역 노름 1.0 기울기 자르기가 있다고 적었는데 공개 학습 스크립트에는 일정 인자도 기울기 자르기도 없습니다. 실로봇 초안 학습 명령은 저장소에 없습니다.

### D8. 초안 초기화
`_make_draft_head`는 저장된 가중치가 없으면 VLM 언어 모델의 **첫 층** 가중치로 초안 블록을 초기화합니다(`init_from_vlm_layer`). 논문은 "VLM과 같은 구조"라고만 적습니다. 공개 초안 체크포인트 네 개는 각각 FP32 약 441 MB입니다.

### D9. 검증의 시각 문맥
`_get_cached_past_key_values`는 마지막 full 라운드의 KV 캐시를 그대로 돌려주고, flash 라운드에서 새로 인코딩한 이미지 특징은 초안에만 들어갑니다. 로봇 상태만 현재 값입니다. 논문도 §3.2와 부록 B(ε_cond)에서 이를 밝힙니다. PF = 0인 Spatial·Object에서는 대체가 일어나기 전까지 캐시가 몇 라운드든 이어질 수 있습니다. 움직이는 장면에서의 영향은 `03` T2에서 토이로 봤습니다.

### D10. 실로봇 자료
학습 설정 두 개(LoRA 20k 단계 등, 표 9와 같음)와 UR5 입출력 변환(`ur5_policy.py`, 6차원 위치·자세는 청크 첫 상태 기준 차분, 그리퍼는 절대값)이 있습니다. UR5 제어·평가 루프, 컨베이어 속도 설정, JAX-π0 기준선 실행 스크립트, 실로봇 시연 데이터(`common/conveyor_belt_sorting_6x_*`), 실로봇 주 모델·초안 체크포인트는 저장소에 없습니다.

### D11. 지연 측정 방법
서버는 CUDA 동기화 뒤 `perf_counter`로 `sample_actions_ms`를 잽니다. `pi0_benchmark.py`는 기본 두 시점 영상, 예열 5회, 100회 측정의 평균과 중앙값을 냅니다. 표 6의 값이 이 벤치마크에서 나왔는지, 평균인지 중앙값인지는 논문에 없습니다. 저장소 README의 "7.8 ms(2 views), 125 Hz 이상"은 가장 빠른 flash 라운드 기준(1000/7.8 = 128 Hz)이고, 과제 평균 19.1 ms로는 약 52 Hz입니다.

### D12. 무작위 수락 모드
모델 클래스에 `verify_mode = "random"`(무작위 길이 앞부분 수락, `random_accept_prob = 0.5`)이 있습니다. 이 모드로 돌리면 검증의 효과와 "짧은 앞부분만 실행해 관측을 더 자주 갱신하는" 효과를 나눌 수 있지만, 서버(`spec_serve_policy.py`)는 `verify_mode = "radius"`로 고정하고 논문에도 결과가 없습니다.

### D13. 수락되지 않은 꼬리
`_stitch_radius_prefix_output`은 수락 앞부분 뒤를 K개 복원값의 평균으로 채워 반환합니다. 클라이언트는 수락 길이까지만 실행하므로 결과에는 영향이 없습니다.

### D14. 라이선스 표기
저장소는 Apache-2.0(+ Gemma 사용 조건), Hugging Face 초안 모델 카드는 MIT로 표기합니다. 주 모델은 openpi `pi0_libero` 체크포인트를 씁니다.

### D15. LIBERO 평가는 추론 중 장면을 멈춘다
`spec_client_libero.py`는 `client.infer()` 응답을 받은 뒤 `env.step()`을 부르므로, 추론하는 동안 시뮬레이터 시간이 흐르지 않습니다. 그래서 LIBERO 성공률에는 지연이 들어가지 않고, 표 1의 성공률 차이는 행동 품질과 재계획 간격의 차이만 반영합니다. 지연의 효과는 실로봇 표 4에서만 시험됩니다.

## 4. 구현할 수 있는지 (이 맥: Apple M4 Pro, 약 24 GiB 통합 메모리, CUDA 없음)

**판정: 방법의 핵심(초안 + 흐름 매칭 끝점 검증 + 앞부분 수락 + 그리퍼 대체)은 작은 흐름 정책에서 이 맥으로 구현할 수 있습니다. 논문의 지연 수치(RTX 4090D, Triton)와 LIBERO 500회 × 4 평가, 실로봇 결과는 이 맥에서 재현할 수 없습니다.**

- **가능, 완료:** 표 재계산과 검정(`03` V1–V11), 정적 코드 대조(이 문서), 가우스 정책 검증 분석과 1차원 컨베이어 토이(`03` T1–T3). numpy·scipy, 수 초.
- **가능, 미실행:** 작은 흐름 매칭 정책(2차원 도달·추종 과제)에 초안 MLP와 이 저장소의 수락 규칙(`_compute_radius_prefix_acceptance`, 그리퍼 대체)을 옮겨 붙여, 검증 시점·δ·캐시 낡음을 바꾸며 수락률과 추종 오차를 재는 것. 설치된 torch(CPU/MPS)로 되고 노력은 2–4일로 추정합니다(측정 전).
- **조건부(승인 필요):** 공식 코드의 Torch 경로를 CPU/MPS에서 돌려 단일 라운드 지연이나 수락률을 보는 것. `uv` 환경 설치(transformers 교체 포함), openpi `pi0_libero` 체크포인트(수 GB, 크기 확인 전)와 초안 1개(441 MB) 다운로드가 필요하고, 3B 모델의 MPS 동작은 측정 전입니다. Triton 경로는 CUDA 전용이라 이 맥에서 돌지 않습니다.
- **불가:** RTX 4090D 지연(표 1, 2, 6), LIBERO 스위트당 500회 평가의 재현(GPU와 수 일), UR5 컨베이어 실험(로봇, 데이터, 실로봇 체크포인트가 저장소에 없음).
- **노력 추정(측정 전):** CUDA GPU(24 GB 이상)가 있으면 LIBERO 한 스위트를 공식 설정으로 돌리는 데 환경 하루, 초안 학습(논문 기준 4090D 4장 6시간) 또는 공개 초안 사용, 평가 반나절 안팎입니다.
