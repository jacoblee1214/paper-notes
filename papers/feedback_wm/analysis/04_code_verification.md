# 04 논문과 공식 코드의 대조 (Feedback World Model, arXiv:2605.15705)

대상 저장소는 https://github.com/NTUMARS/Feedback_World_Model , 커밋 `46450f0ec298dca27a38bd48c2957c22f16156f0`(2026-10-22, v2 다음 날), MIT 라이선스입니다. `repo/`에 얕게 받아 정적으로만 읽었고, 실행·import·설치는 하지 않았습니다(테스트 `tests/*.py`도 돌리지 않음). 논문은 v2 기준이고 확인일은 2026-12-24입니다.

## 1. 저장소 구성

| 경로 | 내용 | 논문 대응 |
|---|---|---|
| `fwm/feedback.py` | 피드백 상태 `FeedbackState`(잔차, 보정, 전파) | 식 (8)–(12) |
| `fwm/action_aware.py` | 반사실 분산, 평균 1 정규화, β 보간, 가중 제곱 오차 | 식 (14)–(16) |
| `fwm/planner.py` | 전문가 잠재 기억, 최근접 검색, 유도 에너지, 실행 뒤 전파 | 식 (5)–(7), (10), (16), 알고리즘 1 |
| `diffusion_policy/policy/diffusion_unet_hybrid_image_policy.py` | 유도 DDPM 샘플링(마지막 τ_g 단계, 시작 임계값, 기울기 클리핑) | 식 (7), 알고리즘 1 5–13행 |
| `dyn_model/` | 잠재 월드 모델 학습(ViT 예측기 6층·16헤드, 정책의 ResNet 인코더 고정) | 부록 F |
| `eval_robomimic.py`, `eval_libero_plus.py` | 세 모드 평가(`base`, `guidance` = Std. Guid., `fwm`) | 표 1, 표 2, 표 6 |
| `configs/eval/*.yaml` (7개) | 과제별 평가 설정 | 부록 M |
| `configs/policy/*.yaml` (5개) | 정책 학습 설정(Robomimic 3, LIBERO 단일 과제, 실로봇 Peach) | 부록 F |
| `scripts/latent_prediction_mse.py` | 한 청크 앞 잠재 MSE, 에피소드 군집 부트스트랩 SE | 그림 3, 표 5, 부록 G |
| `tests/` | 피드백 식, 가중치, 유도 샘플링 연기 시험, OOD 교란 시험 | - |
| `third_party/libero_plus_local.patch` | LIBERO-Plus 로컬 패치 | 부록 C |

학습·평가 코드와 과제별 설정이 있습니다. 체크포인트, 롤아웃 데이터, 결과 파일은 저장소에 없습니다(2026-12-24 기준 확인하지 못했습니다).

## 2. 논문 ↔ 코드 대조표

| 항목 | 논문 | 코드 | 판정 |
|---|---|---|---|
| 보정 예측 | z^fb = f_θ(z_t, A) + δtL e_t (식 10) | `correct`: `z_pred + dt*gain*(z_obs − z_bar)` | 같음 |
| 상태 전파 | z̄_{t+1} = z̄_t + δt v̂_t(A^(0)) (식 11) | `propagate`: 같은 식, 첫 갱신에서 z̄ = z_0 | 같음 |
| δt | 실행 청크의 시간 | `n_action_steps / control_freq` = 8/20 = 0.4 s(Square), 15/20 = 0.75 s(그 밖) | 같음. 논문은 LIBERO δt = 0.75만 적음 |
| 이득 | 부록 M: 0.5/0.1/0.5, 0.05/0.5/0.05/0.1 | `feedback_gain` 0.5/0.1/0.5, 0.0667/0.667/0.0667/0.133 | 단위가 섞임(D2) |
| 행동 인지 유도 | 표 1 "Ours"는 켬(표 2와 같은 값) | 공개 설정 7개 모두 `use_action_aware: false`, β = 0 | 다름(D1) |
| 반사실 분산 | M = 200 상태, 행동 32개 (식 14) | `controllability_num_obs: 200`, `num_actions: 32` | 같음 |
| 정규화·보간 | w̄ = w/(평균 + ε), 1 + β(w̄ − 1) (식 15) | `normalize_weights`, `interpolate_weights` | 같음 |
| 유도 에너지 | 최근접 전문가 잠재와의 가중 제곱 거리 (식 5, 16) | `guidance_energy`: 최근접 인덱스는 `detach`, 배치 평균 | 같음 |
| 유도 입력 | 후보 행동 A^(τ) | DDPM `pred_original_sample`(깨끗한 추정치)로 에너지, 잡음 낀 궤적에 대해 미분 | 논문에 없음(D5) |
| 점수 결합 | s̃ = s_ϕ − λ∇E (식 7) | ε 예측에 λ√(1 − ᾱ_t)∇E를 더함 | 같은 식의 ε 형식 |
| 유도 구간 | 마지막 τ_g 단계 | `t < guidance_steps`, τ_g = 10(Robomimic), 15(LIBERO), DDPM 100단계 | 값은 논문에 없음 |
| 유도 시작 | 없음 | 현재 잠재와 전문가 기억의 제곱 거리 > 임계값일 때만 유도 | 논문에 없음(D3) |
| 기울기 클리핑 | 없음 | Robomimic 노름 1.0, LIBERO 끔 | 논문에 없음(D4) |
| 에너지·피드백 공간 | 부록 L에 "weighted latent representation used for feedback" 한 구절 | Transport는 손목 카메라 둘만, LIBERO는 고유감각 잠재 ×2 포함 | 논문에 없음(D6) |
| OOD 교란 (Robomimic) | 관절 7개에 N(0, 0.1²), 한계로 자름 (식 45) | `robot_perturbation_scale: 0.1`, 테스트로 한계·팔별 독립 확인 | 같음 |
| LIBERO-Plus 평가 | 변형마다 평가 | 변형마다 에피소드 하나, `categories`로 범주 선택 | 같음 |
| 예측 MSE | 단계 풀링, 에피소드 10,000회 재표본 SE (부록 G) | `latent_prediction_mse.py`: 같은 절차, 에피소드 평균의 평균도 출력 | 같음(D8) |
| 월드 모델 학습 데이터 | "same task demonstrations"(부록 F.1) | PH 시연 200개 전체, 정책은 40개(20%) | 논문보다 구체적(D7) |
| 월드 모델 학습 | 한 단계 잠재 예측 | 200 epoch, 배치 96, 학습률 5e-4 | 값은 논문에 없음 |
| 롤아웃 기준선, 칼만·RSSM, Fast-WAM 보정, 실로봇 배포 | 부록 D, J, K, F.2 | 없음 | 저장소에 없음(D11) |

## 3. 차이와 빈칸

### D1. 공개 설정에서는 행동 인지 유도가 꺼져 있다

- 공개 평가 설정 7개(`configs/eval/*.yaml`) 모두 `use_action_aware: false`, `action_aware_beta: 0.0`입니다. `eval_robomimic.py`의 docstring은 `mode=fwm`을 "Ours"로 부릅니다.
- 표 2와 표 1을 견주면 표 1의 "Ours"는 행동 인지 유도를 켠 +Action-aware 행입니다(`03` V5). 따라서 공개 설정 그대로 `mode=fwm`을 돌리면 표 2의 "+Feedback WM" 행에 해당하는 설정이 됩니다.
- `PlannerConfig`의 기본값은 `use_action_aware=True`, β = 0.2이고, README는 `planner.use_action_aware=true planner.action_aware_beta=<β>`로 켜라고 안내합니다. 표 1에 쓴 과제별 β는 설정에도 논문에도 없습니다. 표 13은 Kitchen-S3, Kitchen-S8의 β 네 값만 보여 줍니다.

### D2. 이득의 단위가 과제 묶음마다 다르다

- 부록 M의 "0.5/0.1/0.5 for Square/Tool-Hang/Transport and 0.05/0.5/0.05/0.1 for Kitchen-S3/…/LR-S6"에서 Robomimic 값은 설정의 l과 같고, LIBERO 값은 설정의 l(0.0667/0.667/0.0667/0.133)에 δt = 0.75를 곱한 δt·l입니다.
- 실제 보정 세기 α = δt·l은 Square 0.2, Tool-Hang 0.075, Transport 0.375, Kitchen-S3 0.05, Kitchen-S6 0.5, Kitchen-S8 0.05, LR-S6 0.1입니다. 모두 진동 없는 범위(α ≤ 1) 안이라는 `feedback.py` docstring의 서술과 같습니다.
- 표 12의 l 격자에는 코드의 LIBERO l 값이 없습니다(`03` V10).

### D3. 유도 시작 임계값

- 유도는 현재 관측 잠재와 전문가 기억의 최근접 제곱 거리가 임계값을 넘을 때만 켜집니다(`guided_conditional_sample`, `current_cost`). 임계값은 Kitchen-S3 1.1, Kitchen-S6 4, Kitchen-S8 5, LR-S6 5.5, Square 12, Tool-Hang 11.44, Transport 25입니다.
- 이 조건은 알고리즘 1과 본문에 없습니다. 임계값 아래에서는 표준 유도와 제안법이 모두 기본 정책과 같은 행동을 내므로, 표 1의 차이는 임계값을 넘은 단계에서만 생깁니다. 피드백 상태는 유도가 꺼진 단계에서도 `commit_action`으로 전파됩니다.

### D4. 유도 강도와 기울기 클리핑

- λ는 Square 0.05, Tool-Hang 0.02, Transport 0.2, Kitchen-S3 0.2, Kitchen-S6 0.5, Kitchen-S8 0.2, LR-S6 0.2입니다. Robomimic은 기울기 노름을 1.0으로 자르고 LIBERO는 자르지 않습니다. 둘 다 논문에 없습니다.
- 클리핑이 켜지면 유도 세기는 λ가 아니라 노름 상한으로 정해집니다. 표준 유도와 제안법이 같은 λ·클리핑을 쓰는지는 코드에서 같은 설정 파일을 쓰므로 같다고 볼 수 있습니다.

### D5. 에너지를 깨끗한 행동 추정치로 계산한다

- 코드는 매 유도 단계에서 DDPM의 `pred_original_sample`(현재 잡음 궤적에서 추정한 A^(0))을 월드 모델에 넣고, 에너지를 잡음 궤적에 대해 미분합니다. 알고리즘 1은 f_θ(z_t, A^(τ))처럼 잡음 궤적 자체를 넣는 것으로 읽힙니다.
- 분류기 유도의 흔한 관행이고 결과에 영향이 있을 수 있는 선택입니다. 논문 본문에는 없습니다.

### D6. 피드백과 에너지가 쓰는 잠재 공간

- 피드백 상태와 에너지는 `_energy_latent`가 만든 공간에서 계산됩니다. Transport는 네 카메라 중 손목 카메라 둘만(`energy_views`), LIBERO는 두 시점 시각 잠재에 고유감각 잠재를 2배로 붙입니다(`proprio_in_energy: true`, `proprio_weight: 2.0`). Square와 Tool-Hang은 모든 시점, 고유감각 없음입니다.
- 그림 3·표 5의 잠재 MSE도 이 공간의 값이므로, 과제 사이 MSE 크기는 공간 구성이 달라 직접 비교할 수 없습니다. 부록 L 식 (46)의 "weighted latent representation"이 이것을 가리키는 것으로 보이지만 구성은 논문에 없습니다.

### D7. 월드 모델 학습 데이터와 검증 분할

- Robomimic 월드 모델은 PH 시연 200개 전체로 학습합니다(`dyn_model/conf/env/*.yaml`, README "trained on all expert demonstrations"). 정책은 20%(40개)입니다. 부록 F.1의 "same task demonstrations"보다 구체적이고, 부록 D의 롤아웃 강화 WM이 "all official expert demonstrations plus rollouts"인 것과 시연 수가 같습니다.
- 검증 분할은 `make_hdf5_subset.py --last 10`으로 마지막 10개 시연을 따로 저장한 파일이고, 학습 경로는 원래 파일 전체입니다. 이 설정대로면 검증 시연 10개가 학습에도 들어갑니다. 이득 선택의 "held-out latent MSE"(§4.2, 부록 M)가 이 분할을 쓴 것인지는 논문에 없습니다.

### D8. 예측 MSE의 측정 절차

- 잠재 기록(`record_latents`)은 `guidance` 또는 `fwm` 모드의 롤아웃 중에 쌓이고, 같은 실행 청크마다 기본 예측과 보정 예측을 함께 남깁니다. 따라서 표 5의 기본 WM과 피드백 WM 열은 같은 궤적에서의 짝 비교입니다.
- 어느 모드의 롤아웃으로 표 5를 만들었는지는 논문에 없습니다. `fwm` 롤아웃이면 궤적 자체가 피드백 유도의 영향을 받습니다. 롤아웃 강화 WM 열은 별도 모델이라 같은 스크립트로 어떻게 만들었는지 저장소에 없습니다.
- 단계 풀링 평균과 에피소드 군집 부트스트랩(10,000회)은 부록 G와 같습니다.

### D9. 피드백 식은 논문 식과 정확히 같다

- `FeedbackState.correct`와 `propagate`는 식 (10), (11)을 그대로 구현합니다. 보정은 후보 행동과 무관한 상수 `dt*gain*e_t`이고 `z_obs.detach()`로 계산하므로 행동 기울기에 들어가지 않습니다(`03` §1의 4번).
- docstring은 오차 동역학 e_{t+1} = (1 − δt·l)e_t + δtΔ_t와 안정 조건 0 < δt·l < 2, 진동 없는 조건 δt·l ≤ 1을 적고, 생성자에서 이를 경고로 검사합니다. `03` §1의 유도와 같습니다.

### D10. 행동 인지 가중치

- 식 (14)–(16)과 같습니다. 분산은 `torch.var`의 기본(불편 추정)이라 1/K 대신 1/(K − 1)이지만 평균 1 정규화 뒤에는 차이가 없습니다.

### D11. 저장소에 없는 실험 코드

- Mixed BC, Filtered BC, 롤아웃 강화 WM의 데이터 수집·학습 설정(부록 D). 정책 설정 파일은 기본 정책용만 있습니다.
- 추정 이득 칼만 필터와 RSSM 기준선(부록 K, 표 10).
- Fast-WAM-Joint 피드백 구현과 평가(부록 J, 그림 6).
- 실로봇 배포 코드와 시연 데이터(README가 "not part of this release"라고 적음). Drawer-Open의 정책 설정도 없습니다(`real_peach_pnp.yaml`만 있음).
- 행동 의존·물리 탐침(부록 I, 표 7–9)과 잔차 시간 분석(부록 L, 표 11, 그림 12) 스크립트.

### D12. 저장소 README와 프로젝트 페이지의 초록

- 저장소 README의 초록은 v1 문구("a new paradigm", "convergence guarantees under mild conditions", "improves out-of-distribution (OOD) success rate by 30%")입니다. 프로젝트 페이지는 2026-12-24 기준 "+30% OOD success rate", "lifts the average OOD success rate by 30%"를 씁니다("mild conditions"는 페이지에 없음). v2 초록에서는 두 표현이 바뀌거나 빠졌습니다(`01` §6).

### D13. 외부 시뮬레이터와 환경

- `conda_environment.yaml`, robosuite 1.4.1, robomimic 0.3.0, MuJoCo 2.3.x, EGL 렌더링(`MUJOCO_GL=egl`), CUDA를 전제로 합니다. LIBERO와 LIBERO-Plus는 따로 clone하고 패치를 적용합니다. LIBERO-Plus 저장소에는 라이선스 파일이 없다고 부록 F.4가 적습니다.

## 4. 구현할 수 있는지 (이 맥: Apple Silicon, CUDA 없음)

**방법 자체는 몇 줄이라 바로 구현할 수 있고 CPU toy는 끝났습니다. 논문 수치의 재현은 이 맥에서 할 수 없습니다.**

- **가능(완료):** 표·본문 재계산(`03` V1–V12), 식 (10)–(12)의 지수 이동 평균 등가 유도와 toy 세 가지(`03` §1, T1–T3). numpy·scipy, 수 초.
- **가능(미실행, 설치 없음):** `fwm/feedback.py`와 `fwm/action_aware.py`는 torch 연산 몇 줄이라 다른 월드 모델에 그대로 옮길 수 있습니다. 내 월드 모델의 기록된 롤아웃(관측 잠재, 예측, 다음 관측)만 있으면 α 격자별 한 청크 앞 MSE를 CPU에서 계산할 수 있습니다. 노력은 반나절 안팎(추정, 측정 전).
- **승인이 있으면 가능(미실행):** 공식 단위 시험(`tests/test_fwm_core.py`는 torch만 필요)과 연기 시험. 공식 코드 실행이라 승인이 필요합니다.
- **사실상 불가:** 공식 평가는 CUDA와 EGL을 전제로 하고, conda 환경, robosuite·robomimic·LIBERO·LIBERO-Plus 설치, Robomimic PH 이미지 데이터와 LIBERO-10 시연(합계 수 GB 이상, 추정)이 필요합니다. 체크포인트가 없어 정책 7개와 월드 모델 7개를 새로 학습해야 하고, 부록 F.3은 RTX A6000 한 장 기준 400–700 GPU-시간을 적습니다.
- **불가:** 실로봇(R1 Lite, 배포 코드 없음), Fast-WAM-Joint 실험(보정 코드 없음, Wan2.2-5B 백본), 칼만·RSSM·롤아웃 기준선(코드 없음).
- **재현 시 주의:** 공개 설정 그대로면 표 1 "Ours"가 아니라 표 2 "+Feedback WM"을 재현하게 됩니다(D1). 표 1 Tool-Hang과 표 13의 시행 수는 확인해야 합니다(`03` V4).

## 5. 주장 판정 (C)

| ID | 주장 (위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | 피드백은 추가 데이터·매개변수 갱신 없이 예측을 고친다 (초록) | 확인. 코드는 덧셈 보정 하나만 바꿈. 상수 편향은 고치고 행동 의존 오차는 고치지 못함 | D9, `03` §1, T1 |
| C2 | 잠재 공간 관측기로 해석되고 수렴이 보장된다 (초록, 식 13) | 유도는 맞음. 구조는 외란 추정기(한 단계 잔차의 지수 평균)에 가깝고, 잔차 수렴 가정은 부록 L의 관측과 맞지 않음 | `03` §1, V9 |
| C3 | 예측 오차가 최대 76.4% 준다 (초록) | 값은 표 5와 같음. 실로봇 20 에피소드 값이고 시뮬 일곱 과제 평균은 31.8% | `03` V1 |
| C4 | 시뮬 평균 성공률 52% 대 40/43/45% (§5.2.3) | 평균 재현. 과제별로는 Holm 뒤 유의 과제 없음, 일곱 과제 CMH는 대 기본 0.0018, 대 표준 유도 0.013, 대 롤아웃 유도 0.060 | `03` V2, V3 |
| C5 | 행동 인지 유도가 성공률을 더 올린다 (표 2) | 방향은 같음. 차이 4–6포인트, 50회 가정 p > 0.68. 공개 설정은 꺼져 있음 | `03` V5, D1 |
| C6 | 실로봇 OOD 40 → 80%, 20 → 70% (그림 4) | 재현. Fisher p 0.023, 0.0036, Holm 뒤 Drawer-Open만 | `03` V7 |
| C7 | 다섯 교란 범주에서 성공률 +4.5–9.9포인트, 20개 중 18개에서 기본 이상 (표 3, 6) | 표 값과 같음. 네 범주의 시행 수가 없어 유의성은 정할 수 없음 | `03` V6 |
| C8 | 같은 피드백이 Fast-WAM-Joint를 개선한다 (초록, §5.2.5) | 감소율 재현. 보정식 형식이 다르고(κ배 지수 평균), 정책 차이는 비쌍체 p = 0.16 | `03` V8 |
| C9 | 칼만·RSSM보다 OOD MSE가 낮다 (표 10) | 표 값과 같음. 표 5와 크기가 2.2–3.5배 달라 평가 집합 확인이 필요하고 기준선 코드는 저장소에 없음 | `03` V11, D11 |
| C10 | 이득 0.02–0.5가 모두 MSE를 줄인다 (표 12) | 표 값과 같음. 쓰인 이득은 격자 밖이고 단위가 섞임 | `03` V10, D2 |
| C11 | 피드백·행동 인지의 추가 시간은 2% 미만 (그림 13) | 재현(1.6% 이하) | `03` V12 |
