# 04. 공식 코드 대조와 구현 가능성

## 0. 대상과 방법

- 저장소: `serathilg/amdp` (공식 구현, 논문 부록 F 첫 문장과 프로젝트 페이지의 Code 링크). 커밋 `843eb982a0114dbb8b37d69c0ea6f957eff6f8af` (2026-11-05, "Release", 이력은 이 커밋 하나). 얕은 복제를 `repo/`에 두었습니다(`git clone --depth 1 https://github.com/serathilg/amdp repo`, 서브모듈은 받지 않음). 파일 164개(`.git` 제외), 파이썬 소스 약 12,300줄.
- **정적 읽기만 했습니다.** 코드를 실행, import, 설치하지 않았습니다. 사전학습 가중치, 학습 로그, 데이터는 저장소에서 확인하지 못했습니다.
- 읽은 파일: `README.md`, `LICENCE`, `pyproject.toml`, `config/amdp_reppo.yaml`, `config/amdp_reppo_torch.yaml`, `config/env/*`, `config/experiment_overrides/*`, `config/run/{018,019,020,021,022,023,024,036,042,044,046,048,049,052,053}/` 설정과 sweep, `src/jaxrl/amdp_reppo.py`(손실, Q-score, 롤아웃), `src/jaxrl/lagrangian_utils.py`, `src/jaxrl/eval.py`, `src/jaxrl/utils.py`(HL-Gauss, TD(λ)), `src/networks/amdp/{jax_policy,jax_integrators,jax_scheduler,jax_control_net,types}.py`, `src/torchrl/amdp_reppo.py`(손실, Q-score, 에포크), `src/torchrl/env_hyperparams.py`, `src/networks/amdp/torch_{scheduler,integrators,policy}.py`, `tests/test_{squashing,terminal_marginals,log_weights}.py`.
- 논문 표 2와 3은 PDF를 렌더링해 확인했습니다(추출 텍스트에서 열이 섞였습니다).

## 1. 설치 요구사항과 라이선스

- README: Python 3.12, "GPU with CUDA 12 compatible drivers", `uv sync`(JAX + PyTorch + MuJoCo Playground + ManiSkill3), HumanoidBench는 서브모듈(`git submodule update --init`, 포크 `serathilg/humanoid-bench` 브랜치 `update_mujoco`)과 `uv sync --extra humanoid-bench`. 로깅은 Weights & Biases(`wandb.mode=disabled`로 끔). PyTorch 학습기의 설정은 `platform.cuda: true`, `compile: true`가 기본입니다.
- 이 맥(Apple M4 Pro, MPS, CUDA 없음)에서 README 설치 경로를 그대로 쓸 수는 없습니다. JAX CPU와 PyTorch CPU 조합으로 돌릴 수 있는지는 확인하지 않았습니다.
- 라이선스: 루트 `LICENCE`는 MIT(저작권자 Serge Thilges)이고 REPPO의 MIT 고지가 이어 붙어 있습니다. GitHub API는 NOASSERTION으로 분류합니다. README도 MIT라고 적습니다.
- 수치 결과를 직접 만들 로그, CSV, IQM 집계 스크립트는 저장소에 없습니다(그림 2–5의 값을 저장소만으로 다시 만들 수 없음).

## 2. 논문 ↔ 코드 대조 (D 항목)

판정: **일치**는 논문 값과 코드 값이 같음, **차이**는 다름 또는 논문에 서술이 없는 기능, **미확인**은 저장소에서 찾지 못함. 줄 번호는 위 커밋 기준입니다(`J` = `src/jaxrl/amdp_reppo.py`, `T` = `src/torchrl/amdp_reppo.py`).

| 번호 | 항목 | 논문 | 코드 | 판정 | 영향 |
|---|---|---|---|---|---|
| D1 | actor 구조와 크기 | 표 2: 은닉 512, 3층, GeLU, 확산 16단계 | 기본 설정 `amdp_reppo.yaml`은 `num_layers: 4, num_hid: 256`. 모든 아카이브 실행 설정(`config/run/018–024, 052, 053`)이 `num_layers: 3, num_hid: 512, layer_norm: true, diff_steps: 16`으로 덮어씀. 토치 기본은 3×512 | **일치 (실험 설정 기준)**, 저장소 기본값은 다름 | 기본값으로 실행하면 논문 actor와 다름. `+run=<이름>/config`를 줘야 맞음 |
| D2 | 노이즈 스케줄과 SDE | σ ∈ [0.01, 2] 기하, X_0 = 0, 식 (5) | `jax_scheduler.py`: σ(t) = σ_min r^(1−t) √(2 ln r), σ̄²(t) = σ_max²(1 − r^(−2t)), `jax_integrators.py`: `ctrl = σ_t·net`, `x_new = x + σ_t·ctrl·dt + σ_t·noise·√dt`. 브리지 계수는 식 (44)와 같음 | **일치** | — |
| D3 | squashing | 식 (13): k = (2∫σ²)^(−1/2) | `Erf._k = sqrt(σ̄1^(−2)/2)` (`jax_policy.py` L74), `log|f'| = log 2k − ½ log π − (kx)²`. JAX는 `squashing: erf \| tanh` 지원(`049/050` tanh 절제 설정), 토치는 erf만 | **일치** | ManiSkill, HumanoidBench는 토치 경로라 erf만 |
| D4 | 손실 (식 14) | `u − σ ∇_x (1/α) Q(f_erf(X_1))` | `adjoint_state = (∇log Π⁰₁ − ∇log|J_f|) − Q_score/α`, `ctrl_target = −σ_t·adjoint_state` (J L872–873, T L498–499). erf에서는 앞 괄호가 정확히 0이지만 코드는 항을 지우지 않고 계산(tanh도 같은 경로). Q_score는 비압축 `a_T`에 대한 `Q(f(a_T))`의 자동미분 기울기(야코비안 포함). X_τ는 `μ(t)a_T + σ_{t|0T}·ε`로 직접 뽑음(식 44), τ ~ U[0,1] | **일치** | 소거는 수치상 부동소수점 수준 |
| D5 | 손실 가중과 출력 스케일 | 부록 E.8: 출력에 σ(τ) 곱, MSE에 1/σ(τ) | `w_t = σ_t⁻¹`, `adjoint_loss·w_t` (J L880, L884). KL 항(아래 D8)에는 `w_t`를 곱하지 않음 | **일치** (KL 항은 가중 없음, 논문에 서술 없음) | 두 항의 시간 가중이 다름. 고정점에는 영향 없음 |
| D6 | **Q-score 클리핑** | 식 (14)에 없음. 본문과 부록에서 언급을 찾지 못함 | `Q_score_clipping`(J L1078–1100, T L275–305): 표본별 노름이 `min(배치 p백분위수, Q_score_max_norm)`을 넘으면 노름을 그 값으로 줄임. 기본 `Q_score_max_norm = 5.0`, 백분위수 95(기본)이고 **모든 아카이브 실행 설정은 80**. 클리핑은 목표를 α로 나누기 **전**에 적용 | **차이 (논문에 없음)** | 80 백분위수이면 배치마다 노름 상위 약 20% 표본이 항상 줄어듭니다. 식 (14)의 고정점 π* ∝ exp(Q/α)가 클리핑이 켜진 상태에서 유지되는지는 논문이 다루지 않습니다. 토이에서는 TV가 조금 커졌습니다(`03` T1) |
| D7 | **저장 행동 클리핑** | 서술 없음 | 롤아웃에서 저장하는 `action = clip(sample.action, −0.999, 0.999)` (J L442, L641). 크리틱 입력 행동이 ±0.999로 제한되고, 손실에 쓰는 `action_unsquashed`는 그대로 | **차이 (논문에 없음)** | erf 끝에서 크리틱 평가가 안전해짐. 영향은 미측정 |
| D8 | **신뢰 영역의 λ** | §4.3 끝: "λ와 u를 같은 옵티마이저 단계에서 갱신, λ는 여러 단계에 걸쳐 수렴", 알고리즘 2 L23 "dual descent … 같은 단계" | 기본 `trust_region_lagrangian: dual_optimal_geometric_average`: 미니배치마다 `find_optimum_kl_lagrangian`(1차원 n-ary 탐색, `lagrangian_utils.py`)이 평균 KL이 ε가 되는 λ를 찾고, 학습되는 스칼라 `dual_lm`을 곱해 `kl_scale = stop_grad(dual_lm × opt_lm)`로 쓴다. `dual_lm`은 `−λ·sg(kl − ε)` 손실로 갱신. 쌍대 하강만 쓰는 `dual_descent`는 대안(ε = ∞ 절제는 이 경로에 `update_kl_lagrangian: false`) | **차이** | 구현은 논문의 "joint steps"보다 한 겹 더 있음: 닫힌 꼴 형태의 점별 최적 λ + 학습 스칼라. `kl_start`의 기본은 JAX 10.0, 토치 1.0, 아카이브 실험 설정은 1.0. 토치의 탐색 범위(`max 1e6`, 256점, 8회)와 JAX(`max 1e3`, 64점, 50회)도 다름 |
| D9 | 엔트로피 대리량과 온도 | 식 (15), (16), (69), 표 2 목표 엔트로피 −1.0·dim(A) | `log_weight = Σ(Girsanov 결정항 + 확률적분항) − log Π⁰₁(X_1) + log|J_f|`로 **단일 경로 추정량**(기댓값은 L_ENT, 확률적분 평균 0). 소프트 보상 `r − γ·next_log_prob·α`는 다음 상태의 행동 표본으로 계산. 온도 손실 `α·sg(dim·ent_target_mult + mean(log_weight))` (T L517–518), `ent_target_mult` 기본 1.0 → 표 2의 −1.0·dim(A)와 일치. α 초기값 `ent_start: 0.01` | **일치** (추정량이 단일 경로라 분산이 큼: `03` V7) | — |
| D10 | **에포크 수** | 표 2: AMDP 4에포크 × 128 미니배치. 부록 F: HumanoidBench "8개 미니배치, 8 에포크" | 코드가 읽는 값은 `num_epochs_actor`와 `num_epochs_critic`(T L1030–1031, J L1145, L1166). 둘 다 기본 4이고 `config/amdp_reppo_torch.yaml`이 명시적으로 4를 둠. `experiment_overrides/humanoid_bench.yaml`의 `num_epochs: 8`은 이 두 키가 있으면 사용되지 않음(JAX는 `anneal_lr`에서만 `num_epochs`를 씀). `019_hb_eval/config.yaml`도 `num_epochs_actor: 4` | **차이 (아카이브 설정 경로 기준)** | HumanoidBench 아카이브 설정은 8이 아니라 4에포크로 돔. 보고된 실행에서 다른 명령줄 덮어쓰기가 있었는지는 확인할 수 없음 |
| D11 | **이산화** | 연속시간 식과 16단계 | 샘플링은 왼쪽 점 Euler(`t = step·dt`, `dt = 1/N`), 학습은 τ를 U[0,1]에서 연속으로 뽑고 브리지는 연속시간 공식. u = 0에서 N단계 종단 분산은 Σσ(t_i)²Δt이고 σ̄1²보다 큼 | **논문에 서술 없음** | N = 16에서 분산비 1.37, u = 0의 행동이 균등이 아님(`03` V6). 저자의 테스트(`test_terminal_marginals.py`)는 이 O(dt) 수렴을 인지하고 있음 |
| D12 | **시드와 평가 프로토콜** | §5: "모든 실험 10시드", IQM | 아카이브 sweep의 시드: MJX DMC(`020`)와 humanoid(`021`)는 0–9, BoN 실행(`022`, `023`)은 0–9, ManiSkill `018`은 시드 `0` 하나, HumanoidBench `019`는 시드 0, 1, 2, ManiSkill `024`는 0–4. `020/021`은 `eval_first_episode_only`를 `True`와 `False` 둘 다 훑음. 논문은 첫 에피소드만 평가하는지 서술하지 않음 | **차이 또는 미확인** | ManiSkill과 HumanoidBench의 시드 수가 아카이브 설정에서는 10이 아님. `num_seeds=<n>` 옵션과 다른 명령줄로 더 돌렸을 수 있어 확정할 수 없음 |
| D13 | Best-of-N 평가 | N = 16개 샘플을 Q로 평가해 최고 선택 (§5) | `make_best_of_n_policy_factory`: N개 SDE 샘플, 현재 크리틱 `critic(critic_obs, action)`의 argmax. `best_of_n_values: [16.0]`을 켠 실행이 `022`, `023`, `024`와 `042–053`의 다수 | **일치** | `022`, `023`, `024`의 sweep은 `ent_target_mult`를 {1.0, 0.5}로 훑는 격자임. 그림 2의 AMDP BoN이 어느 실행에서 왔는지, 0.5가 포함되는지는 논문과 저장소만으로 확인할 수 없음 |
| D14 | **오프폴리시 학습기** | 그림 3, 표 3(DMC dog, humanoid; UTD 2, 버퍼 10⁶, 배치 256, 탐험 스텝 5) | 저장소에는 온폴리시 학습기(`jaxrl`, `torchrl`)만 있고 리플레이 버퍼, UTD, dm_control 환경 코드를 찾지 못함 (`grep replay\|off.policy\|utd` 결과 없음) | **미확인 (미공개)** | 그림 3과 부록 G.5는 이 저장소만으로 재현할 수 없음 |
| D15 | **reverse-KL, DIME, 기준선** | 표 1, 8의 rev. KL, 그림 4c/d, 기준선(REPPO, PPO, SPO, DPPO, FPO, DIME, QSM, Diff-QL, Consistency-AC) | 저장소에 reverse-KL 목적함수와 DIME, 기준선 구현이 없음. REPPO는 기반 코드로 인용(별도 저장소 `cvoelcker/reppo`). 벤치마크 스크립트 `amdp_reppo_benchmark.py`는 AMDP 경로만 시간을 잼 | **미확인 (미공개)** | 표 1과 8의 rev. KL, REPPO 열과 그림 4c/d의 reverse-KL 곡선은 이 저장소만으로 재현할 수 없음 |
| D16 | 시간 측정 설정 | 표 8: 5환경, 4회, 16/128단계 | `config/run/052_mjx_bench`: HopperHop, WalkerRun, CartpoleBalance × 16/128단계, 시드 0 + 추가 1·2·3 = 4회. `053_mjx_hum_bench`: G1JoystickRoughTerrain, T1JoystickFlatTerrain × 16/128, 4회. 모두 `best_of_n_values: [16.0]`, `num_eval: 21` | **일치** (v2 표 8의 열 이름 G1 Rough, T1 Flat과 일치) | v1의 열 이름(G1 Flat, T1 Rough)은 달랐음 |
| D17 | ManiSkill 할인율 | 부록 F: AMDP, REPPO, DIME에 γ = 1 − 10/L (L = 에피소드 길이) | `experiment_overrides/maniskill.yaml`이 γ = 0.8을 상수로 둠(L = 50이면 맞음). sweep의 과제별 에피소드 길이는 50, 80, 100이 섞여 있고 γ를 과제별로 바꾸는 코드는 찾지 못함(`env_hyperparams.py`에는 값 범위(vmin, vmax)만) | **차이 가능** | L = 80, 100 과제에서는 휴리스틱이면 0.875, 0.9. 다른 덮어쓰기가 있었는지는 확인할 수 없음 |
| D18 | 크리틱 | 표 2: 3층 512, HL-Gauss 151 bin, 보조 손실 | `critic_hidden_dim: 512`, `num_bins: 151`, `hl_gauss: true`, 인코더·헤드·예측 각 2층, 보조 손실 `aux_loss_mult: 1.0` (REPPO 구조). 층 수 표기("3")와 코드의 구성(2+2+2)은 직접 대응하지 않음 | **일치 (값), 표기 차이** | 논문 표만으로 REPPO 구조를 재구성하기 어려움 |
| D19 | 서브모듈과 설치 | — | HumanoidBench는 별도 포크의 브랜치를 서브모듈로 요구 | 참고 | 서브모듈은 받지 않았음 |

### 2.1 가장 중요한 차이 해설

**D6 Q-score 클리핑.** 식 (14)의 목표는 `σ ∇_x Q/α`이고 논문은 이 손실의 고정점이 π* ∝ exp(Q/α)라고 서술합니다. 코드는 목표를 만들기 전에 Q-score의 노름을 배치 백분위수(실험 설정 80)와 5.0 중 작은 값으로 줄입니다. 백분위수 기준이므로 배치마다 상위 약 20% 표본이 항상 줄어들고, α가 작을수록(초기 0.01) 클리핑 전 노름이 상대적으로 커서 더 자주 걸릴 가능성이 있습니다(후자는 가능성). 클리핑 효과는 논문에 소거 실험이 없어 논문 결과로는 알 수 없습니다. 1차원 토이에서는 TV가 조금 커졌습니다(`03` T1, 시드 2개).

**D8 신뢰 영역.** 논문은 REPPO를 따라 λ와 u를 같은 단계에서 갱신한다고 씁니다. 코드는 매 미니배치에서 평균 KL이 ε가 되도록 하는 점별 최적 λ를 1차원 탐색으로 푼 뒤 학습 스칼라를 곱합니다. 결과적으로 쓰이는 방식은 "(λ·KL) 항의 계수를 밖에서 계산한다"에 가깝고, 명제 4.2의 고정점 보존 논리(손실이 두 이차항의 합)는 유지됩니다. 다만 §4.3 서술만으로는 이 구현을 재현할 수 없습니다.

**D10 에포크.** HumanoidBench의 8 에포크는 설정 파일의 `num_epochs: 8`이 읽히지 않는 경로라 아카이브 설정으로는 4에포크가 됩니다. 이 값이 결과에 어떤 영향을 줬는지는 알 수 없습니다.

**D14, D15 코드 범위.** 부록 F 첫 문장은 "모든 실험을 재현하는 코드"가 이 저장소에 있다고 서술합니다. 2026-12-10 현재 저장소에는 AMDP의 온폴리시 학습기, OU 변형, 실험 설정 아카이브가 있고 오프폴리시 실험, reverse-KL 목적함수, 기준선은 확인되지 않습니다. 확인할 수 없는 부분이 공개 범위의 설계인지 아직 올리지 않은 것인지는 알 수 없습니다.

## 3. 이론 요소의 코드 쪽 확인

저자 테스트(CPU, JAX; 실행하지 않고 내용만 읽음)가 다음을 검사합니다.
- `test_squashing.py`: erf 로그 야코비안이 자동미분과 일치, 역변환, `k`가 기준 표준편차와 맞음, 해석적 보정 기울기(erf `−2k²x`, tanh `−2 tanh x`)가 `sde_sample`의 자동미분 값과 일치.
- `test_log_weights.py`: **영 제어에서** Girsanov 항이 정확히 0이고 `log_weight`가 `dim·ln 2`(상수)로 소거됨(식 80). 이 논문 V8에서 해석적으로 확인한 것과 같은 항등식입니다.
- `test_terminal_marginals.py`: 종단 분산이 `Σσ²Δt`(왼쪽 점)와 일치하고 연속 분산으로 O(dt) 수렴한다고 적음(D11).
- `test_scheduler.py`, `test_lagrangian_search.py`(최적 λ 탐색이 쌍대 근과 일치), `test_entropy_estimator.py`(SNIS 엔트로피 추정).

즉 구조 수식(식 13, 44, 80, 15의 영 제어 항등식)은 코드가 검사로 뒷받침합니다. 검사하지 않는 것은 학습 성능과 D6–D10의 구현 선택입니다.

## 4. 구현 가능성 (이 맥)

**맥 환경:** Apple M4 Pro, 통합 메모리 약 24 GiB, MPS 있음, CUDA 없음. 저장소 루트 가상환경에 torch 2.15와 mujoco 4.0이 있습니다(JAX, ManiSkill, MuJoCo Playground, HumanoidBench, hydra, wandb는 없음).

**판정: 논문 결과의 재현은 불가능합니다. 핵심 알고리즘의 재구현과 축소 검증은 가능하고, 공식 코드를 돌리려면 승인이 필요합니다.**

| 수준 | 판정 | 근거 |
|---|---|---|
| 63개 온폴리시 환경 × 10시드 재현 (그림 2, 4, 5) | **불가** | MJX와 ManiSkill `physx_cuda`는 GPU 전제, 저자 보고로 MJX 환경당 약 20분(A100급), 휴머노이드와 ManiSkill 1–3시간, HumanoidBench 수 시간(F.4). 10시드 × 63환경 |
| 오프폴리시 DMC dog, humanoid (그림 3, 표 3) | **불가** | 코드가 없음(D14). dm_control dog은 행동 38차원, 10⁶ 스텝 |
| 표 1, 8의 시간 비율 재현 (A100 5환경) | **불가** (절대 시간) | JAX GPU 전제, reverse-KL 코드 없음(D15). 비율의 구조는 합성 데이터와 작은 MLP로 CPU/MPS에서 직접 측정할 수 있음 |
| 공식 코드 실행 (JAX CPU, MJX CartpoleSwingup 소규모) | **조건부** | 새 가상환경과 패키지 설치(JAX, MuJoCo Playground, hydra, wandb 등), 공식 코드 실행 승인 필요. README는 CUDA 12 전제. CPU 속도는 측정 전이라 5×10⁷ 스텝은 비현실적일 수 있고 `total_time_steps` 축소가 필요 |
| AMDP를 PyTorch로 직접 재구현 (식 14, erf, 대리 엔트로피, 신뢰 영역) + 직접 짠 소형 환경 | **가능** | 새 패키지 없음(torch, mujoco 4.0). 알고리즘 부분 300–500줄(추정). 환경은 직접 작성(진자, 카트폴 등). **3–5일(추정, 측정 전)** |
| 토이 (식 14 고정점, 이산화, 엔트로피 간극) | **완료** | `analysis/toy_ram_1d.py`(약 1분 30초), `recompute.py`(수 초) |
| 1B actor VRAM 24.1 GiB (F.3) | **불가** | 이 맥 통합 메모리 전체와 같은 크기. 106M은 4.7 GiB 수준이라 MPS로 가능할 수 있으나 미확인 |

노력 추정(전부 측정 전): 공식 코드 환경 구성과 스모크 테스트는 0.5–1일, 재구현은 3–5일, 재구현으로 D6, D8, D11 소거를 확인하는 데 1–2주입니다.
