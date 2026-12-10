# 04 논문과 공식 코드의 대조 (LNL-MDP와 LARBRID, arXiv:2611.07275)

공식 저장소 `Maincode-Research/LARBRID`(MIT)를 정적으로만 읽었습니다. 코드는 실행, import, 설치하지 않았습니다. 대조한 커밋은 `6ada51bc17f6cf5788b2ffbdf52cb88f6a21b2da`(2026-11-16)입니다. π0 저장소 `LARBRID-Pi0`(MIT, 커밋 `a1a9dd2303a0c5e0b4c518ab25fe8aa92e7280c8`)도 같은 방식으로 읽었고 서브모듈(openpi, LIBERO 포크)은 받지 않았습니다. 이 문서의 D1–D15는 차이와 빈칸의 번호입니다. 차이는 "논문이 쓴 것과 코드 기본값이 다르다"는 뜻이고, 어느 쪽이 실험에 쓰였는지는 확정할 수 없습니다.

## 1. 저장소 구성

| 경로 | 내용 | 프레임워크 |
|---|---|---|
| `online/train.py`, `online/cfg/{gym,robomimic}/*.yaml` | Gym 3과제와 Robomimic 4과제 온라인 미세조정, DSRL·LARBRID·SC·ψ-only 설정 | PyTorch, 수정된 Stable-Baselines3(`online/stable-baselines3/`), DPPO 사본(`online/dppo/`) |
| `online/stable-baselines3/stable_baselines3/{larbrid, larbrid_psi, larbrid_separate_critic, dsrl}/` | LARBRID(φ 경로), ψ-only, 분리 비평가(SC) 소거, DSRL 기준선 구현 | PyTorch |
| `offline/agents/{larbrid_i, larbrid_i_img, larbrid, larbrid_o2o, bcf, fql, ifql, iql, rebrac, sac}.py` | OGBench 오프라인: LARBRID-I, 시각 변형, LARBRID(동결 BC 흐름), 오프라인→온라인 변형, 기준선 일부 | JAX/Flax (FQL 코드 기반) |
| `offline/agents/modules/diffsr.py` | DiffSR의 φ, μ 네트워크 | JAX |
| (별도 저장소) `LARBRID-Pi0` | π0 미세조정(Aloha, LIBERO), `larbrid_psi`와 DSRL(`pixel_sac`) | JAX (jaxrl2 기반) |

- README는 설치와 실행 명령을 줍니다. 온라인은 DPPO·DSRL이 공개한 체크포인트(Google Drive 폴더)를 `./online/dppo/log`에 두라고 안내합니다. 체크포인트는 받지 않았습니다.
- 오프라인 의존성은 `jax[cuda12]`와 `d4rl`(구버전 gym 0.23.1, Cython < 3 고정)을 포함하고 `startup.sh`가 CUDA 포드 시작 시 JAX를 설치합니다(`offline/requirements.txt`, `startup.sh`).

## 2. 논문 ↔ 코드 대조표

| 항목 | 논문 | 코드 | 일치 |
|---|---|---|---|
| φ 네트워크(상태·행동 임베딩 후 잔차 MLP) | §4.1, 부록 H, 표 4: 특징 512, 은닉 512 | `ddpm.py`(PyTorch), `diffsr.py`(JAX): 임베딩 256, 특징 512, 잔차 블록 1개(은닉 512) | 일치 (온라인·오프라인 설정) |
| 점수 매칭 손실(식 3) | ε 예측, DDPM 50단계 VP | `ddpm.py:117-137`, `larbrid_i.py:62-98`: ε 예측, 50단계, 평균 제곱합 | 일치 + 보상 예측 손실이 더해짐 (D1) |
| 비평가 입력과 목표 | φ 위 비평가, 목표 φ와 목표 비평가 | `larbrid.py:234`, `larbrid_i.py:122`: 현재 φ도 목표 φ(`ddpm_target`) 사용 | 일치 (부록 H의 목표 복사본 서술과 같음) |
| TD 목표(식 4) | r + γ(Q̄(φ(s',a')) − α log π) | `larbrid.py:235-257`: a' = Φ(s', w'), 비평가 2개 최솟값, 엔트로피 항 | 일치 |
| 알고리즘 1 7–8줄 | actor: αlogπ − Q(ψ(s,w)), α 최소화 | `larbrid.py:286-312`, 엔트로피 손실 `:211` | 일치 |
| 잡음 특징 ψ의 학습 | 5줄 ‖ψ(s,w) − φ(s,Φ(s,w))‖, 본문은 MSE | `larbrid.py:373-391`: 목표 = 온라인 DDPM의 φ(s,Φ(s,w)), MSE | 분포·횟수가 다름 (D4) |
| 하이퍼파라미터(표 4) | τ 5e-3, 학습률 3e-4, 표현 학습률 1e-4, 배치 256, UTD 20, 할인 0.99, 목표 엔트로피 0 | 온라인 설정: 일치 | 일부 불일치 (D6) |
| π0 비평가 | 10개, 평균 집계, 할인 0.999 | `launch_train_sim.py`: `num_qs=10`, `critic_reduction='mean'`, 할인 0.999 | 일치 |
| LARBRID-I | FQL + φ 특징 비평가 | `larbrid_i.py`: BC 흐름 + 한 스텝 증류 + φ 비평가 | 일치 (층 수, 집계 등은 D6) |
| 추론 비용 | 같은 actor | LARBRID-I는 한 스텝 actor 호출 | 일치 (그림 6) |

## 3. 차이와 빈칸

### D1. 보상 예측 손실이 DiffSR 손실에 함께 들어간다
- 논문: 식 (3)과 알고리즘 1의 4줄은 점수 매칭 손실만 씁니다.
- 코드: `ddpm.py:126`의 `reward_loss = F.mse_loss(self.reward(z_phi), r)`와 `larbrid.py:229`의 `feat_losses = diffusion_loss + reward_loss`, JAX 쪽은 `larbrid_i.py:89-92`. 학습 가능한 푸리에 특징(RFF) 보상 머리가 모든 변형에 있습니다.
- 영향: φ가 보상까지 선형으로 읽히도록 학습됩니다(선형 MDP 정의 1의 보상 항과 같은 방향). 논문에 적힌 손실만으로는 이 항을 재구성하기 어렵습니다.

### D2. 잡음 정책이 tanh로 눌린 가우시안이고 잡음 범위가 상자로 제한된다
- 논문: 알고리즘 1과 §4.2는 "가우시안 정책 π_dp,ρ"를 SAC로 학습한다고 쓰고, 정리 1의 가정 3은 최적 정책이 디코더로 실현 가능하다는 조건입니다. 잡음 공간은 W ⊆ R^dim(A)입니다.
- 코드: 온라인은 SB3 SAC의 tanh 눌림 가우시안 actor이고, 행동 공간이 `[-action_magnitude, +action_magnitude]` 상자입니다(`env_utils.py:191-193`). 설정값은 Gym 1.5(Walker의 DSRL 설정은 2.5), Can·Square·Lift 1.5, Transport 1.0입니다. 오프라인 `larbrid.py`·`larbrid_o2o.py`는 `tanh_squash=True`이고 잡음이 (−1, 1) 상자 안에 있습니다.
- 영향: 사전학습 흐름의 학습 분포 N(0, I)에서 상자 [−1, 1]^d 안에 드는 확률은 차원 d에서 0.683^d입니다(OGBench 행동 차원을 8과 21로 가정하면 각각 약 5%, 약 3×10⁻⁴). 상자 밖에서만 실현되는 행동은 잡음 정책이 낼 수 없습니다. 이 제한은 DSRL이 이미 쓰는 설정이지만 정리의 가정 3과 어떻게 연결되는지는 논문에 없습니다.

### D3. 재생 버퍼에 잡음 w가 아니라 확산된 행동을 저장한다 (φ 경로)
- 논문: 알고리즘 1의 12줄은 (s, a, w, s', r)을 저장합니다.
- 코드: φ 경로(`larbrid`, `larbrid_separate_critic`)는 `buffer_action = action`으로 **확산된 행동**만 저장합니다(`larbrid.py:424-428`, 초기 롤아웃은 `utils.py:192`). ψ-only(`larbrid_psi`, `dsrl_sac`)는 스케일된 잡음을 저장합니다(`utils.py:194-197`). φ는 (s, a, s')으로, ψ는 (s, w, s')으로 학습됩니다.
- 영향: 논문이 말하는 φ-경로의 ψ는 w 없이 학습되고 오직 매칭 회귀(D4)로만 정해집니다. 구현은 일관되지만 알고리즘 1의 데이터 설명과 다릅니다.

### D4. ψ(잡음 특징) 매칭의 분포와 횟수, 그리고 SC 소거와의 차이
- 논문: 5줄은 D에서 뽑은 (s, w)에 대해 ψ를 φ(s, Φ(s,w))에 맞춥니다. SC 소거(§6.5)는 같은 구조에 "별도 잡음 비평가를 둔" 변형이라고 서술합니다.
- 코드:
  - LARBRID의 매칭 잡음은 `actor_target`에서 샘플링한 온정책 잡음이고(`larbrid.py:373-391`), 매칭 대상은 **온라인** DDPM의 φ입니다(`:389`, 비평가는 목표 φ를 씀). 매칭은 20번의 기울기 단계마다 한 번씩, 새 배치로 하므로 `train()` 한 번에 20번입니다(`:276-284`). 오프라인 `larbrid.py`는 `noise_feat_update_steps=3`입니다.
  - SC 변형은 잡음을 N(0, I)에서 뽑아 스케일하고(`larbrid_separate_critic.py:344`), 분리 비평가 갱신은 기울기 루프가 **끝난 뒤** `noise_critic_grad_steps`번(설정값 1)입니다(`:293-303`). DSRL은 같은 단계를 10번 합니다(`dsrl.py:327`, 설정 10).
- 영향: 소거 비교에는 (가) 브리지 식(특징 수준 매칭 대 값 수준 증류) 외에 (나) 매칭 잡음 분포(온정책 대 N(0, I)), (다) 갱신 횟수(`train()`당 20번 대 1번), (라) 출력 차원(512 대 1)이 함께 다릅니다. 그림 4(d), 9의 SC 곡선은 이 모두의 합입니다. 따라서 "브리지 식이 만든 차이"와 "매칭 절차의 차이"를 분리할 수 없습니다. 그림 판독에서 이 차이의 크기는 Halfcheetah에서 이득의 26%입니다(`03` §6).

### D5. "DSRL과 같은 하이퍼파라미터"(§6.1) 대비 설정 파일의 차이
설정 파일의 같은 과제 쌍을 비교했습니다(`online/cfg/*/dsrl_*.yaml`과 `larbrid_*.yaml`).

| 항목 | DSRL 설정 | LARBRID 설정 | 위치 |
|---|---|---|---|
| actor·비평가 크기 (Can, Hopper, Walker) | 2048 × 3층 (Halfcheetah 1024 × 3) | Can 1024 × 2, Hopper·Walker·Halfcheetah 512 × 2 | `layer_size`, `num_layers` |
| actor·비평가 크기 (Transport) | 128 × 3층 | 512 × 2층 | 같음 |
| 잡음 쪽 갱신 | `noise_critic_grad_steps` 10 | `noise_feature_grad_steps` 1 | 같음 |
| 잡음 상자 (Walker) | `action_magnitude` 2.5 | 1.5 | `gym/*walker.yaml` |
| 환경 수 (Hopper) | `n_envs` 2, `n_eval_envs` 10 | 4, 25 | `gym/*hopper.yaml` |
| 총 스텝 | (설정 없음) | Halfcheetah만 `total_timesteps: 1500000` | D13 |

학습률(3e-4), 배치(256), UTD(20), τ(0.005), 할인(0.99, Square 0.999)은 같습니다. LARBRID에는 추가로 DDPM 학습률 1e-4와 DiffSR 네트워크(특징 512)가 있습니다.

### D6. 표 4·부록 H와 설정 파일의 값
| 항목 | 논문 | 코드 |
|---|---|---|
| 온라인 은닉 크기 | 표 4: 512. 부록 H.1: 1024 | Can·Square·Lift 1024, Hopper·Walker·Halfcheetah 512, Transport 512 |
| 비평가·actor 층 수 | 표 4: 2(모든 실험) | 온라인 2. 오프라인 LARBRID-I·LARBRID: 비평가 3, actor 3 (부록 H.2 본문은 "4에서 3"이라고 씀) |
| Q 집계 | 표 4: Min (온라인+오프라인) | 온라인 `min`. 오프라인 `larbrid_i.py:396` `mean`, `larbrid.py:611` `mean`, `larbrid_o2o` `min` |
| 표현 학습률 | 표 4: 1e-4, 본문 "표현은 비평가·actor보다 느린 학습률" | 온라인 1e-4. 오프라인 `larbrid_i.py:411`은 3e-4, `larbrid_i_img`·`larbrid`·`larbrid_o2o`는 1e-4 |
| 할인 (온라인) | 표 4: 0.99 | Square 0.999 (DSRL 설정과 같음) |
| 시각 과제 | 표 4: τ 5e-3, 은닉 512 | `larbrid_i_img.py` 설정: τ 0.01, φ·μ·보상 은닉 1024, 재구성 사전학습 20000스텝 |
| π0 특징 크기 | 표 4: 특징 512, 은닉 512. H.4/말미: 이미지 임베딩 50, 층 크기 128 | π0 저장소: 특징 256, 은닉 (256, 256), φ·μ 은닉 4 × 256, 이미지 임베딩 128 (`features_dim`)·50 (`latent_dim`) |

표 4는 "특정 실험을 언급하지 않으면 모든 실험에 적용"이라고 적어서(부록 I), 실험별 값이 코드의 어느 설정에 해당하는지 논문만으로는 알 수 없습니다.

### D7. 오프라인 `larbrid.py`는 독립된 10개 헤드 앙상블 설정이다
`offline/agents/larbrid.py`의 기본 설정은 `num_ensembles=10`이고 DiffSR의 φ·μ·보상 머리와 잡음 특징도 10개의 독립 헤드입니다(파일 머리말, `:608`). 논문 §6.2는 "DSRL의 크기 10 비평가 앙상블을 피한다"고 쓰며 LARBRID-I를 사용합니다. 이 변형은 논문의 표에 쓰이지 않았고(표 2의 LARBRID는 `larbrid_o2o`, 비평가 2개) README는 실행 방법만 안내합니다.

### D8. Gym 환경이 Gymnasium v5로 대체된다
`online/train.py:62-66`은 `halfcheetah-medium-v2`, `hopper-medium-v2`, `walker2d-medium-v2`를 `HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`로 매핑합니다("mujoco_py 의존성을 없애려고, TODO"라는 주석). 사전학습 DDIM은 D4RL medium-v2 데이터로 학습한 DPPO 체크포인트입니다. 논문은 환경 버전을 적지 않고 "Gymnasium"이라고만 씁니다. 기준선(DSRL, DPPO, IDQL)이 같은 환경에서 다시 실행된 것인지, 공개 곡선을 쓴 것인지도 적혀 있지 않습니다.

### D9. 평가 절차
`online/utils.py:124-160`: 평가는 잡음을 확률적으로 샘플링하고(`deterministic_eval: False`), 평가 한 번에 `num_evals = 200` 에피소드(`eval_episodes = 200 / n_eval_envs`)를 돌리며, 성공은 에피소드 안에서 보상이 한 번이라도 `-reward_offset`을 넘으면 1입니다(`:152`). 논문은 평가 에피소드 수와 확률적/결정적 평가를 적지 않습니다. Can의 `n_eval_envs`는 10, 나머지는 25입니다.

### D10. π0 저장소의 평가와 엔트로피 설정
`examples/scripts/*.sh`: 평가 당 `--eval_episodes 10`, 최대 500000 스텝, 평가 간격 10000, 시드 기본 1234(환경 변수로 바꿈). 평가 한 번이 10 에피소드라 성공률의 단위는 0.1입니다. 목표 엔트로피는 Aloha 스크립트가 `--target_entropy 0.0`, Libero 스크립트는 지정하지 않아 기본 `auto`(= −A_d/2)입니다(`larbrid_psi_learner.py:387-390`). 표 4는 π0에 "A_d/2"를 적습니다. DSRL 쪽 Aloha 스크립트의 `--hidden_dims 128`과 LARBRID의 (256, 256)이 다릅니다.

### D11. Transport(ψ-only)의 모델 용량
Transport 설정(`larbrid_psi_transport.yaml`)의 LARBRID-ψ는 actor·비평가가 512 × 2층, DiffSR φ·μ가 512(특징 512)이고 DSRL-SAC은 128 × 3층입니다. 본문은 "공정한 비교를 위해 ψ-only로 돌렸다"고 적습니다. 비교 대상(DSRL-SAC)은 입력을 그대로 쓰는 작은 신경망이고, LARBRID-ψ는 전이에서 특징을 따로 학습하는 구조여서 용량과 구조가 모두 다릅니다. 이 과제에서 브리지 식은 쓰이지 않고(ψ-only는 φ 없이 (s, w)에서 직접 학습), 소득은 표현 학습과 비평가 구조에서 나옵니다.

### D12. 표 2의 LARBRID는 오프라인 학습 0스텝으로 시작한다
README의 LARBRID-O2O 실행 명령은 `--offline_steps=0 --online_steps=1000000 --balanced_sampling=1`이고 동결 BC 흐름은 `bcf.py`로 1M 스텝 학습한 것을 불러옵니다. 표 2 캡션은 "왼쪽 숫자는 오프라인 미세조정 성공률"인데 LARBRID 행의 왼쪽 숫자는 다섯 과제 모두 0 ± 0입니다(`03` §8). LARBRID-I의 오프라인→온라인 실행 명령은 README에 없습니다.

### D13. 초기 롤아웃 크기와 훈련 길이
- 논문 H.1: "초기에 1500개 데이터 샘플을 수집". 설정: `init_rollout_steps` Can 1501, Gym·Square 2001, Transport 20001(롤아웃 스텝 × 환경 수 × 청크 크기). 단위가 다릅니다.
- `total_timesteps`는 Halfcheetah 설정에만 있고(1.5M) 나머지는 `train.py:293`의 기본값 20,000,000입니다. 그림의 가로축(1.5–1.6M, Transport는 약 6M)은 설정 밖에서 정해진 것으로 보입니다. 또 그림의 가로축 "timesteps"는 `LoggingCallback`이 세는 환경 스텝(행동 청크 4 × 환경 수, `utils.py:82`)이고 SB3의 `total_timesteps`(벡터 환경 한 스텝에 환경 수만큼 증가)와 단위가 다릅니다.

### D14. 비평가는 φ의 비선형 함수이고 φ는 비평가 손실로 학습되지 않는다
`larbrid.py:234`는 φ를 `detach()`해 비평가에 넣습니다. 비평가는 φ 위의 MLP(온라인 2층, 오프라인 `Value` 3층, LayerNorm)라 식 (1)의 선형 Q와 다릅니다. 논문 §4.2와 부록 G.2가 비선형 머리를 쓴다고 밝히고 있고, 정리 1은 이 구조에 적용되지 않는다고도 적습니다. 구현은 서술과 같습니다.

### D15. 공개 범위
- 기준선(DSRL, DPPO의 DIPO, IDQL 등)의 OGBench·시각 결과는 다른 논문에서 가져온 값이라(논문 §6.2–6.3) 저장소에 그 실행 설정이 없습니다. 온라인 기준선은 DSRL 설정과 DPPO 사본만 있습니다.
- Gym·Robomimic 사전학습 체크포인트는 Google Drive 링크로만 안내됩니다.
- README의 clone 주소가 현재 저장소 위치(`Maincode-Research/LARBRID`)와 다릅니다(공개 위치를 옮긴 것으로 보입니다).
- π0 저장소의 서브모듈은 제3자 포크이고 ssh 주소(`git@github.com:...`)입니다. 포크가 원본 대비 어떤 수정을 하는지 확인하지 않았습니다.

## 4. 구현 가능성 (이 맥: Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음)

**이 맥에서 논문 수치의 재현은 불가능합니다. 알고리즘의 핵심 구조(DiffSR 특징 + 잡음 정책 + ψ 매칭)를 작은 과제에서 PyTorch로 구현하는 것은 가능합니다.**

| 수준 | 판정 | 근거 |
|---|---|---|
| 표·그림 재계산, 토이 (이 분석) | 완료 | numpy, scipy, torch 2.15(설치됨), 수 초–1분 |
| 알고리즘 구조의 소형 재구현 (MuJoCo mujoco 4.0, 직접 만든 도달·밀기 과제, 작은 BC 흐름 정책, PyTorch) | 가능 (조건 없음, 처리량 미측정) | 새 설치 없음. 코드가 필요한 부품은 φ·μ 네트워크, 점수 매칭, ψ 매칭, SAC 잡음 정책으로 모두 단순함 |
| 오프라인 OGBench 공식 코드 (JAX) | 조건부 → 사실상 불가 | `jax[cuda12]`, `d4rl`(mujoco-py, gym 0.23.1, Cython < 3) 고정. CUDA 전제. 한 과제 100만 스텝은 4090에서 약 1시간(그림 6의 3.6 ms/스텝 × 10⁶), 맥 CPU 시간은 미측정이며 새 환경·데이터 다운로드 승인이 필요 |
| 온라인 Gym 3과제 (공식 코드, PyTorch) | 조건부 → 사실상 불가 | `device: cuda:0`, wandb 기본 켬, DPPO 체크포인트 다운로드(크기 미확인). 기울기 단계는 설정의 `total_timesteps` 1.5M 기준 약 3.75M번(환경 4, `train_freq` 2, UTD 20에서 산정) |
| Robomimic Transport 등 | 불가 | robosuite와 사전학습 체크포인트, 약 6M 스텝, 렌더링 환경 미확인 |
| π0 미세조정 (3.3B) | 불가 | GPU와 openpi 체크포인트, 서브모듈 포크 |

**노력 추정(측정 전):**
- PyTorch 소형 재구현(LARBRID-I와 φ·ψ 경로, DSRL·SC 대조): 1–2주.
- 공식 파이프라인을 CUDA 기기에서 돌릴 때: 설치와 체크포인트 준비 1–2일, OGBench 표 1은 10과제 × 시드 4 × 약 1시간 = 약 40 GPU 시간 + 평가.
- 맥의 병목은 노력보다 **환경 설치(d4rl, robosuite), 시간, 체크포인트 크기**입니다.

참고: 코드 구조 기준 파라미터 수는 LARBRID-I가 FQL의 약 5–9배입니다(antmaze 5.3배, humanoidmaze 9.3배. 관측·행동 차원은 가정, `analysis/param_count.py`). μ 네트워크의 출력 헤드(특징 512 × 관측 차원)가 80%까지 차지합니다. 메모리는 100–190 MB(fp32, 목표 복사 포함)이며 맥에 들어갑니다.

## 5. 저자에게 확인하고 싶은 것

1. 표 1·2·3의 ±는 SD입니까, SE입니까? 표 안 기준선의 시드 수와 평가 에피소드 수는 얼마입니까? (`03` §4)
2. SC 소거에서 잡음 분포와 갱신 횟수를 LARBRID와 맞춘 결과가 있습니까? (D4)
3. 논문 표 4의 값은 어느 설정(온라인 Gym/Robomimic, 오프라인, 시각, π0)에 해당합니까? (D6)
4. Gym 실험은 `-v5` 환경입니까? 기준선도 같은 환경에서 다시 실행했습니까? (D8)
5. 표 1의 "10과제 중 7과제"는 어떤 기준입니까? (`03` §3)
6. 그림 4(a–c)의 시드 수와 음영의 정의는 무엇입니까? (D10)
