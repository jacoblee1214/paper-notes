# 04. 공식 코드 대조와 구현 가능성

## 0. 대상과 방법

- 저장소: `Rhoban/bam` (공식, 논문 §VII과 README의 인용이 가리킴). Apache-2.0. **대조 기준은 main의 커밋 `a3d02daa3d97c0af5736bc9f47b3209537db7141` (2026-12-10, v1.2.0 이후)**입니다. 얕은 복제(`git clone --depth 1`)를 정적으로 읽었습니다.
- 코드는 실행, 가져오기, 설치를 하지 않았습니다. `tests/golden/rollouts.npz`와 `bam/params/*/*.json`은 데이터로만 읽었습니다(`03` K6, K8).
- 논문 시점과 현재가 다르므로 두 시점을 구분했습니다: 논문 v4 직전의 `3840e433` (2025-11-03)의 `bam/model.py`, `simulate.py`, `actuator.py`, `erob/`, `dynamixel/`, `2R/`, `params/`를 GitHub API로 받아 현재 main과 비교했습니다. 네 액추에이터의 번들 파라미터 24개는 **두 시점에서 완전히 같습니다**.
- 읽은 파일: `bam/model.py`, `actuator.py`, `simulate.py`, `testbench.py`, `mujoco.py`, `fit.py`, `logs.py`, `process.py`, `trajectory.py`, `to_mujoco.py`, `dynamixel/actuator.py`, `erob/actuator.py`, `mjlab.py`(마찰 부분), `tests/`, `docs/`.
- 데이터: 문서가 안내하는 공개 데이터 묶음의 크기만 메타데이터로 확인했습니다(MX-64 10.9 MB, MX-106 13.8 MB, XL-320 7.4 MB, XL-330 7.1 MB, STS3215 5.1 MB). 받지 않았습니다.

## 1. 설치와 의존성

- `pyproject.toml`: 핵심 의존은 `numpy`, `colorama`만입니다. 선택 extras는 `mujoco`(`mujoco>=3.2.5`), `mjlab`(`mjlab>=1.6.1,<1.7`), `identification`(`pyzmq`, `dynamixel_sdk`, `optuna`, `cmaes`, `wandb`, `matplotlib`, `PyQt5` 등), `all`. 파이썬 3.10–3.14.
- 모델 식, 시뮬레이터, 식별(`bam.fit`)은 numpy로 CPU에서 돕니다. GPU는 `mjlab` 경로(MuJoCo Warp)에서만 필요합니다.
- 식별은 `optuna`의 CMA-ES(BIPOP 재시작)를 씁니다. `--workers N`이면 SQLite 스터디를 공유합니다.

## 2. 논문 ↔ 코드 대조 (D 항목)

판정: **일치**는 논문과 코드가 같음, **차이**는 다름 또는 논문에 없는 규칙, **미확인**은 저장소에서 찾지 못함.

| 번호 | 항목 | 논문 | 코드 | 판정 | 영향 |
|---|---|---|---|---|---|
| D1 | 진자 시험대 | 식 (1), 알고리즘 1: 점 질량 `m`, `J = ml² + Jm`, `τe = -mgl sin θ` | `testbench.Pendulum`: `J = m l² + (arm_mass/3) l²`, `τe = -(m + arm_mass/2) g l sin q`, g = 9.80665 | **차이** (팔 질량 항이 논문에 없음) | 번들 합성 로그에서 팔 질량 포함 여부가 위치 0.04–0.1 rad의 변동(`03` K6의 변형 D, 적분과 Q 차이와 합쳐진 값)에 기여 |
| D2 | M6의 이차 항 Q | 식 (10): `|τm| > |τe|`면 `Keq τe²`, `<`면 `Kmq τm²`, 부호 조건 없음, 같으면 미정의 | `compute_frictions`: 두 토크의 부호가 다를 때만 적용(`np.sign(τe) != np.sign(τm)`), 같으면 0, `|τm| = |τe|`면 0. 문서가 "번들 M6 파라미터는 이 구현으로 식별됨"이라고 명시(2026-12-09 문서 추가, `docs/theory/models.rst`). 2025-11-03 시점 코드에도 같은 조건이 있었음 | **차이** (문서화됨) | 합성 로그에서 위치 차이 MX 3.5e-5 rad, eRob 약 1e-3 rad(`03` K6, 변형 C). 같은 부호에서 예산이 논문 식 대비 최대 31% 낮음(`03` K2) |
| D3 | 적분 | 알고리즘 1 9행: `θ_{k+1} = θ_k + θ̇_k Δt + ½ θ̈_k Δt²` | `simulate.Simulator.step`: `dq += a·dt; dq = clip(dq, ±100 rad/s); q += dq·dt` (반암시적 오일러). 2025-11-03 시점도 같음 | **차이** | 같은 파라미터와 입력에서 위치가 최대 0.034 rad(MX-64) 달라짐(`03` K6, 변형 B). 식별은 코드의 규칙으로 했으므로 논문 규칙으로 재생하면 파라미터가 달라질 수 있음 |
| D4 | 서보 모델 상수와 제어 법칙 | 식 (12)–(15): PID, 전원 `Umax`, 전류 한계 `Iheat`. 상수 값은 논문에 없음 | MX: `vin=15 V`, 오차 이득 0.158(오실로스코프 실측), `max_pwm=0.9625`, P 제어만. eRob: `vin=48 V`, 최대 12 A, 제어 `amps = (q* − q)kp − damping·√kp·q̇`, `damping`은 eRob80:100이 2.0, eRob80:50이 1.0, 토크는 `±kt·vin/R − kt²q̇/R`로 잘림 | **차이** (논문에 없는 상수와 형태) | 논문만으로는 같은 서보 모델을 만들 수 없음. 식 (14)의 `Imin` 부호(`03` K1)는 코드의 비대칭 한계와 다름 |
| D5 | 식별 파라미터 집합 | 마찰 파라미터, `kt`, `R`, `Jm`(§VI-A) | 추가로 `q_offset`(2025-02 추가, 범위 ±0.1 rad), `command_delay`(2026-07 추가, 0–50 ms). 번들 파일에는 두 값이 없어 기본값 0 | **차이** (논문 밖 추가, 번들 파일에는 영향 없음) | 새로 식별하면 파라미터 두 개가 더 생김 |
| D6 | 검증 분할 | 로그의 75%로 식별, 25%로 검증 (§V-B) | `--validation_kp K`: 비례 이득이 `K`인 로그를 통째로 검증에 둠. 문서 예시는 XL330의 `kp=8` | **차이 (방식 불명)** | 비례 이득 4가지를 쓰면 한 이득이 25%라서 논문의 75/25와 맞을 수 있음(추정). 논문은 분할 방식을 쓰지 않음 |
| D7 | 최적화 | CMA-ES(optuna), 모델마다 3회 반복, 5분 미만·약 4000회 (§V-B) | `optuna.samplers.CmaEsSampler(restart_strategy="bipop")`, 기본 `--trials 100000`, 문서는 M5, M6에 더 많은 시도를 권함 | **차이 (규모)** | 논문의 4000회와 코드 기본 100,000회가 다름. 논문이 4000회로 충분했다는 서술과 번들 파라미터 7개가 범위 경계(`03` K8)인 사실이 함께 있음 |
| D8 | 파라미터 범위 | 본문에 없음(모든 파라미터 양수) | `Parameter(초기, 하한, 상한)`: 쿨롱 ≤ 0.2 N·m(eRob 10), 부하 계수 ≤ 0.5(eRob 1.0), 점성 ≤ 1.0(eRob 30), 이차 ≤ 0.01, `vs` ∈ [0.1, 1.0], `α` ∈ [1, 10] (2026-07 이후). 2025-11-03 시점은 `vs` ∈ [0.01, 3.0], `α` ∈ [0.5, 3.0] | **차이 (범위 변경)** | 번들 파라미터는 옛 범위로 식별된 값이라 현재 범위 밖의 값을 가짐(`vs` 1.6–2.6, `α` 0.84). eRob80:100 파일에는 `R`이 없고 기본 2.0 Ω가 쓰임 |
| D9 | 2R 팔 실험 | §VI-B: 팔 두 개, MuJoCo, 그림 7 | `2R/`(`sim.py`, URDF/MJCF, `mae.sh`)가 2025-11-03 시점에는 있었고 2026-05-20 커밋에서 빠짐. 현재 main과 릴리스(v1.0.0 이후)에 없음. 2R 팔의 실물 로그와 모델 파일은 2026-12-17 기준 확인하지 못함. 옛 `sim.py`의 MAE는 두 관절의 평균 절대 위치 오차의 평균 | **미확인** (그림 7을 되풀이할 자료가 확인되지 않음) | 그림 7은 이 저장소만으로 재현할 수 없음(`03` V3, V4는 그림 판독으로만 확인) |
| D10 | 물리 엔진 통합 (§IV-E) | `frictionloss`와 `damping`을 상태에서 매 스텝 갱신, τe는 이전 값 | `MujocoController.update`: `ctrl`에 모터 토크, `dof_frictionloss`에 예산, `dof_damping`에 `Kv`. 예산 계산에 쓰는 `τm`은 `qfrc_actuator`(이전 스텝), `τe`는 `-qfrc_bias + qfrc_constraint − 마찰 구속력` | **일치** (한 스텝 지연도 논문이 인정). 단, 식별 때의 시뮬레이터는 마찰과 점성을 한 번에 `clip`하는데 MuJoCo 쪽은 점성을 별도의 감쇠 항으로 풂 | 합성 진자에서 두 구현의 차이가 0.1–1.4 mrad(추종), 8–18 mrad(낙하)(`03` K7). 저장소 테스트도 평균 차이 2 mrad(낙하 10 mrad) 허용 |
| D11 | 식별 비용 | 시뮬레이션과 측정 궤적의 MAE (§V-B) | `compute_score`: 로그별 `mean|q_sim − q_log|`를 로그 수로 평균(모든 로그가 같은 가중). 시작 상태는 첫 항목의 위치와 속도(0), `reset_period` 기본 없음(전 구간 자유 롤아웃) | **일치** | — |
| D12 | 마찰 식 M1–M5 | 식 (3), (6)–(9) | `Model.compute_frictions`가 식과 같은 항을 구성(`Kc + Kv|θ̇| + 부하 + exp(−|θ̇/vs|^α)(…)`). 재구현이 번들 롤아웃과 2.2e-15 rad 안에서 일치(`03` K6) | **일치** | — |
| D13 | 논문 이후 추가 | 없음 | 모터 6종, mjlab(GPU, `bam.mjlab`), 명령 지연, 전원 전압 강하, 전류 제한, STS3215 가속도 프로필, 테스트 스위트, `to_mujoco`(M1로 접어 근사, 폐기 예정 표시) | **논문 밖** | 논문 재현에 필요한 부분은 아님 |
| D14 | 문서 예시 | — | `docs/identification/fitting.rst`의 "출력 파일" 예시가 `actuator: xl330`인데 값(`kt` 2.21, `R` 2.03, `armature` 0.026, `alpha` 1.14)은 MX-106 M6 파일과 같음 | **문서 불일치 (사소)** | 예시용으로 보이며 영향 없음 |

요약: 마찰 식 M1–M5는 논문과 코드가 같고, M6는 부호 조건 하나가 다릅니다(문서화됨). 시뮬레이션 규칙에서 논문 서술과 코드가 갈리는 곳은 적분(D3), 팔 질량(D1), 서보 상수(D4)이고, 이 셋이 논문 서술만으로 같은 롤아웃을 만들 수 없는 이유입니다. 재현의 큰 장벽은 2R 실험 자료(D9)와 eRob 식별 데이터의 부재입니다.

## 3. 현재 코드에 있는 것과 논문의 범위

- 논문 시점(2025-11)과 같은 구조: `Model`(식 6–10), `Simulator`(알고리즘 1), `fit`(식별), `MujocoController`(통합), 파라미터 24개.
- 논문 밖의 현재 기능은 `02` §5의 시간선에 정리했습니다. 그 가운데 **현재 main의 M6가 논문 식과 다르다**는 점(D2)과 **식별 범위가 바뀌었다**는 점(D8)이 논문 결과를 되풀이할 때 의미가 있습니다.

## 4. 구현 가능성 (이 맥: Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음)

**구현할 수 있는가: 예. 식 구현과 시뮬레이터는 이미 CPU에서 구현해 검증했고, 식별 파이프라인도 CPU로 가능합니다. 실물 2R 검증과 새 모터의 데이터 취득은 이 맥으로는 불가입니다.**

| 항목 | 이 맥(CPU)에서 | 근거와 조건 |
|---|---|---|
| 마찰 모델 M1–M6와 알고리즘 1 재구현 | **가능, 완료** | `analysis/toy_models.py`(약 2초, numpy). 번들 롤아웃 72개와 ≤ 2.2e-15 rad로 일치 |
| MuJoCo 통합(`frictionloss`, `damping` 갱신) | **가능, 완료** | `analysis/toy_mujoco.py`(수 초, mujoco 4.0, 설치된 환경) |
| 번들 파라미터로 시뮬레이션 사용 | 가능 | 모델은 numpy. 공식 패키지를 쓰려면 새 설치(`pip install better-actuator-models[mujoco]`)와 코드 실행 승인이 필요 |
| MX-64, MX-106 식별 재현(공개 원시 로그 약 11, 14 MB) | **조건부 가능** | 다운로드 승인(약 25 MB), 식별용 의존(optuna, cmaes) 설치 승인 필요. 계산량은 로그 약 100개 × 1200 스텝의 롤아웃을 수만 번이고, 한 로그를 파이썬 스칼라로 도는 데 약 7 ms(이 맥에서 `toy_models.py`로 잰 값, 벡터화 전)라서 벡터화하면 시간 단위 이하로 추정(측정 전) |
| eRob80:100, eRob80:50 식별 재현 | 불가(자료 없음) | 원시 로그가 2026-12-17 기준 확인하지 못함. 번들 파라미터만 있음 |
| 2R 팔 검증(그림 7) | 불가(자료 없음) | 실물 로그와 2R 모델 파일이 2026-12-17 기준 확인하지 못함. 옛 커밋에 `2R/` 시뮬레이터는 있음 |
| 새 모터의 데이터 취득 | 불가 | 서보, 전원, 진자 시험대, 통신 어댑터 필요 |
| 마찰 모델을 torch로 옮겨 미분 가능하게 | 가능 | 식은 `abs`, `exp`, `clip`뿐이고 공식 코드도 `torch` 백엔드를 이미 갖춤. 0 근처 `abs`와 `clip`의 기울기만 주의 |
| mjlab(MuJoCo Warp)으로 대규모 RL 환경 | 사실상 불가 | NVIDIA GPU 전제(맥은 MPS, 미지원으로 추정, 미확인) |

노력 추정(측정 전): 이미 한 재구현에서 torch 이식과 미분 가능한 식별까지 2–3일. MX 계열 식별 재현(자료 받기부터 번들 파라미터와 비교까지) 1–2일. 2R 검증을 새 자료로 되풀이하려면 실물 2R 팔과 로그 취득이 필요하고 이 맥의 범위 밖입니다.

## 5. 되풀이 방법

```bash
git clone --depth 1 https://github.com/Rhoban/bam repo && git -C repo checkout a3d02daa3d97c0af5736bc9f47b3209537db7141   # 이미 받음이면 생략
python3 analysis/extract_fig_values.py
python3 analysis/recompute.py
python3 analysis/toy_models.py
python3 analysis/toy_mujoco.py       # mujoco 필요
python3 analysis/param_audit.py
python3 analysis/plot_figures.py
```
