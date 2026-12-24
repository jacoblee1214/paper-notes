# 04. 논문 ↔ 공식 코드 대조

## 0. 대상과 읽은 방법

- 저장소: https://github.com/galilai-group/stable-worldmodel (MIT). `git clone --depth 1 --filter=blob:limit=1m --no-checkout` 뒤 코드·설정·테스트·문서(.md)·README·LICENSE·CI만 checkout했습니다(288개 파일, `docs/assets`의 GIF·PNG 제외).
- 주 대상: main `21446f1ede6d5284e981bd7b47f432b994e6d812`(2026-10-02, 버전 0.1.1).
- 논문 시점 대조: 태그 0.1.0 `56e64a6bef4036c52e5fcbf12cdce0ad638b0a66`(2026-05-25, 논문 5일 뒤)과 0.0.5 `3a85ac6888c39db90af648993fd0b23ac4c0a51d`(2026-02-24)를 같은 방식으로 받아 `git show`·`git grep`으로만 읽었습니다.
- 실행, import, 설치는 하지 않았습니다. 데이터·가중치는 받지 않았습니다.

## 1. 판 사이 변화 (코드 쪽)

| 항목 | 0.0.5 (2026-02) | 0.1.0 (2026-05, 논문 직후) | main 21446f1 (2026-10) |
|---|---|---|---|
| solver 위치 | `stable_worldmodel/solver/` (cem, gd, mppi, discrete) | `stable_worldmodel/solver/` 8개 | `stable_worldmodel/planning/solver/` 8개, `swm.solver` 없음 |
| 세계 모델 모듈 `wm/` | - | gcrl, lewm, pldm, prejepa | + tdmpc2, genie |
| 데이터 형식 | - | lance, hdf5, video, folder, lerobot | + lance_video |
| 잠금 파일 | `uv.lock` 있음 | 없음 | 없음 |
| 테스트 (`.py` 파일 / `def test_`) | 14개 / - | 30개 / 936개 | 50개 / 1,165개 |

0.1.0에서 main까지 `stable_worldmodel`·`scripts`·`tests`에서 136개 파일, 13,240줄 추가·1,761줄 삭제가 있었습니다(`git diff --stat`). README는 "APIs may change between minor versions"라고 적습니다.

## 2. 논문 기능 ↔ 코드 대조표

| 영역 | 논문 이름(위치) | 코드(main) | 판정 |
|---|---|---|---|
| 데이터 | Lance (§3.3) | `data/formats/lance.py` `LanceDataset`, `LanceWriter`, 기본 형식 `format='lance'` | 있음 |
| 데이터 | HDF5, MP4 | `hdf5.py`, `video.py`(열은 .npz, 영상 열은 에피소드마다 .mp4) | 있음 |
| 데이터 | LeRobot 지원·변환 | `lerobot.py` `LeRobotAdapter`(읽기만, writer 없음), `lerobot>=0.5.0`은 Python 3.12 이상 | 있음(읽기 + `convert`로 Lance 변환) |
| 데이터 | `swm.data.convert()`(부록 B) | `data/utils.py:251` `convert(source, dest, dest_format='lance')`, CLI `swm convert` | 있음 |
| 데이터 | - | `folder`, `lance_video`(Lance 안에 MP4 blob) | 코드에만 있음 |
| 추상 | `World` | `world/world.py` `World` | 있음(D1의 인자 차이) |
| 추상 | `MPCPolicy` (§3.2, §3.3, 부록 B·D) | 없음. `policy.py` `WorldModelPolicy(solver, config)` | 이름 다름(D1) |
| 추상 | `FeedForwardPolicy`, `RandomPolicy`, `ExpertPolicy` | `policy.py` | 있음 |
| 추상 | `Costable`, `Actionable`, `get_cost` | `protocols.py`. main은 세계 모델에서 `get_cost`를 떼고 `planning.ShootingCostEvaluator`가 `Dynamics`(encode/rollout)와 `Objective`를 묶음 | 있음(구조 바뀜) |
| solver | Predictive Sampling, CEM, iCEM, MPPI, Categorical CEM, GD, PGD, Lagrangian (표 3) | `planning/solver/` 8개 클래스 | 있음 |
| solver | **GRASP** (§3.3, 표 3, 알고리즘 17) | 없음(main, 0.1.0 모두. `grasp` 검색 결과는 환경 설명의 "grasp"뿐) | 없음(D2) |
| solver | Adam (그림 1) | `GradientSolver` + `scripts/plan/config/solver/adam.yaml`(`torch.optim.AdamW`, lr 0.1) | 설정으로 있음 |
| 기준선 | GCBC, GCIQL, GCIVL | `scripts/train/gcbc.py`, `gciql.py`, `gcivl.py`, `wm/gcrl/` | 있음 |
| 기준선 | DINO-WM | `wm/prejepa/`, `scripts/train/prejepa.py`(README: "reproduces DINO-WM") | 있음(이름 다름) |
| 기준선 | PLDM, LeWM | `wm/pldm/`, `wm/lewm/`, `scripts/train/pldm.py`, `lewm.py` | 있음 |
| 기준선 | TD-MPC2 | 0.1.0: `scripts/train/tdmpc2.py`, `scripts/expert/tdmpc2_online.py`. main: + `wm/tdmpc2/` | 있음 |
| 기준선 | - | HILP(`scripts/train/hilp.py`), Genie(main, `wm/genie/`) | 코드에만 있음 |
| 환경 | DMC, OGBench, 고전 제어, Fetch, Craftax, ALE, PushT, TwoRoom (부록 C) | `envs/__init__.py`에 `swm/*` 42개 등록, ALE는 `ale_py` 등록 | 있음 |
| 환경 | - | `swm/PFRocketLanding-v0`, `swm/Piecewise-v0`, `swm/SimplePointMaze-v0`(등록), `robocasa.py`(미등록), `image_positioning`(주석 처리) | 코드에만 있음 |
| FoV | 시각·기하·물리 요인 (§3.4) | PushT: agent{color, scale, shape, angle, start_position, velocity}, block{color, scale, shape, angle, start_position}, goal{color, scale, angle, position}, background{color}. DMC cheetah 등: density, gravity, floor friction | 있음. PushT에는 물리 요인(질량·마찰)이 없음 |
| 래퍼 | 표 2 시각 래퍼 11개 | `wrapper/visual.py` 11개 클래스(이름 같음) | 있음 |
| 평가 | 에피소드 평가, 데이터셋 기반 평가(부록 E) | `World.evaluate(episodes, seed, options, video, …, dataset, episodes_idx, start_steps, goal_offset, eval_budget)` | 있음 |
| 평가 | 목표 도달 시간, 계획 단계 지연(부록 E) | 반환값은 `success_rate`, `episode_successes`, `seeds`뿐 | 없음(D8) |
| 평가 | 프로브(표현 품질) | `wm/probes.py`(42줄) | 코드에만 있음(논문 결과 없음) |
| CLI | `swm datasets`, `inspect`, `envs`, `fovs`, `checkpoints` (부록 G) | `cli.py`에 다섯 개 + `preview`, `convert`, `merge` | 있음 |
| 리더보드 | "maintain a public leaderboard"(부록 H) | 저장소에 없음 | 계획으로 적힘 |

## 3. 차이 D1–D14

**D1. 알고리즘 1의 예시 코드가 저장소 API와 다릅니다.** 태그 0.1.0에서는 아래 1–3, 5, 6의 다섯 곳, main에서는 4를 더한 여섯 곳이 다릅니다.
1. `swm.policy.MPCPolicy(planner)` → 클래스가 없고 `WorldModelPolicy(solver=…, config=PlanConfig(…))`입니다.
2. `swm.World(env_name=…, num_envs=8, max_episode_steps=1000)` → `image_shape`가 없으면 `ValueError('image_shape is required when add_pixels=True.')`(`world/world.py` `__init__` 첫 줄).
3. `world.collect(dataset_path=…)` → 인자 이름은 `path`입니다.
4. `swm.solver.CEMSolver(model, …)` → 0.1.0은 논문과 같습니다. main은 `swm.planning.solver`로 옮겨졌고 첫 인자 이름이 `cost`입니다.
5. `options={'variation': ['agent.size', …]}` → PushT의 키는 `agent.scale`입니다(`envs/pusht/env.py` 96행).
6. 부록 C의 `physics.floor.friction` → 바닥 마찰 키는 DMC 환경의 `floor.friction`입니다(`envs/dmcontrol/cheetah.py` 129행). `physics.` 접두는 고전 제어 환경(예: acrobot)의 다른 요인에 쓰입니다.
저장소 README의 Quick Start는 0.1.0 API(`from stable_worldmodel.solver import CEMSolver`, `CEMSolver(model=…)`)를 그대로 두어 main과 다르고, `image_shape` 없는 `World`를 씁니다.

**D2. GRASP solver가 저장소에 없습니다.** 논문은 §3.3, 표 3, 알고리즘 17(1796–1830행)에서 GRASP를 구현 solver로 적습니다. `planning/solver/__init__.py`의 8개 클래스와 0.1.0의 `solver/` 모두에 없습니다.

**D3. 기준선 수.** 부록 D는 "six implementations"(964행)인데 GCBC, GCIQL, GCIVL, DINO-WM, PLDM, LeWM, TD-MPC2 일곱을 설명합니다. 저장소 학습 스크립트는 HILP, Genie를 더해 아홉입니다.

**D4. 데이터 층.** 논문이 적은 형식은 모두 있습니다. LeRobot은 읽기 어댑터이고, `lerobot` 추가 의존은 Python 3.12 이상이라 CI의 3.10·3.11에서는 해당 테스트가 건너뛰어집니다(`tests/data/test_lerobot_adapter.py`에 skip 5곳). 논문에 없는 `lance_video`(Lance 테이블 안에 에피소드별 MP4 blob)와 `folder` 형식이 있습니다.

**D5. 로딩 벤치마크의 측정 방식.** `scripts/benchmark/compare_h5_lance.py`는 `DataLoader(ds, batch_size=64, num_workers=4, pin_memory=False, prefetch_factor=2)`로 셔플 없이 예열 5배치 뒤 100배치를 한 번 잽니다. 그래서 그림 3·8은 순차 읽기 처리량이고, 본문이 Lance의 장점으로 드는 임의 접근 성능은 따로 재지 않습니다. "caching"은 `keys_to_cache: [action, proprio]`로 영상 열을 캐시하지 않습니다. 스크립트가 지원하는 형식은 hdf5, lance, lance_video, video이고 LeRobot은 없습니다. 하드웨어·디스크 상태·반복 횟수는 논문과 스크립트에 없습니다(`03` V1).

**D6. 환경 수.** `swm/*` 등록은 42개입니다. 이 가운데 Fetch 12개는 4과제 × (희소·밀집·Dict 관측) 변형이고 Craftax 4개는 2게임 × (픽셀·기호)입니다. 그림 1의 "~150"은 ALE 게임(100개 이상)을 더한 값과 맞습니다. ALE·Craftax에는 시뮬레이터 FoV가 없고 시각 래퍼만 붙습니다(논문도 밝힘).

**D7. FoV 이름과 범위.** 표 4의 Anchor는 코드의 `goal`, Canvas는 `background`, Size는 `scale`입니다. PushT `variation_space`에는 질량·마찰 같은 물리 요인이 없어, 논문의 Push-T 실험(표 4, 그림 5·11)은 시각·기하 요인만 다룹니다. 물리 요인은 DMC 계열(밀도, 중력, 바닥 마찰)에 있습니다. 환경 파일별 `swm_space` 잎 개수(정적 근사)는 PushT 17, TwoRoom 18, OGB Cube 11, Scene 12, DMC 9–13입니다.

**D8. 평가 지표.** 부록 E "Reported metrics"는 성공률, 성공 에피소드의 목표 도달 시간, 계획 단계 지연을 적지만 `World.evaluate`의 반환값에는 성공률(백분율), 에피소드별 성공, 시드만 있습니다. CEM은 호출마다 `print(f'CEM solve time: …')`로 시간을 출력만 합니다.

**D9. 계획 설정은 부록 I와 같습니다.** `scripts/plan/config/pusht.yaml`과 `solver/cem.yaml`: `num_eval 50`, `goal_offset_steps 25`, `eval_budget 50`, `horizon 5`, `receding_horizon 5`, `action_block 5`, CEM `num_samples 300`, `n_steps 30`, `topk 30`, `var_scale 1.0`, `seed 42`, `device "cuda"`. 시작점은 `np.random.default_rng(cfg.seed)`로 `pusht_expert_train.h5`의 유효 시작점에서 50개를 비복원 추출합니다(`scripts/plan/eval_wm.py` 162행). CEM 구현(`planning/solver/cem.py`)은 알고리즘 10과 같습니다: 첫 후보를 현재 평균으로 고정하고, 엘리트 평균과 모집단 표준편차(`correction=0`)로 갱신합니다. 변수 이름은 `var`이지만 표준편차로 쓰입니다. CEM·MPPI·Predictive Sampling·GD 파일에는 행동 상자로 자르는 코드가 없고 iCEM만 `clamp`합니다(표 3은 모두 "continuous box"). 환경 쪽에서 자르는지는 확인하지 않았습니다.

**D10. 학습 설정과 "original publications".** 부록 I는 "Training hyperparameters for each baseline follow the original publications"(1918행)라고 씁니다. `scripts/train/config/lewm.yaml`은 SIGReg 가중치 0.09, `max_epochs 100`, 시드 3072이고, LeWM 논문 본문은 λ = 0.1, 10 에포크입니다. 같은 차이가 LeWM 공식 저장소에도 있습니다. `pldm.yaml`은 std 18, cov 12, temp 0.2, std_t 0.7, idm 0이고, DINO-WM(`prejepa.yaml`)은 10 에포크, 시드 42입니다.

**D11. 테스트와 CI.**
- `tests/`에 `def test_` 1,165개(50개 파일, 매개변수화 33곳). 영역별로 데이터 435개, 공간(`test_spaces.py`) 141개, solver·계획 156개, 세계 모델 74개, 환경 24개입니다.
- 수치 비교(`allclose`·`assert_close`·`array_equal` 등) 267곳, 형태 비교 245곳, 예외 검사 171곳.
- solver 테스트(`tests/planning/solver/test_continuous.py`)는 `action_candidates.pow(2).sum()` 이차 비용으로 초기화·설정·출력 형태·유한 분산을 봅니다. 최적값 수렴을 확인하는 테스트는 Categorical CEM(`test_categorical_cem_converges_to_optimal_category`)과 Lagrangian(`test_cost_decreases_over_steps`)에 있습니다.
- 세계 모델 테스트는 프로토콜 충족, 롤아웃 창 계산, 그리고 새 비용 조합이 저장소 안의 이전 `get_cost`와 비트 단위로 같은지(`test_composition_matches_legacy_get_cost_bitwise`)를 봅니다. 원 DINO-WM·PLDM 코드의 출력과 비교하거나 학습된 모델의 성공률을 확인하는 테스트는 없습니다.
- CI(`.github/workflows/tests.yaml`): push·PR마다 pre-commit, Python 3.10·3.11·3.12에서 `uv sync --all-extras` 뒤 `pytest`, `uv build`. 커버리지는 `stable_worldmodel/envs/*`를 뺍니다(`pyproject.toml`).
- 따라서 "well-tested"는 인터페이스·데이터 입출력 수준에서 근거가 많고, "validated end-to-end"의 근거는 논문 표 1뿐입니다.

**D12. 재현성 자료.** main과 0.1.0에 잠금 파일이 없고(0.0.5에는 `uv.lock`이 있었음), 의존성은 `mujoco<3.12`, `lerobot>=0.5.0` 등 몇 개를 빼고 판을 고정하지 않습니다. `docs/baselines.md`의 체크포인트 열은 모두 "NA"이고, 표 1·4·5의 결과 파일이나 로그는 저장소에 없습니다(계획 스크립트는 `pusht_results.txt`를 로컬에 씁니다). 시드는 설정에 고정돼 있습니다(평가 42, LeWM·PLDM 학습 3072).

**D13. 저장소 문서의 기준선 값.** `docs/baselines.md`(0.1.0과 main 같음)는 LeWM Push-T 96·Cube 74, PLDM Cube 65, DINO-WM Push-T 74를 적어 표 1(94, 72, 62, 92)과 다릅니다. 나머지(TD-MPC2 12·4, GCBC 75·84, PLDM Push-T 78, DINO-WM Cube 86)는 같습니다(`03` V2).

**D14. TD-MPC2 온라인 검증 환경.** `scripts/expert/tdmpc2_online.py`·`sac_online.py`는 `swm/<Domain>DMControl-v0`를 씁니다. 이 래퍼는 action repeat 2에서 보상을 더하고(`envs/dmcontrol/dmcontrol.py` 109–127행), Cheetah는 `_DEFAULT_TIME_LIMIT = 25`초에 dm_control cheetah 모델을 써서 에피소드가 2,500 물리 단계입니다. 표준 DMC cheetah-run(10초, 1,000 단계)과 달라 표 5의 2,397은 원 TD-MPC2 논문 점수와 직접 비교할 수 없습니다. 다른 도메인의 시간 제한(hopper 20초·0.02, walker·humanoid 25초·0.025, quadruped·finger 20초·0.02)은 1,000 단계입니다.

## 4. 구현할 수 있는지

**판정: 플랫폼의 정적 대조와 수치 재계산은 끝났습니다. 공식 코드 실행은 설치 승인이 필요하고, 논문 실험(표 1·4·5)의 재현은 이 맥에서 할 수 없습니다.**

- **이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 된 것:** 코드·설정·테스트 정적 대조(D1–D14), 표·그림 재계산(`03` V1–V6), CPU toy(`03` T1). numpy·scipy만 썼고 합계 약 3초입니다.
- **설치 승인이 있으면 CPU로 될 것으로 보이는 것(측정 전):** `uv sync` 뒤 `pytest`로 1,165개 테스트 실행(MuJoCo·OpenGL 의존, macOS는 논문이 "should also work"라고만 씀), 작은 합성 데이터로 Lance·HDF5·MP4 로딩 벤치마크를 셔플 유무와 반복 측정으로 다시 재기, PushT 무작위 정책 데이터 수집과 FoV 적용 확인. 노력은 각 반나절 안팎(추정).
- **조건부(큰 다운로드):** 벤치마크 Push-T 데이터(HF `galilai-group/lewm-pusht`, 약 13 GB)로 그림 3 재측정.
- **불가:** 기준선 학습과 표 1·4 재현(L40S급 CUDA GPU, 계획 설정의 `device: "cuda"`, 기준선 체크포인트가 저장소에 없음), 표 5 온라인 학습(1M 단계 × 9과제 × 시드 5).
- **노력 추정은 모두 측정 전입니다.**
