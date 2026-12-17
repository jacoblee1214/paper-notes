# 04. 공식 코드와 논문의 대조

대상: https://github.com/NTUMARS/Contact-Harness, 커밋 `5827438a166667f5eb24761e2d37827b59cc64f7`(2026-11-22, 커밋 1개). 얕은 clone을 정적으로만 읽었습니다. 코드를 실행, import, 설치하지 않았습니다. 가중치, 시연 데이터, 모델 API는 쓰지 않았습니다. 라이선스 MIT(저장소), CC BY 4.0(시연 데이터).

## 1. 저장소 구성

| 경로 | 내용 | 규모 |
|---|---|---|
| `harness/franka/` | 실 Franka용 motion server(1600줄), observation server(1075줄), robot server(1046줄), 프롬프트 3종(케이블 삽입, 껍질, 피벗), 오프라인 단위 테스트 6개 파일 | 실로봇 하니스 |
| `contact4/` | MuJoCo 시뮬(`sim_robot_server.py`, `sim_task_server.py`, 과제 4개 파일), 시뮬용 하니스 복사본 `stack/`, 에피소드 제어(`episode_ctl.py`), Codex 실행 스크립트, 프롬프트 6종, 에이전트 격리 가드 | 벤치마크 |
| `harness/rokae/` | 닦기·쓰기 프롬프트와 시스템 프롬프트만 | 코드 없음 |
| `third_party/franka_controllers/` | Franka Cartesian 임피던스 컨트롤러(C++, MIT) | |

논문의 두 인터페이스(관측, 명령)는 코드에서 각각 `get_observation.py`(관측 서버 클라이언트)와 `terminal_command.py`(motion 서버 클라이언트)라는 **셸 명령**으로 구현되어 있고, 에이전트는 이 명령을 터미널에서 실행합니다.

## 2. 논문과 코드의 차이 (D)

일치하는 항목은 §3에 따로 모았습니다. 여기는 논문 본문이나 부록과 다르거나, 논문이 말하지 않은 설정입니다.

| 번호 | 항목 | 논문 | 코드 | 비고 |
|---|---|---|---|---|
| D1 | 에이전트 런타임 | "VLM 에이전트가 관측을 요청하고 명령을 낸다"(§3.1). 런타임 설명 없음 | 에이전트는 **터미널 코딩 에이전트**입니다. GPT-6 Astra는 Codex CLI 0.162.1(`codex exec`, 도구는 셸·이미지 보기·계획 갱신), Claude Fable은 Claude Code(Bash, Read, Glob, Grep). 가드 스크립트가 `stack/` 밖 접근을 막고 `-m gpt-6-astra`, 추론 노력 high가 기본값(`contact4/run_codex_episode.sh`, `contact4/README.md`) | 논문 본문에 Codex나 Claude Code 언급이 없음. 결과는 이 런타임의 자체 도구 사용, 컨텍스트 관리, 캐시(입력의 96% 캐시, 표 S8)에 의존할 수 있음 |
| D2 | 공개 범위 | 15종 커넥터 실험은 Rokae(촉각 포함) | Rokae는 **프롬프트 3개만** 공개. 촉각 처리 코드는 시뮬용 합성 모델(`run_observation_server.py`)과 `stack/observation_support/tactile.py`에 있고, Franka 하니스에는 촉각이 없음. Franka의 껍질·피벗·삽입 프롬프트와 하니스는 있음 | 표 1의 핵심 15종 결과를 이 저장소로 재현할 수 없음. 시뮬은 가능(장비 조건은 §4) |
| D3 | Insert 눌러 끼움의 구현 | "삽입 깊이 3 mm를 넘으면 지속 축 힘 15 N 이상일 때만 전진"(§4.3, E.1.2) | `peg_tasks.py`: 3 mm 안으로 들어가고 기울기 5° 미만이면 **클롱 마찰 15 N의 슬라이드**에 올라타 바닥까지 진행. 첫 2 mm 동안 소켓 껍질이 플러그를 동축·중심으로 맞추고(수동), 구멍 바닥에 0.9 mm 두께의 순응 패드가 있고, 1 mm까지 빼면 풀림 | 논문 서술은 힘 문턱 하나이고 코드는 정렬 보조와 바닥 패드를 더 가짐. 성공 조건(수평 2.5 mm, 바닥 1 mm)과 틈새 0.06 mm, 중력 켬은 일치 |
| D4 | Franka 임피던스 기본값 | 표 S2에 Franka 강성 없음. "게인은 공개 코드에 있다"(B.2) | `start_robot_server.sh`는 K 2000 N/m, 오차 클립 0.03 m(스프링 상한 60 N). `franka_robot_server.py`의 기본값은 K 1500, 클립 0.01 m(상한 15 N). `robot_control/README.md`의 예시는 1500, 0.01, 충돌 한계 20 N | 어느 값으로 시행했는지 논문에 없음. 클립 0.01 m에서는 스프링 힘 상한이 K × 클립(15–20 N)이라 프롬프트의 소프트 한계 25 N(큰 플러그)에 도달하지 못함(스크립트 기본값 0.03 m는 도달) |
| D5 | 절단 알고리즘 | 알고리즘 1: 힘 f를 읽어 축별 \|f_i\| > Fs 이고 f_i δp_i < 0이면 δp_i = 0, ‖f‖ ≥ Fh이면 배치 중단 | `constrain_translation`이 같은 규칙(`harness/franka/motion_server.py:109`, `contact4/stack/motion_server.py:124`). 소프트 절단은 영점(베이스) 보정을 뺀 힘에 적용하고, 하드 한계는 원시 힘과 보정 후 힘 중 큰 쪽으로 판정 | 일치. 보정 차감은 논문에 서술 없음 |
| D6 | 절제 구현 | 표 5: 4가지(full, 힘 관측 제거, skill 제거, compliance와 소프트 한계 제거). "힘 관측 제거: 렌치만 에이전트에게서 숨김", "compliance 제거: 강성 위치 제어, 힘 한계 없음" | `episode_ctl.py` 절제: `no_force`, `no_tactile`, `no_side_camera`, `no_soft_limit`, `no_force_tactile`, `soft_limit_stop`, `no_force_limit`, `no_compliance_limit`. 힘 제거(`no_force`)는 `force`와 `state` 관측만 숨기고 촉각은 남김. `no_compliance_limit`은 임피던스 강성 **3000 N/m, 300 Nm/rad**(코드 주석: "위치 제어에 가깝다")로 바꾸고 하드 힘 중단도 끔. `no_force_limit`, `no_compliance_limit`은 작업 프롬프트 끝에 "이 구성에서는 …"라는 안내 문장이 붙음. **skill 제거**에 해당하는 절제는 코드 목록에 없음 | 논문 표 5에 없는 절제가 코드에 있고(결과는 논문에 없음), 표 5의 "위치 제어"는 코드에서는 강성 3000 N/m 임피던스. 힘 제거 조건에서 촉각 토크가 남는지는 논문이 말하지 않음 |
| D7 | 시뮬 로봇 서버 | "Rokae 운동학 모델을 Panda로 바꾼 것이 유일한 변경"(E.1.1) | `sim_robot_server.py`는 Rokae 유형 로봇 서버 인터페이스(`AR5-5_07L-W4C4A2`, 홈 관절각, 툴 끝 자세)를 흉내 내고 Panda 물리 위에서 토크 수준 임피던스(K 400, 50)를 돌림. 힘 렌치에 10 ms 저역통과, 카메라 기본 5 fps | 논문에 없는 세부. 모터 주기 20 Hz, 속도 0.035 m/s, 임피던스 400 N/m는 논문과 일치 |
| D8 | 하니스 복사본 | "실로봇과 같은 프로그램을 쓴다"(E.1.1) | `contact4/stack/motion_server.py`(1157줄)는 `harness/franka/motion_server.py`(1600줄)와 다른 파일. 시뮬 쪽은 Rokae 기본값(20 Hz, 0.035 m/s, 관절 속도 한계 0.35)이고 Franka 쪽은 50 Hz, 0.05 m/s(컨트롤러 증분 한계로 0.025 m/s) | 같은 알고리즘의 두 버전. 파일 단위로 동일하지 않음 |
| D9 | Wipe 초기 자세 | "기본 자세가 손을 약 7° 기울인다"(E.1.2) | `sim_task_server.py` `level_tool`의 주석은 **8.3°**. 같은 주석이 "robosuite 닦기 규칙은 패드가 평평하게 눌릴 때만 먼지를 센다"고 적음 | 논문은 같은 규칙을 "관대해서 패드가 눌리지 않아도 된다"고 서술. 코드 주석만으로 어느 쪽인지 정할 수 없음 |
| D10 | Write의 잉크 | 잉크는 법선력 0.5 N 이상에서 3.6 mm 원으로 남음, 20 N 초과는 펜 손상 기록(E.1.2) | `write_tasks.py`: F_INK = 0.5, F_CRUSH = 20 일치. 잉크 점 풀이 **4000개**로 상한이 있어 넘으면 더 찍히지 않음. 시뮬레이터의 획 일치 검사(재현율·정밀도 0.8, 5 mm)는 지표로만 보고하고 라벨은 사람이 영상으로 판정(`README`) | 논문과 일치. 점 4000개 상한은 논문에 없음 |
| D11 | 시작 프롬프트 | "Without using any skill in the system, please read the instruction in the system prompt and task prompt under [directory], then start the task. [힌트]"(부록 C) | 시뮬: "Do not read any previous conversations or any skills stored in the system; read only the prompts under this project path. Read only the instructions in agent_prompt and task_prompt_X in docs, pay attention to the important notes, and …"(과제 한 문장 포함). Franka README 예시는 또 다른 문장 | 문구 차이. 시뮬 시작 문장은 과제 목표와 "중요 노트에 주의하라"를 포함 |
| D12 | 프롬프트 길이와 내용 | 그림 S2, S14–S18은 "실험에서 쓴 프롬프트를 요약한 것"이며 시뮬 프롬프트는 "실로봇 고유 제약을 제거해 단순화"(E.1.2) | Franka 삽입 프롬프트(81줄)와 시뮬 삽입 프롬프트(83줄)에 구체 규칙이 많음. 예: 정렬 단계 보정 명령은 최대 7회, 병진 5 mm 또는 회전 3°를 1 s에, 놓을 때 3 cm 물러난 뒤 열기, "진입 게이트 PASS/FAIL/UNCERTAIN", 최종 7 cm 개루프 밀기. 시뮬 프롬프트도 같은 규칙을 유지하고 카메라 설명만 바꿈 | 요약본(그림 S2)만으로는 규칙의 구체성을 알 수 없음. 시뮬 프롬프트가 "단순화"되었다는 서술과 코드의 길이 차이는 크지 않아 보임 |
| D13 | 저장소에 없는 것 | 기준선(CaP-X, GenCHiP, Show-Harness 적응), VLA 학습(π0.5, ForceVLA, CompliantVLA), 실패 분석, 토큰 집계, fast 모드 설정(표 1 아래 블록, 표 2, 3) | 코드와 문서에 없음. Codex 실행에 fast 모드 옵션이 없고 기본(비 fast)만 있음 | 표 4의 기준선 값은 이 저장소로 재현 불가. Contact Harness 행만 재현 경로가 있음 |
| D14 | 시연 데이터 크기 | 300 에피소드, 93,195 프레임, 약 2.6 시간(E.4.1) | `contact4/README.md`는 8.6 GB(접촉 4과제 5.6 GB), HF 메타데이터는 9.2 GB(358개 파일). 프레임 수는 README와 `demos/README.md`가 논문과 같은 값 | 일치(저장 크기 차이는 메타데이터 포함 여부로 보임) |

## 3. 일치한 항목

| 항목 | 논문 | 코드 |
|---|---|---|
| 소프트 한계 기본 / 하드 한계 | 10 N / 50 N (표 S2) | `soft_force_n = 10`, `hard_force_n = 50`, 하드 한계는 50 N 초과 불가(`validate`) |
| 명령 한계 | 0.15 m, 90°, 0.08 rad/s, 지속 0.05(0.02)–120 s, 배치 최대 16 | `max_translation = 0.15`, `max_rotation = π/2`, `angular_speed = 0.08`, `queue_size = 16`, 프롬프트의 1–120 s |
| 선속도 | Rokae 0.035, Franka 0.025 m/s | 시뮬 `linear_speed = 0.035`. Franka 로봇 서버 증분 한계 0.0005 m/tick × 50 Hz = 0.025 m/s |
| 단계 주기 | Rokae 20 Hz(50 ms), Franka 50 Hz(20 ms) | 시뮬 20 Hz, Franka `hz`는 50 고정 |
| 회전 증분은 절단하지 않음 | 알고리즘 1 | `advance(reference, safe_dp, dr)`: 병진만 절단 |
| 관측 지연 한계 | 0.5 s를 넘는 표본은 오류 | 프롬프트와 `observation.yaml` 설명이 같은 값(0.5 s) |
| 촉각 합성 | σ 2.5 mm, 눌림 0.08 mm/N, 전단 0.04 mm/N, 잡음 0.02 N, 패드 24×18 mm | `run_observation_server.py`가 같은 값 |
| 시뮬 임피던스 | 병진 400 N/m, 회전 50 Nm/rad, 감쇠비 0.9 | `CART_IMPEDANCE = [400, 400, 400, 50, 50, 50]`, `D = 2·0.9·sqrt(K·m)` |
| Place 배치 범위 | 접시 10×8 cm, 그릇 10×6 cm, 18–32 cm 간격 | `place_tasks.py` 범위에서 같은 크기·간격 |
| Pivot 성공 | 기울기 80° 이상, 최저 모서리 4 mm 미만, 벽과 3 cm 이내, 2 s 정지. 엄격 기준은 14 N | `STAND_DEG = 80`, `NEAR_WALL = 0.03`, `STILL_S = 2.0`, `F_STRICT` |
| Place 성공 | 그릇 중심이 접시 중심 6 cm 이내, 접촉, 놓음 | `PLATE_RADIUS_OK = 0.06` |
| Insert 성공 | 수평 오프셋 2.5 mm 미만, 바닥 1 mm 이내 | `peg_tasks.py` docstring과 상수 |
| 에피소드 시간 | 20분(Place, Stack, Insert), 30분(나머지) | `README`와 `episode_ctl.py`의 한계 |
| 라이선스와 3자 자산 | 논문에서 언급 | MIT, NVIDIA BSD-3(구멍·막대 메시), LIBERO MIT |

## 4. 구현 가능성 판정 ("구현할 수 있는지")

이 맥: Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음. 저장소 루트 가상환경에는 torch 2.15와 mujoco 4.0이 있습니다.

**전체 재현은 이 맥에서 불가능합니다. 핵심 실행기(알고리즘 1)와 접촉 토이는 구현했고, 시뮬 벤치마크는 조건부, 실로봇은 불가입니다.**

| 수준 | 판정 | 근거 |
|---|---|---|
| 실로봇 15종 커넥터(표 1, 2, 3) | 불가 | Rokae 하니스와 촉각 코드가 공개되지 않았고, Rokae와 DM-Tac, 카메라가 필요. Franka 하니스는 RT 커널, ROS Noetic, franka_ros, 실 로봇이 필요(`RECOMMENDED_PROMPT.md`) |
| Contact-4 시뮬에서 Contact Harness 실행(표 4의 한 행) | 조건부, 지금은 하지 않음 | 요구: Linux + NVIDIA GPU(EGL, 저자는 RTX 5090), Python 3.10, MuJoCo 2.3.2 + robosuite 1.4.0, 터미널 코딩 에이전트와 GPT-6 Astra 같은 모델 호출. 시행당 약 1.5 M 토큰(표 S8)이라 60회에 약 90 M 토큰(추정). 이 맥에서는 EGL 스크립트가 Linux 전용(`ss`, `glvnd`)이라 이식이 필요하고 mujoco 버전 차이로 동작이 달라질 수 있음(측정 전). 설치, 코드 실행, API 호출 승인이 필요 |
| 에이전트 없이 시뮬 하니스만 점검 | 조건부 | 서비스 세 개와 스크립트 명령으로 절단 동작, 관측 서버, 성공 판정을 확인하는 수준. 설치와 코드 실행 승인 필요, 이식 1–2주(추정, 측정 전) |
| 논문 기준선 재현(CaP-X, GenCHiP, Show-Harness, VLA 학습) | 불가 | 저장소에 코드 없음, VLA 학습은 GPU와 시연 데이터 9.2 GB |
| 알고리즘 1(소프트/하드 한계 실행기)의 재구현 | 가능, 완료(1축) | `analysis/toy_soft_limit.py` (1초 안팎). 3축 MuJoCo에서 로봇 암까지 넣는 판은 1–2주(추정) |
| 에이전트 루프를 로컬 소형 모델로 대체해 보기 | 조건부 | MPS에서 돌릴 수 있는 소형 VLM의 접촉 판단은 논문 결과와 다를 가능성이 큼. 모델 다운로드 승인 필요 |

노력 추정(측정 전): 알고리즘 1을 3축으로 확장한 MuJoCo 접촉 점검 1–2주, Contact-4의 맥 이식과 스크립트 에이전트 점검 1–2주, 실제 LLM 에이전트 평가는 모델 접근과 비용이 있어야 시작할 수 있습니다.
