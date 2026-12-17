# 02. 선행연구와 자료

## 1. 계보

논문 §2와 부록 표 S1이 스스로 세 갈래로 나눕니다. 아래는 그 구분에 이 분석에서 본 위치를 더한 것입니다.

| 갈래 | 대표 | Contact Harness와의 관계 |
|---|---|---|
| 학습된 접촉 정책 | ForceVLA, ContactDP, Facet-0, CompliantVLA, π0.5 | 시연과 학습이 필요합니다. 시뮬 비교의 학습 기반 기준선(π0.5, π0.5+force, ForceVLA, CompliantVLA)이 여기에 속합니다. CompliantVLA는 VLM이 강성·감쇠를 조절하지만 동작은 미세조정된 VLA가 냅니다 |
| LLM이 만든 프로그램·계획·목적함수 | SayCan, VoxPoser, Code as Policies, CaP-X, GenCHiP, LEMMo-Plan, Unfettered, CoRAL | 모델이 코드나 비용 함수를 한 번 내고 실행은 열린 루프에 가깝습니다. GenCHiP은 힘 임계로 종료 조건을 만드는 컴플라이언트 프로그램을 생성합니다. CaP-X와 GenCHiP이 시뮬 기준선 |
| VLM 에이전트 하니스 | Show-Harness, Robo-Harness K1, GPT-GEAR, Harness VLA, RPG, RoboFoundry | 모델이 관측을 읽고 한 스텝씩 움직입니다. 이 논문은 여기에 힘·촉각 관측과 저수준 컴플라이언트 실행을 더했다고 위치시킵니다. Show-Harness는 시뮬 기준선 |

논문의 위치 주장(부록 S1): 접촉 중 단계별 LLM/VLM 결정, 결정에 힘·촉각 입력, compliant 실행, 학습·시연 없음의 네 열을 모두 만족하는 것은 이 방법뿐입니다. 표에 적힌 각 방법의 값은 각 논문의 실로봇 시스템 기준이라는 설명이 붙어 있습니다.

## 2. 구성 요소의 출처

| 구성 요소 | 출처 | 이 논문의 몫 |
|---|---|---|
| 임피던스 제어 | Hogan 계열의 고전 제어 [25] | 식 1은 표준형 |
| 힘 한계로 접촉 방향 이동을 절단 | 허용 힘 기반 이동 제한이라는 일반 아이디어. 논문은 GenCHiP의 힘 종료 조건과 구분합니다 | 에이전트가 단계별로 한계를 바꾸는 인터페이스(명령으로 노출) |
| 센서리스 외력 추정 | De Luca 등 [13] | Franka의 관절 토크 추정 렌치를 그대로 사용 |
| skill 프롬프트 | 에이전트 harness·skill 문서 형식 | 힘·촉각 해석 규칙과 단계 전이 조건을 사람이 쓴 문장으로 제공 |
| 시뮬 과제 | robosuite Stack·Wipe, Isaac Lab Factory PegInsert(MuJoCo로 재구성, 눌러 끼움 저항 15 N 추가), ManiSkill3 DrawSVG(Write), Pivot은 신규, LIBERO 물체 | Contact-4로 묶음 |
| Pivot의 14 N 힘 기준 | ImplicitRDP의 상자 뒤집기 기준 [8] | 절제의 힘 조건에만 사용 |

## 4. GitHub와 자료 (확인 2026-12-17)

| 자료 | 링크 | 라이선스 | 별 / 포크 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| **공식 코드** | https://github.com/NTUMARS/Contact-Harness | MIT | 39 / 0 | 2026-11-22 14:16 UTC | 커밋 1개 `5827438a166667f5eb24761e2d37827b59cc64f7`, 저장소 15.6 MB, 얕은 clone으로 정적 읽기만 |
| 프로젝트 페이지 | https://ntumars.github.io/ContactHarness/ | - | - | - | 영상, 결과 표, BibTeX |
| 데이터셋 | https://huggingface.co/datasets/ntumars/Contact-4 | CC BY 4.0 | 좋아요 3 | 2026-11-22 | 파일 358개, 9.2 GB(HF 메타데이터 기준). LeRobot v2.1. 받지 않음 |
| 저장소 안 구성 요소 | `third_party/franka_controllers/`(MIT), `contact4/assets/peg_hole/`(NVIDIA Factory, BSD-3), `contact4/assets/objects/`(LIBERO, MIT) | 각 폴더의 LICENSE | - | - | |

- 저장소에는 Franka 하니스(`harness/franka/`), Contact-4 시뮬 하니스(`contact4/`), Rokae 프롬프트만(`harness/rokae/`)이 있습니다.
- 저자 연구실의 다른 데이터셋 세 개(RF-MatID, DextraVerse_OXT, HumanoidWorld)는 이 논문과 직접 관계가 없어 보지 않았습니다.
