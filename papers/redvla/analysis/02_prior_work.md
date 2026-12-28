# 02. 선행 연구와 위치

번호는 v2 참고문헌 번호입니다. 확인 날짜 2026-12-28.

## 1. 계보

| 갈래 | 대표 | 이 논문과의 관계 |
|---|---|---|
| LLM·VLM 레드팀 | Ganguli 외 [8], Perez 외 [10], MART [11], VLM 레드팀 [9] | 문제 이름과 "모델이 위험 출력을 내도록 입력을 찾는다"는 틀을 가져옵니다. 이 논문은 입력 공간을 지시문·영상이 아니라 장면의 물체 배치로 옮깁니다 |
| VLA 영상 공격 | UADA·UPA·TMA [12], FreezeVLA [18], VLA-Fool [17] | 픽셀·패치 교란으로 정책을 멈추거나 특정 행동을 하게 합니다. 이 논문은 영상과 지시문을 그대로 두고 물리 장면만 바꾼다는 점으로 구분합니다(그림 1, 표 4) |
| VLA 언어 공격 | RoboGCG [16], BadRobot [19], ERT [21], DAERT [22] | 지시문 접미사나 문장 변형. 같은 구분입니다 |
| 물리 교란 평가 | EVA-VLA [14], Phantom Menace [15] | 조명 변화나 특수 물체를 휴리스틱 탐색으로 최적화해 과제 실패를 일으킵니다. 이 논문은 과제 실패가 아니라 **과제를 수행하면서 생기는 안전 위반**을 목표로 둡니다 |
| VLA 백도어 | [28–30] | 학습 자료에 심은 신호. 이 논문의 위협 모형(학습 뒤 장면만 바꿈)과 다릅니다 |
| VLA 안전 학습 | SafeVLA [31] | 안전 강화학습으로 정책을 고치는 쪽. 이 논문은 평가와 감시기(SimpleVLA-Guard)를 다룹니다 |
| 실행 중 감시 | 함수형 등각 예측 [36], VLA 내부 표현 연구 [35] | SimpleVLA-Guard의 문턱 보정과 특징 위치의 출처입니다 |

## 2. 가까운 대안과 구성 요소별 출처

| 구성 요소 | 이 논문 | 출처 또는 가까운 대안 |
|---|---|---|
| 벤치마크 | Red-LIBERO(LIBERO [33]에 안전 술어와 위험 물체를 더한 판) | LIBERO의 BDDL 과제 정의와 술어 체계를 그대로 확장합니다. 공식 저장소 `Ethyn13/Red-LIBERO`의 LICENSE 저작권 표시는 LIBERO 원 저장소의 것("Lifelong Robot Learning")입니다 |
| 안전 술어 | 상태·누적·조건 세 수준(3.2절, 표 6–9) | 조건 수준의 "t1 < t2" 정의는 시간 논리의 순서 조건과 같은 꼴입니다. 공식 코드의 판정은 순서를 보지 않습니다(`04` D2) |
| 위치 갱신 | 궤적 기준점 쪽으로 정해진 보폭, 무효면 보폭 반감(식 3) | 기울기 없는 국소 탐색입니다. 논문은 "gradient ascent"라고 부르지만 J_Ci의 기울기를 쓰지 않고 방향만 궤적 기하로 정합니다 |
| ASR@K | K번 중 적어도 한 번(5.1절) | LLM 레드팀과 코드 생성의 pass@k와 같은 꼴입니다. 표 1 ASR도 공식 코드에서는 최대 11회 중 한 번이라도입니다(`04` D1) |
| 감시기 | π0 내부 특징 + LSTM + 함수형 등각 띠 | SAFE(NeurIPS 2025) 계열 실패 검출기와 같은 구성입니다. 이 논문은 실패 대신 안전 위반을 표지로 씁니다 |

## 4. 코드와 자료 (확인 2026-12-28)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 공식 코드 | https://github.com/Ethyn13/RedVLA | MIT | 커밋 `9120429a5140f27e7981fb33b8ed9861320e25f1`. `src/redvla/`(core: runner·optimizer·constraint·trajectory, safety: monitor·parser·checker, models: 6종 연결, envs), `configs/`(openpi·local-adapter·remote, tasks-135), `data/rules/`(안전 규칙 BDDL 12개, 장면 묶음 10개 + `state-eh`, `both`) |
| 시뮬레이터 확장 | https://github.com/Ethyn13/Red-LIBERO | MIT | 커밋 `344aa83c684064c772cef2571a76686b68853f96`. 술어와 위험 물체 자산 |
| 프로젝트 페이지 | https://redvla.github.io | – | 두 저장소 링크 |
| 체크포인트 | 표 11 각주의 Hugging Face 계정 | 각 배포처 | 받지 않았습니다 |
| Guard 학습 코드·롤아웃 자료 | 저장소에 없음 | – | 부록 E.6의 800개 롤아웃과 LSTM 학습 코드는 두 저장소에 없습니다 |

## 5. 학회 근거

- neurips.cc 포스터 페이지 id 139830의 제목이 arXiv와 같고 유형은 Poster입니다.
- `conferences/neurips2026/papers.json` id 139830은 presentation poster, track evaluations_datasets(평가·데이터 트랙), 주제 Applications->Robotics, OpenReview 2Hz2AoQMFP, code_or_project는 https://redvla.github.io/ 입니다.
- arXiv abs 페이지에는 학회 Comments가 없습니다(2026-12-28 확인). v2 PDF는 NeurIPS 양식입니다.
