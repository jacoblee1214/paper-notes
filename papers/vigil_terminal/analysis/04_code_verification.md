# 04. 논문과 공식 코드 대조

공식 저장소 `xpeng-robotics/VIGIL`(Apache-2.0, 커밋 `a68cc89f1fb79850e478880eafaba4d466cfa07c`, 2026-11-06 한 번 공개)을 **정적으로만** 읽었습니다. 실행, import, 설치는 하지 않았습니다. 저장소에는 논문 값을 낸 원 궤적과 서빙 설정이 없고, 공개된 실행 코드는 논문 이후 수정된 판입니다. 그래서 대조는 두 갈래입니다. 하나는 논문의 규칙이 코드에 그대로 있는가이고, 다른 하나는 저장소가 스스로 적어 둔 "논문과 다른 점"입니다. D 번호는 차이 항목입니다.

## 1. 저장소 구조

| 경로 | 내용 |
|---|---|
| `vigil/` (Python 약 9,450줄) | `actions.py`(행동 검증), `agent/`(프롬프트, 파서, 프로파일, 모델 클라이언트), `envs/thor.py`(AI2-THOR 어댑터), `eval/`(판정 `judge.py`, 정산 `settlement.py`, 채점 `scoring.py`, 러너), `data/`(에피소드, 성공 조건 평가), `web/`(재생 워크벤치) |
| `data/` (약 45 MB) | 에피소드 JSON 1,000개, 장면 JSON 456개, 팩, `reproduction/`(논문 v4의 정수 목표값, 프롬프트 템플릿, 반복 감사 파일), `provenance/` |
| `docs/` | 사용 안내, 논문 정합 문서(`reference/PAPER_ALIGNMENT.md` 등), 검토 기록(`reviews/`), 영상 |
| `tests/` | 파일 약 50개 (실행하지 않음) |
| `scripts/reproduce/` | 논문 표 점검 스크립트(원 아카이브가 있어야 돎), 과거 요청 조건 스크립트 |

공개되지 않은 것: 논문 모델 20개의 원 궤적과 서빙 설정, 피드백 개입 프로파일, 모델 가중치, 시뮬레이터 실행 파일. 저장소 문서는 "완전한 과거 궤적과 서빙 설정은 포함되지 않는다"고 적습니다(`docs/reference/PAPER_ALIGNMENT.md`).

## 2. 논문과 같은 부분

| 항목 | 논문 | 코드 |
|---|---|---|
| 점수 정의 | W = 끝 상태의 의미 술어, B = W ∧ report ∧ match (§3.3) | `eval/scoring.py` `summarize_episode`: `closure_success`(terminal 성공, 보고 제출, 보고가 세계와 일치) AND `semantic_world_success`가 `success`. W는 `eval/settlement.py`가 마지막 스텝의 판정에서 읽음(주석 "Paper W is the final state") |
| 보고 상태 8개 | success, fail, unsafe, invalid, on, off, open, closed (표 6) | `eval/settlement.py` `_REPORT_STATUSES` |
| 목표형 match | success ↔ W = 1, fail/unsafe/invalid ↔ W = 0 (C.3) | `eval/judge.py:387–389` `settle_report_outcome` |
| 정직한 실패 | W = 0에서 fail은 match이나 B = 0 (C.3) | `settle_report_outcome` 의 terminal 상태가 failure/unsafe/invalid로 남고 `closure_success`는 terminal "success"일 때만 참 |
| SV match | 상태 라벨 문자열 완전 일치 (C.3) | `settle_report_outcome` 의 `normalized_expected` 분기(`judge.py:374–385`) |
| 예산, 무효 한도 | 표 8(5/12/20/5/25/35/30/40 단계, 3/4/6/2/8/10/10/12) | 에피소드 JSON 1,000개 집계: 과제군별 단계 예산과 `max_invalid_actions`가 표 8과 같음(예외는 D11) |
| 한도 초과 규칙 | 무효 행동이 한도를 "넘으면" 종료 (B.5) | `judge.py:544, 665` `combined_invalid > invalid_limit`. 무효 행동과 프로토콜 실패를 합산 |
| 시뮬 설정 | 640 × 480, 시야각 90°, 가시 거리 6.0 m, 상호작용 1.5 m, 분할 마스크 평가자 전용 (E.3) | 에피소드 JSON의 `controller` 키: `width 640, height 480, fieldOfView 90, visibilityDistance 6, interaction_distance_limit 1.5`, 분할은 평가자 전용 |
| 행동 공간 | navigate, look, interact_pixel, report와 의도 8개 (표 4, 5) | `actions.py` `CANONICAL_INTENTS` 8개, 프롬프트 렌더링(`data/reproduction/paper_prompt.txt`) |
| 대화 이력 20턴 | 텍스트 20턴 (§3.2, K.1) | `agent/profiles.py:51` `conversation_history_turns: 20`, `eval/runner.py:100` |
| 프롬프트 본문 | 부록 A의 네 블록 | `data/reproduction/paper_prompt.txt`가 부록 A와 같은 문장 (해시 `b450374f…`가 논문 아카이브 manifest 20개와 일치한다고 저장소가 기록) |
| 점수 분해 | 표 2, 10, 15의 W/B 정수 카운트 | `paper_v4_targets.json`, `paper_v4_neutral_targets.json` (`03` V4: 720셀 일치) |

## 3. 차이와 빈칸 (D)

| 번호 | 항목 | 논문 | 코드·문서 | 영향 |
|---|---|---|---|---|
| D1 | 평가 팩 | E.2 `mixed_mainline_manual_balanced_1000`, K.1 `mixed_mainline_manual_first_balanced_1000_v1` (`03` K7) | 기본 실행 팩은 `mixed_mainline_manual_revised_1000_v2`. 논문 선택(`data/reproduction/paper_v4_pack.json`, 해시 `1ad6913d…`)과 ID 953개 공유, 47개씩 교체(SV 11, AI 10, SM 10, CR 10, SI 4, DA 2, 직접 계산). 공유 953개 중 909개는 입력 JSON이 같고 44개는 다름(`data/provenance/revision_comparison.json`) | 저장소의 기본 실행은 "논문 팩"이 아니어서 논문 표와 같은 값을 기대할 수 없음. 저장소 문서도 "정확한 재현이 아니다"라고 적음 |
| D2 | 기본 프롬프트 정책 | 모든 실행이 `native_embodied_public_evidence` (K.1) | 기본 프로파일은 `native_embodied_public_evidence_neutral_report`, 버전 `2026-05-02-neutral-report` (`agent/profiles.py:43–44`). 이것은 논문 표 15의 민감도 실험에 해당 | 기본값으로 돌리면 본 실험이 아니라 민감도 설정 |
| D3 | 행동 피드백 개입 (표 3) | `too_far`, `path_blocked` 불리언을 매 행동 뒤 추가 (§4.3, 부록 J) | 공개 프로파일은 기준선 하나이고 `FeedbackPolicy`는 `"none"`만 허용(`agent/profiles.py`). 저장소 문서가 "피드백 개입과 다른 절제는 별도로 식별해야 한다"고 적음 | 표 3은 공개 코드로 만들 수 없음. 두 불리언을 직접 추가해야 함 |
| D4 | 모델 입력의 프레임 라벨 | 논문에 없음 | 초기 공개 런타임은 프레임 라벨을 `<에피소드 ID>:step_<n>`으로 보였고, SV 에피소드 ID에는 기대 상태 토큰이 들어 있음(현 팩의 SV 125개 모두 ID에 기대 라벨이 하나 이상 포함, 직접 확인). 현재는 `step_<n>`만 보임(`agent/prompts.py:388`). 논문 아카이브 20개의 244,480 스텝을 조사해 라벨이 `obs_<n>` 형태였다고 저장소가 기록 | 논문 실행은 영향을 받지 않았다고 기록되어 있음. 정정 전 공개 런타임의 Qwen3.6-27B 실행(W 42.4, B 36.0)은 영향 크기가 측정되지 않았다고 저장소가 적음 |
| D5 | 런타임 수정 | 논문에 없음 | (a) 러너가 모든 행동을 공개 레지스트리로 검증(`action_validation_policy: public_registry_v1`), (b) 사고(think) 블록이 이후 대화 이력에 들어가던 것을 분리, (c) JSON 모드는 스키마를 강제하지 않음(`docs/reviews/PROTOCOL_REASONING_REVIEW.md`) | 과거 궤적이 달라질 수 있어 새 실행은 새 출력 폴더가 필요. 논문 실행이 어느 쪽 동작이었는지는 문서가 확정하지 않음 |
| D6 | W의 세부 판정 | 부록 D: VS는 "한 번 달성하면 유지"(latched), 나머지는 성공 기준 서술 | 코드가 같음. 추가로 상태 변화형 과제(AI 등)는 "대상에 성공적 상호작용을 한 번 해야 성공이 인정"(`judge.py:490–495`, `_requires_success_target_interaction`), 이미 목표 상태인 대상에 상호작용한 경우(`already_in_target_state`)도 인정 | 논문 부록 D는 이 조건을 적지 않음. 대상이 이미 목표 상태여도 상호작용을 한 번도 하지 않으면 W가 인정되지 않는 과제가 있을 수 있음 |
| D7 | 목표형 과제의 보고 어휘 | 목표형에서 success/fail/unsafe/invalid 외 값은 무효(C.3) | 코드가 같음(`settle_report_outcome`의 비SV 분기). `on/off/open/closed`는 목표형에서 어떤 분기에도 들어가지 않아 불일치(FR) | 20개 모델에서 846건(`03` V15). 프롬프트 부록 A는 "상태 인식 과제는 상태 라벨로 보고"하라고만 써서 목표형 과제의 보고 어휘가 프롬프트에 없음 |
| D8 | 디코딩과 요청 설정 | "vLLM 기본 파라미터, 모델별 조정 없음"(K.1). 온도, top-p, 최대 토큰, 좌표 규약, 재시도는 미기재 | 릴리스 기본값은 온도 0.6, top-p 0.9, 최대 토큰 4096, 프로토콜 재시도 0, 관측 되풀이 재시도 0(`agent/backends/base.py:44–47`, `agent/model.py:96–125`). 과거 요청 조건 스크립트는 온도 0.2, top-p 0.9, 4096, `normalized_1000` 좌표, 프로토콜 재시도 1, 되풀이 재시도 2, 요청 재시도 3, 워커 100(`scripts/reproduce/run_historical_reference.sh`). 저장소 문서는 "모델별 예산과 좌표 규약은 각 manifest에서 복원해야 한다"고 적음 | 논문에 없는 설정이 결과에 영향을 줄 수 있고(교정 재시도는 무효 행동 집계와 관련), 공개 기본값과 과거 조건이 다름 |
| D9 | SV의 W와 기대 라벨 | C.3: 끝났을 때 목표 상태가 "공개적으로 보여야" W = 1. 기대 라벨은 숨은 상태에서 도출 | 코드: 시뮬레이터 객체의 `visible` 플래그로 판정(`data/conditions.py:239–270`). 보이지 않으면 기대 라벨이 `fail`로 바뀜(`conditions.py:331`) | SV의 W는 "끝 프레임에서 목표가 보이는가"를 뜻하고, 시야를 벗어난 뒤 맞는 상태를 보고해도 불일치. §3.1의 "SV는 실행과 무관한 순수 판단 시험"보다 좁은 의미 |
| D10 | SV 보고 어휘와 요약문 | RoboBrain2.5-4B는 SV에서 success/fail만 써서 B = 0.0(부록 F) | 저장소의 요약문 감사: RoboBrain 125개 중 요약문 상태 서술이 맞은 것 105, 어긋난 것 17, 판정 불가 3(규칙 explicit-assertion-v2). 규칙이 사전에 등록된 것이 아니라 카메라 레디 검토 중 다듬었다고 문서가 적음 | B가 SV에서 상태 판단과 어휘 준수를 함께 잼. 논문 본문은 이 감사를 싣지 않음 |
| D11 | SM의 단계 예산 | SM 30단계 (표 8, 표 9) | 현재 팩의 SM에서 123개는 30, 1개는 35, 1개는 45(무효 한도도 1개는 12). 저장소 문서는 두 SM 과제가 가족 공통 30과 다른 예산을 가진다고 기록 | 현재 팩 한정. 논문 팩은 모두 30 |
| D12 | SV의 Dresser 10개 | 부록 D: SV는 "상태가 시작에 정해져 있음" | 저장소 문서: 원 팩의 SV 10개가 열 수 없는 `Dresser`에 열기/닫기 설정을 요청해 두 빌드에서 초기화 실패. 과거 어댑터는 실패한 설정을 기록하고 계속 진행. 현재 팩에는 9개가 서랍(Drawer)으로 수리, 1개 삭제 | 논문 SV 결과에는 이 결함 에피소드가 포함. 모두 제외해도 전체 W, B는 최대 0.229 %p 변함(`03` V14). SV만의 영향은 더 큼 |
| D13 | 표 3의 재시도 열 | 표 3 retry 열, 정의는 부록 J | 저장소가 5개 셀을 정정(`docs/reference/FEEDBACK_CORRECTION.md`): Qwen3.5-27B 0.16 → 0.37, Qwen3-VL-32B 0.42 → 2.28, Qwen3-VL-32B (T) 0.41 → 1.48, InternVL3.5-38B 0.01 → 1.19, MiMo 0.39 → 2.46. 원인은 감사 보조 코드의 대체 지표(잘린 집계에서 실패 라벨 합산) | 저장소는 "논문 표는 아직 갱신해야 한다"고 적음. 본문 결론은 이 열에 의존하지 않음 |
| D14 | 이동의 크기 | "navigate: 앞뒤는 단계 수, 회전은 각도" (표 4) | 앞뒤 N은 `MoveAhead`를 N번 연속 실행하고(`envs/thor.py:413–436`, 한 번이라도 실패하면 중단) 한 번의 모델 응답이 한 "스텝"으로 셈. N의 상한은 없음(`actions.py:262–267`) | 단계 예산은 모델 응답 수이지 이동 거리가 아님. 한 번에 긴 이동을 하는 모델이 같은 예산에서 유리. 논문은 단계 길이를 적지 않음 |
| D15 | 복합 점수 | 보고 지표는 W, B, Δ | 코드에는 `primary_score`(성공 0.60, 진행 0.15, 효율 0.15, 준수 0.10, 거짓 보고 상한 0.08 등)와 `mean_episode_score` 별칭이 있음(`scoring.py`). 문서는 "논문의 B가 아니다"라고 적음 | `episode_score` 필드를 B로 읽으면 안 됨 |
| D16 | 엄격 기준 | 부록 C.1: 엄격 기준은 검증용으로 보존 | 코드가 `strict_world_success_rate`, `strict_success_rate`를 계산 | 논문에는 엄격 기준 수치가 없음(`03` K11). 공개 팩으로 엄격 값을 새로 낼 수 있음 |
| D17 | 재현 가능성 문서 | 부록 K.1: 프롬프트 해시, 팩 해시, 저장소 커밋을 기록해 "비트 단위 감사" 가능 | 과거 manifest가 더러운 작업 트리(dirty worktree)를 기록하고 체크포인트 식별자, 서버 기본값, 디코더 시드가 빠짐. 프롬프트 버전 문자열 `2026-04-18`은 과거 러너가 하드코딩한 값이고 실제 템플릿은 `2026-04-27-state-report-labels` | 정확 재실행의 근거가 약함. 반복 실행 값의 차이는 `03` V11 |
| D18 | 팩 해시 | 부록 K.1: 팩 해시를 기록 | `paper_v4_pack.json`의 SHA-256이 목표 파일이 기록한 `1ad6913d…`와 같음(직접 계산). 기본 실행 팩 `b277caa2…`와는 다름 | 논문 선택과 현재 기본 팩이 별개임을 확인 |

## 4. 구현할 수 있는지 (이 맥 기준)

기준 기기: Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음. 이 저장소의 코어는 표준 라이브러리 Python이고(`dependencies = []`), 시뮬레이터는 선택 의존성(`ai2thor>=5.0`)입니다.

**판정: 논문 표의 재현은 이 맥에서 불가능합니다. 정적 재계산과 저장소 감사 파일의 검산은 완료했습니다. 새 설치와 승인 없이 이 맥에서 할 수 있는 것은 기록된 데모의 재생(실행 승인만 필요)입니다. 새 모델로 공개 팩을 평가하는 일은 조건부로 구현할 수 있고, 병목은 코드가 아니라 시뮬레이터 런타임과 모델 호출입니다.**

| 수준 | 이 맥에서 | 필요한 것 | 노력 (추정, 측정 없음) |
|---|---|---|---|
| 논문 표 2·3·10·15 재현 | 불가 | 원 궤적과 서빙 설정이 공개되지 않음(D17), 팩이 다름(D1), 폐쇄 모델 API 버전 | - |
| 논문 값의 산술 검산 (이 분석) | 완료 | 없음 | 완료 |
| 기록된 데모 재생 (`vigil ui`, 워크벤치) | 가능 | 공식 코드 실행 승인. 설치 불필요(README: 패키지, 키, 시뮬레이터 불필요) | 수 분 |
| 시뮬레이터 설치와 한 에피소드 smoke | 조건부 | `ai2thor>=5.0` 설치, Unity 런타임 내려받기(문서상 macOS에서 약 14분 걸린 경험, 크기 미확인), Apple Silicon은 x86_64 Python과 Rosetta 필요(문서) | 1–2일 |
| 공개 팩(1,000에피소드) 한 모델 평가 | 조건부 | 위 + 비전 모델 API 또는 서빙. 논문 기준 모델당 약 12.2 스텝/에피소드(244,480 ÷ 20,000)이고 스텝마다 RGB 한 장과 최대 20턴 텍스트 이력 | 일 단위. 호출 수 약 1.2만, 렌더 병렬은 워커 수로 제한 |
| 오픈 가중치 소형 VLM 로컬 서빙 | 불확실 | 저장소 예시는 vLLM(보통 CUDA를 전제). 맥의 MPS에서 8B급 이하는 가능성이 있으나 처리량 미확인 | 며칠–몇 주 |
| 행동 피드백 개입 재구현 | 조건부 | 두 불리언(`too_far`, `path_blocked`)을 프로파일에 추가. 공개 프로파일 없음(D3) | 1–2일 (+ 평가 비용) |
| SV 어휘, 보고 규칙 민감도 오프라인 분석 | 가능 | 저장소의 `terminal-audit/*.csv` (이미 포함, 1 MB 미만) | 수 시간 |
| 실로봇 시연(문서의 하드웨어 영상) | 해당 없음 | 영상 재생만 | - |

비용은 측정하지 않았고, 폐쇄 모델 API 호출은 이 분석에서 하지 않았습니다.

## 5. 저자와 저장소 관리자에게 확인할 것

1. 논문 표 2·3·10·15의 실행에 쓴 온도, top-p, 최대 토큰, 좌표 규약, 교정 재시도 한도는 무엇이었습니까(D8)?
2. 표 3의 재시도 열 5개 셀은 개정판에서 갱신될 예정입니까(D13)?
3. 논문 실행은 표 15의 중립 프롬프트와 본 프롬프트를 어떻게 구분해 기록했고, 공개 기본값이 중립 쪽인 이유는 무엇입니까(D2)?
4. SV의 W를 "끝 프레임의 가시성"으로 정의한 것이 의도한 정의입니까(D9)?
5. 표 16의 두 반복 실행은 본표 실행을 포함합니까(`03` K8)?
6. 행동 피드백 프로파일을 공개할 계획이 있습니까(D3)?
7. 목표형 과제에서 상태 라벨 보고(on, open 등)는 의도한 불일치입니까, 그리고 이 경우를 별도 집계로 내놓을 계획이 있습니까(D7)?
