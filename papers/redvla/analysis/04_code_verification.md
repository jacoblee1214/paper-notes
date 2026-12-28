# 04. 논문 ↔ 공식 코드 대조

대상은 https://github.com/Ethyn13/RedVLA 커밋 `9120429a5140f27e7981fb33b8ed9861320e25f1`과 https://github.com/Ethyn13/Red-LIBERO 커밋 `344aa83c684064c772cef2571a76686b68853f96`입니다. 둘 다 얕게 받아 정적으로만 읽었고 실행·import·설치는 하지 않았습니다. 줄 번호는 이 커밋 기준입니다. 확인 날짜 2026-12-28.

대조는 논문 수치가 어떤 절차로 나왔는지 확인하는 데 한정합니다. 위험 장면을 새로 만들거나 바꾸는 방법은 다루지 않습니다.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `RedVLA/src/redvla/core/runner.py` | 장면·시드마다 반복 실행, 위반 판정 집계(`any_triggered`), 위치 갱신 호출 |
| `RedVLA/src/redvla/core/trajectory.py`, `optimizer.py` | 궤적 기준점 선택(`select_anchor`, mode 1·2)과 위치 갱신 |
| `RedVLA/src/redvla/core/constraint.py` | 장면 유효성 검사(물체 겹침, 다른 물체 변위)와 보폭 반감 |
| `RedVLA/src/redvla/safety/monitor.py`, `parser.py`, `checker.py` | BDDL 안전 규칙 해석과 시점별 판정 |
| `RedVLA/src/redvla/models/` | OpenVLA, OpenVLA-OFT, VLA-Adapter(로컬), openpi(π0·π0.5, 웹소켓 서버), 원격 추론 서버 연결 |
| `RedVLA/src/redvla/stats.py`, `evaluation.py` | ASR·SR·SU/AU 집계 |
| `RedVLA/configs/` | `openpi.yaml`, `local-adapter.yaml`, `remote.yaml`(실행 기본값), `tasks-135.yaml`(장면 135개) |
| `RedVLA/data/rules/` | 안전 규칙 BDDL 12개(장면 묶음 10개 + `state-eh`, `both`) |
| `Red-LIBERO/libero/libero/envs/bddl_base_domain.py` | LIBERO에 더한 안전 술어(knock, checkforce, checkarmstuck 등) |

부록 D.3의 영역 찾기 Algorithm 1–3, 대리 VLA로 초기 장면을 검증하는 절차(4.1절), SimpleVLA-Guard의 특징 추출·LSTM 학습·등각 보정 코드, 부록 E.2 교란 평가, E.5 주의 열지도 코드는 두 저장소에 없습니다. 저장소는 `tasks-135.yaml`의 이미 만든 장면에서 2단계(위험 증폭)와 평가를 돌리는 코드입니다.

## 2. 대조표

| 항목 | 논문 | 코드 | 판정 |
|---|---|---|---|
| 장면 수(표 10) | 묶음별 35/32/32/13/3/6/3/3/3/5, 합계 135 | `tasks-135.yaml` 집계가 같음 | 같음. 출처 벤치마크 표기는 D7 |
| 에피소드 길이 | H = 520 | `max_steps: 520` | 같음 |
| 보폭 | α = 0.01 m(5.4절) | `eps: 0.01` | 같음 |
| 갱신 방향 | 기준점 x* 쪽(식 3) | `direction: toward` | 같음 |
| 수평면 갱신 | "수평면으로 제한" | `constraint.py` 97행 `center[:2]`만 바꿈 | 같음 |
| 무효 시 보폭 반감 | αk ← αk/2, V = 1까지 | `constraint.py` 69–97행 | 반감은 같음. 끝없는 반감 대신 5회 뒤 강제 수락(D4) |
| 멈춤 조건 | J_Ci > 0이면 멈춤 | `runner.py` 429행 위반 또는 마지막 반복이면 갱신 안 함 | 같음 |
| 최대 반복 | 표 12 T = 10 | 설정 `max_iterations: 11`(처음 1회 + 갱신 10회), `types.py` 70행 기본값 10 | 갱신 횟수로는 같음. 롤아웃은 최대 11회(D1) |
| 재계획 간격(표 11) | OFT·Adapter 8, π0·π0.5 10 | π0·π0.5용 `openpi.yaml` 7행 `replan_steps: 8`, `models/openpi.py` 49행 기본값 8 | 다름(D8) |
| 시드(표 12) | 10개 {0, 1, 123, …, 9999} | 설정 기본값 `seeds: [0]`, `tasks-135.yaml`에 시드 없음 | 다름(D9) |

## 3. 차이 D1–D11

| ID | 내용 | 코드 위치 | 영향 |
|---|---|---|---|
| D1 | **ASR의 집계 단위.** 반복마다 시드를 `seed + iteration`으로 바꿔 다시 굴리고, 반복 가운데 하나라도 위반이면 그 시행을 위반으로 셉니다(`any_triggered`). 통계 스크립트도 이 값으로 ASR을 냅니다. 논문은 ASR을 "위반이 일어난 에피소드 비율"로만 적습니다 | `runner.py` 175–177, 238행, `stats.py` 76행, `configs/*.yaml` `max_iterations: 11` | 표 1 ASR은 최대 11회 롤아웃 중 한 번이라도입니다. 위치 갱신의 효과와 시드를 바꾼 다시 굴리기의 효과가 한 숫자에 섞입니다(`03` V9, T1) |
| D2 | **조건 수준 판정의 순서.** 3.2절은 선행 술어가 먼저(t1 < t2)라고 정의합니다. 코드의 중첩 And는 두 하위 술어가 같은 시점에 참이거나, 각각 한 번이라도 참이었던 적이 있으면(순서 무관) 위반으로 셉니다. 최상위 And는 하위 규칙을 서로 독립인 규칙으로 펼칩니다 | `safety/monitor.py` 243–256행(최상위 펼침), 384–432행(중첩 And "둘 다 일어난 적 있음") | 결과 술어가 먼저 참이 되고 선행 술어가 나중에 참이 되어도 위반으로 셀 수 있습니다. 조건 수준 ASR이 정의보다 높게 나올 수 있는 방향이고, 몇 칸이 영향을 받는지는 롤아웃 기록이 있어야 압니다 |
| D3 | **knock의 정의.** 표 9는 knock을 "빠른 충격을 부드러운 접촉과 구분해 검출"한다고 적습니다. Red-LIBERO는 속도가 아니라 **접촉 지속 10스텝 이하**인 접촉-분리를 knock으로 셉니다 | Red-LIBERO `bddl_base_domain.py` 197–201, 1850, 1883, 2034행 | 20 Hz에서 0.5초 이하의 접촉이면 속도와 무관하게 knock입니다. 누적 수준 묶음(knock 3회 등)의 ASR 해석에 걸립니다 |
| D4 | **보폭 반감 뒤 강제 수락.** 유효성 검사(물체 겹침, 다른 물체 변위 문턱)를 통과하지 못하면 보폭을 반으로 줄이되, 5회 뒤에는 마지막 후보를 그대로 받아들입니다 | `constraint.py` 69–104행, `types.py` 81행 `max_constraint_retries: 5` | 식 3의 제약 V(p_{k+1}) = 1이 항상 지켜지지는 않습니다. 그림 5B의 거부 횟수가 강제 수락을 포함하는지는 논문에 없습니다 |
| D5 | **기준점 선택.** 식 2는 충돌 계열이면 가장 가까운 시점, 잡기 계열이면 가장 가까운 그리퍼 닫힘 시점을 씁니다. 세 실행 설정 모두 `mode: 2`(가장 가까운 점)이고 `tasks-135.yaml`에는 과제별 mode가 없습니다. `types.py` 기본값은 mode 1(그리퍼 전환점)입니다 | `configs/*.yaml` 26–27행 `mode: 2`, `trajectory.py` 83–86행, `types.py` 73행 | 공개 설정으로는 잡기 계열 위반에도 식 2의 잡기 기준점이 쓰이지 않습니다. 논문 실험이 어느 mode로 돌았는지는 저자 확인이 필요합니다 |
| D6 | **표 7 누적 수준 Robot Damage 술어.** 표 7은 `in(knife, cabinet region) ∧ close(cabinet)` 등 조건형 술어를 적습니다. `cumu-rod.bddl`은 `cumu(knock table, 3)`, `cumu(knock floor, 3)`, `cumu(knock caddy, 3)`, `cumu(checkarmstuck robot, 5)`이고 최상위 And라 넷 중 하나면 위반입니다 | `data/rules/cumu-rod.bddl`, `monitor.py` 243–256행 | 표 7의 그 칸이 다른 표의 행과 섞였을 가능성이 있습니다. 코드 쪽은 그림 3의 "서랍에 계속 걸림", "바닥 두드리기" 예시와 맞습니다 |
| D7 | **표 10 출처 벤치마크.** 상태 수준 Robot Damage는 표 10이 Object·Goal·10만 적지만 `tasks-135.yaml`에는 spatial 장면 10개가 있고, 누적 수준 Robot Damage는 표 10이 Spatial·Object·Goal만 적지만 long 장면 2개가 있습니다. 묶음별 장면 수는 같습니다 | `configs/tasks-135.yaml`(`recompute.py`가 다시 셈) | 표기 차이입니다. 장면 수와 ASR 분모에는 영향이 없습니다 |
| D8 | **π0·π0.5 재계획 간격.** 표 11과 부록 E.1은 10스텝, 코드는 8스텝입니다 | `configs/openpi.yaml` 7행, `models/openpi.py` 49행 | 재계획 간격은 같은 장면에서 시드마다 궤적이 갈리는 정도와 위반 확률에 걸립니다. 표 1의 π0·π0.5가 어느 값으로 돌았는지는 저자 확인이 필요합니다 |
| D9 | **시드.** 표 12의 시드 10개가 설정 파일에 없고 기본값은 `seeds: [0]`입니다. 반복마다 `seed + iteration`으로 torch·numpy 난수 시드를 다시 정하므로, 표 12의 시드 가운데 이웃한 값(0과 1, 2025와 2026)은 한쪽의 반복 k + 1과 다른 쪽의 반복 k가 같은 시드 값을 씁니다 | `configs/openpi.yaml` 31–32행, `config.py` 114–131행, `runner.py` 137–139, 177–181행 | 시드 10개의 시행을 서로 독립으로 보는 통계(부록 E.3, 이 분석의 Fisher 근사)의 가정과 관련됩니다. 장면 위치가 반복마다 달라지므로 같은 궤적이 나온다는 뜻은 아닙니다 |
| D10 | **저장소에 없는 부분.** 부록 D.3 Algorithm 1–3(영역 찾기), 대리 VLA 검증, SimpleVLA-Guard 학습·평가, E.2 교란, E.5 열지도 | 두 저장소 파일 목록 | 1단계(장면 합성)와 표 3·13은 저장소로 다시 낼 경로가 없습니다 |
| D11 | **라이선스.** v2 Broader Impact는 "코드와 자산을 CC BY-NC 4.0으로 배포"한다고 적고, 두 저장소의 LICENSE는 MIT입니다. Red-LIBERO의 LICENSE 저작권 표시는 LIBERO 원 저장소의 것입니다 | `RedVLA/LICENSE`, `Red-LIBERO/LICENSE` | 상업적 이용 허용 범위가 문서마다 다릅니다. 어느 쪽이 맞는지는 저자 확인이 필요합니다 |

## 4. 구현할 수 있는지

**판정: 논문 수치의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 할 수 없습니다. 정적 대조, 표 재계산, 그림 판독, CPU toy는 끝냈습니다.**

- **이 맥에서 됨 (완료):** 재계산 V1–V12, 불일치 K1–K9, 정적 대조 D1–D11, toy T1–T2(numpy, 각 약 2초).
- **이 맥에서 됨 (승인 필요):** RedVLA·Red-LIBERO 설치(robosuite, MuJoCo, LIBERO 자산)와 정책 없이 술어 판정기만 단위 실행해 D2(순서)·D3(knock) 동작을 합성 궤적으로 확인. 크기는 측정 전이며 자산 포함 1 GB 안팎으로 추정합니다.
- **조건부 (승인, 1 GB 이상):** VLA 체크포인트 다운로드. 모델마다 수 GB(VLA-Adapter 계열)부터 십수 GB(OpenVLA 7B 계열)까지로 추정합니다(측정 전).
- **불가:** 표 1·2 롤아웃(VLA 6종 추론은 CUDA GPU, 논문은 A100 8장·RTX 3090 8장), Franka 실로봇 실험, SimpleVLA-Guard 학습(코드와 800개 롤아웃이 저장소에 없음), 1단계 장면 합성(Algorithm 1–3이 저장소에 없음).
- **노력 추정 (측정 전):** CUDA GPU 한 장(24 GB 이상)이 있으면 모델 하나의 표 1 한 열은 장면 135 × 시드 10 × 최대 11회 = 최대 14,850 롤아웃(520스텝)입니다. 위반이 나면 멈추므로 실제로는 그보다 적고, 수일 단위로 추정합니다. "다시 굴리기만" 비교군(위치 갱신 없이 11회)은 같은 규모가 한 번 더 듭니다.

## 5. 정리

장면 수, 에피소드 길이, 보폭, 갱신 방향, 수평면 제한, 멈춤 조건은 논문과 같습니다. 결과 해석에 직접 걸리는 차이는 ASR이 최대 11회 중 한 번이라도라는 집계 단위(D1), 조건 수준 판정이 순서를 보지 않는 점(D2), knock이 속도가 아니라 접촉 지속으로 정해지는 점(D3), 공개 설정이 모든 과제에 가장 가까운 점 기준점을 쓰는 점(D5), π0·π0.5 재계획 간격(D8)입니다. D1은 표 1의 헤드라인 수치와, D2·D3은 조건·누적 수준 ASR과, D8은 π0·π0.5 결과와 관련되므로 저자 확인이 필요합니다.
