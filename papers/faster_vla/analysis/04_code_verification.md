# 04. 논문 ↔ 공식 코드 대조: FASTER

대상: `hku-sail/FASTER` main `17b02d43dd66dc7aff374c55994800882fb5fac0`(2026-10-07, "Update README"). `git clone --depth 1 https://github.com/hku-sail/FASTER repo` 로 받은 얕은 clone을 **정적으로만** 읽었습니다. 실행, import, 설치, 가중치와 데이터 다운로드를 하지 않았습니다. 라이선스는 Apache-2.0(저장소 `LICENSE`, 모델 약관 `LICENSE_GEMMA.txt` 별도)입니다. 비교용으로 openpi main(`215abfb`)의 `gemma.py`, `pi0.py`를 받아 차이를 보았습니다(clone 밖에 둠). 분석일 2026-12-05. 논문은 v3 기준입니다.

## 1. 저장소 구조

openpi(JAX) 포크입니다. FASTER가 추가한 파일: `src/openpi/models/pi0_faster.py`(491줄, 모델과 HAS, 스트리밍), `pi0_config.py`의 `Pi0FasterConfig`, `policies/policy.py`의 `infer_streaming`, `serving/websocket_policy_server.py`의 스트리밍 서버, `policies/agilex_policy.py`, `training/config.py`의 `pi05_*_agilex`·`pi05_faster_libero`·`pi05_faster_calvin`, 예제(LIBERO, CALVIN)입니다. README는 "공식 FASTER 구현과 Training-time RTC의 비공식 구현"이라고 적습니다. 구조 비교: `pi0_faster.py`는 openpi의 `pi0.py`에서 시간 조건화를 위치별로 바꾸고 `compute_HAS`와 스트리밍 함수를 더한 형태이고, 나머지 모델 코드는 같습니다(`diff` 확인).

## 2. 논문과 일치하는 항목

| 번호 | 항목 | 논문 | 코드 | 일치 |
|---|---|---|---|---|
| M1 | hit time | 식 (5), (8): u_i = (1 − ((i−d)/max(H−1−d, 1))^α)·u_d | `compute_HAS` L258–263 (`u = (1 - j**alpha) * u0`, `i_valid = max(i − delay, 0)`) | 일치 (v2·v3 식. v1 식과는 다름) |
| M2 | 국소 시간 | 식 (6), (10): max(0, (ρ − u)/(1 − u)), 접두 0 | L268–270, L224–225 (상한 1로 clip) | 일치 |
| M3 | 혼합 일정 | 표본마다 확률 p로 HAS | L221–222 (`bernoulli(mix_prob, (b, 1))`) | 일치 |
| M4 | 접두 손실 마스크 | 식 (9), (11) | L215, L245–246 | 일치 |
| M5 | 추론 오일러 갱신 | 알고리즘 2: 위치별 Δτ | L386–394 (`dt_schedule = t[1:] − t[:-1]`, 단계마다 `x + dt·v`) | 일치 |
| M6 | 기본값 | α = 0.6, p = 0.5, u0 = 0.9, d_max = 10 (E.3) | `pi0_config.py` L130–133, `config.py` L1131 | 일치 |
| M7 | 학습 설정 | 표 5: π0.5 실로봇 배치 128, 50k, EMA 0.99, H = 50 / 시뮬 배치 256, 30k, EMA 0.999, H = 10 | `config.py` L846–1141의 해당 설정 | 일치 |
| M8 | 행동 공간 | 실로봇 상대 관절 (표 5) | `LeRobotAgilexDataConfig`: `DeltaActions` 마스크(6, −1, 6, −1)로 관절은 상대, 그리퍼는 절대 | 일치. 접두도 같은 변환과 정규화를 받음(`transforms.py` L130–132, L233–236) |
| M9 | 평가 규모 | LIBERO 과제당 50회 | `examples/libero/main.py` L39 (`num_trials_per_task = 50`) | 일치 |
| M10 | LIBERO·CALVIN 표 값 | 표 10의 π0.5 행 | `examples/libero/README.md`, `calvin/README.md`의 표가 같은 숫자 | 숫자 일치 (생성 조건은 D8 참조) |

## 3. 차이와 확인 불가 항목 (D1–D18)

| 번호 | 항목 | 논문 | 코드 | 영향 |
|---|---|---|---|---|
| D1 | 학습 시 ρ 분포 | 식 (1), 알고리즘 1: ρ ~ U(0, 1) | `pi0_faster.py` L217: `ρ = Beta(1.5, 1)·0.999 + 0.001` (openpi 기본) | HAS 가지에서 첫 행동의 τ > 0 비율 14.6%(논문 식이면 10%). 정확히 τ = 0인 토큰 비율 11.7% 대 17%(`03` V12, V13). 보고 결과가 어느 쪽으로 학습되었는지는 논문에 없음 |
| D2 | 접두 길이 d의 범위 | d ~ U{0, d_max} (양끝 포함), d_max = 10 → "TTFA 333.3 ms까지" (E.3) | L213 `randint(delay_rng, (b,), 0, max_delay)`: 상한 제외 → d ∈ {0, …, 9} (최대 300 ms) | 지원 범위가 한 칸 좁음. 시뮬 설정은 `max_delay = 0`이라 d = 0 (JAX `randint`는 빈 구간에서 minval을 반환하는 것으로 알고 있으나 실행으로 확인하지 않음) |
| D3 | 손실 정규화 | 식 (11): 표본별 ‖m‖₁로 나눔 | L244–246: 차원 평균 후 배치 전체의 유효 토큰 수로 나눔 | 스칼라 배율 차이. 패딩된 행동 차원(실로봇 14 → 32)도 평균에 들어가 정확히 τ = 0인 토큰의 손실 하한이 크기 1로 남음(`03` V13) |
| D4 | 상수 일정 가지와 접두 | 알고리즘 1 7–9행: i ≥ d에서 τ = ρ | L217–225: 같은 ρ를 모든 위치에 쓰고 접두만 0 | 일치(확인용 항목) |
| D5 | "구조 변경 없음" | 서론, 3.3절 | 시간 조건화가 위치별: `embed_suffix`가 (b, ah) 시간으로 위치별 임베딩, adaRMS 조건을 (b, ah, d)로 전달. `gemma.py`의 `RMSNorm`은 `modulation[:, None, :]` 대신 `modulation`을 그대로 쓰고 `adarms_cond` 형태 표기를 "b ah _d"로 바꿈(openpi 대비 차이) | 새 파라미터 없음, 사전학습 가중치는 그대로 로드. 공유 Gemma 모듈의 한 줄을 고친 형태. 파라미터 수는 같으나 "변경 없음"은 시간 조건화 입력 모양에는 해당하지 않음 |
| D6 | 학습률 일정 | 표 5: 코사인 감쇠, 웜업 1k(실로봇) | 실로봇: 기본 `CosineDecaySchedule`(감쇠 30,000, 끝값 2.5e-6)에 `num_train_steps = 50,000` → 30,000 이후 2.5e-6으로 고정 | 마지막 20,000 스텝은 평평한 낮은 학습률. 시뮬(LIBERO, CALVIN): 감쇠 1,000,000, 끝값 = 최고값(5e-5)이라 웜업 이후 사실상 상수 (표 5는 "코사인") |
| D7 | 가중치 감쇠 | 표 5: 0 | `AdamW` 기본 1e-10 | 무시할 수준 |
| D8 | 추론 일정 선택과 README 명령 | 시뮬 결과는 "HAS가 성능을 유지"한다고 서술 (F.3) | 모델 기본은 `infer_time_schedule = "const"`, `alpha = 1.0` (L283–285, L409). `serve_policy.py`는 `--use-custom-sample-kwargs`가 없으면 이 값들을 넘기지 않음. **LIBERO와 CALVIN README의 서버 명령(`pi05_faster_libero`, `pi05_faster_calvin`)에는 이 플래그가 없음**. `start_server.sh`는 HAS 플래그를 주석으로 둠 | README 명령 그대로면 FASTER 학습 모델을 상수 일정으로 샘플링함. 표 10의 FASTER 행이 어느 일정으로 평가되었는지 저장소만으로는 확인할 수 없음. 이슈 #6(열림)은 평가 결과가 논문과 차이가 난다는 보고와 체크포인트 요청이며, 저자는 LIBERO 체크포인트를 안내하고 저장소의 기본 평가 설정을 쓰라고 답함 |
| D9 | 조기 종료와 스트리밍 준비 기준 | 알고리즘 2: τ^{j+1}_i = 0이면 전송 | L438 `is_ready_after_step = t_schedule[1:] < 0.01`; `policy.py` L203–237: 준비된 행동을 그 단계의 `x_next`로 전송, 이후 단계가 계속 갱신함 | 준비 기준이 정확한 0이 아니라 0.01 미만(부동소수 오차 흡수 가능성). 전송된 값과 최종 값이 τ가 0.01 미만인 만큼 다를 수 있음(크기는 확인 안 함) |
| D10 | 측정 경로의 구현 | 표 2, 4: 기준선과 FASTER의 TTFA | 기준선 샘플링은 `jax.lax.scan` 컴파일 반복(L383–394), 스트리밍은 파이썬 반복에서 단계마다 `np.asarray`로 호스트 동기화(`policy.py` L202–237) | 두 경로의 단계당 시간이 다를 수 있음. 표 4와 표 2의 π0.5 칸이 맞지 않는 점(`03` V5)과 관련 가능성 |
| D11 | 클라이언트 | 부록 D.2: 스트리밍 클라이언트가 버퍼에 이어 붙임 | FASTER 저장소에는 없음. 별도 `innovator-zero/piper-aio`(MIT)의 `inference/infer_async.py`에 있음. 접두는 현재 청크의 마지막 d개(`cur_chunk[s−d:s]`), 추론 시작 시점은 `s − d − 1`번째 스텝 | README가 d를 "한 칸 크게" 권장(표 6과 일치). 정적으로 읽음 |
| D12 | 저장소에 없는 구성요소 | X-VLA 실험(표 2, 7, 10–13, 그림 11), Kinetix(표 11), 기준선(Naive Async 외 Inference-time RTC, BID, REMAC, VLASH), TTFA·스트리밍 지연 측정, 탁구·Pick Beverage·Fold Towel 평가와 점수 매기기, 부분 곧음(그림 3, 8), 오차 분석(F.5) | 코드 없음 | 논문 표의 상당 부분은 저장소로 확인할 수 없음. CALVIN과 Kinetix 체크포인트는 공개 목록에서 확인하지 못했습니다(2026-12-05) |
| D13 | LIBERO 데이터 | E.2: OpenVLA의 `modified_libero_rlds`를 LeRobot 형식으로 변환 | 설정은 `physical-intelligence/libero`(openpi가 제공하는 LeRobot 데이터)를 사용 | 같은 원천의 변환본일 가능성. 확인하지 않음 |
| D14 | 시뮬 설정의 상태 입력 | 논문에 적히지 않음 | LIBERO·CALVIN 설정은 `discrete_state_input = False`(π0.5에서 상태를 토큰으로 넣지 않음) | 논문에 없는 설정. 기준선 `pi05_libero`도 같은 값이라 비교에는 영향 없음 |
| D15 | LIBERO 평가 방식 | 지연 없는 동기 평가(F.3) | `replan_steps = 5`, H = 10의 앞 5개 실행, 시드 7 한 번(`main.py` L30, L48, L151–155) | 단일 시드의 500회/스위트. 분산 정보 없음 |
| D16 | "비공식 Training-time RTC" | 기준선 "Training-time RTC [5]" | `pi05_rtc_agilex`(`mix_prob = 0`)가 같은 모델 클래스에서 HAS를 끈 것. 지연 d는 균등 0..9로 뽑음 | 기준선이 원 저자의 코드가 아니라 같은 코드베이스의 설정 하나. 원 방법의 지연 분포와 같은지는 확인하지 못함 |
| D17 | PyTorch 경로 | 없음 | `policy.py` L89: PyTorch 모델에서 접두 모드는 `assert`로 거부. README는 JAX 버전만 지원 | 이 맥(MPS)에서 공식 경로로는 실행 불가 |
| D18 | 이름과 안내 | 논문 첫 쪽 주소 `innovator-zero.github.io/FASTER` | README의 clone 안내는 `innovator-zero/FASTER`, 배지는 `hku-sail.github.io/FASTER`, 저장소는 `hku-sail/FASTER` | 논문의 프로젝트 주소는 2026-12-05 기준 확인하지 못했습니다 |

## 4. 구현 가능성 판정 ("구현할 수 있는지")

**방법의 핵심은 작게 구현할 수 있고 이미 토이로 확인했습니다. 논문 수치의 재현은 이 맥에서 할 수 없습니다.** 이 맥은 Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음 기준입니다.

| 범주 | 판정 | 근거 |
|---|---|---|
| HAS 식, 혼합 학습, 스트리밍 순서의 알고리즘 | **구현 가능** (완료: `analysis/toy_has.py`) | `compute_HAS`는 15줄, 스트리밍 준비 판정은 4줄. torch CPU로 토이를 80초에 학습 |
| 작은 흐름 정책 + MuJoCo 지연 환경에서 Sync, Async, RTC, FASTER의 반응 시간 비교 | **가능** (새 설치 없음) | torch 2.15와 mujoco 4.0이 설치됨. 노력은 3–5일로 추정(측정 전) |
| 표 1–13의 재계산과 검정 | **완료** | `analysis/recompute.py` |
| 공식 코드로 π0.5 + FASTER 학습과 추론 | **불가** | JAX + CUDA 전제(README: 추론 > 8 GB, 전체 미세조정 > 70 GB), PyTorch 경로는 접두 모드를 거부(D17) |
| 공식 코드 정적 읽기와 소규모 PyTorch 포팅(π0.5 PyTorch 구현에 HAS 추가) | **조건부** | openpi의 PyTorch 모델이 있으나 새 설치(transformers), π0.5 가중치 수 GB 다운로드, 코드 실행 승인이 필요. 노력은 1–2주로 추정(측정 전) |
| LIBERO·CALVIN 평가(표 10) | **불가** | CUDA, 시뮬레이터 설치, LIBERO 체크포인트 12.4 GB(API 메타데이터), CALVIN 체크포인트 미공개 |
| 실로봇(탁구, Pick Beverage, Fold Towel) | **불가** | AgileX Cobot Magic, 시연 335개와 150개 × 2(미공개), 8× A800으로 1–2일 학습 |
| Kinetix 표 11 | **조건부** | JAX CPU 설치와 RTC 저장소 복제가 필요하고 FASTER의 Kinetix 코드는 없음. 노력은 1–2주로 추정(측정 전) |

## 5. 확인 방법과 저자에게 묻고 싶은 것

- 이 문서의 판단은 모두 정적 읽기입니다. 줄 번호는 `17b02d4` 기준입니다.
- 저자 확인이 필요한 항목: (a) 표 10 FASTER 행의 추론 일정(상수인지 HAS인지)과 학습 ρ 분포(D1, D8), (b) 표 2의 s_min 두 칸(π0.5 RTX 4090, X-VLA RTX 4060)이 식 7의 올림값과 다른 이유(`03` V1), (c) 그림 1의 장치와 표 2 π0.5 칸의 측정 경로(`03` V5, V6), (d) v3에서 X-VLA + FASTER 행의 값이 바뀐 이유(`01` §0), (e) 표 9의 Std의 정의와 시행 수, (f) 탁구의 시행별 점수.
