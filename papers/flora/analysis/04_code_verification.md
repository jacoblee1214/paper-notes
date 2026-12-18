# 04 논문과 공식 코드·모델 카드의 대조 (FLORA, arXiv:2610.31779)

공식 저장소 `NVlabs/Flora`(Apache-2.0)를 커밋 `8a75bf46f9181848ba8c022bcef40eb69e3d5a05`(2026-11-26)에서 얕게 받아 정적으로만 읽었습니다. 코드는 실행, import, 설치하지 않았고 가중치는 받지 않았습니다. Hugging Face의 모델 카드(README), 설정 파일, 파일 목록과 크기는 API로 읽었습니다(2026-12-17). 저장소에 있는 코딩 에이전트용 안내 파일(`AGENTS.md`)의 지시는 따르지 않았습니다. 이 문서의 D1–D14는 차이와 빈칸의 번호입니다.

## 1. 저장소 구성

| 경로 | 내용 | 비고 |
|---|---|---|
| `tempseg/`, `captioner/` | 두 폴더 모두 분할 → 캡션 전체 흐름을 담음(`batch_utils/`가 같은 파일). 모델 설정, 채팅 템플릿, 처리기 설정, `infer.py` | transformers 5.22.1, peft 0.18.1, torch 2.11.0(cu128) 고정 |
| `captioner/batch_utils/vendor/production_adapter/` | 창 일정(`scope_scheduler.py`), 창 프로필과 20 Hz 눈금(`fine_temporal.py`), 조각 이어 붙이기(`fine_subtask.py`) | 운영 시스템에서 가져온 부분이라고 이름에 적힘 |
| `rewarder/batch_utils/` | `terminal_reward.py`(결과), `dense_reward.py`(밀집), `rubric_reward.py`(루브릭), 공통 `core.py` | vLLM 0.33.0, decord 0.6.0 |
| `models.json` | TempSeg `dc50e5e0…`, Captioner `95afc201…`, 기반 Qwen3.5-9B `c2022362…` revision 고정 | Rewarder는 고정 없음(D12) |
| 학습·평가 코드 | 없음. README가 "학습 코드는 여기 없다"고 적음 | D1 |

README는 이 저장소가 공개 가중치의 예시 추론 코드이며 운영 추론 시스템이 아니라고 적습니다. 107초 영상 하나에 H100 한 장으로 23분(첫 다운로드 포함)이 걸렸다는 예도 듭니다.

## 2. 논문 ↔ 코드 대조표

| 항목 | 논문 | 코드·모델 카드 | 일치 |
|---|---|---|---|
| 분할 모델 기반과 LoRA | Qwen3.5-9B, rank 32, α 64, 어텐션·MLP 투영, 시각 인코더 동결(부록 F.2) | `adapter_config.json`: r 32, α 64, 선형 어텐션 5개·전체 어텐션 4개·MLP 3개 투영, 32층 전부. 원소 86,556,672개(`03` K1) | 일치 |
| 분할 창 | 16초, 출력 12초, 문맥 2초, 4 Hz 64장. 긴 창 32초·24초·4초(부록 B.2) | `fine_temporal.py`: `human_16s_4hz`, `yam_atomic_2plus12plus2_64slots_4hz`(yam·dex·tianji), `yam_intent_4plus24plus4_128slots_4hz`(`--yam32`) | 일치 |
| 출력 눈금 | 20 Hz 눈금과 이어짐 플래그(부록 B.2) | `TICK_US = 50000`, 창은 출력 영역 너비(12초)씩 이동(`scope_scheduler.py`) | 일치 |
| 디코딩 | 탐욕, 시간 1,024토큰, 캡션 512토큰(부록 B.2) | `do_sample=False, num_beams=1`, 예산 1024·512, 문맥 합 32,768토큰 상한 | 일치 |
| 정밀도 | BF16 계산, Gated DeltaNet 파라미터와 LoRA는 FP32(부록 B.2) | `production_gdn_fix.py`가 `A_log`, `dt_bias`를 FP32로 유지, LoRA 텐서 FP32 단언, 생성은 BF16 autocast | 일치(FP32로 남기는 것은 두 종류, D4) |
| 캡션 표본 | TARGET 8 Hz 8–40장, 문맥 블록 4–12장, 합 64장(부록 B.2) | `u2_contract.py`: 8 Hz, 8–40, 4–12, 64 | 일치 |
| 캡션 문맥 | 학습·운영은 겹치지 않는 가장 가까운 앞뒤 사건(식 2, 14). DenseCaptionBench 평가는 앞뒤 2초 | `support/plans.py`, `pts_input_adapter.py`: 앞뒤 2초 고정, `context_policy='common_real_up_to_2s_each_side'` | 차이(D2) |
| 결과 보상 표본 | m = min(64, max(2, ⌊10N/f⌋)), 짝수, 처음·끝 포함(부록 G.3) | `core.terminal_frame_indices` 같은 식 | 일치 |
| 점수 분포 | 상위 20개 후보 중 1–5 숫자를 다시 정규화(부록 G.3) | `TERMINAL_TOP_LOGPROBS = 20`, `score_probabilities` | 일치 |
| 결과 출력 길이 | 점수만 12토큰, 근거 포함 160토큰 | `terminal_max_tokens` 12·160 | 일치 |
| 밀집 창 | 64장 4 FPS, 32그룹, 10초 간격, 마지막 창 t_last − 9.75초, 비마지막 창은 그룹 1–24(부록 G.2) | `DENSE_FRAMES 64`, `DENSE_FPS 4`, `DENSE_STRIDE_S 10`, `DENSE_SCORED_SPAN 40`(→ 39/4 = 9.75초), `DENSE_TAIL_TRIM_S 4` | 일치 |
| 밀집 이어 붙이기 | 식 (22): 가장 가까운 그룹 → 가장자리에서 먼 그룹 → 앞 창 | `stitch_dense`의 정렬 키(거리, −내부성, 창, 그룹) | 일치 |
| 밀집 파싱 | 정규식 제약, 최대 640토큰, Worst와 Quality가 어긋나면 거부, 파싱 실패는 모두 정상으로 두고 표시 | `dense_regex`, `DENSE_MAX_TOKENS = 640`, `parse_dense` | 일치 |
| 모자이크 | 셀 변 32의 배수, 시점당 약 10⁵픽셀, 64장 클립 최대 14,336토큰, 최대 4시점(부록 G.1) | `ALIGN 32`, `TARGET_PIXELS_PER_VIEW 100_000`, `MAX_VISUAL_TOKENS 14_336`, `MAX_VIEWS 4` | 일치 |
| 루브릭 표본·집계 | Flora 2 FPS·최대 166장, 9표본 medoid, 온도 1.0, 20,480토큰(부록 C) | `RUBRIC_FPS 2.0`, `RUBRIC_MAX_FRAMES 166`, `--num-samples 9`, `temperature 1.0`, `max_new_tokens 20480`, `medoid` | 일치(부록 G.1·모델 카드와는 차이, D3) |
| 루브릭 픽셀 | 65,536–131,072픽셀(부록 G.1) | `RUBRIC_MIN_PIXELS = 64·32·32`, `RUBRIC_MAX_PIXELS = 128·32·32` | 일치 |
| 보상 모델 학습 범위 | 언어 모델, 병합층, 시각 인코더(시각 인코더 학습률 낮춤), SFT만(§4.3) | 모델 카드: 시각 인코더 포함 전체 미세조정 | 일치 |
| 캡션 모델 학습 범위 | SFT는 언어 모델·병합층, RL은 언어 모델만(부록 F.2, F.4) | 모델 카드: SFT는 언어 모델·시각 병합층, RL은 시각 인코더 동결 | 일치 |

## 3. 차이와 빈칸

### D1. 학습·평가 코드와 학습 설정이 없다
- 논문: SFT는 NeMo AutoModel, RL은 자체 PyTorch 구현(§4.3). 학습률, 배치, 스텝, GRPO 그룹 크기, KL 계수, 데이터 규모는 적혀 있지 않습니다.
- 코드: README가 학습 코드는 들어 있지 않다고 적습니다. 벤치마크 채점 코드도 저장소에 없습니다.
- 영향: 보상 식 (16), (17)과 체크포인트 선택 규칙(부록 F.3, F.4)은 서술로만 확인할 수 있습니다.

### D2. 공개 캡션 코드의 문맥은 앞뒤 2초 고정이다
- 논문: 학습과 운영 캡션은 겹치지 않는 가장 가까운 앞뒤 사건을 문맥으로 쓰고(식 14, "used for training and production captioning"), WGO-Bench 평가도 인접 사건 문맥입니다. DenseCaptionBench 평가만 앞뒤 2초로 자릅니다(부록 B.2, F.1).
- 코드: `support/plans.py`와 `vendor/pts_input_adapter.py` 모두 BEFORE = [s − 2초, s), AFTER = [e, e + 2초)로 만들고 정책 이름이 `common_real_up_to_2s_each_side`입니다. 인접 사건 문맥을 만드는 경로는 찾지 못했습니다.
- 영향: 공개 코드는 DenseCaptionBench 평가 설정과 같고, 논문이 운영 설정이라고 적은 문맥과 다릅니다. WGO-Bench 수치를 공개 코드로 다시 내려면 문맥 정책을 바꿔야 할 가능성이 있습니다. 저자 확인이 필요합니다.

### D3. 루브릭 입력 프레임 수가 문서마다 다르다
- 부록 G.1과 Rewarder 모델 카드: 카메라마다 1 FPS, 최대 82장. 모델 카드는 루브릭 프롬프트가 최대 32,768토큰이라고 적습니다.
- 부록 C, README, 코드: Flora는 2 FPS, 최대 166장(`RUBRIC_FPS = 2.0`, `RUBRIC_MAX_FRAMES = 166`), 기준선은 1 FPS 최대 83장. 코드의 `--max-model-len` 기본값은 98,304입니다.
- 계산: 셀 최대 131,072픽셀이면 두 장당 128토큰이라 166장 × 카메라 3대는 31,872 시각 토큰이고, 82장이면 15,744토큰입니다. 166장도 32,768토큰 안에 들어갑니다.
- 영향: 학습 입력(1 FPS)과 평가·추론 입력(2 FPS)이 다르게 쓰였는지, 한쪽 서술이 이전 값인지 문서만으로는 알 수 없습니다. 82와 83의 차이도 같은 질문입니다.

### D4. Captioner 가중치가 FP32로 배포된다
- 논문: 추론은 BF16 계산이고 Gated DeltaNet 파라미터와 시간 LoRA만 FP32로 남긴다고 적습니다(부록 B.2).
- 코드·가중치: Captioner는 저장소 전체가 FP32(27,356,728,560개, 109.45 GB)이고, `models.py`는 `dtype=torch.bfloat16`으로 읽은 뒤 `A_log`, `dt_bias`만 FP32로 둡니다. Rewarder는 BF16(55.59 GB)이며 FP32는 A_log, dt_bias, 게이트 정규화 가중치 10,752개뿐입니다(`03` K2).
- 영향: 받는 양이 BF16 저장(약 54.7 GB, 추정)의 두 배입니다. README의 "약 130 GB"는 Captioner 109.45 GB와 TempSeg 경로 19.7 GB의 합(129.2 GB)과 같습니다.

### D5. Captioner와 Rewarder의 MTP 층 수가 다르다
- 논문: 두 모델 모두 Qwen3.5-27B에서 시작했다고만 적습니다.
- 설정: Captioner `mtp_num_hidden_layers = 0`, Rewarder `= 1`. 파라미터 차이 424,699,392개가 MTP 1층의 계산값과 정확히 같습니다(`03` K2).
- 영향: 출력 품질에는 영향이 없을 가능성이 높습니다. Rewarder를 vLLM으로 돌릴 때 MTP로 추측 디코딩을 쓰는지는 코드에서 확인하지 못했습니다.

### D6. 사람 영상 분할의 목표 단위
- 코드: 사람 프로필 `human_16s_4hz`의 `target_granularity`는 `coarse_subtask_run`, 로봇 프로필은 `atomic_event`입니다.
- 논문: 사람과 로봇의 목표 단위 차이를 따로 적지 않습니다. 그림 10 (b)의 과분할 예와 관련이 있을 수 있습니다.

### D7. 운영 처리량의 근거가 코드에 없다
- 논문: 8장 배치의 처리 속도 S = 1.23495 일화/s, 배치 크기 16, 데이터 병렬(부록 D.2).
- 코드: 예시 코드는 영상마다 두 모델을 다시 읽고 창을 하나씩 처리한다고 README가 적습니다. 동적 배칭, 비동기 디코딩, 큐 기반 스케줄링은 사용자 몫으로 남깁니다.
- 영향: 공개 코드로는 S나 하루 20만 시간을 재현할 수 없습니다(`03` V6).

### D8. 실행 요건
- `models.py`의 준비 상태 검사는 CUDA와 GPU 메모리 합 75 GiB 이상("80 GB GPU 또는 검증된 다중 GPU")을 요구합니다. 같은 함수는 `HF_TOKEN` 환경 변수도 봅니다. `FLORA_ENABLE_INFERENCE=1`일 때만 쓰이는 데모용 검사로 보입니다.
- Rewarder는 vLLM과 decord를 쓰고, README는 decord에 arm64 바퀴(wheel)가 없어 x86_64만 검증했다고 적습니다. 루브릭은 GPU 2장(텐서 병렬 2)이 기본입니다.

### D9. 결과 보상의 쓰임
- 논문: RoboRewardBench는 생성한 점수를 그대로 쓰고, 순위는 E[s]로 매깁니다(부록 G.3).
- 코드: 출력에 `score`, `expected_score`, `progress = (E[s] − 1)/4`, 1–5 확률을 함께 적습니다. 주석에 "progress는 성공 확률이 아니다"라고 적혀 있습니다.
- 영향: 논문 수치를 재현하려면 지표마다 어느 값을 썼는지 맞춰야 합니다. 코드와 논문은 같습니다.

### D10. 밀집 보상의 근거 문장
- 논문: 정상이 아닌 연속 구간마다 근거 문장 하나, 이어 붙인 구간은 가장 많이 나온 근거를 씀(부록 G.2).
- 코드: `MAX_RATIONALE_CHARS = 240`으로 근거 길이를 자릅니다. 논문에는 없는 값입니다.

### D11. 처리기 픽셀 범위
- 모델 카드(TempSeg): 단일 카메라 프레임 40,000픽셀, 세 카메라 모자이크 160,000픽셀로 먼저 줄인 뒤 처리기(`min_pixels = 1024`, `max_pixels = 589824`)에 넣습니다.
- 논문: 분할 모델의 해상도 규칙을 적지 않습니다. WGO와 사람 영상의 기준선은 320×240 타일을 4×4로 붙인 접촉 시트를 씁니다(부록 B.2).
- 영향: 기준선과 Flora의 시각 입력 해상도가 다릅니다. 논문도 완전한 시스템 비교라고 적습니다.

### D12. Rewarder revision이 고정되지 않는다
- 코드: `models.json`은 TempSeg와 Captioner의 revision을 고정하지만 Rewarder 명령은 `--revision` 기본값이 없어 `main`을 받습니다(`engine.py`).
- 영향: 저장소 이력에는 2026-11-26에 라이선스를 Apache 2.0으로 바꾸고 TempSeg·Captioner를 해당 revision으로 고정한 커밋(`470991994f`, `b337fb72`)이 있습니다. 나중에 Rewarder 가중치가 바뀌면 같은 명령의 결과가 달라질 수 있습니다. 평가에 쓴 Rewarder revision은 논문에 없습니다.

### D13. 판정자와 평가 모델의 버전
- 논문: DenseCaptionBench 판정자는 GPT-6 Astra(높은 추론, 응답 12,000·20,000토큰), WGO 결합 판정은 Gemini 3.5 Flash(온도 0, 8,192토큰)입니다. API 모델의 가중치 판, 정밀도, 백엔드 설정은 드러나지 않는다고 적습니다(부록 B.2).
- 영향: 같은 판정자를 써도 시점에 따라 점수가 달라질 수 있습니다. 판정 프롬프트는 저장소에 없습니다.

### D14. 내부 벤치마크
- DenseCaptionBench, DenseRewardBench, RubricBench의 데이터와 채점 코드는 2026-12-17 기준 확인하지 못했습니다. 표 3·5의 값은 서술과 표 안 일관성(`03` V1–V3, V7, V8)으로만 볼 수 있습니다.

## 4. 구현할 수 있는지 (이 맥: Apple M4 Pro, 24 GiB 통합 메모리, CUDA 없음)

| 수준 | 판정 | 근거 |
|---|---|---|
| 표·식 재계산, 정적 대조, 창 배치 토이 | 가능(완료) | `03` V1–V11, K1–K3, T1–T5. numpy, scipy, 수 초 |
| 밀집 보상 창 배치·이어 붙이기, 결과 점수 분포, 루브릭 medoid를 내 라벨 도구로 재구현 | 가능 | 규칙이 부록 G와 코드에 모두 있음. 모델 없이 동작하는 부분 |
| 공식 추론 코드 그대로 실행 | 불가 | CUDA와 80 GB GPU 요구(D8), Rewarder는 vLLM·decord(x86_64) |
| TempSeg(9B)를 이 맥에서 돌리기 | 사실상 불가 | BF16 가중치만 18.0 GiB(Qwen3.5-9B)로 24 GiB 메모리에서 영상 토큰·KV 캐시까지 올리기 어려움. 4비트 양자화나 다른 추론 프레임워크로 바꾸면 공개 가중치와 같은 출력인지 따로 확인해야 함. 다운로드 19.7 GB |
| Captioner, Rewarder(27B) | 불가 | BF16 기준 51.7 GiB 이상. Captioner 다운로드 109.45 GB는 이 맥의 남은 디스크(약 90 GB)보다 큼 |
| 논문 벤치마크 재현 | 불가 | 내부 벤치마크 자료를 확인하지 못했고(D14), 판정자 API 호출이 필요함(D13) |

- **노력(추정, 측정 전):** CUDA GPU(H100 80 GB급)가 있으면 공식 예시로 몇 개 영상을 주석하는 데 설치와 다운로드(약 185 GB)를 포함해 하루 안팎입니다. 운영 처리량을 내려면 배칭과 스케줄링을 직접 만들어야 합니다(D7).

## 5. 저자에게 확인하고 싶은 것

1. 하루 20만 시간(GB300 512장)의 측정 조건: 기간, 처리한 라벨 종류, 모델 구성, 부록 D 모형과의 관계.
2. 공개 캡션 코드의 문맥 정책(앞뒤 2초)과 논문의 운영 정책(인접 사건)이 다른 이유, WGO-Bench 수치를 낸 설정(D2).
3. 루브릭 입력의 프레임 수: 학습은 1 FPS·82장, 평가는 2 FPS·166장인지(D3).
4. RubricBench에서 GPT-6 Astra의 응답 실패 1건을 40편 평균에 넣은 방식(`03` V8).
5. "나쁜 행동 F1"의 정의와 DenseRewardBench 실패 라벨의 정밀도(`03` V7).
6. 비용 작업량 가정(창 660개)의 구성(`03` V9)과 평가에 쓴 Rewarder revision(D12).
