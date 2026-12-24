# 04. 논문 ↔ 공식 코드 대조

대상 저장소는 https://github.com/chandar-lab/semantic-wm 입니다. 커밋 2fd7618fb5fefa3045f137387a17868688329016(2026-08-07)이고 라이선스는 MIT(LICENSE)입니다. 얕은 clone(1 MB 넘는 blob 제외)으로 받아 정적으로만 읽었고 실행·import·설치는 하지 않았습니다. 파일은 50개이고 모두 코드·설정·README·LICENSE입니다. 기본값은 argparse 기본값이고, 논문 실험에 쓴 실행 명령이나 설정 파일은 저장소에 없습니다. 그래서 아래 "다름"은 "저장소 기본값이 논문 서술과 다름"이라는 뜻이고, 논문 실험이 그 값을 썼다는 뜻이 아닙니다.

## 1. 저장소에 있는 것과 없는 것

| 논문 구성 | 저장소 | 위치 |
|---|---|---|
| DiT 학습(흐름 정합, 시간 이동, 맥락 증강, EMA, 코사인) | 있음 | `src/launch.py`, `src/training/train.py`, `src/training/diffusion.py`, `src/models/model.py` |
| S-VAE 어댑터 + 픽셀 디코더 학습 | 있음 | `src/launch_adapter.py`, `src/training/train_adapter.py`, `src/models/adapters.py`, `src/models/pixel_decoder.py` |
| 인코더 래퍼(SD3 VAE, VA-VAE, Cosmos, V-JEPA 2.1, Web-DINO, SigLIP 2, Qwen2.5-VL, DINOv2 RAE) | 있음 | `src/models/encoders/` |
| PSNR·SSIM·LPIPS·FID·FVD, PCK, CEM 제어성 | 있음 | `src/evaluation/metrics.py`, `fvd.py`, `pck.py`, `controllability.py`, `evaluate.py` |
| SOAR 성공 탐침 | 있음 | `src/evaluation/probe.py`, `train_probe.py`, `src/data/probe_dataset.py` |
| IDM | 모델 정의만 | `src/evaluation/idm.py`(학습·Pearson 평가 코드 없음) |
| OpenVLA-in-the-loop, VLM 판정, 합의 SR, Borda, 채점표 | 저장소에 없음 | – |
| OOD 방해물 이미지 편집, OOD 지시문 생성 | 저장소에 없음 | – |
| WorldArena 지표(이미지·미적 품질, JEPA 유사도, 깊이, 동적 정도, 흐름 점수) | 저장소에 없음 | – |
| 부트스트랩·부호 뒤집기 검정(표 12), GFLOPs 계산(표 4), CCA 그림(그림 2, 10) | 저장소에 없음 | – |
| 실험별 실행 설정 | 저장소에 없음 | README에 예시 명령만 |

## 2. 차이 D1–D15

| 번호 | 항목 | 논문 | 저장소 | 영향 |
|---|---|---|---|---|
| D1 | 학습 목적 기본값 | 흐름 정합(부록 B.2) | `--objective` 기본 `ddpm`. README 예시는 `flow_matching` | 실행 시 명시 필요 |
| D2 | 워밍업 | 3 epoch, 100 epoch(부록 B.2). 표 6은 DiT-L 80 | `--warmup_epochs` 기본 1, `--num_epochs` 100. 선형 워밍업 시작 배율 1e-3, 코사인 하한 0.7배, AdamW (0.9, 0.99), ε 1e-8, 감쇠 2e-3, 클리핑 1.0, EMA 0.9995는 논문과 같음 | 워밍업 길이 |
| D3 | 시간 표집 | τ ∼ p(τ) (분포 미기재), 식 (8) 이동 | 절단 로짓 정규(μ 0, σ 1) 뒤 이동 γ = √((256/p²)·d/4096). `encoder_type == "vae"`면 이동 없음 | 논문에 분포가 없음 |
| D4 | 맥락 증강 σ_h | 식 (7), σ_h 값 없음 | σ_h = 0.3 × N(0, 1) (표본·맥락 프레임마다, 부호도 무작위), (z + σ_h η)/√(1 + σ_h²) | 논문에 값이 없음 |
| D5 | 행동 | 7차원(위치 3, 회전 3, 그리퍼) | `--action_dim` 기본 10. 데이터 변환이 world_vector 3 + rotation_delta 3 + gripper 1 + terminate_episode 원핫 3을 [−1, 1]로 재척도. 학습 중 10% 확률로 행동을 null 행동(마지막 차원 1)으로 바꿈(`action_dropout_prob` 0.1), `cfg` 기본 1.0 | 행동 차원·행동 드롭아웃이 논문에 없음 |
| D6 | 넓은 DDT 헤드 | 네이티브 의미 행만(표 4) | `--wide_head` 기본 True | 실행 시 끄는지 확인 필요. 표 4 파라미터(96 행 910.1M = VAE 910.0M)는 논문 서술과 맞음 |
| D7 | CEM 설정 | 후보 400, 엘리트 50, 반복 5, 창 100, 맥락 잠재 둘, k = 1·4 공동 롤아웃(부록 C.1 A) | 후보 256, 엘리트 25(launch_eval 기본), 반복 5, `num_eval_samples` 2048쌍. `generate_single_step_batched`는 맥락 프레임 하나와 목표 하나만 씀. k > 1 공동 롤아웃 코드 없음 | k = 4 CEM(표 1)의 재현 경로가 저장소에 없음 |
| D8 | CEM 탐색 분포와 오차 | 초기 표준편차 = 행동 범위의 1/4, 오차 = 탐색 차원 S의 L2를 k로 평균 | σ = (high − low)/4이고 high/low는 ±2로 고정(명령줄 인자 없음)이라 σ = 1.0입니다. 데이터는 [−1, 1]이므로 실제 범위의 1/2입니다. 오차는 10차원 전체의 L2이고, 탐색하지 않은 3차원은 참 값으로 채워 0이 됩니다. 탐색 차원 0–6에 그리퍼 이진 차원이 들어가 연속값으로 탐색합니다 | CEM 오차의 척도가 설정에 좌우됨 |
| D9 | PCK coverage | "생성 영상에서 보이는 점의 비율"(부록 C.2 B) | coverage = 정답 영상과 생성 영상 둘 다에서 보이는 점의 비율. 따로 PCK@{5, 10, 20, 40} 픽셀도 계산 | 표 1(0.70–0.74)과 표 8(0.54–0.58)의 같은 이름 다른 값(`03` V10)이 서로 다른 집계일 가능성 |
| D10 | 평가 진입점 | – | `src/launch_eval.py`가 `MODEL_PRESETS`를 쓰지만(45, 200행) 파일 안에 정의나 import가 보이지 않음(정의된 것은 `DIT_MODEL_PRESETS`). `src/launch_probe.py`는 이를 `launch_eval`에서 import함. README 예시 `--model_preset DiT-S_WEBSSL_WIDE`의 프리셋 목록도 저장소에서 찾지 못함 | 정적으로 읽은 범위의 관찰. 실행해 확인하지 않음 |
| D11 | README 예시 | 어댑터 200 epoch, DiT S/B/L | 어댑터 `--num_epochs 50`, DiT `--dit_size XL`(XL은 논문에 없음) | 예시 명령으로는 논문 설정이 나오지 않음 |
| D12 | 어댑터 손실 | λ_spec 0.01, λ_LPIPS = λ_SSIM = 0.5, λ_KL 1e-4(20% 워밍업), λ_cos 1, λ_pix 1(부록 B.3) | `spectral_weight` 기본 0, `use_lpips` False·`lpips_weight` 0.1, `use_ssim` False·`ssim_weight` 0.5. KL·cos·pix·워밍업은 같음 | 기본값으로는 FFT·LPIPS·SSIM 항이 꺼짐 |
| D13 | 성공 탐침 | 균형 정확도로 체크포인트 선택, AUC 동률 해소, 지시문 불일치 음성 섞기, SigLIP 2 문장 토큰 교차 주의, 4 × 4 초패치, 인코더 잠재(부록 B.7) | 일반 정확도(`(preds == labels).mean()`), 시험 정확도가 가장 높은 epoch를 저장. `probe_dataset.py`에 불일치 음성 생성 없음. `train_probe.py`에서 문장 입력 경로를 찾지 못함. 기본 `probe_type` temporal, `pool_mode` mean, `feature_space` adapter | 시험 집합으로 고른 체크포인트는 시험 정확도를 높게 잡음. 1 : 2 불균형에서 일반 정확도의 다수 클래스 기준선은 0.667(`03` V11) |
| D14 | 인코더 입력 | 256 × 256, SigLIP 2 "ViT-L"(그림 1) | SigLIP 2는 `google/siglip2-so400m-patch14-224`, Web-DINO는 `facebook/webssl-dino300m-full2b-224`로 224 입력·패치 14 → 16 × 16. V-JEPA 2.1은 256 입력·패치 16 | SigLIP 2 크기 표기(So400m 대 ViT-L). 표 4의 427.7M은 So400m과 맞음 |
| D15 | 공개 체크포인트 | 표 1–3의 DiT-S·B·L, 네이티브·96 행 | Hugging Face에 DiT-S만 여섯(재구성 셋, 의미 셋은 96 어댑터 행), 어댑터 셋과 다중 시점 어댑터 둘. 네이티브 차원 DiT와 DiT-B·L은 없음. VA-VAE 파일 이름이 `DiT-S_D16.pt`(VA-VAE는 D = 32) | 네이티브 의미 행(V-JEPA 2.1 0.344 등)과 DiT-L 결과는 공개 가중치로 확인할 수 없음 |

같은 것: DiT 크기 S·B·L 표(launch.py 158행 = 표 5), 흐름 정합 손실을 미래 프레임에만 적용, 맥락 시각 0, 시간 이동 식, 오일러 10걸음, CEM의 창별 고정 잡음과 참 행동 초기화, 어댑터의 3블록·12헤드·FFN 3072, PCK 16 × 16 격자.

## 3. 주장 판정 C1–C10

| 번호 | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | 고정 프로토콜에서 인코더만 바꿈(§3.1) | 부분 지지 | DiT·데이터·최적화는 같음. 디코더(의미 계열만 Bridge에서 학습)와 크기별 비교 집합(12, 4, 8개), 넓은 헤드가 다름(`01` §2.2, D6) |
| C2 | 의미 잠재가 정책에서 앞섬(§4.1) | DiT-S 지지, DiT-L 반대 | DiT-S 18개 지표 모두 의미 계열 최고. DiT-L 합의 SR·OOD·채점표는 재구성 계열 최고(`03` V9) |
| C3 | V-JEPA 2.1이 정책 전체 최강(초록) | 부분 지지 | DiT-S Borda·CEM k = 4 1위. 합의 SR은 의미 인코더 사이에서 시행 수로 구분 안 됨. DiT-L은 Cosmos 1위(V7) |
| C4 | 모든 모델 크기에서(초록) | 잠재·CEM 지지, 정책 반대 | V9 |
| C5 | 시각 충실도만으로는 선택 불가(초록, 핵심 요약) | 조건부 | DiT-S 시각–정책 Spearman 0.83. DiT-L에서만 갈라짐(V8). toy는 기제가 가능함을 보임(T1) |
| C6 | 의미 계열 상한 간격이 작음(핵심 요약) | 계산은 맞음, 해석은 조건부 | 간격 차의 대부분이 상한 차이(V10, T2) |
| C7 | 다중 시점에서 의미 계열이 행동 복원 이점 유지(핵심 요약) | 표와 다름 | 다중 시점 CEM은 VAE 0.047, Cosmos 0.050이 최저(V12) |
| C8 | 계열 차이가 통계적으로 지지됨(부록 D.3) | VLA·OOD 차 재현, CEM 차와 OOD 두 칸 다름 | V6. ±와 부트스트랩 폭은 시행 독립 수준(V5) |
| C9 | 20 에피소드 × 8 = 80 시행(부록 C.1) | 표 값과 다름 | 값은 k/160(V1) |
| C10 | Borda = 두 평가자 순위 합(부록 C.1) | 표 값과 다름 | 정의상 최댓값 초과(V3) |

## 4. 구현할 수 있는지

**논문 수치의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 할 수 없습니다. 표 재계산, 정적 코드 대조, CPU toy는 끝냈고, 공개 DiT-S 체크포인트로 CEM 한 걸음 제어성을 작게 재는 일은 승인과 포팅을 거치면 시도할 수 있습니다.**

- **가능(완료):** 표 1–16 재계산과 검정(시행 수 격자, Borda 범위, Wilson·Fisher·Holm, 과제 군집 설계효과, 축별 순위 상관), 공식 코드 정적 대조, toy(재구성 잠재 대 불변 잠재). numpy·scipy·torch, CPU 합계 약 100초.
- **조건부(승인):**
  - Hugging Face 체크포인트 약 19.6 GB(DiT-S 하나 1.0–1.2 GB, 어댑터 하나 2.6–2.7 GB)와 Bridge V2 일부 에피소드가 필요합니다.
  - 인코더 가중치(V-JEPA 2.1 ViT-L, SigLIP 2 So400m, Web-DINO 300M, SD3 VAE, Cosmos)도 받아야 합니다.
  - 평가 코드는 `torch.autocast(device_type="cuda")`를 쓰므로 CPU·MPS 포팅이 필요하고, D10의 진입점 문제가 있으면 손봐야 합니다.
  - 노력 추정은 포팅과 한 걸음 CEM 측정 3–5일(측정 전)입니다. 논문의 400 후보 × 5 반복 × 10 오일러 걸음 × 100 창을 CPU에서 돌리는 시간은 측정하지 않았습니다.
- **불가:**
  - DiT 학습: 4 × H100에서 S 6–7시간, L 약 34시간, 어댑터 약 55시간.
  - VLA-in-the-loop: OpenVLA-7B와 VLM 판정 14B·27B가 필요하고 코드가 저장소에 없음.
  - OOD 방해물 생성: 상용 이미지 편집 모델이 필요함.
  - WorldArena 지표, 네이티브 차원·DiT-B·L 결과: 체크포인트가 공개 가중치에 없음.
  - 다중 시점 미세조정.
