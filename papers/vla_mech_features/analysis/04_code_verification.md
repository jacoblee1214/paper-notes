# 04. 논문 ↔ 공식 코드 대조

대상: https://github.com/CWRU-AISM/action-atlas 커밋 `6025c47658d4f63891daf4be66757489db0e0949`(2026-10-01, "neurips-camera-ready" 병합). LICENSE 파일은 Apache-2.0입니다. 얕은 clone에서 코드·설정·README·LICENSE 104개 파일만 받아 정적으로 읽었고 실행·import·설치는 하지 않았습니다. `action_atlas/data/`와 프론트엔드는 받지 않았습니다. Hugging Face 묶음은 파일 목록과 `manifest.jsonl`만 읽었습니다. 논문은 v7 기준이고 확인 날짜는 2026-12-26입니다. 코드 커밋은 v3(2026-10-19)보다 앞섭니다.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `experiments/cross_task_injection.py`, `cross_task_injection_v2.py` | 모델 공통 교차 과제 주입(기록 → 주입), v2는 쌍 양방향과 override 계산 |
| `experiments/hooks.py` | 기록·주입·0 만들기·평균 대체 갈고리, SmolVLA용 잔차 위치 |
| `experiments/model_adapters.py` | 다섯 모델의 층 목록과 롤아웃 |
| `experiments/train_sae.py`, `train_temporal_sae.py` | TopK SAE, T-SAE 학습 |
| `experiments/concept_id.py`, `concept_identification.py` | 개념 점수와 개념-과제 대응표 |
| `experiments/silent_prompt_steering.py`, `prompt_spans.py` | 채움 지시 목표 조종(부록 G) |
| `scripts/displacement_analysis_pi05_oft.py`, `xvla_…`, `smolvla_…`, `displacement_common.py` | override·Wilson 집계 |
| `setup/DATA.md`, `setup/download_data.py` | Hugging Face 자료 받기 |

π0.5 교차 과제 결과를 만든 실행 스크립트("comprehensive_cross_task" 결과 폴더를 만드는 것)와 UR10e 실물 주입기는 저장소에 없습니다. 분석 스크립트가 읽는 결과 파일 경로만 있습니다.

## 2. 대조표

| 항목 | 논문 (v7) | 코드 | 판정 |
|---|---|---|---|
| 주입 위치 | 층 출력(잔차) 전체, SmolVLA는 MLP 출력(부록 D.4) | `ActivationInjectionHook`이 층 출력 텐서를 통째로 바꿈. SmolVLA 층 목록은 `layer.mlp` | 같음 |
| 길이가 다를 때 | 행동 묶음 50개 위치만 덮고 이미지·지시 토큰은 통과(3.2절) | 모양이 다르면 주입하지 않고 `shape_mismatches`만 셈 | 다름 (D9) |
| 원천보다 길 때 | 원천 길이에서 주입 중단 | 기록이 끝나면 통과 | 같음 |
| override | 걸음 단위 Δ_t, tie band τ = 0.05 (식 2) | 회차마다 행동 배열을 펴서 코사인 하나, `cos_src > cos_dst`. 분류는 회차 단위 τ = 0.05 | 단위 다름 (D6) |
| π0.5 데이터 | goal, spatial, object (표 3 비고) | goal(4개 실행, 시드 42·123·456 포함), spatial, libero_10 | 다름 (D7) |
| OFT 코사인 | 행동 코사인 (표 10) | 원천 코사인을 EEF 속도로 계산 | 다름 (D8) |
| SAE 구조 | 묶은 가중치, b_d 빼기, AuxK, 디코더 열 정규화 (식 3–5) | 디코더를 인코더 전치로 **초기화만** 하고 따로 학습, `nn.Linear` 편향, MSE만 | 다름 (D1–D3) |
| SAE 학습 기본값 | 확장 8, k 64, 100 epoch, 배치 4096, 3×10⁻⁴ 코사인 감쇠 (부록 D.1) | 확장 8.0, k 64, 100 epoch, 배치 4096, 3e-4, 학습률 일정 없음, 조기 종료 patience 5, 입력 차원별 표준화 | 대부분 같음 (D3) |
| 개념 점수 | 회차마다 50토큰 최대값, 개념당 100–200회차, Welch 분산 (부록 D.2) | 토큰 표본을 그대로 무작위 추출, 합동 표준편차 √((s₁² + s₂²)/2), 빈도 = 0이 아닌 비율 | 다름 (D4) |
| 개념 정의 | "79 identified concepts" | 스위트마다 과제 문장의 단어를 과제 번호에 손으로 대응 | (D5) |
| 공개 SAE | 521개, k = 64, 4d 또는 8d | manifest 467개, SmolVLA k = 32, 전부 8배 | 다름 (D13) |

## 3. 차이 D1–D14

- **D1. 묶은 가중치.** 논문 식 3–4는 W_d = W_eᵀ입니다. `experiments/train_sae.py`의 `TopKSAE`는 `self.decoder.weight.data = self.encoder.weight.data.T.clone()`으로 시작값만 같게 하고, 두 행렬을 따로 최적화합니다. 학습이 끝나면 묶여 있지 않습니다.
- **D2. AuxK와 디코더 정규화.** 논문 식 5는 재구성 MSE에 AuxK(k_aux = 512, α_aux = 1/32)를 더하고 걸음마다 디코더 열을 단위 길이로 맞춘다고 적습니다. `train_sae.py`의 손실은 `mse_loss(x_hat, batch)` 하나이고 정규화 단계가 없습니다. `train_temporal_sae.py`도 AuxK가 없습니다.
- **D3. 앞 편향과 표준화.** 논문은 z = TopK(W_e(h − b_d))입니다. 코드는 입력을 차원별 평균·표준편차로 표준화한 뒤 편향 있는 `nn.Linear`를 씁니다. 학습률 코사인 감쇠는 코드에 없고, 손실이 5 epoch 동안 줄지 않으면 멈춥니다. 논문의 정규화 MSE와 코드의 설명 분산(1 − 잔차 분산/입력 분산)은 표준화된 공간에서 계산됩니다.
- **D4. 개념 점수의 표본.** 부록 D.2는 회차마다 행동 토큰 50개의 최댓값으로 모은 뒤 회차 단위로 Cohen's d를 계산한다고 적습니다. `concept_id.py`는 토큰 행을 펴서(`reshape(-1, d)`) 과제당 최대 개수까지 무작위로 뽑고 토큰 단위로 평균·표준편차를 냅니다. 같은 회차 안 토큰 50개가 따로 세져 표본 수가 늘어납니다.
- **D5. 개념은 단어 목록입니다.** `concept_identification.py`는 LIBERO-Goal에 put [1,3,4,5,6,7,8], open [0,1], push [2], interact [9], bowl [1,3,4,5,6] 같은 대응표를 둡니다. 한 과제에만 붙은 개념(push, interact, cream_cheese, rack, front, middle)은 그 과제와 나머지 과제를 가르는 특징을 고르게 됩니다. 이 파일의 고유 이름은 55개(LIBERO 네 스위트와 SimplerEnv)이고, 논문의 79는 모델별 목록의 합집합입니다. 표 14(b)가 "LIBERO-10"으로 적은 PUT·OPEN·INTERACT 구성은 이 파일의 LIBERO-Goal 대응표와 같고, LIBERO-10 대응표(put [1–8], open·interact 없음)와는 다릅니다(`03` K5).
- **D6. override 계산 단위.** `cross_task_injection_v2.py`의 `cosine_similarity`는 주입 회차와 기준 회차의 행동 배열을 짧은 쪽 길이로 자르고 펴서 코사인 하나를 냅니다. `override = cos_src > cos_dst`입니다. `displacement_common.classify_behavior`는 회차 코사인 차이에 τ = 0.05를 적용해 원천·목적지·모호로 나눕니다. 따라서 표 3의 tie 조건부 비율은 회차 단위 "원천 / (원천 + 목적지)"로 읽힙니다. 식 2의 걸음 단위 정의와 다릅니다.
- **D7. π0.5 집계 범위.** `displacement_analysis_pi05_oft.py`의 `PI05_CROSS_TASK_DIRS`는 libero_10 두 실행, libero_goal 네 실행(기본, 시드 42·123·456), libero_spatial 한 실행입니다. libero_object는 없습니다. 이 스크립트의 전체 요약(`grand_summary`)은 주입이 있는 모든 조건을 합칩니다. 조건 이름에는 `pali_ALL`, `pali_L0`, `expert_L16_L17`, `expert_L16`과 `own_prompt`, `cross_prompt`가 있습니다. 표 3의 1,968회가 이 전체 요약인지 expert L16/L17 조건만인지는 결과 파일이 저장소에 없어 확인하지 못했습니다(2026-12-26 기준). 4.3절은 expert L16/L17을 기본 설정으로 적습니다.
- **D8. OFT의 코사인.** 같은 스크립트의 OFT 부분은 "OFT data only has cos_to_baseline_b"라고 적고 원천 코사인을 EEF 위치 차분(속도)으로 계산합니다. 원천 기준은 그 과제의 첫 성공 회차입니다. 표 10은 OFT 지표를 "action cosine"으로 적고, 부록 K.1은 EEF 속도라고 적습니다.
- **D9. 길이가 다른 순전파.** 3.2절은 길이가 다르면 행동 묶음 50개 위치만 덮는다고 적습니다. `ActivationInjectionHook`은 기록 텐서와 현재 출력의 모양이 다르면 그 호출을 건너뜁니다. 지시 토큰 수가 과제마다 다른 단일 흐름 모델(OFT, X-VLA)에서 얼마나 건너뛰었는지는 결과의 `shape_mismatches`에 남지만 논문에는 없습니다. 재생 순서는 순전파 호출 번호라서 flow 모델은 denoising 단계별 호출이 그대로 재생됩니다.
- **D10. 시드.** `cross_task_injection_v2.py`는 기준 기록과 주입에 같은 `cfg.seed`(기본 42) 하나를 씁니다. π0.5 어댑터는 `env.reset(seed=seed)`로 환경만 정하고 flow 잡음을 따로 고정하지 않습니다. 부록 O의 "시뮬레이션은 잡음을 맞추지 않았다"와 같습니다.
- **D11. SmolVLA 갈고리.** `SmolVLAAdapter`의 층 목록은 `layer.mlp`이고, `SmolVLAResidualSite`는 목표 조종에서만 잔차를 읽고 씁니다. 교차 과제 주입은 MLP 출력만 바꾸므로 attention 출력과 잔차 통과분은 그대로입니다. 다른 모델의 층 출력 전체 교체와 개입의 크기가 다릅니다(`01` G4).
- **D12. 실물 코드.** UR10e 미세조정, 잡음 재사용 주입기, CoTracker3·DA3 추적 코드는 저장소에 없습니다.
- **D13. 공개 SAE.** Hugging Face `bag100/action-atlas-<모델>`의 `manifest.jsonl`에 적힌 SAE는 467개입니다(π0.5 72, OFT 64, X-VLA 120, SmolVLA 128, GR00T 83). OFT는 평균 풀링이 없고, SmolVLA는 시간 대조가 없고 **k = 32**이고, π0.5는 PaliGemma 평균 풀링이 없고 expert 시간 대조 18개가 있습니다. 모든 행의 확장은 8배입니다. OFT 64개 가운데 42개, π0.5와 GR00T 각 4개에 `weak: true` 표시가 있습니다.
- **D14. 학습 설정의 세 갈래.** 코드 기본값은 부록 D.1과 같습니다. 부록 H.1의 30 epoch, 부록 H.2의 Adam 10⁻³·배치 512는 다른 실행 설정으로 보이지만 어느 표가 어느 설정인지는 코드에 적혀 있지 않습니다.

## 4. 구현할 수 있는지

**판정: 논문의 롤아웃 실험은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 재현할 수 없습니다. 주입·지표·SAE의 작은 판은 CPU에서 바로 만들 수 있고 일부는 이미 했습니다.**

- **이 맥에서 됨 (완료):** 표·본문 재계산 V1–V22, 불일치 K1–K10, toy T1–T4(numpy·scipy·torch CPU, 재계산 수 초, toy 약 57초).
- **이 맥에서 됨 (미실행, 승인 불필요):** 공개된 작은 파일 읽기. 예: Hugging Face `action-atlas-viz` 0.38 GB, π0.5 SAE 묶음의 `concepts/concept_features_pi05.json`. 1 GB 미만이라 받기만 하면 됩니다. 개념 점수 분포와 SAE 품질 칸을 다시 셀 수 있습니다.
- **조건부 (승인 필요):** π0.5 SAE 묶음 8.47 GB와 공식 코드 설치(lerobot·LIBERO 서브모듈, Python 3.12, CUDA용 torch). LIBERO 렌더링이 맥에서 되는지 확인되지 않았습니다. 3B π0.5 추론은 MPS에서 청크당 수 초로 짐작되며(측정 전), 한 스위트 교차 과제 270회는 하루 이상으로 짐작합니다(측정 전).
- **불가:** 다섯 VLA 전체 재현(약 10,000 A100 GPU 시간, 활성 4.3 TB, π0.5 활성 묶음만 2,214.87 GB), UR10e 실물 실험(로봇과 335회 시연 자료), OpenVLA-OFT 7B·GR00T 3B 롤아웃(CUDA 전제).
- **노력 추정 (측정 전):** GPU 한 장(24 GB 이상)이 있으면 π0.5 libero_goal 교차 과제 주입을 공식 스크립트로 한 조건 돌리는 데 설치 포함 2–3일. L16 단독, L8, PaliGemma 경로 비교를 더하면 일주일 안팎.

## 5. 정리

코드는 논문의 주입·집계 절차를 대부분 담고 있고 Wilson 구간 계산(`displacement_common.wilson_ci`)은 표 10·18 값과 맞습니다(`03` V2, V4). SAE 구조(D1–D3), 개념 점수 표본(D4), override 단위(D6), π0.5 데이터 범위(D7), OFT 지표(D8), 공개 SAE 구성(D13)이 논문 서술과 다릅니다. 특히 D6과 D7은 초록의 99.6%를 읽는 단위와 범위에 직접 걸리므로 저자 확인이 필요합니다.
