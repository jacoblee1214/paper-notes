# 04. 논문 ↔ 공식 코드 대조

대상: 공식 저장소 `LUOyk1999/SimVLA`(Apache-2.0, 2026-12-05 확인). 얕은 clone을 정적으로만 읽었습니다. 실행, import, 설치, 가중치·데이터 다운로드는 하지 않았습니다. 이 저장소의 복원: `git clone --depth 1 https://github.com/LUOyk1999/SimVLA repo && git -C repo checkout 0bf12c7209c13aa31bab7957d4f9bd2acd703539`.

## 1. 저장소 개요

| 항목 | 내용 |
|---|---|
| 커밋 | `0bf12c7209c13aa31bab7957d4f9bd2acd703539` (2026-12-03, "Update title and description in README"), 이력 17커밋, 첫 공개 2026-02-25 |
| 라이선스 | Apache-2.0 |
| 별 / 포크 | 151 / 21 (2026-12-05) |
| 구성 | `train_smolvlm.py`(학습), `train_smolvlm_{large,small}.sh`, `models/`(VLA 모델, 행동 헤드, 행동 공간, 프로세서), `datasets/`(LIBERO HDF5 로더), `compute_libero_norm_stats.py`, `create_libero_meta.py`, `norm_stats/libero_norm.json`, `datasets/metas/libero_train.json`, `evaluation/libero/`(서버·클라이언트·병렬 평가 스크립트) |
| 범위 | **LIBERO와 SmolVLM-500M만**. CALVIN, SimplerEnv, LIBERO-PRO, BEHAVIOR-1K, 실로봇 코드는 없음 |
| 체크포인트 | Hugging Face `YuankaiLuo/SimVLA-LIBERO`: `model.safetensors` 3,245,529,028 바이트(fp32, 약 811M 매개변수), `state.json`의 `global_step` = 150000, 설정(`hidden 1024, depth 24, heads 16, num_actions 10, image_size 384, use_adaln false`) |
| 의존성 | `requirements.txt`는 `num2words`, `flash-attn>=2.5.0`. 설치 안내는 CUDA 12.4 torch, flash-attn 2.5.6, transformers ≥ 4.57 |
| 평가 환경 | LIBERO(python 3.8, torch 1.11 cu113) + openpi-client(WebSocket) |

## 2. 일치하는 것

| 항목 | 논문 | 코드 | 위치 |
|---|---|---|---|
| 목표 | 속도 `ε − x`, `x_t = tε + (1−t)x` | `u_t = noise − actions`, `x_t = t·noise + (1−t)·actions` | `modeling_smolvlm_vla.py` forward |
| 시간 샘플링 | Beta(1.5, 1), [0.001, 1] (표 9) | `Beta(1.5, 1) × 0.999 + 0.001` | 같음 |
| 손실 | 제곱 오차(식 L) | 전체 차원 MSE 평균 | 같음, `action_hub.py` |
| 추론 | Euler 10스텝 | `dt = −1/steps`, 10스텝, 노이즈에서 시작 | `generate_actions` |
| 최적화기 | AdamW, β (0.9, 0.95), 가중치 감쇠 0 | 같음 | `train_smolvlm.py` |
| VLM 학습률 배수 | 0.1 (LIBERO) | `--learning_coef 0.1`, VLM 그룹만 `lr × 0.1` | 같음 |
| 큰 헤드 설정 | {1024, 24, 16}, 약 300M | 같음. 체크포인트 크기에서 구조 식으로 센 헤드 303.5M | `train_smolvlm_large.sh` |
| 배치 | 64 × 4 GPU = 256 | `BATCH_SIZE=64`, `--num_processes=4` | 같음 |
| 정밀도 | bf16 | `accelerate --mixed_precision bf16` | 같음 |
| 행동 청크 길이 | H = 10 (LIBERO) | `NUM_ACTIONS=10` | 같음 |
| 헤드 구조 | self-attention만, 토큰 연결 | `[행동 토큰, 사영된 VLM 토큰]` 연결, 사전 LN Transformer 블록 | `transformer_smolvlm.py` |
| 이미지 두 시점 | agentview + wrist | `image_mask = [T, T, F]` | `libero_hdf5.py` |
| 공개 체크포인트 스텝 | 150K | `state.json` global_step 150000 | HF 메타데이터 |

## 3. 차이와 빈칸 (D1–D17)

### D1. 학습 데이터에 LIBERO-90이 들어 있습니다

- 논문 §4.1은 "네 표준 LIBERO 데이터셋(Spatial, Object, Goal, Long)의 합집합"으로 하나의 정책을 학습한다고 씁니다(스위트당 10 과제 × 50 시연 = 2,000 시연).
- 공개 저장소의 **`datasets/metas/libero_train.json`은 130개 파일(libero_90 90개 + libero_10/goal/object/spatial 각 10개), `norm_stats/libero_norm.json`의 메타데이터는 `subsets` 5개와 `num_demos` 6,500, `num_steps` 1,007,618**입니다. 6,500 = 4,500(LIBERO-90) + 2,000. 두 파일이 모두 저장소에 있어 `train_smolvlm_*.sh`의 "없으면 만든다" 단계는 건너뛰고 이 5개 부분집합 메타로 학습합니다. 스크립트가 직접 만드는 경로도 `libero_90`을 포함합니다.
- README의 명령(`create_libero_meta.py`, `compute_libero_norm_stats.py`)과 두 스크립트의 기본값은 libero_90을 뺀 4개입니다. 즉 저장소 안에서도 README(4개)와 학습 스크립트·동봉 파일(5개)이 다릅니다.
- 영향: 동봉 메타 기준으로 시연의 약 69%(4,500/6,500)와 과제 파일의 약 69%(90/130)가 평가 스위트 밖의 LIBERO-90입니다. 논문의 수치가 어느 쪽 데이터로 학습한 것인지는 코드만으로는 알 수 없습니다. "추가 대규모 로봇 데이터 VLA 사전학습 없음"이라는 서술과는 별개로, 학습 데이터 구성 서술(§4.1)과의 차이입니다.

### D2. 반복 횟수와 체크포인트 간격

- 표 9: LIBERO 150K 스텝. 코드: `ITERS=200000`, `SAVE_INTERVAL=10000`(학습 스크립트 기본값 `--iters 1000000`). README는 평가에 `ckpt-150000`을 씁니다. 공개 체크포인트도 150000입니다. 150K는 200K 학습의 중간 체크포인트라는 뜻입니다.
- 코사인 스케줄(`--use_cosine_decay`)을 켜면 감쇠 길이가 `args.iters`(= 200,000)로 정해져, 150K 체크포인트는 최저 학습률에 도달하기 전의 값입니다. 코사인 행이 150K를 쓴 것인지는 논문에서 알 수 없습니다.
- 체크포인트 선택: 선택 코드(검증, 최고 체크포인트 저장)는 저장소에 없고, 부록 H.3은 표의 값이 "최고 체크포인트"라고 씁니다(`03` V6, K1).

### D3. 이미지 해상도와 학습·평가 전처리

- 표 9: 이미지 크기 LIBERO 128×128, 나머지 224×224. 코드: 학습 스크립트가 `--image_size 384`(주석 "SmolVLM requirement"), 설정 기본값 384.
- 학습 경로(`dataset_smolvlm.py`): 원본 HDF5 프레임(로더 주석 기준 128×128, 180° 회전)을 `Resize((384,384), BICUBIC, antialias)` → `ColorJitter(0.2, 0.2, 0.2, 0)` → ImageNet 정규화.
- 평가 경로: 환경 렌더 256×256 → 클라이언트에서 `resize_with_pad(…, 224)` → 서버에서 `Resize((384,384))`(기본 보간, 지터 없음) → 같은 정규화. 학습은 128에서 키운 이미지, 평가는 256에서 224로 줄였다가 384로 키운 이미지입니다. 시점별 해상도와 보간이 다릅니다. 학습 데이터가 128이라는 가정은 로더 주석에서 읽은 것입니다(데이터를 받지 않아 확인 못 함).
- 논문 표 9의 "Image resize"가 VLM 입력 해상도인지 데이터 해상도인지는 서술이 없습니다. SmolVLM-500M의 이미지당 토큰 수는 384 px에서 36개(패치 16, 픽셀 셔플 4)로 계산됩니다(우리 계산, 모델 구성은 확인 안 함).

### D4. 학습 첫 1,000 스텝은 VLM과 헤드 본체가 얼어 있습니다

- `train_smolvlm.py`의 `update_group_lrs`: `step < freeze_steps(=1000)`이면 VLM 그룹과 `transformer_core` 그룹의 학습률이 0이고 행동 입출력 층(`action_encoder`, `action_decoder`/`final_layer`)만 기본 학습률로 학습합니다.
- 논문 §3.1: "VLM은 기본적으로 얼리지 않는다(선택적으로 짧은 웜업)". 표 9의 "웜업 0"은 이 동결 구간과 별개입니다. 동결 구간은 논문에 없고, 웜업 절제(`warmup 1000`)와 겹칩니다.

### D5. 웜업과 스케줄러가 코드에서는 분리되지 않습니다

- `update_group_lrs`는 `--use_cosine_decay`가 켜졌을 때만 `linear_warmup_cosine`을 부릅니다. 꺼져 있으면 `--warmup_steps`는 무시되고 학습률이 상수입니다.
- 그래서 표 7, 12, 13의 "웜업 1000, 스케줄러 없음" 행과 표 9의 WidowX·Google Robot 설정("웜업 2000, 스케줄러 없음")은 공개 스크립트의 인자만으로는 상수 학습률과 같습니다. 코사인을 켜면 웜업과 코사인이 함께 켜집니다(코사인은 최저 0.1배까지 감쇠, `--min_lr_ratio 0.1`). 논문은 이 두 노브를 독립적으로 바꾼 것으로 서술합니다. 비공개 코드가 다를 수 있습니다.

### D6. "셔플"은 스위치가 아니고 배치는 대부분 한 시연에서 만들어집니다

- 코드에 셔플 끔 스위치가 없습니다. `training=True`일 때 (a) 과제 파일 순서, (b) 파일 안의 시연 순서, (c) 시연 안의 시작 인덱스 순서를 모두 `random.shuffle`합니다. 끄려면 코드를 고쳐야 합니다.
- `IterableDataset`이고 `DataLoader(num_workers=4)`이므로 워커 하나가 자기 스트림에서 배치 64개를 순서대로 채웁니다. LIBERO 시연의 평균 길이는 동봉 메타의 1,007,618 스텝 / 6,500 시연 ≈ 155 스텝(시작 인덱스는 끝 10개를 뺀 약 145개)입니다. 그래서 한 배치의 64 샘플은 대개 **한 시연(많아야 두 시연)** 에서 나옵니다(정적 읽기에서 따라 나온 결과이고 실행해 확인하지 않았습니다). GPU 4장 × 배치 64의 "전역 배치 256"은 서로 다른 시연 몇 개(약 4–8개)로 이뤄진 셈입니다.
- 논문 §3.3의 "trajectory shuffling"은 시연 단위 셔플로 읽히지만, 코드는 시연 안의 프레임까지 섞습니다. 셔플 끔이 "프레임을 순서대로 한 시연에서 64개씩"이면, 표 7의 5.0%는 셔플 자체보다 배치 구성 변화를 포함한 값입니다. 절제를 어떤 코드로 돌렸는지는 알 수 없습니다.

### D7. 행동 정규화: z-점수가 기본이고 분위수는 꺼져 있습니다

- 논문 §4.1: "차원별 통계(평균/표준편차, 강건 분위수 추정)로 정규화". 코드: 통계 파일에 `mean/std/q01/q99`가 모두 있지만 `LiberoJointActionSpace(use_quantile_norm=False)`가 기본이고 `build_action_space` 호출에서 바꾸지 않습니다. 실제 정규화는 `(x − mean)/(std + 1e-6)`입니다.
- 그리퍼 차원(행동 7번째, 상태 마지막 2개)도 같은 z-점수를 씁니다. 분위수 통계는 최대 100,000개의 무작위 표본으로 만듭니다(`compute_libero_norm_stats.py`).
- "정규화 끔"은 `--norm_stats_path`를 주지 않으면 행동 공간이 항등이 되어 구현됩니다. 평가 서버에도 같은 설정이 필요합니다(`--norm_stats`).

### D8. 절제 변형 일부가 저장소에 없습니다

| 표 7의 행 | 저장소 |
|---|---|
| 교차 어텐션 주입 | 없음 (`use_adaln`은 AdaLN만) |
| DDPM 확산, MSE 회귀, 자기회귀(표 19) 목적함수 | 없음 (flow matching만) |
| Florence-2, Qwen3-VL-2B 백본 | 없음 (SmolVLM만; 주석에 "FlorenceVLA"가 언급됨) |
| 셔플 끔, 웜업 단독 | D5, D6 |
| 이진화한 LR·H·정규화·헤드 크기·AdaLN | 있음(인자 또는 스크립트 수정) |

- **AdaLN 변형의 구현**: `use_adaln=True`이면 VLM 토큰 시퀀스를 `mean(dim=1)`로 한 벡터로 줄여 시간·고유 감각 임베딩과 더한 조건 `c`를 AdaLN에 넣습니다. VLM 토큰이 어텐션 시퀀스에서 빠지고 평균 한 벡터만 남습니다. 표 7의 "조건부 AdaLN" 행은 주입 방식뿐 아니라 VLM 정보 통로의 크기(토큰 수십 개 대 한 벡터)가 함께 바뀐 비교입니다. 논문은 "information injection"으로만 서술합니다.

### D9. 행동 헤드와 VLM 특징의 세부 사항(논문에 없음)

- **VLM 특징**: `forward_vlm_efficient`는 SigLIP 비전 모델 → 커넥터 → 이미지 토큰을 언어 모델 입력에 **[이미지 토큰들, 언어 토큰]** 순서로 붙여(채팅 템플릿과 특수 토큰 없음) `text_model`을 한 번 통과시킨 마지막 은닉 상태를 씁니다. 언어 모델이 인과 마스크를 쓴다면 이미지 위치의 은닉 상태는 언어를 볼 수 없고, 언어 위치만 이미지를 봅니다(모델 구현을 읽지 않고 일반적인 구성에서 추론한 것이라 가정으로 표시). 언어는 `max_length=50`으로 패딩하고 패딩 토큰도 어텐션 마스크 1입니다.
- **헤드**: 사전 LN, 어텐션 dropout 0.1과 MLP dropout 0.1, 학습 가능한 위치 임베딩 512, 시간 임베딩 `max_period = 100`의 사인 임베딩 32차원, 입력은 `[행동, 고유 감각, 시간]`을 행동 토큰마다 이어붙여 선형 층 하나로 사영(그림 2의 "state 토큰 하나"와 구조가 다름). 행동 위치만 디코드합니다. 전체 시퀀스는 `max_len_seq = 512` 안에 들어가야 합니다(이미지 2장 72토큰 + 언어 50 + 행동 10 = 132, 우리 계산).
- 논문 §3.2의 "broadcasted proprioceptive state embedding, timestep embedding, and action-query tokens"와 구조상 같은 정보이지만 토큰 구성이 다릅니다.

### D10. 학습 목표의 행동 청크가 한 스텝 어긋나 있습니다

- 논문 §3.1: `A_t = [a_t, …, a_{t+H−1}]`. 코드(`libero_hdf5.py`와 `utils.action_slice`): 한 샘플은 `chunk[i] = actions[min(idx + i, T − 1)]`, `i = 0..H`(H+1개)로 만든 뒤 `abs_traj[1:]`를 목표로 씁니다. 따라서 **관측 idx에 대한 목표는 `actions[idx+1 … idx+H]`** 이고 `actions[idx]`는 쓰이지 않습니다.
- 평가 클라이언트는 예측 청크의 앞 5개를 그대로 순서대로 실행합니다. 학습과 평가가 같은 규약이라 일관되어 있지만 논문의 정의와는 한 스텝 다릅니다. 이 어긋남이 성능에 미치는 영향은 알 수 없습니다(실행하지 않음).
- 시작 인덱스는 `range(max(0, T − num_actions))`라서 시연 끝 10스텝은 시작점으로 쓰이지 않습니다.

### D11. 평가 클라이언트의 세부 사항

- `replan_steps = 5`: 서버가 10개를 반환하지만 앞 5개만 실행하고 다시 계획합니다(논문은 receding horizon이라고만 씀). H = 20, 30 절제에도 같은 5를 쓰는지는 코드에 인자가 하나뿐이라 알 수 없습니다.
- 서버의 `CONFIG["action_horizon"] = 10`이 `generate_actions`의 Euler 스텝 수(`steps`)로도 쓰입니다. 청크 길이와 적분 스텝이 같은 상수입니다. H를 바꾸는 절제에서 이 상수를 같이 바꾸면 적분 스텝도 바뀝니다.
- 시행: 과제당 `--num_trials 50`, 시드 7, 초기 상태 `initial_states[ep % len]`, 대기 10스텝(더미 행동), 최대 스텝 800/800/800/900(Spatial/Object/Goal/10). 과제를 마지막 번호부터 평가합니다.
- 예외 처리: 롤아웃 중 예외가 나면 에피소드를 실패로 세고 `break`합니다. 서버의 추론 오류는 0 행동을 반환합니다. 오류 횟수는 집계되지 않습니다.
- 병렬 평가 스크립트는 GPU 4장에 네 스위트를 나눕니다. 결과 요약은 `grep "Success Rate|Average"`입니다(클라이언트는 "Total success rate"를 출력하므로 이 요약 줄은 일치하지 않을 수 있음).

### D12. 작은 헤드 스크립트의 학습률

`train_smolvlm_small.sh`는 `LEARNING_RATE=1e-4`이고 큰 헤드 스크립트는 2e-4입니다. 논문 부록 H.1 마지막 단락은 표 7의 작은 헤드 행이 큰 헤드의 기본 하이퍼파라미터(lr 2×10⁻⁴)를 그대로 쓴다고 밝힙니다. 그 행의 평균은 98.0(표 15 기본 행)이고 `lr 1×10⁻⁴`로 바꾼 행은 97.8입니다. 공개 작은 헤드 스크립트의 설정은 후자(표 15의 lr 1×10⁻⁴ 행)에 해당합니다.

### D13. 논문에 없는 설정

- 기울기 클리핑 1.0(`--max_grad_norm 1.0`), `find_unused_parameters=True`, GPU 번호 하드코딩(`CUDA_VISIBLE_DEVICES=4,5,6,7`/`0,1,2,3`), 시드 `seed + process_index`, 이미지 색상 지터(밝기·대비·채도 0.2), 언어 증강 맵(`lang_aug_map`, 동봉 메타에는 없음).
- 시드 인자는 `--seed`(기본 0)입니다. 워커 시드는 `torch.initial_seed()`에서 파생됩니다.

### D14. 정밀도와 메모리 (표 1)

`SmolVLMVLA`는 VLM을 `torch_dtype=torch.float32`로 불러 학습합니다("training stability"). 학습은 accelerate bf16 혼합 정밀도이고 DDP로 GPU마다 전체 모델을 복제합니다. 811M 매개변수에서 fp32 가중치·기울기·AdamW 상태만 합쳐 약 13.0 GB(`03` V10)이므로 표 1의 9.3 GB는 이 설정으로는 설명되지 않습니다. 표 1의 측정이 다른 설정에서 이뤄졌는지 확인이 필요합니다.

### D15. 공개 범위

| 항목 | 논문 | 저장소 |
|---|---|---|
| LIBERO 학습·평가 | 표 2, 7 | 있음(위 D1–D13) |
| LIBERO-PRO 평가 | 표 3 | 없음 |
| CALVIN, SimplerEnv(WidowX, Google Robot) | 표 4–6, 11–13 | 없음 |
| BEHAVIOR-1K | 표 14 | 없음 |
| Galaxea 500시간 학습, 실로봇 | §4, 부록 B–C | 없음(데이터는 외부 공개 데이터셋) |
| 세 시드 결과, 다른 기준점 | 표 15–25 | 없음 |
| 평가 코드의 체크포인트 선택 | 부록 H.3 | 없음 |

### D16. 데이터 로더가 읽기 오류를 건너뜁니다

`SmolVLMDataReader._iter_one_dataset`의 `except Exception: continue`는 읽기 오류가 난 파일 전체를 조용히 건너뜁니다. 건너뛴 파일 수는 기록되지 않습니다. 또 데이터 끝에서 스스로를 재귀 호출해 무한히 반복합니다(에포크 경계가 없음).

### D17. 평가와 학습 사이의 상태 입력

평가는 `robot0_eef_quat`에서 axis-angle을 계산하고 학습은 HDF5의 오일러 `ee_ori`를 `scipy`로 axis-angle로 바꿉니다. 두 경로 모두 robosuite와 같은 식이라고 주석이 쓰지만, 오일러 `xyz`와 쿼터니언 사이 변환의 일치는 코드만으로는 확인되지 않습니다(축각 표현은 각도가 π 근처에서 불연속).

## 4. 구현 가능성 (이 맥: Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음)

### 4.1 판정

**논문의 LIBERO 수치를 이 맥에서 재현하는 것은 불가능합니다. 코드를 정적으로 읽는 것은 끝냈고, 행동 헤드 단독 토이는 새 설치 없이 구현할 수 있습니다.**

| 경로 | 이 맥에서 | 근거 |
|---|---|---|
| 공식 학습(150K 스텝, 배치 256) | **불가** | 한 샘플의 학습 연산이 약 1.15 TFLOP, 총 약 44 EFLOP입니다. 유효 3–6 TFLOPS(가정)면 85–170일입니다(`03` V12). 메모리는 fp32 가중치·기울기·AdamW만 13 GB입니다(`03` V10) |
| LIBERO 평가 | **불가에 가까움** | LIBERO 환경은 python 3.8, torch 1.11 cu113와 robosuite/MuJoCo 렌더링을 요구하고(저장소 `evaluation/libero/README.md`), flash-attn이 요구사항에 있어 macOS에서 설치가 안 됩니다. 평가는 4 스위트 × 500 에피소드 |
| 공개 체크포인트로 추론 한 스텝 | **조건부** | 가중치 3.25 GB와 SmolVLM 가중치의 다운로드와 `transformers ≥ 4.57` 설치가 필요(승인 대상). 이 맥의 24 GiB에서는 fp32 추론이 들어감. 속도 미측정 |
| 행동 헤드 + flow matching 토이(고정 특징, 작은 과제) | **가능** | torch 2.15가 이미 설치됨. 새 설치 없음 |
| 절제 한두 칸(셔플, 정규화, VLM 배수)의 효과를 작은 모델로 재현 | **조건부** | MuJoCo 도달/밀기 과제와 작은 인코더로 토이를 만들 수 있음(mujoco 4.0 설치됨). 논문 수치와는 직접 비교가 안 됨 |
| LIBERO-PRO, CALVIN, SimplerEnv, BEHAVIOR-1K, 실로봇 | **불가** | 코드 없음(D15), 데이터·하드웨어 필요 |

### 4.2 노력 추정 (추정, 미측정)

- 행동 헤드 + flow matching 토이와 절제 토이: 1–2주.
- CUDA 기기(H100 4장급)에서 공식 코드로 LIBERO 학습·평가: 환경 설치와 데이터 준비 1–2일, 학습은 논문에 시간이 적혀 있지 않아 알 수 없음(총 연산 약 44 EFLOP). 4 스위트 평가는 병렬로 수 시간.
- 공개 코드의 한계(D1, D5, D6, D8, D10)를 논문 설정에 맞추려면 코드 수정과 저자 확인이 필요합니다. 특히 학습 데이터에 LIBERO-90을 넣는지가 결과를 가릅니다.

## 5. 저자에게 확인할 질문

1. 논문 표의 LIBERO 학습은 LIBERO-90을 포함합니까? 동봉된 메타와 통계(5개 부분집합, 6,500 시연)와 README(4개)의 어느 쪽입니까? (D1)
2. 표 24의 체크포인트 선택 규칙은 무엇입니까? 표 7(최고 체크포인트)과 표 24가 같은 규칙입니까? 선택에 쓴 평가 에피소드는 보고 에피소드와 같은 것입니까? (D2, `03` V6)
3. "셔플 끔"은 어떻게 구현했습니까(과제, 시연, 프레임 중 어느 단위)? 웜업과 스케줄러는 어떻게 독립시켰습니까? (D5, D6)
4. 학습 목표의 청크가 `actions[idx+1 … idx+H]`인 것은 의도입니까? (D10)
5. 표 9의 이미지 크기와 코드의 384는 어떻게 대응합니까? (D3)
6. 표 1의 9.3 GB는 어떤 정밀도·옵티마이저·분산 설정에서 측정한 것입니까? (D14, `03` V10)
7. 교차 어텐션, DDPM, MSE, 자기회귀 헤드, Florence-2, Qwen3-VL 변형의 코드를 공개할 계획이 있습니까? (D8)
8. 표 12의 eggplant 두 칸(21.7, 34.8)과 표 15·18의 격자 밖 칸, 표 15의 같은 값 행, 표 24 셔플 끔 행의 ± 0.0은 어떻게 얻은 값입니까? (`03` V4, V6, V7)
9. AdaLN 변형이 VLM 토큰을 평균 한 벡터로 줄이는 것은 의도입니까? (D8)
