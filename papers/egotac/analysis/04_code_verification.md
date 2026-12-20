# 04 논문과 공식 코드의 대조 (EgoTac, arXiv:2608.15060)

공식 저장소 `Mr-Zwkid/EgoTac`을 커밋 `87ba7059304bd581050315f3a9af3029710ed690`(2026-10-05, 기본 가지 `main`, 커밋 하나)에서 얕게 받아 정적으로만 읽었습니다. 2026-12-20에 원격 HEAD가 같은 커밋인지 확인했습니다. 저장소에는 LICENSE 파일이 없습니다. 코드는 실행, import, 설치하지 않았습니다. 체크포인트(Hugging Face `wkzhang/EgoTac`)와 EgoTac-SC 데이터(`wkzhang/EgoTac-SC`)는 받지 않았고, 두 저장소의 카드와 파일 목록만 확인했습니다(2026-12-20).

이 문서의 D1–D12는 차이와 빈칸의 번호입니다. 차이는 "논문이 쓴 것과 공개 코드가 다르다"는 뜻입니다. 논문 수치가 이 코드와 이 설정으로 만들어졌는지는 저장소만으로 확정할 수 없습니다. 행 번호는 위 커밋 기준이고, 파일 이름만 적은 행 번호는 그 절에서 처음 적은 파일의 것입니다.

## 1. 저장소 구성

| 경로 | 내용 | 비고 |
|---|---|---|
| `train.py`, `configs/train_h4.yaml`, `configs/train_h1.yaml` | 학습 진입점과 설정 두 개. 두 설정은 관측 창(4와 1)만 다름 | D9 |
| `tactile_prediction/dataset/vt_dataset.py` | zarr 읽기, 150프레임 조각 분할, 원천별 9:1 분할, 원천 표본 추출, 증강, 표지·마스크, log1p 변환 | D1–D3, D10, D11 |
| `tactile_prediction/policy/direct_adaln_policy.py`, `direct_adaln_mano_policy.py` | 모델 조립, 힘·접촉 머리, 손실 넷 | D2, D7 |
| `tactile_prediction/model/vision/timm_obs_encoder.py`, `model/common/attentive_pooler.py` | DINOv2-B, 프레임 안 패치 토큰 모으기, 시간 모으기 | D7 |
| `tactile_prediction/model/diffusion/transformer_for_diffusion.py`, `rdt_block.py` | AdaLN 디코더(`TransformerForDiffusionAdaLN`)와 DiT 블록 | D7 |
| `tactile_prediction/workspace/train_direct_adaln_workspace.py`, `train_direct_adaln_mano_workspace.py` | 학습 루프, 학습률 일정, EMA, 학습 중 검증 지표, 체크포인트 선택 | D8, D9 |
| `common/zarr_dataset_util.py`, `common/normalize_util.py`, `tactile_prediction/model/common/normalizer.py` | 힘 정규화 통계 | D2 |
| `data_processing/parse_data_*.py`, `scripts/parse_data_*_batch.py`, `docs/process_data_*.md` | 원천 8개(HOT3D, TACO, HOI4D, H2O, ARCTIC, OAKINK2, FPHA, OpenTouch) 변환기와 안내 | D4, D5 |
| `data_processing/common/tactile_patch_definitions.py`, `tactile_to_mano_mapper_patch.py` | 장갑 센서 132개 → MANO 778개 꼭짓점 패치 사상 | D6 |
| `infer.py`, `visualize.py`, `visualization/` | 체크포인트 추론과 미리보기 영상 | 체크포인트를 pickle로 읽음(`weights_only=False`, infer.py 48행) |
| `weights/*.json`, `weights/README.md` | 체크포인트 두 개의 바이트 수·SHA-256·원래 실행 이름, 모델 카드 사본 | `03` V11, D9 |

- README의 학습 원천 여섯과 순서는 논문 §5.1과 같고, "EgoTac-SC와 Aether는 같은 데이터셋"이라고 적습니다. 코드의 원천 이름은 `aether_v1`입니다.
- 저장소에 코딩 에이전트용 안내 파일은 없었습니다.

## 2. 논문 ↔ 코드 대조표 (일치하는 항목)

| 항목 | 논문 | 코드 | 일치 |
|---|---|---|---|
| 입력·출력 | T = 4, 224 × 224, K = 1, 1,556 꼭짓점(표 X1) | `horizon: 4`, `tactile_horizon: 1`, 영상 3 × 224 × 224, 촉각 1556(train_h4.yaml 13–14, 24–33, 85–88행). 표지는 관측 창 마지막 프레임(`tactile_offset = T - 1`, vt_dataset.py 199행) | 일치 |
| 시각 인코더 | DINOv2-Base, 학습률 배수 0.1로 함께 미세조정(§4.4) | `vit_base_patch14_dinov2.lvd142m`, `pretrained: true`, `frozen: false`, `encoder_lr_coefficient: 0.1`(train_direct_adaln_workspace.py 95행) | 일치 |
| 디코더 | 12층, 헤드 12, 너비 768, AdaLN 식 3 | `n_layer 12`, `n_head 12`, `n_emb 768`. 층마다 MLP(z)로 크기·이동을 만들어 x·(1 + scale) + shift(rdt_block.py 236행) | 일치 (구조 세부는 D7) |
| 두 머리 | 힘 회귀, 접촉 분류(§4.3) | `use_separate_contact_head: true`. 머리마다 Linear-Mish-Linear-Mish-Linear(direct_adaln_mano_policy.py 57행) | 일치 |
| 손실 가중 | (λ_F, λ_A, λ_C, λ_cons) = (1.0, 0.2, 1.0, 0.05), α = 2.0(식 20, 표 X1) | `force_loss_weight 1.0`, `active_region_loss_weight 0.2`, `mano_contact_loss_weight 1`, `contact_force_consistency_weight 0.05`, `contact_bce_pos_weight 2.0` | 일치 |
| L_A | 활성 꼭짓점의 Smooth-L1, δ = 0.05(식 15-16) | `smooth_l1`, `active_region_threshold 0.05`, 힘 마스크와 곱함(direct_adaln_mano_policy.py 243행) | 일치 (문턱을 적용하는 값은 D2) |
| L_cons | (F̂_raw - θ)/τc와 기울기를 멈춘 접촉 머리 확률의 BCE, θ = 0.05, τc = 0.03(식 18-19) | 149, 153행. 접촉 유효 마스크 전체에 적용 | 일치 (문턱을 적용하는 값은 D2) |
| 마스크 평균 | 식 13 | 배치 전체의 (값 × 마스크) 합 / 마스크 합(`_masked_mean`, direct_adaln_policy.py 291행) | 일치 |
| 접촉 전용 표본 | M_F = 0이라 L_F, L_A는 없고 L_C와 L_cons는 받음(v2 §4.3) | 힘 키가 없는 원천은 힘 마스크 0. L_cons는 접촉 유효 마스크로 계산해 접촉 전용 표본에서도 힘 머리에 기울기가 감 | v2 서술과 일치. v1의 "접촉 전용 데이터는 접촉 가지만 갱신"과는 다름 |
| 최적화 | AdamW, 1e-4 → 1e-5 코사인, 예열 5%, 가중 감쇠 1e-5, 기울기 노름 5.0, bf16, EMA 평가(표 X1, §4.4) | betas (0.9, 0.999). 예열은 LinearLR, 그 뒤 CosineAnnealingLR(eta_min 1e-5)(train_direct_adaln_workspace.py 120–156행). `max_grad_norm 5.0`, `mixed_precision bf16`, `use_ema true`, 검증은 EMA 모델 | 일치 (EMA 세부는 D9) |
| 원천 표본 추출 | w_i = n_i^τ, τ = 0.5, 원천별 최소 몫(식 9-12) | `mix_source_temperature 0.5`, 최소 몫 [0.1, 0.05, 0.05, 0.05, 0.03, 0.03], E = 활성 학습 풀 크기(vt_dataset.py 1274행) | 일치 (몫 값과 n_i의 단위는 D11) |
| 증강 | 시간에 일관된 색 흔들기와 무작위 자르기, 시점 크기 0.9-1.1(확률 0.8), HOI4D만 좌우 반전(확률 0.5)(부록 D.1) | 한 창의 모든 프레임에 같은 자르기·색 흔들기 매개변수, `view_aug_scale_range [0.9, 1.1]`, `view_aug_prob 0.8`, `mirror_aug_only_sources [hoi4d]`, `mirror_aug_prob 0.5` | 일치 (세부 값은 D10) |
| 거리 접촉 문턱 | δ = 1 cm(식 8) | ARCTIC, H2O, HOT3D, FPHA, OAKINK2 변환기 기본값 0.01 m | 일치 (TACO는 D4, HOI4D는 D5) |
| 학습 원천과 9:1 | 여섯 원천, 원천마다 9:1(§5.1) | `dataset_path` 여섯, `val_ratio 0.1`, 원천마다 따로 뽑음(vt_dataset.py 368행) | 일치 (분할 단위는 D1) |
| MAE_act | 정답 > 0.05 N인 꼭짓점(식 22-23) | 학습 중 검증은 `tactile_mse_threshold 0.05`를 expm1로 되돌린 N 단위 값에 적용(train_direct_adaln_workspace.py 199, 322행) | 일치 |
| 체크포인트 크기 | DINOv2-B + 12층·768 디코더(표 X1) | 모듈 정의로 센 2억 3,340만 개(fp32 933.6 MB)와 공개 파일 933,773,086바이트가 0.016% 안에서 맞음 | 일치 (`03` V11) |

## 3. 차이와 빈칸

### D1. 분할 단위는 150프레임 조각이다
- **논문:** "each dataset is split 9:1"(§5.1), "held-out EgoTac-SC episodes"(§5.2). 분할 단위는 적지 않습니다.
- **코드**
  - `enable_pre_split: true`, `pre_split_length: 150`입니다. 녹화를 150프레임(30 FPS로 5초) 조각으로 자릅니다(vt_dataset.py 317–335행).
  - 150으로 나눈 나머지 프레임은 버립니다(`n_chunks = ep_len // split_len`, 323행). 150보다 짧은 녹화는 창 길이 이상이면 통째로 남깁니다.
  - 9:1은 원천마다 이 조각 목록을 시드 42로 섞어 10%를 고릅니다(368행). 그래서 같은 녹화의 앞뒤 조각이 학습과 시험에 나뉘어 들어갑니다. 녹화의 91%가 양쪽에 조각을 둡니다(`03` V9, 녹화 길이는 묶음 크기로 가정).
  - 학습 표본은 조각 안에서 한 프레임씩 미는 창입니다. T = 4면 조각당 147개입니다.
  - `use_ratio`(표 X3·X8의 10–100%)는 시험 조각을 고정한 채, 학습 후보 조각을 원천 구분 없이 같은 시드로 뽑습니다(422–437행).
  - 변환 안내는 ARCTIC과 H2O의 공식 train·val·test 분할을 모두 변환하는 명령을 적습니다(`--splits train,val,test`). 이 경우 EgoTac의 도메인 안 시험은 각 데이터셋의 공식 시험 분할과 다릅니다.
  - 학습 중 주 검증은 EgoTac-SC입니다(`val_source_names: [aether_v1]`). 다른 원천의 보류 조각은 원천별 접촉 검증에 따로 씁니다.
- **영향:** 표 2, 3, X2, X7, X8은 같은 녹화의 다른 5초 구간을 맞히는 시험입니다. 데이터 양 곡선의 기울기에는 이웃 조각 효과가 섞입니다(`03` V9, T3).

### D2. 힘은 log1p로 바꾼 뒤 정규화하고, 두 문턱은 log1p 값에 적용한다
- **논문:** L_F는 "정규화한 힘의 MSE"입니다(§4.3, 식 14). 변환은 적지 않습니다. 식 15와 식 18은 F_raw, F̂_raw에 문턱을 둡니다.
- **코드**
  - `use_log_transform: true`, `log_epsilon: 0`입니다. 데이터 적재기가 힘을 ln(1 + F)로 바꿉니다(vt_dataset.py 1635행).
  - 그다음 꼭짓점마다 z 정규화를 하고, 표준편차에 0.05를 더합니다(`std_epsilon = 0.05`, 995행).
  - 정규화 통계는 학습 창 50,000개에서 셉니다(`normalizer_max_samples`). 창은 원천 표본 추출을 거친 학습 풀에서 뽑고 힘 마스크를 보지 않아, 접촉 전용 원천의 0 벡터도 들어갑니다(zarr_dataset_util.py 140, 194행). `03` V8의 가정(EgoTac-SC가 한 epoch의 31–47%)이면 통계 표본의 53–69%가 0 벡터입니다.
  - 코드에서 'raw'는 정규화를 되돌린 log1p 값입니다. 활성 마스크 log1p(F) > 0.05는 F > 0.0513 N이고(direct_adaln_mano_policy.py 243행), L_cons의 θ = 0.05, τc = 0.03도 log1p 값에 적용합니다(149행).
- **영향**
  - 0.05 N 근처에서는 log1p(F)와 F가 거의 같아 문턱 차이는 2.5%입니다.
  - 정규화 통계가 원천 구성에 따라 바뀌므로, 표 6·X4·X5의 EgoTac-SC만 모델과 혼합 모델은 힘 손실의 꼭짓점별 가중(1/(sd + 0.05)²)도 다를 수 있습니다. 논문 설명에는 이 차이가 없습니다.
  - 재현에는 log1p 변환과 표준편차에 0.05 더하기를 같이 맞춰야 합니다.

### D3. HOI4D의 왼손은 접촉 0으로 감독한다
- **논문:** HOI4D는 접촉 전용 학습 원천이고, 좌우 반전 증강을 HOI4D에만 쓴다고 적습니다(부록 D.1). 왼손 처리는 적지 않습니다.
- **코드**
  - `left_semantic_zero_sources: [hoi4d]`입니다. HOI4D 표본의 왼손 778개 꼭짓점은 표지 0, 마스크 1입니다(vt_dataset.py 1441–1450행). 주석은 "빈 표지가 아니라 명시적 0"이라고 적습니다.
  - 좌우 반전은 영상을 뒤집고 두 손의 표지와 마스크를 바꿉니다(1687행). 반전된 표본에서는 오른손이 0으로 감독됩니다.
  - 오른손 표지를 두 손에 똑같이 쓰는 'concat' 반전 방식도 있지만 기본 설정은 'flip'입니다.
- **영향:** HOI4D 영상에서 왼손이 물체를 만지는 프레임이 있으면, 그 프레임의 왼손은 '접촉 없음'으로 학습됩니다. 그런 프레임의 비율은 이 분석에서 확인하지 않았습니다. 표 X7 HOI4D 지표에 왼손 0 표지가 들어갔는지도 평가 코드가 없어 알 수 없습니다(D8).

### D4. TACO의 접촉 문턱은 3 cm다
- **논문:** 접촉 전용 데이터 일곱 모두 δ = 1 cm라고 적습니다(부록 C.1, 식 8, HACO를 따름).
- **코드와 문서**
  - `docs/process_data_taco.md`는 "논문 처리에 0.03 m 문턱을 썼다"고 적고, 변환기 기본값 0.01 m 대신 `--contact_threshold 0.03`을 명시합니다(3행).
  - `docs/PROCESSING_WORKFLOW.md`도 ARCTIC, H2O, HOT3D, FPHA, OakInk2는 1 cm, TACO는 3 cm라고 적고, 한 문턱을 원천 사이에 그대로 쓰지 말라고 적습니다(23행).
- **영향:** TACO 표지는 다른 원천보다 넓습니다. 거리 문턱이 넓으면 힘이 없는 근접 꼭짓점도 접촉으로 표시됩니다. 토이 T2에서 넓은 표지는 힘이 없는 근접 꼭짓점의 힘 예측 비율을 올리고 OOD 힘 궤적 상관을 낮췄습니다(`03` T2). 표 X7 TACO의 F1 0.787도 3 cm 표지 기준입니다.

### D5. HOI4D 접촉 표지는 저장소 밖 전처리에서 온다
- **논문:** HOI4D도 식 8(손·물체 메시 거리)로 표지를 만든다고 적습니다(부록 C.1).
- **코드와 문서**
  - `parse_data_hoi4d.py`는 표지를 만들지 않습니다. HACO 방식의 `preprocessed_data/<split>/contact_data/*.npy` 값을 0.5 문턱으로 이진화해 넣습니다(`docs/process_data_hoi4d.md` 3, 14행).
  - 이 표지 파일은 저장소에 없고, 문서는 "외부 전처리에서 온 표지"라고 적습니다(34행). 오른손 표지만 있습니다.
  - 안내 명령은 HOI4D `train` 분할만 변환합니다.
- **영향:** HOI4D 표지의 거리 문턱과 생성 방식은 이 저장소로 확인할 수 없습니다. 여섯 학습 원천 가운데 HOI4D 표지만 다시 만드는 경로가 저장소 밖에 있습니다.

### D6. EgoTac-SC의 힘 사상과 접촉 표지
- **논문:** 영역 패치와 쌍선형 가중으로 센서 132개를 꼭짓점 778개에 나누고(식 5), 사상한 힘이 τc = 0.05 N보다 크면 접촉입니다(식 6).
- **코드와 문서**
  - 원시 HDF5/SVO 변환과 EgoTac-SC에 쓴 사상 설정은 저장소에 없습니다(`docs/process_data_aether.md` 24행). 학습은 Hugging Face의 처리된 zarr에서 `mano_tactile_*`, `mano_contact_*`를 그대로 읽습니다.
  - 저장소의 사상 클래스(`TactileToMANOMapperPatch`)는 패치 6개(손가락 다섯은 4 × 3, 손바닥은 5 × 15 칸에 빈 칸 3)를 씁니다. 패치 평면에서 7 mm 안에 있고 패치 범위(가장자리 15% 여유) 안에 드는 꼭짓점에만 값을 줍니다(`build_patch_vertex_mapping(threshold_dist=0.007)`, tactile_to_mano_mapper_patch.py 125, 329행).
  - 이 클래스의 접촉 문턱 기본값은 0.3이고(170행), 공간 평활과 작은 접촉 덩어리 제거 선택지가 있습니다(둘 다 기본 꺼짐). 논문의 0.05 N과 다릅니다.
  - 학습 때 EgoTac-SC의 힘·접촉 마스크는 두 손 778개 꼭짓점 모두 1입니다(vt_dataset.py 1602행). 저장소의 사상 클래스처럼 센서가 덮지 않는 꼭짓점을 0으로 두었다면, 그 꼭짓점은 늘 힘 0, 접촉 0으로 감독됩니다.
- **영향**
  - 그 경우 EgoTac-SC의 접촉 양성은 장갑 센서가 덮는 꼭짓점에서만 생기고, 거리 문턱 원천의 양성은 손 표면 어디서나 생깁니다. 두 표지는 문턱의 종류뿐 아니라 공간 범위도 다릅니다.
  - 공개 zarr의 접촉 표지가 0.05 N 문턱으로 만들어졌는지는 저장소로 확인할 수 없습니다. 데이터 묶음 하나(4.1–10.7 GB)를 받으면 힘과 접촉 표지를 견주어 셀 수 있습니다.
  - 장갑 원시값을 뉴턴으로 바꾸는 보정 절차도 논문과 저장소에 없습니다(`01` §3.1).

### D7. 모델 구조의 세부
- **논문:** 프레임마다 DINOv2가 시각 토큰을 만들고, 학습되는 시간 토큰 하나가 교차 주의로 시퀀스를 모아 z를 만듭니다. 디코더는 질의 K개를 AdaLN Transformer로 갱신합니다(§4.2, 그림 3).
- **코드**
  - 프레임마다 CLS를 뺀 패치 토큰 256개를 timm `AttentionPoolLatent`(잠재 토큰 1개, 헤드 12)로 먼저 하나로 모읍니다(`feature_aggregation: map`, timm_obs_encoder.py 404, 471행). 그림 3에는 이 단계가 없습니다.
  - 시간 모으기는 프레임 요약 벡터 T개 위의 질의 하나 교차 주의입니다(`AttentivePooler`, 헤드 16, 출력 투영 없음, direct_adaln_policy.py 105행). 시간 토큰은 패치 토큰이 아니라 프레임 요약 4개를 봅니다.
  - 디코더는 Diffusion Policy의 `TransformerForDiffusion`을 고친 `TransformerForDiffusionAdaLN`입니다. 시간 단계는 0으로 고정하고 시간 조건은 끕니다(`use_time_cond: false`, direct_adaln_policy.py 199행). 시각 토큰을 교차 주의로 보지 않고(`obs_as_token: false`), z는 층마다 AdaLN MLP로만 들어갑니다(transformer_for_diffusion.py 440, 621행).
  - K = 1이라 질의 토큰이 하나입니다. 조건 토큰이 없으면 블록의 키·값이 질의 토큰 자신이라(rdt_block.py 107행), 주의 층은 값 투영과 출력 투영을 잇는 선형 사상과 같습니다.
  - 블록의 FFN 숨은 너비는 768(배수 1)이고 정규화는 RMSNorm입니다. AdaLN은 블록 입력에 x·(1 + γ) + β를 적용하고, 정규화는 블록 안에서 그 뒤에 합니다.
  - 쓰이지 않는 `cond_obs_emb`(590,592개)가 만들어집니다(transformer_for_diffusion.py 414행).
- **영향:** 파라미터 2억 3,340만 개 가운데 AdaLN MLP가 8,500만 개(디코더의 66%)입니다(`03` V11). 표 X1의 "12층/12헤드" Transformer는 K = 1에서 토큰 사이 주의가 없는 잔차 블록 쌓음으로 동작합니다. 구조 설명만 보고 다시 구현하면 다른 모델이 될 수 있습니다.

### D8. 논문 표를 만든 평가 코드가 저장소에 없다
- **저장소에 없는 것**
  - 시간 피어슨(식 24-25), OpenTouch의 [0, 1] 정규화(보정 분할 통계)와 force-cosine·rise/fall F1(식 28-31), 주파수 지표(식 32-38)
  - OAKINK2·FPHA 접촉 평가 규약: 오른손 778개 선택, 비접촉 프레임 처리, OakInk2에서 물체 메시가 없어 `contact_available=False`인 시퀀스 처리. OakInk2 변환 안내는 이 시퀀스를 "접촉 학습에서 빼라"고만 적습니다(`docs/process_data_oakink2.md` 21행).
  - BSTRO, DECO, HACO를 돌린 설정
- **학습 중 검증 코드는 있지만 논문 정의와 다릅니다.**
  - 접촉 지표는 검증 배치(32창, 섞지 않음) 안에서 TP·FP·FN을 모아 P·R·F1·IoU를 내고 배치 평균을 냅니다(train_direct_adaln_mano_workspace.py 180행, train_direct_adaln_workspace.py 704행). 논문은 "timestamp마다 평균"이라고 적습니다.
  - 분모는 max(·, 1)이라, 정답 접촉이 없는 배치는 P·R·F1이 0으로 평균에 들어갑니다. 논문 평가가 같은 관례였다면 비접촉 프레임은 모든 방법의 F1을 같은 비율로 낮추고, HACO 논문 규약(접촉 없는 손 제외)과 척도가 달라집니다(`03` V5).
  - 힘 지표는 MAE, MAE_act(0.05 N), 꼭짓점별 피어슨이고, 식 24의 손 전체 힘 시간 피어슨은 없습니다(train_direct_adaln_mano_workspace.py 84행).
  - 검증 배치의 10%만 씁니다(`val_subset_ratio: 0.1`, train_direct_adaln_workspace.py 219행).
- **체크포인트 선택:** 기본 설정은 `val_tactile_mae`로 상위 2개를 저장합니다(913행). 이 검증 조각은 도메인 안 시험 조각과 같은 10%입니다(D1). 논문 표가 마지막 체크포인트의 값인지, 이 기준으로 고른 체크포인트의 값인지는 논문과 저장소에 없습니다.
- **영향:** 표 2–6, X2–X8의 값은 저장소 코드만으로 다시 계산할 수 없습니다. 공개 체크포인트로 다시 재려면 평가 코드와 시험 조각 목록을 새로 만들어야 합니다.

### D9. 학습 길이, 규모, EMA, 공개 체크포인트
- **논문:** A10 4장, 전체 배치 128(32 × 4), EMA 모델로 평가합니다(§4.4, 표 X1). 걸음 수, epoch, 학습 시간은 적지 않습니다.
- **코드**
  - 두 설정 모두 `num_epochs: 1`, `batch_size: 32`, 분산 학습 꺼짐입니다. README는 "자원에 맞게 num_epochs, batch_size, GPU 설정을 바꾸라"고만 적습니다.
  - 학습률 일정의 전체 걸음 수는 `len(train_dataloader) × num_epochs`라서(train_direct_adaln_workspace.py 123행), epoch 수가 예열 길이와 코사인 길이를 함께 정합니다.
  - EMA는 5걸음마다 갱신하고(`ema_update_interval: 5`, 990행), power 0.75, 최대 0.9999입니다. 논문에는 EMA 설정이 없습니다.
  - 시드는 42입니다. 시드를 바꾼 반복 실행은 논문에 없습니다(체크리스트 7번 "No").
  - 공개 체크포인트의 원래 실행 이름은 `ablation_h4-1_log_v0427`, `ablation_h1-1_log_ratio10_v0428`입니다(weights/*.json). 이름의 `ratio10`이 무엇을 뜻하는지는 저장소에 설명이 없습니다. 두 파일은 EMA 추론용이고 크기가 같습니다(`03` V11).
- **영향:** 논문 수치를 낸 학습 길이를 알 수 없어, 같은 설정으로 다시 학습해도 학습량이 같은지 확인할 수 없습니다.

### D10. 증강과 입력의 세부 값
- 색 흔들기는 밝기·대비·채도 0.3, 색조 0.1입니다(vt_dataset.py 141행).
- 자르기는 240 × 240으로 키운 뒤 224(시점 크기 증강이 걸리면 224/크기)를 잘라 다시 224로 맞춥니다(1493행 부근). 논문은 이 값들을 적지 않습니다.
- 설정에는 `ego_cam_rgb_recolored`와 손목·손 자세 키가 있지만 모두 `ignore_by_policy: true`라 모델 입력이 아닙니다. 이름으로 보아 앞의 키는 부록 G의 다시 칠한 영상과 관련된 것으로 보입니다. 다시 칠하기 예비 실험의 코드는 저장소에 없습니다.
- 추론(`infer.py`)은 프레임 전체를 가로세로 비율과 관계없이 224 × 224로 줄입니다(113행).

### D11. 원천 표본 추출의 단위와 최소 몫
- **논문:** n_i는 원천의 풀 크기이고, 최소 몫은 "보수적인 0이 아닌 값"이라고만 적습니다(부록 D.2).
- **코드**
  - n_i는 조각 분할 뒤의 학습 창 수입니다(vt_dataset.py 1274행). epoch마다 다시 뽑고, 몫이 풀보다 크면 복원 추출합니다.
  - 최소 몫은 원천 순서대로 EgoTac-SC 0.10, HOT3D 0.05, HOI4D 0.05, TACO 0.05, H2O 0.03, ARCTIC 0.03입니다.
  - `docs/mixed_source_temperature_sampling.md`의 예시 경로에는 FPHA가 학습 원천으로 들어 있습니다(73행). 기본 설정에는 없고, 논문은 FPHA를 도메인 밖 평가에 씁니다.
- **영향:** τ = 0.5는 큰 원천의 몫을 줄입니다. EgoTac-SC가 학습 창의 50–80%라고 가정하면 한 epoch에서의 몫은 31–47%입니다(`03` V8). 힘 정규화 통계도 이 몫을 따릅니다(D2).

### D12. 저장소에 없는 것
- EgoTac-SC 원시 변환기, 장갑 → MANO 사상 설정, 힘 보정 절차(D6)
- HOI4D 접촉 표지(D5)
- 평가 코드, 기준선 설정, 도메인 밖 평가 규약(D8)
- 표 5의 '4개 원천' 구성과 표 6·X4·X5·X6의 학습 설정. 설정 파일은 기본 혼합 하나입니다.
- 부록 G의 장갑 다시 칠하기 실험
- LICENSE 파일. 모델 카드와 데이터 카드는 Apache-2.0을 적습니다. 저장소의 모델 카드 사본(`weights/README.md`)이 배포 전에 보라고 적은 `docs/THIRD_PARTY_REVIEW.md`도 저장소에 없습니다.

## 4. 구현할 수 있는지 (이 맥: Apple M4 Pro, 통합 메모리 24 GiB, CUDA 없음)

**이 맥에서 논문 수치의 재현은 불가능합니다.**
- 학습에는 처리된 원천 여섯이 필요합니다. EgoTac-SC만 458 GB이고, 나머지 다섯은 각 소유자에게 원 데이터를 받아 변환해야 합니다(HOI4D 표지는 저장소 밖, D5).
- 논문 학습은 A10 4장이고, 학습 길이가 논문에 없습니다(D9).
- 평가 코드가 저장소에 없어, 체크포인트가 있어도 표 2–6을 다시 재려면 평가 코드를 새로 짜야 합니다(D8).
- 이 맥에서 되는 것은 표 재계산, 정적 대조, CPU 토이이고 모두 끝냈습니다.

| 수준 | 판정 | 근거 |
|---|---|---|
| 표·본문 재계산, 파라미터 수 산술 | 가능(완료) | `03` V1–V11. numpy·scipy, 1초 안쪽 |
| 공식 코드 정적 대조 | 가능(완료) | D1–D12. 얕은 clone, 실행 없음 |
| 지표·혼합 감독·분할 합성 토이 | 가능(완료) | `03` T1–T3. numpy 약 11초, torch CPU 약 1분 15초-1분 35초 |
| 데이터 카드와 파일 목록 확인 | 가능(완료) | `manifest.json` 37 KB |
| EgoTac-SC 묶음 하나로 힘 분포·활성 비율·접촉 표지 문턱 확인 | 조건부(다운로드 승인) | 묶음 하나 4.1–10.7 GB. zarr 읽기 도구가 이 맥에 있는지 확인 필요 |
| 공개 체크포인트로 예시 영상 CPU 추론 | 조건부(다운로드·설치·공식 코드 실행 승인) | 체크포인트 0.93 GB, conda 환경 설치. 체크포인트는 pickle이라 신뢰 판단이 필요. CPU 속도는 측정 전 |
| 공개 체크포인트로 표 2–4 다시 재기 | 불가(현재) | 평가 코드, 시험 조각 목록, 도메인 밖 데이터 변환이 필요(D1, D8) |
| 공식 코드로 학습 | 불가 | GPU(논문 A10 4장), 데이터 수백 GB, 학습 길이 미기재 |
| 무제약 영상 zero-shot의 정량 평가 | 불가 | 정답 촉각이 있는 무제약 영상이 없음 |

- **노력(추정, 측정 전):** GPU 환경이라면 한 epoch는 A10 4장에서 약 4–6시간입니다. ViT-B/14 순전파를 프레임당 약 46 GFLOP, 학습을 순전파의 3배, 한 epoch를 창 570만 개, 활용률을 30–40%로 둔 산술입니다. 논문이 epoch 수를 적지 않아 전체 학습 시간은 알 수 없습니다.
- **설정 주의:** 다시 학습한다면 D1(분할 단위), D2(log1p와 정규화 통계), D4(TACO 3 cm), D11(최소 몫)을 논문 의도에 맞출지 먼저 정해야 합니다.
- **라이선스:** 저장소에 LICENSE 파일이 없어 코드 재사용 범위는 정해져 있지 않습니다. 체크포인트와 EgoTac-SC 데이터는 카드에 Apache-2.0이 적혀 있습니다.
