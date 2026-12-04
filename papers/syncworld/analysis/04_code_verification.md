# 04. 논문 ↔ 공식 코드 대조: SyncWorld

공식 저장소(UMass-Embodied-AGI/SyncWorld, 최신 커밋 `99b65bc21f0a05af535056a4de0ab72fe33e77ee`, 2026-09-10)를 `repo/`에 얕게 받아 **정적으로만** 읽었습니다. 실행, import, 설치는 하지 않았고 가중치와 데이터도 받지 않았습니다. 재현하려면 `git clone https://github.com/UMass-Embodied-AGI/SyncWorld repo && git -C repo checkout 99b65bc21f0a05af535056a4de0ab72fe33e77ee`로 같은 상태를 얻습니다. 분석일 2026-12-05.

## 1. 저장소가 무엇인가

- 저장소는 NVIDIA Cosmos-Framework에서 파생된 약 700개 파일입니다(패키지 이름이 `cosmos_framework`로 남아 있음). SyncWorld 고유 부분은 보정 구간화(`cosmos_framework/data/vfm/action/calib_segments.py`), 데이터셋(`.../datasets/gripperhead_fdm_dataset.py`), 학습 설정(`.../experiment/action/posttrain_config/gripperhead_fdm_nano.py`, `examples/toml/sft_config/gripperhead_fdm_nano.toml`, `sft_config.py`의 `GripperheadConfig`), 증류 쌍 구성(`cosmos_framework/model/vfm/omni_mot_model.py`의 `_maybe_apply_distill_pairing`), 평가 스크립트(`examples/eval_gripperhead_fdm_rollout.py`)입니다.
- README의 "Relation to the paper"와 `docs/paper_differences.md`가 논문과 공개 구현이 다르다고 직접 밝힙니다: 논문의 실험은 Wan2.2 백본, 공개 가중치는 Cosmos3-Nano 백본이며 행동 단위, 행동 조건 경로, 보정 구간 수가 다릅니다. 아래 D1–D4는 이 문서가 직접 말한 차이이고, D5 이하는 코드를 읽어 확인한 차이입니다.
- 공개 가중치와 평가 세트(ManiSkill, LIBERO 각 5과제 × 10에피소드, 두 시점)는 HF에 있고 이 분석에서는 받지 않았습니다.

## 2. 대조표

판정 칸: **다름**은 논문과 코드가 서로 다른 값을 쓴다, **빈칸**은 논문이 쓰지 않았거나 코드에 없다, **일치**는 같다.

| D | 항목 | 논문 | 코드 | 판정 |
|---|---|---|---|---|
| D1 | 백본 | Wan2.2-TI2V-5B, 모든 노이즈 제거 파라미터 미세조정(부록 B.1.1) | Cosmos3-Nano 기반 Mixture-of-Transformers(config의 아키텍처 `Cosmos3OmniModel`, VLM 부분 Qwen3-VL-8B-Instruct 설정). 가중치 파라미터 15.75B(BF16, HF 메타데이터). 학습 대상은 생성 타워(`moe_gen`), `time_embedder`, `vae2llm`/`llm2vae`, 행동 머리 4종뿐(`_TRAINABLE_KEYS`) | **다름** (README, `docs/paper_differences.md`) |
| D2 | 행동이 모델로 들어가는 길 | 행동을 프레임별 임베딩으로 만들어 매 블록에 교차 주의로 전달(그림 2, 부록 B.1.1) | 행동을 공통 토큰 공간에 투영(`action2llm`/`llm2action`)해 영상·텍스트 토큰과 한 시퀀스로 묶어 **공동 자기 주의**(`docs/paper_differences.md` §2). 역동역학(영상→행동)에도 같은 구조를 쓸 수 있음 | **다름** |
| D3 | 행동 단위와 차원 | 위치 m, 회전 도(°) 단위(`docs/paper_differences.md`가 논문 구현의 단위로 설명), 프레임당 8차원(7 + 보정 표지), 연속 4개를 이어 32차원 토큰 | 7차원 [Δ위치 cm 3, Δ오일러 도 3, 그리퍼 1]. `action_translation_scale = 100`, `action_rotation_scale = 57.2958`, 행동 규약 `backward_framewise`(T_i⁻¹ T_{i+1}), 오일러 xyz | **다름**. 논문 모델용으로 만든 행동 벡터를 공개 모델에 넣으면 앞 세 성분이 100배 어긋남(문서가 명시) |
| D4 | 보정 구간 수와 길이 | 12구간(±6자유도) × 5프레임 = 60프레임, 순서 +x, −x, +y, … (식 4) | `calib_segments = 6`, `calib_seg_len = 5` = 30프레임. 칸 k는 12개 후보 런(6축 × 두 부호) 중 몸체 좌표 행동이 자유도 k에서 가장 양수인 것(`calib_positive_body_actions`). 정규 순서 x, y, z, yaw, pitch, roll | **다름** (`docs/paper_differences.md` §3). 이 설정은 학습과 평가에서 같아야 함 |
| D5 | 보정 구간 추출 규칙 | 단계당 변화량 Δd의 절댓값이 이동 1 mm, 회전 0.2°를 넘는 단계 중 그 절댓값의 누적이 가장 큰 연속 구간을 고르고 **구간 앞쪽(onset)에서 5프레임**을 취함. "setup별 조정 없음"(부록 B.2.3) | 문턱은 max(최솟값 1 mm 또는 0.2°, 0.2·90분위, 0.1·최댓값)로 더 크게 잡힘(`_axis_threshold`). 구간이 5프레임보다 길면 **구간 전체에서 고르게 5프레임을 솎음**(`_pad_or_trim_indices`, 주석: "so the segment spans the full axis sweep, not just its start"). 짧으면 마지막 프레임을 반복. 구간화 전에 원본 보정 영상을 3프레임 간격으로 솎음(`calib_frame_interval = 3`) | **다름** (D5가 평가 입력에 직접 영향) |
| D6 | 보정 에피소드 생성 | 이동 자유도 순서와 회전 자유도 순서를 각각 무작위로 섞음. 방향 ±는 무작위, 운동 스텝 수 n_d는 무작위, 정지 스텝 n_p는 고정(부록 B.2.2) | `docs/visual_calibration.md`의 발췌: 이동 세 축의 순서만 섞고 **회전은 항상 Pitch → Yaw → Roll**. 크기는 이동 0.15–0.25 m, roll 5–10°, pitch·yaw 10–15°에 배율을 곱함. 나가기–정지–돌아오기–정지 패턴. 기록하지 않는 예열 구간에서 그리퍼를 먼저 엶 | **다름/빈칸**. 생성 스크립트 자체는 저장소에 없고 문서 발췌만 있음 |
| D7 | 학습 일정(커리큘럼) | 2단계: 1단계는 모든 표본에 보정을 넣고 p_axis = 0.3, 2단계는 보정 없는 표본을 섞고 p_axis = 0.6(부록 B.1.4) | 단계 전환 코드를 찾지 못함. 레시피는 `p_pose_axis_aug = 0.6` 상수, `p_include_calibration = 0.9`(나머지 10%는 검은 영상과 영 행동), 학습률 일정은 상수(`LambdaLinear`, f_min = f_max = 1) | **빈칸** (검색한 범위에서 없음) |
| D8 | 좌표 증강 | 오른손 부호 순열 S(det = +1), R′ = R S, p′ = s p, s ~ U(0.7, 1.5)(부록 B.1.2) | `_sample_axis_transform`이 같은 부호 순열을 뽑음(det = +1 보장), `axis_scale_min/max = 0.7/1.5`, R′ = R S와 p′ = s p를 그대로 적용. 행동이 몸체 좌표 변화량이라 S가 회전 항을 통해 이동 성분에도 들어감(`_apply_axis_st`의 주석) | **일치**. 논문 식은 몸체 좌표 행동을 전제하는데 논문에 그 서술이 없음 |
| D9 | 색 증강 | 밝기·대비·채도·잡음을 세 스트림에 같게(부록 B.1.2) | `photometric_aug_enabled = False`가 기본이고 레시피는 켜지 않음 | **다름** |
| D10 | 증류 손실 | L_distill = E_τ‖ε̂(history, null-calib) − sg ε̂(history, calib)‖², L = L_base + λ_distill L_distill, λ 값 미기재(부록 B.1.3) | 한 표본에서 (교사, 학생) 쌍을 만들고 학생의 보정 항목을 검은 영상과 영 행동으로 지움. 잡음과 시간 단계는 쌍이 공유. 학생 예측과 교사 예측(stop-grad)의 흐름 일치 손실을 교사의 생성 영역에서 활성 토큰 수로 정규화해 계산. `lambda_cons = 0.25`, 쌍 구성은 스텝의 `p_cons = 0.5` 확률. 배치당 쌍이 짝수여야 함 | 구조는 **일치**, 값은 **빈칸 해소**(λ = 0.25). 매개변수화는 논문의 ε̂ 표기와 달리 흐름 예측. 쌍을 만드는 스텝에서는 같은 표본이 두 번 들어감 |
| D11 | 보정 없음 표시 | 검은 영상, 영 포즈, 8번째 차원에 표지값 −2.0(부록 B.1.3) | 검은 영상과 영 행동 블록만. 전용 표지 차원 없음(7차원). 행동 CFG의 널 행동은 그리퍼 성분을 −1로 두는 표지(`_null_action`, 주석이 "robotics-wan uses a dedicated flag dim"이라 설명) | **다름** |
| D12 | 이력 마스킹 증류 | 서술 없음 | `p_mask_history = 0.3`: 대상 모달리티의 최근 연속 이력 토큰 구간을 조건에서 빼서 예측하게 함("masked-history distillation") | 논문에 **빈칸** (코드에만 있음) |
| D13 | 이력과 미래 구성 | 이력 25프레임, 미래 16프레임(부록 B.1.1) | 이력 25프레임은 **3프레임 간격으로 성긴** 것(`history_stride = 3`), 학습 시 실제 이력 수를 표집(보정이 없는 표본은 최소 `history_min = 9`개, 보정이 있는 표본은 `p_include_history = 0.8` 확률로 이력을 넣고 최소 0개), 미래는 조밀 16프레임이되 학습 중 실제 미래 `future_min = 5`프레임 + 나머지 마지막 프레임 반복 | **빈칸**(논문이 간격과 길이 표집을 쓰지 않음) |
| D14 | 학습 하이퍼파라미터 | lr 5e-5 상수, 장치당 배치 2, 총 배치 64(4×8 GPU), bf16, gradient checkpointing, 2–3일(4.1절, 부록 B.1.1) | lr 5e-5 상수(**일치**), 행동 머리는 5배 학습률(빈칸), AdamW(β 0.9/0.99, 가중치 감쇠 0.05), `max_iter = 174000` 스텝, 장치당 `max_samples_per_batch = 4`(32 GPU면 총 128), 활성화 체크포인트 전체, `normalize_loss_by_active = True`, `contact_bias_prob = 0.5`(접촉 시작·해제 쪽으로 윈도 이동, 접촉 정보 파일 필요), 반사실 클립 포함 | 배치는 **다름**(64 대 128), 나머지는 **빈칸** |
| D15 | 샘플러 | FlowMatchScheduler(shift = 5, σ_min = 0), 20스텝, 행동 CFG λ = 5.0(부록 C.1) | 공개 체크포인트의 추론 설정은 UniPC, shift 1(HF config). 평가 스크립트 기본값은 20스텝과 CFG 1.0(꺼짐, "빠른 사전 설정")이고, 주석은 "기준 수치를 재현하려면 `--num-steps 35 --action-cfg-scale 5.0 --no-compile`"이라 적음 | **다름**. 주석이 가리키는 README의 비교 표는 README에 없음 |
| D16 | 평가 단위 | 한 청크(16행동) 예측(4.2절), 부록 C.1은 "겹치는 구간, 보폭 16" | 전체 에피소드를 보폭 16으로 나눈 구간마다 `--num-rollout-rounds`(기본 2)번 자기회귀: 0번째는 정답 이력(교사 강제), 이후는 모델이 만든 프레임을 이력으로 되먹임. 구간 하나가 약 33프레임(17프레임 창 두 개, 겹침 1)이 되어 구간끼리 겹침 | **빈칸**. 논문 수치가 몇 라운드인지 쓰여 있지 않음 |
| D17 | 지표 집계 | PSNR, SSIM, LPIPS, FID(4.2절) | PSNR, SSIM, LPIPS만. 프레임별 계산 후 구간 평균, 전체 평균은 **구간 단위**(긴 에피소드가 더 많이 반영)이고 PSNR이 무한대인 값은 제외. 구간의 첫 프레임(조건으로 준 현재 프레임)도 평균에 포함. SSIM은 가우시안 창(11, 1.5) 직접 구현, LPIPS는 AlexNet. FID는 없음 | **빈칸**(FID, LPIPS 망 종류) |
| D18 | 입력 전처리 | 모든 영상 512×512로 리사이즈(부록 C.1) | 정사각형이 아닌 원본은 중앙 정사각형으로 자른 뒤 해상도 512로 확대(`_center_square_crop_np`) | **빈칸**(자르기가 논문에 없음) |
| D19 | 평가 범위 | 표 1–9: 영상 품질, Met3R, 정책 개선, 절제, 증강, 효율 | 코드에 PSNR/SSIM/LPIPS 평가기뿐. FID, Met3R, GPC-Rank 정책 개선(π0 + GPT-5), 기준선 세 개, 실제 로봇(xArm) 세트, 학습 데이터 수집·재생 파이프라인이 없음. 보정 에피소드 생성은 문서 발췌만 있음 | **빈칸** (이 구현으로 확인 가능한 것은 표 1의 sim 두 열의 PSNR/SSIM/LPIPS 한정) |
| D20 | 라이선스 | - | LICENSE 파일은 OpenMDW-1.1(GitHub API는 NOASSERTION), HF 모델 카드는 `license: other`에 OpenMDW-1.1. Wan2.2 VAE는 별도 내려받기(Apache-2.0로 안내) | 정보 |

## 3. 코드를 읽으며 확인한 세부

### 3.1 증류 쌍 구성 (D10)

`_maybe_apply_distill_pairing`은 `distill_lambda_cons > 0`, 확률 `distill_p_cons`의 동전 던지기, 배치에 보정 항목이 있음, 배치 크기가 짝수임이 모두 참일 때만 작동합니다. 짝 (2i, 2i+1)의 학생(홀수 칸)은 교사(짝수 칸)의 복사본이고 보정 항목만 영(검은 영상, 영 행동)으로 바뀝니다. 잡음 ε와 시간 단계는 쌍이 공유하고, 학생 예측과 detach된 교사 예측의 차이를 교사 쪽 "생성 영역"(조건 마스크가 아닌 토큰)에서 구해 λ를 곱합니다. 동전은 반복 번호로 시드해 모든 랭크가 같은 결정을 합니다. 논문 식은 같은 구조이지만 "ε̂"로 쓰고, 코드는 흐름 매칭의 속도 예측 둘을 비교합니다.

### 3.2 보정 구간화 (D4, D5)

`build_calib_segment_indices`는 6축 × 두 부호 후보를 원본 포즈에서 모두 만든 뒤, 각 칸 j에 몸체 좌표 행동이 자유도 j에서 가장 양수인 후보를 줍니다. 후보를 12개 전부에서 고르는 이유는 축 증강이 오른쪽 곱 R S로 축을 섞기 때문입니다(`docs/paper_differences.md` §3). 이 규칙은 학습과 평가에서 같은 값(`calib_positive_body_actions`)이어야 하고, 논문의 12구간 규칙에는 없습니다.

### 3.3 평가 스크립트 (D15–D18)

`_gen_window`가 한 창을 생성합니다: 현재 프레임, 성긴 이력, 보정 항목, 현재+미래 항목의 순서로 묶고, 행동 CFG를 `action_guidance`로 전달합니다. `rollout_episode_rw`는 구간 시작 `seg_idx × 16`마다 라운드를 반복해 생성 프레임을 이력으로 되먹임합니다. 평균은 모든 에피소드의 모든 구간 행을 합쳐서 한 번에 냅니다(구간 가중).

### 3.4 `--calib-null`

"보정 없음"(표 1의 w/o Calib에 해당하는 평가)은 보정 칸을 유지하되 검은 영상과 영 행동으로 채웁니다. 학습이 본 "보정 누락" 분포와 같은 입력이라고 코드가 주석으로 설명합니다. 이 점은 논문의 "이력만으로 추론"과 같은 설정으로 읽힙니다.

## 4. 구현할 수 있는지

**이 맥(Apple M4 Pro, 약 24 GiB 통합 메모리, MPS, CUDA 없음)에서 논문 수치의 재현은 불가능합니다. 정적 재계산과 토이는 끝냈고, 아이디어의 축소판만 조건부로 구현할 수 있습니다.** 공개 코드는 논문 실험이 아니라 다른 백본의 별도 구현이라서, GPU가 있어도 이 코드로 논문 표를 그대로 재현하지는 못합니다(D1–D4, D19).

| 경로 | 이 맥에서 | 근거 |
|---|---|---|
| 논문 학습(Wan2.2 5B, 4×8 H100, 2–3일) | 불가 | 1,536–2,304 GPU 시간(`03` V8). 학습 데이터(약 166시간 영상, RLBench·RoboCasa·RoboMimic 재생 + DROID)와 생성 스크립트가 공개되어 있지 않음 |
| 공개 코드로 학습(Cosmos3-Nano 기반) | 불가 | 기준 실행이 4×8 GPU, 데이터 `GRIPPERHEAD_DATA_ROOTS`를 직접 만들어야 함 |
| 공개 가중치로 추론 | 불가 | 15.75B 파라미터 = bf16 31.5 GB가 24 GiB 통합 메모리를 넘고, 환경은 CUDA 13과 Linux x86-64 또는 aarch64를 요구(flash-attn, NATTEN, Transformer Engine 포함, README). MPS 포팅 시도는 이 크기에서 현실적이지 않음 |
| 공개 평가 세트로 표 1의 ManiSkill·LIBERO PSNR/SSIM/LPIPS 재현 | 불가(이 맥) / 가능(CUDA 기기, 조건부) | 가중치가 공개 구현의 것이라 논문 수치와 달라질 수 있음. 다운로드 약 31.5 GB + 0.3 GB. 평가 규모는 에피소드 길이를 20초(15 fps)로 가정하면 구간 약 19개 × 2라운드 × 두 시점 × 50에피소드 = 한 세트당 약 3,800창이고, 창당 H100 1장 15.6초(표 6)면 한 세트에 약 16 GPU 시간, 두 세트에 약 33 GPU 시간(추정) |
| 표 2(Met3R), 표 3·8(정책 개선), 실제 xArm | 불가 | 코드에 없음(D19). 정책 개선은 π0 체크포인트, LIBERO 시뮬레이터, GPT-5 API, 세계모델 롤아웃이 필요 |
| 표 재계산, 정수 검사, 검정, 선택 편향·식별 가능성 토이 | 완료 | `03`. numpy만 사용 |
| 보정 구간화·메트릭 단위 검사(공식 코드 없이 새로 작성) | 가능 | `calib_segments.py`는 순수 numpy 규칙이라 합성 스윕으로 규칙을 다시 짜 비교할 수 있음. 코드를 import하지 않고 따로 작성해야 함 |
| 아이디어 축소판(소형 영상 확산 + 보정 접두, MuJoCo 팔) | 조건부 | mujoco 4.0과 torch 2.15가 이미 있음. 64×64 소형 DiT와 합성 카메라 변환으로 "보정 있음/없음/증류 없음"을 비교. 처리량 미측정, 노력 1–2주(추정) |

노력 추정: 공개 가중치를 CUDA 기기에서 돌려 sim 평가를 재현하는 데 설치와 다운로드 1–2일 + 평가 반나절. 정책 개선 파이프라인(GPC-Rank, π0, GPT-5, LIBERO)을 처음부터 구성하는 데 1–2주. 논문 학습을 재구성하려면 데이터 생성부터 새로 만들어야 하므로 수 주 이상(추정).

## 5. 저자에게 물어볼 것

1. 표 1–9의 수치는 어느 백본(Wan2.2 대 Cosmos3-Nano)과 어느 샘플러 설정(스텝 수, CFG)으로 낸 것입니까? 공개 가중치로 같은 평가를 돌리면 어떤 값이 나옵니까?
2. 표 4와 표 5의 "SyncWorld" 행은 표 1의 w/o Calib 행과 같은 값입니다. 절제 변형은 모두 보정 없이 평가한 것입니까? 보정을 넣고 평가한 (−) Distill. 값이 있습니까?
3. 4.2절의 평가는 청크 하나입니까, 부록 C.1의 겹치는 구간에서 여러 라운드입니까? 영상당 프레임 수와 FID 계산에 쓴 프레임 수는 얼마입니까?
4. 정책 개선 표 3과 표 8에서 과제 선택에 쓴 오라클 실행과 보고한 직접 정책 값은 같은 50회입니까? 표 8의 SyncWorld 열은 보정 있음입니까? 보고된 6개 외 과제의 결과는 어떻습니까?
5. 표 3의 직접 정책, SyncWorld, 오라클은 같은 초기 상태 50개를 씁니까?
6. 표 2의 Real 열에서 IRASim이 0.468로 가장 낮은데, 4.3절 서술과 어떻게 이어집니까?
7. λ_distill 값, 1단계 학습 길이, 2단계 전환 지점은 얼마입니까? 공개 레시피의 `lambda_cons = 0.25`와 같습니까?
8. 보정 에피소드에서 회전 순서를 섞습니까(부록 B.2.2)? 문서 발췌는 pitch → yaw → roll 고정입니다.
