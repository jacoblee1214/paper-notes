# 02. 선행 연구와 관계

## 1. 계보

- **VLM 위에 행동 토큰을 얹는 VLA:** RT-2와 OpenVLA는 LLaMA-2 어휘의 드문 토큰을 행동 구간(bin)으로 씁니다. METIS는 같은 Prismatic-7B(SigLIP + DINOv2, LLaMA-2 7B) 위에서 구간 대신 학습한 코드북 토큰을 씁니다. 코드 구조(`metis/` 패키지, RLDS 로더, `finetune_*.py`)는 OpenVLA → UniVLA 계열을 이어받았고, 저장소 README도 UniVLA를 기반이라고 적습니다.
- **영상에서 잠재 행동 뽑기:** LAPA와 UniVLA는 두 프레임 사이의 변화를 VQ 코드로 압축해 행동 없는 영상을 사전학습에 씁니다. UniVLA는 DINOv2 특징을 복원 목표로 쓰고 코드북 16개를 둡니다. METIS의 시각 동역학은 이 설계를 거의 그대로 따르고(|C_v| = 16, DINOv2 ViT-B/14 reg, 공간·시간 transformer), 인코더 입력에 손 동작 특징을 더한 점이 다릅니다.
- **잔차 양자화:** RQ-VAE(Lee et al., 2022)의 코드북 공유·다단계 잔차 구조를 손끝 궤적에 씁니다. 코드는 `vector-quantize-pytorch` 계열의 ResidualVQ(k-means 초기화, 죽은 코드 재시작, 코사인 유사도)를 씁니다.
- **사람 영상으로 VLA 사전학습:** EgoVLA(MANO 손 행동 공간), Being-H0(손 동작 토큰화, UniHand), H-RDT(사람 손 작업 데이터로 양팔 로봇 사전학습). METIS는 손끝 위치와 손목 자세를 통일 공간으로 쓰고, 여러 원천을 섞은 점을 차별점으로 듭니다.
- **사람·로봇 공동 학습:** HAT(Humanoid Policy ~ Human Policy, PH2D 데이터)와 MotionTrans는 직접 모은 사람 데이터와 로봇 데이터를 같은 공간에서 섞습니다. METIS의 사전학습은 이 두 계열(인터넷 사람 데이터 + 자체 수집 + 로봇)을 합친 형태입니다.
- **추론과 행동의 전환:** OneTwoVLA의 적응 추론과 확률 구간 감독을 따라 [BOR]/[BOD] 게이트와 식 2를 둡니다.

## 2. 가까운 대안과 차이

| 방법 | 행동 표현 | 사람 데이터 쓰는 법 | METIS와의 차이 |
|---|---|---|---|
| UniVLA | 영상 잠재 행동(VQ 16) + 디코더 | 행동 없는 영상 | METIS는 손 궤적을 따로 RQ로 토큰화하고 통일 행동 공간으로 연속 행동을 감독 |
| Being-H0 | 손 동작 토큰(파트별 양자화) | MANO 기반 대규모 사람 영상 | METIS는 MANO 매개변수 대신 손끝 위치, 로봇 데이터를 사전학습에 섞음 |
| EgoVLA | MANO 손 행동, 로봇으로 리타게팅 | 1인칭 사람 영상 | 행동 공간 정의가 다름(METIS는 손끝 위치 + 손목 6D) |
| GR00T N1.5 | 확산 행동 헤드 + 잠재 행동 | 사람·휴머노이드 데이터 | 기준선. METIS 실험에서는 관절 공간, LLM·시각 고정, 10k 단계로 미세조정 |
| π0.5 | FAST 이산 + flow 연속 | 사람 데이터 없음(로봇·웹) | 기준선. 손목 자세 + 손 관절, 청크 10 |
| OpenVLA-OFT | L1 회귀 연속 헤드, 병렬 복호 | 없음 | 기준선. 관절 공간 26차원 |

## 4. 구성 요소별 출처와 코드 자료 (확인 2026-12-23)

| 구성 요소 | 출처 | METIS 저장소에서의 위치 |
|---|---|---|
| VLM | Prismatic `prism-dinosiglip-224px+7b` | `metis/models/`, `metis/extern/hf/` |
| 시각 동역학 | UniVLA 잠재 행동 모델 | `motion_tokenizer/genie/modules/motion_tokenizer.py` (`vq_video`, 코드 16개) |
| 손 동작 인코더 | 다중 스케일 TCN + 궤적 자기주의(HF_Pose) | `motion_tokenizer/genie/modules/hand_encoder/` |
| 잔차 양자화 | RQ-VAE, ResidualVQ | `motion_tokenizer/genie/modules/rq.py`, `vector_quantize.py` |
| 행동 디코더 | MAP 풀링 + 선형 헤드(UniVLA 디코더와 같은 형태) | `metis/extern/hf/modeling_prismatic.py` `ActionDecoder` |
| FAST 비교 | FAST 토크나이저 | `metis/vla/fast_action_tokenizer.py` |
| 데이터 로더 | OpenVLA RLDS / OXE 혼합 | `metis/vla/datasets/rlds/` |
| 리타게팅·IK | Pinocchio 반복 IK(부록 A.6), AnyTeleop(원격 조종) | 저장소에 없음 |

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 프로젝트 페이지 | https://aureleopku.github.io/METIS/ | - | 초록은 v1 문장 |
| 코드 | https://github.com/AureleoPKU/Metis | Apache-2.0 | 커밋 `d9d9f9c0feca088475309c1f544b978fc93f6aa9`, 2026-06-10 |
| 사전학습 체크포인트 | https://huggingface.co/Auroraky/METIS_Pretrained_Model | Apache-2.0(카드) | safetensors 3개, 약 15.1 GB |
| 동작 동역학 체크포인트 | https://huggingface.co/Auroraky/Motion_Dynamics_Model | 카드 표기 없음 | `epoch=2-step=300000.ckpt`, 약 2.66 GB |
| 사후학습 표본 | https://huggingface.co/datasets/Auroraky/Dexterous_json_data | 카드 표기 없음 | Pour Drinks 에피소드 7개, 약 527 MB |
| RoboBrain-3B 이식판 | https://github.com/FlagOpen/RoboBrain_Dex | - | 저장소 README가 가리킴, 이 분석에서 읽지 않음 |
