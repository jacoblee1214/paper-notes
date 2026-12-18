# 02 선행연구와 관련 자료 (ForceLDM, arXiv:2611.03294)

## 1. 계보

| 흐름 | 대표 작업 (논문의 참고문헌 번호) | ForceLDM과의 관계 |
|---|---|---|
| 흐름 매칭 VLA | π0([5]), π0.5([4]), GR00T N1·N1.5([3], [30]), RDT-1B([24]) | 등뼈와 행동 전문가는 π0이고, 부록 E.1은 GR00T N1.5의 행동 머리를 둘로 늘려 같은 증류를 적용합니다 |
| 힘을 입력으로 더하는 VLA·정책 | ForceVLA([46], MoE 융합), ForceVLA2([21]), TA-VLA([52], 토크 입력과 미래 토크 예측), FAVLA([22], 힘 적응 다중 속도), FoAR([11], 게이트), ForceMimic([25]), RDP([44], 느림-빠름), ManipForce([18]), FACTR 2([31], 관절 신호로 외력 추정) | 표 1·2의 기준선(π0 w/ Force, TA-VLA, ForceVLA)이 이 계열입니다. ForceLDM은 힘을 입력에 더하는 것에 더해 미래 힘을 교사의 특권 입력으로 씁니다 |
| 촉각·시각 융합 | 3D-ViTac([14]), TLA([10]), Tactile-VLA([15]), VLA-Touch([2]), VTLA([49]), TacVLA([50]), ViTacFormer([12]) | 고해상도 촉각 영상 쪽 흐름입니다. ForceLDM은 6축 힘만 씁니다 |
| 미래 영상·잠재 예측으로 행동 학습 | Seer([42], 예견 토큰과 미래 RGB 재구성), VPP([13]), DreamVLA([51]), UWM([56]), 세계 행동 모델([45]), FLARE([53], 미래 잠재 정렬), World guidance([39]), Being-H0.7([28]), Visual foresight([8]) | Seer w/ Force가 가장 강한 기준선입니다. FLARE처럼 미래 잠재를 맞추되, 고정 부호기가 아니라 미래 힘·광류를 받아 행동 손실로 학습하는 교사의 층 표현을 맞추는 점이 다릅니다 |
| 힘·촉각 세계 모델 | TacForeSight([47]), OmniVTA([54]), Dream-tac([27]), VT-WAM([41]) | 미래 영상과 촉각·힘을 함께 예측하는 쪽입니다. 논문은 이 방식이 동기화된 대규모 다중 모달 데이터와 큰 계산을 요구한다고 보고, 생성 없이 증류합니다 |
| 광류를 움직임 표현으로 | FlowVLA([55], 광류 색칠과 시각 사고 사슬), RAFT([40]), DPFlow([29]) | 미래 움직임 표현을 광류 색칠 영상으로 만드는 방식을 FlowVLA에서 가져옵니다. 코드의 크기 정규화 함수는 VideoJAM의 크기 계수(σ = 0.08)라고 적습니다(`04` D10) |
| 표현 정렬 | Spatial Forcing([20], VLA 중간 층을 3차원 표현에 정렬) | 중간 층 정렬로 보조 지식을 넣는 같은 형태입니다 |
| 특권 정보 교사-학생 증류 (논문이 인용하지 않은 가까운 계열) | Learning by Cheating(Chen 외, CoRL 2019), RMA(Kumar 외, RSS 2021) | 학습 때만 있는 정보를 가진 교사를 현재 관측만 가진 학생으로 옮기는 구조입니다. ForceLDM은 교사와 학생을 함께 학습하고, 행동 대신 중간 층 표현을 맞춥니다 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 등뼈와 행동 전문가 | π0([5]), PaliGemma(SigLIP + Gemma 2B), Gemma 300M | openpi 코드를 바탕으로 함(저장소 README) |
| 흐름 매칭 손실과 시간 분포 | π0([5]) | 코드는 openpi의 Beta(1.5, 1). 논문 식 7은 균등(`04` D2) |
| 힘 이력 토큰 | TA-VLA([52]) 계열의 힘 토큰을 행동 전문가에 넣는 방식 | 코드는 Linear(60 → 1024) 한 층, 4프레임 간격(`04` D4) |
| 미래 힘 토큰 | 논문 고유 | 미래 32걸음 × 6축을 한 층으로 토큰 하나 |
| 미래 광류 | RAFT([40]) + FlowVLA식 색칠([55]) + SDXL-VAE([34]) | 광류는 미리 계산해 영상으로 저장(`04` D10) |
| 질의 압축기 | Q-Former식 교차 주의 | 학습 질의 16개, 두 시점 잠재 토큰 392개 |
| 다층 코사인 정렬과 기울기 멈춤 | 표현 정렬 계열(Spatial Forcing [20], FLARE [53]) | 층 8·12·16, 힘·움직임 투영기 따로 |
| 점진적 잡음 주입 | 논문 고유 (학습 질의에 RMS 척도 잡음, 진행률 시간표) | 기본 학습 설정에서는 꺼짐(`04` D1) |
| 기준선 구현 | π0 w/ Force, TA-VLA([52]), Seer([42])는 같은 프레임워크, ForceVLA([46])는 공식 코드 | 기준선 코드는 저장소에 없음(`04` D12) |

## 4. GitHub와 코드 자료 (확인 2026-12-18)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (ForceLDM-code)** | https://github.com/tpy001/ForceLDM-code | Apache-2.0 | 별 2, 포크 2 / 2026-11-22 | 생성 2026-10-31, 기본 가지 `forceldm`. 커밋 `9345d81672b777137c077280d20022e7ea265015`. openpi 기반 JAX 구현, 학습·광류 전처리·서빙. `repo/`에 얕게 받아 정적으로만 읽음 |
| 프로젝트 페이지 | https://tpy001.github.io/ForceLDM/ | - | - | 초록, 방법, 결과 요약(87.1%, 68.9%, VGA 85.0%), 시연 영상, BibTeX, 논문 PDF(arXiv v1과 같고 체크리스트 포함) |
| 데이터셋 | https://huggingface.co/datasets/PeiYuan001/forceldm-dataset | 카드에 표기 없음 | 수정 2026-10-31 | 474편, 362,339프레임, 여섯 과제, LeRobot v2.1, 9.56 GB(머리 영상 6.71 GB, 손목 2.50 GB, 광류 0.23 GB, Parquet 0.10 GB, 메타 약 2.4 MB). 받지 않음 |
| π0 기본 체크포인트 | gs://openpi-assets/checkpoints/pi0_base | 확인하지 않음 | - | 파일 33개, 12.0 GB(GCS 목록). 받지 않음 |
| SDXL-VAE | https://huggingface.co/stabilityai/sdxl-vae | MIT | - | README가 받는 `diffusion_pytorch_model.bin`은 334.7 MB. 받지 않음 |
| openpi | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | - / 2026-08-24 | 바탕 프레임워크 |
| TA-VLA 코드 | https://github.com/ZZongzheng0918/TA-VLA | Apache-2.0 | - / 2025-10-25 | README 감사 대상. 읽지 않음 |
| neurips.cc | https://neurips.cc/virtual/2026/poster/156065 | - | - | 포스터 페이지(제목·저자 일치) |

- 기준선 네 가지와 소거 변형 일부, 그림 5 탐침, Piper-X 구현, 평가·로봇 실행 코드, 학습된 체크포인트는 논문과 저장소에 없습니다(2026-12-18 확인, `04` D12).
