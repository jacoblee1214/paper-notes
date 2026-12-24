# 02. 선행 연구와 관련 자료

## 1. 계보

stable-worldmodel(swm)은 새 방법이 아니라 기존 세계 모델·계획·평가 부품을 한 인터페이스로 묶은 플랫폼입니다. 줄기는 셋입니다.

1. **잠재 세계 모델 + 시험 시점 계획:** PlaNet·Dreamer 계열(재구성 목적) → TD-MPC/TD-MPC2(보상·가치 예측, [8]) → 표현 공간 예측(JEPA) 계열 DINO-WM [22](동결 DINOv2 패치), PLDM [19](VICReg 계열 다항 손실), LeWorldModel [21](SIGReg 한 항). 마지막 세 편이 이 논문의 Push-T 실험 대상이고, PLDM·LeWM은 저자가 겹칩니다(LeCun, Balestriero, Maes, Le Lidec, Scieur).
2. **표준 RL 라이브러리:** stable-baselines3 [62], CleanRL [63], mbrl-lib [64]. swm은 "모델 기반·세계 모델 쪽의 SB3"를 표방하고 SB3의 SAC를 기준선으로 씁니다(표 5).
3. **일반화·강건성 벤치마크:** D4RL [56], OGBench [39], Natural RL Environment [57], Distracting Control Suite [58], DMC-GB [59], DMC-VB [60]. swm은 이 환경을 다시 쓰고 FoV를 덧붙입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | swm에서의 형태 |
|---|---|---|
| 저장 형식 | Lance [26](LanceDB, 저자 Ayush Chaurasia 소속), HDF5, MP4, LeRobot [27] | `data/formats/` 6개 형식(lance, lance_video, hdf5, video, folder, lerobot) |
| 환경 API | Gymnasium [16] | `World`가 Gymnasium 환경을 `EnvPool`로 묶음 |
| 표집 solver | CEM [23], iCEM [29], MPPI [30], Predictive Sampling [28] | `planning/solver/` |
| 경사 solver | 경사 하강, PGD [31], GRASP [32], 라그랑주 | GRASP는 저장소에 없음(`04` D2) |
| 세계 모델 | DINO-WM [22](저장소 이름 `prejepa`), PLDM [19], LeWM [21], TD-MPC2 [8] | `wm/`, `scripts/train/` |
| GCRL | GCBC [33, 68], IQL·IVL [34] | DINOv2 패치 임베딩을 상태로 씀(원 구현과 다르다고 논문이 밝힘, 1076행 부근) |
| 정칙화 | VICReg [69], SIGReg(LeJEPA [20]) | PLDM·LeWM 손실 |

## 4. 가까운 대안 (논문이 인용하지 않은 것 포함)

| 대안 | 관계 | 인용 여부 |
|---|---|---|
| WorldMark [48], WorldTest [49] | 대화형 영상·행동 기반 세계 모델 평가 | 인용 |
| EB-JEPA [50] | JEPA 교육용 라이브러리 | 인용 |
| mbrl-lib [64] | 모델 기반 RL 라이브러리 | 인용("older, less-maintained") |
| TorchRL (arXiv:2306.00577) | PyTorch RL 라이브러리. 모델 기반 부품과 CEM·MPPI 계획기를 포함 | 인용 안 함 |
| CausalWorld (arXiv:2010.04296) | 로봇 물체 다루기(manipulation) 과제에서 질량·마찰·색·크기 등 인과 변수를 바꿔 일반화를 재는 벤치마크 | 인용 안 함 |
| Factor World (arXiv:2307.03659) | 모방 학습 일반화를 조명·배경·카메라·물체 요인별로 분해 | 인용 안 함 |
| THE COLOSSEUM (arXiv:2402.08191) | 물체 다루기 정책의 섭동 축 14개 일반화 벤치마크 | 인용 안 함 |

FoV 하나씩 바꿔 일반화 틈을 분해하는 설계는 Factor World·COLOSSEUM과 같은 생각이고, swm의 새 점은 이를 세계 모델 + 계획 평가에 붙이고 Atari처럼 내부를 못 바꾸는 환경에도 관측 래퍼로 넓힌 데 있습니다.

## 5. GitHub와 자료 (확인 2026-12-24)

| 자료 | 링크 | 라이선스 | 상태 | 비고 |
|---|---|---|---|---|
| 공식 코드 | https://github.com/galilai-group/stable-worldmodel | MIT (LICENSE "Copyright (c) 2026 GalilAI-group") | 별 2,358, 마지막 push 2026-10-02, 생성 2025-06-27 | main `21446f1ede6d5284e981bd7b47f432b994e6d812`(2026-10-02, 버전 0.1.1)과 태그 0.1.0 `56e64a6bef4036c52e5fcbf12cdce0ad638b0a66`(2026-05-25)을 정적으로 읽음 |
| 문서 사이트 | https://galilai-group.github.io/stable-worldmodel/ | - | 저장소 homepage 값 | 읽지 않음(저장소 `docs/`를 읽음) |
| 릴리스 | 0.0.1(2025-11-24) … 0.0.5(2026-02-24), 0.1.0(2026-05-26), 0.1.1(2026-06-06) | - | GitHub releases API | 논문(2026-05-20) 직후가 0.1.0 |
| Push-T 데이터 | https://huggingface.co/datasets/galilai-group/lewm-pusht (README가 벤치마크 데이터로 지목) | 확인 안 함 | 받지 않음 | LeWM 분석 기준 약 13.1 GB. 그림 3의 Lance 13.31 GB와 비슷한 크기 |
| 체크포인트 | `docs/baselines.md`의 Checkpoint 열이 모두 "NA" | - | - | 기준선 가중치 위치는 저장소에 없음 |
| OpenReview | https://openreview.net/forum?id=ApzyaGdg38 | - | - | 읽지 않음 |
