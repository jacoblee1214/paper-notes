# 02. 선행연구와 관련 저장소

## 1. 선행연구 계보 (구성 요소별 출처)

| 구성 요소 | 논문이 기대는 출처 | GaussPilot에서 하는 일 | 차이 (논문 서술 기준) |
|---|---|---|---|
| 평가 벤치마크 | NAVSIM [10], v2/EPDMS [3] (pseudo-simulation), NavSafe-∞ [1] | 개루프 PDMS, EPDMS와 폐루프 DS, SR | NavSafe-∞는 2026-09 arXiv(2609.26618)의 새 벤치마크 |
| 가우시안 장면 표현과 인코더 | GaussianFormer [21, 22], GaussianFusion [39] (NeurIPS 2025) | 고정된 GaussianFusion 인코더의 토큰을 그대로 사용 | GaussianFusion은 현재 프레임 토큰으로 궤적을 정제. GaussPilot은 그 토큰의 시간 예측을 추가 |
| 특징 공간 예측 | DINO-Foresight [27] | GSF가 교사 토큰(미래 센서 → 같은 인코더)을 증류 대상으로 사용 | DINO-Foresight는 이미지 특징, 여기서는 가우시안 슬롯(특징 + 기하) |
| 가우시안 세계 모델 | GEM [6], GaussianDWM [11], Gaussian-based world model [13], 점유 예측 계열 [2, 14, 22] | 미래 가우시안을 점유나 영상으로 디코딩하지 않고 계획에 직접 사용 | 디코더는 시각화와 진단(부록 D–E)에만 씀 |
| 후보 궤적과 점수화 | Hydra-MDP [34], GTRS [36], DriveSuprim [52], DrivoR [28], 확산·흐름 [37, 48, 69] | 후보 64개를 시뮬레이터 부분점수를 흉내 내는 학습된 점수기로 선택 | 점수기가 후보 조건 질의로 공유 예측에 어텐션 |
| 후보 조건 세계 모델 | WoTE [32] (후보마다 BEV 미래 롤아웃과 보상 모델), World4Drive [62] (의도마다 잠재 예측) | 후보마다 따로 롤아웃하지 않고 하나의 예측을 공유 | 공유 예측은 ego 행동이 다른 객체의 미래에 영향을 주지 않는 비반응 가정과 맞물림(`03` K9) |
| 시뮬레이터 점수로 학습한 평가기 | Hydra-MDP 계열 [34, 42] | LSP: 부분점수에 BCE(식 9) | 입력이 교사 토큰이 아니라 실제 GSF 예측이라 점수기가 예측 오류를 보고 학습 |
| 점수 기반 궤적 최적화 | 미분 가능한 모션 계획 [23], RL 기반 [41, 49, 66, 69] | 점수의 기울기를 제어 입력과 운동학 전개를 통해 PTG로 전달(식 10) | 버퍼 최고 궤적에 대한 BC 항(λ_bc = 0.8^r 감쇠) |
| 폐루프 대비 | RAD [15] (3DGS RL), 3DGS 시뮬레이터 계열 [17, 50, 63, 64] | NavSafe-∞로 평가만 하고 학습에는 쓰지 않음 | 학습은 로그된 미래와 비반응 PDM 점수기 |

## 2. 코드와 저장소 (GitHub 표)

확인일 2026-12-10. `gh api`로 메타데이터만 확인했고 이 저장소의 어떤 코드도 실행하지 않았습니다.

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 관계와 상태 |
|---|---|---|---|---|
| **GaussPilot 공식 코드** | 찾지 못함 | - | - | 논문 본문, arXiv 코멘트, 프로젝트 페이지 어디에도 코드 링크가 없고, GitHub 검색에서도 이 논문의 코드 저장소를 찾지 못했습니다(2026-12-10 기준). 그래서 `repo/`는 만들지 않았고 코드 대조(D 항목) 대신 주장 검증을 했습니다 |
| 프로젝트 페이지 | https://gausspilot.github.io/ | 사이트 하단 "© 2026 The GaussPilot authors" | - | 영상과 표(논문과 같은 값, `03` V16). 페이지 저장소 GaussPilot/gausspilot.github.io(별 0, 마지막 push 2026-12-07)는 사이트 파일만 있습니다 |
| GaussianFusion (고정 인코더 출처) | https://github.com/Say2L/GaussianFusion | Apache-2.0 | 103 / 2025-10-28 | GaussPilot이 인코더를 빌려 옴(§1, §4.1). 최신 커밋 2ac1afc… (확인만, 클론하지 않음). GaussPilot이 쓴 체크포인트와 같은지는 확인하지 못함 |
| NAVSIM (개루프 평가) | https://github.com/autonomousvision/navsim | Apache-2.0 | 1,158 / 2025-10-27 | PDM 점수기와 PDMS, EPDMS 구현. 논문은 "devkit 1.1.0"과 "수정된 공식 EPDMS"를 씀 |
| NavSafe-∞ (폐루프 평가) | https://github.com/VAIL-UCLA/NavSafe-infty | Apache-2.0 | 69 / 2026-12-06 | 280개 시나리오, 28개 사건 유형, 도구 상자와 점수 계산. 데이터셋은 Hugging Face에 있고 README 기준 v0.2.0에서 약 0.43 TB. 이 분석에서는 받지 않음 |
| WoTE (가장 가까운 비교 방법) | https://github.com/liyingyanUCAS/WoTE | Apache-2.0 | 276 / 2025-06-29 | 후보마다 BEV 미래를 롤아웃해 점수화(ICCV 2025) |
| DINO-Foresight (특징 예측 방식) | https://github.com/Sta8is/DINO-Foresight | MIT | 183 / 2026-10-26 | 고정된 비전 인코더 특징을 예측하는 방식의 출처 |
| DiffusionDrive (비교 방법) | https://github.com/hustvl/DiffusionDrive | MIT | 1,550 / 2025-12-08 | 표 1, 2의 기준선 |
| Hydra-MDP (점수기 학습 선행) | https://github.com/NVlabs/Hydra-MDP | 라이선스 정보 없음(API) | 423 / 2024-08-30 | 시뮬레이터 점수 증류의 선행 |

- NavSafe-∞ README는 2026-11에 데이터 개정(v0.2.0, 시나리오마다 한 번의 20 s 재구성)이 있었고 첫 릴리스는 `v1-4x5s` 개정으로 남아 있다고 적습니다. GaussPilot 논문이 어느 개정으로 평가했는지는 본문에 없습니다(`03` K11).

## 4. 참고: 이 논문의 주장이 기대는 선행 결과

- GaussianFusion[39]의 NAVSIM v1 PDMS 92.0이 비교 기준입니다. GaussPilot은 같은 인코더를 쓰므로 +1.9는 인코더 외 구성 요소의 효과로 읽혀야 하는데, 표 3은 그 가운데 미래 예측의 몫을 1.6으로 줍니다(`03` K3).
- DINO-Foresight[27]처럼 고정 인코더 특징 공간에서 예측하면 픽셀 디코딩 없이 정보를 유지한다는 전제입니다. 부록 E는 이 전제가 이동 차량에서 약하다는 것을 보여 줍니다(차량 디코더 AP가 +4 s에 0.31).
- "예측이 완벽하지 않아도 계획은 가능하다"는 주장은 논문 안에서만 시험됩니다(그림 3의 주입 오류, 그림 4의 자연 오류). 다른 연구와의 비교 실험은 없습니다.
