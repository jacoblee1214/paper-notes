# 02 선행 연구와 관련 분석 (VolCo, arXiv:2610.10197)

## 1. 계보

| 갈래 | 대표 | VolCo와의 관계 |
|---|---|---|
| 표면 접촉 확률 | ContactOpt [10], GraspTTA [17], S²Contact [36] | 물체 표면 점마다 접촉 확률만 둠. VolCo의 c_x = min{d0²/d², 1}이 ContactOpt 꼴 |
| 부위·앵커 표지 | CPF [40], ContactGen [24]의 부위 + 방향, Morales 외 [27] | 표면 점에 손 부위 번호를 더함. 표 1의 ContactGen 행 |
| 연속 표면 대응 | CSE [28], ManiDext [44] | 표면 점에 손 표면 좌표(CSE)를 담음. VolCo는 같은 4차원 CSE를 표면 밖 격자점까지 넓힘. 표 1의 가장 가까운 기준선 |
| 접촉 힘 | Force-Aware Contact / FAGrasp [6] (AAAI, 같은 1저자) | 표면 접촉에 힘을 더하고 안정성 손실을 둠. VolCo의 L_stability가 이 손실에 여유 변수를 더한 것 |
| 3D 장 표현 | Grasping Field [19], G-HOP [43]의 SDF 격자, GrabNet [34]의 BPS, gSDF [5] | 손과 물체를 공통 공간에 놓지만 해상도나 템플릿 맞춤이 한계라고 논문이 봄 |
| 국소 격자 모자이크 | Mosaic-SDF [42] | 물체 표면을 작은 SDF 격자들로 덮는 생각을 가져옴. VolCo는 격자에 손 대응을 더함 |
| 잠재 확산 파지 생성 | LDM [31], Scene Diffuser [15], Liu 외 [23], LatentHOI [21], FastGrasp [38], GraspDiff [49] | 확산 틀과 점 조건 UNet. 표 4 행 1(점 접촉 확산)은 [23]의 구조 |

## 2. 구성 요소별 출처

| 구성 | 출처 | 바꾼 점 |
|---|---|---|
| 접촉값 식 | ContactOpt [10] | d0를 격자 간격의 절반으로 둠 |
| 손 표면 좌표 | CSE [28], ManiDext [44] | 4차원. 공식 저장소에 `hand_cse_4.ckpt`가 들어 있음 |
| 부피 배치 | Mosaic-SDF [42] | 부피 크기를 1 cm로 고정. 공식 코드는 물체 꼭짓점에서 최원점 표집으로 중심을 고름 |
| 3D VAE | 3D U-Net [7], 3D VAE [2] | 물체 SDF 격자를 여러 단계에서 이어 붙이는 조건부 VAE |
| 확산 UNet | Scene Diffuser [15], MDM [35] | 손 잠재 가지와 단방향 교차 어텐션 |
| 안정성 손실 | FAGrasp [6] | ±1 mm 여유 변수, 이웃 점 수로 힘을 나눔 |
| 평가 지표 | GraspTTA [17], ContactGen [24], FastGrasp [38], FAGrasp [6] | CA(접촉 면적)를 새로 둠 |
| 시뮬레이션 변위 | ObMan 계열 PyBullet 절차 | 볼록 분해를 CoACD로 함(`04` D11) |

## 4. 코드와 자료 (확인 2026-12-21)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 공식 저장소 | https://github.com/chzh9311/volco | 저장소 라이선스 파일 없음 | 커밋 `47cb5caaf93d51455355942c945ea738ca5922ea`(2026-11-23). 학습 세 개(VolumeVAE, HandVAE, VolCoDiff)와 평가 코드, Hydra 설정, 손 CSE 체크포인트. MANO와 GRAB은 따로 등록해 받아야 함 |
| 프로젝트 페이지 | https://chzh9311.github.io/volco_project/ | - | 읽지 않음(논문과 저장소로 충분) |
| 학습된 가중치 | 저장소 README의 Google Drive 폴더 | 확인 안 함 | 받지 않음 |
| GRAB, GrabNet 전처리 | https://grab.is.tue.mpg.de , https://github.com/otaheri/GRAB | 데이터 등록 필요 | 받지 않음 |
| MANO v1.2 | https://mano.is.tue.mpg.de | 등록·동의 필요 | 받지 않음 |

## 5. 열린 질문

- 기준선(GrabNet, ContactGen, FastGrasp, FAGrasp, GraspTTA)의 표 2·3 수치를 같은 평가 코드와 같은 표본 수로 다시 쟀는지, 원 논문 값을 가져왔는지 논문과 저장소에 없습니다.
- 표 1의 ContactOpt, ContactGen, ManiDext 복원은 같은 초기화 규칙(부록 C.3)과 같은 최적화기로 돌렸다고 적혀 있지만 그 코드는 저장소에 없습니다.
