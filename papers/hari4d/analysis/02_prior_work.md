# 02. 선행연구와 관련 자료: HARI4D

참고문헌 번호는 논문 v1 기준입니다. 학회·연도는 논문 참고문헌 표기를 따랐고 따로 확인하지 않았습니다.

## 1. 연구 계보

HARI4D는 세 흐름이 만나는 자리에 있습니다.

1. **단안 영상의 전신 사람-물체 상호작용(HOI) 4D 복원.** 물체 가정이 점점 풀립니다. 템플릿 기반 VisTracker [69](CVPR 2023, 보이는 부분을 고려한 추적)와 PHOSA [84] → 카테고리 안에서 새 인스턴스를 복원하는 InterTrack [72](3DV 2025)와 PICO [9] → 카테고리 무관 CARI4D [73]. HARI4D는 이 마지막 줄을 직접 이어받고, CARI4D를 주 비교 대상으로 삼습니다. 이들은 사람을 SMPL-H류 몸으로만 다루고 손가락 관절은 복원하지 않습니다(서론, 2절).
2. **손-물체 복원과 손 정련.** 단일 이미지·영상에서 손과 손에 든 물체를 복원하는 gSDF [8], HOLD [13] 등은 몸이 없습니다. ContactOpt [15], TOCH [89], GeneOH Diffusion [35], GEARS [90]은 주어진 거친 손 자세를 물체 표면에 맞춰 다듬습니다. HARI4D의 TouchNet은 GEARS의 "관절 주변 국소 표면" 아이디어와 같은 방향이고, 최적화 대신 학습한 시공간 트랜스포머로 한 번에 정련한다는 점이 다릅니다.
3. **몸 + 손을 함께 다루는 최근 연구.** HA-HOI [86](손 추정을 몸에 합치고 손목·손가락을 최적화), GraspHOI [23](단일 이미지에서 팔·손가락을 최적화, 같은 제1저자의 이전 연구), GRIP [54](주어진 몸·물체 운동에서 팔을 노이즈 제거하고 손가락을 합성). 논문은 이들과의 차이를 "테스트 시 최적화가 아니라 피드포워드 정련"으로 요약합니다(2절 끝).

정련 구조의 직접 선행은 **GRAFT** [83](장면 기하를 질의하며 사람 자세를 반복 정련)이고, 표 3 행 d에서 재학습해 비교합니다. 물체 추적은 **FoundationPose** [63]와 그 Kalman 변형 FoundationPose++ [75] 위에 있습니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 사람 초기 자세 | SAM 3D Body [77] → Momentum Human Rig(MHR) [14] → SMPL-X 변환 | 사람 입력. CARI4D의 원래 입력 NLF [50]를 이 모델로 교체해 기준선을 돌림(7절) |
| 미터 깊이와 카메라 | MoGe-3 [24] | 첫 프레임 K를 고정. 깊이는 몸에 정렬(3.1절) |
| 접촉 플래그 | HOI-DETR [10] | 손별 이진 접촉(점수 임계 0.3, 6.1절) |
| 물체 메시와 크기 | SAM 3D [5] + FoundationPose [63]의 등록·점수 | 휴식 프레임 B, 접촉 프레임 A(3.1, 6.1절) |
| 물체 추적 | FoundationPose [63] 정련기 + FiLM [46] 역사 조건 + FoundationPose++ [75] Kalman | 미세조정 GRAB 렌더 + HO3D [17] |
| 푸리에 특징 | Tancik 외 [32] | 코드에서는 주파수가 학습되는 변형(`04` D 항목) |
| ReachNet / TouchNet 구조 | 시공간(시간·공간 교대) 어텐션, PointNet, 양방향 GRU | RoPE는 6.3절 |
| 학습 데이터 | GRAB [52], BEHAVE [3], HO3D [17] | ARCTIC [12]은 평가 전용 |
| 평가 | CARI4D [73] 지표, VisTracker [69] 창 정렬, 접촉 F1 [62] | 침투·부유·MJ2O는 이 논문이 새로 정의 |
| 기준선 | InterTrack [72], CARI4D [73], GraspHOI [23] | 세 기준선 모두 저자 그룹의 연구(7절). 공식 코드·체크포인트로 실행했다고 서술 |

## 4. GitHub와 코드 자료 (확인 2026-12-17)

| 자료 | 링크 | 라이선스 | 별 | 마지막 푸시 | 비고 |
|---|---|---|---|---|---|
| **공식 코드 (HARI4D)** | https://github.com/xiexh20/HARI4D | 사용자 정의 비상업 연구용(LICENSE 파일, GitHub 표시는 NOASSERTION) | 60 | 2026-12-05 | 커밋 `0844768f867f1f7f1c9ee1674617c5d7c36c5a2f`, 얕은 clone으로 정적 읽기만. 추론(object tracking, ReachNet, TouchNet, 후처리)과 데모는 공개, ARCTIC·BEHAVE 평가 스크립트와 학습 스크립트는 TODO |
| 프로젝트 페이지 | https://virtualhumans.mpi-inf.mpg.de/hari4d/ | - | - | - | 영상 비교(CARI4D, InterTrack), 실행 시간 막대(RTX 5090), BibTeX. 학회 표기 없음 |
| 체크포인트 목록(Hugging Face) | https://huggingface.co/simonkim117/HARI4D | 표기 없음 | - | 2026-12-05 | `tracker.pth` 69.7 MB, `reachnet.pt` 26.4 MB, `touchnet.pt` 13.0 MB, 데모 클립 3개(0.1–1.2 GB). 파일 목록 메타데이터만 확인, 받지 않음 |
| GraspHOI | https://github.com/SimonKim4100/GraspHOI | MIT | 0 | 2026-12-05 | 저장소 설명이 "Official implementation of GraspHOI"(제1저자 이전 연구, ref. [23]) |
| CARI4D | https://github.com/NVlabs/CARI4D | 별도 라이선스 파일(GitHub 표시 NOASSERTION) | 242 | 2026-08-17 | 설명에 "[CVPR 2026]" 표기 |
| InterTrack | https://github.com/xiexh20/InterTrack | NOASSERTION | 44 | 2026-10-05 | 설명에 "Official implementation" 표기 |
| VisTracker | https://github.com/xiexh20/VisTracker | 표기 없음 | 80 | 2023-06-10 | 템플릿 기반 추적 기준 |
| GRAFT | https://github.com/pradyumnaym/graft | NOASSERTION | 32 | 2026-11-15 | 설명에 "[ECCV 2026]" 표기 |
| HOI-DETR | https://github.com/AhmadDarKhalil/HOI-DETR | MIT | 221 | 2026-06-29 | 접촉 플래그 검출기 |
| SAM 3D Body | https://github.com/facebookresearch/sam-3d-body | NOASSERTION | 3,845 | 2026-02-19 | 사람 초기 자세. 가중치는 별도 내려받기 |
| SAM 3D Objects | https://github.com/facebookresearch/sam-3d-objects | NOASSERTION | 7,857 | 2026-06-02 | 물체 메시(코드 README는 물체 파일을 주지 않으면 이 모델이 만든다고 안내) |
| MHR | https://github.com/facebookresearch/MHR | Apache-2.0 | 942 | 2026-12-03 | Momentum Human Rig |
| MoGe | https://github.com/microsoft/MoGe | NOASSERTION | 3,244 | 2026-12-14 | MoGe-3 깊이·카메라 |
| FoundationPose | https://github.com/NVlabs/FoundationPose | NOASSERTION (NVIDIA 라이선스) | 3,754 | 2026-04-29 | 공식 저장소가 일부 파일을 복사해 둠(`VENDORED.md`, 커밋 e3d597b) |
| ARCTIC | https://github.com/zc-alexfan/arctic | NOASSERTION | 536 | 2026-03-04 | 평가 데이터 |
| BEHAVE | https://github.com/bharat-b7/BEHAVE | 표기 없음 | 16 | 2022-10-12 | 평가·학습 데이터 |
| GRAB | https://github.com/otaheri/GRAB | NOASSERTION | 409 | 2022-03-08 | 학습 데이터(손-물체 파지) |

데이터셋과 가중치는 받지 않았습니다. 사용 제약이 있는 라이선스(비상업 조항, 외부 모델 라이선스)는 `04` §4에서 정리합니다.
