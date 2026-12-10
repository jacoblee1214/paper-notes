# 02. 선행연구와 자료: Metric-VLA

## 1. 계보: 논문이 어디에 서 있는가

논문은 세 흐름이 만나는 곳에 위치를 잡습니다(1절, 2절).

| 흐름 | 대표 연구(논문 인용 번호) | Metric-VLA와의 관계 |
|---|---|---|
| 장면 중심 VLA와 세계 행동 모델 | RT-2 [77], OpenVLA [32], π0 [5], π0.5 [4], OpenVLA-OFT [31], Octo [18], Fast-WAM [64], Cosmos Policy [33] | 전체 장면의 전역 인코딩에서 행동을 만들고 대상 물체 상태는 암묵적입니다. 이 논문의 기준선과 기반(π0.5)입니다. |
| 3D 입력 VLA | PointACT [9], SpatialVLA [46], GeoVLA [53], 3D-VLA [71] | 깊이와 점군을 넣지만 여전히 장면 전체의 표현입니다. 표 1에서 RGB-D 기준선으로 쓰입니다. |
| 물체 중심 조작과 계획 | 점 궤적·광류·물체 궤적(Track2Act [3], ATM [61], Flow [63], SPOT [23]), 시각 프롬프트(ControlVLA [37], ObjectVLA [76]), 목표 이미지·변환(Goal-VLA [8], Imagine2Act [20]), 제약 최적화(VoxPoser [24], ReKep [25], TSR [2]) | 물체 중심 움직임이나 목표 구조를 드러내지만 "추적한 자세와 목표 사이의 변하는 계량 오차"를 정책에 먹이지는 않는다는 것이 논문의 구분입니다. |
| 언어에서 목표 자세로 | Open6DOR [14], SoFar [45], 위치·자세 재배치 폐루프 VLM 에이전트 [1] | 의미 공간 명령을 3D 위치와 방향으로 옮기는 점은 같고, 실행이 개루프(GSNet [56] 파지 후보 + IK + OMPL [52])라는 점이 다릅니다. 표 1의 계획기 기준선이 이 구성을 정답 자세로 돌린 것입니다. |
| 정책 속 물체 자세 | Pose-VLA [39], MBA [51], 계량 상호작용 모델 [58], 지속 3D 물체 토큰 [49] | 가장 가까운 동시기 연구입니다(아래 §2). |

## 2. 가장 가까운 대안 (논문이 직접 거론한 것)

1. **Pose-VLA [39] (RSS 2026).** 3D 자세를 보조 과제로 사전학습하지만 행동 미세조정에서 감독을 버려 자세가 특징 속에 암묵적으로만 남는다고 논문이 설명합니다(2절). Metric-VLA는 자세를 추론 입력으로 매 덩어리 갱신합니다.
2. **Acting in Meters [58] (arXiv:2609.18243).** 계량 말단-물체 상호작용을 행동과 함께 모델링합니다. 논문은 "유사한 방향"으로 인용하고 직접 비교는 하지 않습니다.
3. **Persistent 3D Object Tokens [49] (arXiv:2607.18016).** 휴머노이드 VLA에서 갱신되는 3D 물체 기록을 행동 조건과 검증에 씁니다. Metric-VLA는 "언어가 지정한 물체 목표까지 남은 이동과 회전"에 초점을 둔다고 구분합니다(1절).
4. **MBA [51].** 물체 운동을 개루프로 예측해 조건으로 씁니다(추적 없음).
5. **SoFar [45]와 Open6DOR [14].** 언어 → 자세 변환의 최근접 선행이고 표 1의 계획기 기준선 출처입니다.

이 논문의 새로움은 요소 각각(자세 추정, 추적, VLA 조건화)이 아니라 **조합**에 있습니다. 두 포즈 토큰(현재, 잔차)을 매 덩어리 갱신하는 폐루프 구성과, 이를 평가하려고 만든 계량 벤치마크가 기여로 제시됩니다(1절 기여 목록).

## 4. 공식 코드, 프로젝트, 관련 저장소 (확인 2026-12-10)

| 자료 | 링크 | 라이선스 | 별 / 마지막 푸시 | 비고 |
|---|---|---|---|---|
| **공식 저장소 Metric-VLA** | https://github.com/colin-de/Metric-VLA | 없음(라이선스 파일 없음) | 별 3, 마지막 푸시 2026-11-30, 커밋 1개 (`721f52bd4e2420900dedd192cd1fc4236b739afc`) | README, `assets/`(teaser.png와 GIF 4개, 합계 약 7.6 MB)만 있음. README: "Code, model weights, and the LIBERO-Pose / ROP benchmarks will be released here." |
| 프로젝트 페이지 | https://colin-de.github.io/Metric-VLA/ | 사이트 CC BY-SA 4.0 | - | 영상 4개, 표 1 재게시. "Weights (soon)" 표시 |
| 시작 자세 추정기 OPT-Pose | https://github.com/colin-de/OPT-Pose | 기타(NOASSERTION, LICENSE와 NOTICE 파일) | 별 22, 2026-11-27 | CVPR 2026 Findings 코드. Metric-VLA가 시작 자세 추정에 사용(3.2절). 읽지 않고 실행하지 않음 |
| π0.5 기반 openpi | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | 별 14,904, 2026-08-24 | 논문이 미세조정한 "공개 π0.5 LIBERO 체크포인트"의 출처로 보임(저장소 이름은 논문에 없음, 추정) |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | 별 2,607, 2025-03-15 | LIBERO-Pose의 MuJoCo 기반 |
| SoFar | https://github.com/qizekun/SoFar | 없음 | 별 259, 2025-06-30 | 계획기 기준선의 실행 프레임워크 |
| Open6DOR | https://github.com/Selina2023/Open6DOR | Apache-2.0 | 별 74, 2025-01-08 | 언어 → 6D 목표 선행 |
| OpenVLA-OFT | https://github.com/moojink/openvla-oft | MIT | 별 1,455, 2025-09-09 | 기준선 |
| Cosmos Policy | https://github.com/NVlabs/cosmos-policy | Apache-2.0 | 별 899, 2026-01-23 | 기준선(표 1의 최고 기준선) |
| SAM 2 | https://github.com/facebookresearch/sam2 | Apache-2.0 | 별 20,324, 2026-05-30 | 주체 마스크와 점 전파(3.2, 3.4절) |
| TAPNext / TAPNet | https://github.com/google-deepmind/tapnet | Apache-2.0 | 별 2,284, 2026-11-02 | TAPNext 계열 점 추적. 논문의 TAPNext++ [28]의 직접 저장소인지는 확인하지 않음 |
| DINOv3 | https://github.com/facebookresearch/dinov3 | 기타(NOASSERTION) | 별 11,901, 2026-11-02 | 고정 특징 추출기 |
| LIBERO-Pose, ROP 벤치마크, 가중치 | 저장소 README가 "will be released here"라고 적음 | - | - | 2026-12-10 기준 확인할 수 있는 공개 자료 없음 |

## 5. 구성 요소별 출처

| 구성 요소 | 출처 | 논문 절 |
|---|---|---|
| 정책 기반 | π0.5 [4], 공개 π0.5 LIBERO 체크포인트에서 30k 스텝 미세조정 | 5.1절 |
| 시각 특징 | DINOv3 [50], SigLIP [66], T5 [47] | 3.2절 |
| 마스크 | SAM 2 [48] | 3.2, 3.4절 |
| 시작 자세 | OPT-Pose [38] (같은 저자 그룹) | 3.2절 |
| 연속 회전 표현 | 6D 표현 [75] | 3.3절 |
| 점 추적 | TAPNext++ [28, 73] | 3.4절 |
| 강체 정합 | Kabsch [29] + RANSAC [17] | 3.4절 |
| 모드 전환 필터 | IMM [6] | 3.4절 |
| ROP 자세 주석 | WAPR [59] | 4.2절 |
| 물체 데이터 | HouseCat6D [27], Omni6DPose [67] | 4.1절 |
| 계획기 기준선 | SoFar [45], GSNet [56], OMPL [52] | 5.1절 |
