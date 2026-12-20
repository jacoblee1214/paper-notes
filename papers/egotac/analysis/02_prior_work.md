# 02 선행연구와 관련 자료 (EgoTac, arXiv:2608.15060)

## 1. 계보

| 흐름 | 대표 연구 (논문 참고문헌 번호) | EgoTac과의 관계 |
|---|---|---|
| 영상에서 압력·힘 추정 | PressureVision [14], PressureVision++ [13], EgoPressure [47], 손톱 영상으로 손끝 힘 [4, 9], 손-물체 추적으로 힘 추정 [35, 36] | 실험실 설정이나 손끝 같은 국소 영역에 머문다고 보고, 손 전체와 무제약 영상으로 넓히려 함 |
| 접촉 추정 | ContactDB [3], ContactOpt [15], BSTRO [19], DECO [40], HACO [21] | 도메인 밖 접촉의 기준선. 접촉 표지 생성(1 cm 거리 문턱)도 HACO를 따름 |
| 시뮬레이션 감독 | Use the Force, Luke [8], ForceMap [17] | 물리 엔진 감독의 sim-to-real 격차를 피하려고 실측 장갑 데이터를 씀 |
| 촉각이 있는 사람 데이터 | ActionSense [6], PressureVisionDB [14], EgoPressure [47], OpenTouch [39], FEEL [7] | 표 1의 비교 대상. OpenTouch는 도메인 밖 힘 동역학 평가에 씀 |
| 1인칭 손-물체 데이터 | Ego4D [16], EPIC-KITCHENS [5], EgoPAT3D [27], HOI4D [31], FPHA [12], TACO [30], HOT3D [1], HO-Cap [41], OakInk2 [44], EgoDex [18], H2O [24], ARCTIC [10] | 접촉 전용 원천(학습 5개, 평가 2개)과 zero-shot 정성 예시의 출처 |
| 통일 촉각 표현 | UniTacHand [45] | 장갑 센서를 MANO 꼭짓점으로 옮기는 영역 패치·쌍선형 사상을 따름 |
| 사람 영상으로 로봇 학습 | EgoMimic [22], 사람-로봇 전이 [23], Being-H0 [33], EgoScale [48], MotionTrans [42] | 촉각 없는 사람 데이터에 힘·접촉 표지를 붙이는 동기 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 시각 인코더 | DINOv2-B [34] (`vit_base_patch14_dinov2.lvd142m`, timm) | 학습률 배수 0.1로 미세조정 |
| 프레임 안 토큰 모으기 | timm `AttentionPoolLatent`(다중 헤드 주의 풀링) | 논문 그림 3에는 따로 그려져 있지 않음(`04` D7) |
| 시간 모으기 | 학습되는 질의 1개의 교차 주의(`AttentivePooler`) | §4.2의 "learnable temporal token" |
| 디코더 | Diffusion Policy 계열 `TransformerForDiffusion`을 고친 AdaLN 변형(`TransformerForDiffusionAdaLN`), 블록은 파일 이름이 `rdt_block.py`인 DiT 블록(RMSNorm, q·k 정규화) | 시간 단계 0으로 고정한 직접 예측. 확산 학습은 쓰지 않음(`04` D7) |
| 손 표현 | MANO [38] | 손마다 꼭짓점 778개 |
| 접촉 표지 | 손·물체 메시 최소 거리 문턱, HACO [21] | 1 cm. TACO는 공식 문서상 3 cm(`04` D4) |
| 장갑 → MANO | UniTacHand [45]의 영역 패치 | 패치 6개(손가락 5개 4 × 3, 손바닥 5 × 15에 빈 칸 3) |
| 원천 섞기 | 원천 크기의 τ 거듭제곱 표본 추출 + 최소 몫 | 다국어 언어 모델 학습에서 쓰는 방식과 같은 꼴 |
| EMA, 재생 버퍼, 작업 공간 구조 | Diffusion Policy 코드 계열 | `EMAModel`(power 0.75), zarr `ReplayBuffer` |

## 4. GitHub와 코드 자료 (확인 2026-12-20)

| 자료 | 링크 | 라이선스 | 상태 | 비고 |
|---|---|---|---|---|
| 공식 코드 | https://github.com/Mr-Zwkid/EgoTac | 저장소에 라이선스 파일 없음 | 별 18, 포크 0, 커밋 하나(2026-10-05) | 커밋 `87ba7059304bd581050315f3a9af3029710ed690`. 추론, 시각화, 데이터 변환(8개 원천), 학습 코드. 평가 코드는 없음(`04` D8). 얕은 clone, 정적 읽기만 |
| 프로젝트 페이지 | https://egotac.github.io/ | - | 2026-12-18 저장본과 같음 | 초록, 그림, 영상 예시, 코드·모델·데이터 링크 |
| 체크포인트 | https://huggingface.co/wkzhang/EgoTac | Apache-2.0(모델 카드) | 수정 2026-10-20 | `egotac_base_h4.pt`, `egotac_base_h1.pt` 각 933,773,086바이트(EMA 추론용, 크기는 코드 구조와 맞음 `03` V11). 받지 않음 |
| EgoTac-SC 데이터 | https://huggingface.co/datasets/wkzhang/EgoTac-SC | Apache-2.0(데이터 카드) | 수정 2026-10-06, 리비전 `3506c3e1` | zarr 녹화 857개, 458,229,180,085바이트, ZIP 45개(4.1-10.7 GB). 받지 않음. 카드와 목록 파일(`manifest.json`, 37 KB)만 읽음 |
| HACO (기준선) | https://github.com/dqj5182/HACO_RELEASE | 확인하지 않음 | - | 학습 데이터 14개에 OakInk2와 FPHA는 없음(HACO 논문 표 1) |
