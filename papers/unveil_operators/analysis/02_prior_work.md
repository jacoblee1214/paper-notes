# 02 선행연구와 관련 자료 (UNVEIL, arXiv:2612.08583)

## 1. 계보

| 흐름 | 대표 작업 | UNVEIL과의 관계 |
|---|---|---|
| 사람→휴머노이드 원격 조종과 리타게팅 | H2O·OmniH2O([14, 15]), HumanPlus([12]), TWIST([42]), GMR([2]), OmniRetarget([40]) | 운영자 모션을 로봇 관절 공간으로 옮기는 단계. 논문은 이 변환이 체형을 버린다는 전제에서 출발해 무엇이 남는지를 묻습니다 |
| 리타게팅된 대규모 데이터와 추적 제어기 | SONIC([21]), BONES-SEED([4]), Open X-Embodiment([26]) | BONES-SEED는 SONIC 학습 파이프라인의 중심 데이터이고 운영자별 인구 정보가 함께 배포됩니다. 논문의 측정 대상이자 표 4의 추적 평가에 SONIC 정책을 씁니다 |
| 골격 기반 동작 인식 GCN | ST-GCN([37]), 2s-AGCN([31]), CTR-GCN([7]), MS-G3D([20]), InfoGCN([10]), HD-GCN([17]), DSGCN([36]), ProtoGCN([19]) | UNVEIL의 상관·대비 인접, 원형 재구성, L_csc는 ProtoGCN에서, 다중 팽창 시간 합성곱은 MS-G3D·CTR-GCN 계열에서 옵니다. 논문의 새 부분은 로봇 운동학 나무로 나눈 부분 그래프 9개입니다 |
| 골격 기반 사람 재식별 | GaitGraph([33]), Moon et al.([23]), Carr et al. 연결 공격([5]) | 과제를 동작 분류에서 수행자 식별로 바꾼 선행 연구. GaitGraph는 기준선으로 씁니다 |
| XR 움직임 생체 정보 | Nair et al. 50,000명 이상 식별([24]), Pfeuffer et al.([28]), Tricomi et al.([35]), Nair et al. 프라이버시-사용성 교환([25]) | 머리·손 움직임만으로 사용자를 다시 식별하는 결과. UNVEIL은 같은 질문을 리타게팅 뒤 로봇 공간에서 묻습니다 |
| 골격 익명화 | 적대 섭동(Moon et al., [23]), 더미 골격으로 리타게팅(Carr et al., [6]) | 사람 공간에서 익명화하는 방법. 논문의 익명화 기준선은 [6]의 운동·운영자 인자 분리 구조를 G1 궤적에 옮긴 형태입니다(`04` D11) |
| 기계학습 개인정보 공격 | Rigaki & Garcia 개관([29]) | 데이터 공유와 운영자 불변 정책 학습의 논의 틀 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 관절별 투영(운동학 인코딩) | PySKL([11]), ProtoGCN([19]) | 위치·속도·가속도 세 흐름을 관절별 가중으로 합침 |
| 정규화 인접 D^-1/2 A D^-1/2 | Kipf & Welling([16]) | 부분 그래프마다 따로 |
| 상관 인접 softmax(QKᵀ), 대비 인접 tanh(Q ⊟ K) | ProtoGCN([19]) | 시간 평균한 Q, K로 궤적마다 하나 |
| 부분 그래프 분해(묶음 안 5, 팔다리-몸통 4) | 논문 고유 | G1 운동학 나무 기준. 기존 GCN은 몸 전체 인접 하나를 씀(§3.2) |
| 원형 은행과 L_csc | ProtoGCN([19]), 원형망([32]), 원형 혼합([38]), 합성곱 원형 학습([39]) | 운동량 갱신 클래스 원형에 대한 InfoNCE |
| 다중 척도 시간 합성곱 | MS-G3D([20]), CTR-GCN([7]) | 팽창률 1–4 가지와 최대 풀링·1×1 가지(코드 기준, `04` §2) |
| 기준선 구조 | GaitGraph([33]), SGN([43]), DSGCN([36]) | 같은 입력·머리로 바꿔 끼움(부록 A.3) |
| 리타게팅 | SOMA([30]), OmniRetarget([40]), GMR([2]) | 표 1의 세 구현 |
| 익명화 | 운동·개인정보 인코더와 공유 디코더([6]) | 공개 코드 이름은 PMR(Privacy-centric Motion Retargeting) |
| 효용 평가 | SONIC([21]) 얼린 정책, robomimic BC-RNN·BC-Transformer([22]) | 표 4, A.4, A.5 |

- GMR 공식 구현(`YanjieZe/GMR`, MIT, 커밋 `25f56db79ac411258b377b6d4ccba0c8ff3372ac`)은 사람 키를 받으면 `actual_human_height / human_height_assumption` 비율로 사람 몸 각 부위와 뿌리 위치의 축척을 바꿉니다(`motion_retarget.py`의 축척 표 조정과 `scale_human_data`). 리타게팅 구현이 사람 키에 따라 위치 축척을 바꿀 수 있다는 예입니다. BONES-SEED의 SOMA→G1 변환이 뿌리 이동을 어떻게 축척하는지는 논문에 없습니다(`03` T5).

## 4. GitHub와 코드 자료 (확인 2026-12-18)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (UNVEIL)** | https://github.com/unveil-humanoid-operators/UNVEIL | 표기 없음 | 별 0, 포크 0 / 2026-11-04 | 생성 2026-06-30. 최신 커밋 `36a243274423e6fca975f37a81497e54c2bac22a`. 학습·평가·분할·소거·익명화·해석 스크립트. `repo/`에 얕게 받아 정적으로만 읽음 |
| 프로젝트 페이지 | https://unveil-humanoid-operators.github.io/ | - | 파일 수정 2026-12-05 | 초록, 결과 표(활동별 범위 네 행 추가), 상호작용 그림, 논문 PDF(arXiv v1과 같음) |
| BONES-SEED | https://huggingface.co/datasets/bones-studio/seed | `bones-seed-license`(태그 other) | 수정 2026-05-03 | 현재 main: `g1.tar.gz` 23.50 GB, `soma_proportional.tar.gz` 45.47 GB, `soma_uniform.tar.gz` 45.19 GB, `metadata/` 3개 0.21 GB(그중 `seed_metadata_v004.parquet` 4.5 MB), 배우별 체형 파일 529개. 받지 않음 |
| GMR | https://github.com/YanjieZe/GMR | MIT | 별 2,876 / 2026-10-22 | 표 1의 리타게팅 구현 중 하나. 축척 함수만 정적으로 읽음 |
| OpenReview | https://openreview.net/forum?id=BL9nPUqhvi | - | - | NeurIPS 2026 심사 페이지 |

- 표 1의 OmniRetarget·GMR 궤적, MLP·GaitGraph 기준선 코드, SONIC 추적과 BC 공정성 실험 코드, 설문 응답 자료는 논문과 저장소에 없습니다(2026-12-18 확인).
