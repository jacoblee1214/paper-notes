# 02. 선행연구와 자료: SyncWorld

## 1. 계보: 무엇 위에 무엇을 더했나

SyncWorld는 새 알고리즘 하나가 아니라 (a) 행동 조건 영상 세계모델, (b) 문맥 안 적응, (c) 세계모델 위에서의 후보 순위 매기기를 한 모델에 묶은 것입니다.

| 줄기 | 대표 선행 | SyncWorld에서의 위치 |
|---|---|---|
| 행동 조건 세계모델(잠재 상태) | Dreamer 계열(DayDreamer 포함), 논문 참고문헌 [24, 25, 63] | 영상 픽셀 대신 잠재 상태로 상상하는 흐름. 논문은 픽셀 공간의 세계모델을 "상상 환경"으로 쓰는 쪽에 선다 |
| 행동 조건 영상 확산 세계모델 | IRASim [76], Ctrl-World [23], WorldGym [47], Genie [9], Cosmos 계열 | 표 1의 기준선 세 개(IRASim, WorldGym, Ctrl-World). 프레임 단위 행동 조건을 쓰는 점은 같고, 세계가 달라질 때 대응을 어떻게 얻는가가 다르다 |
| 잠재 행동 세계모델 | AdaWorld [19], LAPA [67], OLAF-World [33, 34], Garrido 외 [20] | 행동 라벨이 없어도 학습하지만 잠재 행동은 실행 가능한 제어가 아니다. SyncWorld는 실제 저수준 행동을 쓴다(2.2절) |
| 시각적 행동 표현으로 대응 고정 | Visual Action Prompts [60, 61], EnerVerse-AC [32], BridgeV2W [12] | 광선 지도, 시각 행동 프롬프트, 로봇 마스크로 행동을 픽셀 공간에 올린다. SyncWorld는 이를 "보편 표현을 설계하지 않고" 문맥으로 푼다(2.1절) |
| 문맥 안 적응 | 명시 보정 [69, 51, 14], 테스트 시 최적화 [58, 68, 56], 폐루프 정제 [42, 22] | 보정 접두를 모델에 넣어 파라미터 갱신 없이 적응한다(2.3절). Wang 외 [56]은 세계모델의 문맥 학습 출현을 다룬다 |
| 세계모델로 정책 개선 | GPC-Rank [46], WoVR [35], World-Gymnast [50], Cosmos Policy [37] | 정책 개선은 GPC-Rank를 그대로 쓰고 세계모델만 교체한다(3.3절) |

가장 가까운 대안은 두 가지입니다. 하나는 행동을 로봇 마스크나 렌더링 같은 시각 표현으로 올려 대응을 고정하는 방식으로, setup이 달라져도 표현이 같다는 장점이 있으나 외부 추정(카메라 외부 파라미터, 로봇 모델)이 필요합니다. 다른 하나는 새 setup에서 짧게 미세조정하는 방식으로, 대응을 정확히 맞추는 대신 학습 비용과 데이터가 듭니다. SyncWorld의 위치는 "setup당 짧은 상호작용 기록 하나를 받는 대신 학습과 추정을 없앤다"입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 논문에서의 사용 |
|---|---|---|
| 영상 확산 백본 | Wan2.2-TI2V-5B [55] (논문) | 전체 미세조정, VAE 4×16×16(부록 B.1.1). 공개 가중치는 다른 백본(`04` D1) |
| 고압축 VAE | Wan2.2 VAE | 공개 코드도 같은 VAE를 쓴다 |
| 정책 개선 틀 | GPC-Rank [46] | 후보 K개를 세계모델로 롤아웃해 VLM이 순위 |
| 점수 판정자 | GPT-5 | 프레임 3장으로 과제 진행과 물리적 타당성을 채점(부록 C.4.2) |
| 기본 정책 | π0 LeRobot LIBERO 체크포인트(비공식) | 후보 행동 청크 샘플러(부록 C.4.1) |
| 시점 일관성 지표 | Met3R [2] (DINO + DUSt3R + FeatUp) | 한 시점에서 만든 롤아웃과 다른 시점의 정답을 비교(부록 C.3) |
| 점구름 정성 검증 | VGGT [57] | 두 시점 롤아웃에서 점구름을 복원해 비교(부록 F.2) |
| 병렬 추론 | USP [15] | 4 GPU 시퀀스 병렬(부록 C.2) |
| 학습 데이터 | RLBench [30], RoboCasa [44], RoboMimic [43], DROID [36] | 시뮬레이션은 무작위 카메라로 재생하고 보정 에피소드를 따로 수집 |
| 평가 환경 | ManiSkill [53], LIBERO [41], 자체 xArm | 학습에 없는 환경과 로봇 |

## 4. GitHub와 자료 표 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (SyncWorld)** | https://github.com/UMass-Embodied-AGI/SyncWorld | LICENSE 파일은 OpenMDW-1.1, GitHub API는 NOASSERTION | 별 26, 포크 0, 마지막 push 2026-09-10, 최신 커밋 `99b65bc21f0a05af535056a4de0ab72fe33e77ee` | `repo/` 얕은 clone, 정적 읽기만. NVIDIA Cosmos-Framework에서 파생. 학습·평가 코드만 있고 정책 개선, FID, Met3R, 기준선, 데이터 생성 코드는 없음(`04`) |
| 프로젝트 페이지 | https://umass-embodied-agi.github.io/SyncWorld/ | - | - | 논문 요약, 정성 영상(xArm, ARX5, KUKA, UR5e 등), 인용 |
| 공개 가중치 | https://huggingface.co/yyuncong/SyncWorld | 모델 카드에 OpenMDW-1.1 | 파라미터 15.75B(BF16), 안전텐서 7개 합계 31.5 GB, 다운로드 28, 좋아요 1, 마지막 수정 2026-09-09 | 받지 않음. 크기는 HF API 메타데이터. 논문의 Wan2.2 가중치가 아님(`04` D1) |
| 평가 세트 | https://huggingface.co/datasets/yyuncong/SyncWorld-Evaluation | OpenMDW-1.1 (렌더는 ManiSkill, LIBERO 약관 참조) | 저장 약 309 MB(API의 usedStorage), 다운로드 311, 마지막 수정 2026-09-13 | 받지 않음. ManiSkill 5과제 × 10에피소드, LIBERO 5과제 × 10에피소드. 실제 로봇 세트 없음 |
| Cosmos-Framework (파생 원본) | https://github.com/NVIDIA/Cosmos | GitHub API NOASSERTION (OpenMDW-1.1) | 별 12,532, 마지막 push 2026-12-04 | 코드 패키지 이름이 `cosmos_framework`로 남아 있음 |
| Wan2.2 | https://github.com/Wan-Video/Wan2.2 | Apache-2.0 | 별 19,185, 마지막 push 2026-09-21 | 논문의 백본. 공개 코드는 VAE만 따로 받도록 안내(Apache-2.0) |
| ManiSkill | https://github.com/haosulab/ManiSkill | Apache-2.0 | 별 3,570, 마지막 push 2026-08-04 | 평가 환경 |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | 별 2,594, 마지막 push 2025-03-15 | 평가 환경·정책 개선 |
| LeRobot | https://github.com/huggingface/lerobot | Apache-2.0 | 별 29,241, 마지막 push 2026-12-04 | 논문은 비공식 π0 LIBERO 체크포인트를 여기서 받는다고 서술 |
| Met3R | https://github.com/mohammadasim98/MEt3R | MIT | 별 201, 마지막 push 2026-02-23 | 일관성 지표 |
| Ctrl-World | https://github.com/Robert-gyj/Ctrl-World | MIT | 별 590, 마지막 push 2026-04-08 | 기준선 |
| IRASim | https://github.com/bytedance/IRASim | Apache-2.0 | 별 168, 마지막 push 2025-07-08 | 기준선 |
| GPC-Rank 관련 저장소 | https://github.com/han20192019/gpc_code | 미표기 | 별 24, 마지막 push 2026-03-19 | 논문 [46]의 공식 저장소인지 확인하지 않음 |
| WorldGym | 미확인 | - | - | GitHub 검색에서 공식 저장소를 찾지 못함 |

## 5. 읽는 순서 제안

방법의 핵심은 3.1–3.2절(2쪽 분량)과 부록 B.1, B.2.3입니다. 증거는 표 1, 4, 3과 부록 C.4.3을 이 순서로 보면 "무엇이 일반적 이득이고 무엇이 선택 효과일 수 있는가"가 보입니다.
