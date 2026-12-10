# 02 선행연구와 관련 자료 (LNL-MDP와 LARBRID, arXiv:2611.07275)

## 1. 계보

| 세대 | 연구 | 무엇을 했나 | 이 논문과의 관계 |
|---|---|---|---|
| 이론 | Jin 외 2020 (선형 MDP), Agarwal 외 2020 (FLAMBE), Uehara 외 2021 | 선형·저랭크 MDP에서 표본 효율적 RL | 정의 1의 출처. 논문 [25], [1], [55] |
| 이론 | Wagenmaker & Pacchiano 2023 (FineTuneRL, FTPedel) | 오프라인 데이터가 있을 때 추가 온라인 상호작용의 근사 최적 비율 | 정리 1의 환원 대상. 논문 [57] |
| 특징 학습 | Ren 외 2022 (잡음에서 얻는 공짜 점심), Zhang 외 2022 (대조 표현), Ren 외 2022 (스펙트럼 분해 표현) | 선형 MDP 구조를 실제 RL에서 쓰는 근사 | "이론 알고리즘은 직접 구현할 수 없다"는 논문의 배경. 논문 [44], [64], [43] |
| 특징 학습 | Shribak 외 2024 (확산 스펙트럼 표현, NeurIPS 2024) | EBM 전이를 점수 매칭으로 학습, 특징 φ를 추출 | **LARBRID의 φ 학습 그대로**(식 3, 부록 B). 논문 [49] |
| 확산·흐름 모방 | Diffusion Policy, π0, Octo, RDT-1B | 시연으로 확산·흐름 정책 사전학습 | 동결되는 Φ의 계열. 논문 [13], [8], [53], [32] |
| 확산 정책 RL(파라미터 갱신) | DPPO(arXiv:2409.00588), IDQL, QSM, DIPO, 일관성 정책, 확산-QL, SRPO | 디노이즈 과정에 정책 경사 또는 Q 매칭 | 기준선 계열. 논문 [42], [21], [39], [61], [16], [59], [11] |
| 한 스텝 증류 | FQL(Park 외, arXiv:2502.02538) | BC 흐름 + 한 스텝 정책 증류, Q 손실 | **LARBRID-I의 뼈대.** 논문 [38] |
| 잡음 공간 RL | DSRL(Wagenmaker 외, CoRL 2025), 잡음 하이퍼네트워크(Eyring 외 2025) | Φ를 동결하고 초기 잡음 정책만 학습. 별도 잡음 비평가를 행동 비평가에 증류 | **직접 선행.** noise aliasing 개념과 잡음 MDP 정의(정의 2)의 출처. 논문 [56], [18] |
| 비교용 오프라인·온라인 RL | IQL, REBRAC, FAWAC, FBRAC, IFQL, RLPD, Cal-QL, SAC | OGBench와 오프라인→온라인 기준선 | 결과는 DSRL 논문(표 1)과 FQL 논문(표 2)에서 인용(§6.2–6.3) |
| 벤치마크 | OGBench, Gymnasium, Robomimic, LIBERO, ALOHA 시뮬 | 평가 환경 | 논문 [37], [54], [33], [31], [65] |

**요약:** 이 논문의 새로움은 새 RL 알고리즘이라기보다 DSRL의 잡음 공간 SAC에 확산 스펙트럼 표현을 얹고(LARBRID), 같은 표현을 FQL에 얹은(LARBRID-I) 설계와, 둘을 선형 MDP 언어로 묶은 이론 서술입니다. 이론 부분은 FineTuneRL의 환원과 항등식이고, 알고리즘의 구성 요소는 대부분 기존 부품입니다.

## 2. 구성 요소별 출처

| 요소 | 논문 위치 | 출처 | 메모 |
|---|---|---|---|
| 선형 MDP 정의 | 정의 1 | Jin 외 2020 [25], [57] | |
| 잡음 MDP | 정의 2 | DSRL [56] | 논문이 인용 표기 |
| noise aliasing | §1, 그림 1 | DSRL [56] | DSRL은 별도 잡음 비평가를 행동 비평가 값에 회귀해 해결 |
| 브리지 식 | 식 (2) | 이 논문 | 결정적 Φ에서의 항등식. 선형성 없이 성립(`03` §7) |
| 표현 학습 | 식 (3), 부록 B | Shribak 외 [49] | 보상 예측 머리를 코드에서 함께 학습(`04` D1) |
| SAC 잡음 정책 | 알고리즘 1의 7–8줄, §4.2 | SAC [20], DSRL | 코드는 tanh로 눌러 상자 안에 둠(`04` D2) |
| 비선형 Q 머리, 이중 Q, Polyak | §4.2, 부록 H | [20], [19] | 식 (1)의 선형 Q와 다름 |
| 정리 1 | §5, 부록 F | FineTuneRL [57] | 환원 증명 |
| LARBRID-I | §4.3, 알고리즘 3 | FQL [38] + [49] | FQL의 크리틱 입력을 φ 특징으로 바꿈 |
| 시각 인코더 | 부록 H.2 | Zhang 외 2020 [62] 구조, [49] | 재구성 손실 사전학습 스텝은 코드에서 오프라인 시각 에이전트 20k, π0 저장소 5k |
| π0 설정 | 부록 H.4 | DSRL 코드의 `jaxrl2` | 같은 인코더·행동 청크 반복 |
| 기준선 값 | 표 1, 2 | DSRL, FQL 논문 | 두 표 사이 값이 다름(`03` §2) |

## 4. GitHub와 코드 자료 (확인 2026-12-10)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (LARBRID)** | https://github.com/Maincode-Research/LARBRID | MIT | 별 0 / 2026-11-16 | 커밋 10개, 최신 `6ada51bc17f6cf5788b2ffbdf52cb88f6a21b2da`. 얕은 clone, 정적 읽기만 (온라인 Robomimic·Gym은 PyTorch/SB3, 오프라인 OGBench는 JAX) |
| **공식 코드 (π0)** | https://github.com/Maincode-Research/LARBRID-Pi0 | MIT | 별 0 / 2026-11-16 | 커밋 2개, 최신 `a1a9dd2303a0c5e0b4c518ab25fe8aa92e7280c8`. 서브모듈(openpi, LIBERO 포크)은 받지 않음. 정적 읽기만 |
| 프로젝트 페이지 | 확인되지 않음 (2026-12-10) | - | - | arXiv 페이지와 두 저장소 README에 프로젝트 링크 없음 |
| DSRL | https://github.com/ajwagen/dsrl | 라이선스 파일 없음 | 별 247 / 2025-08-05 | 온라인 기준선과 π0 구현의 원본 |
| DPPO | https://github.com/irom-princeton/dppo | MIT | 별 882 / 2025-02-04 | 사전학습 DDIM 체크포인트(Google Drive 링크, 받지 않음). 공식 저장소가 사본을 포함 |
| FQL | https://github.com/seohongpark/fql | MIT | 별 352 / 2025-07-21 | 오프라인 코드의 기반 |
| OGBench | https://github.com/seohongpark/ogbench | MIT | 별 529 / 2026-10-26 | 오프라인 환경과 데이터셋 |
| openpi | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | 별 14903 / 2026-08-24 | π0 체크포인트(`pi0_libero`, `pi0_aloha_sim`) |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | 별 2607 / 2025-03-15 | LIBERO-90 과제 |
| Stable-Baselines3 | https://github.com/DLR-RM/stable-baselines3 | MIT | 별 14114 / 2026-11-28 | 공식 저장소가 수정 사본을 포함 |

가중치, 데이터셋, 체크포인트는 받지 않았습니다. 코드 저장소는 정적으로만 읽었고 실행·설치하지 않았습니다.
