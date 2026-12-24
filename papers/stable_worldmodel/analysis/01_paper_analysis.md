# 01. 논문 분석: stable-worldmodel

*stable-worldmodel: A Platform for Reproducible World Modeling Research and Evaluation* (Lucas Maes\*, Quentin Le Lidec\*, Luiz Facury, Nassim Massaudi, Ayush Chaurasia, Francesco Capuano, Richard Gao, Taj Gillin, Dan Haramati, Damien Scieur, Yann LeCun, Randall Balestriero; Mila·Université de Montréal, NYU, UFMG, LanceDB, Oxford, Brown). arXiv:2605.21800 **v1(2026-05-20) 한 판**, 36쪽(본문 9쪽, 참고문헌, 부록 A–K). 분석일 2026-12-24.

- **학회:** NeurIPS 2026 포스터, 평가·데이터 트랙(Evaluations & Datasets). neurips.cc 가상 발표 페이지 id 139680의 제목과 저자 12명이 arXiv와 같고, OpenReview 항목은 https://openreview.net/forum?id=ApzyaGdg38 입니다. arXiv에는 Comments 칸이 없고 원문 1쪽은 "Preprint."로 표기합니다.
- **라이선스:** arXiv abs 페이지의 license 링크는 CC BY 4.0(`creativecommons.org/licenses/by/4.0/`)입니다. PDF 텍스트에 ©, "All rights reserved", "Copyright" 표기는 없습니다(PyMuPDF로 전체 텍스트 검색).
- **공식 코드:** 초록 끝 "Code available here."의 링크가 https://github.com/galilai-group/stable-worldmodel 입니다(MIT). 정적 대조는 `04_code_verification.md`에 있습니다.

## 1. 초록과 기여

논문은 세계 모델(world model) 연구의 병목을 셋으로 봅니다(9–35행): 논문마다 새로 짜는 깨지기 쉬운 코드, 느린 영상 데이터 로딩, 표준 일반화 벤치마크의 부재. 이에 대한 기여도 셋입니다(110–121행).

1. **Lance 기반 데이터 층.** MP4·HDF5·LeRobot 데이터를 읽고 Lance로 바꾸는 도구.
2. **기준선 세계 모델과 계획 solver 구현.** DINO-WM, LeWorldModel(LeWM), PLDM, TD-MPC2, 목표 조건 강화학습(GCBC, GCIQL, GCIVL)과 CEM·MPPI·경사 기반 solver. 본문은 "clean, well-tested, and reproducible"라고 씁니다.
3. **환경 모음과 변화 요인(factors of variation, FoV).** 고전 제어, MuJoCo(DMC), Atari, 로봇(OGBench, Fetch), 오픈월드(Craftax)에 시각·기하·물리 요인을 붙여 동역학 이해, 제어 성능, 표현 품질, 분포 밖(OOD) 일반화를 평가한다고 씁니다.

그림 1은 "~150 environments"라고 적습니다(57행).

## 2. 설계 (§3)

- **세 추상(§3.2, 205–228행):** `World`(Gymnasium 환경 묶음, 벡터 실행, FoV 개입), `Policy`(관측을 행동으로, 특히 `MPCPolicy`), `Solver`(단일 사격(single-shooting) 계획 알고리즘). solver는 세계 모델이 `get_cost`만 구현하면 됩니다.
- **알고리즘 1(258–281행):** PushT 환경 8개로 World를 만들고, 무작위 정책으로 5,000 에피소드를 Lance로 모으고, CEM solver를 `MPCPolicy`로 감싸 에이전트 크기·배경색을 바꾼 환경에서 평가하는 예시 코드입니다.
- **데이터 층(§3.3, 297–316행):** Lance를 기본 형식으로 쓰고 MP4, HDF5, LeRobot을 지원하며 "one-click" 변환을 둡니다. 그림 3(Push-T)과 그림 8(TwoRoom)이 근거입니다.
- **제어 층(318–333행):** Predictive Sampling, CEM, iCEM, MPPI, 경사 하강, 투영 경사 하강(PGD), GRASP. 본문은 "All solvers are tested and validated end-to-end"이고 원래 세계 모델과 짝지으면 DINO-WM·PLDM이 보고한 성공률을 재현한다고 씁니다(330–333행).
- **모델 층(335–364행):** GCRL은 `FeedForwardPolicy`, 세계 모델은 `MPCPolicy`로 감쌉니다. 부록 D는 "six implementations"라고 쓰고(964행) GCBC, GCIQL, GCIVL, DINO-WM, PLDM, LeWM, TD-MPC2 일곱을 설명합니다.
- **벤치마크(§3.4):** 성공률을 주 지표로 쓰고, 시뮬레이터 내부를 바꿀 수 없는 환경(Atari, Craftax)에는 관측 단계의 시각 래퍼를 씁니다. 부록 C 표 2가 래퍼 11개를 나열합니다.

## 3. 실험 (§4, 부록 I–J)

모든 실험이 Push-T 한 환경(표 1은 OGB-Cube 포함)에서 이뤄집니다. 설정(부록 I, 1889–1919행): DINO-WM이 배포한 전문가 데이터, 같은 궤적에서 Δ = 25 단계 뒤 상태를 목표로 삼고 예산 50 단계, CEM(반복 30, 후보 300, 엘리트 30, σ₀ = 1, 지평 5 모델 단계, 열린 고리로 전체 실행 뒤 재계획). 표 1은 평가 궤적 50개, 그림 4·10은 256개입니다. 하드웨어는 L40S GPU 한 장이라고만 적습니다.

| 실험 | 내용 | 보고 값 |
|---|---|---|
| 표 1 (§4.1) | 분포 안 성공률 | Push-T: TD-MPC2 12, GCBC 75, LeWM 94, PLDM 78, DINO-WM 92 / OGB-Cube: 4, 84, 72, 62, 86 |
| 그림 4·10 (§4.2) | 분포 이동 네 단계(전문가 학습·검증, 무작위 정책, 무작위 + 모든 FoV)에서 궤적별 예측 MSE와 성공·실패 | LeWM 성공 88, 84, 51, 30%. PLDM 73, 68, 51, 30% |
| 그림 5b·표 4 | FoV 하나씩 바꾼 성공률 | None LeWM 50.8, PLDM 50.8, DINO-WM 20.0. 13개 FoV 행 |
| 그림 5a | 방해 사각형 수에 따른 성공률 | 본문은 "quadratic decay"라고 씀(458행). 수치·적합 없음 |
| 그림 11 | 배경색(색상환)에 따른 LeWM 성공률 | 흰색 근처와 녹색 방향에서 높음 |
| 표 5·그림 12 | TD-MPC2와 SAC의 DMC 온라인 학습 보상 | 평가 에피소드 25, 곡선은 시드 5 |
| 그림 13 | TD-MPC2 행위자 궤적의 잠재 공간 PCA | 행위자 궤적이 데이터 분포 밖으로 나감 |
| 그림 3·8 | 형식별 로딩 처리량과 디스크 크기 | Push-T Lance 로컬 4,815 대 HDF5 1,416 samples/s, TwoRoom 5.2k 대 1.1k |

본문의 결론은 둘입니다. (1) 예측 오차는 계획 성공과 상관이 약하고 OOD 입력 자체가 실패의 주 원인으로 보인다(410–413행). (2) 약한 시각 변화에도 성공률이 크게 떨어진다(415–466행).

## 4. 주장과 근거 사이의 틈

| 번호 | 주장 | 근거와 틈 |
|---|---|---|
| G1 | "well-tested", "All solvers are tested and validated end-to-end" | 저장소 테스트 함수 1,165개(HEAD). solver 단위 테스트는 가짜 이차 비용으로 출력 형태를 보며, 원 구현과의 수치 대조나 성공률 회귀 테스트는 없습니다(`04` D11). 끝에서 끝까지의 근거는 표 1뿐입니다 |
| G2 | Lance가 HDF5·MP4·LeRobot보다 빠르다(315행) | 그림 3·8에 LeRobot이 없습니다. 벤치마크 스크립트는 셔플 없는 DataLoader(순차 읽기)로 64개 배치를 100번 읽은 한 번의 실행입니다(`04` D5, `03` V1) |
| G3 | 원 논문 성공률을 회복한다(393행) | 원 논문 값과의 표가 없습니다. 같은 저자군의 LeWorldModel 논문 그림 6과 8칸 중 5칸이 같고 3칸이 2–3 %p 다릅니다(`03` V2) |
| G4 | 약한 변화에도 성공률이 크게 떨어진다 | LeWM·PLDM은 13칸 중 12칸이 Holm 보정 뒤 None보다 낮습니다. DINO-WM은 None이 20%라 50회로는 13칸 모두 구분되지 않습니다(`03` V4) |
| G5 | 예측 오차와 성공의 상관이 약하다 | 상관계수나 AUROC 같은 수치 없이 밀도 그림만 있습니다 |
| G6 | TD-MPC2 구현이 맞다(표 5) | 원 TD-MPC2 논문 값과 나란히 놓지 않았고, cheetah_run 보상 2,397은 표준 DMC 에피소드(상한 1,000)로는 나올 수 없습니다. 저장소 Cheetah 환경은 25초(2,500 단계) 에피소드입니다(`04` D14) |
| G7 | 재현성 | 시드 하나(평가 42), 잠금 파일 없음, 체크포인트·결과 파일 없음(`04` D12) |

## 5. 본문 안의 불일치

| 번호 | 위치 | 내용 |
|---|---|---|
| K1 | 415, 1915, 1918행 | "Tab. 5b"는 그림 5b를 가리킵니다. 표 5는 DMC 온라인 보상 표입니다 |
| K2 | 2064행(부록 K) | "as we have shown in Fig. 5, prediction errors compound over rollouts". 그림 5는 방해물·FoV 성공률이고 롤아웃 오차 누적을 보이지 않습니다 |
| K3 | 964행 | "six implementations"인데 부록 D가 일곱 방법을 설명합니다 |
| K4 | 315행 | LeRobot과의 처리량 비교가 그림 3·8에 없습니다 |
| K5 | 표 1 | Push-T GCBC 75는 50회 정수 백분율(2 %p 단위)로 나올 수 없습니다 |
| K6 | 표 4 None 행 | LeWM·PLDM 50.8은 50회로 나올 수 없고 130/256(또는 127/250)과 맞습니다. 같은 행의 DINO-WM 20.0과 다른 칸은 모두 2 %p 단위입니다. 같은 행 안에서 분모가 달라 보입니다 |
| K7 | 그림 4·10, 표 4 | LeWM과 PLDM의 값이 Random 51%, Variation 30%, None 50.8로 세 곳에서 같고, Expert 열은 88 대 73, 84 대 68로 다릅니다. 저자 확인이 필요합니다 |
| K8 | 1405행 | 부록 E는 성공률, 목표 도달 시간, 계획 단계 지연을 보고한다고 쓰지만 논문 결과에는 성공률만 있습니다 |
| K9 | 표 5 | SAC cartpole_swingup 764 ± 4(최소 760, 최대 766, 25회)는 반올림 끝값에서만 가능합니다(표본 SD 상한 2.89, 반올림 허용 시 3.54) |
| K10 | 알고리즘 1 | 예시 코드가 저장소 API와 다섯 곳(태그 0.1.0)·여섯 곳(main)에서 다릅니다(`04` D1) |

## 6. 판 이력

arXiv 판은 v1 하나입니다(2026-05-20 22:58 UTC 제출, 4,561 KB). 논문 PDF는 36쪽이고 NeurIPS 체크리스트는 들어 있지 않습니다. 저장소에는 논문 5일 뒤 태그 0.1.0(2026-05-25)과 그 뒤 0.1.1, main(2026-10-02)이 있어 코드 쪽 변화는 `04` §1에 정리했습니다.

## 7. 한계 (논문이 적은 것과 이 분석이 보탠 것)

- 논문이 적은 한계는 결론의 향후 과제(sim-to-real, 비동기 실시간, 온라인 학습)뿐입니다.
- 실험은 Push-T 한 환경이 중심이라 "150개 환경"의 평가 축(표현 품질, 동역학 이해)은 사례로 보이지 않습니다. 표현 품질을 재는 프로브 코드는 저장소에 있지만(`stable_worldmodel/wm/probes.py`, 42줄) 논문 결과에는 없습니다.
- 모든 성공률이 학습 시드 하나·평가 시드 하나입니다. toy에서는 시드 사이 변동이 있으면 평가 횟수만 늘려서는 순위가 안정되지 않았습니다(`03` T1).
