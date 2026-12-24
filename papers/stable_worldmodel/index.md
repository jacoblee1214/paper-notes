---
title: "세계 모델 연구 플랫폼 stable-worldmodel을 코드와 함께 읽기"
date: 2026-12-24
venue: "NeurIPS 2026"
venue_note: "포스터 (neurips.cc 공식 목록, id 139680, 평가·데이터 트랙)"
tags: [world-model, benchmark, planning, jepa, reproducibility, data-loading, paper-review]
paper: https://arxiv.org/abs/2605.21800
code: https://github.com/galilai-group/stable-worldmodel
summary: "NeurIPS 2026 평가·데이터 트랙 논문 stable-worldmodel을 공식 저장소(MIT, main 21446f1과 태그 0.1.0)와 항목별로 대조하고 표·그림을 다시 계산했습니다. 데이터 형식, solver 8개, 시각 래퍼 11개는 코드에 있고, GRASP solver는 저장소에 없으며 알고리즘 1의 예시 코드는 main에서 여섯 곳, 태그 0.1.0에서 다섯 곳이 저장소 API와 다릅니다. Lance 로딩 벤치마크는 셔플 없는 DataLoader로 64개 배치를 100번 읽은 한 번의 측정이고(Push-T Lance 로컬은 HDF5의 3.40배), 본문이 견준다고 적은 LeRobot은 측정 행이 없습니다. 표 1은 LeWorldModel 논문 그림 6과 8칸 중 5칸이 같고 3칸이 2–3 %p 다르며, 표 4의 FoV별 하락은 LeWM·PLDM에서 13칸 중 12칸이 Holm 보정 뒤 유의하고 DINO-WM은 50회로 판단할 수 없습니다. 표 4 값을 참값으로 둔 toy에서 시드 하나·50회 평가의 1위 일치율은 0.68이었습니다."
---

> **논문:** Lucas Maes, Quentin Le Lidec, Luiz Facury, Nassim Massaudi, Ayush Chaurasia, Francesco Capuano, Richard Gao, Taj Gillin, Dan Haramati, Damien Scieur, Yann LeCun, Randall Balestriero. *stable-worldmodel: A Platform for Reproducible World Modeling Research and Evaluation.* NeurIPS 2026 포스터(평가·데이터 트랙), arXiv:2605.21800 (v1, 2026-05-20).

## 무엇을 하는 논문인가

stable-worldmodel(swm)은 세계 모델 연구에 필요한 부품을 한 라이브러리로 묶은 플랫폼입니다. 논문은 세 가지를 내세웁니다. Lance 기반 데이터 층(MP4·HDF5·LeRobot 변환 포함), DINO-WM·PLDM·LeWorldModel·TD-MPC2와 CEM·MPPI 같은 계획 solver의 구현, 그리고 환경마다 색·크기·모양·물리 값을 바꾸는 변화 요인(factors of variation, FoV)입니다. 실험은 Push-T에서 기준선 성공률(표 1), 분포 이동에 따른 예측 오차(그림 4), FoV를 하나씩 바꾼 성공률(표 4)을 보입니다.

플랫폼 논문이라 이번에는 "논문이 말하는 기능이 코드에 있는가"를 중심에 두었습니다. 공식 저장소의 main(2026-10-02, 커밋 21446f1)과 논문 5일 뒤 태그 0.1.0을 정적으로 읽었고, 실행하거나 설치하지는 않았습니다.

## 기능 대조: 대부분 있고, 이름이 다른 곳과 빠진 것이 있습니다

| 논문 | 저장소 |
|---|---|
| Lance, HDF5, MP4, LeRobot, 변환 도구 | 모두 있음. LeRobot은 읽기 어댑터이고 `convert()`로 Lance로 바꿈. 논문에 없는 `lance_video`, `folder` 형식도 있음 |
| solver 9개(표 3) | 8개. **GRASP는 main과 0.1.0 모두에 없습니다** |
| `MPCPolicy` | 이름이 `WorldModelPolicy` |
| 시각 래퍼 11개(표 2) | 11개, 이름이 모두 같음 |
| 기준선 "six"(부록 D) | 부록이 설명하는 방법은 일곱, 학습 스크립트는 HILP·Genie를 더해 아홉 |
| "~150 environments" | `swm/*` 등록 42개(Fetch 4과제 × 3변형 등 포함) + ALE 게임 100개 이상 |
| 성공률·목표 도달 시간·계획 지연 보고(부록 E) | `evaluate()` 반환값은 성공률, 에피소드별 성공, 시드 |

알고리즘 1의 예시 코드는 그대로는 돌지 않습니다. `MPCPolicy`가 없고, `World`는 `image_shape`가 없으면 오류를 내며, `collect`의 인자 이름은 `dataset_path`가 아니라 `path`이고, PushT의 크기 요인 키는 `agent.size`가 아니라 `agent.scale`입니다. 논문 직후 태그 0.1.0의 `swm.solver.CEMSolver(model, …)`는 논문과 같지만, main에서는 `swm.planning.solver`로 옮겨지고 첫 인자 이름이 `cost`로 바뀌었습니다. 저장소 README의 예시는 0.1.0 API를 그대로 둡니다. 저장소 README가 "APIs may change between minor versions"라고 적는 만큼, 쓰는 쪽에서는 커밋을 고정하는 편이 안전합니다. 저장소에 잠금 파일은 없습니다.

Push-T의 `variation_space`에는 에이전트·블록·목표·배경의 색, 크기, 모양, 각도, 위치, 속도가 있고 질량이나 마찰은 없습니다. 물리 요인(밀도, 중력, 바닥 마찰)은 DMC 계열 환경에 있습니다. 그래서 논문의 Push-T 강건성 실험은 시각·기하 요인만 다룹니다.

## 데이터 로딩: 순차 읽기 한 번의 측정입니다

그림 3과 저장소 README의 표에는 samples/s와 ms/step이 함께 있습니다. 두 값을 곱하면 9개 행 모두 64가 나옵니다. 벤치마크 스크립트의 배치 크기와 같습니다. 스크립트는 작업자 4개인 PyTorch DataLoader로 예열 5배치 뒤 100배치를 한 번 재고, `shuffle` 인자가 없어 표본을 색인 순서대로 읽습니다. "caching"은 `action`, `proprio` 두 열만 메모리에 올립니다.

![로더 벤치마크](images/own_loader.png)

이 조건에서 Push-T Lance 로컬은 4,815 samples/s로 HDF5 로컬(1,416)의 3.40배, MP4(1,331)의 3.62배입니다. 디스크는 HDF5가 Lance의 3.24배, Lance가 MP4의 27.5배입니다. 몇 가지는 읽을 때 같이 봐야 합니다.

- 본문은 Lance가 "locally stored HDF5, MP4, and LeRobot"보다 빠르다고 쓰지만, LeRobot은 그림 3·8과 스크립트 어디에도 측정 행이 없습니다.
- 캐시를 켜면 Lance 로컬이 8% 느려졌습니다. 캐시 대상이 작은 두 열뿐이라 기대 효과가 거의 없다는 점과 함께 보면, 한 번 측정의 잡음이 수 % 크기일 수 있습니다.
- 논문이 MP4의 약점으로 드는 임의 접근 비용은 순차 읽기 벤치마크로는 재지 않습니다. 학습에서처럼 섞어 읽을 때의 배수는 따로 재야 합니다. CPU, 디스크, S3 지역도 논문에 없습니다.

## 표 1: 같은 저자군 자료와 견주면

표 1의 Push-T·OGB-Cube 성공률을 LeWorldModel 논문 그림 6, swm 저장소의 `docs/baselines.md`와 나란히 놓았습니다.

![표 1 비교](images/own_table1.png)

겹치는 8칸 중 5칸(GCBC 75·84, PLDM Push-T 78, DINO-WM 92·86)이 LeWorldModel 논문과 같고, LeWM Push-T 94(LeWM 논문 96), Cube 72(74), PLDM Cube 62(65)가 다릅니다. 차이는 50회 평가의 Wilson 95% 구간 안입니다. 저장소 문서는 LeWM 논문 쪽 값을 적고, DINO-WM Push-T는 74(proprio 없는 판)로 적습니다. 표 1의 92는 LeWorldModel 논문에서 proprio를 포함한 판의 값과 같습니다. 표 1이 새로 돌린 결과인지, 어느 DINO-WM 판인지는 본문에 없어 저자 확인이 필요합니다.

부록 I는 표 1을 평가 궤적 50개로 잰다고 적습니다. 50회 한 번의 정수 백분율은 2 %p 단위라 Push-T GCBC 75는 이 설정으로 나올 수 없습니다. 같은 값이 LeWorldModel 논문 그림 6에도 있습니다.

## 표 4: FoV별 하락은 방법에 따라 판단 가능성이 다릅니다

표 4는 FoV 하나씩 바꾼 13개 행과 바꾸지 않은 None 행입니다. None 행의 LeWM·PLDM 50.8은 50회로 나올 수 없고 256회 중 130과 맞으며(그림 4의 256개 궤적), 나머지 칸은 모두 2 %p 단위입니다. 이 분모를 가정하고 칸마다 None과 Fisher 검정, 39칸 Holm 보정을 했습니다.

![표 4 검정](images/own_table4.png)

- LeWM과 PLDM은 13칸 중 12칸이 None보다 낮게 남습니다. 본문의 "drop sharply"는 두 모델에서 성립합니다.
- DINO-WM은 None 자체가 20%라 50회로는 13칸 모두 None과 구분되지 않습니다.
- LeWM과 PLDM의 값이 그림 4·10의 Random 51%, Variation 30%와 표 4 None 50.8로 세 곳에서 같습니다. Expert 열은 88 대 73, 84 대 68로 다릅니다. 저자 확인이 필요합니다.
- 칸 값을 참값으로 두고 50회를 다시 뽑는 붓스트랩에서, 관측 1위가 0.8 넘는 확률로 유지되는 FoV 행은 13개 중 2개(에이전트 모양의 PLDM, 목표 위치의 LeWM)였습니다.

## toy: 시드 하나와 평가 50회로 순위를 얼마나 믿을 수 있나

표 4의 39개 값을 모집단 성공률로 두고, 학습 시드마다 방법·요인별 로짓 오프셋을 더한 뒤 요인마다 n회 평가해 방법 순위를 매기는 작은 시뮬레이션을 짰습니다(numpy, 설정마다 4,000회, 시드 20261224).

![toy 순위](images/own_toy_rank.png)

- 논문 설정(시드 1, 50회, 시드 변동 없음)에서 1위가 맞는 비율은 0.68입니다. 256회면 0.88, 시드 5개 × 50회면 0.89입니다.
- 시드 사이 변동을 로짓 표준편차 0.3으로 넣으면, 시드 하나로는 1,000회를 평가해도 0.77에서 멈춥니다. 시드 5개 × 50회(총 250회)가 0.84로 더 높습니다.
- 표 4의 2 %p 차이(예: 블록 크기에서 LeWM 20 대 PLDM 18)를 80% 검정력으로 가르려면 방법마다 약 6,000회가 필요합니다.

시드 변동의 크기는 우리가 정한 값입니다. 논문과 저장소에는 학습 시드 사이 변동 자료가 없습니다. FoV별 방법 비교를 보고할 때는 시드 여러 개와 칸별 분모·구간을 함께 적는 편이 읽는 쪽에 도움이 됩니다.

## "well-tested"와 재현성 자료

저장소에는 `def test_` 함수가 1,165개 있고, CI가 push·PR마다 Python 3.10–3.12에서 pytest를 돌립니다. 데이터 입출력·공간·래퍼 테스트가 촘촘합니다. solver 테스트는 가짜 이차 비용으로 출력 형태와 초기화를 보고, 최적값 수렴은 Categorical CEM과 Lagrangian에서 확인합니다. 세계 모델 테스트는 저장소 안의 이전 비용 함수와 비트 단위로 같은지를 봅니다. 원 DINO-WM·PLDM 구현의 출력과 견주거나 학습된 모델의 성공률을 확인하는 테스트는 없어서, 본문의 "validated end-to-end"를 받치는 근거는 표 1입니다. 기준선 체크포인트(문서의 Checkpoint 열이 모두 "NA")와 표 1·4·5의 결과 파일도 저장소에 없습니다. 시드는 설정에 고정돼 있습니다(평가 42, LeWM·PLDM 학습 3072).

CEM 구현은 부록의 알고리즘 10과 같습니다(첫 후보를 평균으로 고정, 엘리트 모집단 표준편차로 갱신). 계획 설정(후보 300, 반복 30, 엘리트 30, 지평 5, 예산 50, 목표 거리 25, 평가 50)도 부록 I와 같습니다. 학습 설정은 LeWM의 SIGReg 가중치가 0.09, 에포크가 100으로 LeWorldModel 논문 본문(λ = 0.1, 10 에포크)과 달라, 부록 I의 "follow the original publications"와 맞춰 볼 때 저자 확인이 필요합니다.

## 표 5: TD-MPC2 검증의 척도

표 5는 TD-MPC2 구현을 DMC 온라인 학습으로 검증합니다. cheetah_run 2,397은 표준 DMC 에피소드(1,000 단계, 단계 보상 1 이하)의 상한을 넘습니다. 저장소의 `swm/CheetahDMControl-v0`는 25초 에피소드에 dm_control cheetah 모델을 써서 2,500 단계이고, action repeat 2에서 보상을 더합니다. 그래서 이 행은 원 TD-MPC2 논문의 cheetah-run 점수와 같은 척도가 아닙니다. 나머지 과제는 1,000 단계 설정입니다. 평균·표준편차·최솟값·최댓값 18행 가운데 SAC cartpole_swingup(764 ± 4, 최소 760, 최대 766, 25회)만 반올림 끝값에서만 가능하고 나머지는 서로 맞습니다.

## 본문 안에서 맞지 않는 곳

- "Tab. 5b"(415행 등)는 그림 5b를 가리킵니다. 표 5는 DMC 보상 표입니다.
- 부록 K의 "as we have shown in Fig. 5, prediction errors compound over rollouts"는 그림 5(방해물·FoV 성공률)의 내용과 다릅니다.
- 부록 D는 "six implementations"라고 쓰고 일곱 방법을 설명합니다.
- 부록 E는 목표 도달 시간과 계획 지연을 보고한다고 쓰지만 결과에는 성공률만 있습니다.

## 구현할 수 있는지

플랫폼 코드의 정적 대조와 표·그림 재계산, toy는 이 분석에서 끝냈습니다(CPU, 합계 몇 초). 테스트 실행, 로더 벤치마크의 셔플·반복 재측정, PushT 수집과 FoV 적용 확인은 패키지 설치가 있으면 CPU에서 될 것으로 보입니다(측정 전). 기준선 학습과 표 1·4·5의 재현은 CUDA GPU가 필요하고, 기준선 체크포인트가 저장소에 없습니다.

## 정리

swm은 세계 모델 실험에 흔히 다시 짜는 부품(데이터 형식, CEM·MPPI, 데이터셋 기반 평가, 시각 래퍼)을 한곳에 모았고, 그 대부분은 저장소에서 확인됩니다. 논문을 근거로 쓸 때는 다음을 같이 보면 좋습니다.

- 로딩 배수는 순차 읽기 한 번의 측정입니다.
- 표 1·4의 2–5 %p 차이는 시드 하나·50회 평가 안에 있습니다.
- 알고리즘 1과 README 예시는 현재 API와 다릅니다.
- 재계산 스크립트와 결과는 함께 올린 분석 폴더에 있습니다.

*그래프는 모두 논문·저장소 수치와 우리 계산으로 직접 그렸습니다. 논문 원문은 CC BY 4.0입니다.*

## 자료

- [통합 리포트 PDF](report/report_public.pdf)
- [01. 논문 분석: stable-worldmodel](analysis/01_paper_analysis.md)
- [02. 선행 연구와 관련 자료](analysis/02_prior_work.md)
- [03. 수치 재계산과 toy](analysis/03_analysis.md)
- [04. 논문 ↔ 공식 코드 대조](analysis/04_code_verification.md)
