# 02. 선행연구와 계보

번호 [n]은 논문의 참고문헌 번호입니다(`paper/paper.txt`). 각 논문을 따로 열어 검증하지는 않았습니다. 계보는 논문 본문의 인용과 저장소 코드, 프로젝트 페이지를 기준으로 정리했습니다.

## 1. 계보

VLA-REPLICA는 세 줄기가 만난 곳에 있습니다.

**(a) 실세계 로봇 벤치마크와 장면 재현.** 저비용 팔로 재현을 노린 REPLAB [31](2019)이 출발점이고, 파지에 한정됩니다. RAMP [10]와 FurnitureBench [13]는 물체에 AprilTag를 붙여 조립 과제의 초기 상태를 맞춥니다. SceneReplica [17]와 RoboChallenge [30]는 기준 이미지를 실시간 영상 위에 겹쳐 물체를 놓게 합니다. VLA-REPLICA의 "영상 오버레이로 장면 만들기"는 같은 연구실(UT Dallas IRVL)의 SceneReplica에서 직접 가져온 방식이고(§3.4가 명시), 여기에 라이트박스 조명과 AprilTag 카메라 정렬을 더한 것이 새 부분입니다. FMB [22]는 기능 조작 벤치마크이고, AutoEval [36]은 재설정 없는 자동 평가를 시도했습니다.

**(b) 분산·원격 평가.** RoboArena [3]는 연구소가 정책을 제출하면 여러 장소의 로봇에서 쌍대 비교로 평가합니다. RoboChallenge [30]도 원격 평가입니다. 논문의 입장은 "제출·대기 없이 현장에서 돌리는 로컬 평가"이고(§1, §2), 대신 하드웨어를 직접 지어야 합니다. 표 1은 이 차이를 "Distributed Evaluation" 열과 비용 열로 비교합니다.

**(c) 저비용 하드웨어와 VLA 미세조정 도구.** SO-101(TheRobotStudio SO-ARM100 설계, Hugging Face LeRobot 문서 [1])과 LeRobot [7] 라이브러리가 하드웨어와 정책 구현을 모두 제공합니다. 논문은 평가 정책 아홉 개를 모두 LeRobot 구현으로 학습했다고 씁니다(§4.1, 부록 F). DiT는 Bryson Jones의 블로그 글 [16]에서 온 멀티태스크 DiT 구현이고, MolmoAct2는 저장소가 별도 포크를 가리킵니다(`04` D9). 시뮬레이션 쪽 Meta-World [23, 33], LIBERO [21], RoboCasa [25]는 "시뮬레이션과 실세계의 차이"를 말하는 배경으로 인용합니다.

**이 논문의 위치.** 기존 실세계 벤치마크가 높은 하드웨어 비용이나 중앙 서버에 기대는 반면, 이 논문은 약 1,000달러 하드웨어와 기준 이미지 90장, 시연 500개를 묶은 "설치형" 벤치마크를 제안합니다. 대신 로봇 형태는 SO-101 하나, 과제는 10개로 좁습니다(§5 한계). 정책 평가는 사람이 장면을 놓고 성공을 판정합니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 논문에서의 역할 | 가까운 대안 |
|---|---|---|---|
| 로봇 팔 | SO-101 [1], SO-ARM100 설계 | 평가·데이터 수집 플랫폼 (약 200달러) | ALOHA 계열 [34], 다른 저비용 팔 |
| 정책·학습 코드 | LeRobot [7] (0.5.1은 저장소 environment.yml) | 정책 8개 학습과 추론 | openpi 등 개별 공식 구현 |
| 장면 재현 | SceneReplica [17]의 영상 오버레이 | 기준 이미지와 라이브 영상을 겹쳐 물체 배치 | AprilTag(RAMP [10], FurnitureBench [13]) |
| 카메라 자세 정렬 | AprilTag 자세 목표 + 오버레이(§3.1) | 두 곳의 카메라를 같은 시야로 | 고정 마운트 |
| 행동 공간 정규화 | 식 (1)–(3), 교정 {offset, min, max} | 팔 사이 행동 공간 통일 | LeRobot의 기본 교정과 정규화 (`04` D2) |
| 시연 수집 | SO-101 리더 팔 원격 조종, 과제당 50개 | 목표 영역 미세조정용 데이터 (공개, 약 2.0 GB) | 대규모 데이터 [18, 28] |
| 평가 정책(처음부터) | ACT [34], Diffusion Policy 계열 [9], 멀티태스크 DiT [16] | 비-VLA 기준선 | 다른 모방학습 |
| 평가 정책(VLA) | SmolVLA [29], X-VLA [35], π0 [4], π0.5 [15], MolmoAct2 [11], GR00T N1.7 [27] | 미세조정 비교 대상 | OpenVLA [19], RT-2 [5] |
| 평가 프로토콜 | 장면당 1시행 x 3라운드, 평균 ± 표본 SD | ID·OOD 점수 | 시도 단위 합산과 이항 구간 |
| 리더보드 | 프로젝트 페이지(영상 제출, 체크포인트 제출 두 경로) | 중앙 서버 없는 비교 | RoboArena [3] |

## 4. GitHub와 자료 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 활동 | 비고 |
|---|---|---|---|---|
| **공식 코드 (VLAReplica)** | https://github.com/IRVLUTD/VLAReplica | MIT (LICENSE 파일. 논문 부록 H는 CC BY 4.0) | 별 23, 포크 5 / 마지막 push 2026-09-19, 최신 `bbbc36445c4bea9dc59e577ab8689cda6ddf8ad5` | `repo/` 얕은 clone(정적 읽기만). 33 커밋, 가지 main과 GROOT. 평가 스크립트 `benchmark.py`, 학습 `train.sh`, 기준 이미지 100장(OOD의 오븐·화이트보드용 10장은 같은 자리표시 이미지), 교정 파일 |
| 프로젝트 페이지 | https://irvlutd.github.io/VLAReplica/ | - | - | 리더보드(정책별 라운드 영상), 학습 파라미터, 설치 가이드, 구매 링크. "NeurIPS 2026 E&D Track 채택"과 "RSS 2026 Data-Centric Robotics Workshop" 표기 |
| 시연 데이터셋 | 프로젝트 페이지의 Hugging Face 링크 | cc-by-4.0 (HF 태그) | 약 2.0 GB(영상 mp4 22개 + 메타), 갱신 2026-05-07 | 받지 않음(API 메타데이터의 크기만 확인) |
| 모델 체크포인트 | 프로젝트 페이지의 Hugging Face 링크 | 미확인 | - | 받지 않음. 이름만으로 표의 정책과 일대일 대응을 확정하지 못함 |
| MolmoAct2 미세조정 포크 | https://github.com/goldPig888/molmoact2 (저장소의 서브모듈, 가지 vlareplica-finetune, 고정 `faf14fb0…`) | Apache-2.0 | 별 0 / 2026-09-06 | 서브모듈은 가져오지 않음(clone 안 함) |
| SceneReplica (오버레이 방식의 출처) | https://github.com/IRVLUTD/SceneReplica | MIT | 별 29 / 2025-07-24 | 같은 연구실의 선행 벤치마크 |
| LeRobot | https://github.com/huggingface/lerobot | Apache-2.0 | 별 29,241 / 2026-12-04 | 학습·추론 라이브러리 (저장소는 0.5.1 고정) |
| SO-ARM100 (SO-101 설계) | https://github.com/TheRobotStudio/SO-ARM100 | Apache-2.0 | 별 8,316 / 2026-11-20 | 팔과 손목 카메라 마운트 |

공식 저장소에서 논문 표를 만든 평가 결과 파일(장면별 성공 기록)이나 집계 스크립트는 찾지 못했습니다(`04` D15). 라운드별 영상은 프로젝트 페이지의 리더보드에 링크로 있습니다.
