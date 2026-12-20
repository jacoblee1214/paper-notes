# 02 선행연구와 관련 자료 (ForceFlow, arXiv:2605.11048 v2)

## 1. 계보

| 흐름 | 대표 작업 (논문이 인용한 것) | ForceFlow와의 관계 |
|---|---|---|
| 모방 학습과 생성 정책 | DAgger(Ross et al., 2011), BC 개관(Osa et al., 2018), ACT(Zhao et al., 2023), Diffusion Policy(Chi et al., 2023) | ACT와 DP는 표 1의 기준선입니다. ForceFlow의 영상 인코더(GroupNorm + spatial softmax ResNet-18)는 DP 계열의 구성을 씁니다(`04` D4) |
| 대규모 VLA | OpenVLA(Kim et al., 2024), π0.5(Black et al., 2025), GR00T N1(Bjorck et al., 2025) | π0.5는 표 1의 기준선입니다. 논문은 이 계열을 "영상 중심"으로 묶습니다 |
| 힘을 관측으로 더하는 정책 | FeelTheForce(Adeniji et al., 2025), TacDiffusion(Wu et al., 2025) | 표 8의 관측 구성 비교에 들어갑니다(FeelTheForce는 3D 키포인트 + 1D 힘) |
| 영상·고유 수용 감각으로 힘을 다루는 정책 | ForceMimic(Liu et al., 2025) | 표 8에서는 점구름 + 말단 자세로 분류됩니다 |
| 힘·촉각 융합 방식 | FoAR(He et al., 2025, 접촉 인지 게이트), ViTaL(Zhao et al., 2025, 잔차 보정), RDP(Xue et al., 2025, 느림-빠름 계층) | 융합 방식의 대안입니다. 논문은 "MoE나 이어 붙이기 융합"의 modal masking을 비대칭 융합으로 막는다고 적습니다(부록 F) |
| 힘·촉각 VLA | ForceVLA(Yu et al., 2025, 힘 MoE), OmniVTLA(Cheng et al., 2025), TLA(Hao et al., 2025), Tactile-VLA(Huang et al., 2025), TA-VLA(Zhang et al., 2025, 토크 입력과 토크 예측), ForceVLA2(Li et al., 2026), FD-VLA(Zhao et al., 2026) | ForceVLA는 관측 구성이 같은 유일한 기준선입니다(표 8). TA-VLA는 미래 토크 예측을 보조 목표로 둔다는 점에서 ForceFlow의 힘 공동 예측과 가깝습니다 |
| 다중 모달 학습의 한쪽 쏠림 | Wang et al.(2020), Wu et al.(2022), Dong et al.(2025) | "modal masking"의 근거로 인용합니다. Wang et al.과 Wu et al.은 다중 모달 분류 망의 결과이고, Dong et al.(2025)은 확산 정책의 조건 학습을 다룹니다. 힘·영상 정책에서 modal masking을 직접 잰 결과는 이 논문에 없습니다 |
| 흐름 매칭과 DiT | Flow Matching(Lipman et al., 2022), DiT(Peebles and Xie, 2023), CleanDiffuser(Dong et al., 2024) | ForceFlow 구현은 CleanDiffuser의 `ContinuousRectifiedFlow`와 `DiT1d`를 씁니다(`04` §1) |
| 영상에서 접촉으로 넘기는 단계 구조 | ViTaL(Zhao et al., 2025, "Touch begins where vision ends"), Embodied-R1(Yuan et al., 2025, 포인팅 VLM) | V2F의 VLM 포인팅은 Embodied-R1을 씁니다. "시각이 끝나는 곳에서 촉각이 시작된다"는 단계 전환은 서론 첫 문단이 ViTaL을 인용해 내세우는 동기입니다 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 흐름 매칭 손실과 표집 | CleanDiffuser `ContinuousRectifiedFlow` | 시간 U(0, 1), 목표 x0 − x1, 오일러, 선형 시간표(`04` D7, D8) |
| 행동 등뼈 | CleanDiffuser `DiT1d`(코드 주석: AlignDiff에서 쓴 시간축 DiT) | 교차 주의에도 AdaLN을 거는 설정(`adaLN_on_cross_attn=True`) |
| AdaLN-Zero 조건 | DiT(Peebles and Xie, 2023) | 시간 임베딩 + c_vec, 게이트 0 초기화(`04` D6) |
| 영상 인코더 | CleanDiffuser `ResNet18`(GroupNorm, spatial softmax) | 사전학습 가중치 없음(`04` D4) |
| 힘 인코더 | 논문 고유: 10 × 6 힘 이력을 펴서 두 층 MLP로 128차원 | 이력은 연속 10걸음(0.33 s) |
| 혼합 행동(다음 걸음 힘 생성) | 논문 고유. 보조 예측 목표라는 점에서 TA-VLA의 토크 예측과 가까움 | 힘 6차원을 행동과 같은 흐름 매칭 목표로 생성(`04` D7, D9) |
| V2F | Embodied-R1(Yuan et al., 2025)을 상위 계획기로 사용 | 미세조정 데이터·역사영·전환 코드는 저장소에 없음(`04` D16) |
| 원격 조작 | SpaceMouse 읽기 코드(SERL에서 가져왔다고 코드 주석에 적음), UFACTORY xArm-Python-SDK | VR 수집 코드는 저장소에 없음(`04` D13) |
| 데이터 형식 | zarr + CleanDiffuser JPEG 코덱 | 320 × 240 RGB 두 시점, 자세·힘·행동·그리퍼 |

## 4. GitHub와 코드 자료 (확인 2026-12-20)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (ForceFlow)** | https://github.com/JokerESC/ForceFlow | MIT | 별 14, 포크 1 / 2026-05-11 | 생성 2026-05-05, 기본 가지 `main`, 커밋 `544bb35c8363521c19b7425c529364ae4b80032d`. 학습·추론·수집 코드. `repo/`에 얕게 받아 정적으로만 읽음 |
| CleanDiffuser (서브모듈) | https://github.com/JokerESC/CleanDiffuser | Apache-2.0 | 별 0 / 2026-05-05 | CleanDiffuserTeam/CleanDiffuser의 포크, `lightning` 가지, 고정 커밋 `b6df692788cd03127c6dcfc515c2638444e71e9d` |
| 프로젝트 페이지 | https://jokeresc.github.io/ForceFlow-page/ | - | - | 표 1–5의 값이 논문과 같음. "37 percentage points"로 적음 |
| 데이터셋 | https://huggingface.co/datasets/JokerESC/ForceFlow | MIT (카드) | 수정 2026-05-11 | 리비전 `2327719`, 일곱 과제 500편 325,254걸음, zip 21.31 GB, Parquet 29.7 MB. 받지 않음 |
| ForceVLA 코드 | https://github.com/ft-robotic/ForceVLA | Apache-2.0 | - | 기준선. 이 분석에서는 읽지 않음 |
| neurips.cc | https://neurips.cc/virtual/2026/poster/151896 | - | - | 포스터 페이지(제목·저자 일치) |
| OpenReview | https://openreview.net/forum?id=X8avpXmIqB | - | - | NeurIPS 2026 학회 목록 수집 자료에 적힌 주소 |

- V2F(VLM 미세조정 데이터, 포인팅·역사영·전환), 기준선과 소거 변형, 평가 코드, 학습된 체크포인트는 논문과 저장소에 없습니다(2026-12-20 확인, `04` D16).
