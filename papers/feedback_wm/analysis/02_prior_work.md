# 02. 선행연구와 관계: Feedback World Model (arXiv:2605.15705)

## 1. 계보

| 줄기 | 대표 | 이 논문이 가져온 것 |
|---|---|---|
| 확산 정책과 점수 유도 | Diffusion Policy(참고문헌 1), 분류기 유도(Dhariwal & Nichol, 3) | 확산 정책 학습 코드(MIT, 저장소 `diffusion_policy/`)와 s̃ = s_ϕ − λ∇E 형식(식 7) |
| 월드 모델 유도 | Latent Policy Barrier(LPB, 25), DynaGuide(5) | 가장 가까운 전문가 잠재까지의 거리 에너지(식 5–6), 전문가 잠재 기억. LICENSE 파일도 유도 코드가 LPB에서 왔다고 적음 |
| 잠재 월드 모델 | DINO-WM(31) | 월드 모델 학습 코드(`dyn_model/`, MIT) |
| 피드백 신경 ODE | Jia et al., "Feedback favors the generalization of neural ODEs"(13, 같은 연구실) | 속도 형태 재해석(식 8)과 선형 피드백 보정 v̂ = v + L(z − z̄) |
| 잠재 필터·믿음 모델 | DVBF(15), PlaNet·Dreamer(8–10) | v2에서 관련 연구로 추가. 학습된 사후 추론망 대신 해석적 보정을 쓴다는 차별점 |
| 롤아웃 데이터로 월드 모델 개선 | World-VLA-Loop(16), 실세계 미세조정(7) | Mixed BC, Filtered BC, Rollout-enhanced WM 기준선의 동기 |
| 사전학습 월드-행동 모델 | Fast-WAM(30), DreamZero(28) | 플러그인 실험 대상 Fast-WAM-Joint(Wan2.2-5B 백본) |

## 2. 구성 요소별 출처와 새로운 점

| 구성 요소 | 출처 | 이 논문에서 새로운 점 |
|---|---|---|
| 전문가 잠재 기억 + 최근접 거리 에너지 | LPB | 그대로 사용 |
| 후보 행동의 clean 추정치로 에너지 계산 | 분류기 유도 관행(코드의 `pred_original_sample`) | 논문 본문에는 없고 코드에만 있음(`04` D5) |
| 피드백 보정 z^fb = f_θ(z_t, A) + δtL(z_t − z̄_t) | 피드백 신경 ODE(13) | 고정된 로봇 월드 모델의 유도에 적용 |
| 반사실 분산 가중치 | 새로 제안 | 정규화와 β 보간(식 15) |
| 유도 시작 조건(현재 잠재와 전문가 기억의 거리 임계값) | LPB식 트리거로 보임 | 논문에 없고 코드 설정에만 있음(`04` D3) |

## 4. 가까운 대안과 비교

- **고전 제어의 외란 추정·offset-free MPC.** 측정된 상태와 모델 예측의 차이를 적분(또는 지수 평균)해 다음 예측에 더하는 것은 외란 모델을 둔 offset-free MPC와 같은 구조입니다. 상태가 모두 관측되면(z_t = ψ(O_t)) 숨은 상태를 추정할 것이 없으므로, 식 (10)–(11)은 Luenberger 상태 관측기보다 이 외란 추정기에 가깝습니다(`03` §1). 논문은 이 계열을 인용하지 않습니다.
- **칼만 필터.** 부록 K에서 "추정 이득 칼만 필터"와 비교합니다. 칼만 필터의 정상 상태 이득은 잡음 공분산으로 정해지는데, 논문의 l은 보류 MSE로 고릅니다. toy(`03` T1)는 잡음이 클수록 최적 이득이 작아지는 같은 관계를 보입니다.
- **잔차 학습·테스트 시간 적응.** 매개변수를 고치는 TTA·TTT와 달리 이 방법은 덧셈 보정 하나만 바꿉니다. 그래서 행동에 따라 달라지는 오차(입력 이득 오차)는 고칠 수 없습니다(`03` T1 S4).
- **비교 범위.** 기준선은 같은 기본 월드 모델의 유도(Std. Guid.), 롤아웃 데이터로 다시 학습한 월드 모델·정책, 칼만·RSSM 필터입니다. 같은 고정 모델에 매개변수 적응(예: 한 단계 SGD)을 붙인 기준선은 없습니다.

## 5. 코드 자료

| 자료 | 주소 | 확인 |
|---|---|---|
| 공식 저장소 | https://github.com/NTUMARS/Feedback_World_Model | 커밋 46450f0, MIT, 정적 읽기만 |
| Diffusion Policy | https://github.com/real-stanford/diffusion_policy | 저장소 안 수정본만 읽음 |
| DINO-WM | https://github.com/gaoyuezhou/dino_wm | 저장소 안 수정본만 읽음 |
| LIBERO-Plus | arXiv:2510.13626 | 설치 안 함. 저장소에 로컬 패치(`third_party/libero_plus_local.patch`)가 있음 |
