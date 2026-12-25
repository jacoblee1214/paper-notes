# 02. 선행연구와 관계: RAW-Dream (arXiv:2605.12334)

## 1. 계보

| 줄기 | 대표(참고문헌 번호) | 이 논문이 가져온 것 |
|---|---|---|
| 월드 모델 안 VLA 강화학습 | WMPO(46), WoVR(13), World-Env(37), World-Gymnast(30), VLA-RFT(18), Reinforcing Action Policies by Prophesying(43) | 상상 rollout으로 GRPO를 돌리는 틀. WMPO의 VideoMAE 판정기 구성(1-shot RM 기준선), WoVR의 WM 가중치(비교 대상) |
| 정책과 WM의 반복 공동 학습 | VLAW(8), World-VLA-Loop(21), RISE(39) | 관련 연구로만 인용. 이 논문은 WM을 고정 |
| 영상 생성 모델을 WM으로 | Wan 2.1(34), Cosmos(1), IRASim(45), 사전학습 영상 모델 시뮬레이터(9), CoLA-World(36, 같은 1저자) | Wan 2.1-T2V-1.3B 백본, AdaLN 행동 조건 |
| 과제 없는 데이터로 WM 학습 | 놀이 데이터 WM(PlayWorld, 40), Plan2Explore(28), GenRL(25), FOUNDER(35, 같은 1저자) | "과제 무관 행동 데이터로 물리 사전을 배운다"는 동기 |
| 기성 VLM 보상 | World-Gymnast(30), Reinforcing Action Policies by Prophesying(43), NORA-1.5(10) | 영상과 지시문으로 성공을 묻는 zero-shot 보상 |
| 범용 로봇 보상 모델 | Robometer(19) | "oracle" 비교 보상(RBM-1M으로 학습, LIBERO 포함) |
| 모델 기반 오프라인 RL의 불확실성 벌점 | MOPO(42), MOReL(14) | DNV의 동기(예측 불확실성이 큰 전이에 벌점) |
| LLM용 GRPO | DeepSeekMath(29) | 묶음 상대 이점, 비대칭 클리핑(ε_low, ε_high) |
| VLA 백본 | OpenVLA(15), OpenVLA-OFT(16), SimpleVLA-RL(17) | 행동 청크 8의 OFT 구조. 이산 행동 토큰을 남겨 확률 정책으로 씀 |

## 2. 구성 요소별 출처와 새로운 점

| 구성 요소 | 출처 | 이 논문에서 새로운 점 |
|---|---|---|
| 행동 조건 DiT WM, AdaLN 조건, 인과 시간 주의 | Cosmos·IRASim·CoLA-World 계열(1, 9, 36, 45) | 행동 AdaLN 값을 확산 시간 AdaLN 값과 합쳐 각 블록 주의 결과에 적용 |
| 문맥 프레임 잡음 학습, 고정 문맥 잡음 τ = 50 | 자기회귀 영상 확산 관행 | 그대로 사용 |
| 점진적 첫 프레임 잡음 t₁ = min(10·max(s − 3, 0), 300) | 새로 제안 | 추론 때만 적용, 학습은 바꾸지 않음 |
| 잡음 섞은 정책 실행으로 만든 대리 놀이 데이터(LIBERO-90) | 탐색 데이터 관행 | rollout 수와 잡음 크기는 원문에 없음 |
| Qwen3-VL 5표 다수결(4/5) 보상 | VLM 판정 관행 | 스위트마다 모델 크기를 바꿈(8B, 32B), 선택 기준은 원문에 없음 |
| DNV | MOPO·MOReL의 불확실성 벌점을 이진 보상에 맞춘 것 | 성공 판정만 새 잡음으로 다시 생성해 VLM 판정 불일치로 거름. 표시된 보상은 남은 평균으로 바꿈 |
| 과제 무관 WM + 기성 VLM 보상의 조합 | 새 조합 | 대상 스위트 rollout 없이 WM 안 RL을 돌리는 규약(Zero-Shot WM) |

## 4. 가까운 대안과 비교

- **과제별 WM(WoVR, WMPO):** 대상 과제 rollout 수천 개로 WM을 학습합니다. 이 논문은 같은 WM 구조에 대상 데이터 0개(Zero-Shot), 10개(Co-Train), 500개(ID-FT)를 넣은 결과를 함께 보여 주어, 사전학습의 가치를 데이터 양 축으로 보여 줍니다. WoVR은 원래 보상이 아니라 Qwen3-VL 보상으로 돌렸습니다.
- **실제 시뮬 온라인 RL:** 같은 데이터 예산이지만 GRPO step 수가 1, 10으로 WM 안 RL(50)보다 적습니다. 같은 step 수의 온라인 RL은 비교에 없습니다.
- **불확실성 추정:** DNV는 잡음 두 번의 VLM 판정 일치만 봅니다. WM 앙상블 분산, 행동 섭동에 대한 민감도, 여러 번 재생성한 성공 비율 같은 연속 신뢰도는 비교하지 않습니다. 환각이 잡음을 바꿔도 반복되는(체계적) 경우에는 재생성 불일치가 나타나지 않으므로 DNV가 걸러 내지 못합니다(`03` T1).
- **보상 판정기 보정:** 결론은 "가벼운 보정"을 앞으로의 과제로 둡니다. 소수의 라벨로 VLM 판정 문턱이나 프롬프트를 고르는 방법은 이 논문의 과제 무관 규약과 대상 데이터 사이의 절충이 됩니다.

## 5. 코드 자료

| 자료 | 주소 | 확인 |
|---|---|---|
| 공식 코드 | 원문, papers.json, neurips.cc 페이지, 1저자 홈페이지에 주소가 없음 | 2026-12-25 기준 확인하지 못했습니다 |
| LIBERO 과제 목록 | https://github.com/Lifelong-Robot-Learning/LIBERO (MIT), `libero/libero/benchmark/libero_suite_task_map.py` | 과제 이름 비교에만 씀(`03` V12) |
| WoVR WM 가중치, RLinf | 원문 부록 A.4가 인용(참고문헌 13, 41) | 받지 않음 |
| Qwen3-VL, Robometer | 참고문헌 2, 19 | 받지 않음 |
