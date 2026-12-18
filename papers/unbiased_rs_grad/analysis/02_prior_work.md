# 02 선행연구와 관련 자료 (arXiv:2612.22624)

## 1. 계보

| 흐름 | 대표 작업 (논문의 참고문헌) | 이 논문과의 관계 |
|---|---|---|
| 무작위 평활 최적화 | Nesterov 2011, Duchi et al. 2012, Ghadimi & Lan 2013 | f 대신 f ⋆ p를 최적화하는 틀. 추정량의 편향과 분산이 하류 최적화의 수렴을 좌우한다는 출발점 |
| 평활로 조합 문제 미분 | Berthet et al. 2020 (perturbed optimizers) | 지지 함수의 기울기를 평활해 헤시안을 얻는 방식(§4.1)의 출처 |
| 로봇 접촉의 묶음 기울기 | Suh et al. 2022a (bundled gradients), Le Lidec et al. 2022 (평활로 비평활 최적 제어) | ZoBG와 FoBG, DDP 안에서 평활 야코비안을 쓰는 구성, σ 담금질 일정의 출처 |
| FoBG의 편향과 보간 | Suh et al. 2022b ("Do differentiable simulators give better policy gradients?") | 불연속에서 FoBG가 편향되고 강성 접촉에서 "경험적 편향"이 생긴다고 보이고, 분산과 정확도 검사로 두 추정량을 섞는 AoBG를 제안. 그림 2와 표 2의 과제도 이 논문에서 옴 |
| 추정량 전환·가중 | Onoda et al. 2026 (ICLR) | 불연속 동역학에서 1차 추정량의 편향을 추정량 전환·가중으로 다룸. 이 논문은 섞지 않고 1차 추정량을 직접 보정 |
| 미분 가능 렌더링의 경계 항 | Li et al. 2018 (edge sampling), Bangaru et al. 2021, Michel et al. 2024 | 가장자리에서 생기는 디랙 기여를 경계 표집으로 더하는 생각. 정리 1과 식 (11)의 직접 선행 |
| 미분 불가능 모형의 재매개 기울기 | Lee et al. 2018 | 경계 기여를 다양체 표집으로 더해 편향 없는 재매개 기울기를 만듦 |
| 미분 가능 충돌 검출 | Montaut et al. 2023 | 지지 함수에 무작위 평활과 Gumbel 평활을 써 거리·목격점의 도함수를 얻음. QFoBG가 같은 양을 닫힌 꼴에 가깝게 계산 |
| 비평활 최적 제어 | Nurkanović et al. 2023 (switch detection), Dietz et al. 2026 | 횡단 조건과 Zeno 배제 같은 가정의 근거(§3.1 "Validity of the assumptions") |
| 분산 감소 | Owen 2013 (제어 변량, 반대 표본), Williams 1992 (REINFORCE) | ZoBG의 기준값 빼기와 반대 표본, 점수 함수 항등식 |
| 미분 가능 시뮬레이터 | Freeman et al. 2021 (Brax), Howell et al. 2022a (Dojo), Werling et al. 2021, Le Lidec et al. 2024 (Simple), Todorov et al. 2012 (MuJoCo) | 응용 대상. 호퍼 실험은 MuJoCo |
| 궤적 최적화 | Li & Todorov 2004 (iLQR), Tassa et al. 2012 (DDP) | CFoBG를 넣는 최적화기 |
| 1차 강화학습 | Xu et al. 2022 (SHAC) | 앞으로 적용할 곳으로 언급 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 분포 미분 공식 (식 8) | Rudin 1974 6장, Golse 2010 정리 3.5.7 | piecewise-C¹ 함수의 도함수 = 고전 도함수 + 면 측도에 실린 뛰는 크기 |
| 보정 기울기 (식 10) | Rudin 1974 정리 6.30 (합성곱의 미분) | 정리 1. 논문은 조건(국소 균일 적분 가능성, 면적분 유한)을 붙여 서술 |
| ZoBG (식 3–5) | Suh et al. 2022a, Le Lidec et al. 2022, Suh et al. 2022b, Owen 2013 | 기준값 제어 변량과 반대 표본 |
| FoBG (식 6–7) | 같은 세 논문 | 반대 표본 꼴은 ∇f의 홀수 차 항을 지움 |
| CFoBG의 한 개 뺀 제어 변량 (식 12–14) | 이 논문의 새 구성 | 기울기로 만든 선형 예측 ω_kᵀĝ_{−k}를 평균이 정확히 아는 제어 변량으로 씀. 같은 표본에서 ĝ를 만들면서 독립성을 지키려고 한 개를 뺌 |
| 지지 함수의 법선 원뿔 (보조정리 1, 2) | 볼록 다면체의 법선 부채(normal fan) 성질 | 모서리마다 원뿔 하나 |
| 반지름 방향 닫힌 식 (식 21) | 가우스 적분 | 03 §3.2에서 다시 유도 |
| QFoBG (식 15, 20) | 이 논문의 새 구성 | 각도 방향만 가우스–르장드르 구적 |
| DDP 안의 평활 야코비안 | Le Lidec et al. 2022 | 역방향만 평활, 순방향은 실제 동역학 |
| 벤치마크 | Suh et al. 2022b (Bounce, Wall impact, Bar collision, Tennis, Friction, Pushing), Le Lidec et al. 2022 (호퍼), Fang et al. 2020 (GraspNet 메시) | Platformer는 이 논문의 과제 |

## 4. GitHub와 코드 자료 (확인 2026-12-18)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 공식 코드 | 원문, arXiv 페이지, neurips.cc 페이지에 링크 없음 | - | GitHub 저장소 검색(CFoBG, QFoBG, unbiased randomized smoothing, first-order bundled gradient)과 코드 검색(CFoBG)에서 관련 저장소를 찾지 못함 |
| MuJoCo | https://github.com/google-deepmind/mujoco | Apache-2.0 | 호퍼 실험의 시뮬레이터(별 19,065, 마지막 push 2026-12-17). 논문은 판과 호퍼 모델 파일을 적지 않음 |

- 이 분석의 계산은 공식 코드 없이 논문 식만으로 새로 짠 numpy·torch 코드입니다(`03`).
