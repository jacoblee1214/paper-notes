# 02. 선행 연구와 관계 (VHyDRO, arXiv:2605.16398 v1)

## 1. 계보

| 갈래 | 대표 문헌 | VHyDRO가 가져온 것 |
|---|---|---|
| 방어 혼합 중요도 표집 | Hesterberg (1995), Owen & Zhou (2000) "Safe and effective importance sampling" | 제안 분포에 목표 쪽 분포를 일정 비율 섞어 밀도비를 1/λ로 묶는 논증. 정리 1의 식 (2)–(3)이 이 논증을 IW/FIVO 한 걸음에 옮긴 것이라고 논문이 밝힘. Owen & Zhou는 논문 참고문헌에 없음 |
| 변분 순차 몬테카를로 | FIVO (Maddison et al., 2017), VSMC (Naesseth et al., 2018), AESMC (Le et al., 2018), IWAE (Burda et al., 2016) | 입자 필터의 로그 정규화 상수 합을 학습 목표로 쓰는 것. 논문은 Maddison 2017과 Naesseth 2018을 인용. AESMC와 IWAE는 참고문헌에 없음 |
| 순차 몬테카를로 | Doucet et al. (2001), Andrieu et al. (2010) | 재표집, ESS 규칙 |
| 스위칭 상태공간 모형 | rSLDS (Linderman et al., 2017) | 이산 모드 + 연속 상태 결합 추론. 모드 집중(정리 2)의 대상 |
| 희소 식 발견 | SINDy (Brunton et al., 2016), Hybrid-SINDy (Mangan et al., 2019), SINDy-autoencoder (Champion et al., 2019), EKF-SINDy (Rosafalco et al., 2024) | 후보 라이브러리 위 희소 회귀, 모드별 회귀(Hybrid-SINDy) |
| 구조 있는 동역학 | HNN (Greydanus et al., 2019), LNN (Cranmer et al., 2020), DeLaN (Lutter et al., 2019), port-Hamiltonian NN (Desai et al., 2021), 잠재 port-Hamiltonian 식별 (Rettberg et al., 2025) | 모드별 법칙의 port-Hamiltonian 꼴 ż = (J − R)∇H + G a |
| 접촉 학습 | ContactNets (Pfrommer et al., 2021), Hochlehnert et al. (2021) | 불연속 접촉 동역학의 학습 |
| Lasso 이론 | Bickel, Ritov, Tsybakov (2009), Rudelson & Zhou (2012) | 정리 3의 오라클 상한과 RE 조건 |
| 잠재 동역학 세계 모형 | E2C (Watter et al., 2015), World Models (Ha & Schmidhuber, 2018), PlaNet·Dreamer (Hafner et al., 2019a, b), DVBF (Karl et al., 2016) | 관측에서 잠재 상태를 추론하고 행동 조건 롤아웃 |

## 2. 가까운 대안과 구성 요소별 출처

- **모드별 희소 회귀**: Hybrid-SINDy(Mangan et al., 2019)가 군집으로 모드를 나눈 뒤 모드마다 SINDy를 맞추는 구성을 이미 냈습니다. VHyDRO의 차이는 모드 배정을 예측 필터의 이산 사후에서 가져오는 것입니다. 실험 3의 VHyDRO 대 no-mode 비교는 "모드별로 나눈 회귀 대 합친 회귀"이고, 모드를 무엇으로 나눴는지(필터 사후인지, 섭동한 참 라벨인지)는 부록 A.4에 "small mode-assignment perturbations"로만 적혀 있습니다.
- **방어 혼합**: 혼합 비율을 뽑기 전에 정하고 같은 혼합으로 가중하는 것은 방어 IS의 표준 구성입니다. 논문은 "새 부등식이 아니라 배치 가능한 지지 안전 장치"라고 기여를 한정합니다(§1). 다중 중요도 표집의 균형 휴리스틱(Veach & Guibas, 1995)이나 혼합 비율을 적응적으로 고르는 방법(예: Cornuet et al., 2012의 AMIS)과의 비교는 본문에 없습니다.
- **입자 필터의 부트스트랩 제안**: λ = 1이면 Q_{t,λ} = P_t로 부트스트랩 필터가 됩니다. 실험 1의 변형에 λ = 1(순수 부트스트랩)은 없습니다. `03` §1.4에서 정리 1의 인증 상한은 λ = 1일 때 부트스트랩 필터의 정확한 분산과 같다는 점을 봅니다.
- **스위칭 모형의 모드 집중**: 정리 2는 고정 모드 구간에서 베이즈 사후가 로그 우도비의 마팅게일 집중으로 참 모드에 모인다는 표준 논증입니다(`03` §2).
- **기준선 HMM**: 같은 운동학 특징에 맞춘 HMM입니다. rSLDS나 SLDS처럼 예측 동역학을 가진 스위칭 모형 기준선은 실험에 없습니다.

## 4. 코드 자료 (확인 2026-12-21)

| 자료 | 링크 | 비고 |
|---|---|---|
| 이 논문의 공식 코드 | 찾지 못함 | 원문(본문·부록), arXiv 페이지, neurips.cc 포스터 페이지, `conferences/neurips2026/papers.json`(code_or_project: null)에 링크 없음. 게시본 머리말은 `code_status: none` |
| ManiSkill 2 / 3 | https://github.com/haosulab/ManiSkill | 실험 2의 공개 HDF5 시연 출처. 시연 파일의 크기와 판은 논문에 없음 |
| BridgeData V2 | https://rail-berkeley.github.io/bridgedata/ | 논문이 인용(Walke et al., 2023). 진단 묶음이 이 자료에서 왔는지 본문에 없음 |
