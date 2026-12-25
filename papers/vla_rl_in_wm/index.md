---
title: "RAW-Dream 읽기: 과제 무관 월드 모델 안 VLA 강화학습의 이득은 어디서 나오나"
date: 2026-12-25
venue: "NeurIPS 2026"
venue_note: "포스터 (neurips.cc 공식 목록, id 153917, 본 트랙)"
tags: [world-model, vla, reinforcement-learning, grpo, vlm-reward, libero, paper-review]
paper: https://arxiv.org/abs/2605.12334
code_status: none
summary: "NeurIPS 2026 논문 RAW-Dream(arXiv v2, v1과 비교)의 표와 본문 수치를 재계산하고 검정했습니다. 스위트당 500회를 가정하면 네 월드 모델 조건 모두 1-shot SFT보다 평균으로 분명히 높지만, 16칸 가운데 4칸은 Holm 보정 뒤 구분되지 않고 온라인 RL 대비 우위는 주로 LIBERO-Long에서 나옵니다. '실제 데이터 50배'는 데이터 예산이 같은 비교이고 학습 step 수는 1·10 대 50입니다. 이중 잡음 검증(DNV)은 표 3의 8칸 모두에서 양수지만 칸마다 0.2–5.8점이라 칸별로는 구분되지 않습니다. 과제 이름으로 보면 Object 스위트 물체 10개 중 9개, Long 장면 9개 모두가 사전학습에 쓴 LIBERO-90에 나옵니다. 실로봇은 합산 60/120 → 86/120으로 분명하고 과제별로는 구분되지 않습니다. 직접 짠 numpy toy에서 DNV는 잡음 탓 환각은 잘 거르지만, 환각이 잡음을 바꿔도 반복되는 비율이 0.6–0.7을 넘으면 없는 것보다 나빴습니다."
---

> **논문:** Yucen Wang, Rui Yu, Fengming Zhang, Junjie Lu, Xinyao Qin, Tianxiang Zhang, Kaixin Wang, Li Zhao. *Reinforcing VLAs in Task-Agnostic World Models.* NeurIPS 2026 포스터, arXiv:2605.12334 (v1 2026-05-12, v2 2026-05-20). neurips.cc 포스터 페이지는 이 가운데 6명(Xinyao Qin, Tianxiang Zhang 제외)을 같은 순서로 적습니다.

## 무엇을 하는 논문인가

VLA 정책을 학습된 월드 모델(WM) 안에서 강화학습하면 실제 로봇을 덜 쓰고 정책을 고칠 수 있습니다. 기존 방법은 대상 과제에서 모은 rollout 수천 개로 WM과 보상 모델을 다시 학습합니다. RAW-Dream은 둘 다 대상 과제와 무관하게 준비하자고 제안합니다.

1. **과제 무관 WM:** Wan 2.1-T2V-1.3B를 행동 조건 생성기로 미세조정합니다. LIBERO에서는 LIBERO-90 정책에 행동 잡음을 넣어 90과제에서 실행한 rollout으로, 실로봇에서는 Open X-Embodiment 사전학습 뒤 약 4시간의 원격 조종 놀이 데이터로 학습합니다.
2. **기성 VLM 보상:** Qwen3-VL이 생성 영상과 과제 문장을 보고 성공을 판정합니다. 온도 0.7로 5번 뽑아 4표 이상이면 보상 1입니다. 모델 크기는 스위트마다 8B 또는 32B입니다.
3. **이중 잡음 검증(DNV):** 성공 판정을 받은 rollout만 같은 행동·새 확산 잡음으로 다시 생성하고, VLM이 이번에는 실패라 하면 그 rollout의 이점을 0으로 만듭니다. 한 묶음(G = 8)에서 3개 이상 걸리면 묶음을 버립니다.

새 과제에서는 시연 1개(LIBERO) 또는 3개(실로봇)로 SFT한 뒤 고정된 WM 안에서 GRPO로 학습합니다. 공식 코드와 프로젝트 페이지 주소는 원문과 학회 페이지에서 찾지 못해(2026-12-25 기준 확인하지 못했습니다) 코드 대조 대신 표와 본문 주장을 다시 계산했습니다. v1과 v2의 본문은 "anonymous website"가 "website"로 바뀐 한 줄만 다르고 표는 같습니다.

## 평균 이득은 분명하고, 스위트별로는 갈립니다

논문은 과제당 50회, 스위트당 10과제로 평가하므로 스위트당 500회를 가정했습니다. 표 2·3·6의 모든 값이 k/500으로 나오고 평균과 괄호 안 차이도 다시 계산한 값과 같습니다. 학습 시드 수는 원문에 없어 학습 한 번으로 보았습니다.

![표 2의 1-shot SFT 대비 차이와 95% 구간](images/own_table2_gain.png)

- 네 WM 조건(Zero-Shot, Co-Train, ID-FT, WoVR) 모두 네 스위트를 묶으면 1-shot SFT보다 높습니다(CMH p < 1e-8).
- 스위트별로는 16칸 중 12칸이 Holm 보정 뒤 구분됩니다. Zero-Shot Object(+0.8), Zero-Shot Goal(+8.0), Co-Train Goal(+6.2), WoVR Long(+3.8)은 구분되지 않습니다. 500회 두 군의 검출 한계(검정력 0.8)가 7.6–8.9점이라 이보다 작은 차이는 이 평가 규모로 가리기 어렵습니다.
- 본문의 방법 간 비교는 평균 방향이 모두 맞지만 스위트마다 방향이 갈립니다. Zero-Shot WM은 Online RL (Short)보다 합산 1045 대 957/2000(CMH p = 0.0038)로 높은데, Object에서는 Online RL이 13.0점 높고 Long에서는 Zero-Shot WM이 18.2점 높습니다. Co-Train WM과 Online RL (Long)의 57.1 대 58.8(p = 0.25)은 Object −18.6과 Long +14.2가 상쇄된 결과입니다.

## "실제 데이터 50배"는 데이터 예산의 비교입니다

초록의 "50×"는 Online RL (Short)의 522회 ÷ 10회 = 52.2배입니다. 그런데 Online RL (Short)는 512회로 GRPO 1 step, Online RL (Long)은 2,560회로 10 step이고, WM 안 RL은 50 step(Object 20)입니다. WM 안 RL의 step당 상상 rollout 수는 원문에 없습니다. Online RL (Long)과 같은 step당 256개를 썼다면 상상 rollout은 12,800개입니다(가정). 데이터 예산은 맞췄지만 정책 갱신 횟수는 5–50배 다르고, 같은 step 수의 온라인 RL은 비교에 없습니다.

## WM 충실도와 RL 이득

![표 1 FVD와 표 2 RL 이득](images/own_fidelity_vs_gain.png)

ID-FT WM이 WoVR WM보다 모든 스위트·지표에서 충실하다는 서술은 16칸 모두 맞습니다. 충실도 순서가 RL 이득 순서를 예측한다는 서술은 Spatial·Object·Long에서 맞고, Goal에서는 Zero-Shot 60.2와 Co-Train 58.4가 구분되지 않는 차이로 순서가 바뀝니다. 스위트 4 × WM 4 = 16칸 전체에서 FVD와 RL 이득의 Spearman ρ는 −0.50(p = 0.051)입니다.

## DNV: 방향은 일관되고, 크기는 작습니다

![DNV 있음과 없음의 차이](images/own_dnv_effect.png)

표 3에서 DNV를 더한 차이는 8칸 모두 양수입니다(부호 검정 p = 0.0078, 8칸 묶음 CMH p = 0.011). 칸마다는 0.2–5.8점이고 Holm 보정 뒤 구분되는 칸이 없습니다. WM 조건별로 네 스위트를 묶으면 Zero-Shot p = 0.063, Co-Train p = 0.079입니다. 표 6의 step 10·20 차이는 −4.2–+4.4점이고 칸별 p가 모두 0.18 이상이라, 부록의 "sizable gains"라는 서술과는 크기가 다릅니다. DNV가 몇 개의 rollout을 표시했는지, 표시된 rollout이 실제 시뮬에서 성공이었는지는 원문에 없습니다.

## 보상 정확도와 RL 이득이 어긋나는 곳

이진 보상의 기대값은 E[r] = FPR + (TPR − FPR)·s라서 정책 성공률 s가 오를 때 보상이 오르는 기울기는 TPR − FPR입니다. 표 5의 정밀도·재현율에서 오프라인 데이터의 성공 비율을 0.3 또는 0.5로 가정해 기울기를 구했습니다.

![보상 기울기와 RL 이득](images/own_reward_slope.png)

Qwen3-VL의 Goal 기울기는 0.09–0.18로 작아, Goal의 보상 품질이 낮아 RL 이득이 작다는 부록 B의 설명과 방향이 같습니다. 그런데 Robometer는 Spatial·Goal에서 기울기가 0 근처이거나 음수인데 표 3의 RL 이득은 Qwen3-VL보다 큽니다. 오프라인 평가는 실제 시뮬 rollout에서 했고, RL 중 판정 대상은 WM이 만든 영상입니다. 오프라인 점수가 RL 중 보상 품질을 대신하지 못하는 경우로 보이며, 생성 영상에서의 판정 정확도는 원문에 없습니다.

## "zero-shot" 스위트와 사전학습 데이터

LIBERO 저장소의 과제 목록으로 대상 스위트 과제 이름을 LIBERO-90 과제 이름과 비교했습니다. LIBERO-90은 정책 SFT와 WM 사전학습 데이터의 출처입니다.

- **Object:** 물체 10개 중 9개(bbq sauce 제외)가 LIBERO-90 과제 이름에 나오고, 7개는 LIBERO-90에도 "pick up X and put it in the basket" 과제가 있습니다. 본문의 "entirely novel objects"는 이름으로 보면 다릅니다.
- **Long(LIBERO-10):** 10과제의 장면 9개가 모두 LIBERO-90에 있습니다. 본문도 Long을 LIBERO-90에 가장 가까운 스위트라고 적습니다.
- **Goal:** 10과제 중 5과제가 LIBERO-90의 어떤 과제와 단어 집합 Jaccard 0.75 이상입니다("turn on the stove", "put the wine bottle on the rack"은 1.0).

이름 기준이라 장면 배치와 물체 모델이 같은지는 알 수 없고, LIBERO-90 정책을 그대로 쓰면 Object 성공률이 0.0%이므로 장면 차이는 클 수 있습니다. 그래도 "zero-shot"은 WM이 대상 스위트의 rollout을 보지 않았다는 데이터 규약으로 읽는 것이 정확합니다.

## 실로봇

![실로봇 성공률과 Wilson 95% 구간](images/own_real_world.png)

네 과제 합산 60/120 → 86/120(50.0% → 71.7%)은 CMH p = 0.00037로 분명합니다. 과제별 Fisher p는 0.60, 0.18, 0.038, 0.029이고 Holm 보정 뒤 모두 0.05 이상입니다. 기저 15/30에서 p < 0.05가 되려면 24/30이 필요합니다. 기준선은 3-shot SFT 하나이고, 실로봇 RL의 step 수와 DNV 사용 여부는 원문에 없습니다.

## 그 밖의 본문·표 차이

- §4.4는 1-shot 판정기 보상이 "every suite"에서 SFT 아래로 떨어진다고 쓰지만, Co-Train WM Long은 20.8로 SFT 20.2보다 높습니다(8칸 중 7칸).
- 부록 A.2는 표시된 보상을 남은 평균으로 바꿀 때 표준편차가 줄어드는 효과를 "constant scaling factor"라 쓰지만, 8개 전체로 표준편차를 내면 이점 배율이 묶음의 표시 수(0, 1, 2)에 따라 1.00, 1.07–1.08, 1.15–1.18로 달라집니다. 식 (3)은 신뢰 부분집합으로 정규화한다고 써서 두 서술이 다릅니다.
- 부록 B는 Robometer를 "oracle upper bound"로 두지만, 표 5의 F1은 네 스위트 중 세 곳에서 Qwen3-VL보다 낮습니다.
- 표 2 캡션에 같은 문장이 두 번 들어 있습니다.

## CPU toy: DNV는 어떤 환각을 거르나

DNV는 "잡음을 바꾸면 환각이 사라진다"는 가정에 기댑니다. 그 가정이 깨지면 어떻게 되는지 작은 모형으로 보았습니다(우리 모형, numpy, 16초). 정책은 전략 5개 위의 softmax이고, 그중 하나는 실제 성공 확률 0.05인데 WM이 0.6의 확률로 성공처럼 그려 주는 "WM 속이기" 전략입니다. VLM은 성공처럼 보이는 영상에 한 표당 0.85, 실패처럼 보이는 영상에 0.15로 성공 표를 주고 5표 중 4표 이상이면 보상 1입니다. 환각은 같은 행동에서 비율 ρ만큼 잡음을 바꿔도 반복됩니다. G = 8, step당 16묶음, 60 step, 시드 30개입니다.

![toy: 환각 지속 비율과 버리는 비율](images/own_toy_dnv.png)

- 환각이 모두 잡음 탓이면(ρ = 0) DNV는 실제 성공을 보상으로 준 경우와 거의 같은 결과를 냅니다(최종 실제 성공률 0.687 대 0.696, DNV 없음 0.598).
- ρ가 0.6–0.7이면 DNV 없음과 같아지고, ρ = 0.9이면 0.41로 DNV가 없는 것보다 나빠집니다. 반복되는 환각은 재생성에서도 성공으로 판정되어 남고, 실제 성공은 VLM이 재판정에서 놓쳐 버려지기 때문입니다.
- ρ = 0에서도 DNV가 버린 rollout의 64–90%는 실제 성공이었습니다. 묶음 상대 이점이 남은 rollout의 순위만 쓰므로 이 손실에도 학습이 좋아집니다.

실제 VLM은 같은 영상에서 표가 서로 상관될 수 있어 이 모형은 방향을 보는 결과입니다. 논문의 WM에서 ρ가 어느 쪽인지는 재생성 판정의 일치율을 재면 알 수 있는데, 그 값은 원문에 없습니다.

## 구현할 수 있는지

DNV와 VLM 다수결 보상은 GRPO 루프에 몇십 줄로 붙일 수 있습니다. 논문 수치의 재현에는 WM 학습(Wan 2.1-1.3B, 약 10만 step), WM 안 GRPO(H200 8장으로 약 2일), Qwen3-VL 8B·32B 추론이 필요해 CPU에서는 할 수 없습니다. 실로봇은 놀이 데이터와 WM 가중치가 원문에 없어 재현할 수 없습니다.

## 정리

RAW-Dream은 대상 과제 rollout 없이 WM 안에서 VLA를 강화학습하는 규약을 데이터 양 축(0, 10, 500, 2,500개)으로 정리해 보여 줍니다. 평균 이득과 실로봇 합산 이득은 시행 수로 분명합니다. 스위트별 차이, DNV의 칸별 효과, 실로봇 과제별 효과는 이 평가 규모로 구분되지 않고, 온라인 RL과의 비교는 학습 step 수가 다른 조건입니다. "zero-shot" 스위트는 이름으로 보면 사전학습 데이터와 물체·장면이 많이 겹칩니다. DNV의 효과를 판단하려면 표시 비율과 재생성 판정의 일치율이 필요합니다. 학습 시드 분산과 함께 저자 확인이 필요한 부분입니다.

재계산 스크립트, toy, 그래프 코드와 공개 리포트는 게시 폴더에 함께 있습니다.

## 자료

- [통합 리포트 PDF](report/report_public.pdf)
- [01. 논문 분석: RAW-Dream (arXiv:2605.12334)](analysis/01_paper_analysis.md)
- [02. 선행연구와 관계: RAW-Dream (arXiv:2605.12334)](analysis/02_prior_work.md)
- [03. 수치 재계산과 해석: RAW-Dream (arXiv:2605.12334)](analysis/03_analysis.md)
- [04. 주장 검증과 구현 가능성 (공식 코드 없음)](analysis/04_claim_verification.md)
