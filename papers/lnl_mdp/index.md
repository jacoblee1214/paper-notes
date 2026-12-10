---
title: "잡음 공간 RL에 표현을 얹으면: LNL-MDP와 LARBRID 읽기"
date: 2026-12-10
venue: "NeurIPS 2026"
venue_note: "포스터 (neurips.cc 공식 목록)"
tags: [robotics, reinforcement-learning, diffusion-policy, fine-tuning, paper-review]
paper: https://arxiv.org/abs/2611.07275
code: https://github.com/Maincode-Research/LARBRID
summary: "NeurIPS 2026 포스터 LARBRID를 표 재계산, 그림 판독, 공식 코드 정적 대조, 작은 토이로 읽었습니다. 브리지 식은 결정적 디코더에서 성립하는 항등식이고, 분리 비평가 소거에서 브리지 몫은 Halfcheetah 이득의 약 26%입니다(그림 판독 값). 표 사이 기준선 값과 ±의 정의, 코드 기본 설정과 논문 서술의 차이를 정리했습니다."
---

> **논문:** Yuanchu Liang, Yue Yang, An-Chi He, Hanna Kurniawati. *Efficient Diffusion Policy Fine Tuning with Latent Noise Representation Bridging.* NeurIPS 2026 포스터, arXiv:2611.07275 (v1, 2026-11-05).
> 공식 코드(MIT, Maincode-Research/LARBRID)는 정적으로만 읽었고 실행하지 않았습니다. 논문 그림은 CC BY 4.0이라 출처를 적어 일부를 실었고, 나머지는 우리가 그린 그래프입니다.

## 논문이 묻는 것

사전학습된 확산·흐름 정책은 초기 잡음 w가 정해지면 행동 a = Φ(s, w)를 결정적으로 냅니다. Φ를 얼리고 잡음 정책만 강화학습으로 고치면 역전파 비용이 없습니다. 다만 같은 행동으로 가는 잡음이 많아 잡음의 값 Q~(s, w)와 행동의 값 Q(s, a)의 대응이 불분명합니다. 논문은 이것을 noise aliasing이라 부릅니다.

제안은 환경 MDP가 선형 구조를 가지면 잡음 MDP도 선형이 된다는 관찰(LNL-MDP)과, 특징을 ψ*(s, w) = φ*(s, Φ(s, w))로 당겨오면 Q~(s, w) = Q(s, Φ(s, w))가 된다는 **브리지 식**입니다. 알고리즘 LARBRID는 확산 스펙트럼 표현으로 φ를 배우고 ψ를 φ에 맞추어 SAC로 잡음 정책을 학습합니다. 오프라인에는 FQL 위에 φ 특징을 얹은 LARBRID-I를 씁니다.

![논문 그림 1: noise aliasing과 LNL-MDP의 공유 표현 도식](images/paper_fig1.png)
<p class="cap">그림 1 (논문 원문). © 저자, CC BY 4.0, 출처 arXiv:2611.07275.</p>

## 이 글에서 확인한 것

**브리지 식은 결정적 Φ에서 성립하는 항등식입니다.** 무작위 표 MDP(선형 구조 없음)에 결정적 디코더를 얹어 잡음 MDP의 Q~와 Q(s, Φ(s, w))를 비교하면 최대 오차가 9e-16이었습니다. 선형 구조는 정리 1의 환원에 쓰이고, 정리 1은 ψ*를 아는 이상화에 대한 것이라고 논문 부록 G.2가 적습니다. 실제 알고리즘은 ψ를 회귀로 학습하는 네트워크를 따로 둡니다.

**온라인 곡선 끝값은 본문 서술과 같은 범위입니다.** 그림에서 읽은 값(그림 판독 값)으로 Halfcheetah는 가장 높은 비교 대상 IDQL보다 21.2% 높고, Transport는 DSRL보다 마지막 점에서 62%, 마지막 10% 구간 평균으로 78% 높습니다. Hopper와 Lift에서는 DSRL과 같은 수준입니다. 초록의 "최대 2–3배"는 곡선에서 약한 기준선 대비로 읽힙니다. 표 1에서 가장 높은 기준선 대비 2배 이상은 hum-large(3.5배) 하나입니다.

![논문 그림 2: Gymnasium 온라인 미세조정 곡선](images/paper_fig2.png)
<p class="cap">그림 2 (논문 원문). © 저자, CC BY 4.0, 출처 arXiv:2611.07275.</p>

![논문 그림 3: Robomimic 온라인 미세조정 곡선](images/paper_fig3.png)
<p class="cap">그림 3 (논문 원문). © 저자, CC BY 4.0, 출처 arXiv:2611.07275.</p>

![그림 2·3 판독: LARBRID의 상대 차이](images/own_online_gain.png)
<p class="cap">그래프: 곡선 마지막 점에서 LARBRID와 가장 높은 비교 대상의 상대 차이(그림 판독 값, 눈금 오차 1–2%). 우리가 그린 그래프입니다.</p>

**분리 비평가(SC) 소거에서 브리지 몫은 과제에 따라 다릅니다.** 마지막 10% 구간 평균(그림 판독 값)으로 Halfcheetah는 DSRL 4.73k, SC 5.61k, LARBRID 5.91k라서 DSRL 대비 이득의 약 26%가 브리지에서 나옵니다. Walker에서는 SC(3.44k)가 DSRL(3.72k)보다 낮습니다. 공식 코드에서 SC와 LARBRID는 매칭에 쓰는 잡음 분포(N(0, I) 대 온정책), 갱신 횟수(호출당 1회 대 20회), 출력 차원(1 대 512)도 다릅니다. 그래서 이 소거는 브리지만의 효과가 아니라 매칭 절차 전체의 차이를 보여 줍니다.

![논문 그림 4: π0 미세조정과 분리 비평가 소거](images/paper_fig4.png)
<p class="cap">그림 4 (논문 원문). © 저자, CC BY 4.0, 출처 arXiv:2611.07275.</p>

![논문 그림 9: 소거와 민감도 곡선](images/paper_fig9.png)
<p class="cap">그림 9 (논문 원문). © 저자, CC BY 4.0, 출처 arXiv:2611.07275.</p>

![분리 비평가 소거의 몫](images/own_sc_share.png)
<p class="cap">그래프: 그림 4(d), 9(b)의 마지막 10% 구간 평균(그림 판독 값). 우리가 그린 그래프입니다.</p>

**표 1의 본문 서술은 기준 정의가 필요합니다.** "10과제 중 7과제"는 평균이 최고인 과제 수로는 4개, 최고 기준선과 ± 이내인 과제까지 세면 8개입니다. 휴머노이드 미로 중간 "최소 1.5배"는 가장 높은 기준선 IFQL 대비 1.39배(FQL 대비 5.1배)이고, 시각 과제 "FQL 위 7%"는 5점, 상대 +7.7%입니다.

![표 1 과제별 LARBRID-I와 최고 기준선](images/own_ogbench_best.png)
<p class="cap">그래프: 표 1의 값과 ±를 그대로 그렸습니다. 구간이 겹치는 과제가 많습니다. 우리가 그린 그래프입니다.</p>

**표 사이 기준선 값과 ±의 정의.** 표 1과 표 2는 5개 과제를 공유하는데, 같은 방법·같은 과제 25칸 중 평균과 ±가 모두 같은 칸은 6칸이고 최대 13점(IFQL hum-med 69 대 56) 차이가 납니다. 출처가 각각 DSRL 논문과 FQL 논문입니다. ±의 정의는 적혀 있지 않고, 시드 4개(논문 기재)를 가정하면 SD로 읽을 때 3칸, SE로 읽을 때 19칸이 만들어질 수 없는 값입니다. LARBRID-I의 puzzle-4x4 온라인 68 ± 47은 SD로만 가능하고 최대 분산 배치({100, 100, 72, 0})에 해당합니다.

## 작은 토이

값 수준 증류(스칼라 Q 회귀)와 특징 수준 매칭(64차원 특징 회귀)을 같은 디코더 질의 수에서 비교했습니다. 정답을 잡음 없이 쓴 함수 근사 비교이고, 5 시드 평균에서 특징 수준 매칭이 더 낫지는 않았습니다(M = 1000에서만 값 수준이 낮고 p = 0.02). RL 학습에서 표현 학습이 주는 효과는 이 토이가 다루지 않습니다.

![토이 2 정규화 RMSE](images/own_toy_bridge.png)
<p class="cap">그래프: 토이 2의 정규화 RMSE(5 시드 평균 ± SD). 우리가 그린 그래프입니다.</p>

## 공식 코드와의 대조

공식 저장소의 기본 설정은 논문 서술과 여러 곳에서 다릅니다. 보상 예측 손실이 DiffSR 손실에 포함되어 있고, 잡음 정책은 tanh로 눌린 가우시안이며 잡음 범위가 상자(±1.5, ±1)로 제한됩니다. DSRL과 "같은 하이퍼파라미터"라는 서술과 달리 은닉 크기, 층 수, 잡음 쪽 갱신 수가 설정 파일에서 다릅니다. 오프라인 LARBRID-I의 기본 Q 집계(mean)와 DiffSR 학습률(3e-4)은 표 4(Min, 1e-4)와 다릅니다. Gym 과제는 `-v5` 환경으로 매핑됩니다. 어느 쪽이 실험에 쓰였는지는 저자 확인이 필요합니다.

## 구현 가능성

논문 수치의 재현에는 CUDA와 긴 훈련이 필요합니다(오프라인 코드는 `jax[cuda12]`와 구버전 `d4rl` 고정, 한 과제 100만 스텝이 4090에서 약 1시간). 알고리즘 구조는 작은 연속 제어 과제에서 PyTorch로 구현할 수 있는 규모입니다.

## 자료

- [통합 리포트 PDF](report/report_public.pdf)
- [01 논문 분석 (LNL-MDP와 LARBRID, arXiv:2611.07275)](analysis/01_paper_analysis.md)
- [02 선행연구와 관련 자료 (LNL-MDP와 LARBRID, arXiv:2611.07275)](analysis/02_prior_work.md)
- [03 수치 재계산과 해석 (LNL-MDP와 LARBRID, arXiv:2611.07275)](analysis/03_analysis.md)
- [04 논문과 공식 코드의 대조 (LNL-MDP와 LARBRID, arXiv:2611.07275)](analysis/04_code_verification.md)
