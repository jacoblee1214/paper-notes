# 03. 수치 재계산과 해석: RAW-Dream (arXiv:2605.12334)

재계산은 `analysis/recompute.py`(결과 `recompute_results.json`), toy는 `analysis/toy_dnv_filter.py`(결과 `toy_dnv_filter_results.json`)입니다. 그래프는 모두 직접 그렸습니다(`analysis/plot_figures.py`).

**시행 수 가정.** LIBERO는 §4.1(330행)의 "과제당 50 에피소드"와 스위트당 10과제로 스위트당 500회를 둡니다. 표 2·3·6의 모든 칸이 k/500으로 나오므로 이 가정과 맞습니다. 실로봇은 표 4에 적힌 과제당 30회입니다. 학습 시드 수가 원문에 없어 방법마다 학습 한 번으로 보고, 검정에는 평가 에피소드 사이의 잡음만 넣었습니다. 학습 시드 분산이 있으면 아래 p값은 더 커집니다. 모든 검정은 비쌍체입니다.

## 1. 표 2: 정책 성공률 (V1–V4)

### V1. 산술

- 여덟 행의 스위트 평균과 괄호 안 차이는 다시 계산한 값과 모두 같습니다(반올림 0.05 안). 32칸 모두 k/500으로 나옵니다.
- 초록의 "+8.9%"는 52.25 − 43.35, "50× more real-world data"는 Online RL (Short) 522회 ÷ 10회 = 52.2배입니다. "5× real rollouts"(391–392행)는 2,570 ÷ 510 = 5.04배입니다.
- 500회 두 군에서 양측 0.05·검정력 0.8로 구분할 수 있는 최소 차이는 기저 20%에서 7.6점, 50%에서 8.9점입니다(정규 근사). 이보다 작은 차이는 이 평가 규모로 구분되지 않을 수 있습니다.

### V2. 1-shot SFT 대비 (스위트별 Fisher, 24개 비교 Holm, 네 스위트 CMH)

![표 2 차이와 95% 구간](../report/figures/own_table2_gain.png)

| 방법 | Spatial | Object | Goal | Long | 네 스위트 CMH p |
|---|---|---|---|---|---|
| Zero-Shot WM | +11.2 (Holm 0.0037) | +0.8 (1.0) | +8.0 (0.10) | +15.6 (8e-7) | 6.1e-9 |
| Co-Train WM | +18.6 (2e-8) | +13.8 (0.0002) | +6.2 (0.39) | +16.4 (2e-7) | 2.0e-19 |
| ID-FT WM | +27.4 (2e-19) | +33.4 (7e-27) | +11.2 (0.0038) | +18.4 (4e-9) | 3.3e-51 |
| WoVR WM | +27.0 (8e-19) | +25.2 (1e-14) | +14.2 (9e-5) | +3.8 (1.0) | 1.6e-32 |
| Online RL (Short) | +3.8 (1.0) | +13.8 (0.0002) | +3.0 (1.0) | −2.6 (1.0) | 0.0027 |
| Online RL (Long) | +14.2 (8e-5) | +32.4 (4e-25) | +13.0 (0.0004) | +2.2 (1.0) | 2.3e-25 |

- 384행 "every WM-based RL variant yields a clear improvement over the 1-shot SFT baseline"는 스위트 평균으로는 맞습니다(네 WM 모두 CMH p < 1e-8). 스위트별로는 WM 16칸 중 12칸이 Holm 뒤 구분되고, Zero-Shot Object(+0.8), Zero-Shot Goal(+8.0, 보정 전 p = 0.013), Co-Train Goal(+6.2, 보정 전 0.056), WoVR Long(+3.8)의 4칸은 구분되지 않습니다. Zero-Shot Object는 본문(400행)도 "almost no RL gain"이라고 적습니다.

### V3. 본문의 방법 간 비교

| 비교 (위치) | 합산 | 스위트별 차이 (Fisher p) | CMH p |
|---|---|---|---|
| Zero-Shot WM 대 Online RL (Short), 52.3 대 47.9 (388행) | 1045 대 957 /2000 | Spatial +7.4 (0.019), Object −13.0 (5e-5), Goal +5.0 (0.12), Long +18.2 (9e-11) | 0.0038 |
| Co-Train WM 대 Online RL (Long), 57.1 대 58.8 (390행) | 1142 대 1176 | Spatial +4.4 (0.14), Object −18.6 (2e-10), Goal −6.8 (0.032), Long +14.2 (1e-6) | 0.25 |
| ID-FT WM 대 Online RL (Long), 66.0 대 58.8 (392행) | 1319 대 1176 | Spatial +13.2 (2e-6), Object +1.0 (0.75), Goal −1.8 (0.60), Long +16.2 (3e-8) | 3.7e-7 |
| ID-FT WM 대 WoVR WM, 66.0 대 60.9 (394행) | 1319 대 1218 | Spatial +0.4 (0.93), Object +8.2 (0.0031), Goal −3.0 (0.35), Long +14.6 (8e-7) | 2.9e-4 |

- 네 비교 모두 평균 방향은 본문과 같습니다. 다만 스위트마다 방향이 갈립니다. WM 안 RL의 우위는 대부분 Long에서 나오고, Object에서는 Online RL이 Zero-Shot·Co-Train WM보다 13–19점 높습니다. Online RL은 Long에서 거의 오르지 않습니다(+2.2, −2.6).
- "Co-Train WM RL approaches Online RL (Long)"(390행)은 합산으로 구분되지 않는다는 뜻으로 맞지만, Object −18.6과 Long +14.2가 서로 상쇄된 결과입니다.

### V4. 학습량 비교

| 방법 | 실제 대상 rollout | GRPO step | step당 rollout |
|---|---|---|---|
| Online RL (Short) | 512 | 1 | 512 |
| Online RL (Long) | 2,560 | 10 | 256 |
| WM 안 RL (모든 WM 조건) | 0 (WM·보상용) | 50 (Object 20) | 원문에 없음 |

WM 안 RL이 Online RL (Long)과 같은 step당 256 rollout을 썼다면 상상 rollout은 50 × 256 = 12,800개(Object 5,120개)입니다(가정). 데이터 예산은 맞췄지만 정책 갱신 횟수는 5–50배 다릅니다. 같은 step 수의 Online RL은 비교에 없습니다.

## 2. 표 1과 표 2: WM 충실도와 RL 이득 (V5)

![FVD와 RL 이득](../report/figures/own_fidelity_vs_gain.png)

- "ID-FT가 WoVR보다 모든 스위트·지표에서 낫다"(370행)는 16칸 중 16칸으로 맞습니다. "Long에서 Zero-Shot WM이 WoVR을 앞선다"(343행)는 네 지표 모두 맞지만 LPIPS 차이는 0.01(12.96 대 12.97)입니다.
- "WM 변형의 개선 순서(Zero-Shot → Co-Train → ID-FT)가 RL 이득 순서를 일관되게 예측한다"(398행)는 Spatial·Object·Long에서 맞고, Goal에서는 Zero-Shot 60.2 > Co-Train 58.4입니다(표 1 FVD는 Co-Train 50.3 < Zero-Shot 89.8). 차이 1.8점은 p = 0.61이라 구분되지 않으므로 순서가 바뀌었다기보다 같다고 읽는 것이 맞습니다.
- 스위트 4 × WM 4 = 16칸에서 FVD와 RL 이득의 Spearman ρ = −0.50(p = 0.051), PSNR과는 ρ = 0.60(p = 0.015)입니다. 스위트 안에서는 WoVR까지 넣은 네 WM의 FVD 순위와 RL 순위가 Spatial·Object·Long에서 완전히 같고(ρ = 1.0), Goal은 0.6입니다. 스위트 사이에서는 기저와 보상 품질이 달라 충실도만으로 이득 크기가 정해지지 않습니다.

## 3. 표 3: 보상 모델과 DNV (V6–V7)

### V6. 보상 모델

- 표 3의 Qwen3-VL w/ DNV 두 행은 표 2의 Zero-Shot·Co-Train 행과 같습니다. 여덟 행의 평균·차이·k/500이 모두 맞습니다.
- Qwen3-VL 대 1-shot RM: Zero-Shot WM에서 +13.4–+22.8점(CMH p = 2e-32), Co-Train WM에서 +10.0–+23.0점(3e-21). 446행은 1-shot RM이 "every suite"에서 SFT 아래로 떨어진다고 쓰는데, Co-Train WM Long은 20.8로 SFT 20.2보다 0.6점 높습니다. 여덟 칸 중 일곱 칸이 SFT 아래입니다.
- Qwen3-VL 대 Robometer(DNV 없음): 평균 차이 −1.15점(CMH p = 0.45), +1.25점(0.40)으로 구분되지 않아 "performing comparably"(447행)와 맞습니다. Long에서는 Qwen3-VL이 +8.8, +9.0점(p = 0.002, 0.0015) 높고, Co-Train Object에서는 Robometer가 8.4점(p = 0.008) 높습니다.

### V7. DNV 효과

![DNV 차이](../report/figures/own_dnv_effect.png)

| WM | Spatial | Object | Goal | Long | 평균 | 네 스위트 CMH p |
|---|---|---|---|---|---|---|
| Zero-Shot | +1.8 (0.60) | +1.2 (0.75) | +3.4 (0.30) | +5.0 (0.11) | +2.85 | 0.063 |
| Co-Train | +0.8 (0.83) | +3.8 (0.25) | +0.2 (1.0) | +5.8 (0.061) | +2.65 | 0.079 |

- 여덟 칸 모두 양수라 부호 검정 p = 0.0078, 여덟 칸 묶음 CMH p = 0.011입니다. 칸별로는 Holm 뒤 가장 작은 값이 0.49입니다. "DNV yields consistent gains"(449행)는 방향으로는 맞고, 칸 하나하나의 차이(0.2–5.8점)는 이 평가 규모의 검출 한계(약 8–9점) 아래입니다. 학습이 한 번이라면 학습 시드 사이의 변동이 이 차이보다 클 수 있지만 원문에 그 값이 없습니다.

## 4. 표 6: 초기 학습 (V8)

- 표 6의 괄호 차이는 모두 맞고, Object의 step 20 값은 표 3의 최종값과 같습니다(Object는 20 step에서 멈춤, 부록 A.4).
- step 10·20의 DNV 차이는 Zero-Shot 5승 1무 2패, Co-Train 7승 1패이고, 크기는 −4.2–+4.4점, 칸별 Fisher p는 모두 0.18 이상입니다. 793행 "DNV already delivers sizable gains over the no-DNV baseline on most suites"의 "sizable"은 이 크기와 맞지 않습니다.
- Zero-Shot WM Long은 step 20에서 DNV 유무가 모두 26.8이고 최종(50 step)에서 35.8 대 30.8입니다. Long의 DNV 차이는 step 20 뒤에 생겼습니다.
- Zero-Shot WM Object의 DNV 없음은 step 10에 53.2였다가 step 20에 46.0으로 내려갑니다. 보고된 최종값(step 20)보다 step 10 값이 7.2점 높습니다(266/500 대 230/500, Fisher p = 0.027, 비쌍체 가정). 학습 중간 체크포인트 선택에 따라 Object 결과가 바뀔 수 있습니다.

## 5. 표 5: 보상 오프라인 평가 (V9)

![보상 기울기와 RL 이득](../report/figures/own_reward_slope.png)

- F1은 P, R에서 다시 계산한 값과 반올림 범위 안에서 모두 맞습니다(Robometer Spatial 31.57, Long 62.27은 표 31.5, 62.2와 0.07 이하 차이, 반올림된 P·R로 생기는 범위 안).
- 이진 보상의 기대값은 E[r] = FPR + (TPR − FPR)·s이므로, 정책 성공률 s가 오를 때 보상이 오르는 기울기는 TPR − FPR입니다. 오프라인 데이터의 성공 비율 b가 원문에 없어 0.3과 0.5를 가정하면 FPR = b·R·(1 − P)/(P·(1 − b))입니다.

| 스위트 | Qwen3-VL 기울기 (b = 0.3 / 0.5) | Robometer 기울기 | 표 3 RL 이득, Zero-Shot WM DNV 없음 (Qwen / Robometer) |
|---|---|---|---|
| Spatial | 0.74 / 0.67 | 0.17 / 0.13 | +9.4 / +13.8 |
| Object | 0.88 / 0.82 | 0.92 / 0.89 | −0.4 / +3.6 |
| Goal | 0.18 / 0.09 | −0.01 / −0.15 | +4.6 / +9.6 |
| Long | 0.63 / 0.33 | 0.47 / 0.10 | +10.6 / +1.8 |

- Qwen3-VL의 Goal 기울기는 0.09–0.18로 작아, 부록 B의 "Goal의 보상 품질이 낮아 RL 이득이 작다"와 방향이 맞습니다.
- Robometer는 Spatial·Goal의 기울기가 0에 가깝거나 음수인데 RL 이득은 Qwen3-VL보다 큽니다. 오프라인 P·R은 실제 시뮬 rollout에서 쟀고, RL 중 판정 대상은 WM이 만든 영상입니다. 또 Robometer는 RL에서 하위 청크 단위로 0.85 문턱을 넘으면 그 지점을 끝으로 보는 방식으로 씁니다(부록 A.7). 표 5의 오프라인 점수는 RL에서의 보상 품질을 대신하지 못하는 것으로 보이며, WM 생성 영상에서의 판정 정확도는 원문에 없습니다.
- Robometer를 "oracle upper bound"(442행)로 부르지만 오프라인 F1은 네 스위트 중 세 곳에서 Qwen3-VL보다 낮습니다. 부록 B(762행)는 이를 "weirdly drops"라고 적습니다.

## 6. 표 4: 실로봇 (V10)

![실로봇 성공률](../report/figures/own_real_world.png)

| 과제 | 3-shot SFT | RL | 차이 | Fisher p | Holm (4) |
|---|---|---|---|---|---|
| Stack block | 12/30 | 15/30 | +10.0 | 0.60 | 0.60 |
| Place pot | 22/30 | 27/30 | +16.7 | 0.18 | 0.36 |
| Put spoon | 11/30 | 20/30 | +30.0 | 0.038 | 0.12 |
| Place cup | 15/30 | 24/30 | +30.0 | 0.029 | 0.12 |
| 합산 | 60/120 (Wilson 41–59%) | 86/120 (63–79%) | +21.7 | 0.0009 | CMH 0.00037 |

- 백분율은 모두 k/30과 맞고 평균 71.7%는 86/120입니다. 네 과제를 묶으면 차이가 분명하고(CMH p = 0.00037, 공통 오즈비 2.7), 과제별로는 Holm 뒤 0.05 아래가 없습니다. 기저 15/30에서 p < 0.05가 되려면 24/30이 필요합니다.
- "improvements on every task"(489행)는 방향으로는 맞고, Stack block(+3회)과 Place pot(+5회)은 30회로 구분되지 않습니다.
- 실로봇에는 기준선이 3-shot SFT 하나이고, DNV 절제와 WM 없이 같은 예산으로 학습한 비교는 없습니다. 실로봇 RL의 step 수, 상상 rollout 수, DNV 사용 여부는 원문에 없습니다.

## 7. 부록의 산술 (V11)

- **표준편차 배율(부록 A.2).** 표시된 k개 보상을 남은 평균으로 바꾸고 8개 전체로 표준편차를 내면, 남은 8 − k개로 낸 표준편차보다 작아져 이점이 커집니다. 모집단 표준편차로 √(8/(8 − k)) = 1.069(k = 1), 1.155(k = 2), 표본 표준편차로 1.080, 1.183배입니다. 659행은 이를 "merely a constant scaling factor"라 쓰지만 배율이 묶음마다 표시 수에 따라 1.00–1.18로 달라집니다. 식 (3)은 신뢰 부분집합으로 표준편차를 낸다고 써서 어느 쪽으로 구현했는지는 원문만으로 정해지지 않습니다.
- **5표 중 4표 문턱(부록 A.5).** 한 번 뽑을 때 성공이라 답할 확률이 q면 최종 성공 판정 확률은 q = 0.5에서 0.19, 0.7에서 0.53, 0.9에서 0.92입니다. 판정이 애매한 영상은 대부분 실패로 갑니다. 정밀도를 높이고 재현율을 낮추는 문턱이며, Goal의 낮은 재현율(24.5%)과 같은 방향입니다.
- **DNV 비용(부록 C.3).** 두 번째 생성이 성공 판정 rollout에만 일어나고 생성 비용이 같다면 1.3배는 rollout의 약 30%가 첫 판정에서 성공이라는 뜻입니다(VLM 판정 시간은 뺀 가정).

## 8. LIBERO 과제 이름 겹침 (V12)

LIBERO 저장소의 과제 목록(MIT)으로 대상 스위트 과제 이름을 LIBERO-90 과제 이름(WM 사전학습 데이터와 정책 SFT의 출처)과 비교했습니다. 이름 기준이라 장면 배치, 물체 모델, 카메라가 같은지는 알 수 없습니다.

- **Object:** 물체 10개 중 9개(bbq sauce만 없음)가 LIBERO-90 과제 이름에 나옵니다. 7개(alphabet soup, cream cheese, ketchup, tomato sauce, butter, milk, orange juice)는 LIBERO-90에도 "pick up X and put it in the basket" 과제가 있습니다. 336행 "LIBERO-Object which introduces entirely novel objects"는 이름으로 보면 다릅니다. LIBERO-90 정책을 그대로 쓰면 Object 0.0%이므로(표 2), 장면과 배치는 크게 다를 수 있습니다.
- **Long(LIBERO-10):** 10과제의 장면 9개(LIVING_ROOM_SCENE1·2·5·6, KITCHEN_SCENE3·4·6·8, STUDY_SCENE1)가 모두 LIBERO-90에 있습니다. 본문도 Long을 "the closest suite to LIBERO-90"(343행)이라 적습니다.
- **Goal:** "turn on the stove", "put the wine bottle on the rack"은 LIBERO-90 과제와 단어 집합이 같고(Jaccard 1.0), "open the top drawer and put the bowl inside"(0.83), "put the bowl on top of the cabinet"(0.80), "put the bowl on the plate"(0.75)도 가까운 LIBERO-90 과제가 있습니다. 10과제 중 5과제가 0.75 이상입니다.
- **Spatial:** 모두 "black bowl을 plate에 놓기"이고 LIBERO-90에도 같은 동작 과제가 있습니다(Jaccard 0.33–0.5, 위치 수식어가 달라 낮게 나옴).

따라서 "zero-shot"은 대상 스위트의 rollout을 WM이 보지 않았다는 데이터 규약을 뜻하고, 물체·동작·장면 종류는 상당 부분 사전학습 분포와 겹칩니다. Long에서 Zero-Shot WM이 가장 큰 이득을 낸 것(+15.6)과 Object에서 가장 작은 이득(+0.8)을 낸 것은 이 겹침의 차이와 함께 읽을 수 있습니다.

## 9. CPU toy: 환각과 잡음 있는 보상 아래 DNV 문턱 (T1–T2)

**설계(우리 모형).** 정책은 전략 5개 위의 softmax입니다. 전략마다 실제 성공 확률 p, WM 환각률 h(실제 실패가 성공처럼 그려짐), 누락률 0.1이 있고, "WM 속이기" 전략은 p = 0.05, h = 0.6입니다. VLM은 성공처럼 보이는 영상에 한 표당 0.85, 실패처럼 보이는 영상에 0.15의 확률로 성공 표를 주고 5표 중 v표 이상이면 보상 1입니다. DNV는 보상 1인 rollout만 새 잡음으로 M번 다시 그려 모두 성공 판정일 때만 남깁니다. 환각은 같은 행동에서 비율 ρ만큼 잡음을 바꿔도 반복되고(체계적 오류), 나머지는 새로 h로 뽑힙니다. 표시된 보상은 남은 평균으로 바꾸고, 한 묶음에서 2개보다 많이 표시되면 묶음을 버립니다(부록 A.2). G = 8, step당 16묶음, 60 step, 시드 30개(20261225부터), 전체 16초.

![toy 결과](../report/figures/own_toy_dnv.png)

### T1. 환각 지속 비율과 최종 실제 성공률 (v = 4, 재생성 1번)

| 조건 | 최종 실제 성공률 (30 시드 평균 ± SE) | 속이기 전략 확률 |
|---|---|---|
| 학습 전 | 0.288 | 0.15 |
| 실제 성공 보상 | 0.696 | 0.001 |
| VLM 보상, DNV 없음 | 0.598 ± 0.023 | 0.146 |
| DNV, ρ = 0 (환각이 모두 잡음 탓) | 0.687 ± 0.001 | 0.012 |
| DNV, ρ = 0.5 | 0.655 ± 0.017 | |
| DNV, ρ = 0.7 | 0.576 ± 0.031 | |
| DNV, ρ = 0.9 | 0.406 ± 0.043 | |
| DNV, ρ = 1.0 (환각이 모두 체계적) | 0.301 ± 0.043 | |

- 환각이 잡음 탓이면 DNV 한 번으로 실제 성공 보상과 거의 같은 결과(0.687 대 0.696)가 나옵니다. 이것이 논문이 말하는 경우입니다.
- 환각이 잡음을 바꿔도 반복되면 DNV는 환각을 거의 못 거르면서 실제 성공은 VLM 재판정 누락으로 버립니다. 그래서 ρ ≈ 0.6–0.7에서 DNV 없음과 같아지고, 그 위에서는 DNV가 더 나쁩니다(ρ = 0.9에서 0.41 대 0.60). 해석적 기대 보상으로 보면 ρ = 0.9, v = 4, M = 1에서 속이기 전략의 기대 보상(0.410)이 정답 전략(0.405)을 넘습니다.
- 논문은 재생성 판정의 일치율(같은 행동, 다른 잡음에서 VLM 판정이 같은 비율)이나 표시된 rollout의 실제 성공 비율을 보고하지 않으므로 LIBERO WM의 ρ가 어느 쪽인지 알 수 없습니다.

### T2. 문턱과 재생성 수: 버리는 비율과 편향 (ρ = 0)

| 문턱 v | 재생성 M | 최종 성공률 | 보상 1 중 버린 비율 | 버린 것 중 실제 성공 | 남긴 보상 1의 정밀도 (첫 판정 → 남긴 것) | rollout당 추가 생성 |
|---|---|---|---|---|---|---|
| 3/5 | 0 | 0.639 | 0 | | 0.77 | 0 |
| 3/5 | 1 | 0.688 | 0.17 | 0.64 | 0.90 → 0.96 | 0.60 |
| 4/5 | 0 | 0.598 | 0 | | 0.71 | 0 |
| 4/5 | 1 | 0.687 | 0.28 | 0.79 | 0.91 → 0.96 | 0.50 |
| 4/5 | 2 | 0.690 | 0.47 | 0.86 | 0.93 → 0.98 | 0.86 |
| 5/5 | 1 | 0.680 | 0.63 | 0.85 | 0.88 → 0.94 | 0.26 |
| 5/5 | 2 | 0.668 | 0.85 | 0.90 | 0.91 → 0.98 | 0.35 |

- DNV가 버린 rollout의 64–90%는 실제 성공입니다. DNV는 정밀도를 올리는 대신 실제 성공 신호를 많이 버리는 필터이고, 그래도 이득이 나는 것은 묶음 상대 이점이 남은 rollout의 순위만 쓰기 때문입니다.
- DNV가 없을 때는 문턱을 높일수록 나빠집니다(3/5 0.64 → 5/5 0.50). 이 모형에서 4/5·5/5 문턱은 환각 영상의 판정을 거의 막지 못하면서 실제 성공의 재현율만 낮춥니다. 논문의 4/5 문턱이 이 trade-off에서 어디에 있는지는 표 5의 P·R 외에 판단할 근거가 원문에 없습니다.
- 이 toy는 VLM 표가 영상마다 독립이라고 둡니다. 실제 VLM은 같은 영상에서 표가 서로 상관될 수 있고, 그러면 5표 다수결이 주는 이득이 줄어듭니다.

## 10. 본문·표 불일치 (K1–K8)

| ID | 위치 | 내용 |
|---|---|---|
| K1 | 표 2 캡션 (349–350행) | "Bold rows correspond to our method with different WM conditions." 문장이 두 번 반복됨 |
| K2 | §4.4 446행 대 표 3 | "degrading the policy below the SFT baseline on every suite"인데 Co-Train WM Long 1-shot RM은 20.8 > 20.2 |
| K3 | §4.2 336행 대 LIBERO 과제 목록 | "entirely novel objects"인데 Object 물체 10개 중 9개가 LIBERO-90 과제 이름에 있음 (V12) |
| K4 | 식 (3) 대 부록 A.2 | 식 (3)은 신뢰 부분집합으로 평균·표준편차를 냄. A.2는 표시된 보상을 남은 평균으로 바꾼 고정 크기 묶음을 쓰고 표준편차가 줄어든다고 적음. 두 서술은 표준편차를 어느 집합으로 내는지에서 다르고, A.2의 "constant scaling factor"는 묶음마다 1.00–1.18로 달라짐 (V11) |
| K5 | 부록 B 442행 대 표 5 | Robometer를 "oracle upper bound"로 두지만 오프라인 F1이 네 스위트 중 세 곳에서 Qwen3-VL보다 낮음 |
| K6 | 부록 C.3 793행 대 표 6 | "sizable gains ... on most suites"인데 step 10·20 DNV 차이는 −4.2–+4.4점, 16칸 중 12칸 양수, 칸별 p ≥ 0.18 |
| K7 | §4.3 398행 대 표 2 Goal | "consistently predicts the ordering"인데 Goal은 Zero-Shot 60.2 > Co-Train 58.4 (구분되지 않는 차이) |
| K8 | 부록 B 763행 대 표 2 | Goal을 "the lowest gain in RL performance across the four suites"의 이유로 듦. 네 WM 조건 평균 이득으로는 Goal이 가장 작지만(9.9점), 조건별로 가장 작은 스위트는 Zero-Shot에서 Object(+0.8), WoVR에서 Long(+3.8)이고 Goal은 Co-Train·ID-FT에서만 가장 작음 |

## 11. 재현에 필요한데 원문에 없는 것

1. LIBERO-90 탐색 데이터: rollout 수, 행동 잡음 크기, 성공·실패 비율.
2. WM 안 RL의 step당 상상 rollout 수(초기 상태 수 × 묶음), 학습 시드 수, 평가 시드.
3. DNV의 표시 비율, 버린 묶음 비율, 보상이 모두 같아 버린 묶음 비율, 표시된 rollout의 실제 성공 비율.
4. 스위트별 VLM 크기(8B, 32B)와 프롬프트를 고른 기준과 데이터.
5. 오프라인 보상 평가(표 5) 데이터의 성공 비율, 정책 구성, WM 생성 영상에서의 평가.
6. 실로봇: 놀이 데이터 양(4시간 외 프레임·에피소드 수), OXE 사전학습 부분집합, 실로봇 RL step 수와 상상 rollout 수, DNV 사용 여부, 평가 초기 배치 무작위화.
7. 공식 코드, WM 가중치, 놀이 데이터(2026-12-25 기준 확인하지 못했습니다).
