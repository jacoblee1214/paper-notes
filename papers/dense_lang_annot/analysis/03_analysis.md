# 03. 수치 재계산과 toy 검증 (DeMiAn, arXiv:2605.17077 v1)

재계산은 `analysis/recompute.py`(→ `recompute_results.json`), toy는 `analysis/toy_oracle.py`(→ `toy_oracle_results.json`), 공개 주석 통계는 `analysis/annotation_stats.py`(→ `annotation_stats_results.json`)에 있습니다. 모두 CPU에서 돌고 합쳐 5초 안쪽입니다. 검정은 두 비율의 Fisher 정확 검정(양측), 구간은 Wilson 95%, 여러 비교는 Holm 보정입니다.

**시행 수 가정:** 표 2 RoboCasa는 과제당 100회(부록 B.2 "5 seeds × 20 episodes", 표 6 Test), 표 2·7 MolmoSpaces는 벤치마크당 180회(표 6 Test), 표 5는 360회(18과제 × 20회), 표 8은 340회(표 6 Dev)와 1,700회 둘 다 봅니다. 성공 수는 k = round(n·p)로 두어 ±1 오차가 있습니다. 표 2의 각 행은 정책 학습 1회로 보고, 학습 변동은 어느 계산에도 넣지 않았습니다.

## 1. 표 재계산

### V1. 표 2 평균

RoboCasa 17과제 평균을 다시 내면 보고된 Avg와의 차이가 모든 행에서 ±0.5점 이내입니다(최대 VLA Arm Pose −0.47점, WAM Physical Motion +0.47점). MolmoSpaces Avg(네 가족 요약의 평균)도 ±0.5점 이내입니다. 반올림으로 설명됩니다.

### V2. 표 7 → 표 2 MolmoSpaces 열

표 2 캡션대로 Pick·P+P는 표 7의 Std·Hard 평균, NextTo는 ID, Color는 그대로 두면 표 2 값과 0.005 안에서 맞습니다. 예외는 VLA 오라클 행(최대 0.02 차이)이고, 원인은 K1입니다. 표 7의 Pick Avg는 Std·Hard·OOD 셋의 평균, P+P Avg는 Std·Hard 둘의 평균으로 캡션과 맞습니다(P+P를 셋의 평균으로 보면 0.03–0.14 차이).

### V3. 오라클 행의 규칙

| 표·정책 | 열 수 | 다섯 고정 행 최댓값과 같은 열 | instructor까지 넣은 최댓값과 같은 열 | instructor > 오라클인 열 |
|---|---|---|---|---|
| 표 2 VLA | 21 | 21 | 15 | 6 (RoboCasa 5과제 + MolmoSpaces Color) |
| 표 2 WAM | 21 | 21 | 10 | 11 (RoboCasa 8과제 + 3열) |
| 표 7 VLA | 9 | 5 | 9 | 0 |
| 표 7 WAM | 9 | 9 | 4 | 5 |

- 표 2의 오라클은 다섯 고정 행(Baseline–Reasoning)의 열별 최댓값이고, 표 7 VLA의 오라클만 instructor 행까지 넣은 최댓값입니다(Pick Std .80, Pick OOD .28, P+P OOD .27, Color .48이 instructor 값). 표 7 캡션은 "annotation rows의 열별 최댓값"이라고 적습니다.
- 다섯 고정 행 최댓값의 RoboCasa 평균은 VLA .519(보고 .52), WAM .204(보고 .20)입니다.
- VLA에서 instructor가 오라클보다 높은 과제: OpenDrawer(.47 대 .14, +33점), PnPCounterToStove(+6), PnPDrawerToCounter(+1), PnPToasterToCounter(+10), TurnOnMicrowave(+6). WAM은 8과제입니다. instructor 행의 정책은 다섯 조건을 섞어 학습한 것이라(4.2절) 고정 행과 다른 정책입니다.

### V4. 본문 수치

4.1절의 과제별 예(SlideDishwasherRack .38 → .75, CoffeeSetupMug .29 → .60, CloseToasterOvenDoor .60 → .74), MolmoSpaces Pick +13점(Scene Composition), NextTo +8점(Reasoning), "오라클 52%, 기준선 +8점, 최고 고정 측면(Physical Motion 46%) +6점", 4.2절 "44% → 49%, 오라클(51–52%)과 2–3점"은 모두 표 2와 맞습니다. WAM RoboCasa의 instructor − 기준선은 +1점(.19 대 .18)입니다.

### V5. RoboCasa 검정 (과제당 100회 가정)

| 정책 | 행 | 성공 / 1700 | 기준선 | Fisher p | 과제 층화 CMH p | Holm 후 유의한 과제 |
|---|---|---|---|---|---|---|
| VLA | Physical Motion | 788 | 753 | 0.24 | 0.17 | CoffeeSetupMug +, SlideDishwasherRack +, TurnOnMicrowave −, TurnOnSinkFaucet − |
| VLA | Scene Composition | 750 | 753 | 0.94 | 0.91 | SlideDishwasherRack +, TurnOnSinkFaucet − |
| VLA | Arm Pose | 638 | 753 | 1e-4 | < 1e-4 | 네 과제 − |
| VLA | Reasoning | 627 | 753 | < 1e-4 | < 1e-4 | TurnOnElectricKettle − |
| VLA | w/ instructor | 840 | 753 | 0.003 | 0.0009 | CoffeeSetupMug +, OpenDrawer + |
| WAM | Physical Motion | 314 | 303 | 0.66 | 0.61 | 없음 |
| WAM | w/ instructor | 325 | 303 | 0.35 | 0.32 | 없음 |

- VLA instructor의 Wilson 구간은 47.0–51.8%, 기준선은 41.9–46.7%입니다. 오르는 과제 10개, 내리는 과제 4개(부호 검정 p = 0.18)입니다.
- 네 측면 가운데 기준선보다 확실히 높은 고정 측면은 없고, Arm Pose와 Reasoning은 확실히 낮습니다. WAM에서는 Arm Pose(p = 0.026)와 Reasoning(p = 0.016)이 낮고 나머지는 구분되지 않습니다.

![표 2 DeMiAn VLA RoboCasa 17과제](../report/figures/own_robocasa_tasks.png)

<p class="cap">그림 V5. 표 2 DeMiAn VLA RoboCasa 17과제의 다섯 고정 행과 instructor 행. 회색 막대는 기준선의 Wilson 95% 구간(과제당 100회 가정). 직접 그린 그래프.</p>

### V6. MolmoSpaces 검정 (벤치마크당 180회 가정, 9개)

- VLA: instructor +5.3점(CMH p = 0.0007), Scene Composition +3.8점(p = 0.014), Reasoning +3.8점(p = 0.015), Physical Motion +2.5점(p = 0.10), Arm Pose +0.8점(p = 0.60). 벤치마크별 Holm 후 유의한 것은 Pick Std 하나(Scene Composition, Reasoning, instructor)입니다.
- WAM: instructor +3.4점(CMH p = 0.005, Holm 후 P+P OOD), 고정 측면은 모두 p ≥ 0.10입니다.

### V7. 과제 × 측면 상호작용 (이항 GLM, 가법 모형의 이탈도)

| 표·정책 | 이탈도 / 자유도 | dispersion | p |
|---|---|---|---|
| RoboCasa VLA, 다섯 행 | 203.3 / 64 | 3.18 | 2e-16 |
| RoboCasa VLA, 네 측면 | 125.9 / 48 | 2.62 | 7e-9 |
| MolmoSpaces VLA, 다섯 행 | 51.6 / 32 | 1.61 | 0.016 |
| RoboCasa WAM, 다섯 행 | 50.0 / 64 | 0.78 | 0.90 |
| MolmoSpaces WAM, 다섯 행 | 23.0 / 32 | 0.72 | 0.88 |

- VLA에서는 "과제 효과 + 측면 효과"로 설명되지 않는 변동이 이항 잡음의 3배 남습니다. 다만 이 검정은 행마다 학습 1회를 가정하므로, 같은 설정을 다시 학습할 때 과제별 성공률이 이만큼 흔들리면 상호작용과 구분되지 않습니다. 학습 반복 결과는 논문에 없습니다.
- WAM에서는 가법 모형으로 충분합니다(dispersion < 1). WAM에서 "측면마다 이기는 과제가 다르다"는 표 2만으로는 시행 수 잡음과 구분되지 않습니다.
- 과제마다 1위인 행(VLA, 동점 포함): Physical Motion 6, Baseline 6, Scene Composition 4, Arm Pose 2, Reasoning 1. 단독 1위로는 Reasoning이 0입니다.

### V8. 표 8 (RoboCasa Dev)

- 표 8의 여덟 값 가운데 340회(표 6 Dev) 격자에 맞는 것은 두 개(47.4, 52.4)이고, 1,700회 격자에는 여덟 개 모두 맞습니다.
- 1,700회로 두면 SFT instructor 대 무작위 측면 p = 0.028, 대 기준선 p = 0.0004, 오라클 대 SFT p = 0.26입니다. 340회로 두면 각각 0.36, 0.14, 0.65입니다.
- 표 8에서 가장 좋은 GT 고정 측면은 reasoning(50.1%)인데, 표 2(시험)에서 Reasoning으로 학습한 정책은 가장 낮은 축(.37)입니다. 표 8은 같은 체크포인트(다섯 조건을 섞은 정책)에 추론 시 주석만 바꾼 결과이고 표 2는 측면마다 따로 학습한 결과라 두 표의 측면 순위는 다른 양입니다.

### V9. 표 3 비동기

- 1.87초에 21.9스텝이면 스텝당 85.4 ms(초당 11.7스텝)이고, 400스텝 에피소드의 5.5%가 주석 없이 진행됩니다.
- 비동기 49.0% 대 동기 49.5%는 1,700회 가정에서 p = 0.78입니다.
- 중앙값 주입 스텝 23은 행동 청크 8의 배수가 아닙니다. 본문의 "다음 청크 경계에 끼운다"면 주입 스텝은 8의 배수여야 합니다(K10, `04` D6).

### V10. 표 5 composite (360회 가정)

| 비교 (전체 과제 성공률) | 성공 수 | p |
|---|---|---|
| DeMiAn-fix 대 기준선-fix | 54 대 47 | 0.52 |
| DeMiAn-dynamic(GT) 대 기준선-dynamic(GT) | 79 대 68 | 0.36 |
| DeMiAn-dynamic(instructor) 대 기준선-dynamic(GT) | 65 대 68 | 0.85 |
| DeMiAn-dynamic(GT) 대 기준선-fix | 79 대 47 | 0.0023 |

19% 근처에서 80% 검정력(양측 0.05)으로 구분되는 차이는 약 8.9점입니다. 같은 프롬프트 방식 안의 차이(2–3점)는 이보다 작습니다. 뚜렷한 차이(+9점)는 프롬프트 방식(fix → dynamic, GT 원자 문장)과 정책을 함께 바꾼 비교에서만 나옵니다.

### V11. 계산량 (4.4절, 부록 A.3)

- A.3 산술은 맞습니다: F_call = 2 · 3e9 · 8,350 = 5.01e13, 1M 클립 측면 1개 5.01e19, 비용 $1,144(호출당 $1.1e-3), 네 측면 2.0e20.
- 4.4절 "약 62% 적은 계산, 약 1.3e20 절감"을 같은 성능 지점의 두 계산량으로 풀면 기준선 C_B = 1.3e20 / 0.62 = 2.10e20, DeMiAn C_D = 0.80e20입니다.
- 측면 1개 주석 5.0e19는 C_D의 63%입니다. 그러면 DeMiAn 쪽 학습 계산은 약 3.0e19로 기준선의 14%가 됩니다. 네 측면 주석(2.0e20)은 C_D보다 큽니다.
- 그림 5B가 측면 몇 개로 학습했는지, x축에 주석 계산을 측면 몇 개분 넣었는지는 본문에 없습니다.
- 참고(가정): π0.5를 3.3e9 파라미터, 표본당 800토큰, 6ND, 배치 256으로 두면 스텝당 4.1e15 FLOPs이고, C_B는 약 51.7K 스텝, 측면 1개 주석은 약 12.4K 스텝에 해당합니다.

![계산량 산술](../report/figures/own_compute.png)

<p class="cap">그림 V11. 4.4절의 62%·1.3e20에서 역산한 계산량과 부록 A.3의 주석 계산량. 직접 그린 그래프.</p>

### V12. 저장소 라우팅 표와 표 2

저장소 `runs/robocasa/task_caption_routing_augmented.json`의 과제별 1순위 측면(가중 0.8)을 표 2 VLA의 과제별 1위 행(동점 포함)과 견주면 17개 중 4개가 맞습니다.

| 1순위 | 과제 수 | 비고 |
|---|---|---|
| current_action (physical_motion) | 5 | |
| environment-simple (scene_composition) | 4 | |
| None (빈 표적) | 5 | CoffeeSetupMug, PnPSinkToCounter, SlideDishwasherRack, TurnOffStove, TurnOnElectricKettle |
| action_for_policy | 2 | 논문의 네 측면에 없는 키 |
| agent_arm_start_state (arm_pose) | 1 | |
| reasoning-short (reasoning) | 0 | |

- 빈 표적인 CoffeeSetupMug와 SlideDishwasherRack은 표 2에서 Physical Motion 이득이 가장 큰 두 과제입니다(+31, +37점). 라우팅 표는 개발 집합, 표 2는 시험 집합에서 나왔으므로 다를 수 있지만, 둘의 거리가 이만큼입니다.
- 저장소의 MolmoBot 개발 보상 표(`runs/molmobot/reward_table_mix5_argmax/reward_table.json`)는 NextTo 값이 18회 격자, 나머지가 20회 격자에 있습니다. 20회에서 p = 0.5의 표준오차는 0.11이고, 예컨대 pnp_std의 1위와 2위(.70 대 .65, 14/20 대 13/20)는 p = 1.0입니다.

### V13. 평가 시드 겹침

저장소 평가 스크립트의 규칙은 에피소드 시드 = 기본 시드 + 과제 번호 × 10000 + 에피소드 번호입니다. 표 6의 기본 시드 42–46에 에피소드 0–19를 돌리면 기본 시드마다 시드 범위가 1씩 밀려 겹칩니다.

| 구성 | 에피소드 | 서로 다른 장면 | 5번 반복된 장면 |
|---|---|---|---|
| Test 5 × 20 | 100 | 24 | 16 |
| Dev 5 × 4 | 20 | 8 | 0 (최대 4번) |
| Dev 5 × 20 | 100 | 24 | 16 |

같은 장면 안의 결과 상관(ICC)을 ρ라 하면 과제당 유효 표본 수는 ρ = 0, 0.2, 0.5, 1에서 100, 58, 36, 22입니다. 앞의 Fisher·CMH 검정은 ρ = 0을 가정하므로, 장면 난이도가 결과를 좌우할수록 p값은 실제보다 작게 나옵니다. 정책마다 같은 장면을 쓰므로 정책 사이 비교에서는 장면 효과가 일부 상쇄됩니다.

### V14. 주석 데이터 규모

- 공개 MolmoBot 주석(Hugging Face revision 3b70fe1a)의 README는 여섯 하위 키가 모두 있는 완전한 궤적 542,321개(Pick 359,550, PnP 88,474, NextTo 71,112, Color 23,185)를 적습니다. manifest의 고유 레코드는 743,260개, 입력 줄은 1,895,793개입니다.
- 본문은 MolmoBot을 "1M clips"로 적고, 부록 B.1은 표 2·7의 20% 부분집합이 223K 궤적이라고 적습니다(전체 1.115M에 해당).

### V15. T = 2, top-3 softmax의 가중 (부록 C.2)

p_k ∝ exp(w_k / 2)를 상위 세 측면에만 두는 규칙을 0–1 성공률에 적용한 결과입니다.

| 입력 | 1순위 가중 범위 | 평균 |
|---|---|---|
| 표 2 VLA RoboCasa 17과제 (다섯 행) | .333–.355 | .342 |
| 표 2 WAM RoboCasa 17과제 | .334–.341 | .336 |
| 저장소 MolmoBot 개발 보상 표 6행 | .336–.349 | .340 |
| 표 8 과제 평균 | .336 | |
| 이론 최대 (성공률 1, 0, 0) | .452 | |
| 같은 규칙에 백분율(0–100)을 넣을 때, 표 2 VLA | .333–.999 | .798 |

성공률 단위에서는 상위 세 측면이 거의 같은 확률로 뽑혀, 이 규칙은 "상위 셋 안에서 균등"과 거의 같습니다. 측면을 가리는 것은 top-3 절단뿐입니다. 저장소 RoboCasa 라우팅 표의 가중은 0.8/0.1/0.1이고 MolmoBot은 argmax입니다(`04` D1–D3). 논문이 w를 어떤 단위로 넣었는지는 저자 확인이 필요합니다.

## 2. toy 검증 (`toy_oracle.py`, 시드 0, 이항 반복 20,000, 장면 반복 3,000)

### T1. 같은 시험으로 고르고 재는 오라클의 편향 (null)

과제마다 다섯 행의 참 성공률이 같다고(그 과제 다섯 행의 평균) 두고, 과제당 100회씩 다시 뽑아 오라클과 "오라클 − 최고 고정 행"을 계산했습니다.

| 정책 | 오라클 − 참값 (null 평균, 5–95%) | "오라클 − 최고 고정 행" null 평균 (5–95%) | 관측 | null 꼬리 확률 |
|---|---|---|---|---|
| VLA | +4.9점 (3.8–6.1) | 3.7점 (2.6–4.8) | 5.5점 | 0.003 |
| WAM | +4.1점 (3.0–5.2) | 3.1점 (2.1–4.0) | 1.9점 | 0.98 |

- 같은 장면을 다섯 행이 공유하고 장면 난이도가 로짓 σ = 1, 2로 흔들리는 변형에서도 VLA 꼬리 확률은 0.001, 0.000이고 WAM은 0.98입니다.
- VLA "오라클 − 기준선" 7.6점은 null 평균 4.9점, 꼬리 0.01입니다.
- 해석: VLA에서는 오라클 이득이 잡음만으로 나오는 크기보다 큽니다. 그러나 관측 5.5점 가운데 약 3.7점은 고르는 과정만으로 생기는 몫입니다. WAM의 오라클 이득은 null보다 작습니다.

![null에서 오라클 - 최고 고정 행](../report/figures/own_oracle_null.png)

<p class="cap">그림 T1. 참 성공률이 행마다 같은 null에서 "오라클 − 최고 고정 행"의 분포와 관측값(과제당 100회 가정, 학습 변동 없음). 직접 그린 그래프.</p>

### T2. 개발 집합으로 고르고 시험 집합으로 재기

개발 20회(표 6 Dev 규모)로 과제마다 측면을 고르고, 시험 100회로 잰 값을 시험 오라클과 견줬습니다. 참값은 세 가지로 두었습니다: null, 관측 표를 참으로 둔 경우(plug-in), 관측 이질성을 이탈도로 줄인 경우(shrunk, VLA λ = 0.685, WAM은 dispersion < 1이라 λ = 0).

| 정책 | 참값 가정 | 시험 오라클 | 개발로 고른 값 (시험) | 차이 |
|---|---|---|---|---|
| VLA | null | 46.8 | 41.8 | 4.9점 |
| VLA | plug-in | 53.1 | 48.7 | 4.4점 |
| VLA | shrunk | 51.1 | 46.5 | 4.7점 |
| WAM | null | 20.8 | 16.7 | 4.1점 |
| WAM | plug-in | 22.4 | 18.3 | 4.1점 |
| WAM | shrunk | 21.4 | 17.2 | 4.2점 |

instructor가 현실에서 도달할 수 있는 기준은 "개발 집합으로 고른 측면"이고, 이 값은 시험 오라클보다 4–5점 낮습니다. VLA plug-in에서 이 값(48.7)은 instructor(49%)와 비슷합니다.

![개발 집합으로 고르기](../report/figures/own_honest_select.png)

<p class="cap">그림 T2. 시험 오라클, 개발 20회로 고른 선택의 시험 값, 참 과제별 최고값(VLA, 세 가지 참값 가정). 직접 그린 그래프.</p>

### T3. 모수 붓스트랩 편향 보정

관측 표를 참으로 두고 다시 뽑아 오라클의 편향을 추정해 빼면, VLA 편향 1.2점 → 보정 오라클 50.7%(instructor보다 1.7점 위), WAM 편향 2.1점 → 18.3%(instructor보다 0.7점 아래)입니다. 관측 표를 참으로 두면 이질성이 큰 쪽으로 치우치므로 이 편향 추정은 작은 쪽입니다.

### T4. "어느 고정 측면도 지배하지 않는다"의 null

| 정책 | 한 행이 1위(동점 포함)인 과제 수의 최댓값: 관측 | null 평균 (5–95%) | P(null ≥ 관측) | P(null에서 한 행이 17과제 모두 1위) |
|---|---|---|---|---|
| VLA | 6 | 6.25 (5–8) | 0.73 | 0 |
| WAM | 7 | 6.41 (5–8) | 0.42 | 0 |

참 성공률이 행마다 같아도 한 행이 모든 과제에서 이기는 일은 생기지 않습니다. "no fixed aspect dominates"는 이 표에서 잡음과 같은 수준의 관측이고, 측면 효과의 이질성을 보이려면 V7 같은 상호작용 검정과 학습 반복이 필요합니다.

## 3. 공개 주석 통계 (`annotation_stats.py`, Color 설정 23,185궤적, 집 5,339개)

영상은 받지 않았으므로 주석이 영상과 맞는지는 잴 수 없습니다. 글로 잴 수 있는 것만 셉니다. 저장소의 측면 키와 논문 이름의 대응은 current_action = physical_motion, environment-simple = scene_composition, agent_arm_state = arm_pose, reasoning-short = reasoning입니다.

### S1. 길이와 문장 상한

| 측면 | 공개 프롬프트의 문장 상한 | 단어 평균 | 2문장 이하 | 자기 상한 이하 |
|---|---|---|---|---|
| physical_motion | 5 | 30.9 | 96.2% | 100% |
| scene_composition | 2 | 48.8 | 42.8% | 42.8% |
| arm_pose | 3 | 50.7 | 8.7% | 98.1% |
| reasoning | 5 | 56.7 | 22.1% | 98.2% |

본문 3절은 "두 문장 상한"을 적습니다. 공개 프롬프트의 상한은 측면마다 다르고(constraint 문구 "under 5/2/3/5 sentences"를 "N문장 이하"로 읽음), 2문장 이하인 주석은 측면에 따라 9–96%입니다. scene_composition은 상한이 2인데 57%가 3문장 이상입니다. "under 2"를 "2문장 미만"으로 엄격하게 읽으면 scene_composition은 0.4%만 지킵니다.

### S2. 중복

정확히 같은 문장의 비율은 physical_motion 6.1%, arm_pose 1.1%, reasoning 1.0%, scene_composition 0%입니다.

### S3. arm_pose에 동작 서술

arm_pose 프롬프트는 "동작 자체는 서술하지 말 것"을 요구하는데, 85.2%에 동작 동사(move, lift, place, grasp, lower, release, retract, extend 계열)가 들어 있습니다.

### S4. 색 단어

과제 문장에 색 단어가 있는 23,171궤적에서 physical_motion이 과제의 색 단어를 모두 담은 비율은 78.8%(21.2%가 하나 이상 빠뜨림)이고, 과제에 없는 색 단어를 쓴 비율은 18.7%입니다.

### S5. reasoning의 성공 단정

reasoning의 94.9%가 과제 성공이나 완료를 단정하는 표현을 씁니다. 성공한 시연만 주석했다면 맞는 서술이지만, 정책이 이 문장을 조건으로 받을 때 정보가 거의 없는 부분입니다.

## 4. 일관성 검사

| 번호 | 위치 | 무엇이 다른가 |
|---|---|---|
| K1 | 표 2 VLA 오라클, 표 7 VLA 오라클 | 표 2는 다섯 고정 행의 최댓값, 표 7 VLA는 instructor 행까지 넣은 최댓값입니다. 그래서 MolmoSpaces Color 오라클이 표 2 .46, 표 7 .48이고, 표 2의 VLA 오라클 Pick(.61)과 표 7에서 유도한 값(.625)이 다릅니다(V2, V3). |
| K2 | 표 2·7 캡션, 4.1절 | "Pick"이 표 2에서는 Std·Hard 평균, 표 7 Avg에서는 Std·Hard·OOD 평균입니다. 4.1절 "Scene Composition이 Pick에서 +13점"은 표 2 기준이고 표 7 Pick Avg로는 +11점입니다. |
| K3 | 4절 정책 모델, 4.2절, 참고문헌 | "openpi 0.5 [5]"의 [5]는 π0 논문이고 π0.5는 [4]입니다. Qwen3.5-2B의 인용 [34]는 Qwen3.5-Omni 보고서입니다. |
| K4 | 표 6, 표 8 | 표 6은 RoboCasa Dev를 340회로 적는데 표 8 값은 1,700회 격자에 맞습니다(V8). |
| K5 | 표 3 캡션과 표 | 캡션은 동기 모드에서 생성 지연이 정책을 직접 늦춘다고 적는데, 동기 행의 생성 시간 칸은 0입니다. |
| K6 | 3절, 부록 A, 공개 프롬프트 | 3절은 "최대 10프레임"과 "두 문장 상한", 부록 A는 "구간 영상"과 "측면별 길이 상한", 공개 프롬프트는 5/2/3/5문장입니다(S1, `04` D10–D11). |
| K7 | 초록, 1·3절, 부록 B.1, 공개 데이터 | "1M" MolmoBot 클립 대 공개 완전 궤적 542,321개(manifest 고유 743,260개), 223K = 20%(V14). |
| K8 | 부록 C.1 | "reasoning은 어느 과제에서도 단독 1위가 없고, 같은 양상이 WAM에도 이어진다"고 적는데, WAM에서는 TurnOnSinkFaucet에서 Reasoning이 단독 1위입니다(.16 대 기준선 .14). VLA에서는 맞습니다(V7). |
| K9 | 표 6, 저장소 MolmoBot 보상 표 | 표 6은 MolmoSpaces Dev를 벤치마크당 20회로 적는데, 저장소 보상 표의 NextTo 값은 18회 격자에 있습니다(V12). |
| K10 | 3절·4.2절, 표 3 | "다음 행동 청크 경계에 주입"이면 주입 스텝은 청크 8의 배수인데 중앙값이 23입니다(V9, `04` D6). |

## 5. 시행 수와 검정력

- 과제당 100회에서 p = 0.5의 표준오차는 5점입니다. 과제별 Fisher에 17과제 Holm을 적용하면 대략 20점 안팎 이상의 차이만 남습니다(V5에서 남은 과제는 모두 차이 19점 이상).
- 합동 1,700회에서는 약 4.8점 차이를 80% 검정력으로 구분합니다(44% 근처, 양측 0.05, 장면 상관 없음 가정). 장면 상관이 있으면(V13) 이 값은 커집니다.
- composite 360회에서는 약 8.9점입니다(V10).

## 6. 재현에 필요한데 원문에 없는 것

- 정책 학습 반복(시드) 수와 반복 사이 변동.
- 표 2 과제별 성공 수(과제당 100회 가정을 확인할 자료), 평가 체크포인트 선택 규칙.
- 과제별 보상 표 w(τ, k)의 값(표 8은 과제 평균만), softmax에 넣은 w의 단위.
- instructor 절제(Top-1 SFT, DPO)의 수치.
- 그림 5의 점별 계산량과 성공률, 측면 수, 주석 계산을 x축에 넣은 방식.
- composite 18과제의 과제별 결과.
