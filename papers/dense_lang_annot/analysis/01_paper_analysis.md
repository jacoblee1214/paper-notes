# 01. 논문 분석 (DeMiAn, arXiv:2605.17077 v1)

식·표·그림 번호와 쪽은 arXiv v1(2026-05-16, 19쪽) 기준입니다. 판은 하나뿐입니다.

## 0. 서지, 판, 학회, 라이선스

- **제목:** How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning. 방법 이름은 DeMiAn(Dense Multi-aspect Annotation)입니다.
- **저자:** Bosung Kim, Ruiyi Wang (공동 1저자), David Acuna, Jaehun Jung, Alexander Trevithick, Brandon Cui, Yejin Choi, Prithviraj Ammanabrolu. 소속은 UC San Diego와 NVIDIA입니다. neurips.cc 포스터 페이지는 다섯째 저자를 "Alex Trevithick"으로 적습니다.
- **판:** v1 2026-05-16 하나. PDF 1쪽 아래 표기는 "Preprint"입니다.
- **학회:** NeurIPS 2026 본 트랙 포스터. neurips.cc 포스터 페이지(id 150612)의 제목과 저자 8명이 arXiv와 같고, OpenReview 포럼 grxX3mAW7g가 연결되어 있습니다. 프로젝트 페이지 머리에도 "NeurIPS 2026"이 있습니다. arXiv Comments 칸은 없습니다.
- **라이선스:** arXiv abs 페이지의 license 링크는 CC BY 4.0입니다. PDF 텍스트에 ©나 "All rights reserved" 같은 상충 표시는 없습니다. 그림 1–4는 로봇 영상·1인칭 프레임을 담고 있고 차트만인 그림은 그림 5뿐이라, 이 분석의 공개본에는 직접 그린 그래프만 씁니다.
- **코드와 자료:** 공식 저장소 https://github.com/pearls-lab/demian (커밋 5ab4f27, 저장소 라이선스 파일 없음), 주석 데이터 Hugging Face `PEARLS-Lab/DeMiAn_data`(cc-by-4.0), 프로젝트 페이지 https://pearls-lab.github.io/demian/ 입니다. 코드 대조는 `04_code_verification.md`에 있습니다.

## 1. 한 문단 요약

로봇 시연을 새로 모으지 않고, 이미 있는 시연 영상의 언어 주석만 풍부하게 바꿔 정책 학습 신호를 늘리자는 논문입니다. Qwen3-VL-30B-A3B로 영상 구간마다 네 가지 측면(physical_motion, scene_composition, arm_pose, reasoning)의 주석을 따로 만들고(표 1), 정책을 측면 하나씩으로 학습해 과제마다 어느 측면이 좋은지 봅니다(표 2). 측면마다 이기는 과제가 달라서, 과제별 최고 측면을 고르는 "오라클" 행이 어느 고정 측면보다 높다는 것을 근거로, 첫 장면과 과제 문장에서 알맞은 주석을 생성하는 작은 instructor(Qwen3.5-2B, SFT)를 학습해 정책과 비동기로 돌립니다. π0.5 기반 VLA와 Cosmos-Predict 2.5 기반 WAM 두 정책으로 RoboCasa365 원자 과제 17개와 MolmoSpaces 벤치마크 9개에서 평가하고, instructor가 RoboCasa 성공률을 기준선보다 5점 올려 오라클과 3점 안쪽이라고 보고합니다. composite 과제 18개, 계산량을 맞춘 확장 실험(EgoVerse 50K WAM 중간 학습, MolmoBot 1M VLA 후속 학습)도 있습니다.

## 2. 방법 (§3)

### 2.1 네 측면 (표 1)

| 측면 | 동기 | 주석 내용 |
|---|---|---|
| physical_motion | 시간 축 동작·접촉 | 손·엔드이펙터 동작(뻗기, 잡기, 들기, 놓기, 열기, 닫기)과 관련 물체 |
| scene_composition | 공간 | 작업 공간, 보이는 물체, 방해물, 과제 관련 공간 관계 |
| arm_pose | 몸체·접촉 상태 | 구간 경계에서 손·팔 자세, 뻗는 방향, 접촉 상태 |
| reasoning | 인과·하위 목표 | 구간의 목적(준비, 본 동작, 정리)과 이웃 구간과의 의존 |

### 2.2 주석 파이프라인

- 구간은 데이터셋 메타데이터에서 한 줄 라벨 하나에 묶인 연속 프레임 범위입니다. 본문 3절은 구간마다 "최대 F = 10개의 균등 간격 프레임"을 뽑아 측면마다 VLM을 한 번 부르고, 프롬프트가 "엄격한 JSON 스키마와 두 문장 상한"을 강제한다고 적습니다. 부록 A는 각 호출이 "구간 영상"에 조건화되고 "측면별 길이 상한"이 있다고 적고, A.2는 EgoVerse 프롬프트만 "두 문장 상한으로 좁혔다"고 적습니다(차이는 `03` K6, `04` D10–D11).
- RoboCasa365 원자 과제 시연은 단일 동작 클립으로 나눠 주석합니다(예: OpenDoubleDoor → 문 하나씩 두 클립). MolmoBot 클립은 짧아 그대로 씁니다. EgoVerse는 사람 1인칭 언어로 바꾼 프롬프트를 씁니다(부록 A.2).
- 주석 모델은 Qwen3-VL-30B-A3B-Instruct입니다. 규모는 RoboCasa 365 11K 클립, MolmoBot 1M 클립, EgoVerse 50K 클립으로 적습니다(그림 1, 3절).

### 2.3 instructor (§3, 부록 C.2)

- 보상 표 w(τ, k): 행동 정책에 네 측면의 GT 주석을 고정으로 넣어 17개 RoboCasa 과제의 개발 집합 성공률을 잰 표입니다. 표 8의 "Fixed-aspect GT injection" 행이 이 표의 과제 평균입니다.
- 학습 예마다 표적 측면을 w(τ, ·)의 softmax(T = 2, top-3 절단)에서 뽑고, 그 (과제, 측면)의 파이프라인 주석을 SFT 표적으로 씁니다. 모든 측면이 기준선보다 낮은 과제는 빈 표적(기권)을 줍니다. 학습 예 3.2K개, GB200 4장, 유효 배치 256, AdamW·cosine입니다.
- 절제: Top-1 SFT와 DPO 두 변형은 기본 SFT보다 낫지 않았다고 적습니다(수치 없음).
- 입력은 첫 관측의 RGB 세 장과 과제 문장이고, 출력은 과제 문장 뒤에 붙여 같은 프롬프트 칸에 넣습니다. 행동 정책은 instructor가 무엇을 내도 견디도록 다섯 조건(네 측면 + 과제 문장만)을 균등하게 섞어 학습합니다(4.2절).
- 비동기 배치: 정책은 과제 문장만으로 움직이기 시작하고, 주석이 준비되면 "다음 행동 청크 경계"에 끼워 넣습니다(3절, 4.2절, 그림 2).

### 2.4 정책 (§4, 부록 B.1)

- **DeMiAn VLA:** openpi π0.5(PaliGemma + flow-matching 행동 전문가). 주석 토큰에 보조 LM 교차 엔트로피(λ_LM = 0.1)를 더합니다. 양방향 주의라 인과적 우도가 아니고, 뒤쪽 주석 토큰을 주의로 직접 볼 수 있어 일부는 그대로 읽어 오는 것만으로 풀릴 수 있는 정칙화 항이라고 스스로 적습니다. RoboCasa 변형은 pi05_base에서 λ_LM = 0.1, MolmoBot 변형은 pi05_droid에서 λ_LM = 0, 둘 다 30K 스텝·전역 배치 256입니다. MolmoBot 절제(표 2·7)는 20% 부분집합(223K 궤적), 그림 5B는 전체 1M 클립입니다.
- **DeMiAn WAM:** Cosmos-Predict 2.5 DiT 백본에 GR00T-N1식 접두-접미 설계, π0.5식 결합 블록 주의를 쓴 4층 교차 주의 행동 헤드. Cosmos Reason 1이 현재 프레임과 과제 문장을 접두로 만듭니다. 행동은 rectified-flow, AdamW 5e-5, 3K 워밍업, 배치 256, 160K 스텝(영상만 80K, 전체 50K, 대상 과제 정렬 30K)입니다.

## 3. 실험 설정 (§4, 부록 B.2, 표 6)

| 항목 | RoboCasa Dev | RoboCasa Test | MolmoSpaces Dev | MolmoSpaces Test |
|---|---|---|---|---|
| 과제·벤치마크 | 원자 17 | 원자 17 | 6 | 9 |
| 단위당 에피소드 | 20 | 100 | 20 | 180 |
| 시드 | 123–127 | 42–46 | 고정 JSON | 고정 JSON |
| 총 시행 | 340 | 1,700 | 120 | 1,620 |
| 최대 스텝 | 400 | 400 | 607 | 607 |

- 행동 청크 8, 카메라 256×256. RoboCasa 성공은 시뮬레이터 과제 판정기, MolmoSpaces 성공은 0.5초 이상 조건 유지입니다.
- 부록 B.2는 표 2 RoboCasa가 "과제마다 5 시드 × 시드당 20 에피소드"의 평균이라고 적습니다. 표 6의 Test "단위당 100"과 맞습니다.
- 학습 시드 수(정책 학습 반복)는 적혀 있지 않습니다. 표 2의 각 행은 학습 1회로 보입니다.

## 4. 결과

### 4.1 표 2 (측면별 학습, 시험 집합)

| 행 | VLA RoboCasa | VLA MolmoSpaces | WAM RoboCasa | WAM MolmoSpaces |
|---|---|---|---|---|
| Baseline | .44 | .44 | .18 | .16 |
| Physical Motion | .46 | .46 | .18 | .18 |
| Scene Composition | .44 | .47 | .18 | .18 |
| Arm Pose | .38 | .44 | .15 | .16 |
| Reasoning | .37 | .48 | .15 | .18 |
| w/ instructor | .49 | .49 | .19 | .20 |
| Per-task Best (oracle) | .52 | .51 | .20 | .19 |

- 오라클 행은 "주석 행들의 열별 최댓값"이라고 4.1절에 적습니다. 다섯 고정 행(Baseline–Reasoning)의 최댓값과 21열 모두 맞습니다(`03` V3).
- 4.1절 과제별 예: SlideDishwasherRack .38 → .75, CoffeeSetupMug .29 → .60, CloseToasterOvenDoor .60 → .74(모두 Physical Motion). MolmoSpaces Pick +13점(Scene Composition), NextTo +8점(Reasoning). 모두 표와 맞습니다(`03` V4).

### 4.2 표 3 (비동기 대 동기)

동기 49.5%, 비동기 49.0%. 비동기의 주입 스텝 평균/중앙값 21.9/23, 생성 시간 1.87/1.86초. 동기 행의 시간 칸은 0입니다.

### 4.3 표 5 (composite 18과제, 과제당 20회)

| 지표 | 기준선-fix | DeMiAn-fix | 기준선-dynamic(GT) | DeMiAn-dynamic(GT) | DeMiAn-dynamic(instructor) |
|---|---|---|---|---|---|
| phase-1 | 50% | 52% | 57% | 65% | 61% |
| phase-2 | 28% | 32% | 26% | 31% | 30% |
| 전체 과제 | 13% | 15% | 19% | 22% | 18% |

### 4.4 표 7 (MolmoSpaces 벤치마크별)과 표 8 (RoboCasa Dev, instructor)

- 표 7은 표 2 MolmoSpaces 열의 원 자료입니다. 표 2의 Pick·P+P는 Std·Hard 평균, NextTo는 ID, Color는 그대로입니다.
- 표 8: 기준선 44.3, GT 측면 고정 주입 46.1·48.4·47.4·50.1, 무작위 측면 46.6, SFT instructor 50.4, 오라클 52.4%. 4.2절의 "무작위 대비 +3.8점"은 이 표(개발 집합)에서 나옵니다.

### 4.5 그림 5와 계산량 (§4.4, 부록 A.3)

- 그림 5A: EgoVerse 50K로 중간 학습한 WAM의 RoboCasa 성공률 대 계산량. 그림 5B: MolmoBot 1M으로 후속 학습한 VLA의 MolmoSpaces 네 벤치마크 합계 성공 대 계산량. 둘 다 x축에 주석 생성 계산을 넣었다고 적습니다.
- 본문: NextTo·Color에서 기준선과 같은 성능에 "약 62% 적은 계산, 약 1.3e20 FLOPs 절감". 부록 A.3: 호출당 입력 8.2K·출력 150토큰, 활성 파라미터 3e9로 F_call ≈ 5.0e13, 1M 클립 측면 1개 F_cap ≈ 5.0e19, 비용 약 $1.1K(네 측면이면 약 4배).

## 5. 주장과 근거 사이의 틈

1. **오라클의 정의.** 오라클은 같은 시험 결과에서 과제마다 최댓값을 골라 같은 결과로 잽니다. 시행 수 잡음만으로도 위로 치우치므로 "오라클과 3점 안쪽", "오라클은 비자명하다"의 크기를 그대로 읽기 어렵습니다(`03` V3, T1–T3).
2. **"어느 측면도 지배하지 않는다".** 참 성공률이 행마다 같아도 과제 17개에서 한 행이 모든 과제를 이기는 일은 거의 없습니다. 이 서술이 측면과 과제의 상호작용을 보이려면 학습 반복을 포함한 변동과 견줘야 합니다(`03` V7, T4).
3. **instructor 행과 고정 행은 정책이 다릅니다.** instructor 행은 다섯 조건을 섞어 학습한 정책이고, 고정 행은 측면마다 따로 학습한 정책입니다. instructor 행이 오라클보다 높은 과제가 VLA 5개, WAM 8개 있습니다(`03` V3).
4. **instructor 표적 규칙.** 성공률(0–1)에 T = 2 softmax를 쓰면 상위 셋 가중이 거의 균등해, "reward-weighted target sampling"이 실제로 측면을 가리는 정도가 작습니다. 저장소는 다른 규칙을 씁니다(`03` V15, `04` D1–D3).
5. **비교 집합.** "무작위 대비 +3.8점"은 개발 집합(표 8)의 값이고, instructor의 표적을 만든 보상 표도 같은 개발 집합에서 잽니다(부록 C.2). 표 8 값은 표 6의 Dev 340회가 아니라 1,700회 격자에 맞습니다(`03` V8, K4).
6. **계산 효율.** 62%·1.3e20에서 역산한 DeMiAn 합계(0.80e20)에 부록 A.3의 측면 1개 주석 계산(5.0e19)이 63%를 차지합니다. 그림 5B 학습에 측면 몇 개가 쓰였는지와 주석 계산을 x축에 어떻게 넣었는지는 본문에 없습니다(`03` V11).
7. **composite.** 표 5 전체 과제 성공률에서 같은 프롬프트 방식 안의 비교(DeMiAn 대 기준선)는 360회 가정에서 모두 p ≥ 0.35입니다. 차이가 뚜렷한 것은 프롬프트 방식과 정책을 함께 바꾼 비교(fix 기준선 13% 대 dynamic GT DeMiAn 22%)입니다(`03` V10).

## 6. 한계 (논문이 적은 것과 더할 것)

- 논문이 적은 한계: 주석 VLM 하나의 편향, 과제별 측면 자동 선택이 다 풀리지 않음, 시뮬레이션만, 네 측면 구성이 휴리스틱.
- 더할 것: 정책 학습 반복이 없어 측면 효과와 학습 변동이 섞입니다. 평가 장면이 과제당 24개로 겹칩니다(`03` V13). 주석 품질(영상과 맞는지)은 재지 않았고, 공개 주석의 글자 통계로는 프롬프트 지시(arm_pose에 동작을 쓰지 말 것)와 다른 출력이 많습니다(`03` S3). instructor 절제(Top-1, DPO)의 수치가 없습니다.
