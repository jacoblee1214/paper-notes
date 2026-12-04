# 02. 선행연구와 자료: NDPP-Grasp (arXiv:2606.02432)

## 1. 계보

NDPP-Grasp는 세 줄기가 만나는 자리에 있습니다. 논문이 직접 인용한 것은 [번호]로 적었고, 인용이 없는 계열은 "논문 인용 없음"으로 구분했습니다(분석자가 아는 범위이며 이 저장소에서 원문을 확인한 것은 아닙니다).

### 1.1 과제 지향 손재주 파지 생성

| 계열 | 대표 | NDPP-Grasp와의 관계 |
|---|---|---|
| 데이터셋 | DexGraspNet [5] (ICRA 2023), DexGYSNet [3] (50,000 파지, 1,800 물체), DexTOG-80K [4] (80,000 파지, 5과제) | 평가 데이터. 백본 학습은 각 원 논문의 절차를 그대로 씀(부록 D, F) |
| 확산 + 후처리 | DexGYS [3] (IDGC 확산 + 품질 파지 성분 QGC), DexTOG [4] (확산 + 시험 시 충돌 처리), Text2Grasp [12] (텍스트 확산 + 접촉 최적화) | **대체 대상.** 후처리 단계를 디노이징 중 안내로 바꿈 |
| 확산 단일 단계 | SceneDiffuser [30], DexDiffuser [28], DGTR [50] | 기준선(과제 무관 방법을 언어 조건으로 개조), 표 10의 과제 무관 실험 |
| 열린 어휘 | AffordDexGrasp [2] (flow matching, ICCV 2025), ZeroDexGrasp [13] | 기준선, 부록 A의 flow matching 확장 |
| 대리 손실 학습 | 손-물체 관통 SDF 손실 [3, 2], 미분 가능 파지 wrench [15] | 논문이 비판하는 "대리 손실과 원래 기준의 간격" |

### 1.2 확산 모델의 제약·보상 안내

- **미분 가능 목적 안내 [11, 22, 42, 43, 46]:** DPS(Chung 외), LGD(Song 외), DexGrasp Anything(Zhong 외). 종단 예측 x̂₀을 f_c에 넣고 gradient를 역전파합니다. NDPP-Grasp의 변형 B가 이 계열입니다.
- **계획 문제에서 모델 기반·모델 무관 결합 [18, 19]:** Joint model-based model-free diffusion(Jung 외, CoRL 2025), projected diffusion models(Liang 외, ICML 2025). 후처리 투영과 달리 생성 중에 제약을 적용한다는 동기를 빌려 옵니다.
- **Tweedie 종단 예측 [43, 46, 47]:** Efron 2011. lookahead의 종단 예측에 씀.

### 1.3 확률 최적 제어와 경로적분 (식 5–6의 출처)

- **[23, 25, 26, 27, 37]:** 확률 최적 제어 교과서와 Adjoint Matching(Domingo-Enrich 외, ICLR 2025). 부록 E는 Hopf-Cole 변환과 Feynman-Kac 공식(Øksendal [58])으로 선형 PDE를 얻는 경로적분 제어(path integral control)의 표준 유도입니다. 비용이 ½|u|² + 종단 f_c이고 잡음이 제어와 같은 채널로 들어가는 구조가 이 유도의 전제입니다.
- **논문 인용 없음:** 같은 가중 평균 형태의 최적 제어는 모델 예측 경로적분(MPPI, Williams 외 2017)과 경로적분 샘플러(Zhang & Chen, ICLR 2022)에 알려져 있고, 확산 모델에서 미분 없이 보상을 쓰는 방법으로 소프트 가치 기반 디코딩(SVDD, Li 외 2024), 트위스트 SMC 계열(TDS, Wu 외 2023)이 있습니다. 변형 G("후보 M개 중 최선 선택")는 이 계열의 가장 단순한 판입니다. 이 계열을 비교 대상에 넣지 않았다는 점은 `04` C4에서 다룹니다. (제목과 연도는 분석자 기억이며 확인하지 않았습니다.)
- **참조 구현 없음:** NDPP-Grasp의 독창성 주장("첫 번째 denoising-time 비미분 안내")은 "과제 지향 손재주 파지 생성에서"라는 범위 안의 주장입니다(§1 기여 1).

### 1.4 구성 요소별 출처

| 구성 요소 | 출처 | 논문의 기여 |
|---|---|---|
| 에너지 기반 가능도 p(c|y₀) ∝ exp(−f_c) | [42, 43] | 그대로 사용 |
| 제어 아핀 계와 비용 식 5 | 경로적분 제어 [23, 25–27] | 확산 역방향 SDE에 적용 |
| 식 6의 유도(Stein 보조정리 사용) | 같은 계열의 표준 유도 | 확산 구조(마르코프, 가우시안)에 맞춘 서술 |
| 정리 1(정확한 사후 분포) | Lemma 1은 [23]의 결과 | 식 32–33의 상수 선택(`03` §3.1에서 검토) |
| H스텝 Tweedie lookahead | [43, 46, 47] | 식 41–44로 정식화 |
| amortized 재사용과 ρ | 중요도 샘플링 | 이 논문의 새 항목(식 7, 52) |
| 파지 표현, 확산 학습 | DexGYS [3], DexTOG [4], Text2Grasp [12] | 학습을 바꾸지 않음 |
| 평가: Isaac Gym 성공, Q1, Pen, FID, CD, Con, δ | DexGYS [3], DexTOG [4] | 그대로 따름 |

## 2. GitHub와 자료 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| NDPP-Grasp 공식 코드 | 확인하지 못함 | - | - | arXiv abs 페이지, neurips.cc 목록, 저자 이름 GitHub 검색에서 찾지 못했습니다. 체크리스트 5번은 "No"(코드 공개하지 않음)입니다. 이 폴더에 `repo/`가 없는 이유입니다 |
| NDPP-Grasp 프로젝트 페이지 | 확인하지 못함 | - | - | arXiv, neurips.cc에 링크가 없음 |
| [iSEE-Laboratory/Grasp-as-You-Say](https://github.com/iSEE-Laboratory/Grasp-as-You-Say) | DexGYS 공식 구현 (NDPP-Grasp의 백본 중 하나, 학습 절차) | MIT | 66 / 2026-03-30 | 커밋 `a0b369cfcf388ce9b0971572ffadfb58715b4bbb`. README에 IDGC와 QGC 학습 순서가 있음. 받지 않음 |
| [robotflow-initiative/dextog](https://github.com/robotflow-initiative/dextog) | DexTOG 공식 구현 | 라이선스 파일 없음 | 8 / 2025-04-08 | 커밋 `7de87c607ee9569e04f09abddd2c67d7eafeeae7`. 받지 않음 |
| [iSEE-Laboratory/DGTR](https://github.com/iSEE-Laboratory/DGTR) | DGTR 공식 구현 (기준선) | MIT | 67 / 2025-10-13 | 커밋 `226bf457483330aa8d6be464e69c25305428caa0`. 받지 않음 |
| AffordDexGrasp, Text2Grasp | 공식 저장소를 확인하지 못함 | - | - | 검색에는 제3자 저장소만 나옴(참조하지 않음) |
| DexGYSNet 데이터 | Hugging Face wyl2077/DexGYS | MIT (카드 표기) | - | `train.json`, `test.json`. 받지 않음 |
| DexTOG-80K | Hugging Face robotflow/DexTOG | 미확인 | - | 받지 않음 |
| DexGYS 원 논문 | arXiv:2405.19291 (NeurIPS 2024) | - | - | 표 1 대조용으로 PDF만 받음 |
| DexTOG 원 논문 | arXiv:2504.04573 (RA-L) | - | - | 표 II, III 대조용으로 PDF만 받음 |

**정리:** 백본(DexGYS)의 공식 구현과 데이터는 공개되어 있지만, NDPP-Grasp 자체의 코드(M, H 루프, f_c 평가기, 보정 가중치, Isaac Gym 평가 연결)는 확인하지 못했습니다. 그래서 코드 대조 대신 주장 대조(`04_claim_verification.md`)를 씁니다.

