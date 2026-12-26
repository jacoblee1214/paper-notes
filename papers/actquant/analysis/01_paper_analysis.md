# 01 논문 분석 (ActQuant, arXiv:2605.24011)

## 0. 서지

- **제목:** ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models (v4). v1–v3 제목은 "ActQuant: Sub-4-bit Action-Guided Quantization for Vision-Language-Action Models"입니다.
- **저자(14명):** Arash Akbari, Arman Akbari, Masih Eskandar, Qitao Tan, Yixiao Chen, Jingwu Luo, Bertha Pangaribuan, Liyun Zhang, Gaowen Liu, Xue Lin, Jennifer Dy, Geng Yuan, Stratis Ioannidis, Yanzhi Wang. 소속은 Northeastern University, University of Georgia, Cisco Systems, EmbodyX입니다. v4 순서는 neurips.cc 목록과 같고, v1–v3 PDF와 arXiv abs 메타데이터는 9–12번째가 Jennifer Dy, Geng Yuan, Xue Lin, Gaowen Liu 순서입니다.
- **판 이력:** v1 2026-05-19(17쪽), v2 2026-06-04, v3 2026-08-03, v4 2026-11-05(31쪽). 분석 기준은 v4입니다.
  - v2는 감사의 글, v3는 소속만 바뀌었습니다.
  - v4는 제목, 저자 순서, 초록, 표 3의 시행 수(과제당 10회 → 20회, `03` K2), 양팔 UR3 실험(표 4), 부록(보정 견고성, 하이퍼파라미터, 층별 할당, 대체 할당기, RoboTwin 2.0, QVLA 재현, 오차 누적 등)이 바뀌거나 더해졌습니다.
  - 표 1, 2, 5의 값은 v1–v4가 같습니다.
- **학회:** NeurIPS 2026 포스터, 본 트랙(neurips.cc 공식 목록 id 155159, OpenReview 7qAjVpGyah). v4 PDF 첫 쪽 바닥글에 "40th Conference on Neural Information Processing Systems (NeurIPS 2026)"이 있습니다.
- **라이선스:** CC BY-SA 4.0(arXiv abs 페이지 license 링크, 2026-12-26 확인). plain CC BY 4.0이 아니므로 공개본에는 논문 그림을 넣지 않습니다.
- **코드:** https://github.com/arashakb/ActQuant (MIT, llama.cpp 포크), 프로젝트 https://actquant.github.io/ , 3 bpw π0.5 GGUF 체크포인트 하나가 Hugging Face에 있습니다.

## 1. 문제

VLA 정책(OpenVLA-OFT 7B, π0.5 약 3B)을 로봇에 올리려면 가중치 메모리를 줄여야 합니다. LLM용 사후 양자화(AWQ, GPTQ)는 4비트 아래에서 VLA의 폐루프 성공률을 크게 잃습니다. 논문은 그 원인으로 둘을 듭니다. 첫째, LLM 방법은 언어 모델 손실로 가중치 중요도를 재고 행동 헤드 쪽 손실을 보지 않습니다. 둘째, 한 걸음의 작은 행동 오차가 폐루프에서 누적됩니다. 채널 단위 혼합 정밀도(QVLA)는 메모리 접근이 불규칙해 표준 저비트 커널과 맞지 않고, 층 단위 할당은 너무 거칩니다. 논문은 그 사이인 **행렬(텐서) 단위** 할당을 제안합니다.

## 2. 방법

양자화 대상은 비전 인코더 E_v와 언어 백본 G의 선형층입니다. 프로젝터 P와 행동 헤드 H는 높은 정밀도로 둡니다(§3). 논문이 보고하는 bpw는 모두 이 백본 예산이고, 전체 정책의 평균 bpw는 더 높습니다(초록, 표 1의 "VLA BPW" 열).

**블록 양자화 형식(§3, 식 1).** 원소 B개가 한 블록이고 블록마다 척도 s_b와 영점 z_b를 둡니다. 블록 S개가 상위 블록을 이루고 상위 척도가 블록 척도를 다시 압축합니다. 구현은 llama.cpp의 GGUF 형식(Q2_K–Q6_K, IQ2_XS 등)을 그대로 씁니다.

**1단계: 텐서 간 비트 할당(§4.1).**
- 행렬 W_j^(ℓ)의 점수는 식 (5) S = −λ_red·HSIC(X, Z) + λ_act·HSIC(Z, Y)입니다. X는 백본 입력 은닉 상태, Z는 그 행렬의 출력, Y는 정답 행동이고 HSIC는 식 (2)의 경험 추정량입니다. 커널은 "RBF throughout"(§3)이고, λ_red = λ_act = 1입니다(부록 G).
- 형식 t의 원소당 제곱 오차를 η(t) = 2^(−2b(t))로 두고, 층 오차 E_ℓ = Σ_j S·η(t_j)의 제곱합을 평균 bpw 예산 아래에서 최소화합니다(식 6). 제곱합은 한 층에 오차가 몰리는 할당을 막으려는 선택입니다.
- 풀이는 모든 행렬을 가장 싼 형식에서 시작해 (E_ℓ² 감소)/추가 비트가 가장 큰 업그레이드를 예산이 찰 때까지 반복하는 탐욕법입니다.

**2단계: 텐서 안 척도 최적화(§4.2).**
- 행동 손실의 2차 근사(식 3)에서 헤시안을 경험적 Fisher 대각(식 4)으로 바꿉니다.
- **Action-Mixed Fisher(AMF, 식 7–9):** OFT처럼 언어 모델 헤드로 행동 토큰도 내는 모형은 L^AMF = α·L^act + (1 − α)·L^cls로 섞고, π0.5는 α = 1(Action-Only Fisher)입니다. 기본 α는 OFT 0.5입니다(부록 G).
- 원소 가중치는 ω_b,i = F_ii^AMF·√(σ_b² + w_i²)이고(식 10), 블록마다 Σ ω(w − s·q)²를 최소화하는 척도를 코드 선택과 가중 최소제곱으로 번갈아 구합니다(식 11).

**배포: OmniModel.cpp(§4.3, 부록 D).** 에이전트형 파이프라인이 PyTorch VLA를 GGML 계산 그래프의 C/C++ 프로그램으로 다시 쓰고, 양자화된 행렬곱은 llama.cpp의 기존 저비트 커널로 갑니다.

## 3. 평가 설정

- **LIBERO(§5.1):** Spatial, Object, Goal, Long 네 스위트. 표 1은 설정당 2,000회(4 스위트 × 10 과제 × 50회, 부록 I·L)입니다.
- **보정 자료(부록 E):** LIBERO 미세조정 분할에서 60개 에피소드(Spatial·Object·Goal 과제당 1개, Long 과제당 3개, 시드 42로 무작위 추출). 모든 방법이 같은 60개를 씁니다.
- **기준선:** AWQ, GPTQ(균등 정수 정밀도), QVLA(채널 단위 혼합). 백본 bpw {4.0, 3.5, 3.0, 2.5}, π0.5는 2.0 추가. 비전 인코더와 언어 백본을 같은 목표 bpw로 둔다고 씁니다(§5.1).
- **실로봇:** UR3 한 팔 과제 4개(표 3, v4 과제당 20회), 양팔 UR3 과제 3개(표 4, 과제당 20회). 실로봇 추론은 RTX A6000 워크스테이션에서 합니다(부록 K, N).
- **지연(표 2):** OpenVLA 토큰당 지연, PyTorch 대 OmniModel.cpp F16·Q8_0·Q4_K_M 빌드, A6000·M4 Pro·AGX Thor.
- **부록 실험:** 보정 시드·크기(표 6, 7), α·λ 민감도(표 8, 9), 대체 할당기(표 10, 11), RoboTwin 2.0(표 12), 메모리·VRAM(표 13), QVLA 보정 예산(표 14), 오차 누적(표 15).

## 4. 결과 (논문 서술)

| 항목 | 논문 값 | 위치 |
|---|---|---|
| OFT 3.0 / 2.5 bpw | 95.0% / 90.1% (fp16 96.9%) | 표 1, 초록 |
| π0.5 3.0 / 2.5 / 2.0 bpw | 94.8% / 85.7% / 48.0% (fp16 97.0%, 2.0 bpw 기준선 모두 0.0%) | 표 1 |
| OFT 2.5 bpw 메모리 | 14.3 → 2.7 GB, 5.3배 | 초록, §5.2 |
| UR3 한 팔 | π0.5 3.0 bpw 75.0% 대 fp16 77.5%, 6.7 → 2.7 GB(2.5배) | 표 3 |
| 양팔 UR3 | ActQuant 3.0 53.3%, 2.5 50.0%, AWQ 3.0 41.7%, fp16 58.3% | 표 4 |
| 지연 | Q4_K_M 빌드가 PyTorch 대비 최대 1.5배(A6000 233 → 153 ms) | 표 2 |
| 절제(OFT 약 2.6 bpw) | RTN 4.5% → 크기 가중 57.7% → Action-Only 88.4% → AMF 89.9% → +HSIC 92.1% | 표 5 |

## 5. 주장과 증거 사이

자세한 계산은 `03`, 코드 대조는 `04`에 있습니다.

- **"retains 95.0%"**는 절대 성공률입니다. fp16과의 차이 −2.05%p는 2,000회로 검출됩니다(`03` V1).
- **"유일하게 3 bpw 이하에서 동작"(v1 초록, arXiv 메타데이터, 프로젝트 페이지)**은 표 1의 3.0 bpw AWQ·GPTQ·QVLA(π0.5) 값과 맞지 않습니다. v4 본문은 "AWQ and GPTQ remain functional at 3.0 bpw"라고 씁니다(`03` V3).
- **"backbone 14.3 → 2.7 GB"**는 부록 K에서 헤드 약 0.4 GB를 포함한 전체 가중치로 설명됩니다(`03` V5).
- **"UR3에서 fp16 성공률과 같다"**는 75.0% 대 77.5%이고, 차이 구간이 −15.6 ~ +10.7%p로 넓습니다(`03` V7).
- **"양팔에서 AWQ가 잃는 기술을 지킨다"**는 과제별 차이가 모두 p > 0.5, 합계 p = 0.27입니다(`03` V8).
- **"두 구성 요소가 독립적으로 더해진다"(표 5)**는 AMF 단계 +1.45%p(p = 0.16)와, 0.1 bpw 예산 차이가 섞인 HSIC 단계(+2.25%p)로 뒷받침됩니다(`03` V4).
- **"1.5× lower per-token latency"(기여 목록)**는 Q4_K_M 빌드의 값이고, 4비트 미만 ActQuant 모형의 지연은 표에 없습니다(`03` V9).

## 6. 한계 (논문 부록 N과 우리 관찰)

- 논문이 적은 한계: 가중치만 양자화하고 활성은 반정밀도로 둡니다. 실로봇 추론은 메모리가 제한된 온보드 컴퓨터가 아니라 워크스테이션 GPU에서 했습니다. OmniModel.cpp는 GGML 연산 범위를 물려받습니다.
- 우리 관찰:
  - LIBERO 결과에 시드 반복이나 분산이 없습니다. 부록 F·G의 재실행 폭(표 6 범위 3.2%p, 표 8 α 0.5 재실행과 표 1의 차이 0.4–0.8%p)이 일부 비교 차이와 비슷한 크기입니다(`03` V10).
  - 할당은 LLM 블록 텐서에만 걸리고, 비전 타워 처리 서술은 세 곳이 다릅니다(`03` V6).
  - 보정과 평가가 같은 LIBERO 분포에서 나옵니다. 분포가 바뀔 때의 효과는 논문도 열린 문제로 둡니다(부록 M).
