---
title: "VLA 4비트 미만 양자화 ActQuant 읽기: 95.0%의 뜻, 메모리 배율의 분모, 작은 정책에서 본 HSIC 점수"
date: 2026-12-26
venue: "NeurIPS 2026"
venue_note: "포스터 (neurips.cc 공식 목록, id 155159, 본 트랙)"
tags: [robotics, vla, quantization, mixed-precision, llama-cpp, edge-deployment, paper-review]
paper: https://arxiv.org/abs/2605.24011
code: https://github.com/arashakb/ActQuant
project: https://actquant.github.io/
summary: "NeurIPS 2026 포스터 ActQuant를 v1–v4 대조, 표 재계산·검정, 공식 코드 정적 대조, CPU toy로 읽었습니다. 3.0 bpw의 95.0%는 절대 성공률이고 fp16과의 차이 −2.05%p(95% −3.29 ~ −0.83)는 설정당 2,000회로 검출됩니다. v1 초록의 '3 bpw 이하에서 동작하는 유일한 방법'은 표 1의 3.0 bpw AWQ 91.5%·GPTQ 89.0%와 맞지 않고, v4 PDF 초록에서는 빠졌습니다. 메모리 5.3배는 헤드를 포함한 전체 가중치 기준이고 백본만이면 6.0배입니다. 실로봇 비교는 시행 수로 구분되지 않습니다. 공개 코드의 기본 경로는 행동 커널, 점수 키, Fisher 계산 단위에서 논문 식과 다릅니다. 작은 MLP 정책 toy에서는 논문 식의 HSIC 점수가 실제 손상 순위와 맞지 않았습니다."
---

> **논문:** Arash Akbari, Arman Akbari, Masih Eskandar, Qitao Tan, Yixiao Chen, Jingwu Luo, Bertha Pangaribuan, Liyun Zhang, Gaowen Liu, Xue Lin, Jennifer Dy, Geng Yuan, Stratis Ioannidis, Yanzhi Wang. *ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models.* NeurIPS 2026 포스터, arXiv:2605.24011 (v4, 2026-11-05; v1 2026-05-19).
> 공식 코드(MIT, arashakb/ActQuant, 커밋 b647911)는 정적으로만 읽었고 실행하지 않았습니다. 가중치는 받지 않았습니다. 논문은 CC BY-SA 4.0이고, 이 글의 그래프는 모두 논문 수치와 우리 계산으로 다시 그린 것입니다.

## 논문이 하는 것

OpenVLA-OFT(7B)와 π0.5(약 3B)를 로봇에 올리려면 가중치를 4비트 아래로 줄여야 하는데, AWQ·GPTQ 같은 LLM용 사후 양자화는 그 영역에서 폐루프 성공률을 크게 잃습니다. ActQuant는 비전 인코더와 언어 백본의 선형층만 양자화하고(프로젝터와 행동 헤드는 fp16), 두 단계로 비트를 나눕니다.

1단계는 행렬마다 형식 하나를 고릅니다. 점수는 S = −HSIC(X, Z) + HSIC(Z, Y)입니다. 여기서 X는 백본 입력, Z는 그 행렬의 출력, Y는 정답 행동입니다. 층별 예측 오차 Σ S·2^(−2b)의 제곱합을 평균 bpw 예산 아래에서 줄이는 탐욕 할당을 씁니다. 2단계는 형식을 고정한 채 블록마다 척도를 다시 고릅니다. 가중치는 행동 손실(OFT는 언어 모델 헤드 손실과 섞은 Action-Mixed Fisher)의 Fisher 대각에 √(σ² + w²)를 곱한 값입니다. 형식은 llama.cpp의 GGUF 블록 형식을 그대로 쓰고, 변환한 모형은 C/C++ 런타임(OmniModel.cpp)에서 돕니다.

LIBERO에서 3.0 bpw로 OFT 95.0%, π0.5 94.8%, OFT 2.5 bpw 90.1%(QVLA 0.0%), π0.5 2.0 bpw 48.0%(기준선 모두 0.0%)를 보고합니다.

## 95.0%는 절대 성공률입니다

![표 1 평균 성공률과 bpw](images/own_libero_bpw_curve.png)

초록의 "retains 95.0%"는 표 1의 절대 성공률입니다. fp16(96.9%) 대비 비율로는 98.0%입니다. 프로젝트 페이지는 같은 값을 "95.0% of OpenVLA-OFT performance"로 씁니다.

표 1이 설정당 2,000회(스위트당 500회, 부록 I·L)라고 보면, 4.0·3.5 bpw는 fp16과 구분되지 않습니다. 3.0 bpw부터는 차이가 검출됩니다. OFT는 1899/2000 대 1940/2000으로 −2.05%p(Newcombe 95% −3.29 ~ −0.83, Holm p = 0.011), π0.5는 −2.2%p(Holm p = 0.006)입니다.

![OFT 3.0 bpw 스위트별 차이](images/own_oft3_suite_diff.png)

OFT 3.0 bpw의 차이는 대부분 Spatial(464/500 대 488/500, −4.8%p)에서 나오고 Long은 +0.4%p입니다.

같은 bpw의 기준선 대비 이득은 분명합니다. OFT 3.0 bpw에서 AWQ보다 +3.45%p(Holm p = 0.0002), OFT 2.5 bpw에서 QVLA보다 +90%p, π0.5 2.0 bpw에서 AWQ보다 +47.8%p입니다. π0.5 3.0 bpw의 AWQ 대비 +1.8%p는 Holm 보정 뒤 p = 0.14입니다.

## "3 bpw 이하에서 유일"

v1–v3 초록은 "ActQuant is the only method that operates at or below 3 bits-per-weight"라고 썼습니다. 같은 표 1의 3.0 bpw 기준선은 OFT AWQ 91.5%, GPTQ 89.0%, π0.5 AWQ 93.0%, GPTQ 91.3%, QVLA 92.5%입니다. v4 본문도 "AWQ and GPTQ remain functional at 3.0 bpw"라고 씁니다. v4 PDF 초록은 이 문장을 빼고 OFT 2.5 bpw와 π0.5 2.0 bpw를 들었습니다. arXiv abs 페이지의 초록 메타데이터와 프로젝트 페이지에는 2026-12-26 기준 v1 문장이 남아 있습니다.

## 메모리 배율의 분모

![압축 배율의 여러 읽기](images/own_memory_ratio.png)

초록은 "compressing the backbone from 14.3 GB to 2.7 GB (5.3×)"라고 씁니다. 부록 K는 표 1·5의 메모리가 fp16 프로젝터와 행동 헤드(약 0.4 GB)를 포함한 전체 가중치라고 설명합니다. 백본만 보면 (14.3 − 0.4)/(2.7 − 0.4) = 6.0배입니다. 14.3을 GiB로 읽으면 15.35 GB로, BitVLA 논문 표의 OFT 15.4 GB(7.7B)와 맞습니다. GB로 읽으면 파라미터가 7.15B가 됩니다.

π0.5 3.0 bpw는 실로봇 표 3에서 2.7 GB(2.5배), 표 1의 같은 설정에서 2.4 GB(2.8배)입니다. Hugging Face에 올라온 3 bpw `pi05.gguf`는 2,358,105,568 byte(2.36 GB)로 표 1 값에 가깝습니다. 두 표의 차이는 원문에서 설명을 찾지 못했습니다.

bpw 값에는 블록 척도 비용이 이미 들어 있습니다. 저장소의 형식 메뉴(IQ2_XS 2.3125, Q2_K 2.625, Q3_K 3.4375, Q4_K 4.5)는 llama.cpp 블록 구조체의 바이트 수와 같습니다. "3.0 bpw"는 부호 3비트가 아니라 척도까지 합친 평균입니다. 할당 예산은 LLM 블록 텐서(OFT 224개)에만 걸립니다. 비전 타워는 저장소 README가 Q4_K_M 고정, 본문 §5.1이 같은 목표 bpw, 부록 I가 Q3_K로 서로 다르게 적습니다.

## 구분되지 않는 비교

![비교 차이와 구간](images/own_compare_ci.png)

- **UR3 한 팔(표 3).** v4는 과제당 20회에 fp16 62/80, ActQuant 3.0 bpw 60/80입니다(차이 −15.6 ~ +10.7%p). v1은 과제당 10회에 31/40 대 30/40이었습니다. v4의 성공 수와 시행 수는 여덟 칸 모두 v1의 정확히 두 배이고, 시행 수를 바꾼 이유는 원문에 없습니다. 저자 확인이 필요합니다.
- **양팔 UR3(표 4).** ActQuant 3.0 대 AWQ 3.0은 32/60 대 25/60(p = 0.27)이고, 과제별로는 모두 p > 0.5입니다. "AWQ가 잃는 장기 양팔 기술을 지킨다"는 방향은 표와 맞지만, 20회씩으로는 두 방법을 구분하지 못합니다.
- **절제(표 5, 스위트당 500회 가정).** Action-Only Fisher에서 Action-Mixed Fisher로 가는 단계는 +1.45%p(p = 0.16)입니다. HSIC 할당을 더한 마지막 행만 2.7 bpw(나머지 2.6)라서, 그 +2.25%p에는 예산 차이가 섞여 있습니다.
- **부록 표 11(800회).** HSIC 할당 대 llama.cpp 휴리스틱은 합산 p = 0.13이고, 본문이 강조한 Long 74.5% 대 68.0%는 p = 0.18입니다.

그 밖에 표 1의 평균 칸 셋(OFT fp16 96.9, OFT GPTQ 3.0 89.0, π0.5 2.0 bpw 48.0)은 네 스위트 평균(96.975, 89.1, 47.8)과 다릅니다. 표 6 첫 행은 "800 rollouts per seed"라는 설명과 달리 표 1 값(500회 격자)입니다. 표 14의 ActQuant 3.5 bpw Long은 "표 1에서 옮김"이라는 캡션과 달리 95.8(표 1은 95.6)입니다. 표 2의 지연 1.5배는 F16·Q8_0·Q4_K_M 빌드끼리의 비교이고, 4비트 미만 ActQuant 모형의 지연은 없습니다.

## 공개 코드와 논문 식

저장소는 llama.cpp 포크이고 점수 계산, 할당, Fisher 계산, C++ 런타임이 들어 있습니다.

- **점수 키.** 할당기의 기본 키와 식 (5)는 행렬 출력 점수 F_out입니다. README 예시 명령은 `--score-key sens`(F_out − F_in, 음수는 0)를 씁니다. 표가 어느 키로 만들어졌는지는 원문과 저장소에 없습니다.
- **커널.** 논문은 "We use the RBF kernel throughout"이라고 씁니다. 코드와 구동 스크립트는 행동 Y에 선형 커널을 쓰고, 은닉 상태만 RBF입니다. 은닉 상태는 토큰 평균으로 풀링합니다.
- **Fisher.** 식 (9)는 표본별 기울기 제곱의 평균입니다. 코드는 배치 8개 평균 손실의 기울기를 제곱해 쌓습니다. α의 코드 기본값은 0.6이고, OFT 구동 스크립트는 논문과 같은 0.5를 넘깁니다.
- **식 (10).** ω = F·√(σ² + w²)는 llama.cpp가 중요도 행렬 값에 √(σ² + x²)를 곱하는 기존 식과 같은 꼴입니다. 저장소는 원소별 Fisher를 넘기려고 `src/llama-quant.cpp`를 고쳤고, README는 상류 `src/`가 "unchanged"라고 씁니다.
- **보정 자료.** 에피소드 선택은 논문처럼 과제별 층화 무작위(시드 42)입니다. OFT 구동 스크립트의 파일 이름은 HSIC에 `_20` 네 묶음, AMF에 `_20` 세 묶음과 `long_50`으로 논문의 10/10/10/30과 다릅니다.

## 작은 정책에서 본 두 단계

![toy 할당과 척도 절제](images/own_toy_alloc.png)

방법이 작은 정책에서도 같은 방향으로 작동하는지 보려고 numpy toy를 만들었습니다. 과제는 2차원 점 질량을 장애물을 돌아 목표로 보내는 60걸음 폐루프 제어입니다. 정책은 행렬 8개짜리 tanh MLP(행동 헤드는 fp16)이고, 형식은 n비트 부호에 블록 척도를 더한 Kn(n + 0.5 bpw)입니다. 2단계를 Fisher 가중으로 고정하고 할당 점수만 바꿔, 시드 3개 × 300 에피소드로 쟀습니다. 과제, 형식, 크기는 모두 우리가 정한 것입니다.

- **점수와 실제 손상.** 행렬 하나만 K2로 바꿨을 때의 행동 오차를 정답으로 두면, Spearman 상관이 Fisher 대각 합 0.77, 코드식 HSIC 0.21, 논문 식 (5) HSIC −0.25였습니다. 이 모형에서 가장 손상이 큰 행렬은 입력 쪽 첫 행렬인데, 식 (5)는 출력이 입력과 닮은 그 행렬에 가장 낮은 점수를 줍니다.
- **같은 bpw의 성공 수(900회 중).** 3.5 bpw에서 Fisher 625, HSIC 논문식 421, 무작위 할당 평균 381이었습니다. 4.0 bpw에서는 Fisher 793, HSIC 논문식 491, 무작위 563이었습니다. 보정 세트에서 손상을 직접 재 할당하면 3.5 bpw 749로, 균등 할당(650)보다 높았습니다.
- **2단계.** 균등 K2에서 블록 척도를 최소·최대 그대로 두면 31, 척도를 탐색하면 88–104로, 표 5의 RTN 붕괴와 같은 방향이었습니다. Fisher 가중은 42로 크기 가중(104)보다 낮았고, 표 5의 "크기 가중 → Action-Only Fisher +30.7%p"와 다른 방향이었습니다.

이 toy가 VLA에서 HSIC 점수가 맞지 않는다는 증거는 아닙니다. 부록 H는 π0.5에서 HSIC 점수와 **할당된 비트**의 상관(r = 0.92)을 보고합니다. 점수와 **실제 손상**의 상관은 논문에 없습니다. 작은 정책에서 두 상관이 크게 갈렸으니, VLA에서도 이 확인이 필요합니다.

## 정리

- 4.0·3.5 bpw에서 fp16과 구분되지 않는 성공률, 3.0 bpw 이하에서 같은 bpw 기준선보다 큰 이득은 표 1에서 확인됩니다. 3.0 bpw에서 fp16과 약 2%p 차이가 있다는 것도 같은 표에서 나옵니다.
- 메모리 배율은 전체 가중치(5.3배), 백본만(6.0배), 최대 VRAM(4.0배) 가운데 어느 분모인지 밝혀 인용하는 것이 좋습니다.
- 실로봇 비교는 시행 수가 적어 구분되지 않습니다. v4 표 3의 두 배 관계는 저자 확인이 필요합니다.
- 공개 코드를 그대로 쓰면 행동 커널, 점수 키, Fisher 계산 단위가 논문 식과 다른 설정이 됩니다.

재계산·toy 스크립트와 결과는 공개 리포트와 함께 정리해 두었습니다. 이 맥에서는 공식 파이프라인(CUDA)과 LIBERO 2,000회 평가, UR3 실험을 재현할 수 없어 하지 않았습니다.

## 자료

- [통합 리포트 PDF](report/report_public.pdf)
- [01 논문 분석 (ActQuant, arXiv:2605.24011)](analysis/01_paper_analysis.md)
- [02 선행연구와 관계 (ActQuant, arXiv:2605.24011)](analysis/02_prior_work.md)
- [03 수치 재계산과 해석 (ActQuant, arXiv:2605.24011)](analysis/03_analysis.md)
- [04 논문과 공식 코드의 대조 (ActQuant, arXiv:2605.24011)](analysis/04_code_verification.md)
