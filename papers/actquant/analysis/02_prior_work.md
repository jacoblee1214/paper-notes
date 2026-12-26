# 02 선행연구와 관계 (ActQuant, arXiv:2605.24011)

## 1. 계보

| 갈래 | 대표 | ActQuant에서의 역할 |
|---|---|---|
| 2차 근사 기반 사후 양자화 | OBS 계열, GPTQ [9], SqueezeLLM [17], HAWQ-v2 [6] | 식 (3)의 헤시안 가중 재구성, Fisher 대각 근사(식 4). GPTQ는 기준선 |
| 활성 인지 양자화 | AWQ [20] | 기준선(균등 정밀도) |
| 혼합 정밀도 | HAWQ-v2(층 단위) [6], SliM-LLM [13], 채널 단위 [3], SpQR [5] | 1단계의 위치. 논문은 층 단위와 채널 단위 사이의 행렬 단위를 고릅니다 |
| 블록 양자화 형식 | QLoRA [4], llama.cpp·GGML k-quant·i-quant [10, 11] | 식 (1)의 블록·상위 블록 구조와 실제 형식 메뉴 |
| 중요도 행렬(imatrix) | llama.cpp `llama-imatrix`와 `ggml-quants.c`의 가중 척도 탐색 | 식 (10)의 ω = F·√(σ² + w²)는 llama.cpp가 imatrix 값 qw에 곱하는 √(σ² + x²)와 같은 꼴입니다(`04` D6) |
| HSIC | Gretton 외 [12], HSIC 병목·HBaR [19, 22 등] | 식 (5)의 점수. 공개 코드는 주석에서 HBaR 구현을 따른다고 씁니다 |
| VLA 양자화 | QVLA [39]: 채널 단위, Taylor 근사. QuantVLA [43]: W4A8. BitVLA [35]: 1비트 학습. QAIL [31]: 양자화 인식 학습 | QVLA가 혼합 정밀도 기준선. 나머지는 학습이 필요하거나 활성까지 양자화해 비교 대상에서 뺐다고 씁니다 |
| VLA 정책 | OpenVLA [16], OpenVLA-OFT [15], π0·π0.5 [1, 14] | 실험 대상 |

## 2. 구성 요소별 출처와 새로운 점

- **텐서 단위 HSIC 점수(식 5):** HSIC를 층 중요도에 쓰는 것은 HSIC 병목 계열에서 왔습니다. 정답 행동 Y와의 의존을 비트 할당 점수로 쓰는 것이 이 논문의 제안입니다.
- **층 오차 제곱합 목적(식 6):** η = 2^(−2b)는 고전 양자화 이론의 고율 근사입니다. 층 단위로 묶어 제곱하는 것은 논문의 선택이고, 저장소 `allocate.py`가 "like the heuristic"이라고 적은 것처럼 llama.cpp 내장 휴리스틱의 행동(특정 층에 비트를 모음)을 흉내 내려는 목적도 있습니다.
- **AMF(식 8):** 행동 헤드 손실과 언어 모델 헤드 손실을 섞은 Fisher입니다. OFT에만 적용되고 π0.5에서는 Action-Only Fisher입니다.
- **블록 척도 탐색(식 10, 11):** 가중 최소제곱과 코드 선택을 번갈아 하는 방식은 llama.cpp `make_qkx2_quants` 등과 같은 계열입니다. 바뀐 것은 중요도 값으로 활성 제곱 평균(imatrix) 대신 원소별 Fisher를 쓴다는 점입니다.
- **OmniModel.cpp:** 에이전트가 모형을 GGML 그래프로 옮기는 파이프라인입니다. 공개 저장소에는 그 결과물인 OpenVLA-OFT·π0.5 C++ 런타임(`tools/openvla-oft/`, `tools/pi0.5/`)이 있고, 에이전트 파이프라인 자체는 저장소에 없습니다(`04` D11).

## 4. 코드 자료

| 자료 | 주소 | 비고 |
|---|---|---|
| 공식 코드 | https://github.com/arashakb/ActQuant | MIT, 커밋 `b64791125070652fe6b554e244fe809c79ef5246`, llama.cpp 포크 |
| 공개 체크포인트 | https://huggingface.co/NU-World-Model-Embodied-AI/ActQuant-Pi05-LIBERO-3bpw | `pi05.gguf` 2.36 GB, 모델 카드 MIT |
| 프로젝트 | https://actquant.github.io/ | 초록·그림·표 요약 |
| QVLA | 논문 [39] | 부록 L에서 공개 구현을 60개 에피소드 보정으로 다시 돌렸다고 씁니다 |
