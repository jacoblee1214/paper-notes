# 01. 논문 분석: RAW-Dream (arXiv:2605.12334)

*Reinforcing VLAs in Task-Agnostic World Models* (Yucen Wang, Rui Yu, Fengming Zhang, Junjie Lu, Xinyao Qin, Tianxiang Zhang, Kaixin Wang, Li Zhao; Microsoft Research Asia, Nanjing University, University of Illinois Urbana-Champaign, Wuhan University, University of Technology Sydney, Tsinghua University). 분석 대상은 **arXiv v2 (2026-05-20, 17쪽)**이고 v1(2026-05-12)과 비교했습니다(§6). 식·표·그림·부록 번호와 `paper/paper.txt`의 줄 번호는 v2 기준입니다. 분석일 2026-12-25(원문·neurips.cc·저자 홈페이지 확인 2026-12-25).

## 0. 서지와 자료

| 항목 | 내용 |
|---|---|
| 학회 | NeurIPS 2026 포스터, 본 트랙. neurips.cc/virtual/2026/poster/153917의 제목이 arXiv와 같음, `conferences/neurips2026/papers.json` id 153917(poster, main), OpenReview https://openreview.net/forum?id=HhIHL25t1u . arXiv Comments 칸은 없음. 1저자 홈페이지는 NeurIPS 2026과 ICML 2026 Workshop on RL from World Feedback을 함께 적음 |
| 저자 목록 | arXiv v1과 v2의 PDF 첫 쪽·메타데이터 모두 8명(같은 순서). neurips.cc 포스터 페이지는 그중 6명(Xinyao Qin, Tianxiang Zhang 없음)을 같은 순서로 적음. v1도 8명이라 neurips 목록과 다르며, 제목·초록이 같아 같은 논문으로 보고 진행함 |
| 라이선스 | arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0). PDF에 ©·All rights reserved 표시는 없음. 공개본에는 직접 그린 그래프만 씀 |
| 공식 코드 | 초록, 본문, papers.json, neurips.cc 페이지, 1저자 홈페이지 어디에도 저장소 주소가 없음. GitHub 저장소 검색("RAW-Dream" 등)에서도 찾지 못함(2026-12-25 기준 확인하지 못했습니다). 그래서 코드 대조 대신 `04_claim_verification.md`로 주장을 검증함 |
| 프로젝트 페이지 | v2 본문(496행)은 실로봇 영상이 "our website"에 있다고 쓰지만 주소가 원문에 없음 |
| 판 | v1 2026-05-12(8,707 KB), v2 2026-05-20(8,712 KB). 둘 다 17쪽 |

## 1. 초록과 주장

VLA 정책을 학습된 월드 모델(WM) 안에서 강화학습하는 기존 방법은 대상 과제에서 모은 rollout으로 WM과 보상 모델을 다시 학습합니다. 이 논문은 둘 다 대상 과제와 무관하게 준비해 두자고 제안합니다. WM은 과제 정의가 없는 다양한 행동 데이터(놀이 데이터, 잡음을 넣은 정책 실행)로 학습하고, 보상은 기성 VLM(Qwen3-VL)이 영상을 보고 성공·실패를 판정합니다. 새 과제에서는 시연 몇 개로 정책을 SFT한 뒤 고정된 WM 안에서 GRPO로 학습합니다. WM 환각으로 생긴 거짓 성공을 걸러 내려고 이중 잡음 검증(Dual-Noise Verification, DNV)을 더합니다.

초록과 서론의 주장은 다음과 같습니다.

1. WM과 보상이 모두 과제 무관이라 새 과제에 대한 WM·보상용 대상 rollout이 0개로 줄어든다(서론 86행).
2. DNV가 신뢰할 수 없는 rollout을 걸러 WM 환각과 거짓 양성 보상 해킹을 줄인다(초록, 서론 95–97행).
3. LIBERO에서 1-shot SFT보다 +8.9%p, 실제 데이터를 50배 더 쓰는 온라인 RL보다 높다(102행).
4. 실로봇에서 3-shot SFT 대비 +21.7%p(104행).
5. 시뮬·실로봇 모두에서 "consistent performance gains"(초록 35행).

## 2. 방법 (§3, 부록 A)

### 2.1 과제 무관 월드 모델 (§3.1, 부록 A.1)

- **백본:** Wan 2.1-T2V-1.3B DiT를 VAE 잠재 공간(채널 16, 보폭 4×8×8, 256×256 → 32×32 격자)에서 행동 조건 생성기로 미세조정합니다.
- **행동 조건:** 잠재 프레임 하나당 원시 행동 4프레임을 새 MLP로 투영해 AdaLN의 scale·shift·gate를 만들고, 확산 시간 AdaLN 값과 합칩니다. 시간 방향 주의는 블록 단위 인과 마스크입니다.
- **목적 함수:** rectified flow 속도 v* = ε − z₀의 MSE(식 1). 학습은 33프레임 창, 문맥 프레임에 시간 단계 U[0, 300] 잡음, AdamW 7.5e-5, 배치 12, 약 10만 step. CFG는 학습·추론 모두 끕니다.
- **자기회귀 추론:** 한 단계에 잠재 2개(픽셀 8프레임, OpenVLA-OFT 행동 청크 8에 맞춤)를 만듭니다. 문맥은 첫 프레임 1개 + 최근 생성 6개 = 7개, 문맥 잡음 τ = 50, UniPC 5회 평가.
- **첫 프레임 잔상 대책:** 첫 프레임을 매 단계 조건으로 주면 초기 배치가 뒤 프레임에 다시 나타납니다("ghosting"). 추론 때 첫 프레임의 잡음 수준을 3단계 뒤부터 t₁ = min(10·max(s − 3, 0), 300)로 올립니다.

### 2.2 VLM 보상과 GRPO (§3.2, 부록 A.4–A.5)

- **보상:** Qwen3-VL을 vLLM으로 띄워 4 FPS로 뽑은 영상과 과제 문장을 넣고, 온도 0.7로 5번 뽑아 5표 중 4표 이상이 Success면 보상 1입니다. 모델은 스위트마다 다릅니다(Spatial·Object 8B, Goal·Long·실로봇 32B). 프롬프트는 부록 A.5의 짧은 JSON 출력 템플릿이고, 논문은 이 짧은 프롬프트가 로봇 전용 기준을 넣은 사고 사슬 프롬프트보다 낫다고 적습니다(재현율이 떨어진다는 이유, 717행).
- **GRPO:** 묶음 G = 8, KL 벌점 없음, 정책 샘플링 온도 1.6, 학습률 5e-6, 보상이 모두 같은 묶음은 버림. 학습 step은 Object 20, 나머지 50입니다. H200 8장으로 WM 안 RL에 약 2일.
- **정책:** OpenVLA-OFT. 원래의 L1 회귀 머리 대신 확률적 이산 행동 토큰을 남겨 GRPO 샘플링에 씁니다(666행). 고유감각과 손목 카메라는 쓰지 않습니다.

### 2.3 이중 잡음 검증 (§3.2, 부록 A.2, C.3)

1. 묶음 안에서 VLM이 성공이라 판정한 rollout만 골라, 같은 행동 열을 자기회귀 단계마다 새로 뽑은 초기 확산 잡음으로 다시 생성합니다.
2. 다시 만든 영상을 VLM이 실패라 하면 첫 성공을 "unfaithful"로 표시합니다. 영상 지표가 아니라 VLM 판정의 불일치로 판단합니다.
3. 표시된 rollout의 보상을 남은 rollout의 평균으로 바꿔 이점을 0으로 만듭니다. 한 묶음에서 2개보다 많이 표시되면 묶음 전체를 버립니다(659행).
4. 비용은 WM 추론 단계의 벽시계 시간 약 1.3배(817행).

실패 판정은 다시 확인하지 않습니다. 따라서 DNV는 거짓 양성만 줄이고, 다시 생성할 때 VLM이 실제 성공을 놓치는 경우(거짓 음성)는 그대로 버림으로 이어집니다(`03` T1).

## 3. 실험 설정 (§4.1, §4.5)

| 실험 | 설정 | 위치 |
|---|---|---|
| LIBERO WM 사전학습 | LIBERO-90 시연(약 4,500개)으로 OpenVLA-OFT를 SFT한 뒤, 행동에 가우스 잡음을 넣어 90과제에서 실행한 rollout으로 WM 학습. rollout 수와 잡음 크기는 원문에 없음 | 265–273행 |
| 대상 스위트 | Spatial, Object, Goal, Long(LIBERO-10), 각 10과제. 대상 스위트 시연 10개(과제당 1개)로 1-shot SFT | 275–284행 |
| WM 조건 | Zero-Shot(대상 데이터 0), Co-Train(SFT 시연 10개를 LIBERO-90 데이터에 섞어 다시 학습), ID-FT(1-shot SFT 정책의 대상 rollout 500개로 미세조정), WoVR(5B Wan2.2 WM, 대상 rollout 2,500개로 처음부터 학습, 저자가 내놓은 가중치 사용) | 312–327행 |
| 기준선 | 1-shot SFT, LIBERO-90 정책 그대로, 실제 시뮬 온라인 GRPO(Short 512회 1 step, Long 2,560회 10 step, 실제 성공 보상) | 376–383행, 부록 A.4 |
| 평가 | 실제 LIBERO 시뮬에서 과제당 50회, 스위트 평균 성공률 | 329–331행 |
| 실로봇 | AgileX Piper 7자유도. OXE로 사전학습한 WM을 약 4시간 원격 조종 놀이 데이터로 미세조정. 과제 4개(Stack block, Place pot, Put spoon, Place cup)의 새 장면 배치, 3-shot SFT, 과제당 30회 | 460–497행 |

## 4. 결과 요약

- **표 1(WM 충실도):** Zero-Shot WM은 Object에서 FVD 233으로 가장 나쁘고, ID-FT는 모든 스위트·지표에서 WoVR보다 낫습니다(16칸 중 16칸, `03` V5).
- **표 2(정책):** 1-shot SFT 43.4 → Zero-Shot WM 52.3, Co-Train 57.1, ID-FT 66.0, WoVR WM 60.9. Online RL Short 47.9, Long 58.8. 평균과 괄호 안 차이는 모두 다시 계산한 값과 같고 모든 칸이 k/500으로 나옵니다(`03` V1).
- **표 3(절제):** Qwen3-VL 보상은 1-shot VideoMAE 판정기보다 훨씬 낫고 Robometer와 비슷합니다. DNV를 빼면 평균이 2.9점(Zero-Shot), 2.6점(Co-Train) 떨어집니다(`03` V6–V7).
- **표 5(보상 오프라인 평가):** 실제 LIBERO rollout 약 1만 개/스위트에서 Qwen3-VL의 F1은 Spatial 82.8, Object 91.2, Goal 35.0, Long 72.0(`03` V9).
- **표 4(실로봇):** 60/120 → 86/120(50.0% → 71.7%, `03` V10).

## 5. 주장과 근거 사이

### 5.1 "과제 무관"과 "zero-shot"의 범위

- WM이 대상 스위트 rollout을 보지 않았다는 데이터 규약은 분명합니다. 그러나 정책은 LIBERO-90 시연으로 SFT했고, WM의 사전학습 데이터도 그 정책을 LIBERO-90에서 실행해 모았습니다. LIBERO-90 과제 이름을 대상 스위트와 견주면 Object 스위트 물체 10개 중 9개가 LIBERO-90 과제 이름에 나오고, 그중 7개는 "pick up X and put it in the basket"이라는 같은 틀입니다. Long(LIBERO-10) 과제 10개의 장면 9개는 모두 LIBERO-90에 있습니다(`03` V12). 본문 336행의 "LIBERO-Object which introduces entirely novel objects"는 과제 이름으로 보면 이와 다릅니다. 장면 배치와 카메라 위치가 다를 수 있으므로, 이름 겹침이 시각적 겹침과 같다는 뜻은 아닙니다(LIBERO-90 정책을 그대로 쓰면 Object 성공률 0.0%).
- 보상 쪽에서는 VLM 크기(8B 또는 32B)를 스위트마다 다르게 골랐고, 프롬프트도 여러 후보 가운데 골랐습니다. 무엇을 기준으로 골랐는지는 원문에 없습니다. 대상 스위트 결과로 골랐다면 대상 과제 정보가 선택 단계에 들어갑니다(`04` C16).
- 실로봇은 "similar manipulation semantics may appear in the play data"(483행)라고 적어, 새로운 것은 장면 배치라고 밝힙니다.

### 5.2 비교 조건

- Online RL은 데이터 예산(512, 2,560회)을 ID-FT·WoVR과 맞췄지만 학습 step은 1과 10이고, WM 안 RL은 50 step입니다. WM 안 RL의 step당 상상 rollout 수는 원문에 없습니다. 같은 데이터 예산은 같은 학습량과 다릅니다(`03` V4).
- WoVR WM은 원 논문의 보상 대신 같은 Qwen3-VL 보상으로 돌렸습니다(부록 A.4). WoVR 자체의 결과와는 다른 조건입니다.
- 학습 시드 수와 시드 사이 분산은 원문에 없습니다. 아래 검정은 평가 에피소드 잡음만 담습니다.

### 5.3 DNV의 효과 크기

표 3의 DNV 차이 8칸은 모두 양수지만 1.2–5.8점이고, 칸별로는 Holm 보정 뒤 구분되는 칸이 없습니다. 네 스위트를 묶으면 Zero-Shot CMH p = 0.063, Co-Train 0.079, 8칸 전체 0.011입니다(`03` V7). 묶음 안 표시 비율, 버린 묶음 비율, 표시된 rollout 가운데 실제(시뮬) 성공의 비율은 원문에 없어 필터가 무엇을 버렸는지 알 수 없습니다.

### 5.4 보상 정확도와 RL 이득

부록 B는 Goal의 낮은 VLM 재현율(24.5%)로 Goal의 작은 RL 이득을 설명합니다. 같은 표에서 Robometer는 Spatial F1 31.5(재현율 20.1%)인데, 표 3에서 Robometer 보상 RL의 Spatial 이득(+13.8)은 Qwen3-VL(+9.4)보다 큽니다(`03` V9). 오프라인 평가는 실제 시뮬 rollout에서 했고 WM이 만든 영상에서 하지 않았으므로, 학습 중 보상의 정확도는 원문에 없습니다.

## 6. v1 → v2 비교

- 두 판의 `pdftotext` 결과는 두 줄만 다릅니다. arXiv 판 표시(17행)와 496행 "on our anonymous website" → "on our website"입니다.
- 표 1–6의 값이 같고, PDF 안 이미지 22개(그림 14개, 투명 마스크 8개)의 크기도 같습니다. 파일 크기 차이는 5 KB입니다.
- 두 판 모두 웹사이트 주소를 적지 않습니다.

## 7. 논문이 밝힌 한계와 앞으로

결론(§5)은 WM 용량·데이터 다양성 확대, VLM 보상의 가벼운 보정, 흐름(flow) 기반 VLA로의 확장을 앞으로 할 일로 듭니다. Goal에서 VLM 보상이 약하다는 점(부록 B), Object에서 Zero-Shot WM의 충실도가 낮아 DNV가 도움이 되지 않는다는 점(§4.4)도 적습니다. 실패 판정 쪽의 오류(거짓 음성)와 환각이 잡음을 바꿔도 반복되는 경우는 다루지 않습니다.
