# 02. 선행 연구, 구성 요소의 출처, 관련 자료

## 1. 계보: 이 논문은 어디에 서 있나

1. **VLM에 행동을 붙이는 VLA**: RT-2(웹 지식을 행동 토큰으로), OpenVLA(7B, 행동을 이산 토큰으로)가 시작점입니다. 논문은 OpenVLA를 "정적 RGB 입력의 초기 VLA"로 인용합니다(§2).
2. **연속 행동 헤드와 flow matching**: Diffusion Policy → π0(VLM + 별도 행동 전문가, flow matching) → π0.5. SimVLA의 기본 목적함수는 π0와 같은 조건부 flow matching이고, VLM과 행동 헤드의 결합은 "late fusion"(Black et al., 2024)이라고 부릅니다(§3.1).
3. **효율과 어댑터**: OpenVLA-OFT(병렬 디코딩 + 연속 행동 + 청크, 미세조정 레시피), VLA-Adapter(0.5B 백본에 어댑터), SmolVLA, FLOWER, X-VLA(소프트 프롬프트)가 "작고 빠른 VLA" 계열입니다(§2 "Action Representations and Architectures").
4. **세 갈래 개선**: (1) 시각·시간 보강(FlowVLA, CoT-VLA, TraceVLA, 4D-VLA, WorldVLA, MemoryVLA 등), (2) 3D·기하 사전지식(SpatialVLA, GraspVLA, MolmoAct, GeoVLA, DepthVLA), (3) 행동 표현·구조(FAST, PD-VLA, UniVLA, VQ-VLA 등)로 나눕니다(§2, 부록 표 8).
5. **귀속 연구의 전통**: 논문은 언어 모델에서 "데이터 규모·품질·최적화 레시피가 구조 변경보다 클 수 있다"는 관찰(Hoffmann et al., 2022; Touvron et al., 2023)과 같은 맥락이라고 쓰고, VLA에서는 이 귀속이 체계적으로 정량화된 적이 없다고 말합니다(§1).
6. **동시 연구**: VLANeXt(Wu et al., 2026)도 설계·학습 레시피가 VLA 성능을 좌우한다고 주장하며 LIBERO/LIBERO-plus에서 설계 발견을 쌓아 가는 방식이라고 서술합니다. SimVLA는 "최종 레시피를 최적화하기보다 최소 테스트베드에서 한 번에 하나씩 바꾼다"는 점에서 상보적이라고 말합니다(§2). 표 2에서 VLANeXt는 LIBERO 97.4로 SimVLA(98.6)와 비교됩니다.

가까운 대안과의 차이: π0와 구조가 비슷한 부분이 있지만 행동 헤드가 사전학습된 별도 전문가가 아니고 **VLM과 함께 처음부터 학습**하는 바닐라 Transformer이며, 로봇 데이터 VLA 사전학습 없이 벤치마크별로 학습합니다(§3.3, §4.1).

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 논문 속 위치 |
|---|---|---|
| 조건부 flow matching 손실과 Euler 추론 | Lipman et al., 2022; π0 (Black et al., 2024) | §3.1, 표 9 |
| VLM + 행동 헤드 late fusion | π0 | §3.1 |
| VLM 백본 SmolVLM-0.5B | Marafioti et al., 2025 (SmolVLM) | §3.3, 표 7 |
| Florence-2 (0.9B), Qwen3-VL-2B | Xiao et al., 2024; Qwen Team, 2025 | 표 7, 표 25 |
| 바닐라 Transformer 행동 헤드 | Vaswani et al., 2017 | §3.1 |
| 행동 청크와 receding horizon | ACT, Diffusion Policy 계열, OpenVLA-OFT | §3.3 |
| 시간 샘플링 Beta(1.5, 1) | π0 | 표 9 |
| 주입 방식 비교(concat, 교차 어텐션, AdaLN) | DiT(Peebles & Xie), 교차 어텐션 계열 | §3.3, 표 7 |
| LIBERO, LIBERO-PRO, CALVIN, SimplerEnv | Liu et al., 2023; Zhou et al., 2025; Mees et al., 2022; Li et al., 2024c | §4.1 |
| Galaxea Open-World Dataset 500시간 | Jiang et al., 2025 | 부록 B |
| BEHAVIOR-1K Challenge | Li et al., 2024a | 부록 G |

새로 만든 것은 구조가 아니라 **실험 설계**(한 번에 하나씩 바꾸는 스윕, 기준점 반복, 세 시드)와 **기준선 보정의 주장**입니다. 저자도 "새 기법이 아니다"라고 스스로 적습니다(초록).

## 4. GitHub와 자료 표 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (SimVLA)** | https://github.com/LUOyk1999/SimVLA | Apache-2.0 | 151 / 2026-12-03 | 최신 커밋 `0bf12c7209c13aa31bab7957d4f9bd2acd703539`, `repo/` 얕은 clone, 정적 읽기만. LIBERO 학습·평가만 공개 |
| 프로젝트 페이지 | https://frontierrobo.github.io/SimVLA/ | - | - | 결과 요약과 BibTeX, 논문과 같은 수치 |
| 체크포인트 | https://huggingface.co/YuankaiLuo/SimVLA-LIBERO | Apache-2.0 | 내려받기 134, 좋아요 2 (2026-12-05) | LIBERO용, `model.safetensors` 3.25 GB(받지 않음, API 메타데이터만 확인), step 150000 |
| HF 컬렉션 | https://huggingface.co/collections/YuankaiLuo/simvla | - | - | 위 체크포인트와 논문 항목 |
| SmolVLM-500M-Instruct (백본) | https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct | 미확인 | 내려받기 약 19.5만 | 받지 않음 |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | 2,594 / 2025-03-15 | 평가 환경과 데이터 |
| LIBERO-PRO | https://github.com/Zxy-MLlab/LIBERO-PRO | MIT | 373 / 2026-07-17 | 표 3의 벤치마크. SimVLA 쪽 평가 코드는 없음 |
| X-VLA | https://github.com/2toinf/X-VLA | Apache-2.0 | 765 / 2026-10-20 | 가장 가까운 비교 대상, 부록 H.3의 3시드 재현 대상 |
| VLA-Adapter | https://github.com/OpenHelix-Team/VLA-Adapter | MIT | 2,353 / 2026-03-19 | 0.5B 비교 대상(LIBERO 97.3, CALVIN 4.42) |
| openpi (π0, π0.5) | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | 14,855 / 2026-08-24 | SimVLA 평가 서버가 openpi-client의 WebSocket 형식을 씀 |
| OpenVLA-OFT | https://github.com/moojink/openvla-oft | MIT | 1,452 / 2025-09-09 | 비교 대상(LIBERO 97.1) |
| SimplerEnv | https://github.com/simpler-env/SimplerEnv | MIT | 1,192 / 2026-09-30 | WidowX, Google Robot 평가 환경 |
| CALVIN | https://github.com/mees/calvin | MIT | 1,007 / 2025-09-08 | 표 4 평가 환경 |
| BEHAVIOR-1K | https://github.com/StanfordVL/BEHAVIOR-1K | MIT | 1,817 / 2026-12-04 | 부록 G 평가 환경. SimVLA 쪽 코드 없음 |
| Galaxea Open-World Dataset | 저장소 주소 미확인 | 미확인 | - | 실로봇 학습 데이터(500시간). 데이터는 받지 않음 |

논문의 NeurIPS 체크리스트는 "코드가 프로젝트 사이트에 있다"고 쓰고, 실제 저장소는 LIBERO 실험만 담습니다(`04` §1, D15).
