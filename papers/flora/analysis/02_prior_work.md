# 02 선행연구와 관련 자료 (FLORA, arXiv:2610.31779)

## 1. 계보

| 흐름 | 대표 작업 | Flora와의 관계 |
|---|---|---|
| 로봇 데이터에 언어 감독 붙이기 | DIAL(Xiao et al., 2022, [6]), ECoT(Zawalski et al., 2024, [41]) | VLM으로 명령문·추론문을 만들어 정책 학습에 씀. Flora는 시간 구간과 명령문을 함께 내는 주석 엔진으로 범위를 좁힘 |
| 하위 과제 분할·주석 파이프라인 | Refiner와 WGO-Bench(Macrodata Labs, 2026, [17, 18, 38]), LeRobot annotate(2026, [19]), Pegasus 1.5(Twelve Labs, [20, 40]) | 기성 VLM에 과제별 프롬프트를 조합하는 방식. Flora는 분할·캡션 모델을 직접 학습함. 공통 백본에서 비교하면 순위가 백본에 따라 달라짐(부록 B.6) |
| 캡션 모델의 RL | CapRL, CapRL++([49, 50]) | 검증 가능한 캡션 보상으로 RL. Flora의 r_cap(식 17)이 같은 방향 |
| 상용 데이터 엔진 | Scale AI Physical AI Data Engine([37]) | 사람 주석과 모델 보조를 섞은 서비스. Flora는 공개 가중치로 같은 일을 하겠다는 위치 |
| 시각 보상 표현 | VIP([51]), LIV([52]) | 표현 거리로 진행도를 정의 |
| VLM 영점 보상 | VLM-RM([53]), RoboCLIP([54]), GVL([55]) | 미세조정 없이 유사도나 문맥 내 진행도 추정 |
| 미세조정 보상 모델 | RoboReward([21]), Robometer([22]), Robo-Dopamine([33]), RynnValue([34]), LLM-as-a-Verifier([35]) | 결과 보상, 진행도, 궤적 선호, 과정 보상. Flora는 결과·밀집·루브릭을 한 모델의 프롬프트로 고름 |
| 언어 모델의 과정·결과 감독 | Uesato et al.(2022, [11]), Lightman et al.(2024, [12]) | 단계 감독(과정 보상)과 결과 감독의 구분을 로봇 에피소드에 옮김 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 백본 | Qwen3.5-9B, Qwen3.5-27B([23]) | Gated DeltaNet 선형 어텐션 3층 + 게이트 전체 어텐션 1층 반복(`04` §2) |
| 미세조정 | LoRA(분할 모델), 전체 미세조정(보상 모델), NeMo AutoModel([24]) | SFT는 NeMo AutoModel, RL은 자체 PyTorch 구현이라고 적음 |
| RL | GRPO(DeepSeekMath, [25]) | 그룹 평균만 빼는 이점, SFT 정책 KL |
| 분할 평가 | tIoU 기준 최대 카디널리티 일대일 매칭 F1(식 5) | WGO-Bench 공개 프로토콜(tIoU ≥ 0.75)과 DenseCaptionBench(tIoU ≥ 0.5) |
| 캡션 평가 | 요구 사항 질량 기반 점 품질 q = 2M/(R + M + F)(식 6, 7)와 결합 F1(식 8) | 논문이 새로 정의. 판정자는 GPT-6 Astra |
| 평가 집합 선택 | 수확 체감 커버리지 목적 함수(식 4)와 탐욕 선택 | 메타데이터만 쓰고 모델 점수는 쓰지 않았다고 적음 |
| 보상 집계 | 점수 토큰 분포의 기댓값(식 19), 9표본 medoid(부록 C) | |
| 비용 모형 | GPU 시간 단가 × 장수 / 처리량(식 9), 할당량 상한(식 10), 복제 선형 확장(식 11) | 측정이 아닌 모형이라고 적음 |

## 4. GitHub와 코드 자료 (확인 2026-12-17)

| 자료 | 링크 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| **공식 코드 (Flora)** | https://github.com/NVlabs/Flora | Apache-2.0 | 별 183, 포크 18 / 2026-11-26 | 최신 커밋 `8a75bf46f9181848ba8c022bcef40eb69e3d5a05`. 추론 예시 코드만 있다고 README가 적음. `repo/`에 얕게 받아 정적으로만 읽음 |
| Flora-TempSeg | https://huggingface.co/nvidia/Flora-TempSeg | Apache-2.0 | 수정 2026-11-26 | LoRA 어댑터 0.35 GB. 기반 Qwen3.5-9B(19.3 GB) 필요 |
| Flora-Captioner | https://huggingface.co/nvidia/Flora-Captioner | Apache-2.0 | 수정 2026-11-26 | FP32 저장, 109.5 GB |
| Flora-Rewarder | https://huggingface.co/nvidia/Flora-Rewarder | Apache-2.0 | 수정 2026-11-26 | BF16 저장, 55.6 GB |
| Qwen3.5-9B | https://huggingface.co/Qwen/Qwen3.5-9B | Apache-2.0 | 수정 2026-03-02 | TempSeg 기반, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| 프로젝트 페이지 | https://research.nvidia.com/labs/gear/flora/ | - | - | 초록, 결과 표, BibTeX(@article, 학회 없음) |
| Refiner | https://github.com/macrodata-labs/refiner | Apache-2.0 | 별 172 / 2026-10-06 | 비교 파이프라인. 논문은 revision `e402a667`을 씀 |
| LeRobot | https://github.com/huggingface/lerobot | Apache-2.0 | 별 29542 / 2026-12-17 | 비교 파이프라인(annotate). 논문은 revision `eb7a54c6` |
| NeMo AutoModel | https://github.com/NVIDIA-NeMo/Automodel | Apache-2.0 | 별 1166 / 2026-12-18 | SFT 프레임워크 |
| WGO-Bench 데이터 | https://huggingface.co/datasets/macrodata/WGO-Bench | CC BY-NC-SA 4.0 | 수정 2026-11-26 | 공개 캡션 벤치마크 |
| RoboReward 데이터 | https://huggingface.co/datasets/teetone/RoboReward | CC BY 4.0 | 수정 2026-01-06 | 결과 보상 벤치마크 |

- DenseCaptionBench, DenseRewardBench, RubricBench의 데이터와 채점 코드는 2026-12-17 기준 확인하지 못했습니다.
