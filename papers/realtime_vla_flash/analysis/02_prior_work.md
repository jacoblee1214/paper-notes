# 02 선행연구와 관련 자료 (Realtime-VLA FLASH, arXiv:2605.13778)

## 1. 계보

```
추측 디코딩 (자기회귀)
 ├─ Leviathan 외 2023 (arXiv:2211.17192), Chen 외 2023 (arXiv:2302.01318): 거부 샘플링으로 목표 분포를 정확히 보존  ← 논문이 인용하지 않음
 ├─ EAGLE / EAGLE-2 / EAGLE-3 [12–14]: 특징 수준 초안, 동적 초안 트리
 └─ 자기회귀 VLA: Spec-VLA [26](완화된 수락), KERV [34], HeiSD [35]
확산 모델의 추측
 ├─ De Bortoli 외 2025 [6]: 확률적 역과정의 전이로 초안 검증
 └─ Hu 외 2025 [9]: DDPM 자동 추측(autospeculation)
흐름 VLA의 지연 줄이기
 ├─ 파이프라인 가속: 작은 모델 TinyVLA [28]·SmolVLA [22]·Evo-1 [15], 층 압축 EfficientVLA [31], 토큰 가지치기 SpecPrune-VLA [25],
 │                    양자화 [28, 29, 32], 커널 Realtime-VLA [19]·Realtime-VLA v2 [30]
 ├─ 생성 단계 줄이기: 증류 RDT2 [18]·One-step diffusion policy [27]·Shortcut [7], 한 단계 학습 MeanFlow [8]·MF-VLA [4]
 ├─ 실행 방식: 행동 청킹 ACT [33], 실시간 청킹 RTC [2]·학습 시점 RTC [3]  ← 실로봇 비교에서 일부러 뺌
 └─ ★ FLASH: 재계획 라운드 단위의 추측 (학습한 초안 + Action Expert 검증 + 그리퍼 기반 대체)
```

- FLASH가 자기회귀 추측 디코딩과 다른 점은 수락 기준입니다. LLM의 추측 샘플링은 초안 토큰을 확률비로 받고 거부하면 보정 분포에서 다시 뽑아 출력 분포가 목표 모델과 같습니다. FLASH는 거리 문턱으로 초안 자체를 실행하므로 근사입니다. 논문도 부록 B에서 이를 국소 일관성 검사라고 적습니다. 분포 보존형 추측 샘플링의 원 논문 두 편(Leviathan 외, Chen 외)은 인용되지 않았습니다.
- 확산 추측 [6, 9]은 디노이즈 단계 사이에서 초안을 검증합니다. FLASH는 디노이즈 단계가 아니라 **재계획 라운드**를 건너뜁니다. 한 라운드의 VLM prefill 전체와 디노이즈 10단계를 초안 한 번과 Action Expert 한 번(K개 시점 묶음)으로 바꿉니다.
- 같은 그룹의 Realtime-VLA [19]는 커널로 full 경로 자체를 줄입니다. FLASH+Triton은 그 커널을 초안·검증 모듈에도 일부 다시 씁니다(§4.2). 표 1의 Triton-π0가 이 선행 작업의 LIBERO 적용판입니다.
- 실시간 청킹(RTC)은 추론하는 동안 실행을 멈추지 않고 이미 실행이 확정된 행동을 고정한 채 다음 청크를 만듭니다. FLASH는 동기 루프에서 지연 자체를 줄입니다. 논문은 둘을 결합하는 것을 향후 과제로 두고(부록 D), 실로봇에서는 비동기·RTC 기준선을 일부러 넣지 않았습니다(§4.3). 따라서 "같은 실로봇 과제에서 RTC보다 나은가"는 이 논문이 답하지 않는 질문입니다.

## 2. 구성 요소별 출처

| 구성 요소 | FLASH에서의 형태 | 출처·가까운 선행 | 비고 |
|---|---|---|---|
| 흐름 매칭 경로 | 선형 보간 x_τ = τ x + (1 − τ) ε | Lipman 외 [16], 직선 흐름 | 검증이 이 경로를 그대로 씀 |
| 한 단계 끝점 복원 | Â = Ã + (1 − τ) v_θ | 흐름 매칭의 사후 평균 추정(최적 속도장이면 E[x | x_τ]) | `03` T1에서 가우스 정책으로 유도 |
| 초안 모델 | VLM 같은 구조의 Gemma 한 층 + 학습 질의 50개 + 선형 머리 | π0 [1]의 블록 마스크, 질의 기반 병렬 디코딩(DETR류) | 공식 코드는 VLM 첫 층 가중치로 초기화 가능(`04` D8) |
| 초안 학습 목표 | 영(0) 잡음 full 경로 출력에 대한 가중 Huber 회귀 | 지식 증류(교사 출력 회귀) | 공식 코드 `target_source = "teacher_zero_noise"`(`04` D7) |
| 앞부분 수락 | 단계별 거리 ≤ δ인 가장 긴 앞부분, K개 중 최소 | LLM 추측 디코딩의 앞부분 수락 | 분포 보존 규칙이 아님 |
| 캐시 재사용 | 마지막 full 라운드의 VLM KV 캐시 | 프레임 사이 토큰 캐시(VLA-Cache 류, 인용 안 함) | 검증의 시각 문맥이 낡을 수 있음(`03` T2) |
| 단계 인지 대체 | 그리퍼 채널 0 교차 → full | 휴리스틱 | 그리퍼가 이진인 과제를 가정 |
| 주기 갱신 PF | n번째 flash 라운드마다 full | 키프레임 갱신 | 표 3에서만 소개, 스위트마다 다르게 씀(`04` D5) |
| 커널 | Triton 커널 | Realtime-VLA [19] | 같은 그룹 |
| 루프라인 | 4090D 147 TFLOPS / 약 1008 GB/s | VLA-Perf [11] | 균형점 145.79 FLOP/B(`03` V10) |

## 4. GitHub와 코드 자료 (확인 2026-12-26)

| 자료 | 링크 | 라이선스 | 상태 | 비고 |
|---|---|---|---|---|
| **공식 코드** | https://github.com/dexmal/realtime-vla-flash | Apache-2.0(LICENSE), Gemma 사용 조건(LICENSE_GEMMA.txt) | 2026-05-13 생성, 마지막 커밋 2026-05-27 `da6ceccad603695a8a3d6fa14dd410c3aadb536f` | openpi 기반. 초안 학습(`scripts/spec/spec_draft_train.py`), 서버(`spec_serve_policy.py`), LIBERO 평가(`spec_client_libero.py`), 실험 설정(`scripts/spec/exp/config/*.json`), 집계(`analyze_sweep.py`), Triton 커널. `repo/`에 얕은 clone, 정적 읽기만 |
| 초안 가중치 | https://huggingface.co/Dexmal/RealtimeVLA-Flash | 모델 카드 표기 MIT | 2026-05-14 수정 | `draft_libero_{10,goal,object,spatial}.pt` 각 약 441 MB(합계 1.76 GB). 받지 않음 |
| 주 모델 | openpi `pi0_libero` 체크포인트 | openpi | - | 설정 `pi0_libero`. 받지 않음 |
| 프로젝트 페이지 | https://dexmal.github.io/realtime-vla-flash/ | - | 저장소 `docs/flash/`와 같은 내용 | 본문 수치와 같음 |
| 실로봇 | 학습 설정 `pg_pi0_ur5_conveyor_lora(_hairbrush)`, `ur5_policy.py` | - | - | 로봇 제어·평가 루프, 실로봇 데이터·체크포인트는 저장소에 없음(`04` D10) |
| 같은 그룹 선행 | Realtime-VLA (arXiv:2510.26742), Realtime-VLA v2 (arXiv:2603.26360) | - | - | 저장소 README가 `dexmal/realtime-vla`를 감사의 글에 적음 |
