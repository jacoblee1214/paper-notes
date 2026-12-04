# 02. 선행연구와 관련 자료: FASTER

## 1. 계보

```
행동 청킹 (ACT, Zhao 외 2023): 청크 단위 추론, 청크를 다 실행한 뒤 다음 추론(동기, 청크 사이 정지)
   │
   ├─ 흐름·확산 정책 (Diffusion Policy, π0, π0.5, X-VLA): 청크를 N단계 반복 샘플링, 상수 시간 일정
   │      └─ 첫 행동도 N단계가 모두 끝나야 나옴 (FASTER가 지목한 병목)
   │
   ├─ 비동기 추론 (SmolVLA 등, "naive async"): 새 청크가 오면 바로 교체 → 청크 경계 불연속
   │      ├─ Real-Time Chunking (RTC, Black 외 2025, arXiv:2506.07339): 확정된 행동을 고정하고 inpainting (추론 비용 증가)
   │      ├─ Training-time RTC (Black 외, arXiv:2512.05964): 접두 조건화를 학습 시간으로 옮김. FASTER가 기반으로 삼는 방식
   │      ├─ VLASH (arXiv:2512.01031): 입력 상태를 실행 시점 상태로 바꿈
   │      └─ REMAC, BID(Bidirectional Decoding) 등
   │
   ├─ 시간 일정을 행동 위치마다 다르게: Diffusion Forcing (Chen 외 2024, 토큰별 독립 노이즈 수준)
   │      └─ FASTER: 독립 샘플링이 아니라 hit time 하나로 파라미터화한 결정적 일정 + 혼합 학습
   │
   └─ 한 단계 정책으로 가속: 증류(Consistency/Progressive), 직접 1단계 학습(Shortcut, MeanFlow), 스트리밍 정책
          └─ FASTER: 구조 변경 없이 첫 행동만 1단계, 나머지는 반복 (부록 A)
```

**FASTER가 새로 한 것(저자 서술, 부록 A).** 첫 행동의 TTFA에 초점을 둔 "반응" 정의, 위치별 hit time 일정(HAS), 혼합 일정 미세조정, 완성 즉시 전송하는 스트리밍과 조기 종료의 조합입니다. 모델 구조는 그대로 두는 점(새 파라미터 없음)이 증류·직접 1단계 방법과의 차이라고 설명합니다.

## 2. 구성 요소별 출처와 가까운 대안

| 구성 요소 | 출처 | FASTER에서의 역할, 차이 |
|---|---|---|
| 조건부 흐름 정합, 최적수송 보간 | Lipman 외 2023, Liu 외 2023 | 식 (1)–(2), 기본 틀 |
| 곧음 지표 S(A) | Liu 외 2023 (Rectified Flow) | 행동 위치별로 그려 앞쪽이 곧다는 근거(그림 3) |
| 위치별 시간 벡터 | Diffusion Forcing (Chen 외 2024) | 아이디어 차용. 독립 샘플링 대신 결정적 hit time(식 5–6) |
| 접두 조건화(행동 조건화) | Training-time RTC (Black 외) | 접두의 τ = 0과 손실 마스크, d ~ U{0, d_max} (부록 D.1). 기준선이자 구성 요소 |
| 비동기 클라이언트 | SmolVLA, RTC | d, s 정의와 s_min (표 1) |
| TTFA | LLM의 TTFT | 지표 이름 차용 |
| 스트리밍 전송 | 스트리밍 정책(Streaming Diffusion Policy 등) | 관측을 매 단계 갱신하는 방식과 달리 VLM을 청크당 한 번만 돌림 (부록 A) |
| 서빙 구조 | openpi의 websocket 서버 | 부분 응답(`partial`)과 최종 응답(`final`)을 보내도록 확장 (`04` D11) |

가까운 대안과의 비교(저자 관점이 아니라 이 분석의 판단):

| 방법 | 지연 감소의 출처 | 모델 변경 | 비고 |
|---|---|---|---|
| 상수 일정, N을 줄임 | 샘플링 단계 감소 | 없음 | 모든 행동의 품질이 함께 떨어짐. 토이 K1에서 뒤쪽 다봉성이 무너짐(`03` §7) |
| 증류 / 일관성 모델 | 1단계 모델 | 추가 학습 단계 | 학습 비용 증가 |
| Training-time RTC | 접두 조건화(지연을 가림) | 없음 | TTFA는 줄이지 않음. FASTER의 기준선 |
| VLASH | 상태 입력을 실행 시점으로 | 없음 | 환경 변화는 예측하지 않음 |
| FASTER | 첫 행동 1단계 + 조기 종료 | 시간 조건화가 위치별(파라미터 수는 같음, `04` D5) | 첫 행동은 조건부 평균 쪽으로 기운 1단계 예측 |

## 4. GitHub와 코드 자료 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 푸시 | 비고 |
|---|---|---|---|---|
| **공식 코드** | https://github.com/hku-sail/FASTER | Apache-2.0 | 별 170, 포크 12 / 2026-10-07 | `repo/` 얕은 clone, `17b02d43dd66dc7aff374c55994800882fb5fac0`(2026-10-07). openpi(JAX) 기반. π0.5 + HAS, Training-time RTC 비공식 구현, LIBERO·CALVIN 평가. 열린 이슈 1건 |
| 프로젝트 페이지 | https://hku-sail.github.io/FASTER/ | 페이지 하단에 CC BY-SA 4.0(템플릿 표기) | - | 논문 첫 쪽의 주소 innovator-zero.github.io/FASTER는 2026-12-05 기준 확인하지 못했습니다 |
| HF 체크포인트 | huggingface.co/yxlu0/pi05_faster_libero | 표기 없음 | 2026-11-26 수정 | LIBERO용 π0.5 + FASTER. 파일 합계 12.4 GB(API 메타데이터). 받지 않음. CALVIN과 Kinetix 체크포인트는 공개 목록에서 확인하지 못했습니다 |
| openpi | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | 별 약 14,900 / 2026-08-24 | FASTER의 기반. 비교 기준 main `215abfb` |
| 클라이언트 | https://github.com/innovator-zero/piper-aio | MIT | 별 64 / 2026-10-25 | AgileX Piper 데이터 수집, LeRobot 변환, 추론 클라이언트(`inference/infer_async.py` 등). 정적으로 읽음(`04` D11) |
| real-time-chunking-kinetix | https://github.com/Physical-Intelligence/real-time-chunking-kinetix | MIT | 별 645 / 2025-12-08 | Kinetix 벤치마크(RTC). FASTER의 Kinetix 코드는 저장소에 없음 |
| X-VLA | https://github.com/2toinf/X-VLA | Apache-2.0 | 별 765 / 2026-10-20 | 논문의 X-VLA 실험 기반. FASTER 저장소에는 X-VLA 코드가 없음 |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | 별 약 2,600 / 2025-03-15 | 서브모듈(`third_party/libero`), 받지 않음 |
| CALVIN | https://github.com/mees/calvin | MIT | 별 약 1,000 / 2025-09-08 | 평가 환경 |

- 저장소 이름은 논문과 README 일부에서 `innovator-zero/FASTER`로 적혀 있고 현재 `hku-sail/FASTER`로 안내됩니다.
- 공식 저장소에 가중치(체크포인트)는 들어 있지 않고, 실로봇(AgileX) 데이터와 가중치도 없습니다.

## 5. 학회 확인

- NeurIPS 2026 poster, main track: neurips.cc 공식 목록(`neurips.cc/virtual/2026/poster/156001`)에서 제목이 확인됩니다(2026-12-05). 저장소 README에 "accepted to NeurIPS 2026"(2026-09-25)이 있습니다.
