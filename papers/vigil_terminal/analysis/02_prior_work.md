# 02. 선행연구, 구성 요소의 출처, 관련 자료

## 1. 선행연구 계보

논문이 스스로 놓는 계보(§1, §2, 표 1)입니다. 인용 번호는 논문 참고문헌 번호입니다.

| 줄기 | 대표 연구 | VIGIL이 이어받은 것 | VIGIL이 다르다고 주장하는 점 |
|---|---|---|---|
| 가정 환경 지시 따르기 | ALFRED [5], ALFWorld [14], TEACh [17], ReALFRED [18], BEHAVIOR-1K [16] | 장기 과제를 종료 성공으로 평가 | 종료 성공은 평가자 쪽 술어이고, 에이전트가 낸 판단을 따로 채점하지 않음 |
| 계획기·탐색 벤치마크 | LoTa-Bench [6], GOAT-Bench [7], VLMbench [15] | stop 행동을 둔 평가 | stop은 제어 원시 동작으로 성공에 흡수됨 |
| 기술별 진단 | EmbodiedBench [4], Embodied Agent Interface [8], EmbodiedEval [9], NativeEmbodied [10] | 지각, 이동, 조작별 점수와 "네이티브" 기술 호출 인터페이스 | 보고를 독립 채점하는 열(Decoupled: Task+Report)과 피드백 없음 열은 VIGIL만 표시 |
| 언어 모델의 자기 평가와 도움 요청 | Kadavath 외 [11], KnowNo [12], Inner Monologue [13] | "아는 것을 아는가" 문제 의식 | 잠재 확신이 아니라, 종료 시 낸 보고가 숨은 상태와 맞는지를 확인 |
| 공간 믿음 | Theory of Space [1], CubeBench [2], SpatialVLM [19] 등 | 부분 관측 상호작용에서 표상을 갱신 | 목표는 탐색 중 공간 믿음이 아니라 종료 시점 과제 상태 판단 |

참고: 위 표의 "차이" 열은 논문의 서술을 정리한 것이며, 표 1의 열 선택은 저자가 했습니다. 이 저장소에서 같은 질문을 다른 방식으로 다룬 연구는 §3입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 시뮬레이터 | AI2-THOR [30], ProcTHOR [31] | 실행 파일과 자산은 별도 설치(저장소 `NOTICE`) |
| 네이티브 제어 계약 | EmbodiedBench [4], NativeEmbodied [10]의 대화 기반 네이티브 제어 | 논문 §3.2가 명시 |
| 에피소드 생성 | LLM 후보 → 시뮬레이터 검증 → 사람 검토 | 부록 E.1. 사용한 LLM과 검토 표본 크기는 논문에 없음 |
| 모델 서빙 | vLLM 기본 파라미터 | 부록 K.1. 온도와 최대 토큰은 논문에 없음(`04` D8) |
| 평가 모델 | Gemini 3.1 Pro [32], Doubao-Seed-1.8 [33], GPT-5.4 [34], Claude-Sonnet-4 [35], Qwen3.x [36–38, 44], InternVL3.5 [39], MiMo-Embodied [40], Kimi-VL [41], RoboBrain2.5 [42], RynnBrain [43] | 부록 F, G |
| 단위 지표 | W, B, Δ, FR, NR, IL | 새로 정의한 것. 같은 이름의 지표는 선행 벤치마크에 없음 |

## 4. GitHub와 코드 자료 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 활동 | 비고 |
|---|---|---|---|---|
| **공식 코드 (VIGIL)** | https://github.com/xpeng-robotics/VIGIL | Apache-2.0 | 별 6, 포크 1, 커밋 하나 `a68cc89f1fb79850e478880eafaba4d466cfa07c` (2026-11-06) | `repo/` 얕은 clone, 정적 읽기만. 약 150 MB. 에피소드 1,000개와 장면 JSON 456개 포함, 모델 가중치와 시뮬레이터 실행 파일은 없음 |
| 프로젝트 페이지 | https://xpeng-robotics.github.io/vigil/ | - | - | 리더보드, 사례 롤아웃, 과제 설명. 본문에서 읽은 수치(FR 69.9%, W 25.2% 등)는 논문과 같고, "확장 리더보드"를 따로 둔다고 적음(리더보드 값은 대조하지 않음) |
| NeurIPS 2026 포스터 페이지 | https://neurips.cc/virtual/2026/poster/152489 | - | - | 공식 목록 항목(포스터, 메인 트랙) |
| 실험용 원본 저장소 | 저장소 문서가 가리키는 별도 저장소 | - | - | 2026-12-05에 확인하지 못함 |
| AI2-THOR | https://github.com/allenai/ai2thor | Apache-2.0 | 별 1,837 / 2025-11-04 | 실행 파일은 첫 실행에 내려받음(`~/.ai2thor`) |
| ProcTHOR, ProcTHOR-10K | https://github.com/allenai/procthor, https://github.com/allenai/procthor-10k | Apache-2.0 | 별 488, 138 / 2023-04, 2022-12 | 집 사양 456개가 저장소에 포함(출처 표기 파일 동봉) |
| EmbodiedBench | https://github.com/EmbodiedBench/EmbodiedBench | GitHub 라이선스 표시 없음 | 별 367 / 2026-05-30 | 비교 대상 [4] |
| Embodied Agent Interface | https://github.com/embodied-agent-interface/embodied-agent-interface | MIT | 별 306 / 2025-03-06 | 비교 대상 [8] |

가중치, 시뮬레이터 실행 파일, 데이터셋은 내려받지 않았습니다. 저장소의 `data/`(약 45 MB)는 clone에 들어 있습니다.

## 5. 라이선스와 권리

- **논문:** arXiv 라이선스는 non-exclusive distribution입니다(abs 페이지의 라이선스 링크 `arxiv.org/licenses/nonexclusive-distrib/1.0/`, 2026-12-05 확인). CC BY가 아닙니다. 논문 그림은 개인용 자료에만 쓰고, 공개 자료는 우리가 그린 그래프만 씁니다.
- **원문 PDF:** 첫 쪽과 마지막 쪽에서 ©, copyright, All rights reserved 문구를 찾지 못했습니다. 머리글에 회사 로고(XPENG ROBOTICS)가 있습니다.
- **코드와 과제 정의, 주석:** Apache-2.0(`LICENSE`, `NOTICE`). 시뮬레이터, 장면, 모델 자산은 각각의 원래 조건을 유지합니다(`licenses/THIRD_PARTY_NOTICES.md`).
