# 02. 선행연구와 관련 자료: TUD

## 1. 계보

논문이 스스로 자리매김한 계보(§1, 부록 A, 참고문헌 번호는 논문 기준)를 따라 정리했습니다.

**단일 시스템 VLA → 이중 시스템 VLA**

- 단일 시스템 VLA(OpenVLA [5], π0 [6], OpenVLA-OFT [7], UniVLA [8], SmolVLA [9])는 VLM을 매 제어 단계(또는 청크 단위)마다 돌려 처리량이 제한됩니다(§1).
- 이중 시스템은 느린 VLM 생성자(System 2)와 빠른 행동 전문가(System 1)를 나눕니다(HiRT [11], 잠재 코드 [12], RoboDual [10], OpenHelix [13], Fast-in-Slow [14], ChatVLA-2 [15]; 심리학적 동기는 Kahneman [16]). 부록 A는 동기식(System 2를 매 단계의 조건으로 씀)과 비동기식(System 2를 낮은 고정 빈도로 돌림)으로 나눕니다. 모두 호출 간격 Δ를 오프라인에서 하나로 고정합니다.

**호출 시점을 바꾸려는 앞선 시도**

| 방법 | 호출을 정하는 방식 | TUD와의 차이 (논문 서술) |
|---|---|---|
| OneTwoVLA [17] | 추론/행동 모드를 바꾸는 결정 토큰을 학습, 수동으로 단계 경계를 라벨링 | 수동 라벨이 필요해 확장·전이 한계(§1, 부록 A) |
| CLOVER [103] | 생성된 하위 목표 영상과의 지각 거리로 시각 플래너를 다시 호출 | 전용 영상 확산 하위 목표 생성기가 필요(부록 A) |
| AAC [23] | 여러 표본 청크의 행동 엔트로피로 한 번에 실행할 청크 길이를 조절 | 호출 빈도가 아니라 청크 길이를 조절. 표본 20개 필요(부록 A, F.2) |

**불확실도 추정** (부록 A, F.2): DAgger 계열의 앙상블 분산 [108, 109], MC-dropout [110], 확산 손실 비교 [19]는 보조 학습 파이프라인, 다중 모델, 반복 확률적 순전파가 필요하다는 것이 논문의 대비입니다. TUD의 비교 대상 신호는 Diff-DAgger [19], BayesDiff [20], MC-AleaUQ [21], GenUQ [22], AAC 엔트로피 [23], 시각 특징 코사인 거리(Visual)입니다.

**효율 VLA의 다른 축** (부록 A): 토큰 압축·가지치기 [27–32], KV 캐싱 [33, 34], 양자화 [35, 36], 추론 압축. 논문은 이를 호출 시점 문제와 직교한다고 둡니다.

## 2. 구성 요소별 출처와 가까운 대안

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 흐름 매칭 정책, 행동 전문가, PaliGemma, 청크 50 | π0 [6], PaliGemma [3] | 백본 초기화에 π0 공개 체크포인트 사용 |
| Q-Former 브리지 | BLIP-2 [24] | 질의 8개가 현재·캐시 SigLIP 특징에 교차 주의. 논문의 새 부품은 이 연결 방식 |
| SigLIP | [25] | 현재 프레임 재인코딩 + 캐시 특징 |
| 호출/건너뛰기 정식화(식 1) | 일반적인 비용-성능 정식화 | 고정 간격은 특수한 경우 |
| 예측 분산 신호(식 5) | 앙상블/MC 분산 계열의 변형 | 모델 앙상블 대신 서로 다른 시각의 재예측을 표본으로 씀 |
| 립시츠 경계(명제 1) | 표준 부등식 | 증명은 표본 표준편차와 삼각 부등식(부록 B) |
| 온라인 백분위 임계값 | 일반 기법 | 스위트별 FIFO 128 |
| 벤치마크 | VLA-Arena [18], CALVIN [1] | VLA-Arena 공식 코드(PKU-Alignment/VLA-Arena)를 번들 |

**가까운 대안**(논문 밖의 아이디어, 비교는 하지 않았습니다): 정책 출력이 아닌 관측의 변화(시각 특징 거리)로 정하는 규칙(논문의 Visual 기준선), 생성자 호출 사이에 실행기를 두고 불일치를 모으는 비동기 설계, 청크 길이 적응(AAC).

## 4. GitHub와 코드 자료 (확인 2026-12-10)

| 저장소 | 관계 | 라이선스 | 별 / 마지막 푸시 | 기준 커밋 | 상태 |
|---|---|---|---|---|---|
| [hemin0806/TUD](https://github.com/hemin0806/TUD) | **공식 코드**(프로젝트 페이지의 Code 링크). VLA-Arena용 TUD 학습·평가·Pareto 그림 | Apache-2.0 | 0 / 2026-12-05 | `d60ddb9a44386b6de981169fface5addb693f95c` (2026-12-04) | 정적 읽기(`repo/`) |
| [tudneurips2026/tudneurips2026.github.io](https://github.com/tudneurips2026/tudneurips2026.github.io) | 프로젝트 페이지 소스(https://tudneurips2026.github.io/) | 표기 없음(페이지 하단은 템플릿의 CC BY-SA 4.0 표기) | 0 / 2026-12-06 | `a40e990…` | HTML만 읽음 |
| [PKU-Alignment/VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena) | 벤치마크. 공식 코드가 시뮬레이터 부분을 번들하고 자산은 고정 커밋 `52abcae`에서 받음 | Apache-2.0 | 224 / 2026-07-05 | `52abcaea39ce824e7e9352c08018c268c628aea1` | 번들만 읽음 |
| [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | π0 구현. 공식 코드가 번들(`vla_arena/models/openpi`) | Apache-2.0 | 14,902 / 2026-08-24 | (번들) | 번들만 읽음 |
| [OpenHelix-Team/OpenHelix](https://github.com/OpenHelix-Team/OpenHelix) | 기준선(CALVIN, 그림 1a, 9) | MIT | 401 / 2025-08-27 | - | 확인만 |
| [OpenDriveLab/RoboDual](https://github.com/OpenDriveLab/RoboDual) | 기준선(CALVIN, 그림 1b, 9) | Apache-2.0 | 109 / 2025-07-02 | - | 확인만 |
| [Fanqi-Lin/OneTwoVLA](https://github.com/Fanqi-Lin/OneTwoVLA) | 기준선(표 2) | MIT | 243 / 2025-05-30 | - | 확인만 |

- 체크포인트, 실로봇 데이터, 기준선 실행 코드는 공식 저장소에서 찾지 못했습니다(`04` §1).
- 프로젝트 페이지의 Code 링크가 위 공식 저장소를 가리킵니다.

## 5. 학회 확인

- 저자 arXiv 코멘트: "Accepted by NeurIPS 2026".
- 공식 목록: neurips.cc 2026 포스터 148902(NeurIPS 2026, poster, main track, 주제 Applications → Robotics). neurips.cc 공식 목록을 수집한 자료에서 제목으로 확인했습니다.
- 프로젝트 페이지도 "NeurIPS 2026"로 표기합니다.
- 결론: **NeurIPS 2026 포스터(neurips.cc 공식 목록)**.
