# 02. 선행 연구, 구성 요소, 관련 자료 (Reset Dependence Is Embodied)

## 1. 계보: 이 논문은 무엇 위에 서 있나

이 논문은 새 알고리즘이 아니라 **평가 규약을 변수로 만든 실험 연구**입니다. 세 갈래의 선행 연구를 잇습니다(논문 2절).

| 갈래 | 대표 선행 (논문 인용) | 이 논문이 가져온 것 | 이 논문이 더한 것 |
|---|---|---|---|
| 형태 공동설계 | Sims 1994, DERL(Gupta 외 2021b), Evolution Gym(Bhatia 외 2021), BodyGen(Lu 외 2025), 임베디먼트 스케일링(Ai 외 2025) | UNIMAL 설계 공간과 DERL이 진화시킨 몸, MetaMorph의 UNIMAL-100 훈련 집합 | 같은 몸에 훈련 규약만 바꿔 순위가 바뀌는지 시험 |
| RL의 종료와 평가 민감성 | Pardo 외 2018(시간 제한의 비마르코프 편향), Henderson 외 2018, Engstrom 외 2020, Agarwal 외 2021, Adkins 외 2024 | "구현 세부가 결과를 바꾼다"는 문제의식, 하이퍼파라미터 민감도를 평가 축으로 둔 발상 | 종료 규칙을 몸 순위에 대한 벤치마크 변수로 둠 |
| reset-free / 자율 RL | Eysenbach 외 2018, Sharma 외 2022, Patil 외 2024, Yang 외 2025 | 리셋이 비싼 로봇이라는 동기 | 고정된 한 몸이 아니라 몸 집단 100개에서 리셋 규칙 효과를 측정 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 몸 100개 | MetaMorph UNIMAL-100 훈련 집합(Gupta 외 2022) ← DERL 진화(Gupta 외 2021b) | 업스트림 저장소에 라이선스가 없어 이 논문의 저장소는 몸 파일을 재배포하지 않고 해시 검사하는 내려받기 스크립트만 둠(부록 B.1) |
| 환경, 보상 | DERL의 UNIMAL 환경(전진 속도 − 0.001·‖a‖², 생존 보너스 없음)을 MJX로 이식 | Standard 규칙(τ = 0.20)은 "훈련 코드를 가져온 locomotion 환경"의 규칙(부록 C) |
| Strict 규칙 | DERL의 비율 0.5 | DERL은 z0 − 0.2 m에 적용해 컷오프가 0.1 m 낮고 시간 제한에서 부트스트랩함(3.2절, 표 5) |
| 훈련기 | 자체 JAX PPO(MJX), 하이퍼파라미터는 SB3 기본값 기반(저장소 주석 "matching SB3 defaults") | 공식 코드 정적 읽기에서 확인(`04` D1) |
| SAC | Brax 구현 | 하이퍼파라미터는 논문 본문에 없음(`04` D9) |
| 통계 | 몸 단위 순열 검정, 군집 Wald, 혼합효과, 몸 부트스트랩, Spearman–Brown 기준 | 시드 잡음 기준과 초과 불일치 D는 이 논문이 정의한 지표(부록 L.1) |
| 레코드와 재계산 스크립트 | Croissant 1.1 메타데이터, 시드 고정 CPU 스크립트 | 2,401개 값을 몇 분에 다시 계산한다고 서술(5절) |

## 4. GitHub와 자료 표 (확인 2026-12-05)

| 자료 | 링크 | 라이선스 | 별 / 마지막 활동 | 비고 |
|---|---|---|---|---|
| **공식 코드와 기록** | https://github.com/kevinxqiu/reset-dependence | MIT (코드), CC BY 4.0 (기록) | 별 0, 포크 0, 커밋 6개, 최신 `66dbc847c23c38fb73b858936d6cd74e4b563983` (2026-11-27), 생성 2026-10-31 | `repo/`에 얕은 복제, 정적 읽기만. 저장소 크기 약 7.2 MB |
| 기록 릴리스 v1.1.2 | https://github.com/kevinxqiu/reset-dependence/releases/tag/v1.1.2 | CC BY 4.0 | 게시 2026-10-31 | 자산 크기(API 메타데이터): `runs.zip` 2.36 MB, `logs.zip` 9.67 MB, `panels.zip` 1.12 MB, `croissant.json` 0.14 MB. 이 분석에서는 받지 않음 |
| 프로젝트 페이지 | https://reset-dependence.github.io | - | - | 요약, 그림 2·3·13 설명, 코드 링크. 논문에 없는 결과는 없음 |
| 프로젝트 페이지 저장소 | https://github.com/reset-dependence/reset-dependence.github.io | 라이선스 파일 없음 (API license: null) | 별 0, 최신 푸시 2026-11-27 | 페이지 소스. 읽기만 함 |
| 논문 페이지 (neurips.cc) | https://neurips.cc/virtual/2026/poster/138928 | - | - | 포스터, Evaluations & Datasets |
| UNIMAL 몸 100개 | MetaMorph README가 링크한 아카이브 | 업스트림에 라이선스 없음 | - | 저장소는 `scripts/fetch_unimal_assets.py`로 내려받고 `assets/unimals_100/SHA256SUMS`로 검사. 이 분석에서는 받지 않음 |
| 학습 의존성 | `requirements-training.txt` (JAX 0.9.2 CUDA 12, MuJoCo MJX 3.6.0, Brax 0.14.2) | - | - | 이 분석에서는 설치하지 않음 |

저장소 이름과 제목으로 GitHub를 검색했을 때(2026-12-05) 위 두 저장소 외의 관련 저장소는 나오지 않았습니다.
