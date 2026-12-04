# 02. 선행연구, 코드, 가까운 대안 (FAVLA)

## 1. 선행연구 계보

논문이 쓰는 갈래는 셋입니다(2절). 아래 번호는 논문 참고문헌 번호입니다.

| 갈래 | 대표 | FAVLA가 가져온 것 |
|---|---|---|
| 흐름 매칭 VLA | π0 [3], π0.5 [2], FAST [16] | 전체 골격(VLM + AE, 플로 매칭, LoRA, 청크 32) |
| 계층·느림-빠름 VLA와 정책 | Fast-in-Slow [5], HiRT [23], DiffusionVLA [19], Reactive Diffusion Policy [20], ImplicitRDP [6] | 느린 의미 추론과 빠른 반응 제어를 나누는 발상. RDP는 확산 정책에서 느린 단계와 빠른 단계를 나눈 선행 |
| 힘·촉각 인지 VLA와 정책 | ForceVLA [21], TA-VLA [25], OmniVTLA [7], VLA-Touch [1], Tactile-VLA [12], 3D-ViTac [11], FoAR [9], ForceMimic [15] | 비교 대상(ForceVLA, TA-VLA)과 힘 예측 보조 목표(TA-VLA의 미래 토크 예측) |

논문의 자리매김(2절 끝): 기존 힘 인지 모델은 모든 양식을 같은 주파수에 맞추고(같은 주기 가정), 힘 반영 방식도 전문가 라우팅(ForceVLA), 행동 디코더의 토크 조건화(TA-VLA), 예측 힘 기반 시각-촉각 융합 [14]에 그쳤다고 봅니다. FAVLA는 "AE 안의 층별 힘 융합"과 "예측 변동에 따른 AE 빈도 조절"을 내세웁니다.

## 2. 구성 요소별 출처와 가까운 대안

| 구성 요소 | 논문이 밝힌 출처 | 가까운 대안(이 논문이 비교하지 않은 것 포함) |
|---|---|---|
| VLM + AE, 플로 매칭, 10 디노이징 스텝 | π0 [3] | 같은 골격의 π0.5 [2] |
| 힘 이력/최신 힘 인코더 (TCN, 토큰 4개) | 출처 표기 없음(일반적 TCN) | 힘을 선형 투영해 토큰화(ForceVLA), 토크 토큰을 AE에 연결(TA-VLA) |
| 미래 힘 평균·분산 예측 헤드 | 학습 가능 토큰은 VLA-Adapter [18], 미래 힘 예측 목표는 TA-VLA [25] | TA-VLA의 토크 예측(평균 중심). 분산을 쓰는 점이 다름 |
| AE 실행 횟수를 예측 변동으로 조절 (식 4) | 느림-빠름 발상은 [5, 20, 6]. 스케줄 규칙 자체는 출처 없음 | 비동기·실시간 추론 계열(VLASH 등)은 힘을 조건으로 쓰지 않고 지연을 숨기는 쪽 |
| 같은 노이즈 고정 + 시간 앙상블 | 시간 앙상블은 ACT [26]. 노이즈 고정은 출처 없음 | 청크 간 일관성 기법 일반 |
| 힘 기반 층별 게이트 융합 (FGDF) | 단계 기반 동적 융합은 Play to the Score [8]에 가까움. 층별 게이트 자체는 출처 없음 | ForceVLA의 MoE 라우팅(토큰 단위), 단순 연결 |
| 변동 라벨(식 2)과 EMA, tanh 정규화 | 출처 없음 | 힘 변화율·임팩트 검출 규칙 |

해석(분석자 추정): FAMI의 새로움은 "AE를 VLM 주기 안에서 여러 번 돌리는" 구조와 "예측한 미래 변동으로 횟수를 정하는" 규칙의 결합입니다. 둘 다 개별로는 선행(RDP의 느림-빠름, TA-VLA의 힘 예측)에 가깝습니다. 결합의 이득은 논문의 절제(표 3, 표 7)로만 볼 수 있고, 그 증거의 강도는 `03` §5에 있습니다.

## 4. GitHub와 프로젝트 표 (2026-12-05 확인)

| 대상 | 관계 | 라이선스 | 별 / 마지막 push | 상태 |
|---|---|---|---|---|
| FAVLA 공식 코드 | 논문 방법 구현 | - | - | **확인하지 못함.** 프로젝트 페이지에 "Code · Coming soon", GitHub 검색에서 후보 없음, 체크리스트 5번 "[No], 프로젝트 웹사이트에 공개할 계획" |
| [nmll/favla_project](https://github.com/nmll/favla_project) | 프로젝트 페이지 소스(HTML, 영상). 논문 제목과 저자 목록이 같고 NeurIPS 공식 목록이 이 페이지를 가리킴 | 표기 없음 | 0 / 2026-11-05 | 커밋 `1458df32412a2127c84f75970f0d21c9e87f027a`. 페이지 HTML만 읽음(코드 아님) |
| [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | 기반 π0의 공식 구현(JAX) | Apache-2.0 | 14,855 / 2026-08-24 | 읽지 않음. FAVLA가 얹을 골격 |
| [ft-robotic/ForceVLA](https://github.com/ft-robotic/ForceVLA) | 기준선 ForceVLA 공식 코드 | Apache-2.0 | 121 / 2026-01-27 | 읽지 않음(저장소 내 분석 참조) |
| [ZZongzheng0918/TA-VLA](https://github.com/ZZongzheng0918/TA-VLA) | 기준선 TA-VLA 공식 코드 | Apache-2.0 | 127 / 2025-10-25 | 읽지 않음 |
| [OpenHelix-Team/VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter) | 학습 가능 토큰으로 문맥을 모으는 방식의 출처 [18] | MIT | 2,353 / 2026-03-19 | 읽지 않음 |
| [xiaoxiaoxh/reactive_diffusion_policy](https://github.com/xiaoxiaoxh/reactive_diffusion_policy) | 느림-빠름 구조의 원형 [20] | 표기 없음(NOASSERTION) | 401 / 2026-04-12 | 읽지 않음 |
| [Chen-Wendi/ImplicitRDP](https://github.com/Chen-Wendi/ImplicitRDP) | 시각-힘 확산 정책 [6] | 표기 없음(NOASSERTION) | 63 / 2026-11-06 | 읽지 않음 |
| [huggingface/lerobot](https://github.com/huggingface/lerobot) | 데이터 형식(LeRobot v2.1, 부록 A.2) | Apache-2.0 | 29,241 / 2026-12-04 | 읽지 않음 |

별과 날짜는 `gh api`로 읽은 값입니다. 공식 코드가 없어서 복제하지 않았고, 논문과 코드 대조(D 항목)는 하지 않았습니다. 대신 `04`에서 주장 판정을 했습니다.
