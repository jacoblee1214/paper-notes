# 02. 선행 연구, 대안, 코드 저장소

## 1. 계보와 구성 요소별 출처

논문(arXiv v4)의 참고문헌 번호로 정리했습니다.

| 구성 요소 | 논문이 기대는 출처 | 이 논문이 한 일 |
|---|---|---|
| 쿨롱–점성 마찰, MuJoCo·Isaac Gym의 기본값 | Coulomb 1785 [11], Pennestrì 외 2016 [12], MuJoCo [2], Isaac Gym [3] | 마찰을 "토크 예산"으로 다시 쓰고(식 3) 한 스텝 정지 토크를 예산으로 자름(식 4, 5) |
| Stribeck 효과 (정지 때 높고 움직이면 낮은 마찰) | Al-Bender & Swevers 2008 [10], Pennestrì 외 [12] | 지수 감쇠 `e^{-|θ̇/vs|^α}` 형태(식 6). Dynamixel에 쓴 사례는 Dynaban [6] |
| 부하 의존 정지 마찰 | Bittencourt & Gunnarsson 2012 [13] | 기어 부하를 `|τm − τe|`로 두고 선형 계수 Kl(식 7) |
| Stribeck + 부하 결합 | Mori & Venture 2023 [20], [13] | 식 8 (M4) |
| 방향성 효율, 자기잠금 | Wang & Kim, ICRA 2015 [21] | 모터 쪽 계수와 외력 쪽 계수를 나눔(식 9) |
| 하모닉 드라이브의 이차 부하 의존 | Wilfrido 외 2021 [18] | 식 10 (M6) |
| 구동/역구동 도표 | [18], Zhu 외 2019 [19] | 시험대 실측과 모델 영역 그림(그림 2–4) |
| DC 모터 방정식, drive/brake | Lynch & Park [17], Sihite 외 2019 [22] (drive/coast) | 식 12–15 |
| 최적화 | CMA-ES [23], optuna [24] | 식별 비용을 위치 MAE로 둠 |
| 비교한 이전 작업 | Masuda & Takahashi 2023 [7]: 기어 구동 휴머노이드의 개선 마찰 모델 | v2부터 서론에 언급. "개별 기여를 정량화하지 않는다"는 이유만 제시하고 실험 비교는 없음 |

- 인용 표기 하나: [8] "Learning agile and dynamic motor skills for legged robots"(Sci. Robotics 4(26), 2019)의 저자를 논문은 "J. Lee, A. Dosovitskiy, et al."로 적습니다. 이 논문을 통상 인용하는 제1저자 표기와 다르게 보이므로 인용을 옮길 때는 원 서지를 다시 확인하세요(저자 확인 필요).

## 2. 가까운 대안

| 방식 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 신경망 액추에이터 모델 (위치 오차·속도 이력 → 토크) | [8] | 해석 가능성과 외삽이 약하고 데이터가 많이 필요. 논문은 "식별된 모델과의 비교 부족"이라고만 평하고 직접 비교하지 않음 |
| 변환기로 시뮬레이션 위치를 보정 | Serifi 외 2023 [9] | 같은 이유로 물리적 해석을 주지 못한다고 평함 |
| 기본 PD + 관절 감쇠·마찰손실을 식별 | MuJoCo, Isaac의 표준 흐름 | 이 논문의 M1이 이 방식 |
| 마찰 보정 항을 정책에 학습시키는 방식(도메인 무작위화) | 일반적인 sim-to-real | 마찰 범위를 무작위화하되 구조는 M1. 이 논문은 구조 자체를 확장 |
| 시뮬레이터 밖에서 잔차 토크를 보정 | 이 저장소의 분석 폴더(§3) | 이 논문이 정한 "예산" 구조 위에 학습 잔차를 얹을 수 있는지가 쟁점 |

## 4. GitHub와 프로젝트 페이지 (2026-12-17 확인)

| 저장소 | 관계 | 라이선스 | 별 | 마지막 push | 대조 기준 |
|---|---|---|---|---|---|
| [Rhoban/bam](https://github.com/Rhoban/bam) | 공식 코드(논문 §VII가 가리키는 주소). Python, `better-actuator-models` | Apache-2.0 | 666 | 2026-12-10 | 커밋 `a3d02daa3d97c0af5736bc9f47b3209537db7141` (main, v1.2.0 이후), 얕은 복제 정적 읽기만 |
| [bam.readthedocs.io](https://bam.readthedocs.io/) | 문서(프로젝트 페이지 역할). 이론, 식별 절차, 사용법 | — | — | 저장소 `docs/`와 같은 내용을 읽음 |
| [MarcDcls/microban](https://github.com/MarcDcls/microban) | 30 cm 휴머노이드(Dynamixel 19개). BAM의 MuJoCo 사용 예 | NOASSERTION | 767 | 2026-11-01 | 읽지 않음 |
| [MarcDcls/mjlab_microban](https://github.com/MarcDcls/mjlab_microban) | mjlab에서 보행 학습하는 환경. BAM의 GPU 사용 예 | Apache-2.0 | 61 | 2026-07-19 | 읽지 않음 |
| [mujocolab/mjlab](https://github.com/mujocolab/mjlab) | BAM의 GPU 경로가 기대는 프레임워크(MuJoCo Warp, Isaac Lab API) | Apache-2.0 | 3556 | 2026-12-06 | 읽지 않음 |
| [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp) | MuJoCo의 GPU 판(Warp) | Apache-2.0 | 1711 | 2026-12-16 | 읽지 않음 |
| 포크 (`mangdangroboticsclub/bam`, `T-K-233/bam`) | 새 모터(MD-300-150, STS3215 12V) 데이터와 파라미터를 공개 저장소로 보낸 곳 | Apache-2.0 | 1 / 0 | 2026-12-11 / 12-08 | 읽지 않음 |

- 원시 식별 데이터: 문서가 안내하는 공개 데이터 묶음의 크기만 메타데이터로 확인했습니다. MX-64 약 10.9 MB, MX-106 약 13.8 MB, XL-320 약 7.4 MB, XL-330 약 7.1 MB, STS3215 약 5.1 MB(합계 약 44 MB). 논문의 eRob80 식별 데이터와 2R 팔 로그는 이 목록에서 확인하지 못했습니다(2026-12-17 기준). 받지 않았습니다.
- 데모 영상(논문 각주 1): youtu.be/5XPEEKDnQEM.
- 릴리스: v1.0.0(2026-06-30), v1.0.1(06-30), v1.0.2(07-16), v1.0.3(10-28), v1.0.4(12-09), v1.1.0(12-09), v1.2.0(12-10). 논문 발표(2025-05)와 v4(2025-11) 사이에는 릴리스가 없고, 그 시기의 저장소는 `2R/`(2R 팔 실험)과 최상위 `params/`를 가진 구조였습니다.

## 5. 시간선: 논문에 있는 것과 나중에 생긴 것

공식 저장소 커밋 600개의 시기별 분포는 2024-04에 117개, 2024-10에 26개, 2025-02/03에 26개, 2026-06/07에 122개, 2026-12에 76개입니다.

| 시기 | 사건 | 논문과의 관계 |
|---|---|---|
| 2024-03-26 | 저장소 시작(`dynamixel_identification`), 2024-04에 모델 M1–M6와 식별 스크립트 구축 | 논문 본문의 모델, 식별 파이프라인 |
| 2024-07 | 2R 팔 MuJoCo, eRob 2R 추가 | §VI-B |
| 2024-08-27 | 이름을 `rham`에서 `bam`으로 변경 | — |
| 2024-10-09~11 | 저장소 정리, arXiv v1 | 논문 v1 |
| 2025-02 | 벡터화, `q_offset`을 모델로 이동 | 논문 밖 (식별 파라미터가 늘어남) |
| 2025-03 | 액추에이터를 하위 폴더로 정리, `to_mujoco`(M1 근사 변환), `MujocoController` 설정 파일 | 논문 §IV-E를 코드로 일반화 |
| 2025-06-24 | "Fixing 2R simulation" | 2R 시뮬레이션 수정(v3 이전) |
| 2025-11-03 | 라이선스(Apache-2.0)와 인용 추가 (`3840e433`) | v4 직전 상태. 이 시점의 `params/`는 지금 번들 파일과 24개 모두 같음 |
| 2026-03~06 | XL-320, XL330 추가, 전류 제어 액추에이터, mjlab 클래스, `2R/` 삭제(2026-05-20) | 논문 밖 |
| 2026-06-22 | `params/`를 `bam/params/`로 이동해 패키지에 포함, `load_model(motor_name=...)` | 논문 밖 (사용성) |
| 2026-07 | `dtheta_stribeck`, `alpha` 범위 축소, 명령 지연 `command_delay`, 전압 강하, 전류 제한 모델, 토치 벡터화 | 논문 밖 |
| 2026-12-09~10 | v1.1.0, v1.2.0. M6 이차 항 문서화(논문과 다름), 테스트 골든 롤아웃, Feetech/Waveshare/MangDang 액추에이터 | 논문 밖. M6 정의 차이는 `04` D2 |

- 논문에 있는 것: 모델 M1–M6의 식, 알고리즘 1, DC 모터 식 두 가지, 식별 절차와 MAE 비용, 네 모터의 식별 결과.
- 나중에 생긴 것: 모터 6종(XL-320, XL-330, Feetech STS3215 두 전압, Waveshare ST3025, MangDang MD-300-150), MuJoCo Warp/mjlab 경로(GPU, 텐서), 명령 지연, 전원 전압 강하, 전류 제한, 가속도 프로필(STS3215), 테스트 스위트.
