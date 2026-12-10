# 02. 선행연구와 코드 자료 (Why Latent Actions Fail, arXiv:2605.20223)

분석일 2026-12-10. 출처는 논문 참고문헌 번호 [n](`paper/paper.txt`의 참고문헌 목록)입니다.

## 1. 선행연구 계보

| 계보 | 논문 | 이 논문과의 관계 |
|---|---|---|
| 행동 없는 영상에서 잠재 행동 | Schmidt & Jiang 2024 [28] (LAPO), Bruce 외 2024 [6] (Genie), Ye 외 2025 [2] (LAPA), Chen 외 2024 [13] (IGOR) | LAM 학습(식 4–5)의 출발점. §5의 실용 LAM이 LAPO·Genie 방식의 VQ-VAE 구조를 따름(부록 D.1은 LAPO 구조) |
| 잠재 행동으로 VLA·세계모델 학습 | Bu 외 2025 [3] (UniVLA), Chen 외 2026 [4] (villa-X), Gao 외 2025 [7] (AdaWorld), Sun 외 2026 [17] (VLA-JEPA), Yang 외 2026 [18] (CoMo), Liu 외 2026 [25] (StaMo) | 응용 쪽. [17], [18]은 미래 누출이 실제 LAM에서 관찰된다는 근거로 인용(§4.2) |
| 잠재 행동이 무엇을 배우는가 (이론) | Zhang 외 2025 [8] (What do latent action models actually learn?, NeurIPS 2025), Misra 외 2024 [9] (영상에서 원리적 표현 학습) | 직접 확장 대상. [8]의 선형 LAM(PCA와의 관계)을 Ex-BMDP로 확장. 논문은 [8]이 외생 소음을 관측 전이의 가법 잔차로만 둔다고 설명(§2) |
| Ex-BMDP와 외생 필터링 | Efroni 외 2022 [14] (다단계 역동역학으로 외생 방해 제거), Lamb 외 2023 [15] (제어 내생 잠재 상태) | 모형화 도구. 내생 정책 가정 π(a\|o) = π(a\|s)와 상태 분해(식 2)의 출처 |
| 방해 요소 아래의 잠재 행동 | Nikulin 외 2025 [10] (LAOM, 소량 행동 지도), Bu 외 2026 [11] (LAOF, 광류 지도) | L_ξ-robust로 통합하는 대상(§4.5, 정의 4.6) |
| 다시점·언어·객체 보조 | Lee 외 2026 [5] (MVP-LAM, 교차 시점 재구성), UniVLA [3] (언어 기술) | L_X-exo의 이론 근거로 [5]를 연결(§4.4) |
| 표현 감도 | Oquab 외 2024 [23] (DINOv2), He 외 2022 [26] (MAE), Cui 외 2024 [31] (DynaMo), Kim 외 2025 [24] | 저감도 인코더 후보(§4.3, 부록 D.1의 `+f(·)`는 [31]의 EMA 인코더) |
| 평가·데이터 | Garrido 외 2026 [19] (야외 영상의 잠재 행동 세계모델, 교체 진단의 출처), Walke 외 2023 [20] (Bridge V2), Ji 외 2026 [21] (OXE-AugE), Stone 외 2021 [29] (Distracting Control Suite), Tunyasuvunakool 외 2020 [30] (dm_control) | 실험 도구(§4.2, §5, 부록 D) |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 논문 안의 위치 |
|---|---|---|
| 선형 LAM과 PCA 해석 | Zhang 외 2025 [8] | §3.3, §4.3 서두 |
| Ex-BMDP | Efroni 외 2022 [14], Lamb 외 2023 [15] | §3.1 |
| 행동 정보 지표(선형 탐침 NMSE, 상호정보 대리) | Alain & Bengio 2017 [16], Nikulin 외 [10], Lee 외 [5] | §4 서두 |
| ξ'-swap 누출 진단 | Garrido 외 2026 [19] | §4.2 |
| 쌍 관측용 데이터 | Ji 외 2026 [21] (OXE-AugE), Open X-Embodiment [22] | §4.2, 부록 D.2 |
| 교차 외생 재구성 | Lee 외 2026 [5] (MVP-LAM) | §4.4, 명제 4.5 |
| 외생에 강한 목표 | 행동 라벨 [10], 광류 [11], DPFlow [27] | §4.5, 부록 D.1 |
| 연속 제어 벤치마크 | Distracting Control Suite [29], dm_control [30], LAPO 구조 [28] | 부록 D.1 |
| 격자 세계 | Zhang 외 [8]에서 영감 | §5 |

## 4. GitHub와 코드 자료 (확인 2026-12-10)

| 자료 | 링크 | 라이선스 | 별 / 마지막 활동 | 비고 |
|---|---|---|---|---|
| **이 논문의 공식 코드** | 찾지 못함 | - | - | arXiv 초록·PDF·HTML(v4)에 코드 링크 없음. 저자 홈페이지(`jm-this.github.io`)의 논문 항목은 arXiv PDF 링크만 있고 "NeurIPS 2026" 표기. Hugging Face papers 페이지에 저장소 연결 없음. GitHub 저장소 검색(제목, "exogenous latent action", "latent-actions-fail")과 코드 검색(arXiv 번호)에서 저자 저장소 없음 |
| 프로젝트 페이지 | 찾지 못함 | - | - | 위와 같음 |
| 같은 1저자의 관련 코드: MVP-LAM | https://github.com/jmSNU/mvp_lam | LICENSE 파일 없음 (README 배지는 Apache-2.0) | 별 7, 마지막 푸시 2026-05-28, 최신 커밋 `0dfbbfee8b7e6db27beac20490739e3b5db5f65f` | 논문 [5]의 코드(ICML 2026). L_X-exo의 다시점 구현 대상이나 이 논문의 선형·격자 실험 코드는 아님. clone하지 않음 |
| LAPA (ξ'-swap에 쓴 LAM) | https://github.com/LatentActionPretraining/LAPA | MIT | 별 592, 2025-01-22 | 논문 [2]. 이 논문 부록 D.2는 LAPA의 LAM을 Bridge V2에서 처음부터 학습한다고 씀. 이 논문의 학습 스크립트는 공개 확인 못 함 |
| LAPO (실용 LAM의 구조 출처) | https://github.com/schmidtdominik/LAPO | LICENSE 없음 | 별 150, 2024-07-31 | 논문 [28]. 부록 D.1이 "LAPO 구조를 따름" |
| LAOM (행동 지도 방식) | https://github.com/dunnolab/laom | Apache-2.0 | 별 43, 2025-07-08 | 논문 [10] |
| UniVLA | https://github.com/OpenDriveLab/UniVLA | Apache-2.0 | 별 1,147, 2025-11-19 | 논문 [3] |
| OXE-AugE | https://github.com/GuanhuaJi/oxe-auge | MIT | 별 43, 2026-04-23 | 논문 [21]. ξ'-swap 진단의 쌍 데이터. 데이터 크기는 확인하지 않음 |
| Distracting Control Suite | google-research 저장소의 `distracting_control` | Apache-2.0 (저장소 전체) | - | 논문 [29]. 이 논문의 교란 설정(Δ_color = 0.5, Δ_cam = 0.05)에 대응하는 값 확인은 하지 않음 |

- 공식 코드를 찾지 못했으므로 `repo/` clone은 만들지 않았고, 논문 ↔ 코드 대조 대신 `04_claim_verification.md`(주장 C1–C14)를 썼습니다.
- 가중치와 데이터는 받지 않았습니다.

## 5. 가까운 대안과 차별점

- **[8] Zhang 외 (NeurIPS 2025)**와 같은 선형 LAM 위에서, 외생 소음을 "관측 전이의 가법 잔차"가 아니라 Ex-BMDP의 외생 상태로 올려 분석합니다. 이 논문의 새 요소는 (i) 누출의 존재 결과(명제 4.2), (ii) 식 (14)의 에너지 분해, (iii) 기존 보조 목적을 하나의 일관성 틀(명제 4.5, 4.7)로 묶은 것입니다.
- **[10] LAOM**은 소량 행동 지도가 잠재 행동을 개선한다는 실험 결과(경험적)였습니다. 이 논문은 같은 처방을 η-강건 목표 예측의 상한(명제 4.7)으로 설명합니다.
- **[5] MVP-LAM**은 다시점 데이터로 교차 시점 재구성을 쓰는 방법이었고, 이 논문은 그 목적이 선형 가정에서 CCA 또는 저계수 회귀가 됨을 보입니다(명제 4.5, 부록 B.2).
- 차이점으로 읽을 부분: 이 논문은 새 방법이 아니라 기존 방법의 설명(분석)입니다. 새 성능 주장이나 새 벤치마크 결과를 내세우지 않습니다.
