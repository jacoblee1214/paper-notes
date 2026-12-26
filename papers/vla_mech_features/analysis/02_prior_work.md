# 02. 선행 연구와 위치

확인 날짜 2026-12-26. 논문 v7의 2절과 부록 A를 바탕으로 정리했습니다.

## 1. 계보

| 갈래 | 대표 | 이 논문이 가져온 것 |
|---|---|---|
| 활성 패칭 | Meng et al. 2022 (ROME) | 한 순전파의 활성을 다른 순전파에 복사해 행동을 운반하는 부품을 찾는 방법. 이 논문은 이를 롤아웃 전체로 넓혀 "활성 주입"이라 부릅니다(3.2절) |
| 희소 오토인코더 | Bricken et al. 2023, Cunningham et al. 2024, Templeton et al. 2024, Gao et al. 2025 (TopK, AuxK) | TopK k = 64, 묶은 가중치, AuxK 항(식 3–5) |
| 시간 대조 SAE | Bhalla et al. 2026 (T-SAE) | 세 번째 풀링 갈래. InfoNCE α = 1.0, BatchTopK 대신 TopK, Matryoshka 디코더 생략(부록 H.2) |
| 조종 벡터 | Turner et al. 2023, Rimsky et al. 2024 | VLM 경로 목표 조종(부록 G)의 방향 덧셈 |
| 선형 탐침 | Alain & Bengio 2017, Belinkov 2022 | 층별 정보 해독, 투영 제거로 인과 확인(3.5절) |
| 위치 교란 벤치마크 | LIBERO-PRO (Zhou et al. 2025), LIBERO-Plus (Fei et al. 2025) | 이 논문이 "기계적 설명"을 대려는 현상. 물체를 조금 옮기면 OpenVLA·π0는 0%, π0.5는 최대 0.38 |

## 2. 가까운 동시 연구 (표 1, 부록 A)

| 연구 | 구조 수 | 개입 | 교차 과제 | 실물 |
|---|---|---|---|---|
| Häon et al. 2025 (CoRL) | 2 | FFN 뉴런 고정으로 속도·높이 조종 | 없음 | UR5 |
| Swann et al. 2026 (CoRL) | 1 | π0.5 SAE 특징으로 빈 지시에서 물체 선택 조종 | 없음 | DROID |
| Buurmeijer et al. 2026 | 1 | 선형 관측기 + 최소 노름 제어 | 없음 | DROID |
| Miao et al. 2026 (COAST) | 3 | 성공 롤아웃 부분공간으로 한 층 게이팅 | 없음 | DROID |
| Jin et al. 2026 | 2 | 사건 정렬 SAE 특징 억제 | 없음 | ALOHA |
| Khan et al. 2025 | 1 | 텍스트 SAE 방향으로 그리퍼 조종 | 없음 | 시뮬레이션 |
| Li 2026 (IJCAI) | 1 | π0 텍스트 은닉 상태 보간, 물체 이름이 시연 위치에 대응 | 보간 | – |
| VLA-Trace (Shi et al. 2026) | 2 | 체크포인트 간 커널 정렬, attention 제거 | 없음 | – |
| LAVLA (Wulff et al. 2026) | 1 | GR00T 디코더 잠재 군집 | 없음 | – |
| Huang et al. 2026 | 1 | 실물 π0.5가 물체 이동에 무너짐, 시각 인코더 표류로 설명 | 없음 | 실물 |
| **이 논문** | 6 | 주입 + SAE + 탐침 | 있음 | 시뮬레이션 + UR10e |

이 논문이 내세우는 차별점은 (i) 과제를 통째로 바꾸는 교차 과제 주입, (ii) 여섯 구조 비교, (iii) SAE 풀링 비교와 VLM·expert 경로 분리, (iv) 실물 재현입니다. Huang et al.의 "시각 인코더 표류" 설명에 대해서는 탐침이 접지를 99% 넘게 해독하므로 문제는 행동 경로에 있다고 반론합니다(부록 A).

## 4. 코드와 자료 (확인 2026-12-26)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| **공식 코드** | https://github.com/CWRU-AISM/action-atlas | LICENSE 파일 Apache-2.0 (GitHub API 필드 NOASSERTION) | 별 44, 마지막 push 2026-10-01, 커밋 `6025c47658d4f63891daf4be66757489db0e0949`. 실험 스크립트, SAE 학습, 변위 분석, 웹 앱. 얕은 clone에서 코드·설정·README·LICENSE만 받아 정적으로 읽음 |
| 서브모듈 | lerobot, LIBERO, openvla-oft, SimplerEnv, temporal-saes | 각 저장소 | 받지 않음 |
| 프로젝트 페이지 | https://cwru-aism.github.io/vla-interp-page/ | – | "NeurIPS 2026 Poster, ICLR 2026 Multimodal Intelligence Oral" 표기, 초록, 핵심 발견 요약 |
| Action Atlas | https://action-atlas.com | – | 특징 탐색 웹 앱. 설명만 확인 |
| Hugging Face 묶음 | https://huggingface.co/collections/bag100/action-atlas-6a38c9fb18519c78e201a2c8 | 모델별 SAE 묶음 CC BY 4.0, 활성 묶음 Apache-2.0 | 데이터셋 13개. 파일 목록과 `manifest.jsonl`만 읽음. 용량: pi05 SAE 묶음 8.47 GB, pi05 활성 2,214.87 GB, viz 0.38 GB, OFT 68.81 GB, GR00T 16.65 GB, SmolVLA 9.44 GB, X-VLA 6.8 GB |

## 5. 학회 근거

- arXiv Comments: "NeurIPS 2026 Poster, ICLR Multimodal Intelligence Workshop Oral, 44 pages, 14 figures".
- neurips.cc 포스터 페이지 id 148883, 제목 일치, 저자 "Bryce Grant ⋅ Xijia Zhao ⋅ Edward Wang".
- NeurIPS 2026 공식 채택 목록 수집본 id 148883: presentation poster, track main, OpenReview https://openreview.net/forum?id=uTd0fqHftX.
- v7 PDF 첫 쪽 아래 "40th Conference on Neural Information Processing Systems (NeurIPS 2026)".
