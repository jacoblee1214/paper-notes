# 02. 선행 연구와 위치

번호는 v2 참고문헌 번호입니다. 확인 날짜 2026-12-26.

## 1. 계보

| 갈래 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 궤적 표지를 모든 시점에 퍼뜨린 분류기 | SAFE [15] (NeurIPS 2025, 같은 LIBERO-10 OpenVLA·π0 설정과 롤아웃 백엔드) | 직접 비교 대상. 이 논문은 SAFE의 공개 OpenVLA·OpenPi 백엔드(`vla-safe/openvla`, `vla-safe/openpi`)로 롤아웃을 모으고 SAFE의 본·새 과제 7/3 분할과 함수형 등각 띠를 따릅니다(공식 코드 README와 `hns/rollout.py`) |
| 성공 데이터만 쓰는 OOD 검출 | Mahalanobis [55], k-NN [56], PCA-KMeans [39], RND [42], LogpZO(FAIL-Detect [12], RSS 2025) | 실패 임베딩도 쓰도록 st = d(h, 성공) − d(h, 실패)로 확장해 비교(부록 G.1). 원래 방법은 실패 데이터를 쓰지 않으므로 이 확장은 원 논문과 다른 기준선입니다 |
| 행동 재표본 불확실성 | STAC(CoRL 2024, [17]), ACE(FIPER, NeurIPS 2025, [16]), Cluster Entropy [57], EigenScore [58] | 시점당 10표본. OpenVLA는 청크가 없어 STAC를 인접 두 시점 MMD로 바꿨습니다(부록 G.2) |
| VLM 판정기 | AHA [20], 자기 개선 VLM [21] 등 | Qwen3-VL-8B 온라인 영상 질의응답으로 하나만 비교(표 6) |
| 거친 감독, MIL | MIL 개관 [51], 약지도 시간 구간 국소화 [47, 48], 영상 이상 탐지 [49, 50] | 식 2는 최댓값 풀링 MIL의 순위 hinge 형태입니다. 영상 이상 탐지의 MIL 순위 손실(정상 영상의 최고 조각보다 이상 영상의 최고 조각이 높게)과 같은 모양이고, 식 3은 시간 구조를 더하는 정규화입니다. 이 논문의 새로움은 손실 모양보다 VLA 실패 검출에 이 틀을 옮긴 데 있습니다 |
| 등각 예측 | 함수형 등각 띠 [53], 분할 등각 [68] | FAIL-Detect [12]·SAFE [15]가 쓴 한쪽 띠를 그대로 씁니다 |
| 환각 검출(부록 H) | 내부 상태 탐침 [82–86] | 저자 그룹의 LLM·LVLM 환각 검출 연구 [77, 78, 84, 86]에서 VLA 행동 임베딩으로 옮긴 위치라고 밝힙니다 |

## 2. 가까운 대안과 구성 요소별 출처

| 구성 요소 | 이 논문 | 출처 또는 가까운 대안 |
|---|---|---|
| 특징 | OpenVLA 행동 토큰 은닉 상태의 층·자유도 평균, π0 속도 헤드 앞 은닉 | SAFE의 특징 추출과 같은 위치. 공식 코드의 OpenVLA 기본값은 마지막 층입니다(`04` D2) |
| 검출기 | 1층 LSTM | SAFE-LSTM과 같은 구조, 손실만 다름 |
| 손실 | 식 2(최댓값 hinge) + 식 3(onset 앞뒤 평균 hinge) | MIL 순위 손실. 그림 4a의 "균일 표지 + margin 손실"이 SAFE와 이 논문 사이의 절제입니다 |
| 문턱 | 함수형 등각 띠, α 세 개 평균 | FAIL-Detect, SAFE와 같음 |
| 시의성 지표 | TWA | ACE/FIPER [16] |
| onset 정답 대용 | GPT-5.2 주석 | 이 논문이 새로 만든 것. 사람 주석과의 독립 비교는 없습니다(부록 F.2는 동의 여부 확인) |

## 4. 코드와 자료 (확인 2026-12-26)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 공식 코드 | https://github.com/deeplearning-wisc/hide_and_seek | 저장소 라이선스 파일 없음(GitHub API 라이선스 필드 null) | 커밋 `1d786e0c64ca55c091a658c906d0fcdf074796de`(2026-12-22). 저장소는 2026-05-07 생성, 학습·평가 코드가 든 첫 커밋은 2026-12-20(`821bc3e`, v2 이후). 파일 17개: `hns/`(cli, data, model, train, evaluate, rollout), `configs/openvla.yaml`, `configs/pi0.yaml`, `docs/setup.md`, `tests/test_framework.py` |
| 프로젝트 페이지 | https://seongheon-96.github.io/hide_and_seek_site/ | 페이지 바닥글은 웹 템플릿의 CC BY-SA 4.0 | 코드 링크, 영상 |
| 롤아웃 백엔드 | https://github.com/vla-safe/openvla (`300dce26…`), https://github.com/vla-safe/openpi (`9c99ed53…`) | 각 저장소 | 공식 코드가 커밋을 고정해 둠(`hns/rollout.py`). 이번에는 받지 않았습니다 |
| 롤아웃·특징 데이터 | 저장소에 없음 | – | README는 직접 롤아웃을 만들거나 "신뢰할 수 있는 출처"의 pickle을 가져오라고 안내합니다 |
| 가중치 | `openvla/openvla-7b-finetuned-libero-10`, `s3://openpi-assets/checkpoints/pi0_libero` | 각 배포처 | 기본 체크포인트. 받지 않았습니다 |

## 5. 학회 근거

- arXiv Comments "NeurIPS 2026"(abs 페이지, 2026-12-26 확인).
- neurips.cc 포스터 페이지 id 150396의 제목이 arXiv와 같고 유형은 Poster입니다. `conferences/neurips2026/papers.json` id 150396은 presentation poster, track main, 주제 Applications->Robotics, OpenReview iM3BORT60x, code_or_project는 위 프로젝트 페이지입니다.
- v2 PDF 첫 쪽 바닥글이 NeurIPS 2026 양식입니다. 공식 코드 README도 "NeurIPS 2026"을 적습니다.
