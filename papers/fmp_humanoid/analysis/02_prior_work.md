# 02. 선행연구와 관련 저장소

분석일 2026-12-10. 논문 번호 [n]은 FMP 논문의 참고문헌 번호입니다. 논문과 프로젝트 페이지에서 확인한 사실만 적고, 확인하지 않은 것은 "미확인"으로 표시합니다.

## 1. 계보: 어디서 무엇을 가져왔나

| 구성 요소 | 출처 | FMP에서의 역할 |
|---|---|---|
| 추종 보상 (DeepMimic) | Peng 외 [11] | 보상이 "참조와의 거리를 커널로 보내는" 형태. 단, 참조는 클립이 아니라 투영 결과 (§IV-C) |
| 적대적 동작 prior (AMP) | Peng 외 [14] | 기준선. 판별기를 정책과 함께 학습 (§V-D, 부록 F-C) |
| 점수 매칭 동작 prior (SMP) | Mu 외 [15], SIGGRAPH 2026 | **가장 가까운 선행연구**. 동결 확산 모델의 노이즈 예측 오차를 보상으로 씀. FMP는 GSI도 이 논문을 따름 (§IV-E2, §IV-F) |
| NEAR | Diwan 외 [42] | 노이즈 조건 에너지 함수의 보상. 같은 계열(사전학습 생성 모델)로 분류 (§II-B) |
| SDEdit | Meng 외 [16] | "부분적으로 노이즈를 섞고 사전학습 모델로 되돌린다"는 편집 아이디어를 투영에 사용 (§IV-C) |
| Flow matching, rectified flow | Lipman 외 [55], Liu 외 [56] | 선형 경로, 속도 회귀, 적은 Euler 단계 (§III) |
| DiT형 adaLN 블록 | Peebles–Xie [58], PixArt-α [59] | 속도장 구조 (§IV-B) |
| 다중 critic, 이점 표준화 | Zargarbashi 외 [60], Cheng 외 [61], Mysore 외 [62] | 테니스와 상자의 보상 결합 (식 10). [60], [61]은 저자 그룹의 이전 연구 |
| PPO, GAE | [67], [63] | 학습 알고리즘 |
| mjlab | Zakka 외 [68] | MuJoCo Warp 기반 GPU 시뮬레이션 틀 |
| 데이터: LAFAN1, 100STYLE, OmniRetarget, CalTennis | [64], [65], [6], [73] | 동작 데이터. 리타게팅은 GMR [71], 영상 복원은 GVHMR [74] |

## 2. 가까운 대안과 이 논문의 위치

- **추종 기반 + 생성 참조**: 확산 모델이 만든 동작을 시뮬레이션에서 추종 [25–28], 추종 정책을 생성형 컨트롤러로 증류 [29–31], 테스트 시 가이던스로 과제에 맞춤 [4, 32] (BeyondMimic, Diffuse-CLoC 등). 이 계열은 실행 시점에 참조 또는 생성 모델이 필요합니다. FMP는 prior를 학습 때만 쓰고 배포에서 뺍니다(§II-A, 초록).
- **학습된 prior**: AMP 계열(판별기, 정책과 함께 재학습 필요), NEAR·SMP(동결 생성 모델, 재사용 가능). FMP는 후자 계열이면서 명시적 참조를 낸다는 점을 내세웁니다(§II-B).
- **휴머노이드 구기 종목**: 계획기 + 모방 컨트롤러 [9, 45, 46, 53], 인간 동작 조각을 보정·조합 [10], 적대 prior [47, 48, 51], 동작 데이터 없는 보상 설계 [49, 50, 52]. FMP는 접촉 주변에만 있는 희소 과제 보상과 타격 목표로 조건화한 prior만으로 한 정책이 타법을 고르는 설정을 택합니다(§II-C).
- **논문이 직접 비교한 것**: AMP, SMP, task-only (표 II–IV). 추종 기반 방법(예: 클립 선택 + 시간 정렬)과 확산 가이던스 방법은 **비교하지 않았습니다**. 표 I의 과제 4개에서 추종 기반 기준선의 성능은 보고되지 않습니다.

## 4. GitHub와 공개 자료

2026-12-10에 `gh api`와 프로젝트 페이지 HTML로 확인했습니다. 공식 코드 저장소는 찾지 못했습니다(프로젝트 페이지 "Code: Coming soon", GitHub 저장소 검색에서 논문 제목·프로젝트 이름으로 나오는 저장소는 아래 둘뿐).

| 이름 | 관계 | 라이선스 | 스타 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| (공식 코드) | 학습·평가 코드 | – | – | – | 프로젝트 페이지에 "Coming soon". 이 분석은 코드와의 대조를 하지 못했습니다 |
| [fmp-humanoid/fmp-humanoid.github.io](https://github.com/fmp-humanoid/fmp-humanoid.github.io) | 프로젝트 페이지 소스. 브라우저 데모(`demo/`) 포함 | 저장소 라이선스 없음 (페이지 하단: MuJoCo Apache-2.0, three.js MIT) | 0 | 2026-12-01 | 데모에 학습된 테니스 정책(ONNX, 약 1.75 MB)과 학습 설정 파일(config.json)이 있습니다. 전체 크기 약 157 MB (API size). 정책 파일은 받지 않았고 설정 파일(10 KB)만 읽었습니다 |
| [mattborghi/fmp-racket-game](https://github.com/mattborghi/fmp-racket-game) | 제3자 브라우저 테니스 게임 (FMP 정책을 사용한다고 설명) | 없음 | 0 | 2026-12-08 | 공식 자료가 아닙니다. 확인만 했고 읽지 않았습니다 |
| [catachiii/FiveHundredShot-G1](https://huggingface.co/datasets/catachiii/FiveHundredShot-G1) | 테니스 스트로크 500개 데이터셋 (G1 리타게팅) | **CC BY-NC 4.0** | – | 2026-12-01 | 사용 저장 용량 약 111 MB (API), 다운로드 수 1,122 (API) |
| [catachiii/OneHundredStyle-G1](https://huggingface.co/datasets/catachiii/OneHundredStyle-G1) | 100STYLE의 G1 리타게팅 (프로젝트 페이지: 810개 클립, 19시간) | CC BY 4.0 | – | 2026-12-01 | 사용 저장 용량 약 3.9 GB (API) |
| [mujocolab/mjlab](https://github.com/mujocolab/mjlab) | 논문이 쓰는 학습 틀 [68] | Apache-2.0 | 3,522 | 2026-12-06 | MuJoCo Warp 기반 |
| [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | 리타게팅 [71] | MIT | 2,866 | 2026-10-22 | CPU 실시간 리타게팅 |
| [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR) | 영상 → 3D 동작 복원 [74] | NOASSERTION (API) | 2,374 | 2026-09-15 | |
| [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) | BeyondMimic 공식 코드 [4] | MIT, 보관됨 | 2,443 | 2026-10-16 | 이 저장소 `beyondmimic/`에서 정적 대조한 대상 |

참고: 이 표의 별 개수와 날짜는 2026-12-10 조회값이며 바뀔 수 있습니다. SMP([15])와 AMP 기준선 구현의 공식 저장소는 이번 검색(`gh search`)에서 찾지 못했습니다(미확인).
