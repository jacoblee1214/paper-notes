# 02 선행연구와 관련 자료 (OmniDex, arXiv:2610.11194)

## 1. 계보

```
[단일 물체 파지 합성]   DexGraspNet [7] (force closure 최적화 + Isaac Gym 6방향 중력 검증)
                       → UniDexGrasp [8], Dexonomy [6], BODex [21], Dex1B [5] (10억 규모)
                                  │  seed 생성기와 SR 정의를 그대로 가져옴
[어지러운 장면 데이터]  DDGC [13] (0.4K 장면) → DexGraspNet 2.0 [9] (8,270 장면, 4.27억 파지, 장면별 최적화)
                       → ClutterDexGrasp [14], CADGrasp [10]
                                  │  장면별 최적화를 seed 옮기기 + 충돌 필터로 대체
[OmniDex 벤치마크]     2.6M 장면, 0.4B 파지, RGB-D 다시점, 받침 세 종류
[생성 모델]            확산 + 중간 표현(접촉 지도, 어포던스: [8, 9, 10, 11, 20]) + 시험 시 최적화([12, 11, 21])
                       Multiple hypotheses / WTA (Rupprecht 외 [28]) → 식 (1) Soft WTA
                       물리 손실을 학습에 넣기 (DexGrasp Anything [18]) → 식 (5)–(7) 엄지·대향·SDF
```

## 2. 구성 요소별 출처

| 구성 요소 | 가져온 곳 | OmniDex에서 바뀐 것 |
|---|---|---|
| seed 최적화 | DexGraspNet [7]의 force closure 추정기 | 물체마다 4,000 후보를 빈 공간에서 한 번 최적화하고 재사용 |
| 물리 모델 처리 | DexGraspNet [7]의 manifold → 정규화 → 분해 | 렌더용 모델과 같은 정규화 |
| 성공 판정 SR, 손가락 힘 기법 | DexGraspNet [7] | 장면 중력 방향 하나(SRscene)를 주 지표로, CFR을 따로 둠 |
| 자산 | OmniObject3D [22], ShapeNetCore v2 [23], Google Scanned Objects [24], ABO [25], Isaac Lab [26] | 범주 선별·균형, 받침 344개 |
| 시뮬레이터, 렌더 | Isaac Gym, Blender, RealSense D455 [32] 사양 | 분할별 카메라 배치 |
| 이미지 특징 | DINOv2 [27] | 깊이 XYZ·마스크 특징과 채널로 이음 |
| WTA | Rupprecht 외 [28] (ICCV 2017) | 확산의 잡음 예측에 soft-min으로 적용, 같은 ε를 M개 정답에 넣음 |
| 물리 손실 | DexGrasp Anything [18] 계열의 학습 중 물리 항, DexGraspNet [7]의 손 접촉점 | 엄지/맞은편 분리, 대향 코사인, 지연 선형 가열 |
| 기준선 | DexGraspVLA [30], DexGraspNet 2.0 [9], Grasp-as-You-Say [31] | 모두 OmniDex 학습 분할로 다시 학습(361행) |
| 손 | Shadow Dexterous Hand [29] | 24자유도로 표기 |

## 4. 코드와 데이터 자료 (확인 2026-12-21)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 프로젝트 페이지 | https://aceroboticsdex.github.io/OmniDex/ | - | Paper(제출본 PDF), Dataset 링크. Code 링크 없음 |
| 프로젝트 페이지 저장소 | https://github.com/aceroboticsdex/OmniDex | 저장소 라이선스 파일 없음 | 웹 페이지 파일(index.html, styles.css, script.js, assets/, media/)만 있음. 학습·평가 코드 없음 |
| 데이터셋 | https://huggingface.co/datasets/willfny/OmniDex | 저자 소유 주석·렌더 CC BY-NC 4.0, 제3자 자산은 원래 조건 | STD 1.0.0과 공유 자산 r1, 1,274 묶음, 6.64 TB, 고정 리비전 da2e830. 카드·매니페스트·파일 목록만 읽음(`03` V12–V18) |
| 학습·평가 코드 | - | - | 2026-12-21 기준 확인하지 못했습니다. 데이터 카드의 검증 보고서가 적은 주소는 github.com/NerdFNY/OmniDex 입니다 |
| DexGraspNet 2.0 | arXiv:2410.23004 | - | 초록의 1,319 물체, 8,270 장면, 4.27억 파지를 `03` V2에 씀 |
