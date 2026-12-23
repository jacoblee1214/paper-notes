# 01. 논문 분석: HandEdit

## 0. 서지, 판, 학회, 라이선스

- **제목:** HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing
- **저자 (21명):** Zhenjie Yang, Xingyu Jiao, Guopeng Zhong, Shuzhe Yang, Shi Che, Chao Wu, Chenyu Jiang, Dongjie Zhang, Yideng Zhang, Zheng Zhang, Muyun Jiang, Haisheng Su, Shuang Jin, Donghang Zhang, Chao Yang, Li Chen, Hongyang Li, Zuxuan Wu, Yu-Gang Jiang, Xiaosong Jia, Junchi Yan. 소속은 Fudan University, Inspire Robots, Shanghai Jiao Tong University, The University of Hong Kong, Nanyang Technological University, Shanghai AI Laboratory입니다(원문 1쪽).
- **판:** arXiv:2608.12122 v1 (2026-08-12) 한 판입니다. abs 페이지 제출 이력에 다른 판이 없습니다(2026-12-21 확인). 원문 32쪽(본문 11쪽, 참고문헌, 부록 A–H).
- **학회:** NeurIPS 2026 포스터, 평가·데이터 트랙입니다. neurips.cc 포스터 139003의 제목과 저자 21명이 arXiv와 같고, `conferences/neurips2026/papers.json`의 id 139003이 poster·evaluations_datasets이며, OpenReview는 https://openreview.net/forum?id=rd5iXeQ5SH 입니다. arXiv Comments는 "Technical Report. Project Page: https://handedit.github.io/"로 학회를 적지 않았고, 프로젝트 페이지와 GitHub 설명은 "NeurIPS 2026 E&D Track"을 적습니다.
- **라이선스:** abs 페이지의 license 링크는 CC BY-NC-ND 4.0입니다(plain CC BY 4.0이 아님). 그래서 이 분석의 공개본에는 논문 그림을 넣지 않고 직접 그린 그래프만 씁니다. 사람 손이 나오는 영상 프레임도 넣지 않습니다.
- **자료:** 프로젝트 페이지 https://handedit.github.io/ , 코드 https://github.com/HandEdit/HandEdit (커밋 `94ef4fc9bf08d713908f036c3a7a127e398bd528`, 2026-11-09, 저장소 라이선스 파일 없음), 데이터 https://huggingface.co/datasets/HandEdit/HandEdit (CC BY-NC-ND 4.0). 원문 1쪽의 Dataset 링크는 `HandEdit/HandEdit-Full`을 가리키는데, 이 주소는 2026-12-21 기준 확인하지 못했습니다. 프로젝트 페이지와 저장소 README는 `HandEdit/HandEdit`를 가리킵니다.
- **프로젝트 페이지와 원문의 작은 차이:** 첫 저자 소속이 원문 2·3, 페이지 2·3·4이고, 연락 이메일 하나가 다르며, 원문 "Equal contribution"을 페이지는 "Core contribution"으로 적습니다.

## 1. 문제와 주장 (초록, 1절)

사람 손 1인칭 영상은 많지만 로봇 손과 모양, 관절, 카메라 시점이 달라 그대로 섞어 학습하기 어렵습니다. 논문은 이 차이를 **영상 편집 문제**로 정의합니다. 1인칭 프레임에서 사람 손(또는 손과 팔)을 URDF로 지정한 로봇 손(또는 로봇 팔과 손)으로 바꾸되, 장면, 물체 상태, 접촉, 시점은 유지하는 것입니다.

기여로 내세우는 것은 네 가지입니다(원문 2–3쪽).

1. 원천 데이터셋 다섯 개(EgoDex, ARCTIC, OakInk2, HOI4D, HO-Cap)에서 만든 편집 사례 2억 개 이상의 데이터셋, 목표 몸체 URDF 26개(손만 13, 손–팔 13).
2. Hand-only와 Hand-Arm 두 트랙의 벤치마크와 URDF 조건 평가.
3. 일반 유사도, VLM 판정, 몸체 인지 지표를 묶은 평가 지표 묶음.
4. 상용·공개 편집기 11개의 평가와 지표 검증용 사람 평가.

초록과 5절, 3.2절은 이 데이터가 "로봇 학습에 쓸 수 있다"고도 적습니다(paper.txt 293–297행, 646–648행). 이 주장의 근거는 4절에서 따로 봅니다.

## 2. 방법

### 2.1 의사 GT 만들기 (3.1절, 부록 B)

편집기의 출력과 비교할 정답 이미지(의사 GT)를 다음 단계로 만듭니다.

| 단계 | 도구 | 내용 | 거르기(표 S3) |
|---|---|---|---|
| 분할 | SAM 3 | 사람 손 또는 손–팔 영역 분할 | 자동: 빈 마스크 아님, SAM 3 신뢰도 0.75 이상. 수동: 누락, 경계 |
| 배경 복원 | ProPainter(영상 인페인팅) | 지운 영역의 배경 복원 | 수동만: 잔여물, 겹침 잔상, 구조 손상 |
| 손 리타게팅 | AnyTeleop [67] 계열 최적화 | MANO나 3D 손 자세를 로봇 관절로. 처음에 hybrid 모드로 거칠게 맞추고 position 모드로 다듬음 | 자동: 손끝·손목 오차 50 mm 초과, 접촉 거리 20 mm 초과면 제외 |
| 팔 IK와 가상 기저 | 격자 탐색 + IK | 카메라 기준 가상 기저를 시퀀스마다 하나 고정. 좌우 ±0.10 L_r, 앞뒤 ±0.15 L_r, yaw ±15°의 3×3×3 = 27 후보. IK 실패·관절 한계·충돌 후보를 버리고 사전식으로 순위, 상위 3개를 사람이 영상으로 보고 하나 고름 | 셋 다 부적절하면 시퀀스 제외 |
| 렌더·합성 | URDF 렌더 | 같은 카메라 시점에서 렌더해 복원 배경에 합성 | 수동만: 구조, 가림, 축척, 접촉 위치 |
| 조화 | Harmonizer(약 20 MB) | 사람 손 이미지 1만 장으로 자기지도 학습. 로봇 영역의 색·조명·경계만 고침 | 최종 구조·가림·접촉 검사 |

부록 B.2(표 S5)는 ARCTIC에서 최종 제외된 734,864 프레임 중 5,000개를 뽑아 주된 실패 원인을 붙였습니다. 리타게팅 63.46%, 분할 18.54%, 인페인팅 11.72%, 렌더·합성 6.28%입니다. ARCTIC 처리의 전체 제외 비율은 약 33%라고 적었고, 남은 표본의 잔여 오류나 다른 데이터셋의 실패 분포는 재지 않았다고 밝힙니다.

### 2.2 데이터셋 (3.2절, 표 2, 부록 A.2)

| 원천 | 프레임 | 클립 | 해상도 | 장면 | 논문이 적은 라이선스 |
|---|---|---|---|---|---|
| EgoDex | 90M | 338K | 1080p | 탁상 | CC-by-NC-ND |
| ARCTIC | 2.1M | 339 | 2800×2000 | 모션캡처 스튜디오, 피험자 10명, 시점 9개(1인칭 1) | 비상업 과학 연구 전용 저작권 라이선스 |
| OakInk2 | 4.01M | 627 | 848×480 | 탁상 | 적지 않음 |
| HOI4D | 2.4M | 4K | 1280×800 | 실내 방 610개 | MIT |
| HO-Cap | 656K | 64 | 여러 해상도 | 탁상 | GPL-3.0 |
| HandEdit 합계 | 200M | 300K+ | 여러 해상도 | 600+ | - |

표 2의 HandEdit 행 "Frames 200M"은 원천 프레임의 합(99.2M)과 다르고, 그림 S1의 비율(EgoDex 90.7% 등)은 원천 프레임 99.2M 기준입니다. 2억이 편집 사례 수라면 원천 프레임 하나당 평균 2.02개입니다. 이 산술과 라이선스 표기는 `03` V1과 `04` C1–C3에서 봅니다.

### 2.3 목표 몸체 (3.3절, 부록 A.1, C.4)

손만 트랙 13개: Ability, Allegro, DexHand021, Leap, OrcaHand, Revo2, RH5DG2, RH56DFX, RoHand, Schunk SVH, Shadow Hand, Sharpa, Wuji. 손–팔 트랙 13개: Jaka Zu7 + DexHand021, KUKA + Sharpa, Panda + Allegro, Panda + Orca, RM65 + BrainCo, RM75 + RoHand, UR5 + RH56DFX, UR5 + RH5DG2, UR5 + Schunk Hand, UR5 + Shadow Hand, UR5 + Wuji, xArm + Ability, xArm + Leap. 손–팔 13개의 손은 손만 13개와 같은 집합입니다(RM65 + BrainCo의 손은 데이터 파일 이름상 Revo2). URDF 일부는 DexSuite의 dex-urdf(MIT)에서 가져왔고, 공개 URDF마다 재질과 색이 달라 색을 통일했습니다.

표 S1(paper.txt 1081–1089행)의 손만 목록에는 이름이 12개이고 Ability가 없습니다. 3.3절, 표 S14, 저장소 `reference/hand-only/`에는 13개가 있습니다. 논문은 관절 수(자유도)를 몸체별로 적지 않았습니다.

### 2.4 평가 지표 (3.4절, 부록 C)

- **일반 유사도 (식 1):** PSNR, SSIM, LPIPS, FID를 전체 이미지, 편집 ROI, 배경에서 의사 GT와 비교합니다.
- **VLM 판정 (식 2, 9–13):** GPT-4o가 SC(로봇다움, 목표 몸체 일치, 상호작용 보존, 장면 보존)와 PQ(자연스러움, 결함 없음, 국소 일관성)의 하위 항목을 1–5로 매깁니다. 항목별 최솟값을 (s - 1)/4로 [0, 1]에 놓고 S_vlm = sqrt(SC · PQ)입니다. 부록 C.2–C.3의 프롬프트로는 SC 판정에 원본, 편집본, 지시문, URDF 렌더 한 장을, PQ 판정에 편집본 한 장만 줍니다.
- **몸체 인지 지표:**
  - 사람 손 제거 (식 3): S_rem = 1 - (ROI 안 살색 화소 수)/(ROI 화소 수). ROI M = 원본 사람 손 마스크 ∪ 편집 로봇 마스크.
  - 구조 충실도 (식 4): 편집본과 의사 GT의 ROI에서 DINOv2 특징의 (1 + cos)/2.
  - 정체성 충실도 (식 5–7): 편집 로봇 영역과 목표 몸체 렌더 여러 장의 CLIP (1 + cos)/2 최댓값 S_ref와, 의사 GT와의 CIELAB 거리 ΔE로 만든 S_Lab = exp(-ΔE/25)를 0.5씩 섞습니다.
  - 상호작용 (식 8): S_int = 1 - LPIPS(x ⊙ M_O, ŷ ⊙ M_O). 물체 마스크를 접촉 주변으로 넓힌 M_O에서 **원본 x**와 편집본을 비교합니다.

논문은 손 자세나 관절 각도 오차를 직접 재는 지표를 두지 않습니다. 구조 충실도가 의사 GT와의 DINOv2 유사도로 이 역할을 대신합니다.

### 2.5 평가 설정 (4.1절, 부록 D–E)

트랙마다 "1K images paired with 13 corresponding target embodiments"(paper.txt 515행)입니다. 이미지 1,000장을 13개 몸체에 나눈 것인지, 몸체마다 1,000장인지는 문장으로 정해지지 않습니다. 편집기 11개는 미세조정 없이 각자 지원하는 입력(이미지 + 글)으로 평가했고, 상용 API는 같은 기간에 기본 설정으로, 공개 모델은 공식 가중치로 돌렸습니다. 지시문 템플릿(표 S17)은 원본, 목표 렌더, 로봇 이름과 짧은 외형 설명을 줍니다. 외형 설명은 Gemini 3.1 Pro로 한 번 만들어 고정했습니다(부록 C.4).

## 3. 실험 결과 (4.2절, 표 3–6, 부록 F)

| 지표 | Hand-only 1위 | Hand-Arm 1위 |
|---|---|---|
| PSNR 전체 | GPT-Image-2 19.85 | GPT-Image-2 15.07 |
| LPIPS ROI (낮을수록 좋음) | GPT-Image-2 0.482 | GPT-Image-2 0.514 |
| 구조 충실도 | GPT-Image-2 0.780 | GPT-Image-2 0.778 |
| 정체성 충실도 | GPT-Image-1.5 0.915 | GPT-Image-1.5 0.606 |
| 상호작용 | GPT-Image-2 0.703 | Nano-Banana-2 0.634 |
| SC | GPT-Image-1.5 0.862 | GPT-Image-1.5 0.909 |
| PQ | FireRed-Image-Edit-1.1 0.754 | GPT-Image-1.5 0.814 |
| VLM | GPT-Image-1.5 0.765 | GPT-Image-1.5 0.856 |

4.2절의 결론은 넷입니다. GPT-Image-2가 가장 강한 기준선이다, VLM 판정은 유용하지만 충분하지 않다, 지각 품질만으로는 편집 성공을 보장하지 못한다, 어려움은 몸체 인지 편집에 있다. 표 4·6의 마지막 행에는 의사 GT 자체의 점수가 있습니다(구조 1.000, VLM 0.623과 0.644, PQ 0.492와 0.482).

사람 평가(부록 F)는 편집 출력 2,860개를 평가자 5명이 세 축(목표 로봇 정확성, 장면·상호작용 보존, 사실성)에 5점 척도로 매겼습니다(주석 14,300개, 점수 42,900개). 평가자 사이 Krippendorff α 0.603–0.627, ICC(2, k) 0.831–0.849이고, 지표와 사람의 쌍 비교 일치는 Fleiss κ 0.554–0.586입니다(표 S22).

## 4. 주장과 근거의 틈

자세한 재계산은 `03`, 판정은 `04`에 있습니다. 여기서는 요지만 적습니다.

1. **본문 결론 일부는 한 트랙에서만 맞습니다.** "GPT-Image-2가 상호작용 점수가 가장 높다"와 "FireRed가 PQ가 가장 높다"는 Hand-only 표 4에서만 맞고, Hand-Arm 표 6에서는 상호작용 1위가 Nano-Banana-2(0.634 대 0.595), PQ 1위가 GPT-Image-1.5이고 FireRed는 11개 중 9위입니다.
2. **의사 GT 행의 VLM 값은 같은 표의 SC·PQ로 나올 수 있는 상한을 넘습니다.** 같은 이미지에서 sqrt(SC_i · PQ_i)를 평균하면 그 평균은 sqrt(평균 SC × 평균 PQ) 이하입니다. 편집기 22행은 모두 이 상한 아래(비율 0.70–0.995)인데, 의사 GT 행은 1.008(Hand-only)과 1.049(Hand-Arm)입니다.
3. **지표끼리 겹치는 정도가 큽니다.** Hand-only에서 상호작용의 모델 순위는 배경 PSNR과 Spearman 0.93, 구조 충실도는 전체 PSNR과 0.92이고, VLM 순위는 SC와 0.92, PQ와 0.21입니다. 사람 손 제거 지표는 모델 사이 폭이 0.904–0.955이고 1·2위 차이가 0.001입니다.
4. **편집하지 않은 원본이나 손만 지운 이미지 같은 하한 기준선이 표에 없습니다.** 상호작용 지표는 원본과 비교하므로 원본을 그대로 내면 1.0이 됩니다(`03` T1에서 확인).
5. **"로봇 학습에 쓸 수 있다"는 주장을 재는 하류 정책 실험이 없습니다.** 근거는 앞선 연구 인용 [13, 26–32]입니다. 저장소 README에 LongCat-Image를 HandEdit 쌍으로 LoRA 미세조정(rank 32, 2 epoch)한 정성 예시가 있지만 수치는 없습니다.
6. **학습·시험 분할 규칙이 논문에 없습니다.** Hugging Face 파일 이름으로 보면 같은 원천 시퀀스·같은 몸체 쌍은 학습과 시험에 겹치지 않지만, 시험 조각의 원천 시퀀스는 대부분 다른 몸체로 학습 조각에도 들어 있습니다(`03` V9).
7. **원천 데이터 라이선스와 파생 데이터 배포 조건의 관계가 논문에 없습니다.** EgoDex는 CC-by-NC-ND(변경물 공유 불가), ARCTIC 라이선스는 제3자 배포와 수정본 제공을 막는데, HandEdit은 두 원천의 편집 프레임을 CC BY-NC-ND 4.0으로 배포합니다. 논문은 HOI4D를 MIT, HO-Cap을 GPL-3.0으로 적는데, 이 둘은 각 데이터셋의 코드 저장소 라이선스이고 데이터셋 페이지는 CC BY-NC 4.0과 CC BY 4.0을 적습니다(`04` C2).

## 5. 한계

논문 G절이 적은 한계: 사람 손과 로봇 손이 같은 자세를 취할 수 없어 화소 단위로 맞는 쌍을 찍을 수 없고, 그래서 편집한 의사 GT를 씁니다. 의사 GT는 실제 로봇 관측과 세부 외형·접촉 동역학에서 차이가 남고, 실제 로봇 시연을 대신하지 않습니다.

이 분석이 덧붙이는 한계:

- 의사 GT는 리타게팅 결과 하나입니다. 다른 골격 사이 리타게팅은 해가 하나로 정해지지 않으므로, 의사 GT와 다른 자세라도 타당한 편집일 수 있습니다. 구조 충실도와 ROI 유사도는 이런 편집을 깎습니다.
- VLM 판정은 GPT-4o 한 모델, 이미지마다 한 번 호출이고, 판정 온도와 반복 여부가 논문에 없습니다. 평가 대상에 판정자와 같은 개발사(OpenAI)의 편집기(GPT-Image-2, GPT-Image-1.5)가 들어 있습니다. 같은 개발사 모델을 판정자로 쓸 때의 영향은 시험하지 않았습니다.
- 이미지별 표준편차나 신뢰구간이 없어 표의 순위 차이가 표본으로 갈리는지 알 수 없습니다(`03` V5).
- 손 자세·관절 각도 오차를 직접 재는 지표가 없습니다. 몸체별 자유도도 적지 않았습니다.
