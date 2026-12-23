# 04. 논문과 공식 코드의 대조 (HandEdit, arXiv:2608.12122)

공식 저장소 `HandEdit/HandEdit`를 커밋 `94ef4fc9bf08d713908f036c3a7a127e398bd528`(2026-11-09)에서 얕게 받아 정적으로만 읽었습니다. 실행, import, 설치는 하지 않았습니다. 저장소에는 라이선스 파일이 없습니다. clone에 딸려 온 조화 모델 가중치 `harmonizer/harmonizer_hand.pth`(19.2 MB)는 열지 않았습니다. 저장소에 코딩 에이전트용 지시 파일은 없었습니다. 이 문서의 D1–D14는 논문과 코드의 차이·빈칸이고, C1–C7은 논문 주요 주장의 판정입니다. 확인 날짜는 2026-12-23입니다.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `eval.py`, `handedit_eval/runner.py` | 평가 진입점. 매니페스트(JSONL) 한 줄이 편집 결과 하나. 일반 유사도, 몸체 인지 지표, VLM 판정, FID를 돌리고 `per_sample.jsonl`, `summary.json`, 순위표를 씀 |
| `handedit_eval/metrics/generic.py`, `fid.py` | PSNR, SSIM(scikit-image), LPIPS(`lpips` 패키지 AlexNet), FID(clean-fid) |
| `handedit_eval/metrics/handedit.py` | 사람 손 제거, 구조 충실도(DINOv2), 정체성 충실도(CLIP + CIELAB), 상호작용(LPIPS) |
| `handedit_eval/metrics/vlm.py` | GPT-4o 판정(SC, PQ 프롬프트, crop, 점수 집계) |
| `handedit_eval/bank.py` | 몸체 26개의 이름 정규화, 외형 설명문, 지시문 템플릿 |
| `handedit_eval/summary.py` | (dataset, task) 묶음별 평균·표준편차·중앙값 |
| `build_manifest.py`, `examples/` | 폴더에서 매니페스트 만들기, 예시 매니페스트 |
| `reference/hand-only/`, `reference/hand-arm/` | 몸체마다 렌더 PNG 1장(26장, 마스크 없음, RGB 25장과 RGBA 1장) |
| `harmonizer/` | 미세조정 가중치와 원본 Harmonizer 저장소를 부르는 31행 래퍼. 학습 코드는 없음 |
| `requirements.txt` | numpy, pandas, Pillow, scipy, scikit-image, tqdm, tabulate, torch, lpips, clean-fid, transformers, huggingface_hub, openai. 판 고정 없음 |
| 없음 | 의사 GT 파이프라인(분할, 배경 복원, 리타게팅, 가상 기저, 렌더·합성), 편집기 11개의 추론 스크립트와 출력, 이미지별 점수, VLM 응답 캐시, 사람 평가 자료, URDF와 여러 시점 렌더 |

## 2. 논문 ↔ 코드 대조

### 2.1 대조표

| 항목 | 논문 | 코드 | 일치 |
|---|---|---|---|
| VLM 판정 모델 | GPT-4o [72] | `VLMJudgeConfig.model = "gpt-4o"` | 일치 |
| SC 하위 항목 | 4개, 1–5 (표 S6) | `SC_SUBSCORES` 4개 | 일치. 입력과 규칙은 차이(D1) |
| PQ 하위 항목 | 3개, 편집본 한 장 (표 S10) | `PQ_SUBSCORES` 3개, crop 두 장 추가 | 차이(D2) |
| 집계 | 최솟값, (s − 1)/4, sqrt(SC · PQ) (식 9–13) | `vlm.py` 560–571행 같은 식 | 일치. 결측 처리는 D7 |
| ROI M | M_h ∪ M_r, M_r은 편집 로봇 ROI | 원본 손 마스크 ∪ 매니페스트 `robot_mask_path` | 차이(D4) |
| 사람 손 제거 | 1 − 살색 화소 수 / ROI 화소 수 (식 3) | 같은 식, 살색은 HSV 임계값 | 일치. 살색 판정은 코드에만(D6) |
| 구조 충실도 | DINOv2, ŷ ⊙ M과 y ⊙ M (식 4) | `facebook/dinov2-base` CLS 특징, ROI bbox crop(가리지 않음) | 차이(D3, D10) |
| 정체성: CLIP | 렌더 여러 장과의 최댓값 (식 5) | 최댓값, 렌더는 저장소에 1장씩 | 빈칸(D5) |
| 정체성: Lab | 겹친 전경 M_r에서 평균 ΔE, τ = 25 (식 6) | 두 영역을 따로 잘라 224×224로 맞춘 뒤 ΔE, τ = 25 | 차이(D5) |
| 정체성 가중 | λ = 0.5 (식 7) | `id_clip_weight = id_lab_weight = 0.5` | 일치 |
| 상호작용 | 넓힌 물체 마스크 M_O에서 원본과 LPIPS (식 8) | 물체 마스크를 12화소 넓힌 bbox crop, 물체 마스크가 없으면 ROI 둘레 띠의 bbox | 차이(D3) |
| 배경 지표 | ROI 밖에서 PSNR, SSIM, LPIPS | PSNR은 마스크 안 화소만, SSIM·LPIPS는 ROI를 0으로 칠한 전체 이미지 | 차이(D9) |
| ROI 일반 지표 | "ROI crops" (표 3 설명) | ROI bbox + 8화소, PSNR만 마스크 안 화소 | 일치(세부는 코드에만) |
| FID | 전체와 ROI crop (표 3 설명) | 매니페스트 전체에서 한 번 계산해 모든 묶음 행에 붙임 | 빈칸(D14) |
| 지시문 | 표 S17 템플릿, 표 S14·S15 설명 | `bank.py`의 설명문과 템플릿 | 차이(D11) |
| 종합 Fidelity | 없음 | 구조와 정체성의 조화평균 `Fidelity` | 코드에만(D13) |

### 2.2 차이와 빈칸

| 번호 | 항목 | 논문 | 코드 | 영향 | 근거 |
|---|---|---|---|---|---|
| **D1** | SC 판정 입력과 규칙 | 원본, 편집본, 지시문, 목표 URDF 렌더 한 장(표 S6) | 정답 렌더 A에 더해 같은 트랙의 다른 몸체 렌더 최대 3장(B, C, D)을 "wrong target distractor"로 붙이고, 편집 ROI crop, 원본·편집본 물체 접촉 crop을 더함. 판정자가 고른 참조가 A가 아니면 `target_embodiment_match`를 3점 이하로 깎음. 응답에 `chosen_reference`, `identity_margin` 등 다섯 칸이 더해짐 | 3점 상한이 걸리면 SC는 0.5 이하. 방해 렌더는 유사도가 아니라 몸체 이름의 알파벳순으로 앞의 3개를 고르므로, 손만 트랙 13개 중 10개 몸체(Ability, Allegro, DexHand021 제외)가 같은 세 장(Ability, Allegro, DexHand021)을 받음(손–팔은 Jaka Zu7 + DexHand021, KUKA + Sharpa, Panda + Allegro). 방해 렌더는 매니페스트에 든 몸체에서만 고르므로, README 예시처럼 몸체 하나씩 매니페스트를 만들면 방해 렌더가 0장이 됨. 표 4·6이 어느 절차로 나왔는지는 저자 확인이 필요함 | `vlm.py` 349–415, 513–525, 554–558행, `runner.py` 254–280행 |
| **D2** | PQ 판정 입력 | 편집본 한 장. "목표 몸체가 맞는지는 판단하지 말라"는 문장이 있음(표 S10) | 편집본, 편집 ROI crop, 물체 접촉 crop(없으면 ROI crop을 다시 씀). 몸체 판단을 막는 문장은 없고, `artifact_absence` 정의에 "residual human-hand texture"가 들어 있음 | PQ에 사람 손 잔여물 판단이 섞일 수 있음. V6의 PQ–SC 순위 관계 해석에 영향 | `vlm.py` 418–450, 527–532행 |
| **D3** | 구조 충실도와 상호작용의 영역 | ŷ ⊙ M, x ⊙ M_O처럼 마스크로 가린 이미지(식 4, 8) | 마스크의 bbox를 잘라 가리지 않고 넣음. 상호작용은 물체 마스크를 12화소 넓힌 bbox이고, 물체 마스크가 없으면 ROI 둘레 12화소 띠의 bbox를 씀. 이 띠의 bbox는 ROI 자체를 감싸므로 원본의 사람 손과 편집본의 로봇을 비교하게 됨 | 상호작용 점수에 bbox 안 배경이 들어가 배경 보존 지표와 순위가 비슷해짐(`03` V6 ρ = 0.93). 물체 마스크가 빠진 표본에서는 손을 바꾼 것 자체가 감점됨 | `handedit.py` 338–346, 421–434행, README "Interaction" 문단 |
| **D4** | ROI와 편집 로봇 영역 | M = M_h ∪ M_r, M_r은 "편집 로봇 ROI" | ROI는 원본 손 마스크 ∪ 매니페스트의 `robot_mask_path`이고 `roi_mask_path`는 일부러 무시함. 정체성의 로봇 영역은 `test_mask_path`(편집 결과의 로봇 마스크)가 있으면 그것, 없으면 의사 GT 마스크, 둘 다 없으면 전체 이미지. 손·로봇 마스크가 모두 없으면 ROI도 전체 이미지. Hugging Face `test-samples`에는 `robot_masks`(의사 GT 쪽)는 있고 편집 결과의 마스크는 없음 | 편집기가 로봇을 의사 GT와 다른 자리에 그리면, ROI 밖 살색은 제거 점수에 잡히지 않고 정체성은 의사 GT 자리의 화소로 잼. 편집 결과의 마스크를 어떻게 얻었는지는 논문에 없음 | `runner.py` 132–141, 433–434행, `handedit.py` 350–363행 |
| **D5** | 렌더 묶음과 Lab 비교 | 몸체마다 렌더 여러 장 {(I_v, M_v)}의 최댓값(식 5), 겹친 전경에서 ΔE(식 6) | 저장소 `reference/`에는 몸체마다 1장, 마스크 없음(예시 매니페스트는 `view_0`–`view_5` 6장을 가리킴). 마스크가 없으면 렌더 전체(배경 포함)를 CLIP에 넣음. Lab은 편집본과 의사 GT를 각자 전경 bbox로 잘라 224×224로 늘린 뒤 두 마스크가 겹치는 화소에서 평균 | 렌더 1장으로 돌리면 식 5의 최댓값이 아님. 편집 결과 마스크가 없으면(D4) 두 bbox가 같아 식 6과 같아지고, 있으면 위치가 아니라 bbox 비율로 맞춘 비교가 됨 | `handedit.py` 123–158, 244–283행, `examples/manifest.example.jsonl` |
| **D6** | 살색 판정 | "skin-like pixels detected" (방법 없음) | HSV에서 색상 ≤ 0.12 또는 ≥ 0.90, 채도 0.20–0.75, 명도 0.20–0.98 | 갈색·주황 물체와 배경이 살색으로 잡힐 수 있음. toy에서 배경 무늬 4.4%가 걸려 의사 GT 제거 점수가 0.956(`03` T1) | `handedit.py` 37–43행 |
| **D7** | 결측 처리 | 없음 | 지표마다 NaN을 따로 빼고 평균. VLM은 SC와 PQ가 둘 다 있을 때만 계산. API 예외는 `judge_mode: error` 행으로 남고 점수는 NaN. ROI가 10화소 이하면 몸체 인지 지표가 모두 빠짐 | 같은 표의 SC, PQ, VLM 평균의 분모가 다를 수 있음(`03` V3). 실패율은 논문에 없음 | `summary.py` 24–38행, `vlm.py` 570–571행, `runner.py` 355행, `handedit.py` 327–328행 |
| **D8** | VLM 호출 설정 | 온도, 반복 여부 없음 | `chat.completions.create(model, messages, max_tokens=900)`. temperature·seed 없음(API 기본값), 이미지마다 SC·PQ 각 1번, 이미지는 JPEG 품질 95로 다시 인코딩, 호출 사이 0.3초 | 같은 이미지를 다시 판정했을 때의 분산을 코드로 고정할 수 없음(`03` T2는 판정 잡음을 가정) | `vlm.py` 135–140, 452–458행 |
| **D9** | 배경 지표 | ROI 밖에서 계산 | `BG-PSNR`은 마스크 안 화소만 평균. `BG-SSIM`, `BG-LPIPS`는 두 이미지의 ROI를 모두 0으로 칠한 전체 이미지를 비교 | 칠한 영역은 두 이미지에서 같아 SSIM·LPIPS가 ROI 넓이만큼 좋아짐. 손–팔 트랙처럼 ROI가 넓으면 효과가 큼 | `runner.py` 485–488행, `io_utils.py` 56–57행 |
| **D10** | 특징 모델 | DINOv2 [75], CLIP [76], LPIPS [70] (크기·판 없음) | `facebook/dinov2-base`(CLS 토큰), `openai/clip-vit-base-patch32`, `lpips.LPIPS(net="alex")`. README는 DINOv2·CLIP 가중치를 따로 받아 경로를 주라고 적음 | 논문 표가 이 기본값으로 나왔는지는 논문에 없음 | `runner.py` 93–94행, `generic.py` 42행, `handedit.py` 189행 |
| **D11** | 외형 설명과 지시문 | 표 S14·S15의 "frozen description"(Gemini 3.1 Pro로 한 번 만듦), 표 S17 템플릿 | `bank.py`의 설명문 26개 가운데 표 S14·S15 첫 문장과 글자 그대로 같은 것은 OrcaHand, Schunk SVH, Sharpa, Panda + Orca 4개. Allegro("dark modular … bright fingertip caps" 대 "compact black … three straight front fingers"), DexHand021(논문의 "bright green fingertip markers" 없음), Leap, Wuji, RM65 + BrainCo, RM75 + RoHand는 내용이 다름. 지시문은 "in this egocentric interaction image", "as much as possible"이 더해짐. 설명문은 첫 문장 18단어로 자름. `inspire` 별칭은 RH56DFX로 묶음 | 매니페스트에 지시문이 없으면 코드가 이 설명으로 지시문을 만들므로, 논문과 다른 지시문으로 편집기를 돌리게 됨 | `bank.py` 6–36, 42, 135–152행, paper.txt 1376–1530, 1636–1643행 |
| **D12** | 저장소에 없는 것 | 파이프라인(3.1절, 부록 B), 기준선 11개 평가(4절), 사람 평가(부록 F) | 의사 GT 생성 코드, 편집기 추론 스크립트와 출력, 이미지별 점수, VLM 응답, 사람 평가 원자료, 몸체별 여러 시점 렌더, URDF, Harmonizer 학습 코드가 없음 | 표 3–6과 표 S22를 이미지 단위로 다시 계산할 수 없음 | 저장소 파일 목록 |
| **D13** | 코드에만 있는 지표 | 없음 | 구조 충실도와 정체성 충실도의 조화평균 `Fidelity`(한쪽이 0이면 0), VLM 정체성 보조 칸 4개. 순위표는 `VLM_mean`, 없으면 `Fidelity_mean`으로 정렬 | 논문 표에는 이 값이 없어 저장소 순위표와 논문 표를 그대로 견줄 수 없음 | `handedit.py` 29–34, 409–419행, `runner.py` 368–376행 |
| **D14** | FID 집계 단위 | 트랙별 전체·ROI FID 한 값(표 3·5) | 매니페스트 전체에서 FID를 한 번 계산해 모든 (dataset, task) 묶음 행에 같은 값을 붙임. README 예시는 몸체 하나씩 매니페스트를 만듦 | 몸체별 매니페스트로 돌리면 트랙당 1,000장을 13개로 나눈 약 77장으로 FID를 내게 되어(4.1절을 이미지 1,000장으로 읽은 가정) 표본이 작은 FID의 편향이 커질 가능성이 있음. 논문이 어느 단위로 냈는지는 논문에 없음 | `runner.py` 492–556행, README "Build a manifest" |

## 3. 주장 판정

| 번호 | 주장 (위치) | 판정 | 근거 |
|---|---|---|---|
| **C1** | 원천 5개에서 편집 사례 2억 개 이상, 클립 300K+ (초록, 3.2절, 표 2) | 부분 | 클립 합 343,030은 "300K+"와 맞음. 2억은 원천 프레임 합 99.17M의 2.02배라 편집 사례 수로 읽어야 하고, 표 2의 "Frames 200M"은 원천 합과 다름(`03` V1, K2). Hugging Face에는 tar 조각 240,037개(7,382 GB), 원천 시퀀스 105,677개, 시퀀스당 몸체 평균 2.27개가 있음. 조각 안 프레임 수는 받지 않아 세지 않음 |
| **C2** | 원천 데이터 라이선스 (부록 A.2) | 표기 차이 | 논문은 HOI4D를 MIT, HO-Cap을 GPL-3.0으로 적는데(paper.txt 1162, 1168행) 이 둘은 각 프로젝트의 코드 저장소 라이선스이고, 데이터셋 페이지는 CC BY-NC 4.0과 CC BY 4.0을 적음. OakInk2의 라이선스는 논문에 없음. EgoDex(CC-by-NC-ND)와 ARCTIC(비상업 연구, 제3자 배포·수정본 제공 제한 조항)의 조건과 HandEdit 편집 프레임 배포(CC BY-NC-ND 4.0)의 관계는 논문에 없어 저자 확인이 필요함(`02` §4) |
| **C3** | 목표 몸체 URDF 26개, 두 트랙 각 13개 (3.3절, 표 S14·S15) | 부분 | 저장소 렌더 26장과 `bank.py` 26개는 맞음. 표 S1 손만 목록은 12개(Ability 없음, K1). Hugging Face 시험 `Hand-Arm` 폴더의 몸체는 8개, 학습은 10개이고 Jaka Zu7 + DexHand021, KUKA + Sharpa, Panda + Orca는 두 폴더 모두에 없음(`03` V9). `test-samples`는 Hand 500장, Hand-Arm 100장이라 4.1절의 트랙당 "1K images"와 장수가 다름. URDF 파일은 저장소에 없음 |
| **C4** | 편집기 11개 평가와 4.2절 결론 (표 3–6) | 부분 | 표 안 산술(1·2위, 본문 결론과의 대조)은 표 값으로 다시 봤음. 본문 결론 여섯 가운데 "GPT-Image-2 상호작용 최고"와 "FireRed PQ 최고"는 Hand-only 표 4에서만 맞음(`03` V4, K4). 이미지별 표준편차가 없어 구조·정체성 1위와 Hand-Arm 대부분의 1위는 분산 정보 없이 가를 수 없음(`03` V5). 편집 출력과 이미지별 점수가 저장소에 없어(D12) 표 자체는 다시 계산하지 못함 |
| **C5** | 지표 묶음이 몸체 인지 편집 품질을 잰다 (3.4절) | 부분 | 상호작용은 배경 PSNR과 모델 순위 ρ = 0.93, 구조 충실도는 Hand-only 전체 PSNR과 0.92(`03` V6). 의사 GT 행의 VLM이 sqrt(SC·PQ) 상한을 넘음(`03` V3). toy에서 편집하지 않은 원본이 상호작용 1위였고 로봇 색이 틀리면 화소 지표가 자세가 더 틀린 후보를 고름(`03` T1). 코드의 지표 정의는 식 3–8과 D1–D5, D9에서 다름. 표 3–6에 원본 그대로·손만 지움 같은 하한 기준선이 없음 |
| **C6** | 데이터가 로봇 학습(정책 사전학습)에 쓸 수 있다 (초록, 3.2절, 5절) | 논문 안에서 확인할 실험 없음 | 근거는 앞선 연구 인용 [13, 26–32]이고 정책 실험은 없음(paper.txt 293–297, 646–648행). 저장소 README의 LongCat-Image LoRA(rank 32, 2 epoch) 예시는 정성 그림뿐. 시험 조각의 원천 시퀀스 대부분이 다른 몸체로 학습 조각에 들어 있어, HandEdit으로 미세조정한 모델을 이 시험으로 재면 본 장면에서 몸체를 바꾸는 능력을 재게 됨(`03` V9) |
| **C7** | 지표가 사람 판단과 맞는다 (부록 F, 표 S22) | 부분 | 2,860 = 11 × 2 × 130, 주석 14,300, 점수 42,900은 맞음. κ 0.554–0.586은 기대 일치 0.5 가정에서 일치율 0.78–0.79이고, 쌍 110개를 독립으로 본 근사 구간은 κ ± 0.15 정도(`03` V7). 사실성 축은 PQ가 아니라 VLM 종합과 비교함. 평가자 점수와 쌍 비교 원자료가 저장소에 없어 다시 계산하지 못함 |

판정 요약: 부분 5개(C1, C3, C4, C5, C7), 표기 차이 1개(C2), 논문 안에서 확인할 실험 없음 1개(C6). 표 안의 합계·비율 산술은 다시 계산한 범위에서 맞았고(의사 GT 행의 VLM 상한만 예외, `03` V3), 차이는 서술과 표의 관계(C1, C4), 코드와 식의 관계(C5), 자료 범위(C3, C7)에 있습니다.

## 4. 구현할 수 있는지

**판정: 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 논문 표 3–6과 표 S22의 재현은 할 수 없습니다. 공식 평가 도구는 CPU 모드가 있어, 승인이 있으면 Hugging Face 시험 표본에서 하한 기준선을 잴 수 있습니다.**

- **끝낸 것:** 표·본문 재계산(V1–V8, 1초 안), Hugging Face 파일 목록 분석(V9, 목록 JSON 약 30 MB만 받음), CPU toy 둘(T1 약 12초, T2 1초 안), 코드 정적 대조(D1–D14). 모두 numpy·scipy이고 데이터 본체와 가중치는 받지 않았습니다.
- **승인이 있으면 할 수 있는 것:** 공식 평가 도구를 설치해(torch, lpips, clean-fid, transformers, scikit-image, pandas) `--device cpu`로 돌리는 일. 입력은 Hugging Face `test-samples`(Hand 500장, Hand-Arm 100장. 원본, 의사 GT, 손·로봇·물체 마스크, 관절값 qpos, 메타데이터. 파일 목록 API 합계 약 348 MB)이고, 가중치는 DINOv2-base, CLIP ViT-B/32, LPIPS AlexNet, clean-fid Inception으로 합계 약 1.2 GB로 추정합니다(측정 전). 편집하지 않은 원본, 손 영역만 주변 색으로 지운 이미지, 의사 GT 자신을 편집 결과 자리에 넣어 하한·상한 기준선을 재면 C5와 `03` T1을 실제 지표로 확인할 수 있습니다. 600장 × 지표 묶음의 CPU 시간은 30–60분으로 추정하고(측정 전), 한 번에 2분 이하로 나눠 돌려야 합니다. VLM 판정은 OpenAI API 호출(이미지당 2번)이 필요해 따로 승인이 필요하고, 비용은 측정 전입니다.
- **불가:** 편집기 11개 재평가(상용 API 7개는 1,000장당 합계 $615, 공개 모델 4개는 7B–80B MoE라 GPU 필요), 의사 GT 파이프라인 재현(SAM 3, ProPainter, 리타게팅, 렌더 코드가 저장소에 없고 GPU 필요), 사람 평가 재계산(원자료가 저장소에 없음), Harmonizer 재학습(학습 코드가 저장소에 없음). 시험 분할 전체(133 GB)와 전체 조각(7,382 GB)은 받지 않습니다.
