# 02. 선행 연구와 관계

## 1. 계보

HandEdit은 두 흐름이 만나는 자리에 있습니다.

**사람 영상을 로봇 관측으로 바꾸는 연구.** 사람 손을 지우고(분할 + 인페인팅) 로봇을 렌더해 덧그리는 방식이 먼저 나왔습니다. Phantom [28]과 Masquerade [29]는 평행 그리퍼 로봇을 사람 영상에 덧그려 정책을 학습했고, H2R [26], RwoR [27], DexUMI [13]도 같은 계열입니다. 이후 H2R-Grounder [31], MimicDreamer [33], Mitty [32]는 렌더 대신 생성 모델로 사람 영상을 로봇 영상으로 옮깁니다. 이 연구들은 각자 정한 로봇과 파이프라인에 묶여 있고, 편집 품질을 공통 기준으로 재지 않았습니다. HandEdit은 이 계열의 렌더·합성 파이프라인으로 대규모 의사 GT를 만들고, 그 위에 편집 모델을 재는 벤치마크를 세웁니다.

**영상 편집 벤치마크.** InstructPix2Pix [38], MagicBrush [39], Emu Edit [41], UltraEdit [42], OmniEdit [40], HQ-Edit [44], AnyEdit [45]는 지시문 편집의 쌍 데이터와 평가를 제공합니다. MotionEdit [47]은 동작 편집, EgoEdit [48]은 1인칭 영상 편집(손 가림, 손–물체 상호작용)으로 좁혀 갔습니다. HandEdit은 URDF 조건과 로봇 손 몸체를 더합니다(표 1).

**평가 지표의 출처.** VLM 판정은 VIEScore [73]의 하위 점수 최솟값 집계를 따르고, HEIM [74]을 함께 인용합니다. 구조 충실도는 DINOv2 [75], 정체성은 CLIP [76], 일반 유사도는 PSNR, SSIM, LPIPS, FID입니다.

## 2. 가까운 대안과 차이

| 대안 | 무엇을 하나 | HandEdit과의 차이 |
|---|---|---|
| Phantom [28], Masquerade [29] | 사람 손 → 그리퍼 로봇 덧그리기, 정책 학습으로 평가 | 몸체 1개, 정책 성공률로 평가. HandEdit은 몸체 26개, 편집 품질 지표로 평가하고 정책 실험은 없음 |
| H2R [26], RwoR [27] | 사람 영상 → 로봇 데이터 증강, 사전학습 | 데이터 생성이 목적. 편집 모델을 재는 공통 기준은 없음 |
| Mitty [32], H2R-Grounder [31], MimicDreamer [33] | 생성 모델로 사람 → 로봇 영상 변환 | HandEdit 벤치마크가 평가 대상으로 삼을 만한 편집 모델 쪽. 이 논문의 기준선 11개에는 들어 있지 않음 |
| EgoEdit [48] | 1인칭 영상 편집 데이터와 벤치마크 | 손을 보존하는 일반 편집. URDF 조건과 몸체 대응이 없음 |
| MotionEdit [47] | 동작 중심 이미지 편집 | 사람 동작 편집. 로봇 몸체 없음 |

## 4. 구성 요소별 출처와 코드 자료 (확인 2026-12-21)

| 구성 요소 | 출처 | 링크 | 라이선스 | 이 분석에서 |
|---|---|---|---|---|
| **HandEdit 평가 도구와 조화 모델 래퍼** | 이 논문 | https://github.com/HandEdit/HandEdit | 저장소 라이선스 파일 없음 | 커밋 `94ef4fc9bf08d713908f036c3a7a127e398bd528`(2026-11-09) 얕은 clone, 정적 읽기만. `04` D1–D14 |
| **HandEdit 데이터** | 이 논문 | https://huggingface.co/datasets/HandEdit/HandEdit | CC BY-NC-ND 4.0 (카드) | 파일 목록 API만 읽음(데이터셋 sha `64cdc955…`, 2026-09-12). 약 7.38 TB의 tar 조각 240,037개 |
| 분할 | SAM 3 [64] | https://github.com/facebookresearch/sam3 | 확인 안 함 | 사용하지 않음 |
| 배경 복원 | ProPainter [65] | https://github.com/sczhou/ProPainter | 확인 안 함 | 사용하지 않음 |
| 리타게팅 | AnyTeleop [67] 계열 최적화 | 논문에 저장소 표기 없음 | - | 저장소에 리타게팅 코드 없음 |
| 조화 | Harmonizer [77] | https://github.com/ZHKKKe/Harmonizer | 확인 안 함 | HandEdit 저장소에 미세조정 가중치 `harmonizer/harmonizer_hand.pth`(19.2 MB)와 실행 래퍼만 있음. 불러오지 않음 |
| URDF | DexSuite dex-urdf(MIT)와 각 로봇의 공개 URDF | 논문은 [89]로 인용(참고문헌 [89]는 Bunny-VisionPro) | MIT(논문 표기) | 저장소에는 몸체마다 렌더 PNG 1장(26장)만 있음 |
| 구조 충실도 | DINOv2 [75] | 코드 기본값 `facebook/dinov2-base` | - | 가중치 받지 않음 |
| 정체성 | CLIP [76] | 코드 기본값 `openai/clip-vit-base-patch32` | - | 가중치 받지 않음 |
| LPIPS | Zhang 외 [70] | 코드는 `lpips` 패키지의 AlexNet 판 | - | 받지 않음 |
| FID | clean-fid | 코드 `handedit_eval/metrics/fid.py` | - | 받지 않음 |
| VLM 판정 | GPT-4o [72] | 코드 `handedit_eval/metrics/vlm.py` | - | API 호출하지 않음 |
| 외형 설명 | Gemini 3.1 Pro | 부록 C.4 | - | 논문과 `bank.py`의 설명문을 대조만 함 |
| 원천: EgoDex [15] | Apple | https://github.com/apple/ml-egodex | 데이터 CC-by-NC-ND (README) | `04` C2 |
| 원천: ARCTIC [34] | MPI 등 | https://github.com/zc-alexfan/arctic | 비상업 연구 라이선스, 배포 금지 조항 (LICENSE) | `04` C2 |
| 원천: OakInk2 [35] | SJTU | https://github.com/oakink/OakInk2 | 2026-12-21 기준 확인하지 못했습니다 | - |
| 원천: HOI4D [16] | Tsinghua 등 | https://hoi4d.github.io/ | 데이터 CC BY-NC 4.0 (사이트). 안내 저장소는 MIT | `04` C2 |
| 원천: HO-Cap [36] | UT Dallas, NVIDIA | https://irvlutd.github.io/HOCap/ | 데이터 CC BY 4.0 (사이트). 도구 저장소는 GPL-3.0 | `04` C2 |
