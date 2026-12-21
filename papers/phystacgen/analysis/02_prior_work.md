# 02 선행연구와 관련 자료 (PhysTacGen, arXiv:2610.08068)

## 1. 계보

- **시뮬레이션으로 촉각 영상 만들기.** Tacto [26], Taxim [24], TacSL [1]은 렌더링으로 광학 촉각 영상을 만듭니다. 논문은 이들의 외부 영상이 실제 물체의 겉모습과 다르고 탄성막의 비선형 변형을 단순화한다는 점을 출발점으로 삼습니다(§1).
- **시각 → 촉각 교차 모달 예측.** VisGel [12]은 Li et al.(CVPR 2019)의 방법으로, 질의 RGB와 참조 RGB-촉각 쌍(무접촉 프레임)으로 촉각을 예측합니다. Controllable Visual-Tactile Synthesis [3]는 스케치에서 시각·촉각을 함께 만들어 입출력 규약이 다릅니다. Pix2Pix [7]는 일반 쌍 변환, Pix2Pix-Turbo [17]는 한 단계 문구-영상 백본입니다. PhysTacGen은 이 계열에 재질 문구와 상대 깊이를 조건으로 더한 확산 생성기입니다.
- **촉각 표현과 언어.** Sparsh [6], AnyTouch [2], Binding Touch [29], CLTP [14], Octopi [31]는 표현 학습이나 재질 속성 추론을 다룹니다. PhysTacGen은 표현이 아니라 생성 쪽이라고 자리 잡습니다(§2).
- **데이터.** SSVTP [8]는 Kerr et al.(2022)이 옷감 특징을 찾는 자기지도 시각-촉각 사전학습을 위해 모은 DIGIT 쌍입니다. TVL 데이터셋(Fu et al., ICML 2024)이 SSVTP를 사람 재질 설명과 함께 다시 묶어 배포합니다(train.csv, test.csv 포함). 논문의 "4,587쌍과 사람 재질 설명"은 이 묶음의 설명과 맞지만, 논문은 TVL 묶음을 쓴다고 적지 않습니다.
- **강화학습으로 VLM 다듬기.** GRPO(DeepSeekMath [22])의 묶음 정규화 이점과 잘린 대리 목적을 그대로 쓰고, 보상만 재질 설명용으로 바꿉니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | PhysTacGen에서 바꾼 것 |
|---|---|---|
| 정책 최적화 목적 함수(식 1, 알고리즘 1) | GRPO [22] | 보상 세 개(형식 태그, 문장 임베딩 코사인, 물리 어휘 밀도). 묶음 4, LoRA |
| VLM | Qwen3-VL-8B-Instruct | 시각 쪽 얼림, 언어 쪽 LoRA |
| 쌍 고르기 점수(식 5) | DINOv2 [15] `facebook/dinov2-base` CLS | RGB와 촉각 영상 사이 코사인, 하위 30% 버림 |
| 상대 깊이 | Depth Anything V2 [30] `Depth-Anything-V2-Large-hf` | 영상마다 최소-최대 정규화, uint8 |
| 생성 백본 | SDXL [18], ControlNet | 첫 층 4채널(식 6), 깊이 문턱 가중 손실(식 7–8), 문구 15% 지우기 |
| 설명 평가 | BLEU [16], ROUGE [13], all-MiniLM-L6-v2, GPT-4o 판정 | 452쌍 표준 어휘 벤치마크 |
| 영상 평가 | SSIM, LPIPS(VGG), Fréchet 거리 | Fréchet 거리를 평가 수로 나눈 legacy nFD |
| 하류 대리 과제 | ResNet-18 늦은 융합 | 재질 속성 규칙으로 정한 계수 표지 |

## 4. GitHub와 코드 자료 (확인 2026-12-21)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 이 논문의 공식 저장소 | https://github.com/VDIGPKU/PhysTacGen | 저장소 라이선스 파일 없음 | 2026-10-06 생성, 커밋 2개, 최신 커밋 `756c74139513be5d2b47584a3b5c617fb6d8df8e`. 파일은 README.md 하나(707 B, "Code coming soon"). 학습·평가 코드, 가중치, 분할 목록이 저장소에 없어 clone하지 않음 |
| 프로젝트 페이지 | 찾지 못함 | - | 저장소 homepage 칸도 비어 있음 |
| TVL 데이터셋(SSVTP 포함) | https://huggingface.co/datasets/mlfu7/Touch-Vision-Language-Dataset | 카드에 라이선스 표기 없음 | 분할 zip 8개 합계 약 75.3 GB(10,737,418,240 B × 7 + 134,751,060 B). 분할 zip이라 SSVTP만 따로 받을 수 없음. `yoorhim/TVL-revise`는 합계 약 75.3 GB(10,485,760,000 B × 7 + 1,892,245,517 B). 받지 않음 |
| DINOv2 | https://huggingface.co/facebook/dinov2-base | Apache-2.0 (모델 카드) | model.safetensors 346,345,912 B(약 0.35 GB). 받지 않음 |
| Depth Anything V2 Large | https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf | CC BY-NC 4.0 (모델 카드) | model.safetensors 1,341,322,868 B(약 1.34 GB). 받지 않음 |
| Qwen3-VL-8B-Instruct, SDXL, ControlNet | - | - | 받지 않음. 이 맥에서 학습하지 않음 |
