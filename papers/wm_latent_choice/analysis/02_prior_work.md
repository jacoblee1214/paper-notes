# 02. 선행 연구와 관계

## 1. 계보

| 흐름 | 대표 연구 (논문 번호) | 이 논문과의 관계 |
|---|---|---|
| 잠재 확산 | LDM [48], SD3 VAE [16], VA-VAE [71], Cosmos 토크나이저 [1] | 재구성 정렬 잠재 셋의 출처 |
| 표현 공간 확산 | RAE [79](넓은 DDT 헤드, 차원 의존 시간 이동), S-VAE [78](KL 어댑터), RAE 확장 [60], SemanticGen [5] | 의미 공간 DiT 학습법의 출처. 이 논문은 이를 행동 조건 영상 세계모델로 옮김 |
| 의미 특징 세계모델 | DINO-WM [80](자기회귀 특징 예측), V-JEPA 2-AC [4](JEPA 예측기), RAE-NWM [76](DINOv2 공간 확산 항법) | 확산이 아니거나 항법. 부록 A 5번이 직접 비교를 범위 밖으로 둠 |
| 세계모델로 정책 평가 | WorldGym [44], WorldEval [34], Tseng et al. [62], Ctrl-World [19], WMPO [82] | VLA-in-the-loop 평가 틀의 출처 |
| 세계모델 평가 지표 | WorldArena [51], EWMBench [73], WorldModelBench [32], RBench [31], World-in-World [74], WoW-World-Eval [17] | 시각 축 지표와 채점표의 출처. 이 논문은 "모델 수준" 평가라고 구분 |
| 탐침 | 예측 IDM [57], SOAR [81] | 잠재 품질 축 |

## 2. 구성 요소별 출처와 가까운 대안

- **인코더:** V-JEPA 2.1 [38], Web-DINO [18](DINOv2 [41] 계열), SigLIP 2 [61]. 공개 코드는 Qwen2.5-VL와 DINOv2 RAE도 지원하지만 논문 표에는 없습니다.
- **전이 모델:** 공간 블록과 인과 시간 블록을 번갈아 둔 DiT [42], 흐름 정합 [35], 인과 시간 주의는 VDT [37]를 따릅니다. 맥락 잡음 증강은 SVD 방식이라고 코드 주석에 적혀 있습니다.
- **평가:** CEM [49]은 PlaNet [21], CEM-MPC [43] 계열입니다. 판정 VLM은 InternVL 3.5 [68]와 Qwen 3.6 [46], 정책은 OpenVLA-7B [28]입니다.
- **가까운 대안:**
  - 같은 질문을 확산이 아닌 모델로 다룬 DINO-WM [80]과 V-JEPA 2-AC [4]가 있습니다.
  - 같은 비교를 행동 판독(역동역학 프로브)으로 한 What Makes Video World Model Latents Action-Relevant (arXiv:2606.07687)는 이 논문을 인용하고 같은 Cosmos 체크포인트를 씁니다. 두 논문의 행동 판독 수치는 `03` §5에서 견줍니다.

## 4. 코드와 자료 (확인 2026-12-24)

| 자료 | 위치 | 비고 |
|---|---|---|
| 공식 코드 | https://github.com/chandar-lab/semantic-wm | MIT(LICENSE), 커밋 2fd7618fb5fefa3045f137387a17868688329016(2026-08-07, "Add MIT License to the project"), 파일 50개 약 0.48 MB. 정적 읽기만 |
| 체크포인트 | https://huggingface.co/Nilaksh404/semantic-wm | cc-by-sa-4.0 표기. DiT-S 여섯(VAE, VA-VAE, Cosmos, V-JEPA 2.1₉₆, Web-DINO₉₆, SigLIP 2₉₆), 어댑터 셋 + 다중 시점 어댑터 둘. 합계 약 19.6 GB. 받지 않음 |
| 프로젝트 | https://hskalin.github.io/semantic-wm/ | 초록 요약, 그림, BibTeX |
| neurips.cc | https://neurips.cc/virtual/2026/poster/139014 | 포스터, 평가·데이터 트랙 |
| OpenReview | https://openreview.net/forum?id=qHPOtzwRVy | 열어 보지 않음 |
