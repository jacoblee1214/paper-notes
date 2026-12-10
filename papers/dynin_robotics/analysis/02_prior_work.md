# 02. 선행연구와 가까운 대안, 코드 저장소

논문 본문(§2, 표 1)이 인용한 관계를 정리하고, 구성 요소별 출처와 코드 저장소 표를 둡니다. 다른 논문의 수치는 이 논문이 옮긴 값이며 원문과 대조하지 않았습니다.

## 1. 계보

| 줄기 | 대표 연구 (논문 번호) | Dynin-Robotics와의 관계 |
|---|---|---|
| 마스크 확산 언어 모델 | MDLM [54], LLaDA [55], Dream [56]; 이산 확산 [48, 49] | 백본 학습 방식. 마스크를 흡수 상태로 쓰고 보이는 문맥에서 복원 |
| 옴니모달 마스크 확산 | Dynin-Omni [36] (arXiv:2604.00007), MMaDA [70], Lumina-DiMOO [73], LaViDa-O [72], UniDisc [69] | 같은 저자 그룹의 백본. 텍스트·이미지·영상·음성을 한 어휘로 다룸 |
| VLM 기반 정책 | RT-2 [1], OpenVLA [2], π0 [3], π0.5 [4], GR00T-N1 [5], X-VLA [6], OpenVLA-OFT [17] | 비교 기준선. 행동 전문가(flow matching)를 붙이는 구조가 많음(그림 2a) |
| 행동에 이산 확산 | Discrete Diffusion VLA [16] (arXiv:2508.20072), LLaDA-VLA [57] (arXiv:2509.06932) | 행동 토큰만 마스크 확산으로 복원. 시각 예측은 없음 |
| 비디오·월드 모델 기반 정책 | Video Policy [25], Cosmos Policy [22], mimic-video [24], LingBot-VA [26], Fast-WAM [27], UWM [23] | 비디오 생성기가 행동 전문가를 조건화(그림 2b). 목표 예측과 월드 모델 칸이 있음(표 1) |
| 통합 정책(행동 + 시각 예측) | UniVLA [29], WorldVLA [30], UP-VLA [35], RynnVLA-002 [33] | 자기회귀 또는 연속 확산 |
| **마스크 확산 통합 정책** | UD-VLA [31] (arXiv:2511.01718), dVLA [32] (arXiv:2509.25681), MMaDA-VLA [34] (arXiv:2603.25406) | **가장 가까운 대안.** 행동과 시각 상태를 이산 토큰으로 함께 복원 |
| 추론 가속 | dInfer [37], Fast-dLLM류 캐시 [81] | 블록 확정과 문맥 재사용 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 기여 |
|---|---|---|
| 목표 구간만 마스킹, 1/rho 가중(식 6) | MDLM [54] 계열 목적 | 로봇 목적별 목표 구간과 길이 정규화 적용 |
| 시각 토큰 (MAGViT-v2) | [79] | 그대로 사용(고정) |
| 행동 균일 구간화(식 3) | 일반적 구간화. FAST 같은 학습·압축 토크나이저와 대비 [15] | 소스별 1, 99 백분위 정규화, 공통 7차원 행동 |
| 블록 병렬 확정, KV 캐시 재사용 | dInfer [37], Fast-dLLM [81] | 행동 시간 블록 확정, CUDA Graph, 루프 풀기 |
| 목표 가이드 정책 | CoT-VLA [14], F1 [75], mimic-video [24] 등 | 같은 모델 안에서 목표를 만들어 문맥으로 넣음(식 9, 10) |
| 월드 모델로 후보 재순위 | Cosmos Policy [22] (표 1에서 재순위 칸이 체크된 기존 연구) | 에너지 E_WM과 정책 사전의 합, 이중 수락 규칙(식 12–15) |
| 동시 복원(행동 + 다음 상태) | UD-VLA [31], MMaDA-VLA [34] | 추론 때만 합치는 복합 마스크(식 11) |
| RL로 리마스킹 스케줄 학습 | 확산 정책 RL [83–87] | 개수와 위치 제어기(식 20–24), 결과 미보고 |
| 목표 구간 메타데이터 조건 | (출처 미기재) | 지시문에 jerk, 궤적 길이 필드를 붙임(식 17) |

## 4. 코드와 자료 저장소

확인일 2026-12-10(`gh api`, Hugging Face 공개 메타데이터).

| 저장소 | 관계 | 라이선스 | 별, push | 비고 |
|---|---|---|---|---|
| [AIDASLab/Dynin-Robotics](https://github.com/AIDASLab/Dynin-Robotics) | 논문의 공식 코드 링크(프로젝트 페이지, README) | 없음 (API license: null) | 별 10, 최근 push 2026-09-14 | 커밋 5개, 파일 10개(README, .gitignore, 그림 8개). README: "Code and model will be released soon". 얕은 복제 커밋 `c0df03327a05d2e91ecc7434778b7a4abb52a538` (정적으로만 읽음, `04`) |
| [huggingface.co/snu-aidas/Dynin-Robotics](https://huggingface.co/snu-aidas/Dynin-Robotics) | 논문의 모델 링크 | 카드에 MIT | 좋아요 1, 갱신 2026-09-14 | 파일 목록에 README와 그림만 있고 가중치 파일은 없음 |
| [dynin.ai/robotics](https://dynin.ai/robotics/) | 프로젝트 페이지 | - | - | 2026-08-03 표기, "NeurIPS 2026". 표 2, 3, 11, 12, 8 일부를 다시 실음(`03` K1, K3). "Model and Code will be released soon" |
| [AIDASLab/Dynin](https://github.com/AIDASLab/Dynin) | 프로젝트 사이트 소스(`robotics/`, `omni/`, index.html) | 없음 | 별 0, push 2026-10-06 | 연구 코드 아님 |
| [AIDASLab/Dynin-Omni](https://github.com/AIDASLab/Dynin-Omni) | 백본의 공식 코드(학습, 평가, 설정 포함) | MIT | 별 56, 포크 3, push 2026-04-13 | 최신 `d6e3ca8`. 본 논문의 행동 토큰·목적 구현은 들어 있지 않음(이 분석에서 읽지 않음) |
| [huggingface.co/snu-aidas/Dynin-Omni](https://huggingface.co/snu-aidas/Dynin-Omni) | 백본 가중치 | 카드 기준 MIT | - | safetensors 4 조각 합 16.2 GB(메타데이터 크기). 받지 않음 |
| [inclusionAI/dInfer](https://github.com/inclusionAI/dInfer) | 논문이 쓴 추론 스택 | Apache-2.0 | 별 492, push 2026-11-05 | 논문은 "수정한 dInfer"를 썼다고 하며 수정본은 공개 전 |
| [OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) | 평가 벤치마크 | MIT | 별 481 | 논문의 VLABench [28] |
| [sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) | 평가 벤치마크 | 파일 없음 | 별 511 | 논문의 LIBERO-Plus [40]로 보이는 저장소(논문 링크는 없어 이름 일치로 판단) |
