# 02. 선행 연구와 관계 (DeMiAn, arXiv:2605.17077 v1)

## 1. 계보

| 흐름 | 대표 | DeMiAn과의 관계 |
|---|---|---|
| 짧은 과제 문장으로 조건화한 정책 | CLIPort [32], BC-Z [15], VIMA [16], RT-1 [6], RT-2 [7], OpenVLA [19], π0 [5], π0.5 [4] | 기준선(Baseline, task-only)이 이 방식입니다. DeMiAn VLA는 openpi π0.5 위에 주석 문장을 같은 프롬프트 칸에 붙입니다. |
| 과제와 행동 사이의 세밀한 언어 | RT-H [3] 언어 동작, ECoT [40] 단계별 추론, SayCan [1] | 하나의 고정된 문체를 씁니다. DeMiAn은 네 문체(측면)를 나란히 만들고 과제마다 고릅니다. physical_motion은 RT-H, reasoning은 ECoT와 가깝습니다. |
| 추론 시점 언어 추론·계획 | CoT [36], Inner Monologue [14], Code as Policies [22], ProgPrompt [33] | 상위 결정에 언어를 쓰고 하위 정책은 짧은 문장만 받습니다. DeMiAn의 instructor는 첫 장면에서 한 번 문장을 만들어 하위 정책에 직접 넣습니다. |
| 학습 시점 언어 감독 | R3M [24], Voltron [17], LIV [23], ROSIE [39], Thought Cloning [12] | 표현 사전학습이나 데이터 증강에 언어를 씁니다. DeMiAn은 VLA 미세조정의 보조 신호(λ_LM = 0.1)와 조건 문장으로 씁니다. |
| 영상 생성 백본으로 행동 내기 (WAM) | GR-1 [37], Cosmos Policy [20], World Action Models [38], DreamDojo [11], Cosmos-Predict 2.5 [29] | DeMiAn WAM은 Cosmos-Predict 2.5 DiT에 GR00T-N1 [28]식 행동 헤드를 붙이고, 사람 영상 중간 학습(DreamDojo의 설정)에 주석을 언어 조건으로 넣습니다. |
| 데이터셋·벤치마크 | RoboCasa [25], RoboCasa365 [26], MolmoBot [9], MolmoSpaces [21], EgoVerse [30] | 새 시연 없이 이 데이터에 주석만 다시 붙입니다. |
| 주석·instructor 모델 | Qwen3-VL [2], Qwen3.5 [34] | 주석은 Qwen3-VL-30B-A3B, instructor는 Qwen3.5-2B입니다. 인용 [34]는 "Qwen3.5-omni technical report"입니다. |

## 2. 가까운 대안과 차이

- **측면 하나를 고정해 쓰기:** 표 2의 고정 행이 이 대안입니다. VLA RoboCasa에서 가장 좋은 고정 행(Physical Motion .46)과 기준선(.44)의 차이는 과제 100회 가정에서 p = 0.24입니다(`03` V5). 고정 측면의 이득이 과제마다 크게 다르다는 점(SlideDishwasherRack +37점, TurnOnMicrowave −24점)이 instructor의 동기입니다.
- **무작위 측면:** 표 8의 "Random per-episode aspect"(46.6%)가 같은 정책 체크포인트에서의 대안입니다. instructor(50.4%)와의 차이는 개발 집합 1,700회 격자 가정에서 p = 0.028, 340회 가정에서 p = 0.36입니다(`03` V8).
- **측면을 섞어 학습만 하기:** instructor 행의 행동 정책은 다섯 조건을 균등하게 섞어 학습합니다(4.2절). 이 정책에 주석 없이(과제 문장만) 넣은 결과나, 무작위 측면을 넣은 결과가 시험 집합에는 없습니다. 그래서 표 2에서 instructor 행의 이득 가운데 "섞어 학습한 정책"의 몫과 "추론 시 주석 선택"의 몫이 나뉘지 않습니다.
- **같은 주석을 더 적은 계산으로:** 본문은 측면 1개 주석 계산(5.0e19)을 확장 그래프의 x축에 넣었다고 적습니다. 주석을 작은 VLM으로 만들거나 측면 하나만 쓰는 대안은 비교하지 않았습니다.

## 4. 코드와 자료 (확인 2026-12-24)

| 자료 | 링크 | 비고 |
|---|---|---|
| 공식 코드 | https://github.com/pearls-lab/demian | 커밋 5ab4f27(2026-10-22). 저장소 라이선스 파일 없음. 주석 파이프라인, openpi 사본, MolmoBot π0 학습, WAM(Cosmos-Predict 2.5 사본), 평가 스크립트, instructor 데이터 준비, 라우팅·보상 표 |
| 주석 데이터 | https://huggingface.co/datasets/PEARLS-Lab/DeMiAn_data | cc-by-4.0. MolmoBot 네 설정 jsonl(합계 1,026.5 MB), prompts.json, manifest.json |
| 체크포인트 | Hugging Face `PEARLS-Lab/DeMiAn` (저장소 `data/README.md`가 가리킴) | 받지 않음. 크기 확인 전 |
| 프로젝트 페이지 | https://pearls-lab.github.io/demian/ | 본문과 같은 수치 문장, 영상 |
| π0.5, Cosmos-Predict 2.5, Qwen3-VL-30B-A3B, Qwen3.5-2B | 인용 [4], [29], [2], [34] | 받지 않음 |
| RoboCasa365, MolmoSpaces | 인용 [26], [21] | 설치하지 않음 |
