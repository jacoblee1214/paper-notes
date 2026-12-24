# 04. 논문 ↔ 코드 대조 (DeMiAn, arXiv:2605.17077 v1)

공식 저장소 `pearls-lab/demian` 커밋 `5ab4f27aa73544392160b0c1056eb3bf00c87c17`(2026-10-22)을 얕게 받아 정적으로만 읽었습니다(실행·import·설치 없음, `docs/assets` 제외). 저장소 라이선스 파일은 없습니다. 파일 경로는 저장소 루트 기준이고, 줄 번호는 이 커밋 기준입니다. 주석 데이터는 Hugging Face `PEARLS-Lab/DeMiAn_data` revision 3b70fe1a에서 Color 설정 하나와 prompts.json·manifest.json만 받았습니다.

판정 기호: **일치**, **차이**(논문 서술과 코드가 다름), **보충**(논문에 없는 설정이 코드에 있음), **확인 불가**(코드나 자료로 확인할 수 없음).

## 1. 차이 목록 (D1–D16)

| 번호 | 항목 | 논문 | 코드·자료 | 판정 |
|---|---|---|---|---|
| D1 | RoboCasa instructor 학습 표적 | 개발 집합 성공률 w(τ, ·)에 T = 2, top-3 softmax로 표적 측면을 뽑음(3절, 부록 C.2) | `scripts/prepare_instructor_data_robocasa.py`는 `runs/robocasa/task_caption_routing_augmented.json`(45행)의 고정 가중 {0.8, 0.1, 0.1}에서 `rng.choices`로 뽑음(57–61, 129–130행). softmax 계산이 없음 | **차이** |
| D2 | MolmoBot instructor 학습 표적 | 같은 softmax 규칙. Top-1 SFT는 기본보다 낫지 않았다고 적음(C.2 절제) | `scripts/slurm/instructor/prepare_data_argmax.slurm`이 `runs/molmobot/reward_table_mix5_argmax/routing_table.json`(벤치마크마다 한 측면에 1.0)을 씀. Pick은 세 벤치마크 라우팅을 평균해 none 2/3, current_action 1/3(`scripts/prepare_instructor_data_molmobot.py` 46–53행). 보상 표의 동점(pick_std .90/.90, pick_ood .50/.50, pnp_color .60/.60)은 한쪽으로 정해짐 | **차이** |
| D3 | T = 2, top-3 softmax의 위치 | instructor 표적 규칙 | `openpi/src/openpi/training/robocasa_dataset.py` 188–250행의 `rw:` 캡션 풀(행동 정책 학습 데이터의 측면 표집). 성공률 0–1을 그대로 넣으면 상위 셋 가중이 .333–.355로 거의 균등(`03` V15) | **차이** (규칙이 다른 단계에 있음) |
| D4 | 라우팅 표의 측면 | 네 측면과 빈 표적. 빈 표적은 "모든 측면이 기준선보다 낮은 과제"(3절) | 1순위가 `action_for_policy`(논문의 네 측면에 없는 키. 공개 `prompts.json`에는 이 이름의 프롬프트가 있음)인 과제 2개, `reasoning-short`인 과제 0개, `None`인 과제 5개. `None`인 CoffeeSetupMug·SlideDishwasherRack은 표 2에서 Physical Motion 이득이 가장 큰 과제. 1순위가 표 2 과제별 1위와 맞는 과제 17개 중 4개(`03` V12) | **차이** (표는 개발 집합 기준이라 확인 불가 부분 있음) |
| D5 | 평가 시드 | 표 6: Test 시드 42–46, 과제당 100회. "시드가 장면의 모든 확률 요소를 정함" | `openpi/scripts/eval/run_robocasa_eval.py` 1045, 1441행과 `demian_wam/eval_utils/run_robocasa_eval.py` 554, 934행: 에피소드 시드 = 기본 시드 + 과제 번호 × 10000 + 에피소드 번호. 기본 시드 5개 × 에피소드 20개는 서로 다른 장면 24개(16개가 5번씩)(`03` V13) | **보충** (논문에 겹침 서술 없음) |
| D6 | 비동기 주입 시점 | "다음 행동 청크 경계에 끼움"(3절, 4.2절) | `openpi/scripts/eval/run_robocasa_eval.py` 760–775행: 결과가 나오면 그 스텝에서 `client.actions_from_chunk_completed = client.open_loop_horizon`으로 남은 청크를 버리고 새 청크를 강제. 표 3 중앙값 23(8의 배수 아님)과 맞음 | **차이** |
| D7 | VLA RoboCasa 학습 | pi05_base, λ_LM = 0.1, 30K 스텝, 배치 256(부록 B.1) | `openpi/src/openpi/training/config.py` 733–755행 `pi05_robocasa_lm`: `lm_loss_weight=0.1`, `batch_size=256`, `num_train_steps=30_000` | **일치** |
| D8 | instructor용 행동 정책 | 다섯 조건을 균등하게 섞어 학습(4.2절) | `README.md` 113, 134행 `mix5`: `random:none,current_action,reasoning-short,environment-simple,agent_arm_state` | **일치** |
| D9 | VLA MolmoBot 학습 스텝 | 30K 스텝(부록 B.1) | `scripts/slurm/train_demian_vla_molmobot.slurm` 73–74행 기본 40000("paper Table 1 evaluates the 40K-step checkpoint"), `README.md` 121행 "Defaults: 40K steps", `data/README.md` 17행 체크포인트 `DeMiAn-VLA/molmobot/40000`. 논문 표 1은 측면 정의 표 | **차이** |
| D10 | 주석 입력 | 3절: 구간마다 최대 F = 10개 균등 프레임. 부록 A: "구간 영상" | `annotation/robocasa_molmobot/dense_annotator.py` 328–330, 538행: 기본 모드는 mp4 파일 전체를 base64 `video_url`로 넘김(`molmobot_annotator.py` 523행도 `video_url`). `fine_grain` 모드는 창 단위 프레임(927행). F = 10 상수는 찾지 못함 | **차이** (3절과 다름, 부록 A와 일치) |
| D11 | 주석 길이 상한 | 3절: "두 문장 상한". 부록 A: 측면별 상한. A.2: EgoVerse만 두 문장 | 공개 `prompts.json`의 constraint 문구: physical_motion "under 5 sentences", scene_composition "under 2", arm_pose "under 3", reasoning "under 5". 공개 주석의 2문장 이하 비율은 9–96%(`03` S1) | **차이** (3절과 다름) |
| D12 | 생성 토큰 상한 | 부록 A.3: 스크립트 기본 max_tokens = 256 | `dense_annotator.py` 643행 `max_tokens: int = 256` | **일치** |
| D13 | 측면 이름과 공개 하위 키 | 네 측면 | 공개 jsonl의 하위 키는 여섯 개(current_action, environment-simple, reasoning-short, agent_arm_state, dense, summary). 라우팅 표는 arm_pose를 `agent_arm_start_state`로, MolmoBot 표는 `agent_arm_state`로 씀 | **보충** |
| D14 | MolmoSpaces 개발 보상 표 | 표 6: Dev 6 벤치마크, 20회 | `runs/molmobot/reward_table_mix5_argmax/reward_table.json`: NextTo 값(.2778, .3333, .4444, .1667)은 18회 격자, 나머지는 20회 격자(`03` V12, K9) | **차이** |
| D15 | WAM 초기화와 스텝 | Cosmos-Predict 2.5 DiT, 160K 스텝(영상 80K + 전체 50K + 정렬 30K). 초기 가중치 미기재(부록 B.1) | `demian_wam/cosmos_predict2/experiments/base/action.py` 95, 314, 408행이 `checkpoints/DreamDojo/2B_pretrain/iter_000140000/`을 불러오고, 실험 이름은 `dreamdojo_<yaml 이름>`으로 등록(`demian_wam/README.md` 38행). README 104행 기본은 100K iters | **보충·차이** (초기 체크포인트가 논문에 없음, 스텝 수 다름) |
| D16 | instructor 입력 영상 | 첫 관측의 RGB 세 장(4.2절) | RoboCasa: `prepare_instructor_data_robocasa.py` 64–80행이 0번 프레임 세 카메라(agentview_left, agentview_right, eye_in_hand). MolmoBot: `prepare_instructor_data_molmobot.py` 6–12행이 외부·손목 두 장 | **일치** (RoboCasa), **차이** (MolmoBot) |

## 2. 주장 판정

| 번호 | 주장 | 근거 위치 | 재계산·대조 | 판정 |
|---|---|---|---|---|
| C1 | instructor가 RoboCasa 성공률을 기준선보다 5점 올린다 | 초록, 4.2절 | VLA 840 대 753/1700, Fisher p = 0.003, CMH p = 0.0009(과제당 100회 가정). WAM은 +1점, p = 0.35(`03` V5) | **확인** (VLA), WAM은 구분 안 됨 |
| C2 | instructor가 과제별 오라클과 3점 안쪽 | 초록, 4.2절 | 산술은 맞음. 오라클은 같은 시험으로 고른 최댓값이라 null에서도 +4.9점(VLA) 위로 나옴. 편향 보정 오라클 VLA 50.7, WAM 18.3(`03` T1–T3) | **부분**: 기준(오라클)이 위로 치우쳐 있음 |
| C3 | 오라클은 비자명하다, 어느 고정 측면도 지배하지 않는다 | 초록 (ii), 4.1절 | VLA "오라클 − 최고 고정 행" 5.5점은 null 꼬리 0.003, WAM 1.9점은 0.98. "1위 과제 수 최댓값"은 null과 같은 수준(p = 0.73). VLA 상호작용 dispersion 3.2, WAM 0.78(`03` V7, T1, T4) | **부분**: VLA는 잡음보다 크나 학습 변동과 구분 안 됨, WAM은 잡음과 구분 안 됨 |
| C4 | 이득은 학습된 과제별 선택에서 온다(무작위 측면 대비 +3.8점) | 4.2절, 표 8 | 개발 집합 값. 1,700회 격자에서 p = 0.028, 340회면 p = 0.36. 저장소의 instructor 표적은 고정 라우팅·argmax(D1–D2) | **부분** |
| C5 | 비동기 배치는 정책을 늦추지 않는다 | 4.2절, 표 3 | 49.0 대 49.5%, p = 0.78. 주입은 코드상 즉시 새 청크(D6) | **확인** (성공률), 주입 방식 서술은 코드와 다름 |
| C6 | composite 과제에 일반화한다 | 초록 (iii), 4.3절, 표 5 | 같은 프롬프트 방식 안 비교는 360회 가정에서 p ≥ 0.36. instructor 전체 과제 18%는 기준선-GT 19%보다 1점 낮음(`03` V10) | **부분** |
| C7 | 주석 계산을 넣어도 계산-성능 경계가 좋아진다(62% 적은 계산) | 초록 (iv), 1·4.4절 | 역산 합계 0.80e20 가운데 측면 1개 주석이 63%. 그림 5의 점별 값과 측면 수가 없어 재계산 불가(`03` V11) | **재계산 불가** (산술은 일관) |
| C8 | 1M 규모 MolmoBot에 적용 | 초록, 1·3절 | 공개 완전 궤적 542,321개, manifest 고유 743,260개(`03` V14) | **차이** (공개 자료와 수가 다름, 저자 확인 필요) |

## 3. 프로젝트 페이지와 논문의 차이 (확인 2026-12-24)

| 프로젝트 페이지 | 논문 v1 | 비고 |
|---|---|---|
| "+9 points on unseen composite tasks" | 표 5에서 +9점은 기준선-fix 13% 대 DeMiAn-dynamic(GT) 22%. 같은 방식 안에서는 +2점(fix), +3점(dynamic GT) | 프롬프트 방식과 정책을 함께 바꾼 비교 |
| "average +5 point lift (up to +37 on a single task)" | +5점은 instructor 행(RoboCasa VLA 평균), +37점은 Physical Motion 고정 행의 SlideDishwasherRack | 서로 다른 행 |
| "Applied to 1M+ robot clips" | 본문 "more than 1M" | 공개 주석은 542,321궤적(V14) |
| 비동기 주입 "at the next chunk boundary" | 같은 문장 | 코드는 즉시 새 청크(D6) |

그 밖의 수치 문장(44 → 49%, 2–3점, 46.6%와 +3.8점, 62%·1.3e20, 15 대 13%, 22 대 19%)은 본문과 같습니다. 코드 링크는 위 저장소를 가리킵니다.

## 4. 구현할 수 있는지

**판정: 논문 결과의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 할 수 없습니다. 측면마다 π0.5를 30K–40K 스텝(전역 배치 256) 따로 학습하고, WAM은 Cosmos-Predict 2.5 2B를 100K–160K 스텝 학습하며, instructor SFT는 GB200 4장을 씁니다. 평가에는 RoboCasa365와 MolmoSpaces 시뮬레이터, 주석에는 Qwen3-VL-30B-A3B 추론 서버가 필요합니다.**

- **이 맥에서 끝낸 것:** 표·본문 재계산과 검정(V1–V15), toy T1–T4, 공개 주석 표본 통계(S1–S5), 공식 코드 정적 대조(D1–D16). CPU 합계 약 5초.
- **이 맥에서 할 수 있는 것(측정 전):** 나머지 MolmoBot 주석 jsonl 세 개(660.6 + 177.0 + 143.8 MB)로 S1–S5를 네 설정 전체로 다시 재기(표준 라이브러리, 몇 분 추정). 라우팅 표·보상 표로 instructor 표적 분포를 규칙별(softmax, 고정 0.8, argmax)로 비교하는 계산.
- **설치·다운로드 승인이 필요한 것:** 체크포인트 `PEARLS-Lab/DeMiAn`(크기 확인 전, π0.5 체크포인트만으로 수 GB 추정), RoboCasa365 설치와 에셋(앞판 RoboCasa 에셋이 약 10 GB, 이번 판 크기 확인 전), 공식 평가 코드 실행(CPU MuJoCo에서 π0.5 추론은 에피소드당 수 분 이상 추정, 측정 전).
- **불가:** 표 2·7의 측면별 학습(행 × 정책 × 벤치마크마다 GPU 학습), 그림 5 확장 실험(1M 클립 학습, EgoVerse 중간 학습), 주석 파이프라인 전체(30B VLM 서버).
- **노력 추정:** 공개 체크포인트로 RoboCasa 한 과제를 CPU에서 평가하는 일은 설치 포함 1–2일, 표 2 한 행 재현은 GPU 기기에서 학습만 수십–수백 GPU 시간입니다. 모두 측정 전 추정입니다.
