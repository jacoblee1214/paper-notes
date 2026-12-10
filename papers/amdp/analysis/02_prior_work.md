# 02. 선행연구와 구성 요소의 출처

번호 [n]은 논문 v2의 참고문헌 번호입니다.

## 1. 계보

```
최대 엔트로피 RL (SAC [43, 44, 45])  ─── 정책 π*(a|s) ∝ exp(Q/α), 소프트 Bellman
   │
   ├─ 확산 정책을 RL에 쓰는 방법 (온라인)
   │    ├─ reverse-KL을 사슬 전체로 역전파:  DACER [110], DIME [14], FLAC [68], TruDi [56]
   │    ├─ Q 가중 회귀 (중요도):            QVPO [24], DPMD/SDAC [69], MaxEntDP [31], MFPO [32], FMER [39]
   │    ├─ Q-score 맞추기 (Langevin 계열):   QSM [86] (+ 편향 [38, 54])
   │    └─ 정책 경사 (PPO류):               DPPO [88], FPO [72], GoRL [117]
   │
   ├─ 확률 최적 제어(SOC)와 경로 측도:  Schrödinger bridge, Path Integral Sampler [118], Föllmer flow [106]
   │    └─ adjoint matching (AM) [28] ──→ reciprocal AM / Adjoint Sampling [47] ──→ **AMDP (이 논문)**
   │         └─ QAM [59] (Q-learning with adjoint matching, 오프라인→온라인 미세조정)
   │
   └─ 온폴리시 병렬 RL의 기반:  REPPO [108] (HL-Gauss 크리틱, 보조 손실, KL 신뢰 영역), PPO [94], SPO [113]
```

**한 줄 위치.** AMDP는 DIME류의 최대 엔트로피 확산 정책(reverse-KL)에서 사슬 역전파를 AM의 회귀 목표로 바꾸고, 그 목표를 REPPO의 온폴리시 파이프라인에 넣은 방법입니다. 새 이론 요소는 (1) X_0 = 0 기준 과정에서의 reciprocal AM을 소프트 Q 목표에 적용한 것, (2) erf 소거 squashing, (3) 경로 측도 엔트로피 하한입니다.

### 가장 가까운 대안

| 방법 | 학습 신호 | 엔트로피 | 사슬 역전파 | 설정 | AMDP와의 차이 (논문 §3 서술) |
|---|---|---|---|---|---|
| DIME [14] | 사슬 전체 reverse-KL | 하한(원리적) | 필요 | 온/오프 | 같은 MaxEnt 설정, 갱신이 단계 수에 비례. 실험에서 16단계 갱신이 AMDP의 약 10배 (`03` V2) |
| TruDi [56] | DIME의 온폴리시 확장 | 하한 | 필요 | 온폴리시 | 결합 사슬에 신뢰 영역. 실험 비교는 DIME만 포함 |
| FLAC [68] | 운동에너지 정규화 브리지 정합 | 기준 주변을 균등으로 근사 | 필요 | (논문에 명시 없음) | 역시 사슬 역전파, 기준 주변 근사 |
| QSM [86] | Q-score를 직접 score에 맞춤 | 없음(잡음 주입) | 불필요 | 오프폴리시 | 편향 [38, 54], 탐험은 가우시안 잡음 |
| QAM [59] | AM으로 행동 사전분포를 Q 기울임 쪽으로 미세조정 | 사전정책이 암묵적으로 제어 | **adjoint ODE를 거꾸로 풂(역전파와 동등)** | 오프라인→온라인 | 사전학습 정책과 도메인별 온도 필요. 논문은 "설정이 달라 실험 비교 불가"라고 서술 |
| DPPO [88], FPO [72] | 확산/흐름 정책에 PPO | 없음 또는 간접 | 중간 상태 저장 필요 | 온폴리시 | AMDP는 목표 분포가 정의됨(exp Q/α) |
| GoRL [117] | 잠재 공간 PPO | 잠재 공간에서만 | 사슬 저장 불필요 | 온폴리시 | 행동 분포의 목표 정의 없음 |
| REPPO [108] | 가우시안 + 경로 미분 + KL 신뢰 영역 | 가우시안 엔트로피 | 해당 없음 | 온폴리시 | 기반 코드와 가장 강한 비교 대상. 실험에서 갱신 시간 1.05–1.12배 |

## 2. 구성 요소별 출처

| 구성 요소 | 위치 | 출처 | 이 논문의 기여 여부 |
|---|---|---|---|
| 최대 엔트로피 목적, soft Q, 에너지 기반 최적 정책 | 식 (1)–(3) | Haarnoja 외 [43, 44] | 아님 |
| SDE 정책, 경로 측도, Girsanov | 식 (5), (23) | Øksendal [77], Nüsken & Richter [76] | 아님 |
| 메모리 없는 기준 과정에서 SB의 분리 | §2, 식 (7) | Domingo-Enrich 외 [28], Vargas 외 [106], Zhang & Chen [118] | 아님 (X_0 = 0 선택은 [47, 106, 118]을 따름) |
| adjoint matching 손실과 고정점 | 식 (8) | Domingo-Enrich 외 [28] | 아님 |
| reciprocal AM (시뮬레이션 없는 회귀) | 식 (9), (10) | Havens 외 [47] | 아님 (소프트 Q 목표 적용이 기여) |
| 소프트 Q 종단 비용으로의 적용 | 식 (7), (14) | 이 논문 | **기여** |
| erf squashing과 k 스케일 소거 | 식 (13), (80), Remark E.1 | 이 논문 | **기여** (tanh는 [44]) |
| 경로 측도 엔트로피 하한 | 명제 4.1, 식 (15) | 이 논문 (증명은 Girsanov + 데이터 처리 부등식) | **기여** (DIME [14]의 하한과 유사한 계열) |
| 신뢰 영역 라그랑지안과 고정점 보존 | 식 (17), (18), 명제 4.2 | 이 논문 (쌍대 갱신은 REPPO [108]를 따름) | **기여** |
| 온도 자동 조정 | 식 (68), (69) | Haarnoja 외 [45], DIME [14], REPPO [108] | 아님 (대리 엔트로피에 적용) |
| 온폴리시 파이프라인, HL-Gauss, 보조 손실, TD(λ) | 알고리즘 2 | REPPO [108], HL-Gauss [34] | 아님 |
| 기하 노이즈 스케줄, 1/σ 손실 가중, 출력 σ 스케일 | 부록 E.8 | 이 논문 (가중은 [47]) | 구현 세부 |
| 잔차 AdaLN actor (DiT식) | 부록 G.1 | DiT [83] | 아님 |
| Best-of-N 평가 | §5, 그림 2 | [15, 32, 33, 37, 46, 52, 71] | 아님 |
| IQM, 층화 부트스트랩 | §5 | Agarwal 외 [1] | 아님 |

## 4. 공식 코드와 저장소 표

| 저장소 | 관계 | 라이선스 | 별 | 최근 push | 대조 기준 | 상태 |
|---|---|---|---|---|---|---|
| [serathilg/amdp](https://github.com/serathilg/amdp) | **공식 구현** (JAX와 PyTorch, `src/jaxrl`, `src/torchrl`) | `LICENCE` 파일(MIT, REPPO의 MIT 고지 포함). GitHub API는 NOASSERTION | 0 | 2026-11-05 | `843eb982a0114dbb8b37d69c0ea6f957eff6f8af` (커밋 1개, "Release") | 정적 읽기만 (`repo/`, 실행 안 함) |
| [ALRhub/amdp-website](https://github.com/ALRhub/amdp-website) | 프로젝트 페이지 소스 (`alrhub.github.io/amdp-website/`) | 없음 (API null). 페이지 하단에 템플릿 CC BY-SA 4.0 링크 | 0 | 2026-11-05 | — | 페이지 HTML만 읽음 |
| [cvoelcker/reppo](https://github.com/cvoelcker/reppo) | 기반 코드 REPPO (온폴리시 파이프라인) | NOASSERTION | 63 | 2026-08-23 | — | 확인만 |
| [ALRhub/DIME](https://github.com/ALRhub/DIME) | 기준선 DIME (reverse-KL 확산 정책) | MIT | 41 | 2025-08-26 | — | 확인만 |
| [akanazawa/fpo](https://github.com/akanazawa/fpo) | 기준선 FPO의 구현 (참고문헌 [72]의 저자 저장소로 추정) | 없음 (API null) | 484 | 2026-01-13 | — | 확인만 |
| [irom-princeton/dppo](https://github.com/irom-princeton/dppo) | 기준선 DPPO | MIT | 882 | 2025-02-04 | — | 확인만 |
| [ColinQiyangLi/qam](https://github.com/ColinQiyangLi/qam) | QAM 공식 | MIT | 136 | 2026-05-11 | — | 확인만 |
| [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground) | 벤치마크 MuJoCo Playground | Apache-2.0 | 2,380 | 2026-12-09 | — | 확인만 |
| [mani-skill/ManiSkill](https://github.com/mani-skill/ManiSkill) | 벤치마크 ManiSkill3 | Apache-2.0 | 3,579 | 2026-08-04 | — | 확인만 |
| [carlosferrazza/humanoid-bench](https://github.com/carlosferrazza/humanoid-bench) | 벤치마크 HumanoidBench (공식 저장소는 서브모듈로 포크 `serathilg/humanoid-bench` 브랜치 `update_mujoco`를 가리킴) | NOASSERTION | 808 | 2025-09-18 | — | 서브모듈은 받지 않음 |

- 별, 최근 push, 라이선스는 2026-12-10 `gh api` 결과입니다. 공식 구현의 저장소 크기는 GitHub API 기준 136 KB이고 파일 164개, 서브모듈 하나(HumanoidBench 포크)가 있습니다.
- 사전학습 가중치, 학습 로그, 데이터는 저장소에서 확인하지 못했습니다(받을 대상 없음).
- 공식 저장소는 AMDP의 온폴리시 학습기(JAX, PyTorch)와 OU 변형, 테스트, 실험 설정 아카이브를 담고 있고 오프폴리시 실험, reverse-KL 목적함수, 기준선 구현은 담고 있지 않습니다 (`04` D14, D15).
