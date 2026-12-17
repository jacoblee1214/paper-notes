# 02. 선행 연구, 구성 요소의 출처, 자료 표

## 1. 계보와 가까운 대안

이 해법은 새 알고리즘이라기보다 **저자 자신의 이전 대회 해법을 점수 하나에 맞춰 다시 쓴 것**입니다. 본문(1, 3, 4절)이 말하는 계보는 다음과 같습니다.

1. **BEHAVIOR 2025 챌린지 1위 해법**(Larchenko, Zarin, Karnatak, arXiv:2512.06951, 참고 문헌 6): π0.5 기반 정책에 상관 흐름 잡음, 청크 간 소프트 인페인팅, 이점 조건화를 얹은 구조의 원형. 본문은 "architecture inherited from LeHome solution and our winning BEHAVIOR 2025 solution"이라고 씁니다(3절).
2. **LeHome 챌린지 해법**(Larchenko, arXiv:2606.27163, 참고 문헌 2): "모델 자신의 가치로 감쇠한 기준선"(α = Cov(G, V̂)/Var(V̂))과 에피소드마다 추론 파라미터를 뽑는 루프를 제안했고, 이 보고서는 이를 "carried over"라고 합니다(초록, 3절). 이 해법의 일반 부분(0.85 RDS까지)은 LeHome 해법을 "as it was" 가져온 것입니다(7절).
3. **π0.6\* RECAP**(Physical Intelligence, arXiv:2511.14759, 참고 문헌 9): 이점 토큰 + CFG. 본문은 "inspired by RECAP, with many small differences"라고 합니다(4절).
4. **AWR**(Peng 외, 참고 문헌 8), **GAE**(Schulman 외, 참고 문헌 7): 이점 계산과 샘플링 가중.
5. **실시간 청킹/인페인팅**(Black, Galliker, Levine, 참고 문헌 14), **FAST**(Pertsch 외, 참고 문헌 13), **모델 수프**(Wortsman 외, 참고 문헌 15), **Thompson 표집**(Russo 외, 참고 문헌 11), **CFG**(Ho, Salimans, 참고 문헌 10): 추론 단계와 최종 모델 구성.
6. **RoboEval**(Wang 외, arXiv:2507.00435, 참고 문헌 1): 벤치마크, 시뮬레이터, 시연, 공식 채점기.

### 가까운 대안(논문이 비교하지 않은 것)

| 접근 | 이 해법과의 차이 |
|---|---|
| 시연만으로 모방 학습 + 큰 N 샘플링 | RL 없이 Q 헤드 대신 보상 모델만으로 재순위. 논문은 이 대조군을 싣지 않음 |
| 온라인 PPO 계열 RL(흐름 정책) | 이 루프는 AWR/RECAP이라 롤아웃 데이터를 오프폴리시로 재사용. 비교 실험 없음 |
| 스크립트 시연만 대량 생성(RL 없음) | 8절은 "스크립트는 정책으로 제출할 수 없다"고 하지만, 스크립트 시연만으로 모방한 정책의 점수는 보고하지 않음 |
| 추론 파라미터를 사람이 탐색 | 표 2는 튜너가 얻은 답만 보여 주고 사람 탐색, 무작위 탐색과의 비교는 없음 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 보고서에서 달라진 점 |
|---|---|---|
| 기반 모델 | π0.5 / openpi(참고 문헌 5) | SigLIP 16 패치, 카메라별 투영, 상태·속도 토큰, 과제 토큰, 값/Q 질의 토큰(4절) |
| 이점 조건화 | RECAP(참고 문헌 9) | 음의 이점은 항상 중립, 양의 이점은 중립 확률 0.5→0.1(4절) |
| 점수 정확 보상 | LeHome 해법(참고 문헌 2) | RDS를 선형화(∇RDS·Δm), 완료도 성형 Φ(3절) |
| 가치 헤드, Q 헤드 | 이 보고서 | 17차원 가치 벡터(성공, 5단계, 11 행동), Q−V 잔차 학습(4절) |
| 추론 파라미터 튜너 | LeHome 해법 + Thompson 표집 | 가우시안 봉우리 가법 모형, 과제 공유 + 편차(3절) |
| 청크 인페인팅 | 참고 문헌 14 | 소프트/하드 고정, 이월 길이를 파라미터로(4절) |
| 스크립트 시연 | 이 보고서 | 과제 8개 전용 상태 기반 컨트롤러, 에이전트 루프로 개발(5절) |
| 복구 에피소드 | 이 보고서 | 실패 지점 재생 후 정책/스크립트 연속(5절) |
| 가중치 평균 | 모델 수프(참고 문헌 15) | 두 체크포인트 0.65/0.35(7절) |

## 4. GitHub와 자료 (확인 2026-12-17)

| 자료 | 링크 | 라이선스 | 별 / 마지막 활동 | 비고 |
|---|---|---|---|---|
| **공식 코드** (RoboEvalSolution) | https://github.com/IliaLarchenko/RoboEvalSolution | Apache-2.0 | 별 43, 포크 1, 커밋 4, 마지막 push 2026-11-26 | `repo/` 얕은 clone, 커밋 `75c48992d1336075769daaeb1763765bc5111809`(2026-11-27), 정적 읽기만 |
| 체크포인트 | https://huggingface.co/IliaLarchenko/RoboEvalSolution | apache-2.0(태그) | 좋아요 2, 수정 2026-11-26 | 파일 합계 약 4.5 GB(API 메타데이터), 받지 않음 |
| 프로젝트 페이지 | https://ilialarchenko.com/projects/roboeval2026/ | - | - | 논문과 같은 표, 영상. 2026-12-17에 열람 |
| RoboEval (벤치마크, 공식 채점기) | https://github.com/Robo-Eval/RoboEval | GitHub 표기 Apache-2.0 | 별 73, 마지막 push 2026-10-22 | 챌린지 태그 `corl2026-challenge`(c8b7959). 이 코드는 서브모듈로 고정되어 clone에 들어 있지 않음. 챌린지 페이지는 "MIT"라고 적음 |
| openpi | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | 별 15,015 | 코드가 `c23745b`로 고정한 서브모듈, 패치 2개 |
| LeHome 해법 | https://github.com/IliaLarchenko/lehome_solution | Apache-2.0 | 별 142 | 같은 저자의 이전 해법(이 코드의 출발점) |
| 시연 데이터셋 | https://huggingface.co/datasets/helen9975/roboeval_ee_delta_20hz_scaled | HF 태그 없음, 챌린지 페이지는 MIT | - | 평가 변형 약 31 GB, 전체 30변형 약 102 GB(챌린지 페이지), README는 약 96 GB. 받지 않음 |
| 챌린지 페이지 | https://robo-eval.github.io/challenge.html | - | - | 최종 결과 표가 논문 표 6과 같음 |
| 영상 | https://youtu.be/3N8kYqua924, https://youtu.be/LhbqENZuh1o | - | - | 저장소 README가 링크. 열지 않음 |

- 저장소는 4커밋입니다(첫 커밋 2026-11-10). 챌린지 기간 중의 개발 이력은 저장소에 없습니다.
- 코드와 체크포인트의 라이선스는 논문 8절, 프로젝트 페이지, 저장소 LICENSE에서 모두 Apache-2.0으로 일치합니다.
