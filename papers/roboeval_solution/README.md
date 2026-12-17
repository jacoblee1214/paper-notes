# Off-Policy RL with Online Inference Tuning: 1st Place Solution to the CoRL 2026 RoboEval Challenge (arXiv:2611.11464) 분석 노트

*RoboEval 챌린지 1위 해법 보고서* (arXiv v2, 2026-11-24)를 표 재계산, 공식 코드 정적 대조, 작은 numpy 토이로 분석한 자료입니다. CoRL 2026 RoboEval 챌린지(워크숍 챌린지 Track 2) 기술 보고서이며 CoRL 공식 채택 논문 목록에는 없습니다. 논문 원문은 넣지 않았습니다. 리포트 PDF에는 논문 도식·그래프 네 장(Fig. 3, 5, 6, 7)이 들어 있고, 논문의 arXiv 라이선스가 CC BY 4.0이라 그림마다 출처(© 저자, CC BY 4.0, arXiv:2611.11464)를 붙였습니다. 나머지 그래프 세 장은 이 노트 작성자가 그렸습니다.

## 구현 가능성 (요약)

- **논문 수치의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 불가능합니다.** 트레이너 약 600 GPU-시간(H200, 8 B300), 시연 데이터 약 96–102 GB, JAX CUDA 13이 필요합니다. 체크포인트(약 4.5 GB)는 받지 않았습니다.
- **점수 선형화와 Thompson 튜너는 numpy로 구현할 수 있습니다.** 튜너 토이는 약 25초에 돕니다. MuJoCo 소형 축소판은 조건부로 가능합니다(노력 2–4주 추정, 처리량 미측정).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 데이터, 결과, 주장과 증거의 틈, 버전 차이, 프로젝트 페이지 대조 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, GitHub와 자료 표 |
| `analysis/03_analysis.md` | 점수식·평균·정수·단계 진행도 재계산(V1–V12), 시드 수와 순위(토이 1), 튜너(토이 2) |
| `analysis/04_code_verification.md` | 논문과 공식 코드의 대조, 차이 D1–D14, 구현 가능성, 저자 질문 |
| `analysis/recompute.py` | 표 재계산과 일관성 검사 (numpy, scipy, 1초 미만) |
| `analysis/toy_eval_noise.py` | 토이 1: 시드 수와 순위 판별 (numpy, 1초) |
| `analysis/toy_tuner.py` | 토이 2: Thompson 튜너의 에피소드 수 요구 (numpy, scipy, 약 25초) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_eval_noise.py
python3 analysis/toy_tuner.py
python3 analysis/plot_figures.py
```

`recompute.py`의 V10(표 3 대 설정 파일)은 공식 저장소를 `git clone https://github.com/IliaLarchenko/RoboEvalSolution repo && git -C repo checkout 75c48992d1336075769daaeb1763765bc5111809`로 받은 `repo/`가 있을 때만 실행되고, 없으면 건너뜁니다.

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(abs 페이지 라이선스 링크 확인, 2026-12-17). 리포트의 논문 그림은 도식과 그래프만이고, 시뮬레이터 장면과 시연 프레임은 넣지 않았습니다.
- 공식 코드(https://github.com/IliaLarchenko/RoboEvalSolution)는 Apache-2.0입니다. 이 분석에서는 실행하거나 복사하지 않고 정적으로만 읽었습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 노트 작성자가 만들었습니다.
- 모델 가중치와 데이터셋은 받지 않았습니다.
