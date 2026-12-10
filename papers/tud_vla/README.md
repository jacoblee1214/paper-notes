# TUD (arXiv:2610.05025, NeurIPS 2026 포스터) 분석 노트

*Triggering Generalist Reasoning via Predictive Uncertainty for Dual-System VLA* (arXiv v2, 2026-10-12)를 표 재계산, 통계 검정, 공식 코드 정적 대조, 작은 토이로 분석한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2610.05025, github.com/hemin0806/TUD). 논문 그림은 쓰지 않았고 그래프는 모두 직접 그렸습니다.

## 구현 가능성 (요약)

- **호출 규칙은 모형 없이 구현해 확인했습니다.** `analysis/toy_null_calls.py`(numpy, 약 20초).
- **논문 수치의 재현(공식 JAX 코드, CUDA, VLA-Arena, 실로봇)은 일반 노트북에서 어렵습니다.** 체크포인트와 기준선 구현은 저장소에 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산 V1–V13, 토이 T1, 주장 판정 C1–C16 |
| `analysis/04_code_verification.md` | 공식 코드 대조(일치 M, 차이 D) |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_null_calls.py` | 토이: 정보 없는 신호의 호출 수 곡선 (numpy, 약 20초) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_null_calls.py
python3 analysis/plot_figures.py
```

`recompute.py`의 과제 수 검사는 공식 저장소(`git clone --depth 1 https://github.com/hemin0806/TUD repo`, 커밋 d60ddb9a44386b6de981169fface5addb693f95c)를 `repo/`에 받아 두면 함께 실행되고, 없으면 그 검사만 건너뜁니다.

## 출처와 라이선스

- 논문의 arXiv 라이선스 링크는 CC BY-NC-SA 4.0입니다. 그래서 논문 그림은 넣지 않았습니다.
- 공식 코드(Apache-2.0)는 정적으로 읽었고 실행하거나 설치하지 않았습니다. 이 저장소에는 코드를 넣지 않았습니다. 가중치와 데이터셋은 받지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 분석의 판단은 논문 v2 본문과 2026-12-10의 공개 저장소 상태 기준입니다. 저자 확인이 필요한 항목은 `analysis/04_code_verification.md` §5에 있습니다.
