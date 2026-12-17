# Contact Harness (arXiv:2611.29377) 분석 노트

*Contact Harness: Enabling VLM Agents to Perform Contact-Rich Manipulation* (arXiv v1, 2026-11-22, 학회 표기 없음)을 표 재계산, 통계 검정, 공식 코드 정적 대조, 1축 토이로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). 원문은 arXiv:2611.29377에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **실로봇 재현(표 1–3)은 불가입니다.** Rokae 하니스와 촉각 코드가 공개되지 않았고 장비가 필요합니다.
- **Contact-4 시뮬에서 Contact Harness를 돌리는 것은 조건부입니다.** Linux와 NVIDIA GPU, 모델 API, 터미널 코딩 에이전트가 필요하고 시행당 약 1.5 M 토큰입니다.
- **알고리즘 1(소프트/하드 한계 절단)의 1축 토이는 가능하고 완료했습니다.** `analysis/toy_soft_limit.py`(1초 안팎, numpy).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 버전 확인 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산, 통계, 토이, 주장 판정 |
| `analysis/04_code_verification.md` | 공식 코드 대조, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_soft_limit.py` | 토이: 1축 소프트 한계 절단 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_soft_limit.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(arxiv.org/licenses/nonexclusive-distrib/1.0)입니다. 그래서 논문 그림은 쓰지 않고 표를 다시 그린 그래프만 넣었습니다.
- 공식 코드는 `github.com/NTUMARS/Contact-Harness`(MIT)에 있고 분석 커밋은 `5827438a166667f5eb24761e2d37827b59cc64f7`입니다. 이 폴더에는 코드를 넣지 않았고, 정적으로 읽기만 했습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 데이터셋과 가중치는 받지 않았습니다.
