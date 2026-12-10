# Metric-VLA (arXiv:2611.37830) 분석 노트

*Metric-VLA: Closing the Loop Between 3D Object Pose and Action* (arXiv v1, 2026-11-27)을 표 재계산, 통계 검정, 주장 검증, 정지 정책 토이로 분석한 자료입니다. 학회 표기는 확인하지 못했습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.37830에서 받을 수 있습니다). 논문 그림은 넣지 않았고 모든 그래프는 이 저장소 작성자가 그렸습니다.

## 구현 가능성 (요약)

- **논문 수치의 재현은 이 맥(Apple M4 Pro, 약 24 GiB, MPS, CUDA 없음)에서 불가능합니다.** 공식 코드, 가중치, LIBERO-Pose, ROP를 2026-12-10 기준 확인하지 못했고 학습은 H100 4장 규모입니다.
- **축소한 개념 검증은 조건부로 가능합니다.** 포즈 토큰 계산, IMM 합성 추적 토이, MuJoCo 소형 폐루프 비교는 새 설치 없이 CPU에서 가능하다고 봅니다(측정 전 추정).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 확인할 점 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소와 관련 자료 표 |
| `analysis/03_analysis.md` | 표 재계산(V1–V14), 구간과 검정, 정지 정책 토이 |
| `analysis/04_claim_verification.md` | 주장 C1–C17 검증, 코드 공개 후 확인할 항목, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_static_policy.py` | 토이: 정지 정책의 오차와 성공 판정 통과율 (numpy, 1초 미만) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 |
| `report/figures/` | 그래프 세 장 (우리가 그림) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_static_policy.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스로 공개되어 있습니다(arXiv abs 페이지의 license 링크 확인, CC BY 아님). 그래서 논문 그림을 이 자료에 넣지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 프로젝트 페이지는 https://colin-de.github.io/Metric-VLA/ 입니다. 공식 저장소에는 2026-12-10 기준 구현 코드가 확인되지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
