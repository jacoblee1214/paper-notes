# Where Do Today's Agentic Robots Succeed and Fail? 분석 노트

Manling Li의 LinkedIn 글(2026-11-25, https://www.linkedin.com/pulse/where-do-todays-agentic-robots-succeed-fail-manling-li-7wq9c)의 수치를 인용 논문(arXiv:2611.12177 v1, arXiv:2609.24170 v3), EFE 프로젝트 블로그, 사이트 집계와 대조한 자료입니다. 글과 논문 원문은 넣지 않았습니다. 글의 그림은 쓰지 않았고 그래프는 모두 새로 그렸습니다.

## 구현 가능성 (요약)

- **글의 실험은 이 맥에서 구현할 수 없습니다.** 상용 코딩 에이전트 호출, EFE 스위트 전체, GPU 렌더링이 필요합니다.
- **수치 재계산과 toy는 구현했고 완료했습니다.** `analysis/recompute.py`, `analysis/toy_rasch.py` 모두 1초 미만입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 글 구조와 주장 C1–C23 |
| `analysis/02_prior_work.md` | 계보, 코드·자료 표, 버전 이력 |
| `analysis/03_analysis.md` | 수치 재계산 V1–V14, 값 차이 K1–K15, Rasch toy |
| `analysis/04_claim_verification.md` | 주장 판정 |
| `analysis/recompute.py` | 재계산 (numpy, scipy). 입력 자료 경로는 파일 머리말에 있습니다 |
| `analysis/toy_rasch.py` | Rasch 귀무 모형 toy |
| `analysis/plot_figures.py` | 그래프 세 장 생성 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py   # 인용 논문의 텍스트(paper/cited/)와 사이트 집계(data/exam.json)가 필요합니다. 없는 입력은 건너뜁니다
python3 analysis/toy_rasch.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 글: 저자 Manling Li의 저작물. 짧은 구절만 인용했습니다.
- EFE 논문 arXiv:2611.12177은 CC BY 4.0, RoboDojo 평가 논문 arXiv:2609.24170은 arXiv 비독점 배포 라이선스입니다. 두 논문의 그림은 쓰지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, toy, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 가중치와 데이터셋은 받지 않았습니다. 사이트 집계 파일(약 356 KB)과 프로젝트 블로그 본문만 받았습니다.
