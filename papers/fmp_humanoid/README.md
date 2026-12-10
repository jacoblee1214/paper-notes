# FMP (arXiv:2611.38630) 분석 노트

*FMP: Flow-Matching Motion Prior for Humanoid Control* (arXiv v1, 2026-11-28)을 표 재계산, 통계 검정, 주장 검증, 최적 속도장 토이로 분석한 자료입니다. 학회 표기는 확인하지 못했습니다(arXiv 코멘트와 논문, 프로젝트 페이지에 없음). 논문 원문 PDF는 넣지 않았고(arXiv:2611.38630에서 받을 수 있습니다) 논문 그림도 넣지 않았습니다. 그림은 우리가 표 값으로 새로 그린 것입니다.

## 구현 가능성 (요약)

- **논문 결과의 재현은 CUDA GPU와 실로봇이 필요해 일반 노트북에서는 어렵습니다.**
- **공식 코드는 공개되어 있지 않습니다**(프로젝트 페이지 "Coming soon", 2026-12-10 확인). 그래서 코드 대조 대신 주장 검증과 프로젝트 페이지 설정 파일 대조를 했습니다.
- **프라이어 학습(약 0.7 M 매개변수)과 투영 계산, 소형 과제의 투영 보상 실험은 가능합니다.** 최적 속도장 토이는 `analysis/toy_projection.py`(numpy, 1초 미만)로 확인했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, GitHub와 공개 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 일관성 검사, 토이 결과 |
| `analysis/04_claim_verification.md` | 주장 검증, 프로젝트 페이지 설정 대조, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산, Welch 검정, 식 검증, 비용 산술 (numpy, scipy, 수 초) |
| `analysis/toy_projection.py` | 토이: 최적 속도장에서의 투영 거동 (numpy, 1초 미만) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_projection.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스는 arXiv.org perpetual, non-exclusive license 1.0입니다(CC BY 아님). 그래서 논문 그림은 사용하지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 프로젝트 페이지 저장소에서는 데모 설정 파일(10 KB)과 파일 크기 메타데이터만 읽었습니다. 정책 가중치와 데이터셋 본문은 받지 않았습니다.
