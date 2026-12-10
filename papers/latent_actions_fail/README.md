# Why Latent Actions Fail (arXiv:2605.20223, NeurIPS 2026 포스터) 분석 노트

*Why Latent Actions Fail, and How to Prevent It* (arXiv v4, 2026-11-16)를 정리의 조건 점검, 표·그림 값 재계산, 선형 LAM 닫힌 해 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.20223에서 받을 수 있습니다). 공식 코드와 프로젝트 페이지는 2026-12-10 기준으로 확인하지 못했습니다.

## 구현 가능성 (요약)

- 이론 검증과 선형 LAM 닫힌 해 토이는 CPU에서 됩니다(`analysis/toy_linear_lam.py`, 약 50초).
- 선형 LAM SGD 재구현과 4x4 격자 세계 실험은 작은 신경망이라 노트북급 CPU에서 가능하다고 추정합니다(미측정).
- DCS cheetah-run은 `dm_control` 설치가 필요하고, Bridge V2와 OXE-AugE 실험은 GPU와 대용량 데이터가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 모형, 정리, 실험 수치, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 표 |
| `analysis/03_analysis.md` | 수치 재계산, 일관성 검사, 토이 결과 |
| `analysis/04_claim_verification.md` | 주장 대조, 구현 가능성, 저자 질문 |
| `analysis/recompute.py` | 재계산과 정리 조건 점검 (numpy, scipy, 수 초) |
| `analysis/toy_linear_lam.py` | 선형 LAM 닫힌 해 토이 (numpy, 약 50초) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/crop_figures.py` | 논문 그림 네 장을 원문 PDF에서 자름 (PDF는 직접 받아 `paper/paper.pdf`에 둠) |
| `report/figures/` | 그래프 네 장(우리가 그림)과 논문 그림 네 장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/toy_linear_lam.py
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv abs 페이지의 라이선스 링크 확인). 원문 PDF에 상충하는 권리 표시는 없습니다.
- 논문 그림 네 장(그림 2, 3의 (b)(c), 5, 6)은 저작자 표기와 함께 실었습니다("© 저자, CC BY 4.0, 출처 arXiv:2605.20223"). 데이터셋 프레임이 들어간 그림은 넣지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 가중치와 데이터셋은 받지 않았습니다.
