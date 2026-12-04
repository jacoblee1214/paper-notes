# NDPP-Grasp (arXiv:2606.02432, NeurIPS 2026 포스터) 분석 노트

*NDPP-Grasp: Non-Differentiable Physical Plausibility Constraint-Guided Task-Oriented Dexterous Grasp Generation* (arXiv v2, 2026-10-30)을 표 재계산, 이론 점검, 1차원 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2606.02432에서 받을 수 있습니다). 논문의 arXiv 라이선스가 CC BY가 아니라서 **논문 그림은 넣지 않았고**, 우리가 그린 그래프만 넣었습니다.

## 구현 가능성 (요약)

- **공식 코드가 확인되지 않았습니다**(2026-12-05 기준). 논문 체크리스트도 코드를 공개하지 않는다고 답합니다. 그래서 코드 대조 대신 주장 대조(`analysis/04_claim_verification.md`)를 씁니다.
- **논문 수치의 재현은 이 맥에서 불가입니다.** 백본(DexGYS 등) 학습과 Isaac Gym 평가가 CUDA 전제이고, NDPP-Grasp 자체 코드도 없습니다.
- **핵심 식의 소형 구현과 비교는 가능합니다.** 1차원 토이(`analysis/toy_ndpp_1d.py`, numpy, 약 5분)로 식 6, 55, 57을 정확해와 비교했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, GitHub 표 |
| `analysis/03_analysis.md` | 표 재계산, 일관성 검사, 이론 점검, 토이 결과 |
| `analysis/04_claim_verification.md` | 주장 C1–C16 대조 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_ndpp_1d.py` | 1차원 토이 (numpy, 약 5분) |
| `analysis/plot_figures.py` | 그래프 생성 |
| `report/figures/` | 우리가 그린 그래프 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_ndpp_1d.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 non-exclusive distribution 라이선스로 올라 있습니다(abs 페이지의 라이선스 링크 확인). 이 때문에 논문 그림은 넣지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 공식 코드, 가중치, 데이터셋은 받지 않았습니다. 비교용으로 DexGYS와 DexTOG 원 논문의 표 값을 참고했습니다.
