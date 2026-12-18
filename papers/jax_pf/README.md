# JAX-PF (arXiv:2601.06079, Computer Physics Communications) 분석 노트

*Efficient GPU-computing simulation platform JAX-PF for differentiable phase field model* (arXiv v1, 2025-12-29)을 논문 수치 재계산, 공식 코드 정적 대조, 작은 토이로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(원문은 arXiv:2601.06079에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문의 속도 비교(A100 한 장 대 CPU 24코어)는 일반 노트북에서 재현할 수 없습니다.** GPU와 CUDA용 JAX가 필요합니다.
- **공식 코드의 작은 격자 실행은 JAX와 JAX-FEM을 설치하면 가능할 것으로 보입니다**(이 분석에서는 실행하지 않았습니다).
- **구조를 보여 주는 유한차분 토이는 numpy와 torch로 구현했고 몇 초에서 1분 안에 돕니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | JAX 설명, 방법, GPU 구조, 정량 주장 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산, 일관성 검사, 토이 결과 |
| `analysis/04_code_verification.md` | 공식 코드 대조와 구현 가능성 |
| `analysis/recompute.py` | 표와 그림 값 재계산 (numpy, 수 초) |
| `analysis/toy_vectorize.py` | 토이 1: 반복문 대 배열 연산 (numpy, torch, 5초) |
| `analysis/toy_stability_adjoint.py` | 토이 2: 안정 한계, 수반 대 FDM, 역전파 비용 (약 1분) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_vectorize.py
python3 analysis/toy_stability_adjoint.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에서 CC BY-NC-SA 4.0으로 공개되어 있어(arXiv abs 페이지 라이선스 링크 확인) 논문 그림은 쓰지 않았습니다.
- 공식 코드는 `github.com/SuperkakaSCU/JAX-PF`(GPL-3.0, 분석한 커밋 `408ace25b62c8f34cac50267da9024bbeffbdd80`)에 있습니다. 이 저장소에는 코드를 넣지 않았고 실행하거나 설치하지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
