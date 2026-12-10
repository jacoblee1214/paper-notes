# Dynin-Robotics (arXiv:2609.13053, NeurIPS 2026 포스터) 분석 노트

*Dynin-Robotics: Omnimodal Unified Diffusion Vision-Language-Action Model* (arXiv v1, 2026-09-11)을 표 재계산, 시행 수 민감도, 주장 검증으로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2609.13053에서 받을 수 있습니다). 논문 그림은 도식과 차트 네 장만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **전체 재현은 이 맥(Apple M4 Pro, 약 24 GiB, MPS)에서 불가능하고, 확인일(2026-12-10) 현재 공개된 코드와 가중치도 없습니다.**
- **표 재계산과 양자화 분해는 가능하고 끝냈습니다.** `analysis/recompute.py`, `analysis/toy_quantization.py`(수 초, numpy).
- 마스크 확산 디코더의 소형 재구현은 가능합니다(추정 1-2주, 측정 전).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치 |
| `analysis/02_prior_work.md` | 선행 계보, 코드 저장소 표 |
| `analysis/03_analysis.md` | 재계산 V1-V12, 일관성 K1-K8, 토이 T1 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C24, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_quantization.py` | 균일 행동 양자화 토이 (numpy, 수 초) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 그래프 네 장(우리가 그림)과 논문 그림 네 장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_quantization.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 링크 확인). 원문 PDF의 저작권 표시는 찾지 못했습니다.
- 논문 그림 네 장(그림 2, 5, 7(a)(b), 9)은 저작자 표기와 함께 실었습니다("© 저자, CC BY 4.0, 출처 arXiv:2609.13053"). 사진, 시뮬레이션 화면, 데이터셋 프레임이 있는 그림은 넣지 않았습니다.
- 저장소 `github.com/AIDASLab/Dynin-Robotics`에는 확인일 현재 README와 그림만 있습니다. 이 저장소에는 코드를 넣지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 가중치와 데이터셋은 받지 않았습니다.
