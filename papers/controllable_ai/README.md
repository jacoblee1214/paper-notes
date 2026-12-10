# Controllable AI (arXiv:2611.35180) 분석 노트

*Controllable AI: Generative Models as Dynamical Systems That We Can Control* (arXiv v1, 2026-11-25)의 핵심 식을 다시 유도하고, 가정을 점검하고, 작은 수치 토이로 확인한 자료입니다. 학회 표기는 없습니다(arXiv). 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.35180). 논문 그림은 쓰지 않았고 그래프는 모두 직접 그렸습니다.

## 구현 가능성 (요약)

- **식과 도구의 핵심은 작게 구현하고 확인할 수 있습니다.** `analysis/toys.py`(numpy, 약 3초)로 확인했습니다.
- **논문이 인용한 실모델 결과(대형 언어 모델 조향, VLA 시뮬레이션, 최적 제어 언어 생성)의 재현은 일반 노트북에서 어렵습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 네 축 지도, 주장 목록, 인용 수치, 표기 불일치 |
| `analysis/02_prior_work.md` | 계보, 출처, 관련 코드 표 |
| `analysis/03_derivations.md` | 식 유도, 가정 점검, 토이 K1–K7 |
| `analysis/04_claim_verification.md` | 인용 수치 재확인 V1–V4, 주장 판정 C1–C13, 구현 가능성 |
| `analysis/toys.py` | 토이 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/toys.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스 링크는 비독점 배포 라이선스(arXiv.org perpetual, non-exclusive license)이고 PDF 첫 쪽에 IEEE 권리 표기가 있습니다. 그래서 논문 그림은 넣지 않았습니다.
- 논문 전용 코드 저장소는 2026-12-10 기준 확인하지 못했습니다. 관련 논문 GenCtrl의 공개 코드(github.com/apple-aiml-research/ml-genctrl)는 표본 수 식을 대조하기 위해 정적으로만 읽었고 실행하거나 설치하지 않았습니다. 이 저장소에는 코드를 넣지 않았습니다.
- 인용한 수치와 식은 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 분석의 판단은 논문 v1 본문과 2026-12-10의 공개 자료 기준입니다. 저자 확인이 필요한 항목은 `analysis/04_claim_verification.md` §1과 §3에 있습니다.
