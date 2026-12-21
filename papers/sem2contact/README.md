# Semantics-to-Contact (S2C) (arXiv:2611.07532, NeurIPS 2026) 분석 노트

*Semantics-to-Contact: A Stagewise Framework for Robust Contact-Rich Manipulation* (arXiv v1, 2026-11-05, NeurIPS 2026 포스터)를 표 재계산과 검정(Wilson, Fisher, Mantel-Haenszel, Holm, 검정력), 일관성 검사, 작은 CPU toy(영역 지정 + 잔차 탐색), 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.07532에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 결과의 재현에는 실로봇이 필요합니다.** Agile Diana 힘 제어 팔, SpaceMouse, 깊이 카메라, 과제 물체, VLM 서버와 RL용 GPU가 필요하고, 공식 코드 저장소는 2026-12-21 기준 확인하지 못했습니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 미만, toy는 약 7초입니다. GPU가 필요 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험 표 1–6, 주장과 증거의 틈 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 표 재계산 V1–V6, 일관성 검사 K1–K18, toy T1 |
| `analysis/04_claim_verification.md` | 주장 C1–C20 판정, 프로젝트 페이지와의 차이 D1–D4, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy) |
| `analysis/toy_region_residual.py` | 희소 보상 CEM으로 전역 탐색 대 영역 지정 + 잔차, 포인팅 잡음과 성공 상한 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2611.07532v1 && pdftotext -layout paper/paper.pdf paper/paper.txt   # 행 번호 찾기에만 필요
python3 analysis/recompute.py
python3 analysis/toy_region_residual.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0(arXiv)입니다. 이 자료에는 논문 그림을 넣지 않았고, 그래프는 모두 논문 표 값과 toy 결과로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
