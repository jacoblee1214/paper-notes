# Robot Demonstration Videos Should Include Transparency Disclosures (arXiv:2611.18982, NeurIPS 2026) 분석 노트

*Robot Demonstration Videos Should Include Transparency Disclosures* (Nozomi Nakajima; arXiv v2, 2026-11-24, v1 2026-11-13과 비교; NeurIPS 2026 포스터, 입장문)를 표·본문 재계산, 그림 라벨 판독, CPU toy 셋, 주장 대조(C1–C20)로 분석한 자료입니다. 응답 자료와 분석 코드 저장소 링크는 논문에 없어(2026-12-23 확인) 집계 수치만 썼습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.18982에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **설문 실험의 재현에는 6개국 조사 패널(9,341명), IRB, 번역 설문과 자극 영상이 필요합니다.** 응답 원자료가 없어 표 1·그림 2·3의 회귀를 다시 돌릴 수 없습니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산 1초 안, toy 약 13초입니다. GPU나 로봇은 필요 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판·학회·라이선스, 전문가 설문, 실험 설계, 결과, 제안 기준, 주장과 근거의 틈, 한계, 판 이력 |
| `analysis/02_prior_work.md` | 계보, 분석 방법의 대안, 기존 공개 규정과의 비교, 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V13, toy T1–T3, 일관성 검사 K1–K11 |
| `analysis/04_claim_verification.md` | 주장 판정 C1–C20, 판 사이 차이, 구현 가능성 |
| `analysis/recompute.py` | 표·본문·그림 라벨 재계산 (numpy, scipy) |
| `analysis/toy_inference.py` | toy: 군집 표준오차, 고정효과 식별, 신호 탐지 (numpy, scipy) |
| `analysis/figure_ocr.swift` | 그림 비트맵 라벨 OCR (macOS Vision) |
| `analysis/plot_figures.py` | 그래프 네 장과 글자 상자 검사 (numpy, matplotlib) |
| `analysis/*_results.*` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2611.18982v2 && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/toy_inference.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0입니다. 그래도 그래프는 모두 논문 수치, 그림 라벨 판독 값, toy 결과로 다시 그렸고, 논문 그림·설문 화면·영상 프레임은 넣지 않았습니다.
- `analysis/figure_ocr_results.tsv`는 논문 그림 1a·2a·2b·3a·3b의 축·막대·계수 라벨 글자를 OCR로 읽은 결과입니다(© 저자, CC BY 4.0, 출처 arXiv:2611.18982).
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
