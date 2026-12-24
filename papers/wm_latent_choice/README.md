# Reconstruction or Semantics? (arXiv:2605.06388, NeurIPS 2026) 분석 노트

*Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models* (arXiv v1, 2026-05-07, NeurIPS 2026 포스터, 평가·데이터 트랙)를 표 1–16 재계산과 시행 수 격자 검사, 과제 군집 분석, 세 평가 축의 순위 상관, 직접 짠 CPU toy(재구성 잠재 대 불변 잠재), 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.06388에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 수치의 재현에는 GPU와 큰 모델이 필요합니다.** DiT 학습은 4 × H100(DiT-S 6–7시간, DiT-L 약 34시간, 어댑터 약 55시간)이고, 정책 평가는 OpenVLA-7B와 14B·27B VLM 판정입니다. 정책 평가 코드는 공식 저장소에 없습니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안, toy는 CPU 4스레드에서 약 96초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 세 평가 축, 결과, 주장과 근거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V14, 다른 논문과의 수치 대조, toy T1–T3 |
| `analysis/04_code_verification.md` | 논문 ↔ 공식 코드 대조 D1–D15, 주장 C1–C10 판정, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy) |
| `analysis/toy_latent_choice.py` | 재구성 잠재 대 불변 잠재 toy (torch, CPU) |
| `analysis/plot_figures.py` | 그래프 일곱 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 일곱 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_latent_choice.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY-SA 4.0이라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치와 toy 결과로 다시 그렸습니다.
- 공식 코드(chandar-lab/semantic-wm, MIT)는 넣지 않았고 정적으로 읽기만 했습니다. 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
