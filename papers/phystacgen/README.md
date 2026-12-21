# PhysTacGen (arXiv:2610.08068, NeurIPS 2026) 분석 노트

*PhysTacGen: Physics-Aware Visual-Tactile Sensor Image Generation* (Guo Tang, Yongtao Wang; arXiv v1, 2026-10-06, NeurIPS 2026 포스터)를 표 재계산과 유의성, 합성 데이터 토이 두 개(촉각 영상 SSIM, 분할 전 쌍 고르기), 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2610.08068에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 결과의 재현에는 GPU와 코드가 필요합니다.** 2026-12-21 기준 저장소(https://github.com/VDIGPKU/PhysTacGen)에는 README 한 장만 있고 학습·평가 코드가 없습니다. SDXL ControlNet 학습과 Qwen3-VL-8B 강화학습은 논문 기준 A100을 씁니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산 1초 안, SSIM 토이 약 1분, 쌍 고르기 토이 수 초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험(표 1–4), 주장과 증거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드·데이터 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V10, 토이 T1–T2, 일관성 검사 K1–K13 |
| `analysis/04_claim_verification.md` | 주장 C1–C20 판정, 저장소 상태, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy) |
| `analysis/toy_ssim_flat.py` | 합성 광학 촉각 영상에서 입력-무관 예측의 SSIM (numpy, scipy) |
| `analysis/toy_pair_filter.py` | 분할 전 교차 모달 쌍 고르기가 시험 SSIM에 주는 영향 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_ssim_flat.py
python3 analysis/toy_pair_filter.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0)라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치와 토이 결과로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 토이의 합성 영상은 SSVTP 데이터가 아니고, 결과는 방향과 기전을 보는 용도입니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
