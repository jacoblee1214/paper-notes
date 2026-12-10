# LNL-MDP와 LARBRID (arXiv:2611.07275, NeurIPS 2026 포스터) 분석 노트

*Efficient Diffusion Policy Fine Tuning with Latent Noise Representation Bridging* (arXiv v1, 2026-11-05)을 표 재계산, 그림 판독, 공식 코드 정적 대조, 작은 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.07275에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 수치의 재현은 CUDA와 긴 훈련이 필요합니다.** 오프라인 코드는 `jax[cuda12]`와 구버전 `d4rl` 고정, 온라인은 사전학습 체크포인트와 수백만 기울기 단계가 필요합니다.
- **알고리즘 구조의 소형 재구현은 가능한 규모입니다.** 재계산과 토이는 numpy, torch로 수 초에서 1분입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 이론, 실험 수치, 주장과 증거의 틈 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 표·그림 재계산(V1–V9), 토이, 주장 판정(C1–C10) |
| `analysis/04_code_verification.md` | 공식 코드 대조(D1–D15), 구현 가능성 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy) |
| `analysis/digitize_curves.py` | 그림 곡선 끝값 판독 (pymupdf, Pillow, numpy). `paper/paper.pdf`가 필요 |
| `analysis/toy_bridge.py` | 토이 (numpy, torch, 약 1분) |
| `analysis/param_count.py` | 코드 구조 기준 파라미터 수 추정(정적) |
| `analysis/plot_figures.py`, `report/crop_figures.py` | 그래프, 논문 그림 자르기 |
| `report/figures/` | 우리가 그린 그래프 네 장과 논문 그림 다섯 장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib torch pymupdf pillow
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2611.07275v1
python3 analysis/digitize_curves.py
python3 analysis/toy_bridge.py
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 링크 확인, 2026-12-10). 원문 PDF에 별도 저작권 표시는 찾지 못했습니다.
- 논문 그림 다섯 장(도식 1, 학습 곡선 4)은 "© 저자, CC BY 4.0, 출처 arXiv:2611.07275"로 표기했습니다.
- 공식 코드는 `github.com/Maincode-Research/LARBRID`(MIT)에 있습니다. 이 저장소에는 코드를 넣지 않았고 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다.
