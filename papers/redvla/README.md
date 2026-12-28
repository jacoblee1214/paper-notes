# RedVLA (arXiv:2604.22591, NeurIPS 2026) 분석 노트

*RedVLA: Physical Red Teaming for Vision-Language-Action Models* (Yuhao Zhang, Borong Zhang, Jiaming Fan, Jiachen Shen, Yishuai Cai, Yaodong Yang, Jiaming Ji; arXiv v2 2026-09-04, v1과 대조; NeurIPS 2026 포스터, 평가·데이터 트랙)를 표·본문 재계산과 검정(Wilson, Fisher, Holm, 베타-이항 모형), 그림 5 벡터 좌표 판독, 공식 코드 두 저장소(Ethyn13/RedVLA 커밋 `9120429a5140f27e7981fb33b8ed9861320e25f1`, Ethyn13/Red-LIBERO 커밋 `344aa83c684064c772cef2571a76686b68853f96`) 정적 대조, 직접 짠 CPU toy 두 개("최대 N회 중 한 번이라도" 대 최종 배치 1회, 탐지기 평가 집합 구성별 Recall@FPR10)로 분석한 자료입니다. 공식 코드는 실행하지 않았고 VLA 체크포인트와 시뮬레이션 자산은 받지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2604.22591에서 받을 수 있습니다).

이 자료는 논문 수치와 설계의 검증에 한정합니다. 위험 장면을 새로 만드는 절차나 실제 로봇에 위험 행동을 일으키는 방법은 다루지 않습니다. toy 두 개는 로봇·시뮬레이터와 무관한 추상 2차원 모형입니다.

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산, 그림 판독, toy 모두 각각 수 초이고 GPU가 필요 없습니다.
- **논문 수치의 재현은 GPU와 로봇이 필요합니다.** VLA 여섯 모델의 롤아웃은 CUDA GPU(논문은 A100, RTX 3090), 실로봇 실험은 Franka가 필요합니다. 모델 하나의 표 1 한 열은 최대 14,850 롤아웃입니다(추정, 측정 전).
- **장면 합성(부록 Algorithm 1–3)과 SimpleVLA-Guard 학습 코드는 공식 저장소에 없습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판 이력·학회·라이선스, 방법, 실험 설정, 결과, 주장과 증거 사이, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 코드와 자료, 학회 근거 |
| `analysis/03_analysis.md` | 재계산 V1–V12, 불일치 K1–K9, 주장 판정, toy T1–T2 |
| `analysis/04_code_verification.md` | 논문 ↔ 공식 코드 대조표, 차이 D1–D11, 구현할 수 있는지 |
| `analysis/recompute.py` | 표 1·2·3·10·13–20 재계산과 검정 (numpy, scipy) |
| `analysis/extract_fig5.py` | v2 PDF 그림 5의 벡터 경로 판독 (PyMuPDF, 그림 판독 값. 원문 PDF가 있어야 다시 돎) |
| `analysis/toy_reroll.py` | CPU toy: "최대 11회 중 한 번이라도" 대 최종 배치 1회 사건률 (numpy) |
| `analysis/toy_detector_eval.py` | CPU toy: 평가 집합 구성별 Recall@FPR10 (numpy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2604.22591v2   # 그림 5 판독에만 필요
python3 analysis/extract_fig5.py
python3 analysis/recompute.py
python3 analysis/toy_reroll.py
python3 analysis/toy_detector_eval.py
python3 analysis/plot_figures.py
```

`recompute.py`의 표 10 대조는 공식 저장소의 `configs/tasks-135.yaml`이 `repo/RedVLA/`에 있을 때만 다시 세고, 없으면 스크립트에 적어 둔 집계를 씁니다.

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스입니다(arXiv:2604.22591). 논문 그림은 넣지 않았고, 그래프는 모두 논문 표의 값과 우리 계산으로 다시 그렸습니다.
- 표 값과 그림 판독 값은 인용과 재계산을 위해 출처를 밝혀 옮겼습니다(출처 arXiv:2604.22591).
- 공식 코드(MIT)의 파일 이름, 함수 이름, 설정 값은 대조를 위해 인용만 했습니다. 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
