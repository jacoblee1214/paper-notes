# RAW-Dream (arXiv:2605.12334, NeurIPS 2026) 분석 노트

*Reinforcing VLAs in Task-Agnostic World Models* (Yucen Wang, Rui Yu, Fengming Zhang 외 5명; arXiv v2 2026-05-20, v1 2026-05-12와 비교; NeurIPS 2026 포스터, 본 트랙)를 표·본문 수치 재계산과 검정, LIBERO 과제 이름 비교, 직접 짠 CPU toy(환각과 잡음 있는 VLM 보상 아래 GRPO에서 이중 잡음 검증의 효과)로 분석한 자료입니다. 공식 코드 주소는 원문에서 찾지 못해(2026-12-25 기준 확인하지 못했습니다) 코드 대조 대신 주장 검증을 했습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.12334에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안팎, toy는 약 16초이고 GPU가 필요 없습니다.
- **이중 잡음 검증과 VLM 다수결 보상은 GRPO 루프에 몇십 줄로 붙일 수 있습니다.** 논문 수치의 재현은 CUDA GPU, 영상 월드 모델 학습, WM 안 GRPO(원문 기준 H200 8장 약 2일), Qwen3-VL 8B·32B 추론이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험, 주장과 근거 사이, v1–v2 비교 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 코드 자료 |
| `analysis/03_analysis.md` | 재계산과 검정 V1–V12, CPU toy T1–T2, 불일치 K1–K8, 재현에 필요한데 원문에 없는 것 |
| `analysis/04_claim_verification.md` | 주장 판정 C1–C17, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정, LIBERO 과제 이름 비교 (numpy, scipy) |
| `analysis/toy_dnv_filter.py` | CPU toy: 환각·잡음 보상 아래 GRPO와 이중 잡음 검증의 문턱·재생성 수·환각 지속 비율 (numpy) |
| `analysis/plot_figures.py` | 그래프 여섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 여섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_dnv_filter.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스입니다. 논문 그림은 넣지 않았고, 그래프는 모두 논문 수치와 우리 계산으로 다시 그렸습니다.
- LIBERO 과제 이름은 LIBERO 저장소(https://github.com/Lifelong-Robot-Learning/LIBERO , MIT)의 과제 목록에서 옮겨 적었습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
