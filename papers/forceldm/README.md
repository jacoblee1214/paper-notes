# ForceLDM (arXiv:2611.03294, NeurIPS 2026) 분석 노트

*ForceLDM: A Force-aware Latent Dynamics Model for Contact-Rich Manipulation* (arXiv v1, 2026-11-02, NeurIPS 2026 포스터)를 분석한 자료입니다. 표·본문 재계산, 공식 코드의 정적 대조, 합성 토이를 썼습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.03294에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 수치를 다시 내려면 GPU와 실로봇이 필요합니다.**
  - 공식 코드는 openpi 기반 JAX 구현이고, 3.56B 파라미터를 전체 미세조정합니다. 학습 상태는 활성값을 빼고 약 57 GB이고, 산술로 A100 한 장에 8.7–13.9시간입니다(측정 전).
  - 데이터셋 9.56 GB와 π0 체크포인트 12.0 GB가 필요합니다. 평가는 xArm 7과 6축 힘 센서입니다.
- **이 폴더의 계산은 CPU에서 수 초에서 2분 안쪽입니다.**
  - 재계산은 numpy·scipy, 토이는 torch가 필요합니다.
  - 데이터셋의 메타 파일과 Parquet(0.10 GB)이 있으면 과제별 편 수와 힘 통계로 넓힐 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 설정, 보고 결과, 주장과 증거의 틈(C1–C13), 판 이력 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 공식 저장소와 데이터 표 |
| `analysis/03_analysis.md` | 재계산 V1–V13, 합성 토이 T1–T4, 주장 판정 |
| `analysis/04_code_verification.md` | 공식 코드 대조(D1–D12), 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산 (numpy, scipy) |
| `analysis/toy_future_distill.py` | 미래 특징 증류·질의 잡음 합성 토이 (torch, CPU) |
| `analysis/plot_figures.py` | 그래프 여섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 위 스크립트의 결과 (시드와 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 여섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_future_distill.py --part main
python3 analysis/toy_future_distill.py --part sweep   # main 뒤에 돌림
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0으로 배포됩니다. 이 자료의 그림은 모두 논문 수치, 공식 코드 설정, 합성 토이로 다시 그린 그래프이고 논문 그림은 넣지 않았습니다.
- 공식 코드는 `github.com/tpy001/ForceLDM-code`(Apache-2.0)에 있습니다. 이 자료에는 코드를 넣지 않았고, 실행하거나 설치하지 않았습니다. 대조한 커밋은 `9345d81672b777137c077280d20022e7ea265015`입니다.
- 데이터셋(Hugging Face `PeiYuan001/forceldm-dataset`)은 받지 않았고, 카드의 공개 메타데이터(편 수, 프레임 수, 파일 크기)만 인용했습니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
