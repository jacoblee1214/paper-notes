# stable-worldmodel (arXiv:2605.21800, NeurIPS 2026) 분석 노트

*stable-worldmodel: A Platform for Reproducible World Modeling Research and Evaluation* (Lucas Maes, Quentin Le Lidec 외 10명; arXiv v1, 2026-05-20, NeurIPS 2026 포스터, 평가·데이터 트랙)를 공식 저장소(galilai-group/stable-worldmodel, MIT, main 21446f1와 태그 0.1.0) 정적 대조, 표·그림 재계산, 직접 짠 CPU toy(FoV 순위 안정성)로 분석한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2605.21800, GitHub에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산 1초 이하, toy 약 2초이고 GPU가 필요 없습니다.
- **공식 코드 실행(테스트, 로더 벤치마크, PushT 수집)은 패키지 설치가 필요하고 CPU에서 될 것으로 보입니다(측정 전).** 기준선 학습과 표 1·4·5 재현은 CUDA GPU가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 설계, 실험, 주장과 근거의 틈, 본문 불일치 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 가까운 대안, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V6, CPU toy T1, 판정 요약 |
| `analysis/04_code_verification.md` | 논문 기능 ↔ 코드 대조표, 차이 D1–D14, 구현 가능성 |
| `analysis/recompute.py` | 표·그림 재계산 (numpy, scipy) |
| `analysis/toy_ood_rank.py` | CPU toy: FoV 평가에서 시드·평가 수에 따른 방법 순위 안정성 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_ood_rank.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0입니다. 논문 그림은 넣지 않았고, 그래프는 모두 논문·저장소 수치와 우리 계산으로 다시 그렸습니다.
- 공식 코드는 MIT입니다. 이 폴더에는 공식 코드를 넣지 않았고, 대조에 쓴 파일 경로와 커밋만 적었습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
