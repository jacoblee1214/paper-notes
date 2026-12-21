# Why Cross-Skeleton Retargeting Is Non-Identifiable (arXiv:2609.37297, NeurIPS 2026) 분석 노트

*Why Cross-Skeleton Retargeting Is Non-Identifiable: Structural Limits of Generative Motion Models* (Zhiyuan Li, Wenyan Yang, Pekka Marttinen, Joni Pajarinen; arXiv v1, 2026-09-29, NeurIPS 2026 포스터)를 두 이론 결과(정리 1, 명제 1.1)의 재유도와 가정 점검, 공식 저장소 결과 JSON으로 한 표 재계산, 공식 코드 정적 대조, CPU 토이로 분석한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2609.37297, https://github.com/LiZhYun/NeurIPS2026-Cross-Skeleton-Retargeting).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산 1초, 토이 세 개 각 1분 이하(`toy_condmean.py`만 torch 필요). GPU가 필요 없습니다.
- **논문 수치의 재현에는** 상용 데이터셋 Truebones Zoo와 GPU 학습이 필요합니다. 로봇 연구는 BONES-SEED·LAFAN1 데이터와 GMR이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 문제 설정, 정리 1·명제 1.1, SIF, 실험, 주장과 증거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 논문이 인용하지 않은 가까운 결과, 구성 요소별 출처, 코드 자료 |
| `analysis/03_derivations.md` | 재유도와 가정 점검, 자기 제외 짝짓기의 베이즈 해, SIF의 널·블록·검출력·불변성·길이 누출, 토이 T1–T10, 재계산 V1–V14 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조, 차이 D1–D12, 하이퍼파라미터, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산 (numpy, scipy). 공식 저장소를 `repo/`에 얕게 받아 두어야 돕니다(커밋 63724558) |
| `analysis/toy_gauge.py` | 게이지 토이 T1–T4 (numpy) |
| `analysis/toy_condmean.py` | 조건부 평균 토이 T5–T6 (numpy, torch CPU) |
| `analysis/toy_sif.py` | SIF 성질 토이 T7–T10 (numpy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (시드, 시행 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
git clone --depth 1 https://github.com/LiZhYun/NeurIPS2026-Cross-Skeleton-Retargeting repo
python3 analysis/recompute.py
python3 analysis/toy_gauge.py
python3 analysis/toy_condmean.py
python3 analysis/toy_sif.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0(arXiv)입니다. 논문 그림은 넣지 않았고, 그래프는 모두 저장소 결과 파일과 토이 결과로 다시 그렸습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다. 공식 저장소(MIT)의 결과 JSON은 읽기만 하고 이 폴더에 복제하지 않았습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. `toy_sif.py`의 프레임별 프로크루스테스 거리는 공식 채점기가 설명한 절차를 따라 직접 짰습니다.
