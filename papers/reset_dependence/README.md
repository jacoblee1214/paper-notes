# Reset Dependence Is Embodied (arXiv:2611.29518, NeurIPS 2026 포스터) 분석 노트

*Reset Dependence Is Embodied: Training Protocol Changes Which Morphologies Appear Optimal* (arXiv v1, 2026-11-22)을 공개 기록으로 표를 다시 계산하고, 시드 잡음 토이를 돌리고, 공식 코드를 정적으로 읽어 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2611.29518에서 받을 수 있습니다). 논문 그림은 세 장(그림 2, 3, 4)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **논문 규모의 훈련(PPO 900번, 약 980 GPU-시간)은 일반 노트북에서 재현할 수 없습니다.** 공식 코드는 JAX 0.9.2 CUDA 12, MuJoCo MJX 3.6.0, Brax 0.14.2를 전제하고, 정책 체크포인트와 코퍼스 훈련 로그는 공개되지 않았습니다.
- **공개 기록으로 표를 다시 계산하는 것은 CPU로 가능합니다.** 이 폴더의 `analysis/recompute.py`는 몸 100개 × 규칙 3개의 값으로 표 1, 2, 3, 10, 17의 주요 칸을 다시 계산합니다(약 10초).
- **직접 만든 작은 몸으로 축소판을 만드는 것은 가능합니다.** 훈련을 재현하는 것은 아니고 순위 민감도 실험의 축소판입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 세 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 표, 주장과 증거의 틈 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, GitHub와 자료 표 |
| `analysis/03_analysis.md` | 표 재계산 V1–V10, 시작 높이 통제 검사, 토이, 일관성 K1–K11, 주장 판정 C1–C12 |
| `analysis/04_code_verification.md` | 논문과 공식 코드의 대조 D1–D16, 구현 가능성, 저자에게 물을 것 |
| `analysis/recompute.py` | 공개 기록으로 표 재계산 (numpy, scipy) |
| `analysis/toy_heldout_selection.py` | 토이: 시드 잡음과 표본 안/보류 시드 유지율 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |

## 재실행

`recompute.py`, `toy_heldout_selection.py`, `plot_figures.py`는 공식 저장소의 작은 JSON을 읽습니다. 먼저 이 폴더에서 복제합니다.

```bash
git clone --depth 1 https://github.com/kevinxqiu/reset-dependence repo
git -C repo fetch --depth 1 origin 66dbc847c23c38fb73b858936d6cd74e4b563983
git -C repo checkout 66dbc847c23c38fb73b858936d6cd74e4b563983
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_heldout_selection.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(abs 페이지 확인, 2026-12-05). 원문 PDF는 이 저장소에 넣지 않았습니다. 그림 2, 3, 4는 저자가 만든 도식과 그래프이며 각 그림에 출처(© 저자, CC BY 4.0, arXiv:2611.29518)를 적었습니다.
- 공식 코드(https://github.com/kevinxqiu/reset-dependence)는 MIT 라이선스이고 기록은 CC BY 4.0입니다. 이 분석에서는 코드를 실행하거나 복사하지 않고 정적으로만 읽었습니다. 재계산 스크립트는 위 저장소의 `records/` 아래 작은 JSON만 읽습니다.
- 모델 가중치와 데이터셋, 릴리스 자산은 받지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
