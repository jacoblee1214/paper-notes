# BAM (arXiv:2410.08650, ICRA 2025) 분석 노트

*Extended Friction Models for the Physics Simulation of Servo Actuators* (arXiv v4, 2025-11-04)를 그림 판독 재계산, 논문 식만으로 만든 재구현, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv:2410.08650에서 받을 수 있고, arXiv 라이선스가 비독점 배포입니다).

## 구현 가능성 (요약)

- **마찰 모델 M1–M6, 시뮬레이터, MuJoCo 통합은 CPU로 구현해 검증했습니다.** 논문 식만으로 만든 재구현이 공식 저장소의 보관 롤아웃 72개를 2.2e-15 rad 안에서 되풀이합니다.
- **MX-64, MX-106 식별 재현은 조건부입니다.** 공개 원시 로그(약 11 MB, 14 MB)를 받고 최적화 의존을 설치해야 합니다.
- **2R 팔 검증, eRob 식별, 새 모터 데이터 취득은 이 저장소만으로는 되풀이할 수 없습니다.** 로그와 모델 파일을 2026-12-17 기준 확인하지 못했거나 하드웨어가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 판 비교 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표, 시간선 |
| `analysis/03_derivations.md` | 식 검토, 수치 재계산(V), CPU 검증(K), 주장 판정(C) |
| `analysis/04_code_verification.md` | 공식 코드 대조(D), 구현 가능성 |
| `analysis/extract_fig_values.py` | 그림 5, 7의 막대 높이를 PDF 도형에서 읽음 (PyMuPDF) |
| `analysis/recompute.py` | 보고 수치 재계산 |
| `analysis/toy_models.py` | 논문 식 재구현, 보관 롤아웃 대조, 수동성, 불감대 (numpy) |
| `analysis/toy_mujoco.py` | MuJoCo 마찰 구속 대 직접 적분 (mujoco) |
| `analysis/param_audit.py` | 공개 파라미터 점검 |
| `analysis/plot_figures.py` | 그래프 네 장 |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

`toy_models.py`, `toy_mujoco.py`, `param_audit.py`는 공식 저장소의 얕은 복제를 `repo/`에 두고 그 안의 파일을 데이터로 읽습니다.

```bash
git clone --depth 1 https://github.com/Rhoban/bam repo
git -C repo checkout a3d02daa3d97c0af5736bc9f47b3209537db7141
# 논문 PDF: curl -L -o paper/paper.pdf https://arxiv.org/pdf/2410.08650v4
python3 analysis/extract_fig_values.py
python3 analysis/recompute.py
python3 analysis/toy_models.py
python3 analysis/toy_mujoco.py
python3 analysis/param_audit.py
python3 analysis/plot_figures.py
```

필요한 패키지: numpy, matplotlib, PyMuPDF(`extract_fig_values.py`), mujoco(`toy_mujoco.py`).

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(CC BY 아님)로 공개되어 있어 논문 그림은 넣지 않았습니다. 표와 본문 수치는 인용과 재계산을 위해 옮겼습니다.
- 공식 코드는 `github.com/Rhoban/bam`(Apache-2.0), 문서는 `bam.readthedocs.io`입니다. 이 저장소에는 코드를 넣지 않았고, 설치하거나 실행하지 않았습니다. 파라미터와 보관 롤아웃 파일을 데이터로만 읽었습니다.
- 그래프, 재구현, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다. 원시 식별 데이터는 받지 않았습니다.
