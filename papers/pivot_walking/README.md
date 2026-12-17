# Pivot-Walking (arXiv:2611.33828) 분석 노트

*Learning a Whole-Body Pivot-Walking Gait for Heavy-Box Transport with a Humanoid* (arXiv v1, 2026-11-25, IEEE-RAS Humanoids 2026)를 표·본문 수치 재계산, 주장 검증, 단순 기하 토이로 분석한 자료입니다. 학회는 공식 프로그램에서 확인했습니다(논문 WI22.29, Interactive 4 세션). 논문 원문 PDF는 넣지 않았고(arXiv:2611.33828에서 받을 수 있습니다) 논문 그림도 넣지 않았습니다. 그림은 우리가 표 값으로 새로 그린 것입니다.

## 구현 가능성 (요약)

- **논문 결과의 재현은 NVIDIA GPU(학습 환경 mjlab은 학습에 GPU가 필요)와 실로봇이 필요해 일반 노트북에서는 어렵습니다.**
- **공식 코드는 확인하지 못했습니다**(arXiv·프로젝트 페이지에 링크 없음, 2026-12-17 기준). 그래서 코드 대조 대신 주장 검증을 했습니다. 보상·참조식은 논문에 있어 직접 구현할 수 있지만 가중치, 목표 거리, 무작위화 범위 등은 논문에 없습니다.
- **보상식 구현, 단순 MuJoCo 상자 피벗 환경의 점검은 일반 노트북(CPU)에서 가능한 규모입니다.** 토이는 `analysis/toy_geometry.py`(numpy, 1초 미만)로 확인했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본, 방법, 실험 수치, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, GitHub와 공개 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 일관성 검사, 토이 결과 |
| `analysis/04_claim_verification.md` | 주장 검증, 논문에 없는 값, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산, 구간, 일관성 검사 (numpy, scipy, 1초 미만) |
| `analysis/toy_geometry.py` | 토이: 기울임 안정성과 이상 모서리 회전의 전진량 (numpy, 1초 미만) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_geometry.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스는 non-exclusive distribution(arxiv.org/licenses/nonexclusive-distrib/1.0/)입니다(CC BY 아님). 그래서 논문 그림은 사용하지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 프로젝트 페이지와 GitHub 저장소 메타데이터(라이선스, 별 수, push 날짜)만 읽었습니다. 코드, 가중치, 데이터는 받지 않았습니다.
