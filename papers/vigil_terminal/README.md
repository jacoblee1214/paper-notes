# VIGIL (arXiv:2605.08747, NeurIPS 2026 포스터) 분석 노트

*Done, But Not Sure: Disentangling World Completion from Self-Termination in Embodied Agents* (arXiv v4, 2026-06-02)의 표를 다시 계산하고 공식 저장소를 정적으로 대조한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2605.08747, github.com/xpeng-robotics/VIGIL). 논문 그림은 쓰지 않았고 그래프는 모두 직접 그렸습니다.

## 구현 가능성 (요약)

- **논문 표의 재현은 불가능합니다.** 원 궤적과 서빙 설정이 공개되지 않았고 기본 팩이 논문 팩과 다릅니다.
- **표 산술 검산은 끝냈습니다.** `analysis/recompute.py`가 표 2, 10, 15의 720셀을 공식 저장소의 정수 카운트와 대조합니다.
- **새 모델로 공개 팩을 평가하는 일은 시뮬레이터 설치와 모델 호출이 필요합니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산과 일관성 검사 |
| `analysis/04_code_verification.md` | 공식 코드 대조 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 그래프 네 장 |

## 재실행

공식 저장소를 `repo/`에 받아 두면 저장소 대조 부분도 돕니다(`git clone https://github.com/xpeng-robotics/VIGIL repo && git -C repo checkout a68cc89f1fb79850e478880eafaba4d466cfa07c`). 논문 텍스트는 `paper/paper.txt`(`pdftotext -layout`)가 필요합니다.

```bash
pip install matplotlib
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스는 non-exclusive distribution입니다. 그래서 논문 그림은 싣지 않았습니다.
- 공식 코드는 Apache-2.0입니다. 이 자료에는 넣지 않았고 실행하거나 설치하지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 분석 문서, 스크립트, 그래프는 이 자료의 작성자가 만들었습니다.
- 가중치와 데이터셋, 시뮬레이터는 받지 않았습니다.
