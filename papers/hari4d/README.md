# HARI4D: Hand-Articulation Aware 4D Reconstruction of Human-Object Interaction (arXiv:2611.32932) 분석 노트

*HARI4D* (arXiv v1, 2026-11-24)를 표 재계산, 공식 코드 정적 대조, 그래프 세 장으로 분석한 자료입니다. 논문 원문과 논문 그림은 넣지 않았습니다. 이 폴더의 그래프 세 장은 우리가 만든 것입니다.

## 구현 가능성 (요약)

- **논문 표 1–3의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 불가능합니다.** 공식 저장소에 평가·학습 코드가 없고 데이터와 GPU가 필요합니다.
- **공식 추론 파이프라인은 NVIDIA GPU 기기(CUDA 12.x)가 필요합니다.** 이 맥에서는 돌릴 수 없습니다.
- ReachNet·TouchNet 두 모델(합 약 39 MB)의 순전파는 CPU에서도 가능해 보이지만 미측정이고, 입력을 만드는 앞 단계는 CUDA입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험, 주장과 증거의 틈, 라이선스 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 공식 저장소와 관련 저장소 표 |
| `analysis/03_analysis.md` | 표 재계산 V1–V13: F1, 감소율, 표 4, 추적기 절제 분해, 검출 한계, 체크포인트 크기 |
| `analysis/04_code_verification.md` | 논문-코드 대조 K1–K15 (일치), D1–D15 (차이·누락), 구현 가능성 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (numpy, scipy, 1초 안) |
| `analysis/plot_figures.py` | 그래프 세 장 (matplotlib) |

## 재실행

```bash
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 non-exclusive distribution license(abs 페이지 license 링크, 2026-12-17 확인)로 올라 있어 원문과 논문 그림은 넣지 않았습니다.
- 공식 코드(https://github.com/xiexh20/HARI4D, 커밋 0844768f867f1f7f1c9ee1674617c5d7c36c5a2f)는 비상업 연구·교육·예술 목적만 허락하는 사용자 정의 라이선스입니다. 이 분석에서는 실행하거나 복사하지 않고 정적으로만 읽었습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프와 분석 문서, 스크립트는 이 저장소 작성자가 만들었습니다.
- 모델 가중치와 데이터셋은 받지 않았습니다.
