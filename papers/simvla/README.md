# SimVLA: Attributing Gains in VLA Models Through Controlled Ablation (arXiv:2602.18224, NeurIPS 2026) 분석 노트

*SimVLA* (arXiv v3, 2026-12-03)를 표 재계산, 공식 코드 정적 대조, 작은 numpy 토이로 분석한 자료입니다. 논문 원문과 논문 그림은 넣지 않았습니다(논문 라이선스 CC BY-NC-SA 4.0). 이 폴더의 그래프 세 장은 우리가 만든 것입니다.

## 구현 가능성 (요약)

- **논문의 LIBERO 수치 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 불가능합니다.** 150K 스텝 × 배치 256의 총 학습 연산이 약 44 EFLOP(유효 3–6 TFLOPS를 가정하면 85–170일)이고, fp32 AdamW 상태만 약 13 GB입니다.
- **행동 헤드 + flow matching 토이는 새 설치 없이 구현할 수 있습니다**(1–2주, 추정). 공식 코드의 정적 대조와 표 재계산은 끝냈습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 주장과 증거의 틈, 판본 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, GitHub와 자료 표 |
| `analysis/03_analysis.md` | 표 재계산(V), 세 시드와 선택 토이(K), 유의성, 메모리와 연산량 |
| `analysis/04_code_verification.md` | 논문과 공식 코드의 대조(D), 구현 가능성, 저자에게 확인할 질문 |
| `analysis/recompute.py` | 표 재계산과 일관성 검사 (numpy, scipy, 수 초) |
| `analysis/toy_selection.py` | 토이: 최댓값 보고의 부풀림 (numpy, 1초 안팎) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_selection.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY-NC-SA 4.0으로 공개되어 있습니다(abs 페이지의 license 링크, 2026-12-05 확인). 원문과 논문 그림은 이 저장소에 넣지 않았습니다.
- 공식 코드(https://github.com/LUOyk1999/SimVLA)는 Apache-2.0 라이선스입니다. 이 분석에서는 실행하거나 복사하지 않고 정적으로만 읽었습니다(커밋 `0bf12c7209c13aa31bab7957d4f9bd2acd703539`).
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 모델 가중치와 데이터셋은 받지 않았습니다.
