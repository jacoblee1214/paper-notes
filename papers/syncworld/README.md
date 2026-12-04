# SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators (arXiv:2609.09155, NeurIPS 2026) 분석 노트

*SyncWorld* (arXiv v1, 2026-09-08)를 표 재계산, 공식 코드 정적 대조, 작은 numpy 토이로 분석한 자료입니다. 논문 원문은 넣지 않았습니다. 논문 그림은 그림 2의 DiT 블록 도식 한 조각만 출처와 함께 넣었고(CC BY 4.0), 나머지 그래프 네 장은 우리가 만든 것입니다.

## 구현 가능성 (요약)

- **논문 수치의 재현은 이 맥(Apple M4 Pro, 24 GiB, CUDA 없음)에서 불가능합니다.** 공개 가중치는 bf16 31.5 GB로 메모리를 넘고, 논문의 학습은 4×8 H100로 2–3일입니다. 공개 코드와 가중치는 논문 실험의 Wan2.2 5B 모델이 아니라 Cosmos3-Nano 기반 15.75B 모델입니다.
- **표 재계산과 토이는 numpy로 끝냈습니다.** 소형 세계모델과 보정 접두를 쓰는 축소판은 조건부로 가능합니다(노력 1–2주 추정).

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 표 수치, 주장과 근거, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, GitHub와 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 서술과 표의 일관성, 토이 두 개 |
| `analysis/04_code_verification.md` | 논문과 공식 코드의 대조, 구현 가능성, 저자 질문 |
| `analysis/recompute.py` | 표 재계산과 일관성 검사 (numpy, scipy, 수 초) |
| `analysis/toy_selection.py` | 토이 1: 오라클 이득으로 과제를 고를 때의 부풀림 (numpy, 수 초) |
| `analysis/toy_identifiability.py` | 토이 2: 이력만으로 행동-시각 대응을 정할 수 있는 조건 (numpy, 수 초) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 2의 DiT 블록 도식 조각을 원문 PDF에서 자르는 스크립트(원문 PDF를 따로 받아야 함) |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_selection.py
python3 analysis/toy_identifiability.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문(https://arxiv.org/abs/2609.09155)은 arXiv abs 페이지의 라이선스 링크가 CC BY 4.0입니다(2026-12-05 확인). `report/figures/paper_fig2_dit.png`는 논문 그림 2의 일부이며 © Yang 외, CC BY 4.0, 출처 arXiv:2609.09155입니다. 로봇 사진이 있는 부분은 잘라 냈습니다.
- 공식 코드(https://github.com/UMass-Embodied-AGI/SyncWorld, 커밋 `99b65bc21f0a05af535056a4de0ab72fe33e77ee`)는 LICENSE 파일이 OpenMDW-1.1입니다. 이 분석에서는 실행하거나 복사하지 않고 정적으로만 읽었습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 모델 가중치와 데이터셋은 받지 않았습니다.
