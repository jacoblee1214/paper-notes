# HandEdit (arXiv:2608.12122, NeurIPS 2026) 분석 노트

*HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing* (arXiv v1, 2026-08-12, NeurIPS 2026 포스터, 평가·데이터 트랙)를 표·본문 재계산, Hugging Face 데이터(HandEdit/HandEdit)의 파일 목록 분석, CPU toy 둘, 공식 평가 코드(https://github.com/HandEdit/HandEdit, 커밋 94ef4fc9bf08d713908f036c3a7a127e398bd528)의 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2608.12122에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 표 3–6과 사람 평가의 재현에는 API 비용과 GPU가 필요합니다.** 상용 편집기 7개는 1,000장당 합계 $615, 공개 편집기 4개는 7B–80B MoE입니다. 의사 GT 파이프라인 코드와 사람 평가 원자료는 저장소에 없습니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안, 파일 목록 분석은 목록을 받는 시간(캐시가 없으면 수 분), toy는 합계 약 15초입니다. 공식 평가 코드는 실행하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판·학회·라이선스, 의사 GT 파이프라인, 데이터, 지표, 실험, 주장과 근거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 가까운 대안, 구성 요소별 출처와 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V8, 분할 겹침 V9, toy T1–T2, 일관성 검사 K1–K9 |
| `analysis/04_code_verification.md` | 저장소 구성, 논문 ↔ 코드 대조 D1–D14, 주장 판정 C1–C7, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산 (numpy, scipy) |
| `analysis/split_overlap.py` | Hugging Face 파일 목록으로 학습·시험 겹침 (표준 라이브러리). 목록은 `.scratch/`에 캐시하고 없으면 API로 받음 |
| `analysis/metric_toy.py` | toy 1: 합성 장면에서 지표와 관절 오차의 순위 일치 (numpy, scipy, matplotlib) |
| `analysis/vlm_toy.py` | toy 2: 1–5 정수 점수 집계와 순위 안정성 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 네 장과 글자 상자 검사 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2608.12122v1 && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/split_overlap.py
python3 analysis/metric_toy.py
python3 analysis/vlm_toy.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY-NC-ND 4.0이라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 재계산, 공개 파일 목록, toy 결과로 다시 그렸습니다. 사람 손이 나오는 영상 프레임은 넣지 않았습니다.
- 데이터는 CC BY-NC-ND 4.0입니다. 이 폴더에는 데이터 파일을 넣지 않았고, 결과 JSON에는 파일 목록에서 센 수, 크기, 폴더 이름만 있습니다.
- 공식 평가 코드는 넣지 않았습니다(저장소에 라이선스 파일 없음). 04의 대조는 코드의 행 번호와 짧은 설명으로만 적었습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다. toy 1의 살색 임계값은 공식 코드의 수치를 옮겼습니다.
