# FASTER (arXiv:2603.19199, NeurIPS 2026 포스터) 분석 노트

*FASTER: Rethinking Real-Time Flow VLAs* (arXiv v3, 2026-05-16)를 표 재계산, 통계 검정, 공식 코드 정적 대조, 작은 토이로 분석한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2603.19199, github.com/hku-sail/FASTER). 논문 그림은 쓰지 않았고 그래프는 모두 직접 그렸습니다.

## 구현 가능성 (요약)

- **방법의 핵심(HAS 식, 혼합 학습, 스트리밍 순서)은 작게 구현할 수 있습니다.** `analysis/toy_has.py`(torch CPU, 약 80초)로 확인했습니다.
- **논문 수치의 재현(공식 JAX 코드, CUDA, LIBERO·CALVIN, 실로봇)은 일반 노트북에서 어렵습니다.** X-VLA, Kinetix, 기준선 코드는 저장소에 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험 수치, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산 V1–V13, 토이 K1, 주장 판정 C1–C18 |
| `analysis/04_code_verification.md` | 공식 코드 대조(일치 M, 차이 D) |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/toy_has.py` | 토이: HAS 가정과 혼합 학습 (torch, 약 80초) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
python3 analysis/recompute.py
python3 analysis/toy_has.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문의 arXiv 라이선스 링크는 비독점 배포 라이선스(arXiv.org perpetual, non-exclusive license)입니다. 그래서 논문 그림은 넣지 않았습니다.
- 공식 코드(Apache-2.0)는 정적으로 읽었고 실행하거나 설치하지 않았습니다. 이 저장소에는 코드를 넣지 않았습니다. 가중치와 데이터셋은 받지 않았습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겼습니다. 그래프, 토이, 분석 문서와 스크립트는 이 저장소 작성자가 만들었습니다.
- 분석의 판단은 논문 v3 본문과 2026-12-05의 공개 저장소 상태 기준입니다. 저자 확인이 필요한 항목은 `analysis/04_code_verification.md` §5에 있습니다.
