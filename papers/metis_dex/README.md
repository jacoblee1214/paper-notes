# METIS (arXiv:2511.17366, NeurIPS 2026) 분석 노트

*METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model* (arXiv v2, 2026-10-13, v1 2025-11-21과 비교, NeurIPS 2026 포스터)를 표·본문 재계산, 판 사이 비교, CPU toy 둘, 공식 코드(https://github.com/AureleoPKU/Metis, 커밋 d9d9f9c0feca088475309c1f544b978fc93f6aa9, Apache-2.0)의 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2511.17366에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 표 1–7의 재현에는 GPU 클러스터와 실로봇이 필요합니다.** 사전학습은 H100 24장 × 약 72시간, 사후학습은 8 GPU, 평가는 Unitree G1 + Inspire 손과 Sharpa 손입니다. 자체 수집 데이터와 통일 공간 변환 코드는 저장소에 없습니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안, toy 1은 약 5초, toy 2는 약 43초입니다. 공식 코드는 실행하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판·학회·라이선스, EgoAtlas, 동역학 토큰, 모델·학습, 평가, 주장과 근거의 틈, 한계, v1–v2 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 구성 요소별 출처와 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V9, toy T1–T2, 일관성 검사 K1–K13 |
| `analysis/04_code_verification.md` | 저장소 구성, 논문 ↔ 코드 대조 D1–D13, 주장 판정 C1–C17, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산 (numpy, scipy) |
| `analysis/toy_alignment.py` | toy 1: 사람-로봇 좌표계 오차와 로봇 소량 미세조정 (numpy) |
| `analysis/toy_rq_tokens.py` | toy 2: 손끝 궤적 RQ 토큰화의 코드북·단계·창·축 순서 (numpy) |
| `analysis/plot_figures.py` | 그래프 네 장과 글자 상자 검사 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2511.17366v2 && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/toy_alignment.py
python3 analysis/toy_rq_tokens.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0이지만 그림에 사람 손 사진과 영상 프레임이 많아 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 재계산, 공식 저장소 설정 값, toy 결과로 다시 그렸습니다.
- 공식 코드(Apache-2.0)는 넣지 않았습니다. 04의 대조는 파일 이름, 행 번호, 설정 값과 짧은 설명으로만 적었습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치, 저장소의 혼합 가중치는 인용과 재계산을 위해 옮겨 적었습니다.
