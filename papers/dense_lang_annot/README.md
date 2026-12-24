# DeMiAn (arXiv:2605.17077, NeurIPS 2026) 분석 노트

*How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning* (arXiv v1, 2026-05-16, NeurIPS 2026 포스터)를 표·본문 재계산, CPU toy, 공식 코드(pearls-lab/demian, 커밋 5ab4f27) 정적 대조, 공개 주석 표본의 글자 통계로 분석한 자료입니다. 공식 코드는 실행하지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.17077에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 표의 재현에는 GPU 학습과 시뮬레이터 평가가 필요합니다.** 측면마다 π0.5 학습(30K–40K 스텝, 배치 256), Cosmos-Predict 2.5 WAM 학습(100K–160K 스텝), instructor SFT(GB200 4장), RoboCasa365·MolmoSpaces 평가입니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안, toy는 약 3초, 주석 통계는 약 3초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 실험 설정, 표, 주장과 근거의 틈, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 코드와 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V15, toy T1–T4, 주석 통계 S1–S5, 일관성 검사 K1–K10 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조 D1–D16, 주장 판정 C1–C8, 프로젝트 페이지 차이, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산 (numpy, scipy). 원문 텍스트 `paper/paper.txt`(`pdftotext -layout`)가 필요 |
| `analysis/toy_oracle.py` | toy: 같은 시험으로 고르는 오라클의 편향, 개발 집합 선택, 붓스트랩 보정, 지배 null (numpy) |
| `analysis/annotation_stats.py` | 공개 주석 Color 설정의 글자 통계 (표준 라이브러리). 파일 받는 명령은 스크립트 머리말에 있음 |
| `analysis/plot_figures.py` | 그래프 네 장과 글자 상자 검사 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 직접 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2605.17077v1
pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/toy_oracle.py
python3 analysis/annotation_stats.py   # data/molmobot-captions/ 필요
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY 4.0이지만 그림 1–4가 로봇 영상·1인칭 프레임이라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 재계산, toy 결과로 다시 그렸습니다.
- 공개 주석 데이터(Hugging Face PEARLS-Lab/DeMiAn_data)는 cc-by-4.0입니다. 이 폴더에는 그 통계만 있고 원 데이터는 넣지 않았습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치, 공식 저장소의 라우팅·보상 표 값은 인용과 재계산을 위해 옮겨 적었습니다.
