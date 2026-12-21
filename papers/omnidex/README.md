# OmniDex (arXiv:2610.11194, NeurIPS 2026) 분석 노트

*OmniDex: Scaling Dexterous Hand Grasping to Diverse Cluttered Scenes* (arXiv v2, 2026-10-29, NeurIPS 2026 포스터, 평가·데이터 트랙)를 표·본문 재계산과 유의성, 공개 데이터(Hugging Face willfny/OmniDex)의 파일 목록 점검, Soft Winner-Takes-All 손실의 CPU toy, 주장 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2610.11194에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 결과의 재현에는 GPU와 코드가 필요합니다.** 학습에 A800급 GPU와 Dstd 관측 약 5.6 TB, 평가에 Isaac Gym(NVIDIA GPU)이 필요하고, 학습·평가 코드는 2026-12-21 기준 확인하지 못했습니다. 프로젝트 페이지 저장소(https://github.com/aceroboticsdex/OmniDex)에는 웹 페이지 파일만 있습니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 1초 안, 파일 목록 점검은 목록 약 81 MB를 받는 시간, toy는 합계 약 7분입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판·학회·라이선스, 벤치마크, 모델, 실험, 주장과 증거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드·데이터 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V11, 공개 데이터 점검 V12–V18, toy T1–T2, 일관성 검사 K1–K14, 재현에 필요한데 원문에 없는 것 |
| `analysis/04_claim_verification.md` | 주장 C1–C20 판정, 판·제출본 차이 D1–D6, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy). 행 번호를 찾으려고 `paper/paper.txt`를 읽음 |
| `analysis/release_audit.py` | 공개 데이터의 카드·매니페스트·파일 목록 점검 (표준 라이브러리, numpy). `data/hf/`가 없으면 고정 리비전에서 목록 약 81 MB를 받음 |
| `analysis/toy_softwta.py` | 식 (1) Soft WTA의 CPU toy (torch). `t1`, `t2 A`–`t2 D`로 나눠 실행, 각 2분 이하 |
| `analysis/plot_figures.py` | 그래프 다섯 장과 글자 상자 검사 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2610.11194v2 && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/release_audit.py
python3 analysis/toy_softwta.py t1
for g in A B C D; do python3 analysis/toy_softwta.py t2 $g; done
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0)라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 재계산, 공개 파일 목록, toy 결과로 다시 그렸습니다.
- 공개 데이터는 저자 소유 주석·렌더가 CC BY-NC 4.0, 제3자 자산은 원래 조건입니다. 이 폴더에는 데이터 파일을 넣지 않았고, 결과 JSON에는 파일 목록에서 센 수와 물체 이름 몇 개만 있습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
