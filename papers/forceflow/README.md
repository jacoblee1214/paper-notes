# ForceFlow (arXiv:2605.11048, NeurIPS 2026) 분석 노트

*ForceFlow: Learning to Feel and Act via Contact-Driven Flow Matching* (arXiv v2 2026-08-25, v1 2026-05-11, NeurIPS 2026 포스터)를 표 재계산과 유의성, 그림 안 글자 값의 검정, 공식 코드 정적 대조, 직접 짠 1축 누르기 토이로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.11048에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **논문 결과의 재현에는 실로봇과 GPU가 필요합니다.** 평가는 xArm 6과 손목 6축 F/T 센서, RealSense 두 대의 실로봇이고, 공식 학습 코드(https://github.com/JokerESC/ForceFlow, MIT, 커밋 544bb35)는 CUDA GPU를 전제합니다. V2F(VLM 포인팅과 전환), 기준선, 소거 변형, 평가 코드는 저장소에 없습니다(2026-12-20 확인).
- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 수 초, 토이는 부분마다 40–80초입니다. GPU가 필요 없습니다.
- **산술 추정(측정 전):** 공식 설정의 학습 100,000걸음은 RTX 4090 한 장에 1.4–3.8시간, CPU 1 TFLOPS 가정이면 95–190시간입니다. 논문은 과제당 8–10시간이라고 적습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법(V2F, 비대칭 융합, 혼합 행동), 실험, 주장과 근거의 간격, 판 이력 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V14, 본문·표 대조 K1–K10, 같은 이름 기준선 값, 토이 T1–T3 |
| `analysis/04_code_verification.md` | 논문 ↔ 공식 코드 대조 D1–D16, 구현 가능성 |
| `analysis/recompute.py` | 표·본문 재계산과 검정 (numpy, scipy). V10(판 비교)은 `paper/paper.txt`와 `paper/paper_v1.txt`가 있어야 돕니다 |
| `analysis/toy_force_fusion.py` | 1축 누르기 토이: 힘 융합 방식·힘 예측(T1, T2, T2b), 청크 열린 루프(T3) (torch CPU) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib), 글자 겹침 계산 검사 포함 |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 직접 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib torch
mkdir -p paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2605.11048v2      # V10에만 필요
curl -L -o paper/paper_v1.pdf https://arxiv.org/pdf/2605.11048v1
pdftotext -layout paper/paper.pdf paper/paper.txt
pdftotext -layout paper/paper_v1.pdf paper/paper_v1.txt
python3 analysis/recompute.py
python3 analysis/toy_force_fusion.py --part nocue
python3 analysis/toy_force_fusion.py --part cue
python3 analysis/toy_force_fusion.py --part cue_size
python3 analysis/toy_force_fusion.py --part chunk
python3 analysis/plot_figures.py
```

토이의 네 부분은 이 순서로 차례로 돌립니다(`cue_size`는 `cue` 결과를 씁니다). 부분마다 맨 처음 학습하는 모델의 시드 0 값은 실행마다 조금 달라질 수 있습니다(`analysis/03_analysis.md` §12.2).

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0)라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 공식 코드 설정, 토이 결과로 다시 그렸습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 토이의 정책들은 공식 구조를 줄여 직접 짠 모듈이고 공식 코드가 아닙니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다. 다른 논문의 ForceVLA 값은 각 논문의 표·그림에서 가져온 값입니다.
