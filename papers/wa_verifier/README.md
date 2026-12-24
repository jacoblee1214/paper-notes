# World Action Verifier (arXiv:2604.01985, NeurIPS 2026) 분석 노트

*World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry* (arXiv v2, 2026-05-29, v1 2026-04-02와 비교, NeurIPS 2026 포스터)를 표·그림 재계산(PDF 벡터 좌표 판독), 명제 3.1 검토, CPU toy, 공식 코드 두 저장소(world-action-verifier/wav_minigrid 커밋 3c8c16b, world-action-verifier/wav_robot 커밋 cbe437a) 정적 대조로 분석한 자료입니다. 공식 코드는 실행하지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2604.01985에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **로봇 실험(RoboMimic·ManiSkill)의 재현에는 GPU가 필요합니다.** 논문 부록 E.1 기준 환경당 약 40 GPU 시간(L40S 6장 또는 H100 3장)과 robosuite·ManiSkill 시뮬레이터, 확산 정책 궤적 수집이 필요합니다.
- **MiniGrid 실험은 모델과 데이터가 작아(저장소 안 체크포인트·데이터 약 8 MB) CPU에서 시작할 수 있을 것으로 봅니다.** 처리 시간은 측정 전입니다.
- **이 폴더의 계산은 CPU에서 끝납니다.** 그림 판독 약 3초, 재계산 1초 안, toy 약 17초입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 이론, 실험 설정, 결과표, v1 → v2 변경, 주장과 근거의 틈, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 코드와 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V12, 일관성 검사 K1–K11, 명제 3.1 검토, toy T1–T3 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조 D1–D15, 주장 판정 C1–C13, 구현 가능성 |
| `analysis/figure_read.py` | v2 그림 3–7·9·10과 v1 그림 3–7의 벡터 좌표 판독 (PyMuPDF). 원문 PDF `paper/paper.pdf`, `paper/paper_v1.pdf`가 필요 |
| `analysis/recompute.py` | 표 1·그림 값 재계산 (numpy, scipy). `figure_read_results.json`을 읽음 |
| `analysis/toy_wav_ranking.py` | toy: 명제 3.1의 선형-가우스 계산, 접촉이 있는 밀기 세계에서 순환 점수의 순위 품질 (numpy) |
| `analysis/plot_figures.py` | 그래프 여섯 장과 글자 상자 검사 (numpy, scipy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 반복 수 포함) |
| `report/figures/` | 직접 그린 그래프 여섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
mkdir -p paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2604.01985v2
curl -L -o paper/paper_v1.pdf https://arxiv.org/pdf/2604.01985v1
python3 analysis/figure_read.py
python3 analysis/recompute.py
python3 analysis/toy_wav_ranking.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 수치, 재계산, toy 결과로 다시 그렸습니다.
- 공식 저장소 두 곳에는 저장소 라이선스 파일이 없습니다. 이 폴더에는 공식 코드를 넣지 않았고, 대조 결과(설정 값, 함수 이름)만 적었습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다.
