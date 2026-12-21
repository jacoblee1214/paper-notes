# VolCo (arXiv:2610.10197, NeurIPS 2026 포스터) 분석 노트

*VolCo: Volumetric Contact for High-Fidelity Human Grasp Generation* (Zhuo Chen, Yihua Cheng, Aleš Leonardis, Hyung Jin Chang; arXiv v1, 2026-10-07, NeurIPS 2026 포스터)를 표 재계산과 유의성 검정, 공식 코드 정적 대조, CPU toy로 분석한 자료입니다. 논문 원문 PDF와 공식 코드는 넣지 않았습니다(arXiv:2610.10197, https://github.com/chzh9311/volco).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산 1초 안쪽(numpy, scipy), toy 한 프로세스 약 9초(numpy, scikit-learn). GPU가 필요 없습니다.
- **논문 수치의 재현에는** CUDA 12.4, PyTorch3D, Kaolin과 NVIDIA GPU가 필요하고, GRAB과 MANO는 등록이 필요합니다. 표 1 평가 경로와 기준선 코드는 공식 저장소에 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법(VolCo, VolumeVAE, 잠재 확산, 맞춤), 실험, 주장과 증거의 틈, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소별 출처, 코드와 자료 |
| `analysis/03_analysis.md` | 표 재계산 V1–V13, toy T1–T5, 일관성 검사 K1–K8 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조, 차이 D1–D16, 구현 가능성 |
| `analysis/recompute.py` | 표 재계산 (numpy, scipy). 원문 텍스트 `paper/paper.txt`의 행 번호를 함께 적음 |
| `analysis/toy_volco.py` | toy T1–T5 (numpy, scikit-learn, 시드 20261221) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (시드, 시행 수, 가정 포함) |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy scikit-learn matplotlib
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2610.10197v1
pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/toy_volco.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY-NC-SA 4.0(arXiv)입니다. 논문 그림은 넣지 않았고, 그래프는 모두 논문 표 값과 toy 결과로 다시 그렸습니다.
- 표 값과 본문 수치는 인용과 재계산을 위해 옮겨 적었습니다. 공식 저장소(커밋 47cb5ca, 저장소 라이선스 파일 없음)의 코드는 읽기만 하고 이 폴더에 복제하지 않았습니다.
- 스크립트는 모두 이 분석에서 새로 짠 코드입니다. `toy_volco.py`의 IV와 다양성 절차는 공식 코드가 설명한 절차를 따라 직접 짰습니다.
