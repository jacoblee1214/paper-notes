# AMDP (arXiv:2606.22630, NeurIPS 2026 포스터) 분석 노트

*Scalable Maximum Entropy Reinforcement Learning for Diffusion Policies via Adjoint Matching* (arXiv v2, 2026-12-02)을 실행 시간 표 재계산, 수식 검산, 1차원 토이, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2606.22630에서 받을 수 있습니다). 논문 그림은 네 장만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **논문 결과 재현(63개 환경 x 10시드)은 GPU 시뮬레이션이 필요해 어렵습니다.** 오프폴리시 실험과 reverse-KL, 기준선 코드는 공식 저장소에서 확인되지 않았습니다.
- **공식 코드 실행은 새 설치가 필요합니다.** README는 CUDA 12를 전제합니다.
- **소형 환경에서의 재구현과 토이는 가능합니다.** `analysis/toy_ram_1d.py`(약 1분 30초, torch CPU)와 `analysis/recompute.py`(수 초, numpy)로 확인했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용, 논문 그림 네 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 그림 판독, 버전 차이 |
| `analysis/02_prior_work.md` | 선행 계보, 공식 저장소 표 |
| `analysis/03_analysis.md` | 재계산, 일관성 검사, 토이, 주장 판정 |
| `analysis/04_code_verification.md` | 공식 코드 대조, 라이선스, 구현 가능성 |
| `analysis/recompute.py` | 표 8과 설정 재계산, 이산화와 엔트로피 간극 (numpy, 수 초) |
| `analysis/toy_ram_1d.py` | 토이: 식 (14)의 고정점 반복 (torch CPU, 약 1분 30초) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 |
| `report/figures/` | 그래프 세 장(우리가 그림)과 논문 그림 네 장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy torch matplotlib
python3 analysis/recompute.py
python3 analysis/toy_ram_1d.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 링크 확인). 원문 PDF 저작권 표시는 찾지 못했습니다.
- 논문 그림 네 장은 저작자 표기와 함께 실었습니다("© 저자, CC BY 4.0, 출처 arXiv:2606.22630"). 시뮬레이터 화면과 사진 그림은 넣지 않았습니다.
- 공식 코드는 `github.com/serathilg/amdp`에 있습니다(MIT). 이 저장소에는 코드를 넣지 않았고, 정적으로만 읽었으며 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
