# Realtime-VLA FLASH (arXiv:2605.13778, NeurIPS 2026) 분석 노트

*Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs* (Jiahui Niu, Kefan Gu, Yucheng Zhao, Shengwen Liang, Tiancai Wang, Xing Hu, Ying Wang, Huawei Li; arXiv v1 2026-05-13; NeurIPS 2026 포스터, 본 트랙)를 표 재계산과 검정(Wilson, Newcombe, Fisher, Mantel–Haenszel, Holm), 공식 코드(dexmal/realtime-vla-flash, 커밋 `da6ceccad603695a8a3d6fa14dd410c3aadb536f`) 정적 대조, 직접 짠 CPU 토이(가우스 정책에서 검증기가 재는 것, 동기 루프 1차원 컨베이어 추종)로 분석한 자료입니다. 공식 코드는 실행하지 않았고 가중치는 받지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.13778에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 수 초, 토이는 약 10초이고 GPU가 필요 없습니다.
- **방법의 핵심(초안 + 흐름 매칭 끝점 검증 + 앞부분 수락 + 그리퍼 기반 대체)은 작은 흐름 정책에서 CPU로 구현할 수 있습니다.** 논문의 지연(RTX 4090D, Triton), LIBERO 스위트당 500회 평가, UR5 실로봇 결과는 GPU와 로봇이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·학회·라이선스, 방법, 평가 설정, 결과, 주장과 증거 사이, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V11, 불일치 K1–K7, 토이 T1–T3 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조표, 차이 D1–D15, 구현할 수 있는지 |
| `analysis/recompute.py` | 표 1–4·6–8 재계산과 검정 (numpy, scipy) |
| `analysis/toy_flash_conveyor.py` | CPU 토이: 가우스 검증 분석, 동기 컨베이어 추종, δ = 0 퇴화 사례 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 여섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 여섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_flash_conveyor.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스입니다(arXiv:2605.13778). 논문 그림은 넣지 않았고, 그래프는 모두 논문 표의 값과 우리 계산으로 다시 그렸습니다.
- 표 값은 인용과 재계산을 위해 옮겨 적었습니다(출처 arXiv:2605.13778).
- 공식 코드(Apache-2.0)의 파일 이름과 설정 값은 대조를 위해 인용했습니다. 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
