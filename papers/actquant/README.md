# ActQuant (arXiv:2605.24011, NeurIPS 2026) 분석 노트

*ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models* (Arash Akbari 외 13명; arXiv v4 2026-11-05, v1–v3와 대조; NeurIPS 2026 포스터, 본 트랙)를 표 재계산과 검정(Wilson, Newcombe, Fisher, Holm), GGUF 블록 형식 bpw 산술, 공식 코드(arashakb/ActQuant, 커밋 `b64791125070652fe6b554e244fe809c79ef5246`) 정적 대조, 직접 짠 CPU toy(작은 MLP 정책의 텐서별 혼합 비트 할당과 블록 척도 탐색)로 분석한 자료입니다. 공식 코드는 실행하지 않았고 가중치는 받지 않았습니다. 논문 원문 PDF는 넣지 않았습니다(arXiv:2605.24011에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **이 폴더의 계산은 CPU에서 끝납니다.** 재계산은 수 초, toy는 약 99초이고 GPU가 필요 없습니다.
- **방법의 두 단계(텐서별 비트 할당, Fisher 가중 블록 척도 탐색)는 작은 정책에서 CPU로 구현할 수 있습니다.** 논문의 LIBERO 설정당 2,000회 평가, 공식 양자화 파이프라인(CUDA), UR3 실로봇 결과는 GPU와 로봇이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.pdf` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 서지·판 이력·학회·라이선스, 방법, 평가 설정, 결과, 주장과 증거 사이, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 코드 자료 |
| `analysis/03_analysis.md` | 재계산 V1–V10, 불일치 K1–K7, toy T1–T3 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 대조표, 차이 D1–D14, 구현할 수 있는지, 주장 판정 C1–C9 |
| `analysis/recompute.py` | 표 1–15 재계산과 검정, GGUF bpw 산술 (numpy, scipy) |
| `analysis/toy_mixed_bit_policy.py` | CPU toy: MLP 정책의 혼합 비트 할당(Fisher, HSIC 논문식·코드식, 실측, 무작위)과 2단계 척도 절제 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 다섯 장 (numpy, matplotlib) |
| `analysis/*_results.json` | 각 스크립트의 결과 (가정, 시드, 시행 수 포함) |
| `report/figures/` | 직접 그린 그래프 다섯 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
python3 analysis/recompute.py
python3 analysis/toy_mixed_bit_policy.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 CC BY-SA 4.0입니다(arXiv:2605.24011). 논문 그림은 넣지 않았고, 그래프는 모두 논문 표의 값과 우리 계산으로 다시 그렸습니다.
- 표 값은 인용과 재계산을 위해 옮겨 적었습니다(출처 arXiv:2605.24011).
- 공식 코드(MIT)의 파일 이름, 행 번호, 설정 값은 대조를 위해 인용했습니다. 스크립트는 모두 이 분석에서 새로 짠 코드입니다.
