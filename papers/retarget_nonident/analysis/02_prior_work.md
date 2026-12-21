# 02 선행연구와 관련 자료 (Cross-Skeleton Retargeting Non-Identifiability, arXiv:2609.37297)

## 1. 계보

**골격 사이 리타게팅.** 신경망 리타게팅은 골격 구조를 명시한 Skeleton-Aware Networks(Aberman et al., 2020)에서 시작해, 골격에 덜 묶인 임베딩 SAME(Lee et al., 2023), 골격 문맥을 조건으로 받는 Skeleton-in-Context(Wang et al., 2024)로 옮겨 왔습니다. 동물·비인간 몸으로 넓힌 것이 ACE(Li et al., 2023, 사람 → 비인간 적대적 대응 임베딩), 임의 위상의 확산 생성기 AnyTop(Gat et al., 2025), 짝 없는 흐름 매칭 리타게팅 MoReFlow(Kim et al., 2025), 희소 대응 패치 검색·혼합 Motion2Motion(Chen et al., 2025b)입니다. 이 논문은 이 흐름에 새 방법을 더하지 않고, 이 방법들이 주장하는 "원본 조건 사상"을 학습 증거가 정할 수 있는지를 묻습니다.

**몸이 바뀌는 모션 생성.** 단일 모션 확산(Raab et al., 2024), 큰 어휘의 물체 모션(Lee et al., 2025), 사람 → 네발 공유 코드북(Egan et al., 2024), 위상 무관 동물 모션 생성(Chen et al., 2025a)을 같은 압력의 예로 듭니다.

**식별성.** 비지도 분리 표현의 불가능성(Locatello et al., 2019), 보조 변수로 비선형 ICA를 식별하는 iVAE(Khemakhem et al., 2020)를 가장 가까운 비교로 듭니다. 정리 1은 이보다 좁게 "골격별 주변분포 맞추기는 골격 사이 상대 정렬을 고르지 않는다"고 말합니다.

**분포 수송.** 확산 슈뢰딩거 다리(De Bortoli et al., 2021), 짝 없는 신경 슈뢰딩거 다리(Kim et al., 2024)는 개체 대응 없이 두 주변분포 사이 결합을 배웁니다. 논문은 리타게팅에 빠진 것이 주변분포 사이 수송이 아니라 목표 디코더가 원본 개체를 해석하는 상대 정렬이라고 적습니다.

**모션 라이브러리.** 모션 그래프(Kovar et al., 2002)와 Motion2Motion처럼 실제 목표 클립을 돌려주는 방법을 진단용 비교기(ANCHOR, 무작위 참조)로 씁니다.

**논문이 인용하지 않은 가까운 결과** (이 분석에서 찾은 것, 원문과 견주어 읽을 때 참고):

- 짝 없는 영역 사상의 비유일성: CycleGAN 해 공간을 대칭군의 주 동질 공간으로 기술한 Moriakov et al.(ICLR 2020, "Kernel of CycleGAN as a principal homogeneous space"), 짝 없는 의미 사상이 원리적으로 정해지지 않고 최소 복잡도가 고른다는 Galanti, Wolf, Benaim(ICLR 2018). 정리 1과 같은 구조를 영상 번역에서 다룹니다.
- 비선형 ICA의 비식별성 구성(Hyvärinen and Pajunen, 1999): 가우스를 보존하는 측도 보존 사상이 무한히 많다는 구성은 정리 1의 게이지 군이 O(d)^K보다 훨씬 크다는 것을 보여 줍니다(`03` §1.2, 토이 T3).
- 대각 가우스 사후분포 VAE가 회전 대칭을 깨고 주성분 방향을 고른다는 Rolinek, Zietlow, Martius(CVPR 2019): 정리 1의 "Ω는 주변분포에만 의존" 가정이 표준 VAE ELBO에서는 정확히 맞지 않는 이유입니다(`03` §1.2).

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 |
|---|---|---|
| 데이터 | Truebones Zoo(상용), AnyTop 전처리와 분할 | 70 골격, 616 클립. 1,891 / 49 / 37 triple 집합은 저자 구성 |
| 평가 방법 | AnyTop, ACE, MoReFlow, Motion2Motion, 슈뢰딩거 다리 계열 | 원본 조건 변형(AnyTop), 13채널 재구현(Motion2Motion-Direct), 라벨 조건 흐름 AL-Flow는 저자 구성 |
| 거리 | 프로크루스테스 중첩(Goodall, 1991) | 프레임마다 중심 빼기·회전·등방 축척, 평균 제곱 오차(`04` D1) |
| 상관 | 피어슨(1896) | triple 안 세 쌍(클립 3개)–열 쌍(클립 5개) |
| 행동 수준 AUC | AnyTop·Truebones 라이브러리 검색 시험 | cluster tier, 질의 폴드 42·43 |
| 로봇 자료 | BONES-SEED(G1 대응 포함), LAFAN1(Ubisoft, CC BY-NC-ND 4.0), GMR(Araujo et al., 2025, MIT) | GMR 출력이 "참 대응" |
| 베이즈 최적 예측자 | Hastie et al., 2009 | 명제 1.1 |

## 4. GitHub와 코드 자료 (확인 2026-12-21)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| **공식 저장소** | https://github.com/LiZhYun/NeurIPS2026-Cross-Skeleton-Retargeting | MIT | 커밋 `63724558b9b93e920258b5b4ea06298b6aca95c3`(2026-09-30, "Add the arXiv link"), 2,815 KB, 파일 301개. `sif/`(NumPy 채점기), `benchmark/`(평가 집합 JSON), `methods/`(14개 방법), `robots/`, `synthetic/`, `latents/`, `results/`(논문 모든 수치의 결과 JSON), `paper/`(표·그림 생성). 얕은 clone으로 정적으로만 읽음 |
| AnyTop | https://github.com/Anytop2025/Anytop | MIT | 공식 저장소 `core/anytop/`에 포함 |
| GMR | https://github.com/YanjieZe/GMR | MIT | 스크립트(`robots/fetch_gmr.sh`)로 받음. 받지 않음 |
| Truebones Zoo | https://truebones.gumroad.com/l/skZMC | 상용, 재배포 불가 | 저장소에 없음 |
| BONES-SEED | https://bones.studio/ | BONES 라이선스(학술) | 저장소에 없음, 학습된 로봇 모델도 배포하지 않음(README) |
| LAFAN1 | https://github.com/ubisoft/ubisoft-laforge-animation-dataset | CC BY-NC-ND 4.0 | 저장소에 없음 |

공식 저장소가 있어 `04`는 논문 ↔ 코드 대조(D1–D12)로 썼습니다.
