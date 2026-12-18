# 02. 선행연구와 관련 저장소

## 1. 계보

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 위상장 방정식 (Allen-Cahn, Cahn-Hilliard) | Chen 2002 [9], Chen & Zhao 2022 [8] | 지배 방정식(식 1–10) |
| KKS 모델 | Kim-Kim-Suzuki [40] | 석출 사례의 자유에너지 |
| 유한요소 미분가능 프레임워크 JAX-FEM | 저자 그룹 [37] | 이 논문의 기반. 조립, 솔버, 수반 `custom_vjp`가 여기 있음 |
| 결정 소성 JAX-CPFEM | 저자 그룹 [58] | PF-CPFEM 결합 데모(그림 6) |
| 비교 대상 PRISMS-PF | PRISMS Center [56] | 속도와 정확도 기준(그림 2, 3) |
| 암시적 PF 코드 MOOSE | [51] | 비교 서술만(GPU와 미분 없음) |
| GPU PF 코드 MicroSim | [55] | 유한차분, 유한체적, FFT만 지원(저자 서술) |
| 자동미분과 수반법 | JAX [41], 수반 [49] | 민감도 |
| 보정 최적화 | L-BFGS [107], SciPy [108] | 보정 |

가까운 대안은 (1) FFT 의사 스펙트럼 위상장 코드(주기 경계에서 매우 빠르고 JAX나 PyTorch로 쉽게 옮겨짐), (2) 유한차분 위상장을 JAX나 PyTorch로 직접 쓰는 방법, (3) 신경망 대리 모델(저자 그룹의 이전 연구 [10] 포함)입니다. 이 논문은 FEM을 택한 이유로 복잡한 형상, 이질 물성, 다중 물리 결합을 듭니다(Sec. 1). 단순 사각 영역 벤치마크에서는 유한차분이나 FFT가 더 가볍다는 점은 논문이 비교하지 않았습니다.

## 3. 로봇 시뮬레이션의 GPU 스택과의 연결

- **JAX 계열:** MuJoCo MJX(MuJoCo를 JAX로 옮겨 `vmap`으로 수천 환경 병렬), Brax(JAX 기반 강화학습 환경). 이 논문의 `jit`, `vmap`, `grad` 조합과 같은 도구입니다. 차이는 위상장은 하나의 큰 격자(공간 병렬)이고 로봇 RL은 많은 작은 환경(환경 병렬)이라는 점입니다.
- **다른 GPU 스택:** Isaac Lab(PhysX와 Warp), MuJoCo Warp, mjlab은 NVIDIA Warp 같은 커널 언어로 직접 GPU 커널을 씁니다. 자동미분은 Warp의 tape 기능이나 별도 구현이 필요합니다.
- **미분 가능 물리:** 긴 롤아웃의 역전파 메모리 문제(이 논문의 "명시적 수천 걸음 역전파는 비싸다")는 미분 가능 시뮬레이터 전반의 문제이며, 해법은 체크포인팅, 암시적 수반, 짧은 구간 절단입니다(`03` 토이 2).
- **PINN과의 관계:** 이 논문은 PINN이 아니라 이산화한 PDE를 풀고 그 해를 미분하는 방식(discretize-then-optimize)입니다. PINN은 신경망 하나가 해이므로 격자와 시간 적분이 없고, 미분은 PDE 잔차에 쓰입니다. 두 접근은 "역문제에서 PDE 매개변수를 기울기로 맞춘다"는 목표가 같습니다.

## 4. GitHub 표 (조회 2026-12-17, `gh api`)

| 저장소 | 역할 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| github.com/SuperkakaSCU/JAX-PF | 공식 코드 | GPL-3.0 | 38 | 2026-11-20 | 얕은 clone, 커밋 `408ace25b62c8f34cac50267da9024bbeffbdd80`, 4.7 MB. Python 약 7,900줄. 프로젝트 페이지는 찾지 못함 |
| github.com/deepmodeling/jax-fem | 기반 라이브러리 | GPL-3.0 | 약 800 | 2026-12-16 | 저장소에 없음(별도 설치). 읽지 않음 |
| github.com/SuperkakaSCU/JAX-CPFEM | 결정 소성 짝 코드 | 파일 없음(API 기준) | 94 | 2026-11-21 | 읽지 않음 |
| github.com/prisms-center/phaseField | 비교 대상 PRISMS-PF | API가 라이선스를 판별하지 못함 | 361 | 2026-12-14 | 읽지 않음 |
| github.com/jax-ml/jax | JAX | Apache-2.0 | 약 36,800 | 2026-12-17 | |
| github.com/google-deepmind/mujoco | MuJoCo (MJX 포함) | Apache-2.0 | 약 19,000 | 2026-12-17 | 로봇 쪽 연결 |

공식 저장소 구성: `phaseField/` 아래 allenCahn, cahnHilliard, coupledACCH, EshelbyInclusion, grainGrowth, spinodal, precipitation_WBM, calibration_precipitation. 각 사례에 explicit_fem, implicit_fem, diff_fem 폴더가 있고 `params.json`이 입력입니다. JAX-FEM의 `applications/` 폴더에 넣어 실행하는 구조입니다(README).
