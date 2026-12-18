# 04. 공식 코드 대조와 구현 가능성 (arXiv:2601.06079 v1)

대상: `github.com/SuperkakaSCU/JAX-PF`, 커밋 `408ace25b62c8f34cac50267da9024bbeffbdd80`(얕은 clone, 2026-12-17 조회, GPL-3.0). 코드는 정적으로만 읽었고 실행, import, 설치를 하지 않았습니다. 이 저장소는 JAX-FEM(별도 설치, 읽지 않음)의 `applications/` 폴더에 넣어 쓰는 구조라서 조립기, 선형 솔버, 수반 `custom_vjp`의 핵심 구현(`jax_fem.solver`)은 대조하지 못했습니다. Python 약 7,900줄, 사례마다 `explicit_fem`, `implicit_fem`, `diff_fem` 폴더가 있고 입력은 `params.json`입니다.

## 1. 구조

| 논문 | 코드 위치 |
|---|---|
| Allen-Cahn 명시적 (식 12, 질량 행 합 대각) | `allenCahn/explicit_fem/explicit_AC.py` |
| 암시적 Newton, 걸음 루프 (식 14) | `allenCahn/implicit_fem/implicit_AC.py`의 `solver(...)` |
| AD 민감도 (Supp. Note 2) | `*/diff_fem/*.py`, `ad_wrapper` (JAX-FEM) |
| Cahn-Hilliard 혼합형 (식 9, 10) | `cahnHilliard/*` |
| grain growth (질서변수 여러 개) | `grainGrowth/*` |
| KKS 석출, 보정 | `precipitation_WBM/`, `calibration_precipitation/` |

## 2. 논문과 코드의 차이 (D 항목)

| 번호 | 논문 | 코드 | 비고 |
|---|---|---|---|
| D1 | Sec. 2.3: 자유에너지 도함수와 자코비안을 AD로 자동 생성 | Allen-Cahn과 Cahn-Hilliard의 명시적, 암시적 벤치마크는 도함수를 손으로 쓴 식으로 둔다(`f_local_grad(p) = 4p(p-1)(p-0.5)`). 주석에 "AD can be directly used here (jax.grad)"만 있다. `jax.grad`로 도함수를 만드는 곳은 결합 AC-CH(`coupledACCH`, 1계와 2계 도함수 모두) | 속도 벤치마크(그림 3)의 Allen-Cahn과 Cahn-Hilliard 코드 경로에는 AD 도함수가 들어가지 않는다. 결합 사례는 들어간다 |
| D2 | 그림 3: 2048², 512² 등 "mesh" | 벤치마크 코드는 2D 사각형 QUAD4 요소. 입력 기본 격자는 128²(명시적 AC), 64²(암시적 AC), 3D 입력 항목(`Lz`, `nz`)이 있는 Cahn-Hilliard 입력은 64³ 표기 | 부록 3의 "입방체"와 코드의 2D 요소가 다르다(03 K4). 그림 3 격자의 dt와 걸음 수 입력은 저장소에 없음 |
| D3 | 그림 3: Allen-Cahn 500,000걸음 | 기본 입력은 dt = 0.001, t_OFF = 5.0, 5,000걸음. 2048²의 안정 dt는 토이 A 외삽으로 약 3e-4(h²/(4Mκ)) | 그림 3의 dt와 도달 시간 입력 파일은 없음. 기본 dt = 0.001은 2048²에서 이 외삽 한계(약 3e-4)보다 크다(유한차분 토이에서 외삽한 값이라 유한요소 코드에는 근사) |
| D4 | 표 1: 5 단계, dt = 1, θ = (1, 2) | `diff_AC.py`는 dt = 1.0, t_OFF = 5.0(5걸음), 64², 목적 = 최종 상태 노드 합(`np.sum(sol_list[0])`), 중심차분 간격 0.01의 FDM(`(obj_upper − obj_below)/0.02`), 주석에 AD 102.502519, FDM 102.512117 | 표 1과 코드 주석의 AD, FDM 값이 같다. 부록 6의 FDM 설명(전방차분, 식 VI.4)과 코드의 중심차분이 다르다(03 K11) |
| D5 | Sec. 3.3: 기계 정밀도의 정확한 기울기 | FDM 간격이 0.01(상대 섭동 1%, 0.5%)로 고정 | 03 K9와 토이 B: 표 1의 차이 크기는 FDM 간격으로 설명되는 범위 |
| D6 | 식 12: 명시적 시간 적분, lumped 질량 | `get_mass`가 질량 행렬의 행 합(`A.sum(axis=1)`)으로 대각 질량을 만들고 `M_inv = 1/M`, 걸음은 `U + (−M_inv · residual)` | 논문과 일치. 질량 커널이 p/dt를 쓰므로 M에 1/dt가 들어 있다 |
| D7 | 시간 걸음은 컴파일된 한 걸음 함수 | `@jax.jit explicit_euler`를 파이썬 `for` 루프가 부른다. `lax.scan`, `fori_loop` 없음. 저장은 1000걸음마다 `save_sol`(VTU) | 걸음마다 파이썬 호출이 있고, 저장 시간이 벽시계에 들어가는지는 논문에 없다. `time.time()`은 `simulation()` 전체(메쉬 생성, 컴파일, 초기 조건 포함)를 잰다 |
| D8 | 그림 3: 속도 시간 | 코드의 시간 측정은 위와 같이 프로그램 전체 | 컴파일 시간, 메쉬 생성, 저장이 그림 3의 값에 포함되는지는 논문에 없다 |
| D9 | 정밀도 | `jax_enable_x64`로 float64 | 논문에 정밀도 서술이 없다. 메모리와 속도 비교(CPU 쪽도 double)에 영향 |
| D10 | Sec. 3.5, 식 23: 목적은 변형별 가중 오차 제곱합 | `obj = w·Σ_j Σ_i (η_j − η_j,ref)²`, w = 1000, j = 1–3(질서변수만) | 일치. 농도는 목적에 없다(03 V10과 같은 서술) |
| D11 | Sec. 3.5: L-BFGS, 하한 0.7, 상한 1.5 | `scipy.minimize(method="L-BFGS-B")`, 경계 [0.7, 1.5], 초기값 1.2, `jac=derivative_wrapper`. 종료 조건은 목적값 < 1.0(`SystemExit`)과 콜백 100번 | 일치. 그림 8a의 18번째 호출 종료는 이 조건 때문이 아니다. 목표 데이터는 `vtk_ref_1000steps/`의 `.npy` |
| D12 | Sec. 3.5: "합성 2D 이미지" | 보정 코드는 2D QUAD4, 96×96, dt = 0.012, t_OFF = 12(1,000걸음), 암시적, 매개변수 8개(E, ν, Eβ, νβ, Mη1, Mη2, Mη3, Mc 순) | 그림 8과 같은 형태. 코드는 매 호출마다 1,000걸음을 암시적으로 풀고 수반 역전파(`custom_vjp`)로 기울기를 얻는다 |
| D13 | 표 3: μα는 푸아송 비 | 코드 `nu`(푸아송 비) | 일치. 표 3의 이름과 그림 8b의 이름 붙이기가 서로 다르다(03 K1) |
| D14 | grain growth 6–20개 변수, 약 270 s | 입력은 128³ 표기(`Lz`, `nz`)에 dt = 0.1, t_OFF = 100이고 코드는 2D 요소 | 입력만으로는 논문의 270 s 설정(격자, 걸음 수)을 확정할 수 없다(03 K12) |
| D15 | Sec. 3.4: PF-CPFEM 결합 | JAX-CPFEM은 별도 저장소(읽지 않음) | 이 저장소로는 결합 데모를 확인할 수 없다 |
| D16 | JAX-FEM 의존 | README는 특정 판 고정(JAX와 JAX-FEM의 이전 판 미지원) | 재현에는 같은 판 환경이 필요하다 |
| D17 | 위상장 결합 (`calibration_precipitation`의 상태 갱신) | `fwd_pred_pf`, `fwd_pred_u`를 번갈아 부르는 파이썬 루프, 걸음마다 내부 변수 목록을 갱신. 같은 목록 객체를 제자리에서 곱해 계수를 적용(`params[3] = coeff1*params[3]`) | 반복 호출 사이에 `custom_init`, `set_initial_params`로 되돌린다. 호출 사이에 상태를 되돌리는 절차가 필요한 구조로 읽힌다(Allen-Cahn `diff_AC.py`에서도 같은 패턴) |

D4, D6, D10, D11, D13은 논문과 일치하는 항목이고 나머지는 논문 서술과 코드가 다르거나 논문에 없는 설정입니다.

## 3. 라이선스와 자원

- 코드는 GPL-3.0입니다(LICENSE 파일 확인). 기반 JAX-FEM도 GPL-3.0입니다. 저장소 크기는 약 4.7 MB이고 가중치와 큰 데이터는 없습니다. 보정 목표 데이터(`.npy`와 `p_001000.vtu`)가 저장소 안에 있습니다.
- 논문은 arXiv 라이선스가 CC BY-NC-SA 4.0이라 논문 그림은 공개본에 쓰지 않습니다(README 라이선스 절).

## 4. 구현할 수 있는지

**판정: 이 맥에서 논문 전체 재현은 하지 않고, 구조를 보여 주는 작은 구현은 완료했습니다.** 이 맥은 Apple M4 Pro, 약 24 GiB, MPS가 있고 CUDA와 JAX가 없습니다.

| 항목 | 이 맥 | 필요한 것 | 노력 추정 |
|---|---|---|---|
| 공식 코드로 벤치마크(그림 3, 4) | 불가 | A100급 GPU, JAX CUDA, JAX-FEM 고정 판 | 환경 맞추기 1–3일(GPU 확보 전제) |
| 작은 격자(64², 128²)의 공식 코드 | 조건부 | JAX(CPU), JAX-FEM 설치(승인 필요), 실행 승인 | 설치 반나절, 실행은 분 단위(추정, 측정 전) |
| 표 1 (AD 대 FDM) | 조건부 | 위와 같음. 5걸음, 64² | 수 분 |
| 보정(그림 8) | 조건부, 느릴 가능성 | 매 호출 1,000걸음 암시적(96²), 100번 호출까지 | 측정 전. 호출당 시간은 모름 |
| 유한차분 Allen-Cahn의 자체 구현(numpy, torch) | 가능, 완료 | 없음 | 토이 1, 2로 완료 |
| 유한요소 위상장을 torch로 처음부터 | 가능 | QUAD4 조립, lumped 질량 | 1–2주(추정) |
| 같은 구조의 JAX 코드를 CPU JAX로 | 조건부 | JAX 설치 승인 | 수일(추정) |
| PRISMS-PF 24코어 비교 재현 | 불가 | 24코어 워크스테이션, C++/deal.II 빌드 | 이 맥에서는 불가 |

PF–CPFEM 결합(그림 6)과 grain growth 270 s 조건은 입력이 저장소에 없거나 별도 저장소(JAX-CPFEM)에 있어 확정하지 못했습니다.
