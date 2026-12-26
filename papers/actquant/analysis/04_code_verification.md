# 04 논문과 공식 코드의 대조 (ActQuant, arXiv:2605.24011)

대상 저장소는 https://github.com/arashakb/ActQuant , 커밋 `b64791125070652fe6b554e244fe809c79ef5246`(2026-06-19), 라이선스 MIT입니다. llama.cpp 포크이고, `repo/`에 sparse checkout으로 받아 정적으로만 읽었습니다. 실행·import·빌드·설치는 하지 않았습니다. 공개 체크포인트는 Hugging Face 파일 목록 API로 크기만 확인했습니다. 확인 2026-12-26.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `tools/hsic/compute_hsic_tensor.py`, `compute_hsic_pi05.py`, `hsic_utils.py` | 1단계 점수: 행렬별 HSIC(X, Z), HSIC(Z, Y), F_out, F_in, sens |
| `tools/hsic/allocate.py`, `allocate_pi05.py` | 층 오차 제곱합 탐욕 할당, 형식 메뉴, llama.cpp 고정 규칙(비교용) |
| `tools/hsic/run_hsic_fisher_quant.sh`, `run_hsic_quant_pi05.sh` | OFT·π0.5 구동 스크립트(점수 → 할당 → `llama-quantize`) |
| `tools/fisher-diag/compute_amf_lq.py`, `compute_amf.py`, `compute_fisher_pi05.py` | 2단계 AMF·Action-Only Fisher 계산, GGUF로 저장 |
| `tools/fisher-diag/run_amf_lq_combined.sh` | OFT AMF 구동 스크립트 |
| `tools/fisher-diag/export_action_targets.py`, `get_pi05_calib_data.py` | 보정 에피소드 선택과 행동 목표 내보내기 |
| `src/llama-quant.cpp`, `ggml/src/ggml-quants.c` | 양자화 본체. per-weight 중요도 처리가 더해짐 |
| `tools/openvla-oft/`, `tools/pi0.5/` | C++ 런타임, PyTorch → GGUF 내보내기, LIBERO 평가 스크립트(`run_libero_eval.sh`), 속도 측정 |
| `tools/quantize/`, `tools/quantize-vision/` | `llama-quantize`, 비전 타워 양자화 |

양자화 파이프라인과 평가 코드가 있어 이 문서는 코드 대조(D1–D14)로 씁니다.

## 2. 논문 ↔ 코드 대조표

| 항목 | 논문 | 코드 | 판정 |
|---|---|---|---|
| 1단계 점수 | 식 (5) S = −HSIC(X, Z) + HSIC(Z, Y) | `F_out = -lx*hsic_x_out + ly*hsic_y_out`(`compute_hsic_tensor.py` 423행). 할당 기본 키 `F_out`(`allocate.py` 505행). README 예시는 `--score-key sens` | 기본은 일치, README 예시는 다름(D1) |
| λ_red, λ_act | 1, 1 | `--lx $LX --ly $LY`(구동 스크립트) | 일치(값은 스크립트 변수) |
| 커널 | "RBF throughout" | 은닉 RBF, **행동 Y 선형**(`kernel_y = "linear"` 기본 366·473행, 구동 스크립트 `--kernel-y linear`) | 다름(D2) |
| HSIC 추정량 | 식 (2) 편향 추정량 | GPU 경로 식 (2)(395–423행). CPU 경로는 CCA 정규화 HSIC(`hsic_utils.py` 78–110행) | 경로에 따라 다름(D2) |
| X, Z | 백본 입력·행렬 출력 은닉 상태, 표본 K개 | 첫 층 입력과 행렬 입출력을 토큰 전체에 평균 풀링(`--pool-all`, 223–236행) | 풀링은 논문에 없음(D3) |
| 할당 목적 | 식 (6) Σ_ℓ E_ℓ², η = 2^(−2b) | `E_l = Σ w(T)·2^(−2·bpw)`, `w = max(score, 0)`(`allocate.py` 5–16행) | 일치(음수 0 처리는 코드에만) |
| 풀이 | 이득/비트 탐욕, 가장 싼 형식에서 시작 | 같음, `--base-type IQ2_XS --max-type Q4_K` | 일치 |
| 예산 범위 | 평균 bpw ≤ b̄ | 블록 텐서만으로 `target_bits = target_bpw × total_params`(239–240행), `--n-layers 32` | 일치(블록 텐서만, D8) |
| AMF 손실 | 식 (8) α·L^act + (1 − α)·L^cls | `loss = (1 - alpha)*n_loss + alpha*a_loss`(`compute_amf_lq.py` 411행) | 일치 |
| α | OFT 0.5, π0.5 1.0 | 기본값 0.6(839행), OFT 구동 스크립트 0.5(`run_amf_lq_combined.sh` 23행) | 구동 스크립트는 일치(D4) |
| 행동 손실 | L^act(형태 미기재) | `--action-loss l1 --q 1`: 청크 8 × 7 행동의 L1 합 / 배치 | 코드에만 있음(D5) |
| Fisher 계산 | 식 (9) 표본별 기울기 제곱의 평균 | 배치 8개 평균 손실의 기울기 제곱을 누적(411–421행) | 다름(D5) |
| 원소 가중 | 식 (10) ω = F·√(σ_b² + w²), σ_b² 블록 평균 | llama.cpp `weight = qw·sqrtf(sigma2 + x²)`, sigma2는 256개 상위 블록 평균(형식에 따라 ×2) | 꼴은 같고 σ² 범위 다름(D6) |
| 척도 탐색 | 식 (11) 교대 최적화 | llama.cpp 기존 `make_qkx*`·i-quant 탐색 그대로 | 상류 코드(D6) |
| 보정 자료 | 60 에피소드(10/10/10/30), 시드 42 무작위 | 과제별 층화 `random.sample`, 기본 시드 42. OFT 구동 스크립트 파일 이름은 HSIC `_20` × 4, AMF `_20` × 3 + `long_50` | 선택 방식 일치, 수는 다름(D7) |
| 비전 타워 | §5.1 같은 목표 bpw, 부록 I Q3_K | README: Q4_K_M 고정, HSIC·AMF 없음 | 세 서술이 다름(D8) |
| 평가 | 과제당 50회 | `run_libero_eval.sh` `NUM_TRIALS` 기본 50 | 일치 |

## 3. 차이

### D1. README 예시의 점수 키
- 식 (5)는 행렬 출력의 점수 F_out입니다. `allocate.py`와 `run_hsic_fisher_quant.sh`의 기본 키도 `F_out`입니다.
- README "Supported backbones"의 예시 명령(252행)은 `--score-key sens`를 쓰고, 이어지는 예시 파일 이름(341행)도 `llm_iq2_xs_hsic_sens_..._fisher.gguf`입니다.
- `sens = F_out - F_in`(443·553행)은 행렬 입력의 점수를 뺀 값이고, 음수는 할당에서 0이 됩니다(`allocate.py` 11행). 같은 입력을 공유하는 Q·K·V와 gate·up은 F_in이 같아 출력 쪽 차이만 남습니다.
- 표 1이 어느 키로 만들어졌는지는 원문과 저장소에 없습니다. toy T1에서는 두 키의 순위가 서로 다르게 나왔습니다(`03` T1).

### D2. 커널과 추정량
- 논문 §3은 "We use the RBF kernel throughout"이라고 씁니다. 코드의 행동 Y 커널 기본값과 구동 스크립트는 선형 커널입니다. 은닉 상태만 RBF입니다.
- RBF 대역폭은 중앙값 휴리스틱으로, 제곱 거리의 중앙값 m에 대해 분산을 2·m²로 둡니다(`hsic_utils.py` 40–49행, GPU 350–355행). 주석은 HBaR 구현을 따른다고 씁니다. 논문에는 대역폭 서술이 없습니다.
- GPU 경로는 식 (2)의 편향 추정량, CPU 경로는 CCA 정규화 HSIC(`hsic_normalized_cca`, 기본 σ = 5)입니다. 구동 스크립트는 `--num-gpus`를 넘깁니다.

### D3. 토큰 풀링
X(첫 층 입력)와 각 행렬의 입출력은 토큰 전체 평균으로 줄인 뒤 HSIC를 계산합니다(`--pool-all`). 논문은 표본 K개의 은닉 상태라고만 쓰고 토큰 축 처리를 적지 않습니다.

### D4. α 기본값
`compute_amf_lq.py`의 `--alpha` 기본값은 0.6입니다. OFT 구동 스크립트는 0.5를 넘겨 논문(부록 G)과 README와 같습니다. 스크립트를 쓰지 않고 직접 부르면 0.6이 됩니다.

### D5. Fisher의 계산 단위
- 식 (9)는 표본마다 기울기를 제곱해 평균합니다("one backward pass per calibration sample").
- 코드는 배치 8개의 평균 손실로 한 번 역전파하고 그 기울기를 제곱해 쌓습니다. 배치 평균 기울기의 제곱은 표본별 제곱 평균과 다릅니다(평균 제곱 + 분산/B). 원소 사이 상대 크기도 바뀔 수 있습니다.
- 행동 손실은 OFT 학습 손실과 같은 L1입니다(`--action-loss l1`). 논문은 L^act의 형태를 적지 않습니다. 선택지로 L2, Mahalanobis, 세 손실 Fisher 합(`multi_loss`)도 있습니다.

### D6. 식 (10)과 llama.cpp imatrix 가중
- `ggml-quants.c`의 k-quant·i-quant 탐색은 원래 imatrix 값 qw에 √(sigma2 + x²)를 곱해 가중치로 씁니다(예: 993, 1197, 1399, 1604행). 식 (10)의 ω = F·√(σ² + w²)는 이 식에서 qw를 Fisher로 바꾼 것과 같습니다.
- 저장소는 원소별 Fisher를 per-weight imatrix로 넘기도록 `src/llama-quant.cpp`를 고쳤습니다(494–541행, 968–982행, 1052행). 척도 탐색(식 11) 자체는 상류 코드입니다.
- sigma2는 256개 상위 블록의 평균 제곱(형식에 따라 2배)이고, 식 (10)의 σ_b²는 블록 B개의 평균입니다.

### D7. 보정 자료의 수
- 선택 방식은 논문과 같습니다. `export_action_targets.py`(87–97행)와 `get_pi05_calib_data.py`(245–263행)가 과제별로 같은 수를 `random.sample`로 뽑고 기본 시드는 42입니다. π0.5 기본값은 Spatial·Object·Goal 10, Long 30입니다(362–365행).
- OFT 구동 스크립트가 읽는 파일 이름은 논문의 10/10/10/30과 다릅니다. HSIC는 `spatial_20`, `long_20`, `goal_20`, `object_20`(`run_hsic_fisher_quant.sh` 117–126행), AMF는 `spatial_20`, `object_20`, `goal_20`, `long_50`(`run_amf_lq_combined.sh` 4·16–21행 주석과 인자)입니다. 숫자가 에피소드 수인지는 저장소에 설명이 없습니다. OFT `.bin`을 만드는 `vla-scripts/get_llm_calib_data.py`는 `export_action_targets.py` 7행이 가리키지만 저장소에 없습니다.
- 논문은 두 신호가 같은 60개 에피소드에서 나온다고 쓰고(부록 E), 구동 스크립트는 HSIC와 AMF에 다른 파일 묶음을 줍니다.

### D8. 할당 범위와 비전 타워
- 할당은 블록 텐서(OFT 32층 × 7 = 224개)에만 걸립니다. 토큰 임베딩과 출력 헤드는 `llama-quantize` 기본값 또는 Q6_K로 따로 정합니다(`allocate.py` 362행 주석).
- 비전 타워는 README(272–274행)가 DINOv2·SigLIP를 Q4_K_M으로 한 번 양자화하고 HSIC·AMF를 쓰지 않는다고 씁니다. §5.1의 "같은 목표 bpw"와 부록 I의 "Q3_K"와 다릅니다(`03` V6).

### D9. "upstream unchanged" 서술
README(51–55행)는 상류 `src/`, `common/`, `ggml/`, `tools/quantize/`, `tools/quantize-vision/`이 "preserved unchanged"라고 씁니다. `src/llama-quant.cpp`에는 per-weight Fisher를 읽고 행마다 중요도를 나눠 넘기는 처리가 있습니다(D6). 결과에 영향을 주는 변경이 상류 경로 안에 있다는 뜻입니다.

### D10. 할당 목적의 세부
`allocate.py`는 η에 형식의 bpw(척도 포함, 예: Q4_K 4.5)를 넣습니다. 음수 점수는 0이 되어 그 행렬은 할당 목적에서 빠지고 바닥 형식에 남습니다. 식 (6)은 S를 그대로 곱하고 음수 처리를 적지 않습니다. 부록 H가 "action-relevance term exceeds the redundancy term at nearly every tensor"라고 쓰므로 F_out 기준으로는 음수가 드물 수 있지만, sens 기준에서는 음수가 더 많이 나올 수 있습니다.

### D11. OmniModel.cpp
논문은 계획자·에이전트 층·검증 고리로 된 에이전트형 변환 파이프라인을 설명합니다(부록 D). 저장소에는 그 결과물인 OpenVLA-OFT·π0.5 C++ 런타임과 내보내기 스크립트가 있고, 에이전트 파이프라인(프롬프트, 기술 라이브러리, 검증 고리)은 저장소에 없습니다.

### D12. 평가와 기준선
- `tools/pi0.5/run_libero_eval.sh`의 기본 시행 수는 과제당 50회로, 표 1을 설정당 2,000회로 본 가정(`03` §1)과 맞습니다. 평가 시드 처리는 클라이언트 쪽에 있고 저장소 범위 밖입니다.
- AWQ, GPTQ, QVLA 기준선을 만든 스크립트는 저장소에 없습니다.

### D13. 공개 체크포인트
`NU-World-Model-Embodied-AI/ActQuant-Pi05-LIBERO-3bpw`(모델 카드 MIT)에 `pi05.gguf` 2,358,105,568 byte와 토크나이저·정규화 통계가 있습니다(파일 목록 API, 2026-12-26). 크기는 표 1의 π0.5 3.0 bpw 2.4 GB에 가깝고 표 3의 2.7 GB와 다릅니다(`03` K3). 받지 않았기 때문에 텐서별 형식은 확인하지 않았습니다.

### D14. 실로봇 자료
UR3 한 팔·양팔 실험의 제어 코드, 과제 정의, 시연 데이터, 미세조정 체크포인트는 저장소에 없습니다.

## 4. 구현할 수 있는지 (이 맥: Apple M4 Pro, 약 24 GiB 통합 메모리, CUDA 없음)

**판정: 방법의 두 단계는 작은 정책에서 이 맥으로 구현할 수 있고, numpy toy로 구현해 시험했습니다(`03` T1–T3). 논문 수치의 재현은 이 맥에서 할 수 없습니다.**

- **가능, 완료:** 표 재계산과 검정(`03` V1–V10, K1–K7), 정적 코드 대조(이 문서), 혼합 비트 할당·척도 탐색 toy. numpy·scipy, 재계산 수 초, toy 약 99초.
- **가능, 미실행:** toy를 작은 트랜스포머 정책(torch, CPU)으로 바꿔 HSIC 점수와 실제 손상의 상관을 다시 재는 것. 설치된 torch로 되고 1–2일로 추정합니다(측정 전).
- **조건부(승인 필요):**
  - 공개 `pi05.gguf`(2.36 GB)를 받아 GGUF 헤더에서 텐서별 형식과 바이트를 읽는 것. 다운로드 1 GB 이상이라 승인이 필요합니다. 헤더 읽기 자체는 설치된 Python으로 됩니다.
  - 포크를 빌드해 CPU/Metal에서 π0.5 한 번 추론하기. 빌드와 공식 코드 실행이 필요하고, openpi 쪽 입력 준비(`tools/pi0.5/01_setup_env.sh` 등)는 별도 환경을 만듭니다. 속도는 측정 전입니다.
- **불가:**
  - HSIC·AMF 계산과 양자화 파이프라인 재실행. 구동 스크립트가 CUDA와 8 GPU를 전제하고, 논문 기준 백본당 L40S 약 2시간입니다. OFT 보정 `.bin` 생성 스크립트가 저장소에 없습니다.
  - LIBERO 2,000회 평가, RoboTwin 2,000회 평가(GPU).
  - UR3 한 팔·양팔 실험(로봇, 자료가 저장소에 없음).
- **노력 추정(측정 전):** CUDA GPU(48 GB급) 한 장이면 π0.5 공개 체크포인트로 LIBERO 한 스위트 평가에 환경 하루와 평가 반나절, 파이프라인 재실행은 체크포인트·보정 자료 준비를 포함해 2–3일로 봅니다.

## 5. 주장 판정

| ID | 주장 (위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | 3.0 bpw에서 OFT 95.0%, π0.5 94.8% 유지 (초록) | 수치는 표 1과 일치. 절대 성공률이고 fp16과의 차이(−2.05%p, −2.2%p)는 검출됨 | `03` V1 |
| C2 | 3 bpw 이하에서 동작하는 유일한 방법 (v1–v3 초록, arXiv 메타데이터, 프로젝트 페이지) | 표 1의 3.0 bpw AWQ·GPTQ·QVLA 값과 맞지 않음. v4 PDF 초록에서는 빠짐 | `03` V3, K6 |
| C3 | OFT 2.5 bpw 90.1%, QVLA 0.0% (초록) | 일치 | `03` V2 |
| C4 | π0.5 2.0 bpw에서 유일하게 동작, 48.0% (초록) | 일치. 네 칸 평균은 47.8 | `03` V3, K1 |
| C5 | 백본 14.3 → 2.7 GB, 5.3배 (초록) | 부록 K 기준 헤드 포함 전체 가중치. 백본만이면 6.0배 | `03` V5 |
| C6 | UR3에서 2.5배 적은 메모리로 fp16 성공률 유지 (초록) | 차이 −2.5%p(−15.6 ~ +10.7)로 검출 안 됨. 2.5배는 표 3 값이고 표 1로는 2.8배 | `03` V7, K3 |
| C7 | 양팔에서 AWQ가 잃는 장기 기술 유지 (초록, §5.2) | 방향 일치, 32/60 대 25/60 p = 0.27로 구분 안 됨 | `03` V8 |
| C8 | 토큰당 지연 최대 1.5배 감소 (기여 목록) | Q4_K_M 빌드의 값. ActQuant 4비트 미만 모형의 지연은 없음 | `03` V9 |
| C9 | 두 구성 요소가 독립적으로 기여하고 더해짐 (§5.2) | 표 5는 한 순서의 누적만 있음. AMF 단계 p = 0.16, HSIC 단계는 0.1 bpw 차이 포함 | `03` V4 |
