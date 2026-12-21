# 04 논문과 공식 코드의 대조 (VolCo, arXiv:2610.10197)

공식 저장소 `chzh9311/volco`를 커밋 `47cb5caaf93d51455355942c945ea738ca5922ea`(2026-11-23, CHANGELOG 태그 r.1.0)에서 얕게 받아 정적으로만 읽었습니다. 실행, import, 설치는 하지 않았고 가중치(Google Drive), GRAB, MANO는 받지 않았습니다. 저장소에는 라이선스 파일이 없습니다. 파일은 83개(약 11 MB)이고 코딩 에이전트용 지시 파일은 없었습니다. 이 문서의 D1–D16은 차이와 빈칸의 번호입니다.

## 1. 저장소 구성

| 경로 | 내용 |
|---|---|
| `scripts/train_volume_vae.py`, `train_handvae.py`, `train_diffusion.py` | 세 모듈 학습. `train_diffusion.py run_phase=test`가 생성과 평가 |
| `common/model/volumevaetrainer.py`, `volume_vae/` | VolumeVAE와 손실 |
| `common/model/volcodifftrainer.py`, `diff/` | VolCoDiff 학습·시험, 확산(MDM GaussianDiffusion 기반), UNet |
| `common/model/handobject.py`, `common/msdf/` | VolCo 계산(격자, 최근접 삼각형, 무게중심 CSE), Mosaic-SDF |
| `common/model/pose_optimizer.py` | 손 맞춤(식 7–8) |
| `common/utils/physics.py` | 안정성 손실(식 5, 부록 A) |
| `common/evaluation/eval_fns.py`, `bullet_simulation.py` | 평가 지표와 PyBullet 시뮬레이션 |
| `config/` | Hydra 설정. 기본 `volcodiff_128_8.yaml`, S판 `volcodiff_64_4.yaml` |
| 없음 | 표 1(접촉에서 복원)의 EPE·F-score·AUC 실행 경로, 기준선 학습·평가 코드, 표 4 행별 설정 |

## 2. 논문 ↔ 코드 대조표

| 항목 | 논문 | 코드 | 일치 |
|---|---|---|---|
| 격자 좌표 | x = p + s(2j − k − 1)/(k − 1) | `msdf.get_grid`: (2j − (k − 1))/(k − 1), j = 0..k−1, × scale | 일치 |
| 부피 크기·수·해상도 | s = 1 cm, N = 128, k = 8 (S판 64, 4) | `config/msdf/128_8.yaml` scale 0.01, num_grids 128, kernel 8 | 일치 |
| 부피 중심 | 표면에서 고르게 표집, Mosaic-SDF 따름 | `simplified_msdf.mesh2msdf`: 물체 꼭짓점의 최원점 표집 | 일치(방법 명시는 코드만) |
| 접촉값 | c = min{d0²/d², 1}, d0 = s/(k − 1) | `geometry.sdf_to_contact` method 2: clip(1/(d/d0 + 1e-4)², 0, 1), `norm_factor = scale/(k−1)` | 일치 |
| 거리 d | 손 표면 최근접점까지 | Kaolin `point_to_mesh_distance`(부호 없음) | 일치 |
| CSE | 4차원, 무게중심 좌표로 보간(식 1) | `hand_cse_4.ckpt`, 선형계 [v₁ v₂ v₃]w = y를 풀고 [0, 1]로 자른 뒤 정규화 | 일치(D14) |
| 부피 마스크 | 손 꼭짓점이 든 부피만, 나머지 0 | 체비셰프 거리 < scale | 일치 |
| VolumeVAE 잠재 | 128 | `volume_vae_128latent.yaml` feat_dim 128 | 일치 |
| VolumeVAE 손실 가중치 | λc 5.0, λcse 1.0, λcsew 0.5, β 1e-6 | w_contact 5.0, w_cse_value 1.0, w_cse_rec 0.5, w_kl 1e-6 | 일치 |
| VolumeVAE 학습 | AdamW 2e-4, 20 epoch | lr 0.0002, `max_epochs: 100`, README "100 epochs" | 차이(D1) |
| VolumeVAE 자료 | 5·10프레임마다, 점 40%·20%, 손이 든 부피만 | downsample 5/10/10, sample_rate 0.4/0.2/0.2, `far_point_rate: 0.1` | 차이(D8) |
| 손 VAE | 잠재 16, 꼭짓점 MSE + 1e-6 KL, 100 epoch | latent 16, (꼭짓점 MSE + 관절 MSE)/2 + 1e-6 KL, `max_epochs: 200` | 차이(D2) |
| 확산 목표 | 깨끗한 잠재 예측 | `model_mean_type: START_X`, 1,000단계, 선형 β 1e-4–1e-2 | 일치 |
| 확산 손실 가중치 | λcons = λrec = λstability = 0.1 | difference_loss 0.1, hand_recon_loss 0.1, stable_loss 0.1, latent_mse 1.0 | 일치 |
| L_rec | ‖V̂₀ − V₀‖² | (꼭짓점 MSE + 관절 MSE)/2 × 1000 | 차이(D4) |
| L_cons 기울기 | 재구성 잠재로는 기울기가 흐르지 않음 | `unet.py` 281행 `torch.no_grad()` | 일치 |
| 확산 학습 | AdamW 1e-4, 100 epoch | lr 1e-4, 100 epoch, 배치 64, GPU 2장, `StepLR(10, 0.8)` | 일치(스케줄러는 논문에 없음, D9) |
| 회전 증강 | 축 정렬 24회전 중 무작위 | 128_8 설정 `augment: false`, 64_4 설정 `augment: true` | 차이(D3) |
| 안정성 손실 | 여유 ±1 mm, 여백 1 mm, 식 (14) | `pene_th 1e-3`, `eps 1e-3`, k 0.2, μ 0.8, log(1 + Σ) | 차이(D5) |
| 손 맞춤 | AdamW 1,000번, λrep·λreg 값 없음 | 1,000번, lr 0.001, w_repulsive 0.05, w_regularization 0.1 | 빈칸 채움(D6) |
| 식 (3) 복원 | ε = 1e-8 | 가중 합 > 2인 꼭짓점만 씀 | 차이(D7) |
| 시험 표본 | 논문에 없음 | 물체당 20개, 시드 1987 | 빈칸(D10) |
| 지표 | 4.2절, 부록 C.4 | `eval_fns.py` | 정의 세부 차이(D11) |

## 3. 차이와 빈칸

| 번호 | 항목 | 논문 | 코드 | 영향 | 근거 |
|---|---|---|---|---|---|
| **D1** | VolumeVAE 학습 길이 | 20 epoch(377행) | `volume_vae.yaml` 44행 `max_epochs: 100`, README도 100 | 논문 결과가 어느 길이로 학습한 가중치인지 알 수 없음 | 설정 파일 |
| **D2** | 손 VAE | 꼭짓점 MSE + KL(식 18–19), 100 epoch | `handvae.py` 118행 (꼭짓점 + 관절)/2, `handvae.yaml` 43행 200 epoch. `w_param 0.5`는 쓰이지 않음 | 손실 꼴과 학습 길이가 다름 | 코드 |
| **D3** | 회전 증강 | 학습 자료에 24개 축 정렬 회전(부록 C.1, 1014행) | 기본 `volcodiff_128_8.yaml` 19행 `augment: false`. S판만 true. CHANGELOG v1.2.0에 "12 → 24 rotations" 수정 기록 | 기본 설정 그대로 학습하면 논문 서술과 다른 자료로 학습. 표 결과가 어느 쪽인지 알 수 없음 | 설정 파일 |
| **D4** | 손 가지 L_rec | 꼭짓점 L2(6쪽) | `gaussian_diffusion.py` 1511–1512행: (꼭짓점 MSE + 관절 MSE)/2 × 1000 | 관절 항이 더해지고 단위 배율이 붙음. λrec 0.1의 실제 무게가 논문 식과 다름 | 코드 |
| **D5** | 안정성 손실 | 식 (14) 선형 합, k·μ 값 없음 | `physics.py` 99행 log(1 + Σ), k 0.2, μ 0.8. 접촉 0.05 미만은 0(`volcodifftrainer.py` 315행). 중력은 늘 (0, 0, −1) | log로 큰 잔차의 기울기가 줄어듦. 물체 자세가 바뀌어도 중력 방향이 고정 | 코드, 설정 |
| **D6** | 손 맞춤 가중치와 정칙화 | λrep, λreg 값 없음. L_reg = ‖θ̂ − θ₀‖, L_rep 분모 (N − M)k³ | `hybrid.yaml` w_repulsive 0.05, w_regularization 0.1, lr 0.001. `pose_optimizer.py` 213행 L_reg = 61개 MANO 매개변수(이동·자세·모양) 차이 제곱의 평균, 202행 L_rep 분모는 비접촉 부피 수, 169행 L_vrec × 10000 | 재현에 필요한 값이 코드에만 있음. 정칙화가 노름이 아니라 제곱 평균 | 코드, 설정 |
| **D7** | 식 (3) 꼭짓점 복원 | Σ c w̄ x / (Σ c w̄ + ε) | `recover_hand_verts_from_contact`: 가중 합 > mask_th(맞춤 경로 2, 시각화 경로 k/4)인 꼭짓점만 남김. 시험에서 접촉 < 0.05는 0(`pose_optimizer.contact_th`) | 문턱이 복원 꼭짓점 수와 반발 손실의 접촉 부피 판정을 바꿈 | 코드 |
| **D8** | VolumeVAE 자료의 빈 부피 | 손 꼭짓점이 하나라도 든 부피만(1030행) | `grab_local_grid.yaml` 29행 `far_point_rate: 0.1`(손 없는 부피를 10% 더함), 손 없는 부피의 CSE를 절반 확률로 0 | 빈 부피를 0 잠재로 보내는 학습에 쓰이는 것으로 보이나 논문에 없음 | 설정, `datamodules.py` 268·414행 |
| **D9** | 확산 세부 | 학습률 1e-4만 | `StepLR(step_size=10, gamma=0.8)`(973행), 시간 단계를 t와 T − 1 − t 짝으로 뽑음(`rand_t_type: half`). 빈 부피는 0을 VAE로 인코딩한 뒤 `posterior.sample()`로 뽑아 표집 잡음이 섞임 | "상수 잠재"는 분산이 0에 가까울 때만 상수 | 코드, 설정 |
| **D10** | 시험 절차 | 물체당 표본 수, 시드, 실행 횟수 없음 | `n_samples: 20`, `seed: 1987`, GRAB 시험 물체 6개(`grab_dataset.test_objects`), 물체 회전 없음. 평균·표준편차는 모든 표본을 섞어 계산(`on_test_epoch_end`) | 표 2·3의 ±는 표본 사이 표준편차이고 실행 반복의 분산이 아님(`03` V5) | 설정, 코드 |
| **D11** | 지표 정의 | 4.2절, 부록 C.4 | PD: `trimesh.contains`로 물체 안 꼭짓점을 찾고 최근접 거리의 최댓값, 없으면 0. IV: 두 경계 상자 겹침 안 1 mm 격자 중심 중 물체 SDF > −1 mm이고 손 안인 점(228행). CA: 거리 δ = 5 mm(132행, 논문에 δ 값 없음)와 법선 반대 조건. CR: 물체 SDF > −5 mm인 손 꼭짓점이 하나라도 있으면 접촉(145행). 다양성: 모든 물체의 표본 관절을 섞어 표준화 KMeans 20개(935행). SD: PyBullet 1/240 s × 35단계, 마찰 3, 물체 1 kg, CoACD 볼록 분해 | IV는 물체 밖 1 mm 띠와 경계 상자 자르기 때문에 관통만 재지 않음(`03` T3). 엔트로피는 물체를 섞어 계산해 물체 안 다양성을 따로 재지 않음(`03` T5). README는 CoACD 판에 따라 SD가 조금 달라질 수 있다고 적음 | 코드 |
| **D12** | 기준선 평가 | 기준선 수치의 출처를 적지 않음 | 기준선 학습·평가 코드 없음. 표본별 IV/CA 지표가 코드에 있으나 논문에 없음 | 기준선을 같은 정의(특히 IV의 1 mm 띠, CA의 5 mm)로 쟀는지 알 수 없음 | 저장소 전체 검색 |
| **D13** | 표 1·4·5 실행 경로 | 표 1 EPE·F-score·AUC, 표 4 일곱 설정, 표 5 시간 | `calculate_fscore`, `EvalUtil`은 정의만 있고 호출하는 곳이 없음. 표 4는 `ldm.yaml`(손 가지 없음)과 점 접촉 설정 일부만 있고 행 3·5·6 설정은 없음(손실 가중치·맞춤기 덮어쓰기로 만들 수는 있음). 표 5 시간은 UNet·VAE·맞춤 시간을 잼 | 표 1과 표 4는 이 저장소로 바로 다시 만들 수 없음 | 저장소 전체 검색 |
| **D14** | 무게중심 좌표 계산 | [v₁ v₂ v₃]⁻¹ y | VolumeVAE 자료: 격자 중심 기준, 정칙화 없이 `solve_ex` + `nan_to_num`. 확산 학습: 물체 무게중심 기준, A + 1e-6 I | toy T4에서 가중치 치우침 0.05–3%(확산 경로)로 영향은 작음 | `datamodules.py` 414행, `handobject.py` 301행, `volcodifftrainer.py` 229행 |
| **D15** | CSE에서 가중치 | w_j = [e₁ e₂ e₃]⁻¹ ê_j (4 × 3이라 역행렬 없음) | `hand_cse.emb2Wvert`: (EEᵀ + 1e-6 I)⁻¹ E ê, [0, 1]로 자르고 정규화 | 논문 표기의 문제. 코드는 최소제곱 | `hand_cse.py` 85행 |
| **D16** | S판 설정 | 잠재 128 서술(3.2절) | `volume_vae_64latent.yaml`: 64 × 4³ 판은 잠재 64, 맞춤 w_repulsive 0.4 | 표 5 S판은 잠재 차원도 다름 | 설정 |

## 4. 구현할 수 있는지

**판정: 이 맥(Apple M4 Pro, 24 GiB, MPS, CUDA 없음)에서 논문 표의 재현과 공식 코드 실행은 할 수 없습니다. 표현과 복원, 지표는 CPU로 다시 짤 수 있고 작은 판은 toy로 끝냈습니다.**

- **공식 학습·평가: 불가(이 맥).** README가 CUDA 12.4, PyTorch3D 0.7.8(소스 빌드), Kaolin 0.18.0을 요구하고 VolCo 계산이 Kaolin CUDA 함수(`point_to_mesh_distance`)를 씁니다. 학습은 RTX 4090 두 장 기준입니다.
- **공식 가중치로 GRAB 평가: 조건부(NVIDIA GPU 기기, 승인 필요).** 가중치(Google Drive, 크기 확인 안 함), MANO(등록), GRAB(등록, GrabNet 전처리)가 필요합니다. 평가 자체는 물체 6개 × 20표본이라 GPU 한 장으로 짧게 끝날 것으로 보입니다(표 5의 표본당 10.7 s로 약 21분 추정, 측정 전).
- **CPU로 한 것(완료):** 표 재계산과 검정(V1–V13), 2차원 복원 toy(T1–T2), 지표 절차 toy(T3, T5), 무게중심 좌표 수치 확인(T4). 모두 numpy·scikit-learn, 합계 약 10초.
- **CPU로 할 수 있는 것(미실행):** 3차원 VolCo 계산과 식 (3) 복원을 numpy·trimesh로 다시 짜서 공개 손 메쉬 하나로 해상도별 복원 오차를 재는 일. MANO 대신 공개 손 메쉬가 필요하고 trimesh 설치 승인이 필요할 수 있습니다. 노력 3–5일(추정, 측정 전).
- **표 1 재현: 불가.** 실행 경로가 저장소에 없고(D13) GRAB·MANO가 필요합니다.
