# 02. 선행 연구와 관계

## 1. 계보

- **능동 인식:** Bajcsy·Aloimonos·Tsotsos의 능동 인식 재검토[5], Bohg 외의 상호작용 인식[4], 초기 능동 촉각 Goldberg·Bajcsy[40]. 논문은 능동 인식을 "무엇을 감지할지 알고 어디·어떻게·언제 표본을 얻을지 정하는 일"로 정의하고 POMDP의 특수한 경우로 씁니다(3.1절).
- **능동 촉각 학습:** 가우스 과정·베이즈 최적화로 다음 접촉을 고르는 연구[18, 41, 42], RL로 탐색과 판단을 함께 배우는 TANDEM[43], 촉각 배열로 형상을 탐색하는 HAM[44], 같은 저자들의 일반 능동 인식 RL인 APPLE[45]. 이 논문의 기준선은 HAM과 APPLE입니다.
- **벤치마크 틀:** Gymnasium[9], DeepMind Control Suite[10], 기억이 필요한 부분 관측 RL 벤치마크 POPGym[14]과 MIKASA[13]. ap_gym은 Gymnasium 환경에 미분 가능한 손실과 예측 목표를 묶은 형태입니다.
- **촉각 시뮬레이션:** TACTO[64], Taxim[65], 물리 기반 경로 추적 렌더링[66, 공저자 Duret·Chen·Peters]. TMBS의 Taxim 모드가 [65]이고, 물리 접촉(겔 변형)은 시뮬레이션하지 않습니다.
- **촉각 영상 변환:** Pix2Pix[85]로 깊이를 실제 촉각으로 바꾼 Church 외[83]와 Tactile Gym 2.0[84], CycleGAN[16]으로 GelSight 양방향 sim-to-real을 한 Chen 외[72]. 이 논문의 "실제 영상 왕복"은 [72]의 양방향 생성기를 시험 때 정책 입력 정규화에 쓰는 방식입니다.
- **촉각 데이터셋:** 표 17이 능동 시각 벤치마크 7개와 촉각·다중 감각 데이터셋 17개를 "데이터 공개 / 능동 벤치마크 / 감각"으로 비교하고, 촉각이면서 능동 벤치마크인 것은 이 논문뿐이라고 적습니다. Tactile Gym 2.0[84]은 촉각 RL 환경과 sim-to-real 실험을 갖췄지만 표 17에는 없고 부록 C의 영상 변환 맥락에서만 인용됩니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 바뀐 것 |
|---|---|---|
| 숫자 영상 | 고해상도 손글씨 숫자 데이터[73] | 침식·대칭·마칭 큐브로 3D 메시 13,580개 |
| CAD 모델 | ABC 데이터셋[69] | 부피·질량 중심 과제의 물체. Hugging Face 판(abc-dataset-small 52.9 GB) |
| 촉각 센서 | GelSight Mini[15] | 시뮬 센서와 실제 수집 센서 |
| 렌더러 | Taxim[65], CycleGAN[16, 72] | CycleGAN을 Real Tactile MNIST로 학습, 3채널 높이 지도 입력 |
| 기준선 | APPLE[45](SAC[75], CrossQ[76], PPO[77]), HAM[44] | 같은 틀에 무작위 행동 기준선 APPLE-RND |
| 하이퍼파라미터 탐색 | HEBO[82] | CircleSquare·TactileMNIST에서 시드 하나 |
| 학습 구현 | JAX[70], Flax[78], Hugging Face transformers[79] | 학습 루프 JIT, 재생 버퍼를 GPU 메모리에 |

## 4. 코드 자료 (확인 2026-12-21)

| 자료 | 링크 | 라이선스 | 커밋 | 내용 |
|---|---|---|---|---|
| TMBS | https://github.com/TimSchneider42/tactile-mnist | MIT | `3c16a6a` (2026-11-26) | 환경, 렌더러(Taxim·CycleGAN·깊이, torch와 JAX), RealSnap·Snap·DR 변형, CycleGAN 가중치 npz 2개, 기준선 곡선 CSV, 문서(`docs/`) |
| ap_gym | https://github.com/TimSchneider42/active-perception-gym | MIT | `6579937` (2026-11-08) | 이미지 분류·탐색, LightDark, LIDAR 환경과 손실 함수, 기준선 곡선 CSV |
| APPLE | https://github.com/TimSchneider42/apple | MIT | `b1792d9` (2026-11-05) | JAX 학습 코드, `config/`(agent, algorithm, optimizer, schedule, transformer, experiments) |
| 데이터 | Hugging Face `TimSchneider42/tactile-mnist-*` | cc-by-2.0 태그 (abc는 other) | - | mnist3d, touch-real-seq, touch-real-single 320x240·64x64, wrench, abc-dataset(-small) |
| 프로젝트 페이지 | https://timschneider42.github.io/tactile-mnist/ | - | - | 문서와 데이터 링크 |
