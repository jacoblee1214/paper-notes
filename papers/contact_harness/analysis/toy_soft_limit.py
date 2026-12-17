"""토이 T1: 1축 접촉에서 소프트 한계 절단(Algorithm 1)이 접촉력을 어디까지 묶는가.

논문 §3.4와 부록 B.2의 주장: 기준 위치를 작은 증분으로 옮기고, 측정 힘이 소프트 한계 Fs를 넘은 축의
접촉 방향 증분을 버리면 접촉력이 Fs 근처에 머문다("force along that axis stays close to Fs").
이 토이는 그 주장을 가장 단순한 모델에서 수치로 확인한다.

모델 (SI 단위, 한 축, 표면은 x = 0이고 x > 0이 표면 안쪽)
  - 말단 질량 m = 2 kg, 임피던스 F = K (x_r - x) - D v, D = 2 * 0.9 * sqrt(K m) (부록 E.1.1의 감쇠비 0.9)
  - 표면은 스프링 k_e = 2e4 N/m (딱딱한 접촉), 힘 측정은 시정수 10 ms 저역통과 (sim_robot_server.py WRENCH_TAU 값)
  - 바깥 루프는 dt_out마다 측정 힘을 읽고, 명령 속도 v로 기준 위치 증분 v*dt_out을 만든다
  - 절단: |f| > Fs 이고 증분이 표면 쪽이면 그 증분을 버린다 (식 Alg. 1의 f_i * dp_i < 0 과 같은 방향 규칙)
  - 하드 한계: |f| >= 50 N 이면 배치를 중단하고 기준을 그 자리에 둔다
  - 절단을 끈 경우(no_clip): 소프트 절단 없이 하드 한계 중단만 둔다 (부록 E.7, 코드의 no_soft_limit 절제와 같은 구성)
설정값은 논문 표 S2와 공식 코드의 기본값에서 가져왔다. 파라미터는 아래 CASES에 있다.
  sim_rokae_like : K = 400 N/m (부록 E.1.1), dt_out = 0.05 s, v = 0.035 m/s
  franka_real    : K = 2000 N/m (시작 스크립트 기본값), dt_out = 0.02 s, v = 0.025 m/s
  sim_stiff      : K = 3000 N/m (코드의 no_compliance_limit 절제값), dt_out = 0.05 s, v = 0.035 m/s
이 토이는 접촉 동역학의 검증이 아니라 "절단 한계의 여유"를 보는 계산이다. 실제 로봇의 마찰, 힘 추정 오차,
관절 동역학은 넣지 않았다. 실행: python3 analysis/toy_soft_limit.py (1초 안팎, numpy만 씀)
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_soft_limit_results.json"
M = 2.0
KE = 2.0e4
TAU_F = 0.010
HARD = 50.0
DT = 1e-3


def simulate(K, dt_out, v, Fs, clip, travel=0.12, start=-0.02, T_max=8.0, keep_series=False):
    D = 2 * 0.9 * np.sqrt(K * M)
    x, xd, xr = start, 0.0, start
    f_meas = 0.0
    steps_out = max(1, int(round(dt_out / DT)))
    series = []
    peak = 0.0
    clipped = 0
    aborted = False
    moved = 0.0
    n = int(T_max / DT)
    t_clip_first = None
    for i in range(n):
        if i % steps_out == 0 and not aborted:
            f = f_meas
            if abs(f) >= HARD:
                aborted = True
            else:
                dp = v * dt_out if moved < travel else 0.0
                if clip and abs(f) > Fs and f * (-dp) < 0:  # 표면 방향 증분(양의 x)에 대해 반작용 힘 f > 0
                    dp = 0.0
                    clipped += 1
                    if t_clip_first is None:
                        t_clip_first = i * DT
                xr += dp
                moved += (v * dt_out if moved < travel else 0.0)  # 명령 진행도는 절단과 무관하게 센다
        f_env = KE * max(0.0, x)
        a = (K * (xr - x) - D * xd - f_env) / M
        xd += a * DT
        x += xd * DT
        f_env = KE * max(0.0, x)
        f_meas += (f_env - f_meas) * DT / TAU_F
        peak = max(peak, f_env)
        if keep_series and i % 5 == 0:
            series.append((i * DT, f_env, x, xr))
    return {"peak_N": peak, "final_N": f_env, "clipped_steps": clipped, "aborted_by_hard_limit": aborted,
            "ref_beyond_surface_mm": 1000 * xr, "t_first_clip": t_clip_first, "series": series if keep_series else None}


CASES = {"sim_rokae_like": dict(K=400.0, dt_out=0.05, v=0.035),
         "franka_real": dict(K=2000.0, dt_out=0.02, v=0.025),
         "sim_stiff": dict(K=3000.0, dt_out=0.05, v=0.035)}


def main():
    res = {"params": {"m_kg": M, "k_env_N_per_m": KE, "wrench_lowpass_s": TAU_F, "hard_N": HARD, "dt_s": DT}}
    rows = []
    for name, c in CASES.items():
        for Fs in (10.0, 20.0, 25.0):
            for clip in (True, False):
                r = simulate(clip=clip, Fs=Fs, **c)
                pred = Fs + c["K"] * c["v"] * c["dt_out"]
                rows.append({"case": name, **c, "Fs": Fs, "clip": clip, "peak_N": round(r["peak_N"], 2),
                             "final_N": round(r["final_N"], 2), "clipped_steps": r["clipped_steps"],
                             "hard_abort": r["aborted_by_hard_limit"],
                             "predicted_Fs_plus_K_v_dt": round(pred, 2),
                             "overshoot_over_Fs_N": round(r["peak_N"] - Fs, 2)})
    res["table"] = rows
    # 시계열 (그림용): Fs = 10 N, 세 경우의 절단 켬과 끔
    res["series"] = {}
    for name, c in CASES.items():
        for clip in (True, False):
            r = simulate(clip=clip, Fs=10.0, keep_series=True, T_max=6.0, **c)
            res["series"][f"{name}|{'clip' if clip else 'noclip'}"] = [(round(a, 3), round(b, 3)) for a, b, _, _ in r["series"]]
    # 소프트 한계 25 N인데 franka 컨트롤러 오차 클립(0.01 m)이 걸리면 어떻게 되나: 스프링력 상한 K * clip
    res["franka_spring_saturation_N"] = {"K2000_clip0.03": 2000 * 0.03, "K2000_clip0.01": 2000 * 0.01,
                                          "K1500_clip0.01": 1500 * 0.01}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    hdr = f"{'case':16s} {'Fs':>4s} {'clip':>5s} {'peak':>7s} {'final':>7s} {'pred':>7s} {'clipped':>7s} {'hard':>5s}"
    print(hdr)
    for r in rows:
        print(f"{r['case']:16s} {r['Fs']:4.0f} {str(r['clip']):>5s} {r['peak_N']:7.2f} {r['final_N']:7.2f} "
              f"{r['predicted_Fs_plus_K_v_dt']:7.2f} {r['clipped_steps']:7d} {str(r['hard_abort']):>5s}")


if __name__ == "__main__":
    main()
