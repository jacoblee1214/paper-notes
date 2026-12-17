"""공개 파라미터 파일(논문의 네 액추에이터 × M1–M6, 24개)이 식별 범위의 경계에 붙었는지, 거의 0인지 확인한다.

범위는 2025-11-03 시점 소스(커밋 3840e433의 bam/model.py, 액추에이터 초기화)에서 옮긴 것이다:
  friction_base ≤ 0.2 (eRob 10), 부하 마찰 ≤ 0.5 (eRob 1.0), 점성 ≤ 1.0 (eRob 30), stribeck 부하 항 ≤ 1.0,
  이차항 ≤ 0.01, dtheta_stribeck ∈ [0.01, 3.0], alpha ∈ [0.5, 3.0],
  MX: kt ∈ [1,3], R ∈ [1,5], armature ∈ [0.001, 0.05]; eRob: kt ∈ [1,15], R ∈ [0.1,3.5], armature ∈ [0.001, 2.0].
(현재 main의 범위는 dtheta_stribeck [0.1, 1.0], alpha [1, 10]으로 좁혀졌다. 번들 파일은 옛 범위로 식별된 값이다.)
필요한 것: repo/ (https://github.com/Rhoban/bam, 커밋 a3d02daa3d97c0af5736bc9f47b3209537db7141) 의 params 파일을 데이터로 읽는다.
실행: python3 analysis/param_audit.py     결과: analysis/param_audit_results.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "repo/bam/params"

def bounds(motor):
    erob = motor.startswith("erob")
    b = {"friction_base": (0, 10 if erob else 0.2), "friction_stribeck": (0, 10 if erob else 0.2),
         "load_friction_base": (0, 1.0 if erob else 0.5), "load_friction_motor": (0, 1.0 if erob else 0.5), "load_friction_external": (0, 1.0 if erob else 0.5),
         "load_friction_stribeck": (0, 1.0), "load_friction_motor_stribeck": (0, 1.0), "load_friction_external_stribeck": (0, 1.0),
         "load_friction_motor_quad": (0, 0.01), "load_friction_external_quad": (0, 0.01),
         "dtheta_stribeck": (0.01, 3.0), "alpha": (0.5, 3.0), "friction_viscous": (0, 30 if erob else 1.0),
         "kt": (1, 15) if erob else (1, 3), "R": (0.1, 3.5) if erob else (1, 5), "armature": (0.001, 2.0) if erob else (0.001, 0.05)}
    if erob:
        b["friction_stribeck"] = (0, 10)
    return b

out = {}
for motor in ("mx64", "mx106", "erob80_50", "erob80_100"):
    for k in range(1, 7):
        p = json.loads((P / motor / f"m{k}.json").read_text())
        b = bounds(motor)
        at_hi, at_lo, tiny = [], [], []
        for name, v in p.items():
            if name in b:
                lo, hi = b[name]
                if abs(v - hi) <= 0.005 * (hi - lo): at_hi.append(name)
                elif abs(v - lo) <= 0.005 * (hi - lo) and lo > 0: at_lo.append(name)
                elif lo == 0 and v < 1e-3 * hi: tiny.append(name)
        out[f"{motor}/m{k}"] = {"at_upper_bound": at_hi, "at_lower_bound": at_lo, "near_zero(<0.1% of range)": tiny, "has_R": "R" in p}
stall = {}
for motor in ("mx64", "mx106"):  # 전압 제어: 정지 토크 = kt * vin * max_pwm / R (vin 15 V, max_pwm 0.9625: 소스의 MXActuator 상수)
    stall[motor] = {f"m{k}": round(json.loads((P / motor / f"m{k}.json").read_text())["kt"] * 15.0 * 0.9625 / json.loads((P / motor / f"m{k}.json").read_text())["R"], 2) for k in range(1, 7)}
out["implied_stall_torque_Nm"] = stall
(ROOT / "analysis/param_audit_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
n_hi = sum(1 for v in list(out.values())[:-1] if v["at_upper_bound"]); n_zero = sum(1 for v in list(out.values())[:-1] if v["near_zero(<0.1% of range)"])
print("files:", len(out) - 1, "with param at upper bound:", n_hi, "with near-zero param:", n_zero)
for k, v in list(out.items())[:-1]:
    if v["at_upper_bound"] or v["at_lower_bound"]: print(k, "hi:", v["at_upper_bound"], "lo:", v["at_lower_bound"])
