"""논문 식(1)–(13), 알고리즘 1로 마찰 모델 M1–M6를 다시 구현하고, 공개된 파라미터 파일과 골든 롤아웃을 데이터로 읽어 비교한다.

필요한 것: 공식 저장소의 얕은 복제를 `repo/`에 둔다 (https://github.com/Rhoban/bam 의 커밋
a3d02daa3d97c0af5736bc9f47b3209537db7141, `git clone --depth 1 <주소> repo`). 파이썬 패키지 bam은 가져오지도 실행하지도 않고
json과 numpy(allow_pickle=False)로 파일만 읽는다. 액추에이터 상수(전원 전압, 오차 이득, 최대 듀티 등)는 소스를 읽어 옮긴 것이다.
실행: python3 analysis/toy_models.py   (단일 프로세스, 1분 안팎)
결과: analysis/toy_models_results.json
"""
import json, pathlib, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARAMS = ROOT / "repo/bam/params"
G = 9.80665
DT = 0.005

# ---------- 마찰 예산 (논문 식 3, 6–10) ----------
def budget(model, p, tm, te, dq, q_variant="code"):
    """tau_f^m. p는 파라미터 파일의 dict. 키 이름은 파일 그대로."""
    Kv, Kc = p["friction_viscous"], p["friction_base"]
    out = Kv * abs(dq) + Kc
    if model in ("m2", "m4", "m5", "m6"):
        s = np.exp(-abs(dq / p["dtheta_stribeck"]) ** p["alpha"])
    if model == "m2":
        out += s * p["friction_stribeck"]
    elif model == "m3":
        out += p["load_friction_base"] * abs(tm - te)
    elif model == "m4":
        out += p["load_friction_base"] * abs(tm - te) + s * (p["friction_stribeck"] + p["load_friction_stribeck"] * abs(tm - te))
    elif model in ("m5", "m6"):
        out += abs(p["load_friction_motor"] * tm - p["load_friction_external"] * te)
        inner = p["friction_stribeck"] + abs(p["load_friction_motor_stribeck"] * tm - p["load_friction_external_stribeck"] * te)
        if model == "m6":
            Kmq, Keq = p["load_friction_motor_quad"], p["load_friction_external_quad"]
            if abs(tm) > abs(te):
                Q = Keq * te ** 2
            elif abs(tm) < abs(te):
                Q = Kmq * tm ** 2
            else:
                Q = 0.0  # 논문은 |tm| = |te|를 정의하지 않는다
            if q_variant == "code" and np.sign(tm) == np.sign(te):
                Q = 0.0  # 공식 코드와 문서: 두 토크가 반대 방향일 때만 적용
            inner += Q
        out += s * inner
    return out

# ---------- 모터 모델 (식 12–13, 14–15와 소스의 상수) ----------
MOTORS = {
    "mx106": dict(kind="volt", vin=15.0, err=0.158, pwm=0.9625, kp=32.0, m=0.5, arm=0.05, l=0.15),
    "mx64": dict(kind="volt", vin=15.0, err=0.158, pwm=0.9625, kp=32.0, m=0.5, arm=0.05, l=0.15),
    "erob80_100": dict(kind="amp", vin=48.0, kp=25.0, m=5.0, arm=0.5, l=0.5, damping=2.0, imax=12.0, R=2.0),
    "erob80_50": dict(kind="amp", vin=48.0, kp=25.0, m=5.0, arm=0.5, l=0.5, damping=1.0, imax=12.0, R=2.0),
}

def motor_torque(c, p, qt, q, dq, enable):
    kt = p["kt"]
    if c["kind"] == "volt":
        R = p["R"]
        duty = np.clip((qt - q) * c["kp"] * c["err"], -c["pwm"], c["pwm"])
        return (kt * c["vin"] * duty / R - kt ** 2 * dq / R) * enable
    R = p.get("R", c["R"])  # 파일에 R이 없으면 소스의 기본값(2.0)을 쓴다 (eRob80_100 파일에는 R이 없다)
    amps = np.clip((qt - q) * c["kp"] + c["damping"] * np.sqrt(c["kp"]) * (0.0 - dq), -c["imax"], c["imax"]) * enable
    tq = kt * amps
    vb = kt / R * c["vin"]
    emf = kt ** 2 * dq / R
    return float(np.clip(tq, -vb - emf, vb - emf))

# ---------- 궤적 (소스의 3개 궤적을 같은 정의로 다시 씀) ----------
def hermite(keys, t):
    if t < keys[0][0]: return keys[0][1]
    if t > keys[-1][0]: return keys[-1][1]
    for (t0, x0, d0), (t1, x1, d1) in zip(keys[:-1], keys[1:]):
        if t0 <= t <= t1:
            h = t1 - t0; u = (t - t0) / h
            return ((2*u**3 - 3*u**2 + 1) * x0 + (u**3 - 2*u**2 + u) * h * d0 + (-2*u**3 + 3*u**2) * x1 + (u**3 - u**2) * h * d1)

TRAJ = {
    "sin_time_square": lambda t: (np.sin(t ** 2), True),
    "lift_and_drop": lambda t: (hermite([[0, 0, 0], [2, -np.pi / 2, 0]], t), t < 2.0),
    "up_and_down": lambda t: (hermite([[0, 0, 0], [3, np.pi / 2, 0], [6, 0.8 * np.pi / 2, 0]], t), True),
}

# ---------- 시뮬레이터 (알고리즘 1) ----------
def simulate(model, p, c, traj, duration=3.0, integ="code", q_variant="code", use_arm=True, q0=None, dq0=0.0, enable_override=None, record=False):
    arm = c["arm"] if use_arm else 0.0
    J0 = c["m"] * c["l"] ** 2 + arm / 3 * c["l"] ** 2 + p["armature"]
    ts = np.arange(0.0, duration, DT)
    q = TRAJ[traj](0.0)[0] if q0 is None else q0
    dq = dq0
    pos, work, powmax = [], 0.0, 0.0
    npos = 0
    for t in ts:
        qt, en = TRAJ[traj](t)
        if enable_override is not None: en = enable_override
        pos.append(q)
        tm = motor_torque(c, p, qt, q, dq, 1.0 if en else 0.0)
        te = -(c["m"] + arm / 2) * G * c["l"] * np.sin(q)
        tfm = budget(model, p, tm, te, dq, q_variant)
        net = tm + te
        tstop = J0 / DT * dq + net            # 식 (4)의 부호 반대, 알고리즘 1 5행
        tf = -np.sign(tstop) * min(abs(tstop), tfm)   # 식 (5)
        acc = (net + tf) / J0
        dq_new = dq + acc * DT
        if integ == "code":
            dq_new = float(np.clip(dq_new, -100, 100))
            q_new = q + dq_new * DT
        else:  # 논문 알고리즘 1의 9행
            q_new = q + dq * DT + 0.5 * acc * DT ** 2
        w = tf * 0.5 * (dq + dq_new) * DT
        work += w
        if w > 1e-12: npos += 1
        powmax = max(powmax, w)
        q, dq = q_new, dq_new
    return np.array(pos), dict(work=work, max_step_work=powmax, steps_positive=npos, steps=len(ts))

def main():
    t0 = time.time()
    gold = np.load(ROOT / "repo/tests/golden/rollouts.npz", allow_pickle=False)
    res = {"golden_compare": {}, "passivity": {}, "dead_zone": {}, "slopes": {}, "q_jump": {}}
    variants = {
        "A_code_equations": dict(integ="code", q_variant="code", use_arm=True),
        "B_paper_integration": dict(integ="paper", q_variant="code", use_arm=True),
        "C_paper_Q": dict(integ="code", q_variant="paper", use_arm=True),
        "D_paper_strict": dict(integ="paper", q_variant="paper", use_arm=False),
    }
    for motor, c in MOTORS.items():
        for k in range(1, 7):
            model = f"m{k}"
            p = json.load(open(PARAMS / motor / f"{model}.json"))
            for traj in TRAJ:
                ref = gold[f"{motor}/{model}.json|{traj}"]
                row = {}
                for vn, kw in variants.items():
                    q, _ = simulate(model, p, c, traj, **kw)
                    row[vn] = float(np.max(np.abs(q - ref)))
                res["golden_compare"][f"{motor}|{model}|{traj}"] = row
    # 수동성: 마찰이 한 스텝에 에너지를 넣는 경우 (A 변형, sin_time_square 6초)
    for motor in ("mx106", "erob80_100"):
        c = MOTORS[motor]
        for k in range(1, 7):
            model = f"m{k}"; p = json.load(open(PARAMS / motor / f"{model}.json"))
            _, st = simulate(model, p, c, "sin_time_square", duration=6.0)
            res["passivity"][f"{motor}|{model}"] = st
    # 정지 마찰 불감대: 전원을 끈 채 1.0 rad에서 놓았을 때 멈추는 각도
    for motor in ("mx106", "erob80_100"):
        c = MOTORS[motor]
        for k in range(1, 7):
            model = f"m{k}"; p = json.load(open(PARAMS / motor / f"{model}.json"))
            q, _ = simulate(model, p, c, "up_and_down", duration=20.0, q0=1.0, enable_override=False)
            res["dead_zone"][f"{motor}|{model}"] = float(q[-1])
    # 구동/역구동 기울기 (큰 부하 극한, 식 7·9에서 유도): 정지 시 예산으로 계산
    for motor in ("mx64", "mx106", "erob80_50", "erob80_100"):
        p3 = json.load(open(PARAMS / motor / "m3.json")); p5 = json.load(open(PARAMS / motor / "m5.json"))
        Kl = p3["load_friction_base"]; Kl_s = Kl  # M3은 정지 항 없음
        p4 = json.load(open(PARAMS / motor / "m4.json")); Kl4 = p4["load_friction_base"] + p4["load_friction_stribeck"]
        Km, Ke = p5["load_friction_motor"], p5["load_friction_external"]
        Kms, Kes = p5["load_friction_motor_stribeck"], p5["load_friction_external_stribeck"]
        def sl(a, b):  # a: 모터 쪽 계수, b: 외부 쪽 계수
            return {"drive": (1 - a) / (1 + b), "backdrive": (1 + a) / (1 - b) if b < 1 else None}
        res["slopes"][motor] = {"M3": sl(Kl, Kl), "M4_at_rest": sl(Kl4, Kl4), "M5_moving": sl(Km, Ke), "M5_at_rest": sl(Km + Kms, Ke + Kes)}
    # M6 이차항의 불연속: |tm| = |te| = T에서 두 갈래의 값
    for motor in ("mx64", "mx106", "erob80_50", "erob80_100"):
        p = json.load(open(PARAMS / motor / "m6.json"))
        Kmq, Keq = p["load_friction_motor_quad"], p["load_friction_external_quad"]
        res["q_jump"][motor] = {"Kmq": Kmq, "Keq": Keq, "jump_at_T=1Nm": abs(Kmq - Keq) * 1.0, "jump_at_T=10Nm": abs(Kmq - Keq) * 100.0}
    res["runtime_s"] = round(time.time() - t0, 1)
    json.dump(res, open(ROOT / "analysis/toy_models_results.json", "w"), indent=1)
    print("runtime", res["runtime_s"])

if __name__ == "__main__":
    main()
