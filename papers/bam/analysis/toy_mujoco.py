"""MuJoCo에서 마찰 예산을 `dof_frictionloss`·`dof_damping`으로 넣는 논문 4.E절 방식과,
알고리즘 1을 직접 푼 기준 시뮬레이터(toy_models.py의 변형 A)를 같은 진자·같은 목표로 비교한다.

필요한 것: `repo/`(https://github.com/Rhoban/bam 의 커밋 a3d02daa3d97c0af5736bc9f47b3209537db7141) 의 params 파일(데이터로만 읽음)과
mujoco 파이썬 패키지. bam 패키지는 가져오지 않는다. 단일 프로세스, 수 초.
실행: python3 analysis/toy_mujoco.py      결과: analysis/toy_mujoco_results.json
"""
import json, pathlib, sys
import numpy as np
import mujoco
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import toy_models as tm

ROOT = tm.ROOT
XML = """<mujoco><option timestep="{dt}" gravity="0 0 -9.80665"/>
<worldbody><body name="arm" pos="0 0 0">
<inertial pos="0 0 {com}" mass="{mass}" diaginertia="{icom} {icom} {icom}"/>
<joint name="h" type="hinge" axis="0 1 0" armature="{arm}"/></body></worldbody>
<actuator><motor name="m" joint="h" gear="1"/></actuator></mujoco>"""

def run(model, p, c, traj, duration, lag):
    M, a, l = c["m"], c["arm"], c["l"]
    mass = M + a
    d = (M * l + a * l / 2) / mass
    J = M * l ** 2 + a / 3 * l ** 2
    xml = XML.format(dt=tm.DT, com=-d, mass=mass, icom=J - mass * d ** 2, arm=p["armature"])
    m = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(m)
    data.qpos[0] = tm.TRAJ[traj](0.0)[0]
    mujoco.mj_forward(m, data)
    qs = []
    for t in np.arange(0.0, duration, tm.DT):
        qt, en = tm.TRAJ[traj](t)
        q, dq = data.qpos[0], data.qvel[0]
        qs.append(q)
        tau_m = tm.motor_torque(c, p, qt, q, dq, 1.0 if en else 0.0)
        data.ctrl[0] = tau_m
        if lag:   # BAM의 MujocoController: 이전 스텝의 qfrc_actuator, qfrc_bias를 쓴다
            tm_used, te_used = data.qfrc_actuator[0], -data.qfrc_bias[0]
        else:     # 현재 상태의 값
            tm_used, te_used = tau_m, -(M + a / 2) * tm.G * l * np.sin(q)
        budget = tm.budget(model, p, tm_used, te_used, dq, "code")
        m.dof_damping[0] = p["friction_viscous"]
        m.dof_frictionloss[0] = budget - p["friction_viscous"] * abs(dq)
        mujoco.mj_step(m, data)
    return np.array(qs)

def main():
    res = {}
    for motor in ("mx106", "erob80_100"):
        c = tm.MOTORS[motor]
        for k in (1, 4, 6):
            model = f"m{k}"
            p = json.load(open(tm.PARAMS / motor / f"{model}.json"))
            for traj in tm.TRAJ:
                ref, _ = tm.simulate(model, p, c, traj, duration=3.0)
                row = {}
                for lag in (True, False):
                    q = run(model, p, c, traj, 3.0, lag)
                    row["lagged" if lag else "current_state"] = {"max_abs": float(np.max(np.abs(q - ref))), "mae": float(np.mean(np.abs(q - ref)))}
                res[f"{motor}|{model}|{traj}"] = row
    json.dump(res, open(ROOT / "analysis/toy_mujoco_results.json", "w"), indent=1)
    for k, v in res.items():
        print(k, {a: round(b["max_abs"], 4) for a, b in v.items()})

if __name__ == "__main__":
    main()
