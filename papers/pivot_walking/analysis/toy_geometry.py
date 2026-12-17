"""토이: 기울인 상자의 정적 안정성과 이상적인 모서리 회전의 전진량 (논문 §III, 식 3-4의 숫자와 비교).

실행: python3 analysis/toy_geometry.py   (numpy만 사용, 1초 미만)
결과: analysis/toy_geometry_results.json

모형(우리가 만든 것이고 논문의 모형이 아니다):
  - 균일 직육면체 가로 w = 0.475 m, 깊이 d = 0.35 m, 높이 h = 0.82 m (§III-A). 질량 중심은 기하 중심.
  - 기울임 축은 깊이 방향(x)이고 왼쪽 아래 모서리가 지면에 닿는다. 기울임 각 theta.
  - T1: 지면 지지 모서리에 대한 중력 복원 토크를 theta의 함수로 계산한다.
  - T2: 상자를 theta만큼 기울인 채 지지 모서리를 지나는 수직축으로 yaw를 delta만큼 돌릴 때
        반대편 아래 모서리가 앞으로 가는 거리를 3차원 회전행렬로 계산하고 닫힌 식 w cos(theta) sin(delta)와 비교한다.
        미끄러짐과 손 접촉은 없다(이상 모형).
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "toy_geometry_results.json"
W, D, H = 0.475, 0.35, 0.82
R = {}

# ---- T1 정적 안정성
tip = math.degrees(math.atan(W / H))
curve = {}
for th in (0, 5, 12, 15, 20, 25, 28, 30, 30.08, 32, 35):
    t = math.radians(th)
    # 지지 모서리에 대한 중력 토크 팔 = (w/2) cos(t) - (h/2) sin(t), 평평할 때 값(w/2)로 정규화
    curve[str(th)] = round((W / 2 * math.cos(t) - H / 2 * math.sin(t)) / (W / 2), 4)
R["T1_restoring_torque_normalized"] = curve
R["T1_tip_angle_deg"] = round(tip, 3)
R["T1_tip_angle_if_axis_along_width_deg"] = round(math.degrees(math.atan(D / H)), 3)
R["T1_note"] = ("기울임 각 12도에서 복원 토크는 최대의 약 62%, 25도에서 17%, 약 30.1도에서 0이다. "
                "논문의 기울임 보상 창(12-30도)과 외부결과만 보상 경로가 유지한 25-31도는 모두 이 한계 근처다. "
                "종료 기준 35도는 한계 너머다.")


# ---- T2 모서리 회전 전진량
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def advance(theta_deg, delta_deg):
    """왼쪽 아래 앞 모서리를 원점에 두고 기울임 후 yaw delta를 그 점 둘레로 돌린다. 오른쪽 아래 앞 모서리의 x 변화."""
    th, de = math.radians(theta_deg), math.radians(delta_deg)
    # 상자 좌표: x 앞, y 왼쪽, z 위. 왼쪽 아래 앞 모서리가 원점, 오른쪽 아래 앞 모서리는 (0, -W, 0)
    p = np.array([0.0, -W, 0.0])
    q = rot_x(th) @ p          # 왼쪽 모서리를 축으로 왼쪽으로 기울이면 오른쪽 모서리가 위로 들린다
    before = q.copy()
    after = rot_z(de) @ q
    # 앞 방향 변위(x). 수평 이격 W cos(theta)이므로 닫힌 식과 비교
    return float(after[0] - before[0]), float(abs(q[1]))


rows = []
for th in (12, 20, 28):
    for de in (9, 18, 32.6):
        dx, sep = advance(th, de)
        closed = W * math.cos(math.radians(th)) * math.sin(math.radians(de))
        rows.append({"theta_deg": th, "delta_deg": de, "horizontal_separation_m": round(sep, 4),
                     "advance_numeric_m": round(abs(dx), 4), "advance_closed_form_m": round(closed, 4)})
R["T2_ideal_advance"] = rows

# 논문의 간격과 비교: 부호가 L/2 = 0.10 m마다 바뀌고 한 번의 스윙이 0.10 m 전진 (표 I)
need = {}
for th in (12, 20, 28):
    sep = W * math.cos(math.radians(th))
    need[str(th)] = {
        "delta_for_0.10m_deg": round(math.degrees(math.asin(0.10 / sep)), 2),
        "delta_for_0.05m_deg": round(math.degrees(math.asin(0.05 / sep)), 2),
        "ideal_advance_with_A18_m": round(sep * math.sin(math.radians(18)), 4),
        "ratio_quarter_wavelength_0.05_over_ideal_A18": round(0.05 / (sep * math.sin(math.radians(18))), 3),
        "ideal_advance_with_p2p_32.6_m": round(sep * math.sin(math.radians(32.6)), 4),
        "ratio_0.10_over_ideal_p2p_32.6": round(0.10 / (sep * math.sin(math.radians(32.6))), 3),
    }
R["T2_needed_rotation_and_ratios"] = need
R["T2_note"] = ("지지 모서리를 고정한 이상 회전으로 yaw 진폭 18도를 모두 전진으로 바꾸면 사분의 일 파장(0.05 m)당 0.13-0.14 m가 나온다. "
                "논문의 기준 간격은 그 35-39% 수준이다(피크-피크 32.6도를 쓰면 한 스윙 0.10 m는 40-44%). 이 차이는 모서리 미끄러짐, 회전 중심이 모서리가 아닌 점, "
                "지지 전환 구간의 회전 등으로 설명될 수 있고 모형의 가정에 민감해서 논문과의 불일치로 읽으면 안 된다. "
                "'정지한 모서리에서의 순수 회전'이라는 서술(최저 모서리 지표 0.059)이 전진량을 얼마나 설명하는지 보는 크기 점검이다.")

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", OUT)
print(json.dumps(R["T1_restoring_torque_normalized"]))
print(json.dumps(R["T2_ideal_advance"][:3]))
print(json.dumps(R["T2_needed_rotation_and_ratios"], ensure_ascii=False))
