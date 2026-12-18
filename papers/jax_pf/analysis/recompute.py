"""논문 표·그림에 적힌 수치의 재계산과 일관성 검사 (arXiv:2601.06079 v1). numpy만 쓰고 몇 초 걸린다.

실행: python3 analysis/recompute.py   → analysis/recompute_results.json

입력은 모두 논문에서 옮긴 값이다.
 - 표 1, 표 3, 본문 수치: 표와 본문에 적힌 값.
 - 그림 3, 4, 8: 그림 위에 숫자로 적힌 값(주석 화살표)만 "label"로 쓴다. 눈금에서 읽은 값은 계산에 쓰지 않는다.
   그림 3의 걸음 수는 캡션 값(그림 3a 500,000, 3b 500,000, 3c "1500,000")이고 논문에 걸음 수가 다른 곳에 없다.
공식 코드(repo/)와의 대조는 04_code_verification.md에 있고, 이 스크립트는 repo/를 읽지 않는다.
(repo/는 https://github.com/SuperkakaSCU/JAX-PF 의 커밋 408ace25b62c8f34cac50267da9024bbeffbdd80 이다.)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = {}

# ---- V1 DOF 개수 (그림 축 1e6, 1e5와 맞춰 본다) -------------------------------------------------
dof = {
    "3a_AC_2048sq_nodes_N2": 2048 ** 2,
    "3a_AC_2048sq_nodes_(N+1)2": 2049 ** 2,
    "3b_CH_512sq_x2_N2": 2 * 512 ** 2,
    "3c_coupled_1024sq_x3_N2": 3 * 1024 ** 2,
}
R["V1_dof"] = dof

# ---- V2 대표 속도비 (그림 3의 주석 값) ------------------------------------------------------------
fig3 = {  # 가장 큰 격자의 벽시계 시간 [s]: PRISMS-PF(24 MPI), JAX-PF(A100 한 장) / 캡션 걸음 수 / DOF
    "AC":      {"prisms": 8460.0, "jaxpf": 1665.0, "steps": 500_000,   "dof": 2048 ** 2},
    "CH":      {"prisms": 1330.0, "jaxpf": 205.0,  "steps": 500_000,   "dof": 2 * 512 ** 2},
    "coupled": {"prisms": 1200.0, "jaxpf": 282.0,  "steps": 1_500_000, "dof": 3 * 1024 ** 2},
}
V2 = {}
for k, v in fig3.items():
    V2[k] = {"speedup": v["prisms"] / v["jaxpf"]}
V2["abstract_claim_x"] = 5.0
V2["text_claim_AC_x"] = 5.1
V2["time_AC_jaxpf_min"] = 1665 / 60
V2["time_AC_prisms_h"] = 8460 / 3600
R["V2_speedup"] = V2

# ---- V3 한 걸음 비용과 DOF당 비용 (걸음 수는 캡션 가정) ------------------------------------------
V3 = {}
for k, v in fig3.items():
    row = {}
    for code in ("prisms", "jaxpf"):
        per_step = v[code] / v["steps"]
        row[f"{code}_ms_per_step"] = 1e3 * per_step
        row[f"{code}_ns_per_dof_step"] = 1e9 * per_step / v["dof"]
    V3[k] = row
R["V3_cost_per_step_assumed_caption_steps"] = V3

# 같은 코드의 DOF당 비용이 사례 사이에서 얼마나 다른가
V3b = {}
for code in ("prisms", "jaxpf"):
    ac = V3["AC"][f"{code}_ns_per_dof_step"]
    V3b[code] = {"CH_over_AC": V3["CH"][f"{code}_ns_per_dof_step"] / ac,
                 "coupled_over_AC": V3["coupled"][f"{code}_ns_per_dof_step"] / ac}
R["V3b_relative_cost_per_dof_step"] = V3b

# ---- V4 3c의 걸음 수가 다르다면 (민감도) ---------------------------------------------------------
V4 = {}
for steps in (150_000, 500_000, 1_500_000):
    row = {}
    for code in ("prisms", "jaxpf"):
        c = fig3["coupled"][code] / steps / fig3["coupled"]["dof"] * 1e9
        row[f"{code}_ns_per_dof_step"] = c
        row[f"{code}_vs_AC"] = c / V3["AC"][f"{code}_ns_per_dof_step"]
    V4[str(steps)] = row
R["V4_coupled_steps_sensitivity"] = V4

# ---- V5 그림 3과 그림 4의 명시적 시간 (같은 JAX-PF 명시적) ----------------------------------------
fig4_expl = {  # 그림 4 캡션의 명시적 걸음 수와 가장 큰 격자의 JAX-PF 명시적 시간
    "AC":      {"steps": 500_000,     "t": 1665.0},
    "CH":      {"steps": 50_000_000,  "t": 20500.0},
    "coupled": {"steps": 120_000_000, "t": 22600.0},
}
V5 = {}
for k in fig4_expl:
    V5[k] = {"step_ratio_fig4_over_fig3": fig4_expl[k]["steps"] / fig3[k]["steps"],
             "time_ratio_fig4_over_fig3": fig4_expl[k]["t"] / fig3[k]["jaxpf"],
             "ms_per_step_fig4": 1e3 * fig4_expl[k]["t"] / fig4_expl[k]["steps"]}
R["V5_fig3_vs_fig4_explicit"] = V5

# ---- V6 암시적 한 걸음 비용 (그림 4, 50 단계) ----------------------------------------------------
impl = {"AC": 1066.0, "CH": 138.0, "coupled": 452.0}
V6 = {}
for k, t in impl.items():
    per = t / 50
    expl_ms = V3[k]["jaxpf_ms_per_step"] if k != "coupled" else V3[k]["jaxpf_ms_per_step"]
    V6[k] = {"implicit_s_per_step": per,
             "explicit_steps_equivalent_to_one_implicit_step": per * 1e3 / expl_ms,
             "explicit_over_implicit_wall": fig4_expl[k]["t"] / t,
             "implicit_dof_per_s_per_step": fig3[k]["dof"] / per}
R["V6_implicit_cost"] = V6

# ---- V7 표 1: AD 대 FDM ----------------------------------------------------------------------------
table1 = {
    "Allen-Cahn":    {"ad": (102.502519, 72.341267), "fdm": (102.512117, 72.340078), "reported_permille": (0.0676, 0.0164)},
    "Cahn-Hilliard": {"ad": (2.735689, 1.549975),    "fdm": (2.735787, 1.549971),    "reported_permille": (0.0358, 0.00258)},
    "Eshelby":       {"ad": (12.447285, -6.223642),  "fdm": (12.447379, -6.223727),  "reported_permille": (0.00755, 0.0137)},
}
V7 = {}
for k, v in table1.items():
    rows = []
    for i in range(2):
        ad, fd = v["ad"][i], v["fdm"][i]
        rows.append({"rel_to_AD_permille": 1e3 * abs(ad - fd) / abs(ad),
                     "rel_to_FDM_permille": 1e3 * abs(ad - fd) / abs(fd),
                     "reported_permille": v["reported_permille"][i],
                     "ratio_recomputed_over_reported": 1e3 * abs(ad - fd) / abs(ad) / v["reported_permille"][i]})
    V7[k] = rows
R["V7_table1"] = V7
R["V7_all_below_0p1_permille_recomputed"] = all(r["rel_to_AD_permille"] < 0.1 for v in V7.values() for r in v)

# ---- V8 표 3, 그림 8b: 보정된 계수 ------------------------------------------------------------------
table3_order = ["E_alpha", "E_beta", "mu_alpha", "mu_beta", "Mc", "Meta1", "Meta2", "Meta3"]
table3 = [0.959534, 0.731421, 0.961225, 0.960839, 0.733411, 0.958086, 0.96427, 0.728702]
fig8b_order = ["E_alpha", "mu_alpha", "E_beta", "mu_beta", "Meta1", "Meta2", "Meta3", "Mc"]
fig8b_pct = [-4.0, -26.9, -3.9, -3.9, -4.2, -3.6, -27.1, -26.7]  # 그림 8b의 라벨
code_order = ["E", "nu", "E_beta", "nu_beta", "Mn1V", "Mn2V", "Mn3V", "McV"]  # 공식 코드의 alpha 순서
V8 = {"table3_pct_dev": {k: 100 * (a - 1) for k, a in zip(table3_order, table3)},
      "fig8b_label_pct": dict(zip(fig8b_order, fig8b_pct))}
V8["table3_rounded_pct_in_fig8b_order"] = {k: round(100 * (dict(zip(table3_order, table3))[k] - 1), 1) for k in fig8b_order}
V8["mismatch_parameters"] = [k for k in fig8b_order
                             if abs(V8["table3_rounded_pct_in_fig8b_order"][k] - V8["fig8b_label_pct"][k]) > 0.15]
devs = [100 * (a - 1) for a in table3]
V8["mean_abs_dev_pct"] = sum(abs(d) for d in devs) / 8
V8["rms_dev_pct"] = (sum(d * d for d in devs) / 8) ** 0.5
V8["n_params_more_than_20pct_off"] = sum(abs(d) > 20 for d in devs)
V8["distance_of_low_three_above_lower_bound_0p7_pct"] = [100 * (a - 0.7) for a in table3 if a < 0.8]
V8["initial_guess_from_code"] = 1.2
V8["initial_error_pct"] = 20.0
R["V8_table3_fig8b"] = V8

# ---- V9 그림 8a: 목적 함수 ---------------------------------------------------------------------------
V9 = {"first_call_label": 6.2e4, "call9_label": 3.4e3, "call18_label": 3.1e3, "peak_read_approx": 6e5}
V9["final_over_first"] = V9["call18_label"] / V9["first_call_label"]
V9["reduction_pct"] = 100 * (1 - V9["final_over_first"])
V9["call9_over_first"] = V9["call9_label"] / V9["first_call_label"]
V9["final_over_call9"] = V9["call18_label"] / V9["call9_label"]
V9["note"] = "x축은 'No. of Calls for Phase-field' (함수 호출 횟수). 본문은 같은 숫자를 '18 iterations'로 부른다. 목적값의 이론적 최솟값은 합성 목표에서 0."
R["V9_fig8a_objective"] = V9

# ---- V10 그림 8d, 8e: 석출물 농도 라벨 ---------------------------------------------------------------
ref = [0.1476, 0.1483, 0.1481, 0.1475]
cal = [0.1461, 0.1471, 0.1469, 0.1458]
diff = [c - r for r, c in zip(ref, cal)]
R["V10_fig8de_concentration"] = {"ref": ref, "cal": cal, "diff": diff,
                                  "rel_pct": [100 * d / r for d, r in zip(diff, ref)],
                                  "all_lower": all(d < 0 for d in diff)}

# ---- V11 대역폭 하한 (설명용) --------------------------------------------------------------------------
# A100 40GB의 공개 메모리 대역폭 약 1.555 TB/s (논문 값이 아니라 제조사 공개 사양, 이 폴더에서 확인하지 않음).
bw = 1.555e12
V11 = {}
for k, v in fig3.items():
    state_bytes = 8 * v["dof"]  # float64, 상태 한 벌
    t_bound = 2 * state_bytes / bw  # 읽기와 쓰기 한 번씩
    V11[k] = {"state_MB": state_bytes / 1e6, "traffic_bound_us": 1e6 * t_bound,
              "measured_us_per_step_jaxpf": 1e6 * v["jaxpf"] / v["steps"],
              "measured_over_bound": (v["jaxpf"] / v["steps"]) / t_bound}
R["V11_bandwidth_bound_illustration"] = V11

# ---- V12 CPU 쪽 자원 --------------------------------------------------------------------------------------
R["V12_cpu_side"] = {"mpi_ranks_main_text": 24, "cores_in_supp_note4": 32,
                     "prisms_core_seconds_AC_largest": 24 * 8460,
                     "jaxpf_gpu_seconds_AC_largest": 1665,
                     "note": "비용을 코어·초 대 GPU·초로 보면 논문 비교는 'CPU 24코어 대 GPU 1장'이다. 장비 가격과 전력은 논문에 없다."}

# ---- V13 작은 격자 영역에서 GPU 불리 (그림 3 판독, 근사) -----------------------------------------------
R["V13_small_mesh_note"] = {"read_from_fig3b_64sq": {"prisms_s": 30, "jaxpf_s": 65, "approx": True},
                            "text": "Sec. 3.2는 CH에서 64^2는 PRISMS-PF가 경쟁적이라고 쓴다. 그림 판독으로 JAX-PF가 약 2배 느림"}

# ---- 일관성 검사 (본문, 표, 그림, 부록) -----------------------------------------------------------------------
K = {
    "K1": "표 3은 -26.9% (0.731421)를 E_beta 행에 두고, 그림 8b와 본문(Sec. 3.5)은 mu_alpha가 크게 벗어났다고 쓴다. 공식 코드 alpha 순서는 [E, nu, E_beta, nu_beta, ...]로 그림 8b와 같다.",
    "K2": "Sec. 3.5 본문은 '그림 8e와 8f'를 가리키지만 그림 8은 (a)-(e)까지다.",
    "K3": "결론 2항은 '실험 형태를 재현했다'고 쓰지만 본문(Sec. 3.5)은 합성 이미지(표 3의 참값)를 목표로 썼다고 한다.",
    "K4": "부록 3은 모든 벤치마크의 영역을 '입방체(0-100)'라고 쓰지만 공식 코드의 벤치마크는 2D 사각형(QUAD4)이다. 그림 3의 격자(2048^2 등)도 2D 격자 표기이다.",
    "K5": "부록 3은 f_chem(eta) = 4 eta (eta-1)(eta-0.5)라고 쓰는데, 코드와 README에서 이 식은 f'(eta)(구동력)이다.",
    "K6": "초록과 결론 1항은 '약 419만 DOF 이상에서 약 5배'라고 쓰는데 그림 3의 4.19M DOF 지점은 Allen-Cahn뿐이다. CH는 52만 DOF에서 6.5배, 결합 사례는 3.1M DOF에서 4.3배이다.",
    "K7": "그림 3c 캡션의 걸음 수 '1500,000'은 일반 표기와 쉼표 위치가 다르다(150,000 또는 1,500,000). 걸음 수에 따라 결합 사례의 DOF당 비용이 Allen-Cahn의 0.08배에서 0.75배까지 달라진다(V4).",
    "K8": "부록 식 (III.1)은 m(1/2 + 1/2 tanh(l(r-a)))라 r>a에서 m, 안쪽에서 0이지만, 본문 설명은 'm은 포함물 안쪽의 불일치 변형률'이다.",
    "K9": "Sec. 3.3은 AD가 '기계 정밀도의 정확한 기울기'라고 쓰고 표 1은 AD-FDM 상대 차이 약 1e-5-1e-4를 보인다. FDM 쪽 절단 오차 O(h^2)가 이 크기라서 표 1만으로는 AD의 정밀도를 구분할 수 없다(toy_stability_adjoint.py B).",
    "K10": "표 1의 Allen-Cahn theta1 상대 차이는 0.0936‰로 재계산되고 표는 0.0676‰이다(V7). 본문의 '0.1‰ 미만'은 재계산 값에서도 성립한다.",
    "K11": "부록 6은 FDM을 전방차분(식 VI.4)으로 설명하지만 공식 코드의 FDM 비교는 간격 0.01의 중심차분이다(D 항목).",
    "K12": "Sec. 3.4의 '6-20개 위상장 변수가 GPU에서 약 270 s'는 격자, 걸음 수, 암시적 시간 간격이 없어 재계산할 수 없다.",
    "K13": "지원 정보 4는 PRISMS-PF 장비를 32코어 CPU로 적고 본문은 24 MPI 프로세스로 실행했다고 쓴다(다른 수의 코어를 쓰는 이유는 적혀 있지 않다).",
}
R["K_consistency"] = K

(HERE / "recompute_results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False))

def show(title, obj):
    print("==", title)
    print(json.dumps(obj, indent=1, ensure_ascii=False))

for key in ("V2_speedup", "V3_cost_per_step_assumed_caption_steps", "V3b_relative_cost_per_dof_step",
            "V4_coupled_steps_sensitivity", "V5_fig3_vs_fig4_explicit", "V6_implicit_cost", "V7_table1",
            "V8_table3_fig8b", "V9_fig8a_objective", "V10_fig8de_concentration", "V11_bandwidth_bound_illustration"):
    show(key, R[key])
