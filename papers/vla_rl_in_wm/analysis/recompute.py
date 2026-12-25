"""RAW-Dream (Reinforcing VLAs in Task-Agnostic World Models, arXiv:2605.12334 v2) 표·본문 수치 재계산과 검정.

- 표 2: 평균·차이 재계산, k/500 정수 가능성, 1-shot SFT·Online RL 대비 Fisher(스위트별)·CMH(네 스위트 층화)·Holm
- 표 3: DNV 있음/없음 차이(스위트 8칸) Fisher·Holm·CMH·부호 검정, 보상 모델 비교
- 표 6: 표 3과의 일치(Object는 20 step에서 학습을 멈춤), DNV 승패 수
- 표 4: 실로봇 k/30, Wilson 구간, Fisher·Holm·CMH
- 표 5: P·R에서 F1 재계산, 가정한 기저율에서 거짓 양성률과 "보상 기울기"(R - FPR)
- 표 1: "ID-FT가 WoVR보다 모든 스위트·지표에서 낫다" 칸 수, WM 충실도와 RL 이득의 순위 상관, 스위트 안 순서
- 부록 A.2: 표시된 rollout의 보상을 남은 평균으로 바꿀 때 표준편차 배율, A.5: 5표 중 4표 문턱의 판정 확률
- LIBERO 과제 이름 겹침: 대상 스위트 과제와 LIBERO-90 과제(사전학습 데이터 출처)의 물체·장면 이름 비교

시행 수 가정: LIBERO는 §4.1 "과제당 50 에피소드, 스위트당 10과제"로 스위트당 500회, 실로봇은 표 4의 30회.
학습 시드는 논문에 없어 한 번의 학습으로 보고, 평가 에피소드 사이의 잡음만 검정에 넣었다(학습 시드 분산은 빠짐).
LIBERO 과제 이름은 LIBERO 저장소(MIT) libero/libero/benchmark/libero_suite_task_map.py에서 옮겨 적었다.
실행: python3 analysis/recompute.py  → analysis/recompute_results.json (numpy, scipy, 1초 안팎)
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "recompute_results.json"
N_SIM = 500   # 스위트당 평가 에피소드 (50 x 10과제)
N_REAL = 30   # 과제당 실로봇 시행
SUITES = ["Spatial", "Object", "Goal", "Long"]

# ---------------- 표 값 (v2, v1과 같음) ----------------
T2 = {  # 표 2: 스위트별 성공률(%), 괄호의 차이, 평균
    "Zero-Shot from 90": ([3.4, 0.0, 4.2, 7.0], None, 3.7, 0),
    "1-shot SFT": ([54.6, 46.4, 52.2, 20.2], None, 43.4, 10),
    "Online RL (Short)": ([58.4, 60.2, 55.2, 17.6], [3.8, 13.8, 3.0, -2.6, 4.5], 47.9, 522),
    "Online RL (Long)": ([68.8, 78.8, 65.2, 22.4], [14.2, 32.4, 13.0, 2.2, 15.4], 58.8, 2570),
    "Zero-Shot WM": ([65.8, 47.2, 60.2, 35.8], [11.2, 0.8, 8.0, 15.6, 8.9], 52.3, 10),
    "Co-Train WM": ([73.2, 60.2, 58.4, 36.6], [18.6, 13.8, 6.2, 16.4, 13.7], 57.1, 10),
    "ID-FT WM": ([82.0, 79.8, 63.4, 38.6], [27.4, 33.4, 11.2, 18.4, 22.6], 66.0, 510),
    "WoVR WM": ([81.6, 71.6, 66.4, 24.0], [27.0, 25.2, 14.2, 3.8, 17.5], 60.9, 2510),
}
T3 = {  # 표 3: (WM, 구성) -> (스위트 4개, 차이 5개, 평균)
    ("Zero-Shot", "Qwen3-VL, w/ DNV"): ([65.8, 47.2, 60.2, 35.8], [11.2, 0.8, 8.0, 15.6, 8.9], 52.3),
    ("Zero-Shot", "Qwen3-VL, w/o DNV"): ([64.0, 46.0, 56.8, 30.8], [9.4, -0.4, 4.6, 10.6, 6.0], 49.4),
    ("Zero-Shot", "1-shot RM, w/o DNV"): ([50.6, 23.2, 37.2, 15.6], [-4.0, -23.2, -15.0, -4.6, -11.7], 31.7),
    ("Zero-Shot", "Robometer, w/o DNV"): ([68.4, 50.0, 61.8, 22.0], [13.8, 3.6, 9.6, 1.8, 7.2], 50.6),
    ("Co-Train", "Qwen3-VL, w/ DNV"): ([73.2, 60.2, 58.4, 36.6], [18.6, 13.8, 6.2, 16.4, 13.7], 57.1),
    ("Co-Train", "Qwen3-VL, w/o DNV"): ([72.4, 56.4, 58.2, 30.8], [17.8, 10.0, 6.0, 10.6, 11.1], 54.5),
    ("Co-Train", "1-shot RM, w/o DNV"): ([49.4, 45.8, 44.0, 20.8], [-5.2, -0.6, -8.2, 0.6, -3.4], 40.0),
    ("Co-Train", "Robometer, w/o DNV"): ([73.0, 64.8, 53.2, 21.8], [18.4, 18.4, 1.0, 1.6, 9.8], 53.2),
}
T6 = {  # 표 6: (WM, DNV) -> [Spatial@10, @20, Object@10, @20, Goal@10, @20, Long@10, @20], 괄호 차이
    ("Zero-Shot", "w/o"): ([55.6, 57.8, 53.2, 46.0, 54.4, 54.2, 21.2, 26.8], [1.0, 3.2, 6.8, -0.4, 2.2, 2.0, 1.0, 6.6]),
    ("Zero-Shot", "w/"): ([55.8, 61.4, 49.0, 47.2, 55.2, 58.6, 21.0, 26.8], [1.2, 6.8, 2.6, 0.8, 3.0, 6.4, 0.8, 6.6]),
    ("Co-Train", "w/o"): ([59.8, 67.2, 56.2, 56.4, 56.2, 57.0, 22.2, 26.4], [5.2, 12.6, 9.8, 10.0, 4.0, 4.8, 2.0, 6.2]),
    ("Co-Train", "w/"): ([62.0, 66.6, 58.0, 60.2, 58.4, 59.6, 25.6, 27.0], [7.4, 12.0, 11.6, 13.8, 6.2, 7.4, 5.4, 6.8]),
}
T4 = {"Stack block": (12, 15), "Place pot": (22, 27), "Put spoon": (11, 20), "Place cup": (15, 24)}  # (3-shot SFT, RL)
T4_PCT = {"3-shot SFT": [40.0, 73.3, 36.7, 50.0, 50.0], "RL": [50.0, 90.0, 66.7, 80.0, 71.7]}
T5 = {  # 표 5: 스위트 -> (Qwen P, R, F1, Robometer P, R, F1)
    "Spatial": (85.8, 80.0, 82.8, 73.5, 20.1, 31.5),
    "Object": (90.6, 91.8, 91.2, 94.3, 94.8, 94.6),
    "Goal": (61.1, 24.5, 35.0, 27.5, 8.9, 13.4),
    "Long": (62.0, 85.8, 72.0, 53.8, 73.9, 62.2),
}
T1 = {  # 표 1: 스위트 -> WM -> (PSNR, SSIM, LPIPS, FVD)
    "Spatial": {"Zero-Shot": (19.17, 80.24, 12.51, 92.29), "Co-Train": (21.34, 84.58, 8.26, 60.76),
                "ID-FT": (24.99, 89.58, 4.20, 23.52), "WoVR": (22.80, 86.95, 6.61, 45.39)},
    "Object": {"Zero-Shot": (19.36, 76.59, 13.85, 233.29), "Co-Train": (19.94, 82.23, 9.77, 114.06),
               "ID-FT": (25.91, 90.28, 3.53, 26.82), "WoVR": (22.73, 86.59, 6.15, 92.11)},
    "Goal": {"Zero-Shot": (19.50, 83.11, 11.19, 89.83), "Co-Train": (21.94, 87.21, 7.17, 50.33),
             "ID-FT": (25.33, 91.15, 3.79, 21.65), "WoVR": (22.92, 88.67, 6.40, 41.78)},
    "Long": {"Zero-Shot": (19.14, 82.87, 12.96, 56.43), "Co-Train": (19.60, 84.00, 11.15, 44.48),
             "ID-FT": (20.32, 84.85, 8.96, 38.84), "WoVR": (18.03, 82.04, 12.97, 80.52)},
}
WM_KEYS = {"Zero-Shot": "Zero-Shot WM", "Co-Train": "Co-Train WM", "ID-FT": "ID-FT WM", "WoVR": "WoVR WM"}

# LIBERO 과제 이름 (LIBERO 저장소, MIT). LIBERO-10이 논문의 Long.
LIBERO = {
    "Spatial": [
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate"],
    "Object": [
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket", "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "pick_up_the_salad_dressing_and_place_it_in_the_basket", "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
        "pick_up_the_ketchup_and_place_it_in_the_basket", "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
        "pick_up_the_butter_and_place_it_in_the_basket", "pick_up_the_milk_and_place_it_in_the_basket",
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket", "pick_up_the_orange_juice_and_place_it_in_the_basket"],
    "Goal": [
        "open_the_middle_drawer_of_the_cabinet", "put_the_bowl_on_the_stove", "put_the_wine_bottle_on_top_of_the_cabinet",
        "open_the_top_drawer_and_put_the_bowl_inside", "put_the_bowl_on_top_of_the_cabinet",
        "push_the_plate_to_the_front_of_the_stove", "put_the_cream_cheese_in_the_bowl", "turn_on_the_stove",
        "put_the_bowl_on_the_plate", "put_the_wine_bottle_on_the_rack"],
    "Long": [
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it"],
}
LIBERO90 = """KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet
KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it
KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet
KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it
KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it
KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it
KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet
KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet
KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it
KITCHEN_SCENE1_put_the_black_bowl_on_the_plate
KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet
KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet
KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate
KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate
KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate
KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet
KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle
KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl
KITCHEN_SCENE3_put_the_frying_pan_on_the_stove
KITCHEN_SCENE3_put_the_moka_pot_on_the_stove
KITCHEN_SCENE3_turn_on_the_stove
KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it
KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet
KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer
KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet
KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet
KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet
KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack
KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet
KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet
KITCHEN_SCENE5_put_the_black_bowl_on_the_plate
KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet
KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet
KITCHEN_SCENE6_close_the_microwave
KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug
KITCHEN_SCENE7_open_the_microwave
KITCHEN_SCENE7_put_the_white_bowl_on_the_plate
KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate
KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove
KITCHEN_SCENE8_turn_off_the_stove
KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf
KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet
KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf
KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet
KITCHEN_SCENE9_turn_on_the_stove
KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it
LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket
LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket
LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket
LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket
LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket
LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket
LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket
LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket
LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket
LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray
LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray
LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray
LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray
LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray
LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray
LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray
LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray
LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray
LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray
LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate
LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate
LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate
LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate
LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate
LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate
LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate
LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate
STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy
STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy
STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy
STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy
STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy
STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy
STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy
STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy
STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy
STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy
STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy
STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy
STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy
STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf
STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf
STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf
STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf""".split()
OBJECT_NOUNS = ["alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup", "tomato_sauce", "butter",
                "milk", "chocolate_pudding", "orange_juice"]
STOP = {"the", "it", "and", "of", "to", "a", "on", "in", "up", "them", "both", "inside"}


# ---------------- 검정 도구 ----------------
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def k_of(pct, n):
    """백분율이 n회 정수 비율로 나올 수 있는지. 반올림 0.05 안에서 가장 가까운 k."""
    k = round(pct / 100 * n)
    return k, abs(100 * k / n - pct) <= 0.05 + 1e-9


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def cmh(tables):
    """Mantel-Haenszel 층화 검정(연속성 보정 없음). tables: [(k_a, n_a, k_b, n_b), ...] -> (p, 공통 오즈비)"""
    num = var = 0.0
    r = s = 0.0
    for ka, na, kb, nb in tables:
        T = na + nb
        m1 = ka + kb
        e = na * m1 / T
        v = na * nb * m1 * (T - m1) / (T * T * (T - 1))
        num += ka - e
        var += v
        r += ka * (nb - kb) / T
        s += kb * (na - ka) / T
    chi = num * num / var if var > 0 else 0.0
    return float(stats.chi2.sf(chi, 1)), (float(r / s) if s > 0 else None)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return [float(x) for x in adj]


def r4(x):
    return None if x is None else float(f"{x:.4g}")


res = {"assumptions": {
    "n_per_suite": N_SIM, "n_real_per_task": N_REAL,
    "note": "학습 시드 수는 논문에 없어 한 번의 학습으로 보고 평가 에피소드 잡음만 검정함. 비쌍체 검정."}}

# ---------------- 표 2 ----------------
t2 = {"rows": {}, "integer_check": {}, "vs_sft": {}, "claims": {}}
sft = T2["1-shot SFT"][0]
for name, (vals, deltas, avg, data) in T2.items():
    mean = float(np.mean(vals))
    row = {"mean_recomputed": round(mean, 3), "mean_reported": avg, "mean_ok": abs(mean - avg) <= 0.05 + 1e-9}
    if deltas:
        d = [round(v - s, 1) for v, s in zip(vals, sft)] + [round(mean - np.mean(sft), 2)]
        row["delta_recomputed"] = d
        row["delta_ok"] = all(abs(a - b) <= 0.051 for a, b in zip(d, deltas))
    t2["rows"][name] = row
    t2["integer_check"][name] = [k_of(v, N_SIM)[1] for v in vals]
pairs = []
for name in ["Online RL (Short)", "Online RL (Long)", "Zero-Shot WM", "Co-Train WM", "ID-FT WM", "WoVR WM"]:
    vals = T2[name][0]
    per = {}
    tabs = []
    for s, v, b in zip(SUITES, vals, sft):
        k1, k0 = k_of(v, N_SIM)[0], k_of(b, N_SIM)[0]
        p = fisher(k1, N_SIM, k0, N_SIM)
        per[s] = {"k": f"{k1}/{N_SIM}", "sft": f"{k0}/{N_SIM}", "diff_pp": round(v - b, 1), "fisher_p": r4(p)}
        tabs.append((k1, N_SIM, k0, N_SIM))
        pairs.append((name, s, p))
    pc, orr = cmh(tabs)
    t2["vs_sft"][name] = {"per_suite": per, "cmh_p": r4(pc), "mh_odds_ratio": r4(orr)}
hp = holm([p for _, _, p in pairs])
for (name, s, _), h in zip(pairs, hp):
    t2["vs_sft"][name]["per_suite"][s]["holm_p_24"] = r4(h)
t2["vs_sft"]["holm_note"] = "6개 방법 x 4스위트 = 24개 비교에 Holm"


def compare(a, b):
    va, vb = T2[a][0], T2[b][0]
    per, tabs = {}, []
    for s, x, y in zip(SUITES, va, vb):
        ka, kb = k_of(x, N_SIM)[0], k_of(y, N_SIM)[0]
        per[s] = {"diff_pp": round(x - y, 1), "fisher_p": r4(fisher(ka, N_SIM, kb, N_SIM))}
        tabs.append((ka, N_SIM, kb, N_SIM))
    pc, orr = cmh(tabs)
    tot_a = sum(k_of(x, N_SIM)[0] for x in va)
    tot_b = sum(k_of(y, N_SIM)[0] for y in vb)
    return {"per_suite": per, "pooled": f"{tot_a}/2000 vs {tot_b}/2000", "avg_diff_pp": round(np.mean(va) - np.mean(vb), 2),
            "cmh_p": r4(pc), "mh_odds_ratio": r4(orr)}


t2["claims"] = {
    "zero_shot_wm_vs_online_short (52.3 vs 47.9)": compare("Zero-Shot WM", "Online RL (Short)"),
    "co_train_vs_online_long (57.1 vs 58.8)": compare("Co-Train WM", "Online RL (Long)"),
    "id_ft_vs_online_long (66.0 vs 58.8)": compare("ID-FT WM", "Online RL (Long)"),
    "id_ft_vs_wovr (66.0 vs 60.9)": compare("ID-FT WM", "WoVR WM"),
    "zero_shot_wm_vs_online_long": compare("Zero-Shot WM", "Online RL (Long)"),
    "data_ratio_online_short_over_zero_shot": round(522 / 10, 1),
    "data_ratio_online_long_over_id_ft": round(2570 / 510, 2),
    "online_rl_steps": {"short": "512 episodes, 1 GRPO step (A.4)", "long": "2560 episodes, 10 steps = 256/step (A.4)",
                        "wm_rl": "50 steps (Object 20), 한 step의 상상 rollout 수는 논문에 없음",
                        "if_wm_rl_used_256_per_step": {"Spatial/Goal/Long": 50 * 256, "Object": 20 * 256}},
}
# "every WM-based RL variant yields a clear improvement ... across all suites": 16칸 중 Holm 뒤 유의한 칸
cells = [(m, s) for m in ["Zero-Shot WM", "Co-Train WM", "ID-FT WM", "WoVR WM"] for s in SUITES]
t2["claims"]["wm_cells_holm_sig_vs_sft"] = sum(
    t2["vs_sft"][m]["per_suite"][s]["holm_p_24"] < 0.05 for m, s in cells)
t2["claims"]["wm_cells_raw_sig_vs_sft"] = sum(t2["vs_sft"][m]["per_suite"][s]["fisher_p"] < 0.05 for m, s in cells)
t2["claims"]["wm_cells_total"] = len(cells)
t2["claims"]["wm_cells_not_sig"] = [f"{m}/{s}" for m, s in cells if t2["vs_sft"][m]["per_suite"][s]["holm_p_24"] >= 0.05]
# 검출 한계: n=500 두 군에서 기저 p0일 때 양측 0.05·검정력 0.8 최소 차이 (정규 근사)
mde = {}
for p0 in [0.2, 0.5]:
    d = 0.0
    while True:
        d += 0.001
        p1 = p0 + d
        pb = (p0 + p1) / 2
        z = (1.959964 * np.sqrt(2 * pb * (1 - pb) / N_SIM) + 0.841621 * np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / N_SIM))
        if d >= z:
            break
    mde[str(p0)] = round(100 * d, 1)
t2["mde_pp_n500_power0.8"] = mde
res["table2"] = t2

# ---------------- 표 3 ----------------
t3 = {"consistency_with_table2": {}, "dnv_effect": {}, "reward_models": {}}
for wm in ["Zero-Shot", "Co-Train"]:
    t3["consistency_with_table2"][wm] = T3[(wm, "Qwen3-VL, w/ DNV")][0] == T2[WM_KEYS[wm]][0]
rows_ok = {}
for key, (vals, deltas, avg) in T3.items():
    mean = float(np.mean(vals))
    d = [round(v - s, 1) for v, s in zip(vals, sft)]
    rows_ok[" / ".join(key)] = {"mean": round(mean, 3), "mean_ok": abs(mean - avg) <= 0.05 + 1e-9,
                                "delta_ok": all(abs(a - b) <= 0.051 for a, b in zip(d, deltas[:4])),
                                "int_ok": all(k_of(v, N_SIM)[1] for v in vals)}
t3["rows"] = rows_ok
dnv_ps, dnv_tabs, dnv_diffs = [], [], []
for wm in ["Zero-Shot", "Co-Train"]:
    w, wo = T3[(wm, "Qwen3-VL, w/ DNV")][0], T3[(wm, "Qwen3-VL, w/o DNV")][0]
    per, tabs = {}, []
    for s, a, b in zip(SUITES, w, wo):
        ka, kb = k_of(a, N_SIM)[0], k_of(b, N_SIM)[0]
        p = fisher(ka, N_SIM, kb, N_SIM)
        per[s] = {"diff_pp": round(a - b, 1), "fisher_p": r4(p)}
        dnv_ps.append(p)
        dnv_diffs.append(round(a - b, 1))
        tabs.append((ka, N_SIM, kb, N_SIM))
    dnv_tabs += tabs
    pc, orr = cmh(tabs)
    t3["dnv_effect"][wm] = {"per_suite": per, "cmh_p": r4(pc), "mh_odds_ratio": r4(orr),
                            "avg_diff_pp": round(np.mean(w) - np.mean(wo), 2)}
hp = holm(dnv_ps)
t3["dnv_effect"]["holm_p_8"] = [r4(x) for x in hp]
t3["dnv_effect"]["all8_cmh_p"] = r4(cmh(dnv_tabs)[0])
t3["dnv_effect"]["diffs_pp"] = dnv_diffs
t3["dnv_effect"]["positive_cells"] = int(sum(d > 0 for d in dnv_diffs))
t3["dnv_effect"]["sign_test_p_two_sided"] = r4(stats.binomtest(int(sum(d > 0 for d in dnv_diffs)), 8, 0.5).pvalue)
for wm in ["Zero-Shot", "Co-Train"]:
    q = T3[(wm, "Qwen3-VL, w/o DNV")][0]
    for other in ["Robometer, w/o DNV", "1-shot RM, w/o DNV"]:
        o = T3[(wm, other)][0]
        tabs = [(k_of(a, N_SIM)[0], N_SIM, k_of(b, N_SIM)[0], N_SIM) for a, b in zip(q, o)]
        t3["reward_models"][f"{wm}: Qwen3-VL vs {other}"] = {
            "diffs_pp": [round(a - b, 1) for a, b in zip(q, o)],
            "fisher_p": [r4(fisher(*t)) for t in tabs], "cmh_p": r4(cmh(tabs)[0]),
            "avg_diff_pp": round(np.mean(q) - np.mean(o), 2)}
    # 1-shot RM이 SFT보다 낮다는 서술: "on every suite"
    o = T3[(wm, "1-shot RM, w/o DNV")][0]
    t3["reward_models"][f"{wm}: 1-shot RM below SFT suites"] = [s for s, a, b in zip(SUITES, o, sft) if a < b]
# Long에서 Robometer와 Qwen+DNV
res["table3"] = t3

# ---------------- 표 6 ----------------
t6 = {"delta_ok": {}, "int_ok": {}, "object_at20_equals_table3_final": {}, "wins": {}}
sft8 = [x for s in sft for x in (s, s)]
for key, (vals, deltas) in T6.items():
    t6["delta_ok"][" ".join(key)] = [abs(round(v - b, 1) - d) <= 0.051 for v, b, d in zip(vals, sft8, deltas)]
    t6["int_ok"][" ".join(key)] = all(k_of(v, N_SIM)[1] for v in vals)
for wm in ["Zero-Shot", "Co-Train"]:
    t6["object_at20_equals_table3_final"][wm] = {
        "w/": [T6[(wm, "w/")][0][3], T3[(wm, "Qwen3-VL, w/ DNV")][0][1]],
        "w/o": [T6[(wm, "w/o")][0][3], T3[(wm, "Qwen3-VL, w/o DNV")][0][1]]}
    w, wo = T6[(wm, "w/")][0], T6[(wm, "w/o")][0]
    lab = [f"{s}@{st}" for s in SUITES for st in (10, 20)]
    diffs = [round(a - b, 1) for a, b in zip(w, wo)]
    ps = [r4(fisher(k_of(a, N_SIM)[0], N_SIM, k_of(b, N_SIM)[0], N_SIM)) for a, b in zip(w, wo)]
    t6["wins"][wm] = {"cells": dict(zip(lab, diffs)), "fisher_p": dict(zip(lab, ps)),
                      "win": sum(d > 0 for d in diffs), "tie": sum(d == 0 for d in diffs),
                      "loss": sum(d < 0 for d in diffs), "min_p": min(ps)}
# 같은 학습에서 step 20 이후 최종(50 step) 값과 비교 (Object 제외)
t6["late_gain_step20_to_final"] = {}
for wm in ["Zero-Shot", "Co-Train"]:
    for dn, cfg in [("w/", "Qwen3-VL, w/ DNV"), ("w/o", "Qwen3-VL, w/o DNV")]:
        at20 = T6[(wm, dn)][0][1::2]
        fin = T3[(wm, cfg)][0]
        t6["late_gain_step20_to_final"][f"{wm} {dn}"] = {s: round(f - a, 1) for s, a, f in zip(SUITES, at20, fin)}
res["table6"] = t6

# ---------------- 표 4 (실로봇) ----------------
t4 = {"per_task": {}, "pct_ok": True}
ps = []
for i, (task, (a, b)) in enumerate(T4.items()):
    p = fisher(b, N_REAL, a, N_REAL)
    ps.append(p)
    ok = abs(round(100 * a / N_REAL, 1) - T4_PCT["3-shot SFT"][i]) <= 0.051 and abs(
        round(100 * b / N_REAL, 1) - T4_PCT["RL"][i]) <= 0.051
    t4["pct_ok"] &= ok
    t4["per_task"][task] = {"sft": f"{a}/30", "rl": f"{b}/30", "diff_pp": round(100 * (b - a) / N_REAL, 1),
                            "wilson_sft": wilson(a, N_REAL), "wilson_rl": wilson(b, N_REAL), "fisher_p": r4(p)}
for (task, _), h in zip(T4.items(), holm(ps)):
    t4["per_task"][task]["holm_p_4"] = r4(h)
tabs = [(b, N_REAL, a, N_REAL) for a, b in T4.values()]
pc, orr = cmh(tabs)
ka, kb = sum(a for a, _ in T4.values()), sum(b for _, b in T4.values())
t4["pooled"] = {"sft": f"{ka}/120", "rl": f"{kb}/120", "avg_sft": round(100 * ka / 120, 2), "avg_rl": round(100 * kb / 120, 2),
                "cmh_p": r4(pc), "mh_odds_ratio": r4(orr), "fisher_pooled_p": r4(fisher(kb, 120, ka, 120)),
                "wilson_sft": wilson(ka, 120), "wilson_rl": wilson(kb, 120)}
# 한 과제에서 +30점 미만 차이를 n=30으로 구분할 수 있는가: 기저 50%에서 Fisher p<0.05가 되는 최소 차이
need = None
for k in range(15, 31):
    if fisher(k, 30, 15, 30) < 0.05:
        need = k
        break
t4["min_success_for_p05_vs_15of30"] = f"{need}/30"
res["table4"] = t4

# ---------------- 표 5 ----------------
t5 = {"f1_check": {}, "implied": {}}
for s, (qp, qr, qf, rp, rr, rf) in T5.items():
    f_q = 2 * qp * qr / (qp + qr)
    f_r = 2 * rp * rr / (rp + rr)
    def f1_range(P, R):
        vals = [2 * a * b / (a + b) for a in (P - 0.05, P + 0.05) for b in (R - 0.05, R + 0.05)]
        return [round(min(vals), 2), round(max(vals), 2)]
    rq, rr_ = f1_range(qp, qr), f1_range(rp, rr)
    t5["f1_check"][s] = {"qwen_f1": round(f_q, 2), "qwen_ok": abs(f_q - qf) <= 0.05 + 1e-9,
                         "qwen_f1_range_from_rounded_PR": rq, "qwen_in_range": rq[0] - 0.05 <= qf <= rq[1] + 0.05,
                         "robometer_f1": round(f_r, 2), "robometer_ok": abs(f_r - rf) <= 0.05 + 1e-9,
                         "robometer_f1_range_from_rounded_PR": rr_, "robometer_in_range": rr_[0] - 0.05 <= rf <= rr_[1] + 0.05}
    imp = {}
    for base in [0.3, 0.5]:
        for nm, P, R in [("qwen", qp / 100, qr / 100), ("robometer", rp / 100, rr / 100)]:
            fpr = base * R * (1 - P) / (P * (1 - base))
            imp[f"{nm}|base={base}"] = {"FPR": round(fpr, 3), "TPR": R, "slope_R_minus_FPR": round(R - fpr, 3)}
    t5["implied"][s] = imp
t5["note"] = ("FPR = b R (1 - P) / (P (1 - b)), b는 오프라인 데이터의 성공 비율(논문에 없음, 0.3과 0.5 가정). "
              "보상 기대값 E[r] = FPR + (TPR - FPR) s 이므로 정책 성공률 s에 대한 기울기가 TPR - FPR.")
t5["robometer_lower_f1_suites"] = [s for s, v in T5.items() if v[5] < v[2]]
res["table5"] = t5

# ---------------- 표 1 ----------------
t1 = {}
better = []
for s in SUITES:
    a, b = T1[s]["ID-FT"], T1[s]["WoVR"]
    better += [a[0] > b[0], a[1] > b[1], a[2] < b[2], a[3] < b[3]]
t1["idft_beats_wovr_cells"] = f"{sum(better)}/{len(better)}"
z, w = T1["Long"]["Zero-Shot"], T1["Long"]["WoVR"]
t1["long_zero_shot_beats_wovr"] = {"PSNR": z[0] > w[0], "SSIM": z[1] > w[1], "LPIPS": z[2] < w[2], "FVD": z[3] < w[3],
                                   "LPIPS_gap": round(w[2] - z[2], 2)}
# 충실도와 RL 이득의 관계: 16칸 (스위트 x WM)
fvd, psnr, gain, lab = [], [], [], []
for s_i, s in enumerate(SUITES):
    for wm, key in WM_KEYS.items():
        fvd.append(T1[s][wm][3])
        psnr.append(T1[s][wm][0])
        gain.append(T2[key][0][s_i] - sft[s_i])
        lab.append(f"{s}/{wm}")
t1["cells"] = [{"cell": l, "FVD": f, "PSNR": p, "rl_gain_pp": round(g, 1)} for l, f, p, g in zip(lab, fvd, psnr, gain)]
t1["spearman_fvd_vs_gain_16"] = {"rho": r4(stats.spearmanr(fvd, gain)[0]), "p": r4(stats.spearmanr(fvd, gain)[1])}
t1["spearman_psnr_vs_gain_16"] = {"rho": r4(stats.spearmanr(psnr, gain)[0]), "p": r4(stats.spearmanr(psnr, gain)[1])}
within = {}
for s_i, s in enumerate(SUITES):
    order_fvd = sorted(WM_KEYS, key=lambda m: T1[s][m][3])
    order_rl = sorted(WM_KEYS, key=lambda m: -T2[WM_KEYS[m]][0][s_i])
    ours = ["Zero-Shot", "Co-Train", "ID-FT"]
    rl3 = [T2[WM_KEYS[m]][0][s_i] for m in ours]
    within[s] = {"fvd_best_to_worst": order_fvd, "rl_best_to_worst": order_rl,
                 "ours_rl_monotone_zero_co_id": bool(rl3[0] < rl3[1] < rl3[2]), "ours_rl": rl3,
                 "spearman_4wm": r4(stats.spearmanr([T1[s][m][3] for m in WM_KEYS],
                                                    [-T2[WM_KEYS[m]][0][s_i] for m in WM_KEYS])[0])}
t1["within_suite"] = within
# 표 1 Goal: Co-Train이 Zero-Shot보다 충실도는 좋고 RL은 낮음
g0, g1 = k_of(T2["Zero-Shot WM"][0][2], N_SIM)[0], k_of(T2["Co-Train WM"][0][2], N_SIM)[0]
t1["goal_zero_vs_cotrain_rl_fisher_p"] = r4(fisher(g0, N_SIM, g1, N_SIM))
res["table1"] = t1

# ---------------- 부록 A.2, A.5, C.3 ----------------
G = 8
a2 = {}
for k in range(0, 3):
    gr = G - k
    a2[f"flagged={k}"] = {"pop_std_ratio_full_over_reliable": round(np.sqrt(gr / G), 4),
                          "adv_scale_pop": round(np.sqrt(G / gr), 4),
                          "adv_scale_sample_std": round(np.sqrt((G - 1) / (gr - 1)), 4)}
res["appA2_std_scaling"] = {"G": G, "rows": a2,
                            "note": "표시된 보상을 남은 평균으로 바꾸고 8개 전체로 표준편차를 내면 이점이 묶음마다 다른 배율로 커짐(표시 수에 따라 1.00-1.18)."}
vote = {}
for q in [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]:
    vote[str(q)] = {f">={t}/5": round(float(stats.binom.sf(t - 1, 5, q)), 4) for t in (3, 4, 5)}
res["appA5_vote_threshold"] = {"per_vote_positive_prob_q": vote,
                               "note": "온도 0.7로 5번 뽑아 4표 이상이면 성공. 한 번 뽑을 때 성공이라 할 확률 q에서 최종 성공 판정 확률."}
# C.3: 1.3배 오버헤드 -> 두 번째 생성 비율
res["appC3_overhead"] = {"overhead_x": 1.3, "implied_fraction_regenerated": 0.3,
                         "note": "두 번째 생성이 성공 판정 rollout에만 일어나고 생성 비용이 같다면 1.3배는 rollout의 약 30%가 첫 판정에서 성공이라는 뜻(VLM 판정 시간 제외 가정)."}

# ---------------- LIBERO 과제 이름 겹침 ----------------
def toks(name):
    name = re.sub(r"^[A-Z_]+SCENE\d+_", "", name)
    return {t for t in name.lower().split("_") if t not in STOP}


lap = {"object_nouns_in_libero90": {}, "best_match": {}, "scenes_long_in_libero90": {}}
for o in OBJECT_NOUNS:
    hits = [t for t in LIBERO90 if o in t]
    lap["object_nouns_in_libero90"][o] = {"n_tasks": len(hits),
                                          "basket_tasks": sum("basket" in t for t in hits)}
lap["object_suite_objects_present"] = sum(v["n_tasks"] > 0 for v in lap["object_nouns_in_libero90"].values())
lap["object_suite_same_basket_template"] = sum(v["basket_tasks"] > 0 for v in lap["object_nouns_in_libero90"].values())
scenes90 = {re.match(r"^([A-Z_]+SCENE\d+)_", t).group(1) for t in LIBERO90}
for t in LIBERO["Long"]:
    sc = re.match(r"^([A-Z_]+SCENE\d+)_", t).group(1)
    lap["scenes_long_in_libero90"][sc] = sc in scenes90
lap["long_scenes_present"] = f"{sum(lap['scenes_long_in_libero90'].values())}/{len(lap['scenes_long_in_libero90'])}"
for s in SUITES:
    rows = []
    for t in LIBERO[s]:
        tt = toks(t)
        best = max(LIBERO90, key=lambda u: len(tt & toks(u)) / len(tt | toks(u)))
        j = len(tt & toks(best)) / len(tt | toks(best))
        rows.append({"task": t, "best_libero90": best, "jaccard": round(j, 3)})
    lap["best_match"][s] = {"rows": rows, "median_jaccard": round(float(np.median([r["jaccard"] for r in rows])), 3)}
lap["note"] = ("이름 기준 비교다. 장면 배치·물체 모델(asset)·카메라가 같은지는 이름으로 알 수 없다. "
               "Object 스위트는 LIBERO-90과 다른 장면에서 물체를 바구니에 넣는다.")
res["libero_overlap"] = lap

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------- 요약 출력 ----------------
print("표2 평균·차이 맞음:", all(v["mean_ok"] and v.get("delta_ok", True) for v in t2["rows"].values()),
      "| 정수 가능:", all(all(x) for x in t2["integer_check"].values()))
for m in ["Zero-Shot WM", "Co-Train WM", "ID-FT WM", "WoVR WM", "Online RL (Short)", "Online RL (Long)"]:
    print(f"  {m} vs SFT: CMH p={t2['vs_sft'][m]['cmh_p']}",
          {s: (v['diff_pp'], v['fisher_p'], v['holm_p_24']) for s, v in t2['vs_sft'][m]['per_suite'].items()})
for k, v in t2["claims"].items():
    if isinstance(v, dict) and "cmh_p" in v:
        print(" ", k, v["pooled"], "CMH p", v["cmh_p"], {s: (x["diff_pp"], x["fisher_p"]) for s, x in v["per_suite"].items()})
print("  WM 16칸 중 Holm 뒤 유의:", t2["claims"]["wm_cells_holm_sig_vs_sft"], "비유의:", t2["claims"]["wm_cells_not_sig"])
print("  검출 한계(pp):", mde)
print("표3 행 검사:", all(v["mean_ok"] and v["delta_ok"] and v["int_ok"] for v in rows_ok.values()), t3["consistency_with_table2"])
print("  DNV:", t3["dnv_effect"]["diffs_pp"], "Holm", t3["dnv_effect"]["holm_p_8"], "CMH zs/ct/all",
      t3["dnv_effect"]["Zero-Shot"]["cmh_p"], t3["dnv_effect"]["Co-Train"]["cmh_p"], t3["dnv_effect"]["all8_cmh_p"],
      "sign p", t3["dnv_effect"]["sign_test_p_two_sided"])
for k, v in t3["reward_models"].items():
    print(" ", k, v)
print("표6 차이 맞음:", {k: all(v) for k, v in t6["delta_ok"].items()}, "| Object@20=표3:", t6["object_at20_equals_table3_final"])
print("  승/무/패:", {k: (v["win"], v["tie"], v["loss"], v["min_p"]) for k, v in t6["wins"].items()})
print("  step20->최종:", t6["late_gain_step20_to_final"])
print("표4:", t4["pct_ok"], {k: (v["diff_pp"], v["fisher_p"], v["holm_p_4"]) for k, v in t4["per_task"].items()}, t4["pooled"],
      t4["min_success_for_p05_vs_15of30"])
print("표5 F1:", {k: (v["qwen_ok"], v["robometer_ok"], v["robometer_f1"]) for k, v in t5["f1_check"].items()})
print("  기울기:", {s: {k: v["slope_R_minus_FPR"] for k, v in d.items()} for s, d in t5["implied"].items()})
print("표1:", t1["idft_beats_wovr_cells"], t1["long_zero_shot_beats_wovr"], t1["spearman_fvd_vs_gain_16"],
      t1["spearman_psnr_vs_gain_16"])
print("  스위트 안:", {s: (v["ours_rl_monotone_zero_co_id"], v["spearman_4wm"]) for s, v in within.items()},
      "Goal zero vs co p", t1["goal_zero_vs_cotrain_rl_fisher_p"])
print("A.2:", a2)
print("A.5:", vote)
print("LIBERO 겹침: Object 물체", lap["object_suite_objects_present"], "/10, 바구니 같은 틀", lap["object_suite_same_basket_template"],
      "/10, Long 장면", lap["long_scenes_present"])
for s in SUITES:
    print(" ", s, lap["best_match"][s]["median_jaccard"], [(r["jaccard"], r["best_libero90"][:60]) for r in lap["best_match"][s]["rows"]][:10])
