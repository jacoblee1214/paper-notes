"""toy 2: 원래 물체의 파지 궤적을 크기·모양이 다른 물체에 그대로 쓸 때 파지가 물리적으로 맞는 비율 (numpy, 수 초).

Pose6DAug는 새 물체 메시가 원래 물체의 6D 자세 궤적을 그대로 물려받게 합니다(§3.1). 그리퍼 궤적과 닫힘 폭은
원래 시연 그대로이므로, 새 물체의 폭이 원래 물체와 다르면 손가락이 물체를 파고들거나(관통) 닿지 않습니다(틈).
이 toy는 위에서 본 2차원 단면과 높이 하나로 그 비율을 셉니다.

모형 (가정):
- 평행 그리퍼가 x축으로 닫히고 y축(접근 축)으로 다가갑니다. 패드는 x = ±g/2에 있고 y 방향 길이 L_PAD = 22 mm.
  닫힘 폭 g는 원래 물체의 패드 구간 최대 폭(원래 물체 중심을 잡았다고 둠).
- 판정: 패드 구간에서 새 물체의 좌우 최대 폭이 g/2와 EPS 안에서 같아야 '맞음'(양쪽 모두). 높이는 파지 높이 + 10 mm 이상.
- 원래 물체: 반폭 a ~ U(25, 40) mm, 반깊이 b = a × q, 높이 h ~ U(80, 220) mm, 파지 높이 = h × U(0.3, 0.7).
  모양: 원(q = 1), 타원(q ~ U(1.1, 1.5)), 상자(직사각형, q ~ U(1.1, 2.0)).
- 새 물체: 같은 모양, 크기 비율 k에 축마다 로그 정규 흔들림(sd 0.08)을 곱함.
- 전략: S0 그대로 바꿈 / S1 높이만 맞춤(§3.2의 수직 축 배율) / S2 수평 폭을 닫힘 폭에 맞춤(부록 A.4의 'grasp-fitted' 배율로 읽은 것).
  S2는 렌더한 물체가 새 물체의 실제 크기와 달라지며, 그 차이(|배율 − 1|)도 셉니다.
- 섭동: 수직 축 회전 각(균일), 접근 축 이동(균일 ±T), 맞춘 배율에서 벗어나기(×0.8–1.2).
실행: python3 analysis/toy_grasp_swap.py → analysis/toy_grasp_swap_results.json
"""
import json
from pathlib import Path

import numpy as np

SEED = 0
N = 4000                     # 조건당 표본 수
L_PAD = 22.0                 # mm
EPS_LIST = [1.0, 2.0, 4.0]   # mm, 관통·틈 허용
EPS = 2.0
JIT = 0.08
K_LIST = [0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.6]
NV = 48                      # 다각형 꼭짓점 수(원·타원)
NY = 15                      # 패드 구간 y 표본
OUT = Path(__file__).with_name("toy_grasp_swap_results.json")
rng = np.random.default_rng(SEED)


def polygon(shape, a, b, theta):
    """(n, V, 2) 꼭짓점. 중심 원점, 수직 축 회전 theta(rad)."""
    if shape == "box":
        base = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)
        P = base[None] * np.stack([a, b], -1)[:, None, :]
    else:
        t = np.linspace(0, 2 * np.pi, NV, endpoint=False)
        P = np.stack([np.cos(t)[None] * a[:, None], np.sin(t)[None] * b[:, None]], -1)
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x = c * P[..., 0] - s * P[..., 1]
    y = s * P[..., 0] + c * P[..., 1]
    return np.stack([x, y], -1)


def x_extent(P, ty):
    """패드 구간 y ∈ [−L/2, L/2] (물체가 y로 ty만큼 밀렸을 때)에서 물체의 최대 x(오른쪽)와 최소 x(왼쪽)."""
    ys = np.linspace(-L_PAD / 2, L_PAD / 2, NY)[None, :] - ty[:, None]       # 물체 좌표계의 y
    p1 = P
    p2 = np.roll(P, -1, axis=1)
    y1, y2 = p1[..., 1][:, :, None], p2[..., 1][:, :, None]
    x1, x2 = p1[..., 0][:, :, None], p2[..., 0][:, :, None]
    Y = ys[:, None, :]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
    hit = (Y >= lo) & (Y <= hi) & (hi > lo)
    tt = np.where(hi > lo, (Y - y1) / np.where(y2 - y1 == 0, 1, y2 - y1), 0)
    xs = x1 + tt * (x2 - x1)
    right = np.where(hit, xs, -np.inf).max(axis=(1, 2))
    left = np.where(hit, xs, np.inf).min(axis=(1, 2))
    return right, left   # 물체가 패드 구간에 없으면 -inf/inf


def sample_source(shape, n):
    a = rng.uniform(25, 40, n)
    q = {"circle": np.ones(n), "ellipse": rng.uniform(1.1, 1.5, n), "box": rng.uniform(1.1, 2.0, n)}[shape]
    h = rng.uniform(80, 220, n)
    zg = h * rng.uniform(0.3, 0.7, n)
    return a, a * q, h, zg


def evaluate(shape, k, strategy, eps=EPS, rot_deg=0.0, trans_mm=0.0, scale_off=1.0):
    a, b, h, zg = sample_source(shape, N)
    zero = np.zeros(N)
    r0, l0 = x_extent(polygon(shape, a, b, zero), zero)
    g2 = (r0 - l0) / 2                                   # 닫힘 반폭
    at = a * k * np.exp(JIT * rng.standard_normal(N))
    bt = b * k * np.exp(JIT * rng.standard_normal(N))
    ht = h * k * np.exp(JIT * rng.standard_normal(N))
    fit = np.ones(N)
    if strategy == "S2":
        rt, lt = x_extent(polygon(shape, at, bt, zero), zero)
        fit = g2 / ((rt - lt) / 2)
        at, bt = at * fit * scale_off, bt * fit * scale_off
    if strategy in ("S1", "S2"):
        ht = np.maximum(ht, zg + 10.0)                   # 수직 축 배율로 높이를 맞춤
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg, N)) if rot_deg else zero
    ty = rng.uniform(-trans_mm, trans_mm, N) if trans_mm else zero
    r, l = x_extent(polygon(shape, at, bt, th), ty)
    ok_w = (np.abs(r - g2) <= eps) & (np.abs(-l - g2) <= eps)
    ok_h = ht >= zg + 10.0
    ok = ok_w & ok_h
    pen = np.maximum(r - g2, -l - g2)
    return {"plausible": round(100 * float(ok.mean()), 1), "width_ok": round(100 * float(ok_w.mean()), 1),
            "height_ok": round(100 * float(ok_h.mean()), 1),
            "penetration_share": round(100 * float((pen > eps).mean()), 1),
            "size_change_median_pct": round(100 * float(np.median(np.abs(fit * scale_off - 1))), 1)}


res = {"seed": SEED, "n_per_condition": N, "pad_mm": L_PAD, "eps_mm": EPS, "jitter_sd_log": JIT,
       "assumptions": [
           "2차원 단면과 높이 하나로 본 기하 판정이며 마찰·질량·변형은 넣지 않았습니다.",
           "닫힘 폭은 원래 물체 폭과 같다고 두었고(그리퍼가 물체에 닿은 채 닫힘), 허용 EPS 안의 관통·틈은 맞음으로 봅니다.",
           "S2(수평 폭 맞춤)는 부록 A.4의 'grasp-fitted value'를 이렇게 읽은 것이고, 본문 §3.2는 수직 축 배율만 적습니다.",
       ]}
shapes = ["circle", "ellipse", "box"]
res["by_k"] = {s: {st: {str(k): evaluate(s, k, st) for k in K_LIST} for st in ("S0", "S1", "S2")} for s in shapes}
res["eps_sensitivity_S0"] = {str(e): {s: {str(k): evaluate(s, k, "S0", eps=e)["plausible"] for k in (0.9, 1.0, 1.1, 1.2)}
                                      for s in shapes} for e in EPS_LIST}
res["rotation_S2_k1.2"] = {s: {str(d): evaluate(s, 1.2, "S2", rot_deg=d)["plausible"] for d in (0, 10, 30, 45, 90)}
                           for s in shapes}
res["translation_S2_k1.2"] = {s: {str(t): evaluate(s, 1.2, "S2", trans_mm=t)["plausible"] for t in (0, 5, 10, 20, 30)}
                              for s in shapes}
res["scale_off_S2_k1.2"] = {s: {str(f): evaluate(s, 1.2, "S2", scale_off=f)["plausible"] for f in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)}
                            for s in shapes}
# 같은 범주 목표 물체의 크기 비율 분포를 log-normal(sd 0.2)로 두었을 때 전략별 평균
kk = np.exp(0.2 * np.random.default_rng(1).standard_normal(12))
res["category_mix_lognormal_sd0.2"] = {
    "k_samples": [round(float(x), 3) for x in kk],
    "mean_plausible": {s: {st: round(float(np.mean([evaluate(s, float(x), st)["plausible"] for x in kk])), 1)
                           for st in ("S0", "S1", "S2")} for s in shapes},
    "S2_median_size_change": {s: round(float(np.median([evaluate(s, float(x), "S2")["size_change_median_pct"] for x in kk])), 1)
                              for s in shapes}}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for s in shapes:
    print(s, "S0", [res["by_k"][s]["S0"][str(k)]["plausible"] for k in K_LIST])
    print(s, "S1", [res["by_k"][s]["S1"][str(k)]["plausible"] for k in K_LIST])
    print(s, "S2", [res["by_k"][s]["S2"][str(k)]["plausible"] for k in K_LIST], [res["by_k"][s]["S2"][str(k)]["size_change_median_pct"] for k in K_LIST])
print("rot", res["rotation_S2_k1.2"]); print("trans", res["translation_S2_k1.2"]); print("scale", res["scale_off_S2_k1.2"])
print("eps", res["eps_sensitivity_S0"]); print("mix", res["category_mix_lognormal_sd0.2"])
