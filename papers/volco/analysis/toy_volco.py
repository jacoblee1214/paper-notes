"""VolCo 핵심 주장과 평가 지표를 작게 시험하는 CPU toy (numpy, scikit-learn KMeans만 씀). 단위는 mm.

실행: python3 analysis/toy_volco.py  → analysis/toy_volco_results.json (한 프로세스, 약 10–30초)

T1 (2차원 손가락–물체, 정답 접촉에서 복원)
   원판 물체(반지름 15–40 mm)에 원형 손가락(반지름 8 mm)이 깊이 δ(-1~3 mm, 음수는 틈)로 닿는다.
   같은 점 수로 (a) 물체 표면 위 점만 쓰는 접촉 지도, (b) 표면 점을 중심으로 한 k x k 부피 격자(VolCo, 반 변 s = 10 mm)를
   만들고, 각 점에 접촉값 c = min(d0^2/d^2, 1)과 가장 가까운 손가락 점의 표면 좌표(CSE, 2차원 단위 원 좌표)를 담는다.
   논문 식 (3)처럼 꼭짓점 위치를 가중 평균으로 복원하고, 손가락 중심을 최소제곱으로 맞춘 뒤 깊이 오차를 잰다.
T2 (얇은 판, 최근접 관통 손실과 중앙선)
   두께 T 판 위의 손가락(참 깊이 1 mm)을 판 안쪽으로 Δ만큼 밀어 초기화하고, (a) 접촉 꼭짓점 끌림 + 최근접 면 관통 손실
   (ContactOpt 계열의 규칙)로 경사 하강하고, (b) VolCo 복원 꼭짓점에 맞추는 2차 손실은 닫힌 해로 푼다.
   (a)에서 손가락 아래 끝이 판 아랫면을 지나면 뚫림(pierced)으로 센다.
T3 (교차 부피 IV 지표의 1 mm 띠)
   공식 코드 eval_fns.intersect_vox의 절차(두 메쉬 경계 상자의 겹침, 1 mm 격자 중심, 물체 SDF > -pitch, 손 안)를
   해석적 SDF로 옮겨, 병 모양 원기둥(반지름 30 mm)에 나란히 닿은 손가락 원기둥(반지름 8 mm, 길이 60 mm)의 IV를
   참 교차 부피(렌즈 넓이 x 길이)와 비교한다.
T4 (무게중심 좌표를 [v1 v2 v3]^-1 y로 구할 때의 오차, float32)
   공식 코드는 원점 기준 선형계로 무게중심 좌표를 구한다. (a) 부피 VAE 자료: 원점 = 격자 중심, 정칙화 없음.
   (b) 확산 학습: 원점 = 물체 무게중심, A + 1e-6 I. 삼각형 평면과 원점의 거리 h에 따라 정확한 값과의 차이를 잰다.
T5 (다양성 지표의 성질)
   공식 코드 calc_diversity와 같은 방식(차원별 표준편차로 나눈 뒤 KMeans 20개, 엔트로피와 평균 중심 거리)으로
   크기만 바꾼 분포, 물체 6개에 물체당 한 자세만 내는 경우를 비교한다.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261221
R_F = 8.0          # 손가락 반지름 mm
M_F = 64           # 손가락 꼭짓점 수
S_HALF = 10.0      # 부피 반 변 mm (논문 s = 1 cm)
CUT = 10.0         # 두 표현 모두 손가락에서 10 mm보다 먼 점의 접촉은 0
TAU = 0.3          # 복원 꼭짓점으로 쓸 최소 가중 합

PHI = np.linspace(0, 2 * np.pi, M_F, endpoint=False)
U = np.stack([np.cos(PHI), np.sin(PHI)], 1)      # 손가락 꼭짓점 방향, 동시에 CSE
SEG_A, SEG_B = np.arange(M_F), (np.arange(M_F) + 1) % M_F
SEG_CSE = 0.5 * (U[SEG_A] + U[SEG_B])


def finger_contact(X, center, d0):
    """질의점 X (P,2)에 대해 접촉값 c와 CSE e를 만든다(손가락 다각형의 최근접 점, 막대 위 선형 보간)."""
    V = center + R_F * U
    A, B = V[SEG_A], V[SEG_B]
    AB = B - A
    t = np.clip(((X[:, None, :] - A[None]) * AB[None]).sum(-1) / (AB * AB).sum(-1)[None], 0, 1)
    Y = A[None] + t[..., None] * AB[None]
    dist = np.linalg.norm(X[:, None, :] - Y, axis=-1)
    j = dist.argmin(1)
    d = dist[np.arange(len(X)), j]
    tt = t[np.arange(len(X)), j]
    e = (1 - tt)[:, None] * U[SEG_A[j]] + tt[:, None] * U[SEG_B[j]]
    c = np.minimum(d0 ** 2 / np.maximum(d, 1e-9) ** 2, 1.0)
    c[d > CUT] = 0.0
    return c, e


def recover(X, c, e):
    """논문 식 (3): CSE가 가장 가까운 막대를 찾고, 두 꼭짓점 가중치를 최소제곱으로 구해 꼭짓점 위치를 가중 평균한다."""
    j = np.linalg.norm(e[:, None, :] - SEG_CSE[None], axis=-1).argmin(1)
    Ea, Eb = U[SEG_A[j]], U[SEG_B[j]]
    M = np.stack([Ea, Eb], -1)                                 # (P,2,2)
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    w0 = (M[:, 1, 1] * e[:, 0] - M[:, 0, 1] * e[:, 1]) / det
    w1 = (-M[:, 1, 0] * e[:, 0] + M[:, 0, 0] * e[:, 1]) / det
    W2 = np.clip(np.stack([w0, w1], 1), 0, 1)
    W2 = W2 / (W2.sum(1, keepdims=True) + 1e-8)
    Wfull = np.zeros((len(X), M_F))
    np.add.at(Wfull, (np.arange(len(X)), SEG_A[j]), W2[:, 0])
    np.add.at(Wfull, (np.arange(len(X)), SEG_B[j]), W2[:, 1])
    Wc = Wfull * c[:, None]
    a = Wc.sum(0)
    vh = (Wc.T @ X) / (a[:, None] + 1e-8)
    return vh, a


def fit_center(vh, a):
    ok = a > TAU
    if ok.sum() == 0:
        return None, ok
    wts = a[ok]
    cen = ((vh[ok] - R_F * U[ok]) * wts[:, None]).sum(0) / wts.sum()
    return cen, ok


def grid2d(k):
    g = (2 * np.arange(1, k + 1) - k - 1) / (k - 1)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], 1) * S_HALF


def volumes_points(centers, finger_center, k):
    """손가락 꼭짓점이 하나라도 들어간 부피(체비셰프 거리 < s)만 점을 만든다. 나머지 부피는 0(논문 3.3절)."""
    V = finger_center + R_F * U
    keep = [p for p in centers if np.max(np.abs(V - p), axis=1).min() < S_HALF]
    if not keep:
        return np.zeros((0, 2))
    G = grid2d(k)
    return np.concatenate([p + G for p in keep], 0)


def t1_reconstruction(rng, n_trials=150, ks=(2, 3, 4, 6, 8, 12), n_vol=16):
    res = {}
    for k in ks:
        d0 = S_HALF / (k - 1)
        rows = {"volume": [], "surface": []}
        for _ in range(n_trials):
            R = rng.uniform(15, 40)
            delta = rng.uniform(-1, 3)
            th = rng.uniform(0, 2 * np.pi)
            fc = (R + R_F - delta) * np.array([np.cos(th), np.sin(th)])
            ang = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi, n_vol, endpoint=False)
            centers = R * np.stack([np.cos(ang), np.sin(ang)], 1)
            P = n_vol * k * k
            sa = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi, P, endpoint=False)
            reps = {"volume": volumes_points(centers, fc, k), "surface": R * np.stack([np.cos(sa), np.sin(sa)], 1)}
            Vtrue = fc + R_F * U
            for name, X in reps.items():
                if len(X) == 0:
                    rows[name].append((np.nan, np.nan, np.nan, 0, np.nan))
                    continue
                c, e = finger_contact(X, fc, d0)
                vh, a = recover(X, c, e)
                cen, ok = fit_center(vh, a)
                if cen is None:
                    rows[name].append((np.nan, np.nan, np.nan, 0, np.nan))
                    continue
                epe = np.linalg.norm(vh[ok] - Vtrue[ok], axis=1).mean()
                depth_hat = R + R_F - np.linalg.norm(cen)
                rows[name].append((epe, np.linalg.norm(cen - fc), depth_hat - delta, int(ok.sum()), delta))
        out = {}
        for name, lst in rows.items():
            arr = np.array(lst, dtype=float)
            good = ~np.isnan(arr[:, 0])
            dd, de = arr[good, 4], arr[good, 2]
            slope = float(np.polyfit(dd, dd + de, 1)[0]) if good.sum() > 3 else None
            out[name] = {"epe_mm_median": float(np.median(arr[good, 0])), "center_err_mm_median": float(np.median(arr[good, 1])),
                         "depth_err_mm_mean": float(de.mean()), "depth_err_mm_abs_median": float(np.median(np.abs(de))),
                         "depth_slope_est_vs_true": slope, "n_vertices_recovered_median": float(np.median(arr[good, 3])),
                         "n_valid_trials": int(good.sum()),
                         "depth_err_by_true_depth": {f"{lo}..{hi}": float(de[(dd >= lo) & (dd < hi)].mean())
                                                     for lo, hi in ((-1, 0), (0, 1), (1, 2), (2, 3)) if ((dd >= lo) & (dd < hi)).any()}}
        res[f"k={k}"] = {"d0_mm": d0, "points_total": n_vol * k * k, **out}
    return res


# ---------------------------------------------------------------- T2 얇은 판
def plate_terms(yc, T, contact_mask):
    y = yc + R_F * U[:, 1]
    top, bot = T / 2, -T / 2
    near_face = np.where(np.abs(y - top) <= np.abs(y - bot), top, bot)
    inside = np.abs(y) < T / 2
    g = 0.0
    # 접촉 꼭짓점: 가장 가까운 면까지 거리의 제곱 (안팎 모두)
    g += (2 * (y - near_face))[contact_mask].sum()
    # 관통 꼭짓점: 가장 가까운 면으로 밀어내는 제곱 손실
    g += (2 * (y - near_face))[inside].sum()
    loss = ((y - near_face) ** 2)[contact_mask].sum() + ((y - near_face) ** 2)[inside].sum()
    return loss, g


def t2_plate(rng, Ts=(3.0, 6.0, 10.0), deltas=np.linspace(0, 16, 33), k=8):
    out = {}
    delta_true = 1.0
    for T in Ts:
        yc_true = T / 2 + R_F - delta_true
        V = np.array([0, yc_true]) + R_F * U
        dist_top = np.abs(V[:, 1] - T / 2)
        contact_mask = dist_top < 3.0
        # VolCo 표현: 위·아래 면 위 x = -30..30 mm에 10 mm 간격 부피, 정답 손가락 자세에서 접촉을 만들고 복원
        xs = np.arange(-30, 31, 10.0)
        centers = np.concatenate([np.stack([xs, np.full_like(xs, T / 2)], 1), np.stack([xs, np.full_like(xs, -T / 2)], 1)])
        X = volumes_points(centers, np.array([0, yc_true]), k)
        c, e = finger_contact(X, np.array([0, yc_true]), S_HALF / (k - 1))
        vh, a = recover(X, c, e)
        ok = a > TAU
        yc_volco = float(((vh[ok, 1] - R_F * U[ok, 1]) * a[ok]).sum() / a[ok].sum())   # 2차 손실의 닫힌 해(초기값과 무관)
        rows = []
        for dl in deltas:
            yc = yc_true - dl
            for _ in range(3000):
                _, g = plate_terms(yc, T, contact_mask)
                yc -= 0.002 * g
            depth_hat = T / 2 + R_F - yc
            rows.append({"init_push_mm": float(dl), "final_center_y": float(yc), "depth_err_mm": float(depth_hat - delta_true),
                         "pierced": bool(yc - R_F < -T / 2)})
        out[f"T={T:g}mm"] = {"nn_rule": rows, "nn_pierced_count": int(sum(r["pierced"] for r in rows)), "n_inits": len(rows),
                             "nn_first_pierced_push_mm": next((r["init_push_mm"] for r in rows if r["pierced"]), None),
                             "nn_ok_count_err_lt_0.5mm": int(sum(abs(r["depth_err_mm"]) < 0.5 for r in rows)),
                             "volco_depth_err_mm": T / 2 + R_F - yc_volco - delta_true, "n_contact_vertices": int(contact_mask.sum())}
    return out


# ---------------------------------------------------------------- T3 IV 지표
def lens_area(R, r, D):
    if D >= R + r:
        return 0.0
    if D <= abs(R - r):
        return math.pi * min(R, r) ** 2
    a1 = r * r * math.acos((D * D + r * r - R * R) / (2 * D * r))
    a2 = R * R * math.acos((D * D + R * R - r * r) / (2 * D * R))
    a3 = 0.5 * math.sqrt((-D + r + R) * (D + r - R) * (D - r + R) * (D + r + R))
    return a1 + a2 - a3


def iv_code_style(R_obj, Lz_obj, fc_xy, L_f, pitch=1.0, shell=True):
    """eval_fns.intersect_vox / _obj_voxel_points의 절차를 해석적 SDF로 옮김 (mm, 결과 mm^3)."""
    obj_lo, obj_hi = np.array([-R_obj, -R_obj, -Lz_obj / 2]), np.array([R_obj, R_obj, Lz_obj / 2])
    h_lo = np.array([fc_xy[0] - R_F, fc_xy[1] - R_F, -L_f / 2])
    h_hi = np.array([fc_xy[0] + R_F, fc_xy[1] + R_F, L_f / 2])
    lo, hi = np.maximum(obj_lo, h_lo), np.minimum(obj_hi, h_hi)
    if np.any(hi <= lo):
        return 0.0
    axes = [np.arange(lo[d] + pitch / 2, hi[d], pitch) for d in range(3)]
    if any(a.size == 0 for a in axes):
        return 0.0
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    rho = np.sqrt(gx ** 2 + gy ** 2)
    sdf_obj = np.minimum(R_obj - rho, Lz_obj / 2 - np.abs(gz))      # 안쪽 양수 (pysdf와 같은 부호)
    inside_obj = sdf_obj > (-pitch if shell else 0.0)
    rf = np.sqrt((gx - fc_xy[0]) ** 2 + (gy - fc_xy[1]) ** 2)
    inside_hand = (rf < R_F) & (np.abs(gz) < L_f / 2)
    return float((inside_obj & inside_hand).sum() * pitch ** 3)


def t3_iv(R_obj=30.0, Lz_obj=100.0, L_f=60.0, deltas=(-1.0, -0.5, 0.0, 0.5, 1.0, 2.0), alphas=(0.0, 22.5, 45.0)):
    out = {}
    for al in alphas:
        rows = []
        for dl in deltas:
            D = R_obj + R_F - dl
            fc = D * np.array([math.cos(math.radians(al)), math.sin(math.radians(al))])
            true = lens_area(R_obj, R_F, D) * L_f
            rows.append({"delta_mm": dl, "iv_true_mm3": round(true, 2),
                         "iv_code_mm3": iv_code_style(R_obj, Lz_obj, fc, L_f),
                         "iv_no_shell_mm3": iv_code_style(R_obj, Lz_obj, fc, L_f, shell=False)})
        out[f"alpha={al:g}deg"] = rows
    # 손 전체 규모 예: 손가락 다섯 개(각 60 mm)가 모두 0 mm로 닿을 때 띠만의 부피 상한
    seg = R_F ** 2 * math.acos((R_F - 1) / R_F) - (R_F - 1) * math.sqrt(2 * R_F * 1 - 1)
    out["flat_band_upper_bound"] = {"segment_area_mm2_h1": round(seg, 3), "per_finger_60mm_cm3": round(seg * 60 / 1000, 3),
                                    "five_fingers_cm3": round(5 * seg * 60 / 1000, 3)}
    return out


# ---------------------------------------------------------------- T4 무게중심 좌표 조건수
def _bary_errors(rng, n, h_mm, inplane_mm, reg):
    errs = []
    for _ in range(n):
        nrm = rng.normal(size=3)
        nrm /= np.linalg.norm(nrm)
        t1 = np.cross(nrm, rng.normal(size=3))
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nrm, t1)
        q = inplane_mm * 1e-3
        base = h_mm * 1e-3 * nrm + rng.uniform(-q, q) * t1 + rng.uniform(-q, q) * t2   # 평면 위 한 점 (m)
        tri = np.stack([base + 4e-3 * (rng.uniform(-0.5, 0.5) * t1 + rng.uniform(-0.5, 0.5) * t2) for _ in range(3)])
        bc = rng.dirichlet([2, 2, 2])
        A = tri.T.astype(np.float32)
        if reg:
            A = A + np.float32(1e-6) * np.eye(3, dtype=np.float32)
        try:
            w = np.linalg.solve(A, (bc @ tri).astype(np.float32)).astype(np.float64)
        except np.linalg.LinAlgError:
            w = np.zeros(3)
        w = np.clip(np.nan_to_num(w), 0, 1)
        w = w / (w.sum() + 1e-8)
        errs.append(np.abs(w - bc).max())
    return {"median": float(np.median(errs)), "p95": float(np.percentile(errs, 95)), "frac_gt_0.05": float(np.mean(np.array(errs) > 0.05))}


def t4_barycentric(rng, n=3000):
    """(a) 부피 VAE 자료 경로: 원점 = 격자 중심, 정칙화 없음(datamodules._complete_local_grids).
    (b) 확산 학습 경로: 원점 = 물체 무게중심, A + 1e-6 I(handobject.load_from_batch, volcodifftrainer._global2local)."""
    out = {"a_grid_centre_no_reg": {}, "b_object_com_reg1e-6": {}, "b_object_com_no_reg": {}}
    for h in (5.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.001):
        out["a_grid_centre_no_reg"][f"h={h:g}mm"] = _bary_errors(rng, n, h, 8.0, False)
    for h in (60.0, 40.0, 20.0, 10.0, 5.0):
        out["b_object_com_reg1e-6"][f"h={h:g}mm"] = _bary_errors(rng, n, h, 60.0, True)
        out["b_object_com_no_reg"][f"h={h:g}mm"] = _bary_errors(rng, n, h, 60.0, False)
    return out


# ---------------------------------------------------------------- T5 다양성 지표
def diversity(X, cls_num=20):
    from scipy.stats import entropy
    from sklearn.cluster import KMeans
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = X / sd
    km = KMeans(n_clusters=cls_num, max_iter=300, n_init=10, random_state=0).fit(Z)
    dmin = np.linalg.norm(Z[:, None] - km.cluster_centers_[None], axis=2).min(1)
    return float(entropy(np.bincount(km.labels_, minlength=cls_num))), float(dmin.mean())


def t5_diversity(rng):
    out = {}
    base = rng.normal(size=(120, 63))
    out["scale"] = {f"sigma={s:g}": diversity(base * s) for s in (0.1, 1.0, 10.0)}
    obj_off = rng.normal(scale=30.0, size=(6, 63))
    for name, noise in (("one_pose_per_object_noise0.1mm", 0.1), ("noise3mm", 3.0), ("noise10mm", 10.0)):
        X = np.repeat(obj_off, 20, 0) + rng.normal(scale=noise, size=(120, 63))
        out[name] = diversity(X)
    out["ln20"] = math.log(20)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "units": "mm", "settings": {"finger_radius": R_F, "finger_vertices": M_F, "volume_half_size": S_HALF,
                                                     "contact_cutoff": CUT, "recover_tau": TAU}}
    res["T1_reconstruction"] = t1_reconstruction(rng)
    res["T2_thin_plate"] = t2_plate(rng)
    res["T3_iv_band"] = t3_iv()
    res["T4_barycentric_float32"] = t4_barycentric(rng)
    res["T5_diversity"] = t5_diversity(rng)
    res["trials"] = {"T1": "k마다 150회 (물체 반지름, 깊이, 방향 무작위)", "T2": "판 두께 3개 x 초기 밀기 33개",
                     "T3": "결정론적", "T4": "설정·h마다 삼각형 3000개 (한 변 4 mm 이하)", "T5": "표본 120개, KMeans n_init 10, random_state 0"}
    res["runtime_s"] = round(time.time() - t0, 2)
    (ROOT / "analysis" / "toy_volco_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res["T1_reconstruction"].items():
        print(k, "vol", {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v["volume"].items() if kk != "depth_err_by_true_depth"},
              v["volume"]["depth_err_by_true_depth"])
        print("   surf", {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v["surface"].items() if kk != "depth_err_by_true_depth"},
              v["surface"]["depth_err_by_true_depth"])
    for k, v in res["T2_thin_plate"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "nn_rule"})
    print(json.dumps(res["T3_iv_band"], indent=0)[:2500])
    print(json.dumps(res["T4_barycentric_float32"]))
    print(json.dumps(res["T5_diversity"]))
    print("runtime", res["runtime_s"])


if __name__ == "__main__":
    main()
