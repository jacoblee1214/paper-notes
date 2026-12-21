"""토이 T7–T10: SIF 진단 자체의 성질.

T7  세 클립 triple 하나의 SIF는 세 수의 상관이다. 원본을 무시하는 출력의 SIF 분포(평균, 표준편차, 모양)와
    triple 평균의 표준편차, 1,891개 구성(3·4·5클립 = 1,090·664·137)에서의 널 폭.
T8  검출력: 출력 = 참 사상 + 잡음일 때 triple 하나의 SIF와 triple 평균이 0과 갈리는 데 필요한 triple 수.
    원본 골격 블록 34개를 통째로 다시 뽑는 구간(논문 방식)과 독립 triple 가정 구간을 비교.
T9  크기·부호 무관성: 출력 = 상수 + eps * T*(x)이면 eps가 1e-6이어도 SIF는 그대로이고 변동비만 줄어든다.
    거꾸로 뒤집은 사상(-T*)과 회전시킨 사상도 SIF가 같다.
T10 길이 누출: 원본을 무시하는 출력(같은 동작의 무작위 목표 클립)을 원본 길이로 잘라 '공통 길이로 자르기(raw)'로
    재면 SIF가 양수가 되는지, 64프레임으로 늘이면(length-controlled) 0으로 돌아가는지. 공식 sif/distance.py의
    프레임별 프로크루스테스 오차를 따라 짰다(직접 짠 코드).
실행: python3 analysis/toy_sif.py   (numpy, 약 20초)
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "toy_sif_results.json"
SEED = 0
PAIRS = ((0, 1), (0, 2), (1, 2))


def corr_or_zero(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def pair_dist(x):
    n = len(x)
    return np.array([np.linalg.norm(x[i] - x[j]) for i in range(n) for j in range(i + 1, n)])


def t7_null(rng):
    vals = {}
    for m in (3, 4, 5):
        r = []
        for _ in range(20000):
            src = rng.standard_normal((m, 6))
            out = rng.standard_normal((m, 6))
            r.append(corr_or_zero(pair_dist(src), pair_dist(out)))
        r = np.array(r)
        vals[str(m)] = {"mean": float(r.mean()), "sd": float(r.std()), "share_abs_gt_0.9": float(np.mean(np.abs(r) > 0.9)),
                        "share_abs_lt_0.1": float(np.mean(np.abs(r) < 0.1))}
    comp = {"3": 1090, "4": 664, "5": 137}
    var = sum(vals[m]["sd"] ** 2 * n for m, n in comp.items()) / sum(comp.values())
    vals["mix_1891_per_triple_sd"] = float(np.sqrt(var))
    vals["mix_1891_mean_sd_if_independent"] = float(np.sqrt(var / 1891))
    vals["note"] = "m = 3이면 널 분포는 양 끝(+-1)에 몰린 U자 모양, 표준편차 1/sqrt(2) = 0.707"
    return vals


def t8_power(rng):
    """출력 = 참 사상(등거리) + 잡음(크기 eta x 원본 퍼짐). triple 하나 SIF 평균과 표준편차, 필요한 triple 수."""
    rows = {}
    for eta in (0.0, 0.5, 1.0, 2.0, 4.0):
        r = []
        for _ in range(20000):
            src = rng.standard_normal((3, 6))
            out = src + eta * rng.standard_normal((3, 6))
            r.append(corr_or_zero(pair_dist(src), pair_dist(out)))
        r = np.array(r)
        mu, sd = r.mean(), r.std()
        # 독립 triple n개 평균의 95% 구간 반폭 1.96 sd / sqrt(n) < mu 가 되는 n
        n_needed = int(np.ceil((1.96 * sd / mu) ** 2)) if mu > 0 else None
        rows[str(eta)] = {"mean": float(mu), "sd": float(sd), "triples_needed_independent": n_needed}
    # 블록 구조: 1,891개 triple이 원본 골격 34개에 몰려 있고(큰 블록 10개가 45%), 같은 블록 안 triple은 같은 원본 클립을 공유.
    # 극단적으로 같은 원본 묶음을 쓰는 triple의 SIF가 블록 효과 b_k + 잡음을 갖는다고 두고 설계 효과를 잰다.
    sizes = np.array([3, 39, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 44, 44, 44, 44, 44, 49,
                      78, 78, 85, 85, 85, 85, 85, 85, 85, 85, 85, 85])
    out = {}
    for icc in (0.0, 0.05, 0.1, 0.2):
        means_block, ci_w = [], []
        for _ in range(300):
            b = rng.normal(0, np.sqrt(icc) * 0.6, len(sizes))
            vals = np.concatenate([b[k] + rng.normal(0, np.sqrt(1 - icc) * 0.6, s) for k, s in enumerate(sizes)])
            blk = np.repeat(np.arange(len(sizes)), sizes)
            means_block.append(vals.mean())
            # 블록 부트스트랩 200회
            bs = []
            for _ in range(200):
                pick = rng.integers(0, len(sizes), len(sizes))
                idx = np.concatenate([np.where(blk == k)[0] for k in pick])
                bs.append(vals[idx].mean())
            ci_w.append(np.percentile(bs, 97.5) - np.percentile(bs, 2.5))
        out[str(icc)] = {"sd_of_mean": float(np.std(means_block)), "block_ci_width_mean": float(np.mean(ci_w)),
                         "design_effect": float((np.std(means_block) / (0.6 / np.sqrt(sizes.sum()))) ** 2)}
    return {"per_triple": rows, "block_design": out, "block_sizes": sizes.tolist()}


def t9_invariance(rng):
    rows = {}
    W = rng.standard_normal((6, 6)) / np.sqrt(6)
    Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    res = {"true": [], "minus": [], "rotated": []}
    eps_rows = {str(e): [] for e in (1.0, 1e-2, 1e-4, 1e-6)}
    var_rows = {str(e): [] for e in eps_rows}
    for _ in range(4000):
        src = rng.standard_normal((3, 6))
        y = src @ W.T
        ds = pair_dist(src)
        res["true"].append(corr_or_zero(ds, pair_dist(y)))
        res["minus"].append(corr_or_zero(ds, pair_dist(-y + 3.0)))
        res["rotated"].append(corr_or_zero(ds, pair_dist(y @ Q.T)))
        for e in eps_rows:
            o = 5.0 + float(e) * y
            eps_rows[e].append(corr_or_zero(ds, pair_dist(o)))
            var_rows[e].append(pair_dist(o).mean() / ds.mean())
    rows["map_variants_mean_sif"] = {k: float(np.mean(v)) for k, v in res.items()}
    rows["collapse_eps"] = {e: {"sif": float(np.mean(eps_rows[e])), "variation": float(np.mean(var_rows[e]))}
                            for e in eps_rows}
    return rows


def procrustes_err(a, b):
    """공식 sif/distance.py _aligned_error와 같은 절차를 직접 짬: 프레임마다 중심 빼고 회전·등방 축척 맞춘 뒤 평균 제곱오차."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    errs = []
    for at, bt in zip(a, b):
        u, s, vt = np.linalg.svd(at.T @ bt)
        d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        rot = u @ d @ vt
        scale = np.trace(np.diag(s) @ d) / max(1e-8, np.sum(at ** 2))
        errs.append(np.mean((scale * at @ rot - bt) ** 2))
    return float(np.mean(errs))


def resample(c, frames=64):
    t = c.shape[0]
    g = np.linspace(0, t - 1, frames)
    lo = np.floor(g).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (g - lo)[:, None, None]
    return c[lo] * (1 - w) + c[hi] * w


def clip(rng, T, J, freq, amp):
    """J관절 사슬이 쉬는 자세에서 시작해 관절마다 위상이 다른 굽힘 파동을 만든다 (T, J, 3)."""
    t = np.arange(T)[:, None]
    j = np.arange(J)[None, :]
    ang = amp * np.sin(2 * np.pi * freq * t / 60 + 0.4 * j) * (1 - np.exp(-t / 15))  # 처음엔 쉬는 자세
    ang = ang + 0.05 * rng.standard_normal(ang.shape)
    x = np.cumsum(np.cos(ang), 1)
    y = np.cumsum(np.sin(ang), 1)
    z = 0.2 * np.sin(2 * np.pi * freq * t / 60 + j)
    return np.stack([x, y, np.broadcast_to(z, x.shape)], -1)


def t10_length_leak(rng):
    n_tri = 900
    raw, fixed, raw_true = [], [], []
    for _ in range(n_tri):
        Ts = rng.integers(40, 220, 3)
        srcs = [clip(rng, T, 8, rng.uniform(0.5, 1.5), rng.uniform(0.3, 0.8)) for T in Ts]
        # 원본을 무시한 출력: 목표 골격(관절 6개)의 무작위 클립, 길이만 원본을 따름(copied length)
        outs = [clip(rng, T, 6, rng.uniform(0.5, 1.5), rng.uniform(0.3, 0.8)) for T in Ts]

        def d_raw(cs):
            out = []
            for i, j in PAIRS:
                t = min(len(cs[i]), len(cs[j]))
                out.append(procrustes_err(cs[i][:t], cs[j][:t]))
            return np.array(out)

        def d_fix(cs):
            return np.array([procrustes_err(resample(cs[i]), resample(cs[j])) for i, j in PAIRS])

        raw.append(corr_or_zero(d_raw(srcs), d_raw(outs)))
        fixed.append(corr_or_zero(d_fix(srcs), d_fix(outs)))
    raw, fixed = np.array(raw), np.array(fixed)
    se = lambda v: float(v.std() / np.sqrt(len(v)))
    return {"n_triples": n_tri, "raw_sif_mean": float(raw.mean()), "raw_se": se(raw),
            "length_controlled_sif_mean": float(fixed.mean()), "length_controlled_se": se(fixed),
            "note": "출력은 원본과 무관한 무작위 클립이고 길이만 원본과 같다"}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "T7_null": t7_null(rng), "T8_power": t8_power(rng), "T9_invariance": t9_invariance(rng),
           "T10_length_leak": t10_length_leak(rng)}
    res["runtime_s"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("T7", res["T7_null"])
    print("T8", res["T8_power"]["per_triple"], res["T8_power"]["block_design"])
    print("T9", res["T9_invariance"])
    print("T10", res["T10_length_leak"])
    print("runtime", round(res["runtime_s"], 1))


if __name__ == "__main__":
    main()
