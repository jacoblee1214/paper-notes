"""그림 5(v6 9쪽) 막대와 오차 막대를 PDF 벡터 좌표에서 읽는다.

- 막대: 채움 사각형. 색으로 방법을 가르고(범례 색 순서 CrossQ, SAC, PPO, HAM, RND), x 간격으로 환경을 가른다.
- 값: y=149.0이 0, 눈금 글자 "1"의 중심 y=101.55가 1 (눈금 0.25·0.5·0.75 글자 중심으로 확인).
- 오차 막대: 막대 중심 x에 놓인 검은 세로선(굵기 0.4). 길이의 절반을 표준편차로 읽는다.
- 이렇게 읽은 값은 모두 "(그림 판독 값)"이다.

입력: paper/paper.pdf (v6, git에 넣지 않음. README의 curl 줄로 받는다)
출력: analysis/figure_read_results.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pymupdf
from scipy import stats

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
OUT = HERE / "figure_read_results.json"
RECOMP = HERE / "recompute_results.json"

PAGE = 8  # 0부터 센 쪽 번호 (9쪽)
Y0, Y1 = 149.0, 101.55  # 값 0과 1의 y 좌표
COLORS = {
    (0.349, 0.631, 0.31): "crossq",
    (0.949, 0.557, 0.169): "sac",
    (0.69, 0.478, 0.631): "ppo",
    (0.612, 0.459, 0.372): "ham",
    (0.557, 0.557, 0.557): "rand_act",
}
ENVS_LEFT = ["CircleSquare", "MNIST", "CIFAR10", "TinyImageNet", "CIFAR10Search", "TinyImageNetSearch",
             "LightDark", "LIDARLocRoomsStatic", "LIDARLocMazeStatic", "LIDARLocRooms", "LIDARLocMaze",
             "TactileMNIST", "Starstruck", "PrimitiveGeometries", "Toolbox", "ABCCenterOfMass",
             "TactileMNISTVolume", "PrimitiveGeometriesVolume", "ABCVolume"]
GROUPS_RIGHT = ["ap_gym (no vision)", "ap_gym (all)", "TMBS"]
N_SEEDS = 5


def val(y: float) -> float:
    return (Y0 - y) / (Y0 - Y1)


def read_bars():
    pg = pymupdf.open(PDF)[PAGE]
    bars, lines = [], []
    for d in pg.get_drawings():
        f = d.get("fill")
        for it in d["items"]:
            if f is not None and it[0] in ("re", "qu"):
                r = it[1] if it[0] == "re" else it[1].rect
                key = tuple(round(c, 3) for c in f)
                if key in COLORS and abs(r.y1 - Y0) < 0.2:
                    bars.append({"method": COLORS[key], "x0": r.x0, "x1": r.x1, "y0": r.y0})
            elif f is None and it[0] == "l":
                p, q = it[1], it[2]
                c = d.get("color")
                if c and max(c) < 0.01 and abs(p.x - q.x) < 0.01 and 0.05 < abs(p.y - q.y) < 20 and p.x > 125:
                    lines.append({"x": p.x, "ylo": min(p.y, q.y), "yhi": max(p.y, q.y)})
    bars.sort(key=lambda b: b["x0"])
    groups, cur = [], [bars[0]]
    for b in bars[1:]:
        if b["x0"] - cur[-1]["x1"] > 2.0:
            groups.append(cur)
            cur = [b]
        else:
            cur.append(b)
    groups.append(cur)
    return groups, lines


def attach_sd(bar, lines):
    cx = (bar["x0"] + bar["x1"]) / 2
    cand = [l for l in lines if abs(l["x"] - cx) < 0.3]
    if not cand:
        return None
    l = min(cand, key=lambda l: abs(l["x"] - cx))
    return (l["yhi"] - l["ylo"]) / 2 / (Y0 - Y1)


def welch_from_summary(m1, s1, m2, s2, n=N_SEEDS):
    if s1 is None or s2 is None:
        return None
    se = math.sqrt(s1 ** 2 / n + s2 ** 2 / n)
    if se == 0:
        return None
    t = (m1 - m2) / se
    df = (s1 ** 2 / n + s2 ** 2 / n) ** 2 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return {"diff": m1 - m2, "t": t, "df": df, "p": p}


def holm(p):
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    groups, lines = read_bars()
    assert len(groups) == len(ENVS_LEFT) + len(GROUPS_RIGHT), len(groups)
    table = {}
    for name, g in zip(ENVS_LEFT + GROUPS_RIGHT, groups):
        table[name] = {}
        for b in g:
            table[name][b["method"]] = {"value": round(val(b["y0"]), 4), "sd": None}
            s = attach_sd(b, lines)
            table[name][b["method"]]["sd"] = None if s is None else round(s, 4)
    # 묶음 막대 = 환경 막대 평균인지
    sets = {"ap_gym (no vision)": ENVS_LEFT[:9], "ap_gym (all)": ENVS_LEFT[:11], "TMBS": ENVS_LEFT[11:]}
    agg_check = {}
    for gname, envs in sets.items():
        for m, v in table[gname].items():
            mean_env = float(np.mean([table[e][m]["value"] for e in envs]))
            sds = [table[e][m]["sd"] for e in envs]
            rms = float(np.sqrt(np.mean([s ** 2 for s in sds]))) if all(s is not None for s in sds) else None
            agg_check[f"{gname}:{m}"] = {"bar": v["value"], "mean_of_env_bars": round(mean_env, 4),
                                         "bar_sd": v["sd"], "sqrt_mean_var_of_env_sds": None if rms is None else round(rms, 4)}
    # 능동 방법 대 RND (그림의 평균 ± 표준편차, 시드 5개로 가정, 표준편차는 표본 표준편차로 가정)
    rows = []
    for e in ENVS_LEFT:
        r = table[e]["rand_act"]
        for m in ["crossq", "sac"]:
            a = table[e][m]
            w = welch_from_summary(a["value"], a["sd"], r["value"], r["sd"])
            rows.append({"env": e, "method": m, "value": a["value"], "sd": a["sd"], "rand": r["value"],
                         "rand_sd": r["sd"], **({} if w is None else {k: float(v) for k, v in w.items()})})
    ps = [x.get("p", 1.0) for x in rows]
    for x, ph in zip(rows, holm(ps)):
        x["p_holm"] = ph
    summ = {
        "n_tests": len(rows),
        "lower_than_rand": sum(x["value"] < x["rand"] for x in rows),
        "p<0.05_raw_and_lower": sum(x.get("p", 1) < 0.05 and x["value"] < x["rand"] for x in rows),
        "holm<0.05_and_lower": sum(x["p_holm"] < 0.05 and x["value"] < x["rand"] for x in rows),
        "not_distinguishable_after_holm": sorted({x["env"] for x in rows if x["p_holm"] >= 0.05}),
        "assumption": "그림의 오차 막대를 표본 표준편차, 시드 5개로 가정한 Welch t",
    }
    # 공개 곡선 근사(recompute.py D)와 비교
    comp = {}
    if RECOMP.exists():
        rc = json.loads(RECOMP.read_text(encoding="utf-8"))["D_fig5"]["per_env"]
        for e in ENVS_LEFT:
            for m, v in table[e].items():
                if m in rc.get(e, {}):
                    comp[f"{e}:{m}"] = {"figure": v["value"], "csv_clip_after_mean": round(rc[e][m]["mean"], 4),
                                        "gap": round(rc[e][m]["mean"] - v["value"], 4)}
        gaps = np.array([c["gap"] for c in comp.values()])
        comp_summary = {"n": len(gaps), "gap_mean": float(gaps.mean()), "gap_max": float(gaps.max()),
                        "gap_min": float(gaps.min()),
                        "classification_gap_max": float(max(c["gap"] for k, c in comp.items()
                                                            if k.split(":")[0] in {"CircleSquare", "MNIST", "TactileMNIST", "CIFAR10", "TinyImageNet"}))}
    else:
        comp_summary = None
    # 그림 5에서 1에 가까운 TMBS 환경
    near_one = {e: {m: v["value"] for m, v in table[e].items()} for e in ENVS_LEFT[11:]
                if max(v["value"] for v in table[e].values()) > 0.9}
    out = {"source": "arXiv:2506.06361v6 p.9 Figure 5 (vector)", "scale": {"y_zero": Y0, "y_one": Y1},
           "bars": table, "aggregate_check": agg_check, "active_vs_rand": rows, "summary": summ,
           "csv_vs_figure": comp, "csv_vs_figure_summary": comp_summary, "tmbs_near_blind": near_one}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(comp_summary, indent=1))
    print("near blind:", near_one)


if __name__ == "__main__":
    main()
