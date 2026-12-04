"""논문 수치를 공개 기록으로 다시 계산하고 논문 안의 수치끼리 맞추어 본다 (CPU, numpy/scipy, 약 20초).

입력 (공식 저장소 repo/ 의 records/ 아래 작은 JSON 세 개; 저장소 주소와 커밋은 아래 명령으로 복원)
    git clone https://github.com/kevinxqiu/reset-dependence repo
    git -C repo checkout 66dbc847c23c38fb73b858936d6cd74e4b563983
  records/energy_proxy.json            : 몸 100개 x 규칙 3개의 3시드 평균 PSR (공통 평가자 tau_eval = 0.20)
  records/standard_threshold_audit.json: 몸별 z0(시작 높이), 가문
  records/camera_ready_numbers.json    : 저자의 2,401개 기록값 (몸 집합 id, 시드 쌍 상관 W 등)
실행하지 않고 읽기만 한다. 훈련 로그와 시드별 값(release의 runs.zip)은 받지 않았으므로 시드 단위 검정(F(4,794) 등)은
다시 계산하지 못하고, 저자의 기록값과 논문 표기를 대조하는 데까지만 한다.

실행: python3 analysis/recompute.py   → analysis/recompute_results.json
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "repo" / "records"
OUT = ROOT / "analysis" / "recompute_results.json"
rng = np.random.default_rng(20261205)

PROT = ["episodic", "strict", "reset_free"]  # 논문 이름: Standard, Strict, Reset-free
FAMS = ["floor", "vt", "mvt"]
res = {}


def load():
    ep = json.load(open(REC / "energy_proxy.json"))
    aud = json.load(open(REC / "standard_threshold_audit.json"))["bodies"]
    num = json.load(open(REC / "camera_ready_numbers.json"))["numbers"]
    bodies = sorted({r["morph"] for r in ep})
    psr = {p: np.array([next(r["psr"] for r in ep if r["morph"] == b and r["protocol"] == p) for b in bodies]) for p in PROT}
    fam = np.array([aud[b]["family"] for b in bodies])
    z0 = np.array([aud[b]["z0"] for b in bodies])
    sets = {k.split(".")[1]: np.isin(bodies, num[k]["value"]) for k in num if k.startswith("sets.") and k.endswith(".ids")}
    return bodies, psr, fam, z0, sets, num


bodies, psr, fam, z0, sets, num = load()
std, strc, rf = psr["episodic"], psr["strict"], psr["reset_free"]
rf_std, str_std = rf / std, strc / std
N = len(bodies)


def fam_means(mask):
    out = {}
    for f in FAMS:
        m = mask & (fam == f)
        out[f] = dict(n=int(m.sum()), std=std[m].mean(), strict=strc[m].mean(), rf=rf[m].mean(),
                      rf_std=rf_std[m].mean(), str_std=str_std[m].mean())
    return out


def boot_ci(fn, mask, B=10000):
    idx = np.where(mask)[0]
    vals = np.empty(B)
    for b in range(B):
        s = rng.choice(idx, len(idx))
        vals[b] = fn(s)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ---------------------------------------------------------------- V1 표 1
t1 = fam_means(np.ones(N, bool))
res["V1_table1"] = {f: {k: round(float(v), 4) for k, v in d.items()} for f, d in t1.items()}
res["V1_loss_pct"] = {f: round((1 - t1[f]["rf_std"]) * 100, 1) for f in FAMS}
res["V1_paper_table1"] = {"floor": [2.428, 1.837, 1.453, .55, .78], "vt": [2.304, 1.467, 1.999, .84, .66], "mvt": [2.651, 2.317, 2.088, .72, .91]}
res["V1_min_standard_psr"] = float(std.min())  # 부록 G: 0.789

# ---------------------------------------------------------------- V2 표 2 (순위 상관, 시드 잡음 기준)
W = {k: num[f"rank.W.{k}.all100"]["value"] for k in ("rf", "len", "str")}
Rel3 = {k: 3 * w / (1 + 2 * w) for k, w in W.items()}
ref = {"len_rf": np.sqrt(Rel3["len"] * Rel3["rf"]), "len_str": np.sqrt(Rel3["len"] * Rel3["str"]), "rf_str": np.sqrt(Rel3["rf"] * Rel3["str"])}


def rho(a, b, mask):
    return stats.spearmanr(a[mask], b[mask])[0]


allm = np.ones(N, bool)
pairs = {"len_rf": (std, rf), "len_str": (std, strc), "rf_str": (rf, strc)}
v2 = {}
for k, (a, b) in pairs.items():
    r = rho(a, b, allm)
    ci = boot_ci(lambda s: stats.spearmanr(a[s], b[s])[0], allm, B=5000)
    v2[k] = dict(rho=round(float(r), 4), ci=[round(c, 3) for c in ci], seed_noise_ref=round(float(ref[k]), 4),
                 gap=round(float(ref[k] - r), 3))
res["V2_table2"] = v2
res["V2_W"] = {k: round(v, 4) for k, v in W.items()}
res["V2_rel3_paper_text"] = {"rf": .93, "len": .90, "str": .85}
res["V2_rel3_computed"] = {k: round(v, 4) for k, v in Rel3.items()}
# 본문 L.1: 한 시드와 나머지 두 시드 평균의 일치 예측 = sqrt(W * 2W/(1+W))
res["V2_one_vs_mean_of_two_pred"] = {k: round(float(np.sqrt(W[k] * 2 * W[k] / (1 + W[k]))), 3) for k in W}
res["V2_one_vs_mean_of_two_paper"] = {"rf": .86, "str": .72, "observed_rf": .86, "observed_str": .73}
# 시드 쌍 상관 W 와 교차 규칙 평균 상관 C 로 D 재계산
for k, (ka, kb) in {"rf_str": ("rf", "str"), "rf_len": ("rf", "len"), "len_str": ("len", "str")}.items():
    C = num[f"rank.C.{k}.all100"]["value"]
    res.setdefault("V2_D", {})[k] = dict(D=round((W[ka] + W[kb]) / 2 - C, 3), paper={"rf_str": .53, "rf_len": .17, "len_str": .29}[k])
# 시드 잡음만 있으면 3시드 순위 상관이 기준과 얼마나 다른가 (논문: .89 대 .21)
res["V2_disattenuated_rf_str"] = round(float(res["V2_table2"]["rf_str"]["rho"] / ref["rf_str"]), 3)

# ---------------------------------------------------------------- V3 표 3, 표 10 (표본 안 선택 유지율)
def retention(crit_vals, k):
    pick = np.argsort(-crit_vals)[:k]
    out = {}
    for p, v in zip(PROT, (std, strc, rf)):
        top = np.sort(v)[::-1][:k]
        out[p] = v[pick].mean() / top.mean()
    return out


crits = {
    "Standard-only": std, "Strict-only": strc, "Reset-free-only": rf,
    "Mean over protocols": (std + strc + rf) / 3, "Min over protocols": np.minimum(np.minimum(std, strc), rf),
}
v3 = {}
for name, c in crits.items():
    v3[name] = {}
    for k in (5, 10, 20):
        r = retention(c, k)
        v3[name][f"k{k}"] = {"vs_std": round(100 * r["episodic"], 1), "vs_strict": round(100 * r["strict"], 1),
                             "vs_rf": round(100 * r["reset_free"], 1)}
res["V3_retention"] = v3
paper_t3 = {"Standard-only": [49.0, 74.9, 85.1], "Strict-only": [91.1, 87.9, 77.4], "Reset-free-only": [67.7, 81.9, 78.6],
            "Mean over protocols": [92.3, 93.9, 89.9], "Min over protocols": [92.3, 92.8, 91.4]}
tab3 = {}
for name in crits:
    row = []
    for k in (5, 10, 20):
        d = v3[name][f"k{k}"]
        oracle_cols = [d["vs_strict"], d["vs_rf"]] if name == "Standard-only" else \
            [d["vs_std"], d["vs_rf"]] if name == "Strict-only" else \
            [d["vs_std"], d["vs_strict"]] if name == "Reset-free-only" else [d["vs_std"], d["vs_strict"], d["vs_rf"]]
        row.append(min(oracle_cols))
    tab3[name] = {"computed": row, "paper": paper_t3[name]}
res["V3_table3_worst_case"] = tab3
# 상위 10 가문 구성 (부록 E: Standard-only 2/2/6, Strict-only 2/1/7, RF-only 2/2/6, mean 2/0/8, min 2/0/8)
comp = {}
for name, c in crits.items():
    pick = np.argsort(-c)[:10]
    comp[name] = [int((fam[pick] == f).sum()) for f in FAMS]
res["V3_top10_family_composition"] = comp

# ---------------------------------------------------------------- V4 몸 집합별 결과 (표 17)
def set_stats(mask, label):
    fm = fam_means(mask)
    r_rf_str = rho(rf, strc, mask)
    r_rf_std = rho(rf, std, mask)
    diff = fm["floor"]["rf_std"] - fm["vt"]["rf_std"]
    # 몸 단위 순열 (가문 라벨 섞기, 가문 크기 보존)
    idx = np.where(mask)[0]
    lab = fam[idx]
    sub = [f for f in FAMS]
    obs_f = stats.f_oneway(*[rf_std[idx][lab == f] for f in sub]).statistic
    B = 10000
    cnt = 0
    for _ in range(B):
        pl = rng.permutation(lab)
        if stats.f_oneway(*[rf_std[idx][pl == f] for f in sub]).statistic >= obs_f:
            cnt += 1
    pf = (cnt + 1) / (B + 1)
    m = mask & np.isin(fam, ["floor", "vt"])
    idx2 = np.where(m)[0]
    lab2 = fam[idx2]
    obs_d = rf_std[idx2][lab2 == "floor"].mean() - rf_std[idx2][lab2 == "vt"].mean()
    cnt = 0
    for _ in range(B):
        pl = rng.permutation(lab2)
        d = rf_std[idx2][pl == "floor"].mean() - rf_std[idx2][pl == "vt"].mean()
        if abs(d) >= abs(obs_d):
            cnt += 1
    pd = (cnt + 1) / (B + 1)
    # 표 17 마지막 줄: Standard 상위 5가 Strict 상위 5 보상의 몇 %인가
    s_idx = np.where(mask)[0]
    top_std = s_idx[np.argsort(-std[s_idx])[:5]]
    top_str = np.sort(strc[s_idx])[::-1][:5]
    return dict(n=int(mask.sum()), n_by_family={f: int((mask & (fam == f)).sum()) for f in FAMS},
                rho_rf_strict=round(float(r_rf_str), 3), rho_rf_std=round(float(r_rf_std), 3),
                rf_std={f: round(float(fm[f]["rf_std"]), 3) for f in FAMS},
                str_std={f: round(float(fm[f]["str_std"]), 3) for f in FAMS},
                strict_loss_pct={f: round(100 * (1 - fm[f]["str_std"])) for f in FAMS},
                floor_minus_vt=round(float(diff), 3), perm_p_floor_vs_vt=round(float(pd), 4),
                oneway_F_rf_std=round(float(obs_f), 2), perm_p_oneway=round(float(pf), 4),
                std_top5_pct_of_strict_top5=round(float(100 * strc[top_std].mean() / top_str.mean()), 1))


names = {"all100": "100", "g72": "72", "s89": "89", "s77": "77", "s65": "65"}
res["V4_table17"] = {k: set_stats(sets[k] if k != "all100" else allm, k) for k in names}
res["V4_table17_paper"] = {
    "rf_strict_rho": {"all100": .21, "g72": .26, "s89": .25, "s77": .45},
    "rf_std": {"all100": [.55, .84, .72], "g72": [.44, .76, .60], "s89": [.56, .81, .72], "s77": [.47, .80, .71]},
    "floor_minus_vt": {"all100": -.30, "g72": -.32, "s89": -.25, "s77": -.33},
    "strict_loss": {"all100": [22, 34, 9], "g72": [16, 17, 1], "s89": [19, 10, 9], "s77": [8, 4, 6]},
    "std_top5_pct": {"all100": 49.0, "g72": 75.7, "s89": 72.7, "s77": 95.6}}
# 28개 '비활성' 몸: Standard 가 사실상 Reset-free 인가 (부록 C.1: RF/Std 평균 0.98)
res["V4_inert28_rf_std_mean"] = round(float(rf_std[sets["inert28"]].mean()), 3)
res["V4_inert28_std_vs_rf_corr"] = round(float(stats.pearsonr(std[sets["inert28"]], rf[sets["inert28"]])[0]), 3)

# ---------------------------------------------------------------- V5 가문 대비 부트스트랩 (부록 H.3: -0.298 [-0.454, -0.137])
fl, vt = np.where(fam == "floor")[0], np.where(fam == "vt")[0]
bd = [rf_std[rng.choice(fl, len(fl))].mean() - rf_std[rng.choice(vt, len(vt))].mean() for _ in range(10000)]
res["V5_floor_minus_vt_rf_std"] = dict(diff=round(float(rf_std[fl].mean() - rf_std[vt].mean()), 3),
                                       ci=[round(float(np.percentile(bd, 2.5)), 3), round(float(np.percentile(bd, 97.5)), 3)],
                                       paper=[-0.298, -0.454, -0.137])
# 균형 부분 표본 1,000회 (부록 H.2): 22개씩 뽑아 Floor RF/Std < VT RF/Std 인 비율
cnt = 0
mv = np.where(fam == "mvt")[0]
for _ in range(1000):
    a = rng.choice(fl, 22, replace=False)
    b = rng.choice(vt, 22, replace=False)
    cnt += rf_std[a].mean() < rf_std[b].mean()
res["V5_balanced_subsample_floor_below_vt"] = f"{cnt}/1000"
# 부록 H.7 (표 1의 RF/Std 와 부록 G 의 분모)
res["V5_oneway_F_rf_std"] = round(float(stats.f_oneway(*[rf_std[fam == f] for f in FAMS]).statistic), 2)


# ---------------------------------------------------------------- V5b 가문 안 순위 상관, Strict 쪽 가문 대비
res["V5b_within_family_rho_rf_strict"] = {f: round(float(stats.spearmanr(rf[fam == f], strc[fam == f])[0]), 2) for f in FAMS}
res["V5b_paper_fig4_caption"] = {"floor": 0.02, "vt": 0.13}


def perm_diff(vals, mask, fa, fb, B=10000):
    idx = np.where(mask & np.isin(fam, [fa, fb]))[0]
    lab = fam[idx]
    obs = vals[idx][lab == fa].mean() - vals[idx][lab == fb].mean()
    cnt = 0
    for _ in range(B):
        pl = rng.permutation(lab)
        d = vals[idx][pl == fa].mean() - vals[idx][pl == fb].mean()
        cnt += abs(d) >= abs(obs)
    ia, ib = idx[lab == fa], idx[lab == fb]
    bs = [vals[rng.choice(ia, len(ia))].mean() - vals[rng.choice(ib, len(ib))].mean() for _ in range(5000)]
    return dict(diff=round(float(obs), 3), p=round((cnt + 1) / (B + 1), 4), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])


res["V5b_strict_floor_vs_vt_all100"] = perm_diff(str_std, allm, "floor", "vt")  # 논문 L.1: 순열 p = 0.25
res["V5b_strict_floor_vs_vt_g72"] = perm_diff(str_std, sets["g72"], "floor", "vt")
res["V5b_strict_vt_vs_mvt_all100"] = perm_diff(str_std, allm, "vt", "mvt")  # 논문 H.3: -0.254 [-0.430, -0.082]
res["V5b_strict_vt_vs_mvt_no_vt10"] = perm_diff(str_std, sets["no_vt10"], "vt", "mvt")  # 논문 H.3: -0.01 [-0.15, 0.12]

# ---------------------------------------------------------------- V6 키(z0)를 통제한 가문 효과 (논문에 없는 추가 검사)
Z = {f: z0[fam == f] for f in FAMS}
res["V6_z0_by_family"] = {f: dict(n=int(len(v)), mean=round(float(v.mean()), 3), min=float(v.min()), max=float(v.max())) for f, v in Z.items()}
res["V6_z0_values"] = {str(k): int((z0 == k).sum()) for k in sorted(set(z0.tolist()))}
res["V6_spearman_z0_rf_std"] = dict(all100=[round(float(stats.spearmanr(z0, rf_std)[0]), 3), float(stats.spearmanr(z0, rf_std)[1])],
                                    paper=-0.533)
res["V6_spearman_z0_str_std"] = dict(all100=[round(float(stats.spearmanr(z0, str_std)[0]), 3), float(stats.spearmanr(z0, str_std)[1])], paper=0.382)
m72 = sets["g72"]
res["V6_spearman_z0_str_std_72"] = [round(float(stats.spearmanr(z0[m72], str_std[m72])[0]), 3), round(float(stats.spearmanr(z0[m72], str_std[m72])[1]), 3), "paper rho=0.03 p=0.81 (표 13 아래 문장)"]
res["V6_spearman_z0_rf_std_72"] = [round(float(stats.spearmanr(z0[m72], rf_std[m72])[0]), 3), round(float(stats.spearmanr(z0[m72], rf_std[m72])[1]), 4)]


def ols_F(y, X_full, X_red):
    def rss(X):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        return float(r @ r), X.shape[1]
    r1, p1 = rss(X_full)
    r0, p0 = rss(X_red)
    n = len(y)
    return ((r0 - r1) / (p1 - p0)) / (r1 / (n - p1)), p1 - p0, n - p1


one = np.ones(N)
D = np.column_stack([(fam == "vt").astype(float), (fam == "mvt").astype(float)])
Xr = np.column_stack([one, z0])
Xf = np.column_stack([one, z0, D])
F, d1, d2 = ols_F(rf_std, Xf, Xr)
# 가문 라벨을 z0 층 안에서만 섞는 순열 검정
strata = {z: np.where(z0 == z)[0] for z in set(z0.tolist())}
cnt = 0
B = 5000
for _ in range(B):
    pf_ = fam.copy()
    for z, ix in strata.items():
        pf_[ix] = rng.permutation(fam[ix])
    Dp = np.column_stack([(pf_ == "vt").astype(float), (pf_ == "mvt").astype(float)])
    Fp, _, _ = ols_F(rf_std, np.column_stack([one, z0, Dp]), Xr)
    cnt += Fp >= F
res["V6_family_effect_after_z0"] = dict(partial_F=round(float(F), 2), df=[d1, d2], p_parametric=round(float(1 - stats.f.cdf(F, d1, d2)), 4),
                                        p_perm_within_z0_strata=round((cnt + 1) / (B + 1), 4),
                                        note="RF/Std ~ z0 + 가문, 가문 항의 부분 F. 순열은 z0가 같은 몸끼리만 가문 라벨을 섞음")
# 가문 평균이 z0 층별로 같은 방향인가 (Floor − VT, RF/Std)
by_z = {}
for z, ix in sorted(strata.items()):
    a = rf_std[ix][fam[ix] == "floor"]
    b = rf_std[ix][fam[ix] == "vt"]
    if len(a) and len(b):
        by_z[str(z)] = dict(n_floor=int(len(a)), n_vt=int(len(b)), floor=round(float(a.mean()), 3), vt=round(float(b.mean()), 3))
res["V6_floor_vs_vt_by_z0"] = by_z

# ---------------------------------------------------------------- V7 SAC 24개 몸에서 PPO의 Strict/RF 비 (4.5절: 2.18, 1.27, 0.91)
mech = [l.strip().replace(".xml", "") for l in (ROOT / "repo/scripts/mechanism_morphologies.txt").read_text().split() if l.strip() and not l.startswith("#")]
msk = np.isin(bodies, mech)
res["V7_sac24_n"] = int(msk.sum())
ok = msk & (rf > 0.05)
ratio = strc / np.where(rf > 0.05, rf, np.nan)
v7 = {}
for f in FAMS:
    m = ok & (fam == f)
    v7[f] = dict(n=int(m.sum()), mean_ratio=round(float(np.nanmean(ratio[m])), 2), median_ratio=round(float(np.nanmedian(ratio[m])), 2),
                 max_ratio=round(float(np.nanmax(ratio[m])), 2), min_rf=round(float(rf[m].min()), 3),
                 ratio_of_means=round(float(strc[m].mean() / rf[m].mean()), 2))
res["V7_ppo_str_over_rf_on_sac24"] = v7
res["V7_paper_ppo"] = {"floor": 2.18, "vt": 1.27, "mvt": 0.91}
res["V7_n_by_family_all24"] = {f: int((msk & (fam == f)).sum()) for f in FAMS}
res["V7_excluded_rf_le_0.05"] = [bodies[i] for i in np.where(msk & (rf <= 0.05))[0]]


# ---------------------------------------------------------------- V10 보고된 F/χ²/상관과 p 값의 일치 (자유도는 논문 표기)
def pf(F, d1, d2):
    return float(stats.f.sf(F, d1, d2))


def pr(r, n):
    t = r * np.sqrt((n - 2) / (1 - r * r))
    return float(2 * stats.t.sf(abs(t), n - 2))


pcheck = [
    ("표 11 per-seed ANOVA", pf(12.54, 4, 794), "6.8e-10"), ("표 11 seed-averaged", pf(4.79, 4, 194), "1.1e-3"),
    ("표 11 rank 변환", pf(11.43, 4, 794), "5.1e-9"), ("표 11 clustered Wald", pf(4.79, 4, 99), "1.4e-3"),
    ("표 11 GEE chi2(4)=21.91", float(stats.chi2.sf(21.91, 4)), "2.1e-4"),
    ("표 12 seed 42", pf(5.02, 2, 97), "0.008"), ("표 12 seed 43", pf(4.90, 2, 97), "0.009"),
    ("표 12 seed 44", pf(3.24, 2, 97), "0.043"), ("표 12 seed-averaged", pf(6.46, 2, 97), "0.002"),
    ("H.7 fitness F(2,97)=8.37", pf(8.37, 2, 97), "4.4e-4"), ("H.3 Floor-VT F(2,620)=21.01", pf(21.01, 2, 620), "1.5e-9"),
    ("H.3 VT-MVT F(2,468)=11.09", pf(11.09, 2, 468), "2.0e-5"), ("4.8 factorial F(2,505)=3.72", pf(3.72, 2, 505), "0.025"),
    ("J SAC per-run F(4,186)=6.71", pf(6.71, 4, 186), "4.6e-5"),
    ("I LOO rho=0.653 n=100", pr(0.653, 100), "1.9e-13"), ("J rho=0.75 n=23", pr(0.75, 23), "3.1e-5"),
    ("13 rho(z0, RF/Std)=-0.533", pr(-0.533, 100), "<0.001"), ("13 rho(depth)=-0.117 n=100", pr(-0.117, 100), "0.246"),
]
res["V10_p_from_stat"] = [dict(item=a, computed=float(f"{b:.3g}"), paper=c) for a, b, c in pcheck]

# ---------------------------------------------------------------- V7b 4.5절/J절의 VT '-0.51' (PPO, 13개 VT 몸) 대 표 1 VT 전체(37개)
m13 = np.isin(bodies, mech) & (fam == "vt")
res["V7b_ppo_vt_strict_minus_rf"] = dict(sac13=round(float((strc[m13] - rf[m13]).mean()), 3), all37=round(float((strc[fam == "vt"] - rf[fam == "vt"]).mean()), 3), paper_text=-0.51)
res["V7b_corpus_max_psr"] = round(float(max(std.max(), strc.max(), rf.max())), 3)

# ---------------------------------------------------------------- V8 논문 안의 산술 일관성
arith = {}
arith["family_sizes"] = [41 + 37 + 22, "100"]
arith["unimal_run_total"] = [900 + 600 + 216 + 108 + 540 + 60 + 162 + 270 + 90 + 180 + 180, "표 A.4 / 표 7: 3,306"]
arith["other_panels_total"] = [1800 + 900 + 160 + 1800 + 1200, "표 7: 5,860"]
arith["cutoff_runs"] = [17 + 31 + 1, "49 = 300 Strict 실행 중, 123/111/66 = 41x3/37x3/22x3: %s" % [41 * 3, 37 * 3, 22 * 3]]
arith["shortest28"] = [8 + 13 + 7, "28"]
arith["cutoff_bodies"] = [10 + 1, "11 = VT 10 + Floor 1"]
arith["sac_bodies"] = [6 + 13 + 5, "24, 실행 24x3x3 = %d" % (24 * 3 * 3)]
arith["run_hours_per_run_main"] = [round(980 / 900, 2), "1.09 h (A.4)"]
arith["retrain_gpu_hours"] = [228 / 4, "57 GPU-h (A.4)"]
arith["ppo_updates"] = [5_000_000 // (128 * 16), "업데이트 2441회, 실제 스텝 %d (표 4: 5,000,000)" % ((5_000_000 // (128 * 16)) * 128 * 16)]
arith["minibatch_steps_per_update"] = [(128 * 16 // 256) * 10, "80 (표 4: 미니배치 256, 에폭 10)"]
arith["fixed_horizon_steps_for_1000"] = [1000 * 0.02, "20 s (3.2절)"]
arith["DERL_cutoff_gap_m"] = [round(0.5 * 0.45 - 0.5 * (0.45 - 0.2), 3), "3.2절: Strict보다 0.1 m 낮음"]
arith["std_cutoff_z0_030_045"] = [[round(0.2 * 0.30, 3), round(0.2 * 0.45, 3)], "0.06, 0.09 m (C.1)"]
arith["derl_cutoff_25shortest"] = [round(0.5 * (0.30 - 0.2), 3), "토러스 반지름 0.1의 절반 = 0.05 m (5절)"]
arith["gym_fraction_ant"] = [round(0.2 / 0.75, 3), "0.27 (z0 = 0.75 가정, 논문 3.2절)"]
arith["gym_fractions_external"] = [[round(0.7 / 1.25, 2), round(0.8 / 1.25, 2), round(1.0 / 1.4, 2)], "Hopper/Walker2d/Humanoid 0.56/0.64/0.71 (건강 높이 하한과 시작 높이는 Gymnasium 문서 기억값, 외부 확인 안 함)"]
arith["abstract_floor_vt_ratio_loss"] = [round(45 / 16, 2), "5절 '약 세 배'"]
arith["spearman_brown_rf"] = [round(3 * 0.8203 / (1 + 2 * 0.8203), 3), "0.93 (L.1)"]
res["V8_arithmetic"] = arith
# 표 10 ↔ 표 3 ↔ 표 9 (표 안에서 바로 확인)
t10_min = {"std_oracle": [92.3, 93.5, 91.4], "strict_oracle": [99.1, 99.4, 96.7], "rf_oracle": [95.7, 92.8, 92.1]}
res["V8_table10_min_row_worst"] = [min(t10_min[o][i] for o in t10_min) for i in range(3)]
t10_mean = {"std": [92.3, 96.7, 97.9], "strict": [99.1, 93.9, 89.9], "rf": [95.7, 95.8, 98.4]}
res["V8_table10_mean_row_worst"] = [min(t10_mean[o][i] for o in t10_mean) for i in range(3)]
res["V8_heldout_paper"] = {"min": [82.8, 84.3, 85.2], "mean": [82.2, 78.9, 81.6], "text_4.3": "83 to 85%", "abstract": "over 80%"}
# 표 11 / 4.4 / H.6 의 순열 p 표기 (같은 검정의 값이 위치마다 다름)
res["V8_perm_p_variants"] = {"4.4_text": 0.004, "table11_B5000": 0.0052, "table11_B10000": 0.0045, "H.6_B5000": 0.005, "H.6_B10000": 0.004,
                             "recorded_by_authors": num["inter.three.all100.perm_p"]["value"]}

# ---------------------------------------------------------------- V9 저자 기록값과 논문 표기의 대조 (일부)
chk = []


def add(label, paper, key, nd=2):
    v = num[key]["value"]
    chk.append(dict(label=label, paper=paper, recorded=round(float(v), 4), match=bool(abs(round(float(v), nd) - paper) < 1e-9)))


add("Table 2 rho RF-Strict", 0.21, "rank.rho3.rf_str.all100")
add("Table 2 rho Std-RF", 0.72, "rank.rho3.rf_len.all100")
add("Table 2 rho Std-Strict", 0.46, "rank.rho3.len_str.all100")
add("Table 2 ref RF-Strict", 0.89, "rank.noise_ref.rf_str.all100")
add("Table 2 ref Std-RF", 0.91, "rank.noise_ref.rf_len.all100")
add("Table 2 ref Std-Strict", 0.87, "rank.noise_ref.len_str.all100")
add("4.2 neutral rho", 0.31, "rank.neutral.rho3.rf_str.all100")
add("L.1 D RF-Strict", 0.53, "rank.D.rf_str.all100")
add("L.1 D Std-Strict", 0.29, "rank.D.len_str.all100")
add("L.1 D RF-Std", 0.17, "rank.D.rf_len.all100")
add("L.1 top-20 overlap RF-Strict", 10, "rank.exch.rf_str.all100.obs_top20", 0)
add("4.2 top-10 overlap RF-Strict", 5, "rank.exch.rf_str.all100.obs_top10", 0)
res["V9_recorded_vs_paper"] = chk
res["V9_top10_overlap_p"] = dict(exchangeability_null_p=num["rank.exch.rf_str.all100.p_top10"]["value"],
                                 exchangeability_null_p_top20=num["rank.exch.rf_str.all100.p_top20"]["value"],
                                 sim_rerun_P_le_obs_range=num["rank.sim_rerun.P_le_obs_range"]["value"],
                                 on_72=num["rank.exch.rf_str.g72.p_top10"]["value"], on_77=num["rank.exch.rf_str.s77.p_top10"]["value"])
res["V9_not_covered"] = "저자의 2,401개 중 시드 단위 F 검정, 혼합효과, SAC, 보조 패널은 runs.zip 없이 다시 계산하지 못함"
# 저자 기록의 '초안 대 재계산' 비교: DIFFERENT 항목 수
cmp_ = json.load(open(REC / "camera_ready_numbers.json"))["comparison"]
res["V9_authors_comparison_status"] = {s: sum(1 for c in cmp_ if c["status"] == s) for s in {c["status"] for c in cmp_}}

json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: res[k] for k in ("V1_loss_pct", "V2_table2", "V3_table3_worst_case", "V5_floor_minus_vt_rf_std", "V6_family_effect_after_z0", "V7_ppo_str_over_rf_on_sac24")}, indent=1, ensure_ascii=False))
