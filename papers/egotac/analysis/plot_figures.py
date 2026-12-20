"""우리가 그린 그래프 여섯 장을 report/figures/에 저장한다 (논문 그림을 옮기지 않고 논문 표 값·공식 코드 설정·토이 결과로 다시 그림).

own_corpus_split.png  : 표 1 프레임 수와 5.7M, 온도 표본 추출(코드 값)의 원천별 몫 예시, 150프레임 조각 분할의 이웃 비율(V8, V9)
own_split_toy.png     : 토이 T3. 조각 단위 분할과 녹화 단위 분할의 오차, 데이터 양 곡선 (kNN, 선형)
own_ood_contact.png   : 표 4 (OAKINK2, FPHA)와 EgoTac - HACO 차이를 가르는 데 필요한 단위 수 (V5, 짝 차이 SD 가정)
own_scaling.png       : 표 X8 (도메인 안 접촉, 데이터 양), 표 X3 (OpenTouch, 데이터 양), 표 5·6 (데이터 다양성)
own_dynamics_metrics.png : 토이 T1. 관계없는 예측이 받는 force-cosine, rise/fall F1, DFT-Pearson과 논문 값
own_mixed_toy.png     : 토이 T2. 힘·접촉 혼합 감독의 조건별 결과 (시드 5개 평균과 SD)
실행: python3 analysis/plot_figures.py   (numpy, matplotlib; 한글 폰트는 Linux Noto CJK -> macOS Apple SD Gothic Neo 순서)
그래프 글자에는 U+2212(마이너스 기호)와 그리스 문자를 쓰지 않는다(Apple SD Gothic Neo 글리프 문제를 피함).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def korean_font():
    for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = korean_font()
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, GREY, WARM, SOFT, LIGHT, GREEN = "#1b1b1a", "#1f5fae", "#9a9890", "#c0562b", "#b7c6dd", "#e8b59c", "#3d8b5a"
REC = json.loads((ANA / "recompute_results.json").read_text(encoding="utf-8"))
T13 = json.loads((ANA / "toy_metrics_split_results.json").read_text(encoding="utf-8"))
T2 = json.loads((ANA / "toy_mixed_supervision_results.json").read_text(encoding="utf-8"))
LAYOUT_OK = []


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다(눈으로 보는 확인을 대신하는 최소 검사)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:  # 보이는 범위 밖 눈금의 글자는 그려지지 않으므로 뺀다
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(r)
        boxes.append((t.get_text().strip()[:30], b))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    # 범례 상자가 자료 점·막대를 덮는지도 센다(글자 상자 검사가 못 보는 겹침)
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent(r)
        for ln in ax.get_lines():
            if not ln.get_visible() or len(ln.get_xdata()) == 0:
                continue
            pts = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float))
            for px, py in pts:
                if lb.x0 + 1 < px < lb.x1 - 1 and lb.y0 + 1 < py < lb.y1 - 1:
                    over.append(("범례", f"점 {ln.get_label()[:20]}"))
        for p in ax.patches:
            pb = p.get_window_extent(r)
            if pb.width < 0.5 or pb.height < 0.5:
                continue
            if pb.x0 < lb.x1 - 1 and lb.x0 < pb.x1 - 1 and pb.y0 < lb.y1 - 1 and lb.y0 < pb.y1 - 1:
                over.append(("범례", "막대"))
    print(f"[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}", out[:3], over[:3])
    LAYOUT_OK.append((name, len(out), len(over)))
    return not out and not over


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    check_layout(fig, name)
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ 1. 말뭉치와 분할
def plot_corpus_split():
    v8, v9 = REC["V8_corpus"], REC["V9_split"]
    frames = {"EgoTac-SC": 3.9, "HOT3D": 1.5, "TACO": 5.2, "HOI4D": 2.4, "H2O": 0.571, "ARCTIC": 2.1,
              "OAKINK2": 4.0, "FPHA": 0.105, "OpenTouch": 0.55}
    train = ["EgoTac-SC", "HOT3D", "TACO", "HOI4D", "H2O", "ARCTIC"]
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.1), dpi=170, gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0], wspace=0.42))
    ax = axs[0]
    names = list(frames)
    ys = np.arange(len(names))[::-1]
    cols = [ACC if n in train else GREY for n in names]
    ax.barh(ys, [frames[n] for n in names], color=cols, height=0.62)
    for y, n in zip(ys, names):
        ax.text(frames[n] + 0.08, y, f"{frames[n]:g}M", va="center", fontsize=7.2)
    ax.set_yticks(ys, names, fontsize=7.6)
    ax.axvline(5.7, color=WARM, lw=1.2, ls="--")
    ax.text(5.78, 8.35, "논문의 합계 5.7M", color=WARM, fontsize=7.2, va="center")
    ax.set_xlim(0, 7.9)
    ax.set_xlabel("표 1의 프레임 수 (백만, 원 데이터셋 전체)", fontsize=7.6)
    ax.set_title("(a) 표 1 프레임: 9개 합 20.4M, 학습 6개(파랑) 합 15.8M", fontsize=8.2, loc="left")
    ax.tick_params(axis="x", labelsize=7)
    clean(ax)
    ax = axs[1]
    sc = v8["temperature_sampling_examples"]["scenarios"]
    keys = ["SC_0.5", "SC_0.68", "SC_0.8"]
    pool = [sc[k]["pool_share"][0] for k in keys]
    ep = [sc[k]["epoch_share"][0] for k in keys]
    x = np.arange(3)
    ax.bar(x - 0.18, pool, width=0.34, color=SOFT, label="원천 크기 몫(가정)")
    ax.bar(x + 0.18, ep, width=0.34, color=ACC, label="한 epoch 표본 몫")
    for i in range(3):
        ax.text(x[i] - 0.18, pool[i] + 0.015, f"{pool[i]:.2f}", ha="center", fontsize=7)
        ax.text(x[i] + 0.18, ep[i] + 0.015, f"{ep[i]:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, ["50%", "68%", "80%"], fontsize=7.6)
    ax.set_xlabel("EgoTac-SC가 학습 표본에서 차지하는 몫(가정)", fontsize=7.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("EgoTac-SC 몫", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax.set_title("(b) 코드의 온도 0.5와 최소 몫으로 줄어드는 힘 표본", fontsize=8.2, loc="left")
    clean(ax)
    ax = axs[2]
    rows = v9["adjacency_by_use_ratio"]
    us = [rw["use_ratio"] for rw in rows]
    pa = [rw["P_val_chunk_has_adjacent_train_chunk"] for rw in rows]
    pb = [rw["P_val_chunk_both_neighbors_in_train"] for rw in rows]
    ax.plot(us, pa, "o-", color=ACC, label="앞뒤 조각 중 하나 이상이 학습")
    ax.plot(us, pb, "s--", color=WARM, label="앞뒤 조각이 모두 학습")
    for u, a in zip(us, pa):
        ax.text(u, a + 0.045, f"{a:.2f}", ha="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks(us, ["10%", "20%", "50%", "100%"], fontsize=7.6)
    ax.minorticks_off()
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("학습 데이터 비율 (use_ratio)", fontsize=7.6)
    ax.set_ylabel("시험 조각 비율", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    ax.set_title("(c) 150프레임 조각 단위 9:1 분할의 이웃 조각", fontsize=8.2, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.14)
    save(fig, "own_corpus_split")


# ------------------------------------------------------------------ 2. 분할 토이
def plot_split_toy():
    s = T13["T3_split_leakage"]["summary_mean_over_seeds"]
    rs = [0.1, 0.2, 0.5, 1.0]
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.9), dpi=170, gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    for key, lab, c, mk in (("knn10_mae_chunk_split", "kNN, 조각 단위 분할(코드 방식)", ACC, "o-"),
                            ("knn10_mae_recording_split", "kNN, 녹화 단위 분할", WARM, "s-"),
                            ("ridge_mae_chunk_split", "선형, 조각 단위 분할", ACC, "o--"),
                            ("ridge_mae_recording_split", "선형, 녹화 단위 분할", WARM, "s--")):
        ax.plot(rs, [s[str(x)][key] for x in rs], mk, color=c, label=lab, ms=4.5)
    ax.set_xscale("log")
    ax.set_xticks(rs, ["10%", "20%", "50%", "100%"], fontsize=7.6)
    ax.minorticks_off()
    ax.set_xlabel("학습 데이터 비율", fontsize=7.6)
    ax.set_ylabel("시험 MAE (합성 힘 단위)", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0.2, 0.5)
    ax.legend(fontsize=6.8, frameon=False, loc="upper right", ncol=2)
    ax.set_title("(a) 같은 모델, 분할만 다름 (시드 5개 평균)", fontsize=8.2, loc="left")
    clean(ax)
    ax = axs[1]
    w = [s[str(x)]["knn10_mae_val_with_adjacent_train"] for x in rs]
    wo = [s[str(x)]["knn10_mae_val_without_adjacent_train"] for x in rs]
    share = [s[str(x)]["share_val_frames_with_adjacent_train"] for x in rs]
    x = np.arange(4)
    ax.bar(x - 0.18, w, width=0.34, color=ACC, label="이웃 조각이 학습에 있음")
    ax.bar(x + 0.18, wo, width=0.34, color=GREY, label="이웃 조각이 학습에 없음")
    for i in range(4):
        ax.text(x[i], max(w[i], wo[i]) + 0.012, f"이웃 비율 {share[i]:.2f}", ha="center", fontsize=6.8)
    ax.set_xticks(x, ["10%", "20%", "50%", "100%"], fontsize=7.6)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("학습 데이터 비율 (kNN, 조각 단위 분할)", fontsize=7.6)
    ax.set_ylabel("시험 MAE", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.8, frameon=False, loc="upper center", ncol=2)
    ax.set_title("(b) 시험 조각의 이웃이 학습에 있는지에 따른 오차", fontsize=8.2, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.14)
    save(fig, "own_split_toy")


# ------------------------------------------------------------------ 3. OOD 접촉
def plot_ood_contact():
    t4 = REC["tables"]["table4"]
    v5 = REC["V5_table4_power"]
    names = ["AUROC", "IoU", "Precision", "Recall", "F1"]
    meths = ["BSTRO", "DECO", "HACO", "EgoTac"]
    cols = [GREY, LIGHT, WARM, ACC]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9), dpi=170, gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.3))
    for ax, ds in zip(axs[:2], ("OAKINK2", "FPHA")):
        x = np.arange(len(names))
        for j, (m, c) in enumerate(zip(meths, cols)):
            ax.bar(x + (j - 1.5) * 0.2, t4[ds][m], width=0.19, color=c, label=m)
        ax.set_xticks(x, names, fontsize=7.4)
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(f"({'a' if ds == 'OAKINK2' else 'b'}) 표 4 {ds} (한 번 실행, 오차 막대 없음)", fontsize=8.2, loc="left")
        clean(ax)
    axs[0].legend(fontsize=6.8, frameon=False, loc="upper right", ncol=2)
    ax = axs[2]
    sds = ["0.05", "0.1", "0.15", "0.2", "0.3"]
    sdv = [float(v) for v in sds]
    for row, c, mk in ((("OAKINK2", "F1"), ACC, "o-"), (("FPHA", "F1"), WARM, "o-"),
                       (("OAKINK2", "AUROC"), ACC, "s--"), (("FPHA", "AUROC"), WARM, "s--")):
        rr = [x for x in v5["rows"] if x["dataset"] == row[0] and x["metric"] == row[1]][0]
        ax.plot(sdv, [rr["n_needed_holm"][k] for k in sds], mk, color=c, ms=4,
                label=f"{row[0]} {row[1]} (차이 {rr['diff']:+.3f})")
    ax.axhline(627, color=GREY, lw=0.9, ls=":")
    ax.text(0.052, 690, "OakInk2 클립 수 627 (표 1)", fontsize=6.8, color=GREY)
    ax.set_yscale("log")
    ax.set_xlabel("EgoTac - HACO 짝 차이의 단위별 SD (가정)", fontsize=7.6)
    ax.set_ylabel("필요한 독립 단위 수 (검정력 0.8, 열 비교 Holm 첫 단계)", fontsize=7.0)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.6, frameon=False, loc="lower right")
    ax.set_title("(c) 차이를 가르는 데 필요한 표본 수", fontsize=8.2, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.14)
    save(fig, "own_ood_contact")


# ------------------------------------------------------------------ 4. 데이터 양·다양성
def plot_scaling():
    x8 = REC["tables"]["tableX8"]
    x3 = REC["tables"]["tableX3"]
    rs = [0.1, 0.2, 0.5, 1.0]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.0), dpi=170, gridspec_kw=dict(wspace=0.34))
    ax = axs[0]
    cols = {"HOT3D": ACC, "H2O": WARM, "ARCTIC": GREEN, "TACO": GREY, "HOI4D": "#7a4fa0"}
    for ds, c in cols.items():
        ax.plot(rs, [v[4] for v in x8[ds]], "o-", color=c, ms=4, label=ds)
    ax.set_xscale("log")
    ax.set_xticks(rs, ["10%", "20%", "50%", "100%"], fontsize=7.6)
    ax.minorticks_off()
    ax.set_ylim(0.3, 0.85)
    ax.set_ylabel("F1 (도메인 안 시험 조각)", fontsize=7.6)
    ax.set_xlabel("학습 데이터 비율 (EgoTac-i)", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    ax.set_title("(a) 표 X8: 도메인 안 접촉 F1, 5개 모두 증가", fontsize=8.2, loc="left")
    clean(ax)
    ax = axs[1]
    keys = REC["tables"]["dyn_keys"]
    hb = [True, True, True, True, False, False]
    labs = {"Force-Cosine": "force-cosine", "Rise-F1": "rise F1", "Fall-F1": "fall F1", "DFT-Pearson": "DFT-Pearson",
            "Spec-Conv": "스펙트럼 수렴(낮을수록 좋음)", "Dom-Freq-Err": "주 주파수 오차(낮을수록 좋음)"}
    mk = ["o-", "s-", "^-", "D-", "v--", "x--"]
    cl = [ACC, WARM, GREEN, GREY, "#7a4fa0", INK]
    for j, k in enumerate(keys):
        vals = np.array([x3[str(r)][j] for r in rs])
        rel = vals / vals[0]
        ax.plot(rs, rel, mk[j], color=cl[j], ms=4, label=labs[k])
    ax.axhline(1.0, color=GREY, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(rs, ["10%", "20%", "50%", "100%"], fontsize=7.6)
    ax.minorticks_off()
    ax.set_ylim(0.70, 1.12)
    ax.set_ylabel("10% 값에 대한 비", fontsize=7.6)
    ax.set_xlabel("학습 데이터 비율 (EgoTac-i, OpenTouch)", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.3, frameon=False, loc="lower left", ncol=2)
    ax.set_title("(b) 표 X3: 단조인 것은 rise F1 하나", fontsize=8.2, loc="left")
    clean(ax)
    ax = axs[2]
    t5 = REC["tables"]["table5"]
    n = [1, 4, 6]
    ax.plot(n, [t5[str(k)][2] for k in n], "o-", color=ACC, label="표 5 F1 (1, 4, 6개 원천)")
    ax.plot(n, [t5[str(k)][0] for k in n], "s-", color=WARM, label="표 5 AUROC")
    ax.plot([5], [0.44], "D", color=GREEN, ms=6, label="표 6 접촉 전용 5개 원천 F1 (0.44)")
    ax.plot([5], [0.84], "D", color=GREEN, ms=6, mfc="white", label="표 6 접촉 전용 5개 원천 AUROC (0.84)")
    for k in n:
        ax.text(k - 0.12, t5[str(k)][2] + 0.035, f"{t5[str(k)][2]:.3f}", fontsize=7, ha="right")
    ax.set_xticks([1, 2, 3, 4, 5, 6], ["1", "2", "3", "4", "5", "6"], fontsize=7.6)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("학습 원천 수 ('1'은 EgoTac-SC만, '4'의 구성은 논문에 없음)", fontsize=7.2)
    ax.set_ylabel("OAKINK2 접촉 지표", fontsize=7.6)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.4, frameon=False, loc="lower right")
    ax.set_title("(c) 표 5·6: 데이터 다양성", fontsize=8.2, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.15)
    save(fig, "own_scaling")


# ------------------------------------------------------------------ 5. 힘 동역학 지표의 기준
def plot_dynamics_metrics():
    t1 = T13["T1_force_dynamics_metrics"]
    res = t1["results"]["noise=0.02|eta=0.0001"]["mean"]
    preds = ["oracle_clean", "smooth_lag_gain", "contact_onoff", "constant", "other_episode", "uniform_noise", "ramp_up"]
    plabs = ["정답 궤적(잡음 없음)", "정답 평활+지연+0.7배", "접촉 켜짐/꺼짐만", "상수", "다른 편의 정답", "균등 잡음", "증가 직선"]
    mets = [("cos", "force-cosine", 0.777), ("rise", "rise F1", 0.403), ("fall", "fall F1", 0.403), ("dft", "DFT-Pearson", 0.756)]
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.2), dpi=170, gridspec_kw=dict(width_ratios=[1.6, 1.0], wspace=0.28))
    ax = axs[0]
    x = np.arange(len(mets))
    cols = [ACC, SOFT, GREEN, GREY, WARM, LIGHT, "#7a4fa0"]
    wdt = 0.11
    for j, (p, c) in enumerate(zip(preds, cols)):
        ax.bar(x + (j - 3) * wdt, [res[p][m] for m, _, _ in mets], width=wdt * 0.95, color=c, label=plabs[j])
    for i, (_, _, pv) in enumerate(mets):
        ax.plot([i - 0.42, i + 0.42], [pv, pv], color=INK, lw=1.4)
        ax.text(i + 0.43, pv, f"논문 {pv:.3f}", fontsize=6.6, va="center")
    ax.set_xticks(x, [lab for _, lab, _ in mets], fontsize=7.6)
    ax.set_xlim(-0.55, 3.95)
    ax.set_ylim(-0.05, 1.15)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylabel("합성 편 96개 평균 x 시드 5개", fontsize=7.4)
    ax.legend(fontsize=6.4, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("(a) 센서 잡음 0.02, 사건 문턱 1e-4 (논문 식 28-35)", fontsize=8.2, loc="left")
    clean(ax)
    ax = axs[1]
    noises = t1["noises"]
    for p, lab, c, mk in (("oracle_clean", "정답 궤적(잡음 없음)", ACC, "o-"), ("other_episode", "다른 편의 정답", WARM, "s-"),
                          ("uniform_noise", "균등 잡음", GREY, "^-")):
        ax.plot(noises, [t1["results"][f"noise={n}|eta=0.0001"]["mean"][p]["rise"] for n in noises], mk, color=c, ms=4, label=lab)
    rate = [t1["results"][f"noise={n}|eta=0.0001"]["gt_event_rate_rise_fall"][0] for n in noises]
    ax.plot(noises, rate, ":", color=INK, label="정답의 오름 사건 비율")
    ax.axhline(0.403, color=INK, lw=1.0, ls="--")
    ax.text(0.031, 0.43, "논문 0.403", fontsize=6.8)
    ax.set_xlabel("정답에 섞인 센서 잡음 SD (정규화 단위)", fontsize=7.6)
    ax.set_ylabel("rise F1 (문턱 1e-4)", fontsize=7.6)
    ax.set_ylim(0, 1.08)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.6, frameon=False, loc="upper right")
    ax.set_title("(b) 정답 잡음이 문턱보다 크면 우연 수준이 0.4 근처", fontsize=8.2, loc="left")
    clean(ax)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.12)
    save(fig, "own_dynamics_metrics")


# ------------------------------------------------------------------ 6. 혼합 감독 토이
def plot_mixed_toy():
    s = T2["summary"]
    conds = list(s)
    labs = ["A 장갑만", "B 맨손 접촉만", "C 혼합", "D 혼합, Lcons 없음", "E 혼합, Lcons x10", "F 혼합, 넓은 거리 접촉",
            "G F + Lcons x10"]
    mets = [("ood_contact_f1", "맨손 OOD 접촉 F1"), ("ood_force_pearson", "맨손 OOD 힘 궤적 상관"),
            ("ood_phantom_force_rate", "근접(힘 0) 꼭짓점의 힘 예측 비율"), ("ood_false_force_rate_free", "자유 꼭짓점의 힘 예측 비율"),
            ("in_mae_act", "장갑 도메인 안 MAE_act")]
    fig, axs = plt.subplots(1, len(mets), figsize=(13.2, 4.1), dpi=170, gridspec_kw=dict(wspace=0.5))
    cols = [ACC, GREY, GREEN, LIGHT, WARM, SOFT, "#7a4fa0"]
    for ax, (k, t) in zip(axs, mets):
        y = np.arange(len(conds))[::-1]
        mu = [s[c][k]["mean"] for c in conds]
        sd = [s[c][k]["sd"] for c in conds]
        ax.barh(y, mu, xerr=sd, color=cols, height=0.65, error_kw=dict(lw=0.8, capsize=2))
        ax.set_title(t, fontsize=7.6, loc="left")
        ax.tick_params(axis="x", labelsize=6.8)
        if ax is axs[0]:
            ax.set_yticks(y, labs, fontsize=7.0)
        else:
            ax.set_yticks(y, [""] * len(y))
        ax.set_xlim(0, max(m + d for m, d in zip(mu, sd)) * 1.18)
        clean(ax)
    fig.text(0.01, 0.015, "합성 토이 T2 (시드 5개 평균, 선은 SD). 생성 분포는 우리가 정함. 근접 = 물체와 문턱 거리 안이지만 힘이 없는 상태.",
             fontsize=7.0, color=GREY)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.9, bottom=0.12)
    save(fig, "own_mixed_toy")


def main():
    plot_corpus_split()
    plot_split_toy()
    plot_ood_contact()
    plot_scaling()
    plot_dynamics_metrics()
    plot_mixed_toy()
    for p in sorted(FIG.glob("own_*.png")):
        print("wrote", p.relative_to(ROOT))
    bad = [x for x in LAYOUT_OK if x[1] or x[2]]
    print("layout problems:", bad if bad else 0)


if __name__ == "__main__":
    main()
