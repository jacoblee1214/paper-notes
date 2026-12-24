"""직접 그린 그래프 네 장을 report/figures/에 저장한다 (논문 그림을 쓰지 않고 논문·저장소 수치와 toy 결과로 그림).

own_loader.png       : 그림 3(Push-T) 처리량과 저장소 README의 ms/step으로 계산한 배치 크기(모두 64)
own_table1.png       : 표 1 성공률과 LeWorldModel 논문 그림 6·저장소 docs 값, 50회 Wilson 95% 구간
own_table4.png       : 표 4의 FoV별 성공률과 None 행, Holm 보정 Fisher 검정 결과
own_toy_rank.png     : toy에서 평가 에피소드 수·학습 시드 수에 따른 1위 일치율
실행: /opt/anaconda3/bin/python3 analysis/plot_figures.py  (recompute.py, toy_ood_rank.py를 먼저 실행)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / 'analysis'
FIG = ROOT / 'report' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)


def korean_font():
    for name in ['Noto Sans CJK KR', 'Noto Sans KR', 'Apple SD Gothic Neo']:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return 'DejaVu Sans'


plt.rcParams['font.family'] = korean_font()
plt.rcParams['axes.unicode_minus'] = False
INK, ACC, GREY, WARM, LIGHT = '#1b1b1a', '#1f5fae', '#9a9890', '#c0562b', '#b7c6dd'
REC = json.loads((ANA / 'recompute_results.json').read_text(encoding='utf-8'))
TOY = json.loads((ANA / 'toy_ood_rank_results.json').read_text(encoding='utf-8'))


def check_layout(fig, name):
    """글자 상자가 그림 밖으로 나가거나 서로 겹치는지 계산으로 확인한다."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        boxes.append((t.get_text().strip()[:30], t.get_window_extent(r)))
    out = [s for s, b in boxes if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    over = [(a, c) for i, (a, b) in enumerate(boxes) for c, d in boxes[i + 1:]
            if b.x0 < d.x1 - 1 and d.x0 < b.x1 - 1 and b.y0 < d.y1 - 1 and d.y0 < b.y1 - 1]
    print(f'[layout] {name}: 글자 {len(boxes)}개, 밖으로 나감 {len(out)}, 겹침 {len(over)}', out[:3], over[:3])
    return len(out) + len(over)


def finish(fig, ax_list, name):
    for ax in ax_list:
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    n = check_layout(fig, name)
    fig.savefig(FIG / f'{name}.png')
    plt.close(fig)
    return n


def plot_loader():
    rows = [
        ('HDF5 로컬', 1416.1, 1474.0), ('Lance 로컬', 4814.8, 4431.3), ('MP4 로컬', 1330.6, None),
        ('Lance S3', 3183.7, 3253.2), ('HDF5 S3', 9.1, 756.5),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=170)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, a, b) in zip(y, rows):
        ax.barh(yi + 0.18, a, height=0.34, color=ACC)
        ax.text(a * 1.08, yi + 0.18, f'{a:,.0f}', va='center', fontsize=7.5, color=INK)
        if b is not None:
            ax.barh(yi - 0.18, b, height=0.34, color=LIGHT)
            ax.text(b * 1.08, yi - 0.18, f'{b:,.0f}', va='center', fontsize=7.5, color=INK)
    ax.set_xscale('log')
    ax.set_xlim(3, 40000)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    ax.set_xlabel('처리량 (samples/s, 로그 축). 진한 막대: 캐시 없음, 옅은 막대: action·proprio 캐시', fontsize=8.5)
    b = REC['V1_loader']['pusht_implied_batch']
    lo, hi = min(b.values()), max(b.values())
    ax.set_title(f'Push-T 로더 벤치마크: 9개 행 모두 samples/s × ms/step = {lo:.1f}–{hi:.1f} (배치 64, 100단계 한 번)',
                 fontsize=9)
    return finish(fig, [ax], 'own_loader')


def plot_table1():
    v = REC['V2_table1']
    envs = ['Push-T', 'OGB-Cube']
    ms = ['TD-MPC2', 'GCBC', 'LeWM', 'PLDM', 'DINO-WM']
    tab1 = {'Push-T': [12, 75, 94, 78, 92], 'OGB-Cube': [4, 84, 72, 62, 86]}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=170, sharey=True)
    for ax, env in zip(axes, envs):
        x = np.arange(len(ms))
        vals = tab1[env]
        lo, hi = [], []
        for m, val in zip(ms, vals):
            w = v['wilson50'][f'{env}/{m}']
            lo.append(val - w[0] if w else 0)
            hi.append(w[1] - val if w else 0)
        ax.bar(x, vals, width=0.55, color=ACC, yerr=[lo, hi], capsize=2.5, ecolor=GREY,
               label='표 1 (50회 Wilson 95%)')
        for xi, m in zip(x, ms):
            key = f'{env}/{m}'
            if key in v['vs_lewm_fig6']:
                ax.plot(xi, v['vs_lewm_fig6'][key][1], 'D', color=WARM, ms=5)
            if key in v['vs_docs']:
                ax.plot(xi, v['vs_docs'][key][1], '_', color=INK, ms=14, mew=2)
        ax.set_xticks(x, ms, fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_title(env, fontsize=9.5)
    axes[0].set_ylabel('성공률 (%)', fontsize=9)
    axes[0].plot([], [], 'D', color=WARM, ms=5, label='LeWM 논문 그림 6')
    axes[0].plot([], [], '_', color=INK, ms=14, mew=2, label='저장소 docs/baselines.md')
    axes[0].legend(fontsize=7.5, loc='upper left', frameon=False)
    fig.suptitle('표 1과 같은 저자군 자료: 8칸 중 5칸이 LeWM 그림 6과 같고, Push-T GCBC 75는 50회로 나올 수 없는 값',
                 fontsize=9)
    return finish(fig, list(axes), 'own_table1')


def plot_table4():
    v = REC['V4_table4']
    tests = v['fisher_vs_none']
    rows = [t['row'] for t in tests if t['method'] == 'LeWM']
    ms = ['LeWM', 'PLDM', 'DINO-WM']
    none = {'LeWM': 130 / 256, 'PLDM': 130 / 256, 'DINO-WM': 10 / 50}
    ko = {'Color': '색', 'Size': '크기', 'Angle': '각도', 'Position': '위치', 'Shape': '모양', 'Velocity': '속도',
          'Anchor': '목표', 'Agent': '에이전트', 'Block': '블록', 'Canvas': '배경'}
    labels = [' '.join(ko.get(w, w) for w in r.split()) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 4.6), dpi=170, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, m in zip(axes, ms):
        tt = [t for t in tests if t['method'] == m]
        val = np.array([2 * t['k'] for t in tt])
        sig = np.array([t['p_holm'] < 0.05 for t in tt])
        ax.barh(y, val, color=[ACC if s else LIGHT for s in sig], height=0.62)
        ax.axvline(100 * none[m], color=WARM, ls='--', lw=1.2)
        ax.set_title(f'{m} (None {100 * none[m]:.1f}%, Holm 유의 {sig.sum()}/13)', fontsize=8.5)
        ax.set_xlim(0, 60)
        ax.set_xlabel('성공률 (%)', fontsize=8.5)
    axes[0].set_yticks(y, labels, fontsize=8)
    fig.suptitle('표 4: 진한 막대는 None 대비 Holm 보정 Fisher p < 0.05 (칸 50회, None은 LeWM·PLDM 130/256, DINO-WM 10/50 가정)',
                 fontsize=8.5)
    return finish(fig, list(axes), 'own_table4')


def plot_toy():
    res = TOY['results']
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), dpi=170, sharey=True)
    for ax, sigma in zip(axes, [0.0, 0.3]):
        for S, c in zip([1, 3, 5], [WARM, ACC, INK]):
            pts = [(r['n'], r['top1']) for r in res if r['sigma'] == sigma and r['S'] == S]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, 'o-', color=c, ms=3.5, lw=1.4, label=f'학습 시드 {S}개')
        ax.set_xscale('log')
        ax.set_xticks([25, 50, 100, 256, 1000], ['25', '50', '100', '256', '1000'])
        ax.minorticks_off()
        ax.set_xlabel('요인마다 평가 에피소드 수', fontsize=8.5)
        ax.set_title(f'시드 사이 로짓 표준편차 {sigma}', fontsize=9)
        ax.set_ylim(0.4, 1.02)
        ax.axvline(50, color=GREY, ls=':', lw=1)
    axes[0].set_ylabel('1위 방법이 참 1위와 같은 비율', fontsize=8.5)
    axes[0].legend(fontsize=7.5, loc='lower right', frameon=False)
    p = [r for r in res if r['sigma'] == 0.0 and r['S'] == 1 and r['n'] == 50][0]
    fig.suptitle(f'toy: 표 4 값을 참값으로 두면 논문 설정(시드 1, 50회)의 1위 일치율 {p["top1"]:.2f}, '
                 f'시행 {TOY["trials"]}회', fontsize=9)
    return finish(fig, list(axes), 'own_toy_rank')


def main():
    total = plot_loader() + plot_table1() + plot_table4() + plot_toy()
    print('layout issues total:', total)
    for p in sorted(FIG.glob('own_*.png')):
        print('wrote', p.relative_to(ROOT))


if __name__ == '__main__':
    main()
