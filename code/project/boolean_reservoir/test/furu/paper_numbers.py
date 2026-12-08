"""
Every final-run number in furu's main text, recomputed from the analysis CSVs (analyze_design_choices final).

One row per number or number group: a key, where it stands in the paper (section file:line as of 2026-12-07), and
its value as the paper prints it. Run on two analysis folders to see what a re-run changes:

    python -m project.boolean_reservoir.test.furu.paper_numbers                 # the current analysis
    python -m project.boolean_reservoir.test.furu.paper_numbers OLD_DIR NEW_DIR # side by side, changed rows marked

Rounding follows the paper: accuracies and differences in % with the decimals the paper uses, k in grid steps.
Numbers that come from the floors, the grid or the method (not the final run) are not here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from project.boolean_reservoir.test.furu.analyze_design_choices import RUNS

DEFAULT = RUNS['final']['out']
FS, SU = 'final-state', 'summed'


def pct(x, nd=0) -> str:
    return f'{100 * x:.{nd}f}'


def rng(lo, hi, f=pct, **kw) -> str:
    a, b = f(lo, **kw), f(hi, **kw)
    return a if a == b else f'{a}--{b}'


def k(x) -> str:
    return f'{x:g}'


def numbers(d: Path) -> list[tuple[str, str, str]]:
    r = lambda name: pd.read_csv(d / f'{name}.csv')
    task = lambda t: t.str.split('_').str[0]
    wd = lambda t: t.str.extract(r'_w(\d)_d(\d+)').astype(int).set_axis(['w', 'd'], axis=1)
    out = []
    add = lambda key, where, val: out.append((key, where, val))

    # ── results 3.1: accuracy, fan-out and injection (fanout.csv: the best design per level, chosen on the pilot) ──
    fo = r('fanout')
    fo = fo.join(wd(fo['target'])).assign(task=task(fo['target']))
    best = fo.loc[fo.groupby(['readout', 'target'])['acc_peak'].idxmax()]          # best over injection
    gain = best['acc_peak'] - best['floor']
    hard = (best['readout'] == FS) & (best['task'] == 'parity') & (best['d'] == 10)
    add('above floor, all but FS parity d10', 'results:13', rng(gain[~hard].min(), gain[~hard].max()))
    add('above floor, FS parity d10', 'results:13', rng(gain[hard].min(), gain[hard].max()))
    dr = r('drive')
    dr = dr.join(wd(dr['target'])).assign(task=task(dr['target']))
    bdr = dr.groupby(['readout', 'target', 'task', 'w', 'd', 'I_redundancy'], as_index=False)['acc'].max()  # over injection

    def peak(ro, t, w, dd):
        x = best[(best.readout == ro) & (best.task == t) & (best.w == w) & (best.d == dd)].iloc[0]
        return f"r {x.r_peak}, {pct(x.acc_peak)}"

    for ro, t, dd in [(FS, 'density', 5), (FS, 'density', 10), (FS, 'parity', 5), (SU, 'parity', 5)]:
        add(f'w5 {ro} {t} d{dd}: best r, acc', 'results:13', peak(ro, t, 5, dd))
    x = best[(best.readout == SU) & (best.task == 'density') & (best.w == 5)]
    add('w5 summed majority: best r, acc', 'results:13', f"r {sorted(set(x.r_peak))}, {rng(x.acc_peak.min(), x.acc_peak.max())}")
    x = bdr[(bdr.readout == FS) & (bdr.task == 'parity') & (bdr.w == 5) & (bdr.d == 5) & (bdr.I_redundancy < 64)]
    add('w5 FS parity d5: max below r 64', 'results:13', pct(x.acc.max()))
    for ro in (FS, SU):
        x = bdr[(bdr.readout == ro) & (bdr.task == 'parity') & (bdr.w == 5) & (bdr.d == 10)]
        add(f'w5 {ro} parity d10: range over r', 'results:13', rng(x.acc.min(), x.acc.max()))
    x = bdr[(bdr.readout == FS) & (bdr.task == 'parity') & (bdr.d == 10)]
    add('FS parity d10, both w: range over r', 'discussion:9 (paper has 57, a test value)', rng(x.acc.min(), x.acc.max()))
    m = best[best.task == 'density']
    at512 = bdr[bdr.I_redundancy == 512].set_index(['readout', 'target'])['acc']
    drop = m.set_index(['readout', 'target'])['acc_peak'] - at512.reindex(m.set_index(['readout', 'target']).index)
    add('majority drop, best r to r 512', 'results:13', rng(drop.min(), drop.max()))
    w3, w5 = (best[best.w == w].set_index(['readout', 'task', 'd'])['r_peak'] for w in (3, 5))
    diff = w3[w3 != w5.reindex(w3.index)]
    add('w3: best r unlike w5', 'results:13', '; '.join(f'{a} {b} d{c}: r {v} (w5 r {w5[(a, b, c)]})' for (a, b, c), v in diff.items()) or 'none')
    x = best[best.w == 3]
    add('w3: max majority, max parity', 'results:13',
        f"{pct(x[x.task == 'density'].acc_peak.max())}, {pct(x[x.task == 'parity'].acc_peak.max())}")
    p = fo.pivot_table(index=['readout', 'task', 'w', 'd'], columns='I_perturbation', values='acc_peak')
    ox = (p['override'] - p['xor']).reset_index(name='ox')
    q = lambda ro, t: ox[(ox.readout == ro) & (ox.task == t)]
    x = q(FS, 'density'); add('FS majority: override - xor', 'results:15', rng(x.ox.min(), x.ox.max()))
    x = q(FS, 'parity'); ex3 = (x.w == 3) & (x.d == 5)                   # D291: xor on 3 of 4, w3 d5 the exception
    add('FS parity: xor - override, all but w3 d5', 'results:15', rng(-x[~ex3].ox.max(), -x[~ex3].ox.min()))
    add('FS parity w3 d5: |override - xor|', 'results:15', pct(x[ex3].ox.abs().max()))
    x = q(SU, 'density'); add('summed majority: override - xor', 'results:15', rng(x.ox.min(), x.ox.max()))
    x = q(SU, 'parity'); add('summed parity: max |override - xor|', 'results:15', pct(x.ox.abs().max()))

    # ── results 3.2: the optimal connectivity ──
    kb = r('k_by_drive')
    kv = lambda ro, s, rr: kb[(kb.readout == ro) & (kb.series == s) & (kb.I_redundancy == rr)].iloc[0]
    add('majority k*: r 4 / r 512 FS / r 512 summed', 'results:19, abstract, conclusion',
        f"{k(kv(FS, 'density', 4).k)}, {k(kv(SU, 'density', 4).k)} / {k(kv(FS, 'density', 512).k)} / {k(kv(SU, 'density', 512).k)}")
    bo = r('k_boot')
    x = bo[(bo.task == 'density') & (bo.I_redundancy >= 4)]
    add('majority k* 95% interval: widest', 'results:19', k((x.k_hi - x.k_lo).max()))
    maj = kb[(kb.series == 'density')]
    lf = lambda rr: maj[maj.I_redundancy.isin(rr)].loss_fixed
    add('majority: k=2 below k*, r 4', 'results:19, conclusion', rng(lf([4]).min(), lf([4]).max(), nd=1))
    add('majority: k=2 below k*, r 16', 'results:19', rng(lf([16]).min(), lf([16]).max(), nd=1))
    add('majority: k=2 below k*, r >= 64 (max)', 'results:19', pct(lf([64, 256, 512]).max(), 1))
    # D293: "parity's k* equals the majority task's from fan-out 16 up" is cut (results:30 tests the task per variant)
    bk = r('best_k')
    x = bk[(task(bk.target) == 'parity') & (bk.I_redundancy == 4)]
    add('r 4 parity: curve peaks above chance (max)', 'results:19', pct(x.peak.max() - 0.5, 1))
    x = kb[(kb.series == 'parity') & (kb.I_redundancy == 4)]
    add('r 4 parity: band (k within 1% of max)', 'results:19, Fig 2 caption', '; '.join(f'{a} {k(b)}--{k(c)}' for a, b, c in zip(x.readout, x.k_lo, x.k_hi)))
    lo = r('k_by_drive_low')
    x = lo[lo.series != 'delta']
    add('r 1: band lower ends, upper end', 'Fig 2 caption', f"{rng(x.k_lo.min(), x.k_lo.max(), f=k)} to {k(x.k_hi.max())}")
    dk = kb[kb.series == 'delta'].set_index(['readout', 'I_redundancy']).k
    add('k_delta FS: r 4 -> r 512', 'results:28', f'{k(dk[(FS, 4)])} -> {k(dk[(FS, 512)])}')
    add('k_delta summed: r 4 -> r 512', 'results:28', f'{k(dk[(SU, 4)])} -> {k(dk[(SU, 512)])}')
    kl = r('k_loss')
    x = kl[(kl.readout == FS) & (kl.I_redundancy >= 4)]
    add('FS: k_delta below k* (max, mean over variants)', 'results:28', pct(x.loss_delta_mean.max(), 1))
    rr = x[x.I_redundancy.isin([4, 16])]
    add('FS: k_delta beats k=2 at r 4 and 16', 'results:28, discussion:7', str(bool((rr.loss_delta_mean < rr.loss_fixed_mean).all())))
    x = kl[(kl.readout == SU) & (kl.task == 'density') & (kl.I_redundancy == 4)].iloc[0]
    add('summed majority r 4: k_delta / k=2 below k*', 'results:28, discussion:7', f'{pct(x.loss_delta_mean, 1)} / {pct(x.loss_fixed_mean, 1)}')
    x = kl[(kl.readout == SU) & (kl.I_redundancy >= 16)]
    add('summed r >= 16: both below k* (max)', 'results:28, discussion:7', pct(max(x.loss_delta_mean.max(), x.loss_fixed_mean.max()), 1))

    kt, ks = r('k_task'), r('k_task_summary').set_index('comparison')
    for c, lab in [('parity - density', 'task'), ('d10 - d5', 'delay')]:
        s = ks.loc[c]
        add(f'{lab} pairs: same of kept (excluded)', 'results:30', f'{int(s.same)} of {int(s.pairs)} ({int(s.excluded)})')
    add('delay pairs: longer delay lowers k* (count)', 'results:30', str(int(ks.loc['d10 - d5'].down)))
    kk = kt[~kt.undetermined]
    big = kk[kk['diff'].abs() > 0.25]                                    # D290: more than one grid step
    add('pairs > one grid step: worse variant at most', 'results:30',
        f"{pct(big[['acc_a', 'acc_b']].min(axis=1).max())} ({len(big)} pairs)")
    ex = kt[kt.undetermined]
    add('excluded variant: accuracy (max)', 'results:30', pct(ex[['acc_a', 'acc_b']].min(axis=1).max()))

    sr = r('k_shift_range')
    x = sr[(sr.I_redundancy >= 4) & sr.factor.isin(['I_perturbation', 'I_ticks', 'R_init'])]
    add('injection/ticks/init: k* within one step', 'results:32', f'{int((x.range <= 0.25).sum())} of {len(x)}')
    sh = r('k_shift')
    x = sh[(sh.factor == 'R_self_loops') & (sh.I_redundancy >= 4)].pivot_table(
        index=['readout', 'task', 'I_redundancy'], columns='level', values='k_best')
    x.columns = x.columns.astype(float)
    up = x[1.0] - x[0.0]
    add('self-loops s 0 -> 1: k* rises (count, by)', 'results:32, discussion:3', f'{int((up > 0).sum())} of {len(up)}, {rng(up.min(), up.max(), f=k)}')
    ps = r('peaks_s').set_index('R_self_loops').loc[1.0]
    add('s=1: k_delta / k=2 within 0.5 of k*', 'results:32', f'{pct(ps.near_delta)} / {pct(ps.near_fixed)}')

    wk = r('wiring_k')
    add('wiring: same k* / within 1 (of 96)', 'results:34', f'{pct(wk.same.mean())} / {pct(wk.within_1.mean())}')
    ws = r('wiring_best_summary')
    a = ws[ws.readout == 'all'].set_index('I_redundancy')
    pos = a[a.mean_lo > 0]
    add('wiring: homogeneous never worse (min mean)', 'results:34', pct(a['mean'].min(), 1))
    add('wiring: interval above 0 at r (mean)', 'results:34', ', '.join(f'{i} ({pct(v, 1)})' for i, v in pos['mean'].items()))

    # ── Table 2 and results 3.3 ──
    tw, sl = r('twins_summary'), r('self_loops_summary')
    cols = [(FS, 'density'), (FS, 'parity'), (SU, 'density'), (SU, 'parity')]

    def row(t, f, lev):
        y = t[(t.factor == f) & (t.level.astype(str) == lev)].set_index(['readout', 'task'])
        return ' | '.join(f'{y.loc[c, "median"]:+.1f} [{y.loc[c, "q25"]:+.1f}, {y.loc[c, "q75"]:+.1f}]' for c in cols)

    add('Table 2: ticks 2', 'results:46-47', row(tw, 'I_ticks', '2'))
    add('Table 2: self-loops 0.1', 'results:48-49', row(sl, 'R_self_loops', '0.1'))
    add('Table 2: self-loops 1.0', 'results:50-51', row(sl, 'R_self_loops', '1.0'))
    x = tw[tw.factor == 'I_ticks']['median']
    add('second tick lowers accuracy by', 'results:58', rng(-x.max() / 100, -x.min() / 100))
    x = sl[sl.level == 0.1]['median']
    add('s=0.1: largest median decrease', 'results:58', f'{-x.min():.1f}')
    be = r('beta_op')
    be = be[be.factor == 'R_self_loops'].pivot_table(index=['readout', 'task'], columns='level', values='ame')
    be.columns = be.columns.astype(float)
    add('Beta: s=1 below s=0.1 on every readout x task', 'results:58', str(bool((be[1.0] < be[0.1]).all())))
    x = tw[tw.factor == 'R_init']['median'].abs()
    add('initialization: largest |median|', 'results:58', f'{x.max():.1f}')

    ds = r('draw_share')
    ds = ds.join(wd(ds['target'])).assign(task=task(ds['target']))
    for t in ('density', 'parity'):
        x = ds[ds.task == t].share
        add(f'between-reservoir share, {t}', 'results:60', rng(x.min(), x.max()))
    x = ds[(ds.readout == FS) & (ds.task == 'parity') & (ds.d == 10)].share
    add('between-reservoir share, FS parity d10', 'results:60', rng(x.min(), x.max()))
    dw = r('draws')
    add('best of 20 over the median reservoir', 'results:60', rng(dw.top_gain.min(), dw.top_gain.max()))
    pf = r('perfect')
    add('100% reached on every variant; test min', 'results:60',
        f"{bool((pf.variants == 4).all() and len(pf) == 4)}; {pct(pf.test_min.min(), 2)}")
    x = pf[pf.task == 'parity']
    add('parity: median design accuracy where a reservoir hits 100%', 'results:60, discussion:11', rng(x.design_acc_median.min(), x.design_acc_median.max()))
    return out


def main(argv: list[str]) -> None:
    dirs = [Path(a) for a in argv] or [DEFAULT]
    cols = [numbers(d) for d in dirs]
    rows = [[k, w, *[c[i][2] for c in cols]] for i, (k, w, _) in enumerate(cols[0])]
    names = ['key', 'where', *[d.name for d in dirs]]
    if len(dirs) == 2:
        names.append('changed')
        rows = [[*x, '*' if x[2] != x[3] else ''] for x in rows]
    with pd.option_context('display.width', 300, 'display.max_colwidth', 120, 'display.max_rows', 500):
        print(pd.DataFrame(rows, columns=names).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:])
