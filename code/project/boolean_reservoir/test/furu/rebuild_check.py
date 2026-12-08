"""Rebuild final-run reservoirs from design.yaml and compare their rows with the published tables.

    python -m project.boolean_reservoir.test.furu.rebuild_check OUT_DIR [i:j ...]   # from code/; default: JOBS

Each job (i, j) is rebuilt as the grid ran it (BooleanReservoirJobFactory: the grid's seeds), trained and probed,
then read back through analyze_design_choices.load_tables, so its rows are formed exactly as the published ones.
Exit 0 when every acc and kq row matches; else prints the differences and exits 1.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import project.boolean_reservoir.test.furu.analyze_design_choices as a
from project.boolean_reservoir.code.parameter import load_yaml_config
from project.boolean_reservoir.code.train_model_parallel import BooleanReservoirJobFactory
from project.boolean_reservoir.code.utils.load_save import save_grid_search_results
from project.boolean_reservoir.code.utils.param_utils import generate_param_combinations

CONFIG = a.RUNS['final']['config']
TABLES = a.RUNS['final']['tables']
JOBS = [(3512, 18), (4479, 19), (1867, 3)]   # xor r=64 warm-up; override r=16 ticks 2 zeros; xor r=512 random


def rebuild(i: int, j: int, combos, P):
    job = BooleanReservoirJobFactory(P, combos)(i, j, len(combos), 1, {})
    return job._run()['history']


def main(out: Path, jobs):
    out.mkdir(parents=True, exist_ok=False)
    P = load_yaml_config(CONFIG)
    combos = generate_param_combinations(P)
    params, marks = [], []
    for i, j in jobs:
        t = time.time()
        params.append(rebuild(i, j, combos, P))
        marks.append((i, j))
        print(f'job ({i}, {j}) rebuilt in {time.time() - t:.0f} s', flush=True)
    data = out / 'data.parquet'
    save_grid_search_results(pd.DataFrame({'params': params, 'i': [m[0] for m in marks], 'j': [m[1] for m in marks]}),
                             data)
    acc_new, kq_new = a.load_tables(CONFIG, data, out / 'no_tables')
    acc_pub, kq_pub = pd.read_parquet(TABLES / 'acc.parquet'), pd.read_parquet(TABLES / 'kq.parquet')
    ok = True
    for name, new, pub, keys in (('acc', acc_new, acc_pub, ['i', 'j', 'readout', 'target']),
                                 ('kq', kq_new, kq_pub, ['i', 'j', 'readout', 'setting'])):
        pub = pub.merge(new[['i', 'j']].drop_duplicates(), on=['i', 'j'])
        m = pub.merge(new, on=keys, how='outer', suffixes=('_pub', '_new'), indicator=True)
        unmatched = (m['_merge'] != 'both').sum()
        cols = [c[:-4] for c in m if c.endswith('_pub')]
        diff = {}
        for c in cols:
            x, y = m[f'{c}_pub'], m[f'{c}_new']
            same = (x == y) | (x.isna() & y.isna())
            if not same.all():
                diff[c] = (int((~same).sum()), x[~same].head(3).tolist(), y[~same].head(3).tolist())
        print(f'{name}: {len(m)} rows, {unmatched} unmatched, {len(cols)} columns compared, '
              f'{"identical" if not diff and not unmatched else "DIFFER"}')
        for c, (n, xs, ys) in diff.items():
            print(f'   {c}: {n} rows differ, published {xs} rebuilt {ys}')
        ok &= not diff and not unmatched
    print('REBUILD CHECK', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    jobs = [tuple(map(int, s.split(':'))) for s in sys.argv[2:]] or JOBS
    sys.exit(0 if main(Path(sys.argv[1]), jobs) else 1)
