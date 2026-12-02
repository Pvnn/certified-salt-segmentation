"""Partial shift with the final monitor.

Batches of n = 50 test tiles in which a share f = 0.1, 0.2, 0.3, 0.5 of the tiles carries the
perturbation and the rest are the same kind of clean test tiles (each image appears once per batch),
tested with the MMD monitor of e42 (seven standardized statistics, Gaussian kernel with median
bandwidth fitted on the reference, 200 permutations, alarm if p < 0.01). Per-tile statistics from
the e35 cache; missed salt of each mixture and its verdict are taken from e35 (same mixtures).
CPU only.
"""
import argparse
import json
import os
import time

import numpy as np

from common import RESULTS_DIR, cache_dir, provenance, result_file, write_json
from e42_mmd_monitor_final import MMD7, N, LEVEL, load, matrix, wilson

FRACTIONS = (0.1, 0.2, 0.3, 0.5)
SEED = 46


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--batches', type=int, default=500)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    B = 10 if args.smoke else args.batches
    rng = np.random.default_rng(SEED)
    conds = load(os.path.join(cache_dir(args.set), 'monitor_extended_stats.npz'))
    ref = matrix(conds.pop('reference (validation)'))
    clean = matrix(conds['clean TGS test'])
    e35 = {r['label']: r for r in json.load(open(os.path.join(RESULTS_DIR, result_file('monitor_extended', args.set))))['conditions']}
    mmd = MMD7(ref)
    n_t = len(clean)
    out = {'set': args.set, 'n': N, 'level': LEVEL, 'batches': B, 'fractions': FRACTIONS, 'conditions': []}
    t0 = time.time()
    for name, c in conds.items():
        if name in ('clean TGS test', 'F3 (all tiles)') or 'mixed' not in e35.get(name, {}):
            continue
        X = np.r_[matrix(c), clean]                    # rows 0..n_t-1 perturbed, n_t..2n_t-1 clean (same images)
        Kfull = mmd.kernel(X)
        row = {'label': name, 'verdict_full': e35[name]['verdict'], 'mixed': {}}
        for f in FRACTIONS:
            m, hits = int(round(f * N)), 0
            for _ in range(B):
                i = rng.choice(n_t, N, replace=False)
                hits += mmd.pvalue(Kfull, np.r_[i[:m], n_t + i[m:]], rng)[0] < LEVEL
            mx = e35[name]['mixed'][str(f)]
            row['mixed'][str(f)] = {'alarm_rate': hits / B, 'alarm_ci95': wilson(hits, B),
                                    'ks_alarm_rate': mx['alarm_rate'], 'missed_salt': mx['missed_salt'],
                                    'missed_ci95': mx['missed_ci95'], 'verdict': mx['verdict']}
        out['conditions'].append(row)
        print(f"{name:28s} " + ' '.join(f"f{f}: mmd {v['alarm_rate']:.2f} ks {v['ks_alarm_rate']:.2f} "
                                         f"miss {v['missed_salt']:.3f} {v['verdict'][0]}" for f, v in row['mixed'].items()),
              f"| {time.time() - t0:.0f}s", flush=True)
    out['provenance'] = provenance(__file__, SEED, {'batches': B})
    if not args.smoke:
        write_json(out, result_file('mmd_partial_shift', args.set))


if __name__ == '__main__':
    main()
