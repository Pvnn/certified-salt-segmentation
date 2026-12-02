"""Paired bootstrap differences for the post-hoc calibrators. CPU.

Uses the calibrator parameters already fitted on validation by e02 (results/calibration_<set>.json;
nothing is refitted) and the cached test probabilities. For each regime (single model = first
member, MC-dropout mean, ensemble) and calibrator (temperature, Platt, vector), the change in
class-1 ECE and in band ECE (pixels within 5 px of the true boundary) relative to the
uncalibrated probabilities, with a 95% percentile interval from 2000 paired bootstrap
resamples of test images (the same images for both). The point values are checked against
e02 (Table S1). Output: results/calibrator_paired_<set>.json
"""
import json
import os
import sys

import numpy as np

from common import RESULTS_DIR, bin_stats, boundary_band, cache_dir, cached_members, ece_from_stats, logit, \
    result_file, sigmoid, write_json
from e02_calibration import apply

SET = sys.argv[1] if len(sys.argv) > 1 else 'v2_mtl_long'
N_BOOT, SEED = 2000, 52


def probs():
    cd = cache_dir(SET)
    members = cached_members(SET)
    y = np.load(os.path.join(cd, 'test_mask.npy')) > 0
    z_mc = np.load(os.path.join(cd, 'test_z_mc.npy'), mmap_mode='r')
    p_mc = np.concatenate([sigmoid(np.asarray(z_mc[s:s + 25], np.float32)).mean(1) for s in range(0, len(z_mc), 25)])
    p = {'deterministic': sigmoid(np.load(os.path.join(cd, f'test_z_det_{members[0]}.npy')).astype(np.float64)),
         'mc_dropout': p_mc.astype(np.float64),
         'ensemble': np.mean([sigmoid(np.load(os.path.join(cd, f'test_z_det_{m}.npy')).astype(np.float64))
                              for m in members], 0)}
    return y, p


def stats(p, y, band):
    full = np.stack([bin_stats(pi.ravel(), yi.ravel().astype(float)) for pi, yi in zip(p, y)])
    bnd = np.stack([bin_stats(pi[bi], yi[bi].astype(float)) for pi, yi, bi in zip(p, y, band)])
    return full, bnd


def main():
    cal = json.load(open(os.path.join(RESULTS_DIR, result_file('calibration', SET))))['regimes']
    y, P = probs()
    band = np.stack([boundary_band(m) for m in y])
    rng = np.random.default_rng(SEED)
    n = len(y)
    idx = rng.integers(0, n, (N_BOOT, n))
    out = {'set': SET, 'n_boot': N_BOOT, 'regimes': {}}
    for regime, p in P.items():
        base_f, base_b = stats(p, y, band)
        e0, b0 = ece_from_stats(base_f.sum(0)), ece_from_stats(base_b.sum(0))
        res = {'uncalibrated': {'ece_pct': 100 * e0, 'band_ece_pct': 100 * b0,
                                'e02_ece_pct': cal[regime]['uncalibrated']['ece_class1_pct']}}
        z = logit(p.ravel())
        for name, c in cal[regime]['calibrators'].items():
            q = apply(name, np.array(c['theta']), z, p.ravel()).reshape(p.shape)
            qf, qb = stats(q, y, band)
            d_e = np.array([100 * (ece_from_stats(qf[i].sum(0)) - ece_from_stats(base_f[i].sum(0))) for i in idx])
            d_b = np.array([100 * (ece_from_stats(qb[i].sum(0)) - ece_from_stats(base_b[i].sum(0))) for i in idx])
            pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            res[name] = {'ece_pct': 100 * ece_from_stats(qf.sum(0)), 'e02_ece_pct': c['test']['ece_class1_pct'],
                         'band_ece_pct': 100 * ece_from_stats(qb.sum(0)),
                         'delta_ece_pct': 100 * (ece_from_stats(qf.sum(0)) - e0), 'delta_ece_ci95': pct(d_e),
                         'delta_band_ece_pct': 100 * (ece_from_stats(qb.sum(0)) - b0), 'delta_band_ece_ci95': pct(d_b)}
            r = res[name]
            print(f"{regime:13s} {name:11s} ECE {r['ece_pct']:.2f} (e02 {r['e02_ece_pct']:.2f}) "
                  f"dECE {r['delta_ece_pct']:+.2f} [{r['delta_ece_ci95'][0]:+.2f}, {r['delta_ece_ci95'][1]:+.2f}] | "
                  f"band {r['band_ece_pct']:.2f} dband {r['delta_band_ece_pct']:+.2f} "
                  f"[{r['delta_band_ece_ci95'][0]:+.2f}, {r['delta_band_ece_ci95'][1]:+.2f}]", flush=True)
        out['regimes'][regime] = res
        print(regime, 'uncalibrated ECE', round(100 * e0, 2), '(e02', round(res['uncalibrated']['e02_ece_pct'], 2), ') band',
              round(100 * b0, 2), flush=True)
    out['definitions'] = __doc__
    write_json(out, result_file('calibrator_paired', SET))


if __name__ == '__main__':
    main()
