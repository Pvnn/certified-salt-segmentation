"""Boundary-aware post-hoc calibration. CPU only, from the cache.

A global calibrator applies one map to every pixel, but miscalibration concentrates at the
salt boundary. Here the calibrator depends on the distance to the model's OWN predicted
boundary (available at test time, no labels needed):
  groups   distance d (px) of each pixel to the boundary of the thresholded prediction,
           bins [0,2), [2,5), [5,10), [10,20), [20,inf), plus a group for images whose
           prediction has no boundary (empty or full)
  global_ts       one temperature (the e02 baseline)
  local_ts        one temperature per group                      (6 parameters)
  local_platt     sigmoid(a_g z + b_g) per group                 (12 parameters)
All fit by NLL on validation (e02.fit, L-BFGS-B, 5 restarts), reported on test.
Metrics: class-1 ECE, NLL, Brier; ECE and NLL in the 5-px ground-truth boundary band;
ECE per predicted-distance group. Paired image bootstrap (B resamples) of the change in
global and band ECE relative to global_ts.
"""
import argparse

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import find_boundaries

from common import (bin_stats, boundary_band, brier, cached_members, ece_from_stats, logit, nll, provenance,
                    result_file, seed_everything, write_json)
from e02_calibration import apply, fit, load

BINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, np.inf)]
GROUP_NAMES = [f'[{lo},{hi})' for lo, hi in BINS] + ['no predicted boundary']


def groups_from_prediction(p):
    """Group index per pixel from the distance to the predicted boundary."""
    g = np.empty(p.shape, np.int8)
    for i, pi in enumerate(p >= 0.5):
        if not pi.any() or pi.all():
            g[i] = len(BINS)
            continue
        d = distance_transform_edt(~find_boundaries(pi, mode='inner'))
        g[i] = np.digitize(d, [hi for _, hi in BINS[:-1]])
    return g


def fit_calibrator(kind, z, p, y, g, rng, restarts):
    if kind == 'global_ts':
        return {'all': fit('temperature', z, p, y, restarts, rng)[0]}
    name = 'temperature' if kind == 'local_ts' else 'platt'
    return {k: fit(name, z[g == k], p[g == k], y[g == k], restarts, rng)[0] for k in np.unique(g)}


def apply_calibrator(kind, params, z, p, g):
    if kind == 'global_ts':
        return apply('temperature', params['all'], z, p)
    name = 'temperature' if kind == 'local_ts' else 'platt'
    out = np.empty_like(p)
    for k, theta in params.items():
        sel = g == k
        out[sel] = apply(name, theta, z[sel], p[sel])
    return out


def ece(p, y):
    return 100 * ece_from_stats(bin_stats(p, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--restarts', type=int, default=5)
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    y_val, p_val, _, _ = load('val', args.set)
    y_test, p_test, _, _ = load('test', args.set)
    band = np.stack([boundary_band(m) for m in y_test])
    kinds = ('uncalibrated', 'global_ts', 'local_ts', 'local_platt')
    out = {'set': args.set, 'members': cached_members(args.set), 'groups': GROUP_NAMES, 'regimes': {}}

    for regime in p_val:
        pv, pt = p_val[regime], p_test[regime]
        gv, gt = groups_from_prediction(pv), groups_from_prediction(pt)
        zv, zt = logit(pv), logit(pt)
        yv, yt = y_val.astype(np.float64), y_test.astype(np.float64)
        calibrated, params_out = {'uncalibrated': pt}, {}
        for kind in kinds[1:]:
            params = fit_calibrator(kind, zv.ravel(), pv.ravel(), yv.ravel(), gv.ravel(), rng, args.restarts)
            calibrated[kind] = apply_calibrator(kind, params, zt.ravel(), pt.ravel(), gt.ravel()).reshape(pt.shape)
            params_out[kind] = {GROUP_NAMES[k] if k != 'all' else 'all': np.asarray(v).tolist()
                                for k, v in params.items()}

        block = {'group_pixel_share_test': [float((gt == k).mean()) for k in range(len(GROUP_NAMES))],
                 'params': params_out, 'test': {}}
        for kind in kinds:
            q = calibrated[kind]
            block['test'][kind] = {
                'ece_pct': ece(q.ravel(), yt.ravel()), 'nll': nll(q.ravel(), yt.ravel()), 'brier': brier(q.ravel(), yt.ravel()),
                'band_ece_pct': ece(q[band], yt[band]), 'band_nll': nll(q[band], yt[band]),
                'ece_by_group_pct': [ece(q[gt == k], yt[gt == k]) if (gt == k).any() else None
                                     for k in range(len(GROUP_NAMES))]}

        # paired image bootstrap of local - global_ts
        def per_image(q, mask=None):
            return np.stack([bin_stats(qi[mi] if mask is not None else qi.ravel(),
                                       yi[mi] if mask is not None else yi.ravel())
                             for qi, yi, mi in zip(q, yt, band if mask is not None else [None] * len(q))])
        base_all, base_band = per_image(calibrated['global_ts']), per_image(calibrated['global_ts'], band)
        block['paired_bootstrap_vs_global_ts'] = {}
        for kind in ('local_ts', 'local_platt'):
            s_all, s_band = per_image(calibrated[kind]), per_image(calibrated[kind], band)
            d_all, d_band = [], []
            n = len(yt)
            for _ in range(args.n_boot):
                i = rng.integers(0, n, n)
                d_all.append(100 * (ece_from_stats(s_all[i].sum(0)) - ece_from_stats(base_all[i].sum(0))))
                d_band.append(100 * (ece_from_stats(s_band[i].sum(0)) - ece_from_stats(base_band[i].sum(0))))
            ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
            block['paired_bootstrap_vs_global_ts'][kind] = {
                'delta_ece_pct': block['test'][kind]['ece_pct'] - block['test']['global_ts']['ece_pct'],
                'delta_ece_ci95': ci(d_all),
                'delta_band_ece_pct': block['test'][kind]['band_ece_pct'] - block['test']['global_ts']['band_ece_pct'],
                'delta_band_ece_ci95': ci(d_band)}
        out['regimes'][regime] = block

        print(f'== {args.set} {regime}')
        for kind in kinds:
            t = block['test'][kind]
            print(f"  {kind:12s} ECE {t['ece_pct']:.2f}  NLL {t['nll']:.4f}  band ECE {t['band_ece_pct']:.2f}  "
                  f"band NLL {t['band_nll']:.3f}  by group {[None if v is None else round(v, 1) for v in t['ece_by_group_pct']]}")
        for kind, b in block['paired_bootstrap_vs_global_ts'].items():
            print(f"  {kind:12s} vs global_ts: dECE {b['delta_ece_pct']:+.2f} {np.round(b['delta_ece_ci95'], 2)}  "
                  f"dBand {b['delta_band_ece_pct']:+.2f} {np.round(b['delta_band_ece_ci95'], 2)}")
        print('  local_ts T by group', {k: round(v[0], 2) for k, v in params_out['local_ts'].items()})

    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'restarts': args.restarts, 'n_boot': args.n_boot})
    write_json(out, result_file('boundary_calibration', args.set))


if __name__ == '__main__':
    main()
