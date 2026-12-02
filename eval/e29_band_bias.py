"""Why no temperature fixes the boundary: logit size and bias in the boundary band (F7 follow-up). CPU, cache only.

e13 (per-bin calibrators) and e19 (local temperature scaling) leave most of the boundary-band
ECE in place, while the global two-parameter Platt map lowers it (e02). This records the
evidence for the explanation used in the paper:
  logit size   median |z| and share of pixels with |z| < 1, inside and outside the 5-px
               ground-truth boundary band; a temperature cannot move sigma(z / T) far from
               0.5 when z is near 0
  bias         mean predicted probability vs salt share in the band (pixel-pooled), with a
               95% image-bootstrap CI of the difference
  calibrators  global temperature (NLL on val) and Platt sigmoid(a z + b) (NLL on val);
               band mean probability, band ECE, ECE after each; paired image bootstrap of
               Platt minus temperature for ECE and band ECE
Regimes: single model (first member) and ensemble (logit of the mean probability).
Validation fits only; every metric on the test split.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from common import (bin_stats, boundary_band, cache_dir, cached_members, ece_from_stats, logit, provenance,
                    result_file, seed_everything, sigmoid, write_json)


def fit(z, y, platt):
    zt, yt = torch.as_tensor(z.ravel()), torch.as_tensor(y.ravel())

    def f(th):
        a, b = (th[0], th[1]) if platt else (1 / th[0], 0.0)
        return float(F.binary_cross_entropy_with_logits(a * zt + b, yt))
    th = minimize(f, [1.0, 0.0] if platt else [1.0], method='Nelder-Mead', options={'xatol': 1e-6, 'fatol': 1e-9}).x
    return (float(th[0]), float(th[1])) if platt else (float(1 / th[0]), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    members = cached_members(args.set)
    get = lambda split, k: np.load(os.path.join(cache_dir(args.set), f'{split}_{k}.npy'))
    data = {}
    for split in ('val', 'test'):
        zs = [get(split, f'z_det_{m}').astype(np.float32) for m in members]
        y = get(split, 'mask').astype(np.float32)
        data[split] = {'y': y, 'z': {'deterministic': zs[0].reshape(y.shape),
                                     'ensemble': logit(np.mean([sigmoid(z) for z in zs], 0)).astype(np.float32).reshape(y.shape)}}
    yt = data['test']['y']
    band = np.stack([boundary_band(m) for m in yt.astype(np.uint8)])
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    n = len(yt)

    out = {'set': args.set, 'members': members, 'band_pixels_test': int(band.sum()), 'regimes': {}}
    for regime in ('deterministic', 'ensemble'):
        zv, zt = data['val']['z'][regime], data['test']['z'][regime]
        za = np.abs(zt)
        p0 = sigmoid(zt)
        # bias in the band, image bootstrap on pooled pixel sums
        sp = np.array([p0[i][band[i]].sum() for i in range(n)])
        sy = np.array([yt[i][band[i]].sum() for i in range(n)])
        cnt = band.reshape(n, -1).sum(1)
        boot = []
        for _ in range(args.n_boot):
            i = rng.integers(0, n, n)
            boot.append((sp[i].sum() - sy[i].sum()) / cnt[i].sum())
        block = {'logit_size': {'median_abs_z_band': float(np.median(za[band])),
                                'median_abs_z_outside': float(np.median(za[~band])),
                                'share_abs_z_below_1_band': float((za[band] < 1).mean()),
                                'share_abs_z_below_1_outside': float((za[~band] < 1).mean())},
                 'bias_band': {'mean_p': float(p0[band].mean()), 'salt_share': float(yt[band].mean()),
                               'difference': float(p0[band].mean() - yt[band].mean()), 'difference_ci95': ci(boot)},
                 'calibrators': {}}
        a_t, _ = fit(zv, data['val']['y'], platt=False)
        a_p, b_p = fit(zv, data['val']['y'], platt=True)
        cal = {'uncalibrated': p0, 'temperature': sigmoid(zt * a_t), 'platt': sigmoid(a_p * zt + b_p)}
        for k, p in cal.items():
            block['calibrators'][k] = {'ece_pct': 100 * ece_from_stats(bin_stats(p.ravel(), yt.ravel())),
                                       'band_ece_pct': 100 * ece_from_stats(bin_stats(p[band], yt[band])),
                                       'band_mean_p': float(p[band].mean())}
        block['calibrators']['temperature']['T'] = 1 / a_t
        block['calibrators']['platt'].update(a=a_p, b=b_p)

        per_img = lambda p, m: np.stack([bin_stats(p[i][band[i]], yt[i][band[i]]) if m else bin_stats(p[i].ravel(), yt[i].ravel())
                                         for i in range(n)])
        s = {k: (per_img(cal[k], False), per_img(cal[k], True)) for k in ('temperature', 'platt')}
        d_all, d_band = [], []
        for _ in range(args.n_boot):
            i = rng.integers(0, n, n)
            d_all.append(100 * (ece_from_stats(s['platt'][0][i].sum(0)) - ece_from_stats(s['temperature'][0][i].sum(0))))
            d_band.append(100 * (ece_from_stats(s['platt'][1][i].sum(0)) - ece_from_stats(s['temperature'][1][i].sum(0))))
        c = block['calibrators']
        block['paired_bootstrap_platt_minus_temperature'] = {
            'delta_ece_pct': c['platt']['ece_pct'] - c['temperature']['ece_pct'], 'delta_ece_ci95': ci(d_all),
            'delta_band_ece_pct': c['platt']['band_ece_pct'] - c['temperature']['band_ece_pct'],
            'delta_band_ece_ci95': ci(d_band)}
        out['regimes'][regime] = block
        b, L = block['bias_band'], block['logit_size']
        print(f"== {regime}: median |z| band {L['median_abs_z_band']:.2f} outside {L['median_abs_z_outside']:.2f}; "
              f"|z|<1 band {L['share_abs_z_below_1_band']:.2f}; band mean p {b['mean_p']:.3f} vs salt {b['salt_share']:.3f} "
              f"(diff {b['difference']:+.3f} {np.round(b['difference_ci95'], 3)})")
        for k, v in c.items():
            print(f"   {k:12s} " + ' '.join(f'{kk} {vv:.4f}' for kk, vv in v.items()))
        print('   Platt - TS', {k: (np.round(v, 2) if isinstance(v, list) else round(v, 2))
                                 for k, v in block['paired_bootstrap_platt_minus_temperature'].items()})
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'n_boot': args.n_boot})
    write_json(out, result_file('band_bias', args.set))


if __name__ == '__main__':
    main()
