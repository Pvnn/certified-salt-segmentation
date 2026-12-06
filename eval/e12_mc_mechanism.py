"""Why MC-dropout mutual information fails to rank errors (tracker item A2a). CPU only, from the cache.

The MC-dropout site is a single Dropout2d before a linear (3x3 conv) mask head, so each pass
rescales a random half of the head's input channels. The logit spread across passes then
grows with the logit's magnitude (multiplicative noise): it is small at the boundary, where
|z| is small and errors concentrate, and large deep inside confidently predicted regions.
A deep ensemble's member disagreement does not have to follow |z|.

Reported for one model set, test split, all pixels:
  * per bin of distance to the ground-truth boundary (images with salt and background) and
    for images without a boundary: pixel share, error rate (mean-prediction threshold 0.5),
    mean |mean z| and std of z across MC passes, MC MI and aleatoric (bits), ensemble MI
    and std of z across members, single-model entropy
  * Spearman correlation of z-spread with |mean z|, for MC passes and ensemble members
  * pixel-error AUROC of each score (fixed seeded subsample of pixels)
Figure: figures[/<set>]/Fig_MC_Mechanism.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from skimage.segmentation import find_boundaries
from sklearn.metrics import roc_auc_score

from common import ROOT, cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, write_json

BINS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, np.inf)]
N_SUB = 400_000
CHUNK = 50


def entropy_bits(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def boundary_distance(y):
    """Distance (px) to the ground-truth boundary; inf for images without salt or without background."""
    d = np.full(y.shape, np.inf, dtype=np.float32)
    for i, m in enumerate(y.astype(bool)):
        if m.any() and not m.all():
            d[i] = distance_transform_edt(~find_boundaries(m, mode='inner'))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    cdir = cache_dir(args.set)
    members = cached_members(args.set)
    get = lambda k, mmap=None: np.load(os.path.join(cdir, f'test_{k}.npy'), mmap_mode=mmap)

    y = get('mask').astype(bool)
    z_mc_all = get('z_mc', mmap='r')                        # (n_img, T, H, W) float16
    z_ens = np.stack([get(f'z_det_{m}').astype(np.float32) for m in members], 1)  # (n_img, K, H, W)
    n_img, T = z_mc_all.shape[:2]

    maps = {k: np.empty(y.shape, np.float32) for k in
            ('mc_absz', 'mc_zstd', 'mc_mi', 'mc_alea', 'ens_absz', 'ens_zstd', 'ens_mi', 'det_H')}
    err = np.empty(y.shape, bool)
    for s in range(0, n_img, CHUNK):
        sl = slice(s, s + CHUNK)
        z = np.asarray(z_mc_all[sl], dtype=np.float32)
        p = sigmoid(z)
        pm = p.mean(1)
        err[sl] = (pm >= 0.5) != y[sl]
        maps['mc_absz'][sl] = np.abs(z.mean(1))
        maps['mc_zstd'][sl] = z.std(1)
        maps['mc_alea'][sl] = entropy_bits(p).mean(1)
        maps['mc_mi'][sl] = entropy_bits(pm) - maps['mc_alea'][sl]
        ze = z_ens[sl]
        pe = sigmoid(ze)
        maps['ens_absz'][sl] = np.abs(ze.mean(1))
        maps['ens_zstd'][sl] = ze.std(1)
        maps['ens_mi'][sl] = entropy_bits(pe.mean(1)) - entropy_bits(pe).mean(1)
        maps['det_H'][sl] = entropy_bits(pe[:, 0])

    dist = boundary_distance(y)
    rows = []
    groups = [(f'[{lo},{hi})', (dist >= lo) & (dist < hi)) for lo, hi in BINS] + [('no boundary', np.isinf(dist))]
    for name, sel in groups:
        rows.append({'distance_px': name, 'pixel_share': float(sel.mean()), 'error_rate': float(err[sel].mean()),
                     **{k: float(v[sel].mean()) for k, v in maps.items()}})

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(err.size, min(N_SUB, err.size), replace=False)
    flat = {k: v.ravel()[idx] for k, v in maps.items()}
    e = err.ravel()[idx]
    auroc = {k: float(roc_auc_score(e, flat[k])) for k in ('mc_mi', 'mc_zstd', 'mc_alea', 'ens_mi', 'ens_zstd', 'det_H')}
    corr = {'mc_zstd_vs_absz': float(spearmanr(flat['mc_zstd'], flat['mc_absz'])[0]),
            'ens_zstd_vs_absz': float(spearmanr(flat['ens_zstd'], flat['ens_absz'])[0])}
    predicted = (sigmoid(z_ens[:, 0]) >= 0.5).ravel()[idx]
    mi_split = {f'{src}_pred{c}_{kind}': float(flat[f'{src}_mi'][(predicted == c) & (e == (kind == 'error'))].mean())
                for src in ('mc', 'ens') for c in (0, 1) for kind in ('error', 'correct')}

    for r in rows:
        print(f"{r['distance_px']:12s} share {r['pixel_share']:.3f} err {r['error_rate']:.3f} | MC |z| {r['mc_absz']:.2f} "
              f"std {r['mc_zstd']:.2f} MI {r['mc_mi']:.4f} | ens |z| {r['ens_absz']:.2f} std {r['ens_zstd']:.2f} "
              f"MI {r['ens_mi']:.4f} | det H {r['det_H']:.3f}")
    print('error AUROC', {k: round(v, 3) for k, v in auroc.items()})
    print('Spearman spread vs |z|', {k: round(v, 3) for k, v in corr.items()})

    # figure: (a) error rate and MI vs distance to boundary; (b) spread vs |z|
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    labels = [r['distance_px'].replace('inf', '∞') for r in rows]
    x = np.arange(len(rows))
    ax = axes[0]
    ax.bar(x, [r['error_rate'] for r in rows], color='#d9d8d4', label='Pixel error rate')
    ax.set_xticks(x, labels, rotation=30, fontsize=7)
    ax.set_xlabel('Distance to ground-truth boundary (px)')
    ax.set_ylabel('Error rate')
    ax2 = ax.twinx()
    ax2.plot(x, [r['mc_mi'] for r in rows], 'o-', color='#eb6834', label=f'MC dropout MI (T={T})')
    ax2.plot(x, [r['ens_mi'] for r in rows], 's-', color='#2a78d6', label=f'Ensemble MI (N={len(members)})')
    ax2.set_ylabel('Mean MI (bits)')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.02),
              ncol=3, borderaxespad=0, handlelength=1.5, columnspacing=0.8)
    ax.text(-0.16, 1.02, '(a)', transform=ax.transAxes, fontsize=8.5, va='bottom')
    ax = axes[1]
    edges = np.linspace(0, np.percentile(flat['mc_absz'], 99), 25)
    centres = 0.5 * (edges[1:] + edges[:-1])
    for key, absz, color, label in (('mc_zstd', 'mc_absz', '#eb6834', 'MC dropout passes'),
                                    ('ens_zstd', 'ens_absz', '#2a78d6', 'Ensemble members')):
        b = np.digitize(flat[absz], edges) - 1
        med = [np.median(flat[key][b == i]) if (b == i).sum() > 50 else np.nan for i in range(len(centres))]
        ax.plot(centres, med, color=color, lw=1.8, label=label)
    ax.set_xlabel('|mean logit z|')
    ax.set_ylabel('Std of z (median)')
    ax.legend(fontsize=6.5, frameon=False, loc='upper left')
    ax.text(-0.16, 1.02, '(b)', transform=ax.transAxes, fontsize=8.5, va='bottom')
    for a in axes:
        a.grid(color='#e4e3df', lw=0.5)
        a.set_axisbelow(True)
    out_dir = os.path.join(ROOT, 'figures') if args.set == 'legacy' else \
        os.path.join(ROOT, 'figures', args.set)
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(out_dir, 'Fig_MC_Mechanism.png'))
    plt.close(fig)

    write_json({'set': args.set, 'members': members, 'mc_passes': int(T), 'by_distance': rows,
                'error_auroc': auroc, 'spearman_spread_vs_absz': corr, 'mean_mi_by_prediction': mi_split,
                'definitions': __doc__,
                'provenance': provenance(__file__, args.seed, {'n_subsample': N_SUB})},
               result_file('mc_mechanism', args.set))


if __name__ == '__main__':
    main()
