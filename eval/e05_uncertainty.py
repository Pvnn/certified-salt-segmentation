"""Uncertainty quality on the test split: AUSE, error-detection AUROC, MC-vs-ensemble equivalence.

Definitions:
  * prediction  = 1[mean P(salt) >= 0.5]; error = 0/1 per pixel
  * total entropy H[mean p], aleatoric = mean_k H[p_k], epistemic = mutual information
    MI = total - aleatoric (bits). A single deterministic model has only H[p].
  * AUSE (Ilg et al. 2018): pixels sorted by uncertainty (descending) are removed in
    fractions f = 0, 0.01, ..., 0.99; the mean error of the remaining pixels gives the
    sparsification curve; the oracle sorts by the error itself. AUSE is the area between
    the two curves (trapezoid over f). Pooled over test pixels.
  * Pixels: a fixed, seeded subsample of PIXELS_PER_IMAGE per test image. Ties in
    uncertainty or error are broken by a fixed random permutation.
  * Bootstrap unit: image (B resamples). MC-vs-ensemble comparisons are PAIRED: both
    methods are evaluated on the same resampled images.
  * Equivalence (TOST at alpha = 0.05): MC dropout is declared equivalent to the
    ensemble if the 90% CI of delta = AUSE_MC - AUSE_ens lies inside +/- margin, where
    margin = --margin-rel x AUSE_ens (point estimate). The margin was fixed before any
    result was computed.
"""
import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from common import cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, write_json

PIXELS_PER_IMAGE = 1024
FRACTIONS = np.linspace(0, 0.99, 100)
T_VALUES = (2, 3, 5, 10, 15, 20, 30)


def entropy_bits(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def decompose(members):
    """members: (K, n) per-member P(salt). Returns mean p, total, aleatoric, MI."""
    pbar = members.mean(0)
    total = entropy_bits(pbar)
    alea = entropy_bits(members).mean(0)
    return pbar, total, alea, np.maximum(total - alea, 0.0)


def sparsification(order_key, err, tiebreak):
    order = np.lexsort((tiebreak, -order_key))
    e = err[order]
    n = len(e)
    csum = np.concatenate([[0.0], np.cumsum(e)])
    k = (FRACTIONS * n).astype(np.int64)
    return (csum[-1] - csum[k]) / (n - k)


def ause(unc, err, tiebreak):
    curve = sparsification(unc, err, tiebreak)
    oracle = sparsification(err.astype(np.float64), err, tiebreak)
    return float(np.trapezoid(curve - oracle, FRACTIONS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy', help="'legacy' or 'v2_<variant>'")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--n-boot-ablation', type=int, default=200)
    ap.add_argument('--pass-subsets', type=int, default=5, help='random pass subsets per T in the ablation')
    ap.add_argument('--margin-rel', type=float, default=0.20)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    get = lambda k: np.load(os.path.join(cache_dir(args.set), f'test_{k}.npy'))
    members = cached_members(args.set)
    ens = f'ensemble_N{len(members)}'
    mask = get('mask')
    n_img, h, w = mask.shape
    pix = np.stack([rng.choice(h * w, PIXELS_PER_IMAGE, replace=False) for _ in range(n_img)])
    take = lambda a: np.take_along_axis(a.reshape(n_img, -1), pix, 1)          # (n_img, P)
    y = take(mask).astype(np.float64)

    z_mc = get('z_mc').astype(np.float32).reshape(n_img, -1, h * w)              # (n_img, T, HW)
    p_mc = sigmoid(np.take_along_axis(z_mc, pix[:, None, :], 2)).transpose(1, 0, 2)  # (T, n_img, P)
    del z_mc
    p_ens = np.stack([sigmoid(take(get(f'z_det_{k}').astype(np.float32)))
                      for k in members])                                          # (N, n_img, P)
    p_det = p_ens[0]
    tiebreak_img = rng.random((n_img, PIXELS_PER_IMAGE))

    def measures(members):
        pbar, total, alea, mi = decompose(members)
        err = ((pbar >= 0.5) != (y >= 0.5)).astype(np.float64)
        return {'err': err, 'total_entropy': total, 'aleatoric': alea, 'mutual_information': mi}

    methods = {
        'deterministic': (lambda: (lambda pb: {'err': ((pb >= 0.5) != (y >= 0.5)).astype(np.float64),
                                               'total_entropy': entropy_bits(pb)})(p_det))(),
        ens: measures(p_ens),
    }
    n_pass = p_mc.shape[0]
    mc_keys = [f'mc_T{t}' for t in (5, 30) if t <= n_pass]
    for key in mc_keys:
        methods[key] = measures(p_mc[:int(key[4:])])
    if len(mc_keys) < 2:
        print(f'WARNING: only {n_pass} MC passes cached; skipping MC settings above that')

    def flat(m, key, idx=None):
        a = m[key] if idx is None else m[key][idx]
        return a.ravel()

    tb = tiebreak_img.ravel()
    point = {}
    for name, m in methods.items():
        point[name] = {'pixel_error_rate': float(m['err'].mean())}
        for key in ('total_entropy', 'mutual_information'):
            if key not in m:
                continue
            u, e = flat(m, key), flat(m, 'err')
            point[name][f'ause_{key}'] = ause(u, e, tb)
            point[name][f'curve_{key}'] = sparsification(u, e, tb).tolist()
            point[name]['curve_oracle'] = sparsification(e.astype(np.float64), e, tb).tolist()
            point[name][f'auroc_error_{key}'] = float(roc_auc_score(e, u)) if 0 < e.mean() < 1 else None
        point[name]['mean_aleatoric_bits'] = float(m['aleatoric'].mean()) if 'aleatoric' in m else None
        point[name]['mean_mi_bits'] = float(m['mutual_information'].mean()) if 'mutual_information' in m else None
        print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in point[name].items()
                     if not k.startswith('curve_')})

    # Paired bootstrap: same resampled images for every method
    comparisons = {}
    pairs = [(k, ens) for k in mc_keys]
    keys = ('mutual_information', 'total_entropy')
    boot = {(a, k): [] for a in [ens] + mc_keys for k in keys}
    boot.update({('deterministic', 'total_entropy'): []})
    for _ in range(args.n_boot):
        idx = rng.integers(0, n_img, n_img)
        tbi = tiebreak_img[idx].ravel()
        for (name, key) in boot:
            m = methods[name]
            boot[(name, key)].append(ause(flat(m, key, idx), flat(m, 'err', idx), tbi))
    boot = {k: np.array(v) for k, v in boot.items()}
    ci = lambda v, a: [float(x) for x in np.percentile(v, [100 * a / 2, 100 * (1 - a / 2)])]
    for key in keys:
        for a, b in pairs:
            delta = boot[(a, key)] - boot[(b, key)]
            margin = args.margin_rel * point[b][f'ause_{key}']
            ci90 = ci(delta, 0.10)
            comparisons[f'{a}_vs_{b}_{key}'] = {
                'delta_point': point[a][f'ause_{key}'] - point[b][f'ause_{key}'],
                'delta_ci95': ci(delta, 0.05), 'delta_ci90': ci90,
                'equivalence_margin': margin,
                'tost_equivalent': bool(-margin < ci90[0] and ci90[1] < margin),
                'p_delta_le_0': float((delta <= 0).mean()),
            }
            print(f'{a} vs {b} [{key}] delta CI90={np.round(ci90, 5)} margin=+/-{margin:.5f} '
                  f"equivalent={comparisons[f'{a}_vs_{b}_{key}']['tost_equivalent']}")
    boot_ci = {f'{n}_{k}': {'ci95': ci(v, 0.05), 'mean': float(v.mean())} for (n, k), v in boot.items()}

    # T ablation: random subsets of the 30 cached passes, image bootstrap for the CI
    ablation = {}
    for t in [t for t in T_VALUES if t <= n_pass]:
        vals = []
        for s in range(args.pass_subsets if t < n_pass else 1):
            sel = rng.choice(n_pass, t, replace=False) if t < n_pass else np.arange(n_pass)
            m = measures(p_mc[sel])
            vals.append(ause(flat(m, 'mutual_information'), flat(m, 'err'), tb))
        m = measures(p_mc[:t])
        bs = []
        for _ in range(args.n_boot_ablation):
            idx = rng.integers(0, n_img, n_img)
            bs.append(ause(flat(m, 'mutual_information', idx), flat(m, 'err', idx), tiebreak_img[idx].ravel()))
        ablation[f'T{t}'] = {'ause_mi_over_pass_subsets': vals, 'ause_mi_mean': float(np.mean(vals)),
                             'ause_mi_std_pass_subsets': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                             'ause_mi_ci95_bootstrap': ci(np.array(bs), 0.05)}
        print(f'T={t:2d} AUSE(MI) mean={np.mean(vals):.5f} pass-subset std={ablation[f"T{t}"]["ause_mi_std_pass_subsets"]:.5f}')

    write_json({'definitions': __doc__, 'fractions': FRACTIONS.tolist(), 'point': point, 'bootstrap': boot_ci, 'paired_comparisons': comparisons,
                't_ablation': ablation,
                'provenance': provenance(__file__, args.seed, {'pixels_per_image': PIXELS_PER_IMAGE,
                                                               'n_boot': args.n_boot,
                                                               'n_boot_ablation': args.n_boot_ablation,
                                                               'margin_rel': args.margin_rel,
                                                               'set': args.set, 'members': members})},
               result_file('uncertainty', args.set))


if __name__ == '__main__':
    main()
