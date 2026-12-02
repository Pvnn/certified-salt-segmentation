"""Post-hoc calibration on the clean protocol: fit on validation, report on test.

Regimes: deterministic baseline, MC-dropout mean (T passes), 3-member ensemble.
Calibrators (all fit by NLL with L-BFGS-B, multiple restarts):
  temperature  sigma(z / T)                                 1 parameter
  platt        sigma(a z + b)                               2 parameters
  vector       sigma(w1 log p + w0 log(1 - p) + b)          3 parameters
               (Guo et al. vector scaling; for two classes it coincides with
               Dirichlet calibration)
Also reproduces the legacy numbers (double softmax, ECE-minimising T grid,
fit and scored on validation) to tie the paper's values to this cache.
"""
import argparse
import os

import numpy as np
from scipy.optimize import minimize

from common import (EPS, boundary_band, bin_stats, bootstrap_ece_ci, cache_dir, cached_members, calibration_metrics,
                    ece_from_stats, legacy_prob, logit, provenance, result_file, seed_everything, sigmoid,
                    write_json)
from src.utils.boundary_metrics import hd95
from src.utils.metric import indiv_scores

FEATURES = {
    'temperature': lambda z, p: z[:, None],
    'platt': lambda z, p: np.stack([z, np.ones_like(z)], 1),
    'vector': lambda z, p: np.stack([np.log(np.clip(p, EPS, 1)), np.log(np.clip(1 - p, EPS, 1)),
                                     np.ones_like(z)], 1),
}


def load(split, set_name='legacy'):
    get = lambda k: np.load(os.path.join(cache_dir(set_name), f'{split}_{k}.npy'))
    members = cached_members(set_name)
    mask = get('mask').astype(np.float64)
    z_mc = get('z_mc').astype(np.float32)
    p_mc_passes = sigmoid(z_mc)
    p = {
        'deterministic': sigmoid(get(f'z_det_{members[0]}').astype(np.float64)),
        'mc_dropout': p_mc_passes.mean(1).astype(np.float64),
        'ensemble': np.mean([sigmoid(get(f'z_det_{k}').astype(np.float64)) for k in members], 0),
    }
    legacy = legacy_prob(p_mc_passes).mean(1).astype(np.float64)
    sdm_prob = sigmoid(get('sdm_mc_mean').astype(np.float64))  # sigmoid of MC-mean (legacy: mean of sigmoid)
    return mask, p, legacy, sdm_prob


def nll_and_grad(theta, X, y, scale_only):
    s = X[:, 0] / theta[0] if scale_only else X @ theta
    q = sigmoid(s)
    q = np.clip(q, EPS, 1 - EPS)
    loss = -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
    r = (q - y)
    if scale_only:
        grad = np.array([-(r * X[:, 0]).mean() / theta[0] ** 2])
    else:
        grad = (X * r[:, None]).mean(0)
    return loss, grad


def fit(name, z, p, y, restarts, rng):
    X = FEATURES[name](z, p)
    scale_only = name == 'temperature'
    runs = []
    for r in range(restarts):
        if scale_only:
            x0 = np.array([1.0 if r == 0 else rng.uniform(0.2, 5.0)])
            bounds = [(0.05, 20.0)]
        else:
            x0 = (np.array([1.0, 0.0]) if name == 'platt' else np.array([1.0, -1.0, 0.0]))
            if r:
                x0 = x0 + rng.normal(0, 1.0, x0.shape)
            bounds = None
        res = minimize(nll_and_grad, x0, args=(X, y, scale_only), jac=True, method='L-BFGS-B',
                       bounds=bounds, options={'maxiter': 500})
        runs.append({'theta': res.x.tolist(), 'val_nll': float(res.fun), 'converged': bool(res.success),
                     'iterations': int(res.nit)})
    best = min(runs, key=lambda d: d['val_nll'])
    return np.array(best['theta']), runs


def apply(name, theta, z, p):
    X = FEATURES[name](z, p)
    return sigmoid(X[:, 0] / theta[0]) if name == 'temperature' else sigmoid(X @ theta)


def per_image_stats(p_img, y_img):
    return np.stack([bin_stats(pi.ravel(), yi.ravel()) for pi, yi in zip(p_img, y_img)])


def evaluate(p_img, y_img, band_img, n_boot, seed):
    m = calibration_metrics(p_img.ravel(), y_img.ravel(), band_img.ravel())
    m['ece_class1_ci95_pct'] = bootstrap_ece_ci(per_image_stats(p_img, y_img), n_boot, seed)
    return m


def geometry(p_img, y_img):
    pred = (p_img >= 0.5).astype(np.uint8)
    gt = y_img.astype(np.uint8)
    inter = (pred & gt).sum((1, 2))
    union = (pred | gt).sum((1, 2))
    both = (gt.sum((1, 2)) > 0) & (pred.sum((1, 2)) > 0)
    hd = np.array([hd95(pr, g) for pr, g in zip(pred[both], gt[both])])
    nonempty = gt.sum((1, 2)) > 0
    return {
        'kaggle_map_iou50_95': float(indiv_scores(gt, pred).mean()),
        'mean_iou_nonempty_gt': float((inter[nonempty] / np.maximum(union[nonempty], 1)).mean()),
        'dice_nonempty_gt': float((2 * inter / np.maximum(pred.sum((1, 2)) + gt.sum((1, 2)), 1)
                                   )[nonempty].mean()),
        'hd95_px_both_nonempty': float(hd.mean()) if len(hd) else None,
        'n_images_both_nonempty': int(both.sum()),
        'n_empty_mismatch': int(((gt.sum((1, 2)) > 0) != (pred.sum((1, 2)) > 0)).sum()),
    }


def legacy_reproduction(y, legacy, sdm_prob):
    """Paper protocol: 15-bin ECE, T grid chosen by minimum ECE on the scored set."""
    flat_y = y.ravel()

    def ece(p):
        return 100 * ece_from_stats(bin_stats(p.ravel(), flat_y))

    def best_grid(p):
        z = logit(p)
        grid = np.linspace(0.1, 3.0, 30)
        scores = [ece(sigmoid(z / t)) for t in grid]
        i = int(np.argmin(scores))
        return float(grid[i]), float(scores[i])

    fused = 0.7 * legacy + 0.3 * sdm_prob
    t_raw, e_raw_cal = best_grid(legacy)
    t_fused, e_fused_cal = best_grid(fused)
    return {
        'note': 'validation split, double-softmax probabilities, T chosen to minimise ECE on the same pixels',
        'paper_values_pct': {'raw': 23.25, 'calibrated': 0.39, 'fused': 29.48, 'fused_calibrated': 0.78,
                             'T': 0.30, 'T_fused': 0.20},
        'reproduced_pct': {'raw': ece(legacy), 'calibrated': e_raw_cal, 'fused': ece(fused),
                           'fused_calibrated': e_fused_cal, 'T': t_raw, 'T_fused': t_fused},
        'legacy_prob_range': [float(legacy.min()), float(legacy.max())],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy', help="'legacy' or 'v2_<variant>'")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--restarts', type=int, default=5)
    ap.add_argument('--val-resamples', type=int, default=20)
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    y_val, p_val, legacy_val, sdm_val = load('val', args.set)
    y_test, p_test, _, _ = load('test', args.set)
    band_test = np.stack([boundary_band(m) for m in y_test])

    results = {'set': args.set, 'members': cached_members(args.set),
               'protocol': 'fit on validation (360 images), report on test (400 images)',
               'regimes': {}}
    if args.set == 'legacy':
        results['legacy_reproduction'] = legacy_reproduction(y_val, legacy_val, sdm_val)

    for regime in p_val:
        pv, pt = p_val[regime], p_test[regime]
        zv, zt = logit(pv.ravel()), logit(pt.ravel())
        yv = y_val.ravel()
        block = {'uncalibrated': evaluate(pt, y_test, band_test, args.n_boot, args.seed),
                 'geometry': geometry(pt, y_test), 'calibrators': {}}
        for name in FEATURES:
            theta, runs = fit(name, zv, pv.ravel(), yv, args.restarts, rng)
            q = apply(name, theta, zt, pt.ravel()).reshape(pt.shape)
            entry = {'theta': theta.tolist(), 'restarts': runs,
                     'test': evaluate(q, y_test, band_test, args.n_boot, args.seed)}
            # stability: refit on image-level bootstrap resamples of the validation split
            n_val = len(pv)
            stab = []
            for _ in range(args.val_resamples):
                idx = rng.integers(0, n_val, n_val)
                th, _ = fit(name, logit(pv[idx].ravel()), pv[idx].ravel(), y_val[idx].ravel(), 1, rng)
                qs = apply(name, th, zt, pt.ravel())
                stab.append({'theta': th.tolist(),
                             'test_ece_class1_pct': 100 * ece_from_stats(bin_stats(qs, y_test.ravel())),
                             'test_nll': float(-np.mean(y_test.ravel() * np.log(np.clip(qs, EPS, 1)) +
                                                        (1 - y_test.ravel()) * np.log(np.clip(1 - qs, EPS, 1))))})
            e = np.array([s['test_ece_class1_pct'] for s in stab])
            n_ = np.array([s['test_nll'] for s in stab])
            entry['val_resample_stability'] = {'n': args.val_resamples, 'test_ece_mean_pct': float(e.mean()),
                                               'test_ece_std_pct': float(e.std(ddof=1)),
                                               'test_nll_mean': float(n_.mean()),
                                               'test_nll_std': float(n_.std(ddof=1)), 'runs': stab}
            block['calibrators'][name] = entry
            print(f"{regime:13s} {name:11s} theta={np.round(theta, 3)}  test ECE={entry['test']['ece_class1_pct']:.2f}%"
                  f"  NLL={entry['test']['nll']:.4f}  resample ECE std={entry['val_resample_stability']['test_ece_std_pct']:.3f}")
        u = block['uncalibrated']
        print(f"{regime:13s} uncalibrated test ECE={u['ece_class1_pct']:.2f}% NLL={u['nll']:.4f} "
              f"mAP={block['geometry']['kaggle_map_iou50_95']:.4f}")
        results['regimes'][regime] = block

    results['provenance'] = provenance(__file__, args.seed, {'restarts': args.restarts,
                                                              'val_resamples': args.val_resamples,
                                                              'n_boot': args.n_boot})
    write_json(results, result_file('calibration', args.set))
    if 'legacy_reproduction' in results:
        print('legacy reproduction:', results['legacy_reproduction']['reproduced_pct'])


if __name__ == '__main__':
    main()
