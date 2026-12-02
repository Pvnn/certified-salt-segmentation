"""Head self-consistency as an error signal (framework item F3, signed-distance part). CPU, cache only.

The multi-task model predicts the salt mask and, from the same decoder features, a signed
distance map (positive inside salt). Where the two heads disagree about salt membership,
at least one of them is wrong; no sampling or second model is needed.
  disagreement D   (p_mask >= 0.5) != (sdm > 0), single model (seed 0), test split
Pixel level: share of pixels flagged; error rate of the mask among flagged and unflagged
pixels; share of all mask errors that are flagged (recall); the same within the 5-px
ground-truth boundary band; pixel-error AUROC of mask entropy alone and of entropy with
flagged pixels ranked first (D + entropy / 2, entropy in bits is in [0, 1]).
Image level, for the silent failure "salt present but none predicted": among images where
the mask head predicts no salt, AUROC of the distance head's positive area (share of
pixels with sdm > 0) and of its maximum for separating missed-salt images from correctly
empty ones, against the same AUROC of the mask's mean entropy; stratified bootstrap
(B resamples within each group) 95% CIs of both AUROCs and of their difference.
"""
import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from common import boundary_band, cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, \
    write_json

N_SUB = 400_000


def entropy_bits(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=2000)
    args = ap.parse_args()
    seed_everything(args.seed)
    get = lambda k: np.load(os.path.join(cache_dir(args.set), f'test_{k}.npy'))
    members = cached_members(args.set)
    y = get('mask').astype(bool)
    p = sigmoid(get(f'z_det_{members[0]}').astype(np.float32))
    sdm = get('sdm_det').astype(np.float32)
    pred = p >= 0.5
    err = pred != y
    D = pred != (sdm > 0)
    H = entropy_bits(p)
    band = np.stack([boundary_band(m) for m in y.astype(np.uint8)])

    def pixel_block(sel):
        e, d = err[sel], D[sel]
        return {'share_flagged': float(d.mean()), 'error_rate_flagged': float(e[d].mean()) if d.any() else None,
                'error_rate_unflagged': float(e[~d].mean()), 'error_recall': float(d[e].mean()) if e.any() else None,
                'share_of_errors': float(e.mean())}

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(err.size, min(N_SUB, err.size), replace=False)
    e_s, h_s, d_s = err.ravel()[idx], H.ravel()[idx], D.ravel()[idx]
    out = {'set': args.set, 'model': members[0],
           'pixels_all': pixel_block(np.ones_like(y)), 'pixels_boundary_band': pixel_block(band),
           'pixel_error_auroc': {'entropy': float(roc_auc_score(e_s, h_s)),
                                 'disagreement': float(roc_auc_score(e_s, d_s)),
                                 'disagreement_then_entropy': float(roc_auc_score(e_s, d_s + h_s / 2))}}

    salt = y.reshape(len(y), -1).any(1)
    empty_pred = ~pred.reshape(len(y), -1).any(1)
    sel = empty_pred
    missed = salt[sel]
    img = {'n_empty_predictions': int(sel.sum()), 'n_missed_salt': int(missed.sum()),
           'n_correct_empty': int((~missed).sum())}
    if missed.any() and (~missed).any():
        pos_area = (sdm[sel] > 0).reshape(sel.sum(), -1).mean(1)
        smax = sdm[sel].reshape(sel.sum(), -1).max(1)
        h_img = H[sel].reshape(sel.sum(), -1).mean(1)
        img.update({'auroc_sdm_positive_area': float(roc_auc_score(missed, pos_area)),
                    'auroc_sdm_max': float(roc_auc_score(missed, smax)),
                    'auroc_mask_mean_entropy': float(roc_auc_score(missed, h_img)),
                    'missed_with_any_sdm_positive': float((pos_area[missed] > 0).mean()),
                    'correct_empty_with_any_sdm_positive': float((pos_area[~missed] > 0).mean())})
        pos, neg = np.where(missed)[0], np.where(~missed)[0]
        a_s, a_h, d = [], [], []
        for _ in range(args.n_boot):
            i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            a_s.append(roc_auc_score(missed[i], smax[i]))
            a_h.append(roc_auc_score(missed[i], h_img[i]))
            d.append(a_s[-1] - a_h[-1])
        ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
        img.update({'auroc_sdm_max_ci95': ci(a_s), 'auroc_mask_mean_entropy_ci95': ci(a_h),
                    'delta_sdm_minus_entropy_ci95': ci(d)})
    out['missed_salt_images'] = img
    for k in ('pixels_all', 'pixels_boundary_band', 'pixel_error_auroc', 'missed_salt_images'):
        print(k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in out[k].items()})
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'n_subsample': N_SUB})
    write_json(out, result_file('head_consistency', args.set))


if __name__ == '__main__':
    main()
