"""Selective prediction: refer the least certain images to an interpreter (framework item F2). CPU, cache only.

Each test image gets a risk, 1 - its Kaggle precision score (IoU thresholds 0.5:0.95, an
empty prediction on an empty image scores 1), for the mask of the regime that produced the
uncertainty. Images are accepted in order of increasing image-level uncertainty; the
selective risk at coverage c is the mean risk of the accepted fraction c (so 1 - risk is the
mAP of the accepted images).
Image-level scores (pixel mean over the image unless stated):
  det_entropy        predictive entropy of the single model
  ens_entropy        entropy of the ensemble mean
  ens_mi             ensemble mutual information
  mc_entropy         entropy of the MC-dropout mean (T passes)
  mc_mi              MC-dropout mutual information
  head_disagreement  share of pixels where the mask head (p >= 0.5) and the sign of the signed
                     distance head disagree (single model; no sampling needed)
  random             uniform random order (reference)
Reported: AURC (area under the risk-coverage curve), E-AURC (AURC minus that of the oracle
order for the same predictions), mAP of accepted images at coverage 0.5 / 0.7 / 0.8 / 0.9,
paired image-bootstrap CI of the AURC difference against ens_entropy, and an operating
point: the uncertainty threshold that keeps 90% of validation images, applied to test
(realised coverage and accepted mAP).
"""
import argparse
import os

import numpy as np

from common import cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, write_json
from src.utils.metric import indiv_scores

COVERAGES = [0.5, 0.7, 0.8, 0.9, 1.0]
CHUNK = 50


def entropy_bits(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def image_scores(split, set_name):
    get = lambda k, mmap=None: np.load(os.path.join(cache_dir(set_name), f'{split}_{k}.npy'), mmap_mode=mmap)
    members = cached_members(set_name)
    y = get('mask').astype(np.uint8)
    z_mc = get('z_mc', 'r')
    sdm = get('sdm_det').astype(np.float32)
    pe_all = np.stack([sigmoid(get(f'z_det_{m}').astype(np.float32)) for m in members], 1)
    n = len(y)
    s = {k: np.empty(n) for k in ('det_entropy', 'ens_entropy', 'ens_mi', 'mc_entropy', 'mc_mi', 'head_disagreement')}
    pred = {'deterministic': pe_all[:, 0] >= 0.5, 'ensemble': pe_all.mean(1) >= 0.5,
            'mc_dropout': np.empty(y.shape, bool)}
    for a in range(0, n, CHUNK):
        sl = slice(a, a + CHUNK)
        pmc = sigmoid(np.asarray(z_mc[sl], np.float32))
        pm = pmc.mean(1)
        pred['mc_dropout'][sl] = pm >= 0.5
        h_mc = entropy_bits(pm)
        s['mc_entropy'][sl] = h_mc.mean((1, 2))
        s['mc_mi'][sl] = (h_mc - entropy_bits(pmc).mean(1)).mean((1, 2))
        pe = pe_all[sl]
        h_ens = entropy_bits(pe.mean(1))
        s['ens_entropy'][sl] = h_ens.mean((1, 2))
        s['ens_mi'][sl] = (h_ens - entropy_bits(pe).mean(1)).mean((1, 2))
        s['det_entropy'][sl] = entropy_bits(pe[:, 0]).mean((1, 2))
        s['head_disagreement'][sl] = ((pe[:, 0] >= 0.5) != (sdm[sl] > 0)).mean((1, 2))
    risk = {k: 1 - indiv_scores(y, v.astype(np.uint8)) for k, v in pred.items()}
    return s, risk


REGIME = {'det_entropy': 'deterministic', 'head_disagreement': 'deterministic', 'ens_entropy': 'ensemble',
          'ens_mi': 'ensemble', 'mc_entropy': 'mc_dropout', 'mc_mi': 'mc_dropout', 'random': 'ensemble'}


def rc_curve(score, risk):
    order = np.argsort(score, kind='stable')
    return np.cumsum(risk[order]) / np.arange(1, len(risk) + 1)


def aurc(score, risk):
    return float(rc_curve(score, risk).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--fit-split', default='val', help='val (original) or calibration (clean protocol)')
    args = ap.parse_args()
    from common import check_fit_split
    check_fit_split(args.fit_split)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    s_val, _ = image_scores(args.fit_split, args.set)
    s_test, risk = image_scores('test', args.set)
    n = len(risk['ensemble'])
    s_test['random'] = rng.random(n)
    s_val['random'] = rng.random(len(s_val['det_entropy']))

    out = {'set': args.set, 'members': cached_members(args.set), 'fit_split': args.fit_split, 'n_test': n,
           'full_coverage_map': {k: float(1 - v.mean()) for k, v in risk.items()}, 'scores': {}}
    ref = 'ens_entropy'
    boot_idx = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    for name, sc in s_test.items():
        r = risk[REGIME[name]]
        curve = rc_curve(sc, r)
        oracle = aurc(r, r)
        at = {str(c): float(1 - curve[max(int(round(c * n)) - 1, 0)]) for c in COVERAGES}
        thr = np.quantile(s_val[name], 0.9)
        keep = sc <= thr
        d = [aurc(sc[i], r[i]) - aurc(s_test[ref][i], risk[REGIME[ref]][i]) for i in boot_idx]
        out['scores'][name] = {
            'regime': REGIME[name], 'aurc': aurc(sc, r), 'e_aurc': aurc(sc, r) - oracle,
            'accepted_map_at_coverage': at,
            'val_90pct_threshold': {'test_coverage': float(keep.mean()), 'test_accepted_map': float(1 - r[keep].mean()),
                                    'test_referred_map': float(1 - r[~keep].mean()) if (~keep).any() else None},
            f'delta_aurc_vs_{ref}': aurc(sc, r) - aurc(s_test[ref], risk[REGIME[ref]]),
            f'delta_aurc_vs_{ref}_ci95': [float(x) for x in np.percentile(d, [2.5, 97.5])]}
        b = out['scores'][name]
        print(f"{name:18s} AURC {b['aurc']:.4f}  E-AURC {b['e_aurc']:.4f}  mAP@cov {[round(v, 3) for v in at.values()]}  "
              f"val-90% -> test cov {b['val_90pct_threshold']['test_coverage']:.2f} mAP "
              f"{b['val_90pct_threshold']['test_accepted_map']:.3f}  dAURC {b[f'delta_aurc_vs_{ref}']:+.4f} "
              f"{np.round(b[f'delta_aurc_vs_{ref}_ci95'], 4)}")
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'n_boot': args.n_boot})
    write_json(out, result_file('selective', args.set))


if __name__ == '__main__':
    main()
