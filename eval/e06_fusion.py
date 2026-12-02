"""Inference-time distance-map fusion: geometry vs calibration, on the clean protocol.

P_final = alpha * P_mask + (1 - alpha) * P_dtm, with P_mask the deterministic head
probability. DTM transforms:
  legacy_sigmoid       sigmoid(d)                      what the legacy scripts did; d is the
                                                       tanh DTM-head output, so this is ~0.5
                                                       wherever the target is 0
  interior_membership  1 - exp(-lam * max(d, 0))       for interior-only targets (legacy models):
                                                       0 outside and at the boundary
  signed               sigmoid(lam * d)                for signed-distance targets (v2 models)
alpha (and lam) are selected on validation by Kaggle mAP, as the paper selected its
fusion weight; the full alpha curve is reported on test. A second selection minimises
validation NLL (the best case for calibration). Post-fusion temperature scaling is fit by
NLL on validation. For each selection, test differences against the unfused model
(alpha = 1) get a paired bootstrap over test images (B resamples): delta Kaggle mAP,
delta HD95 (images where ground truth and both predictions are non-empty) and delta ECE.
"""
import argparse
import os

import numpy as np

from common import cache_dir, cached_members, result_file, bin_stats, calibration_metrics, ece_from_stats, logit, nll, provenance, \
    seed_everything, sigmoid, write_json
from e02_calibration import apply, fit, geometry
from src.utils.boundary_metrics import hd95
from src.utils.metric import indiv_scores

ALPHAS = np.round(np.linspace(0, 1, 11), 2)
LAMBDAS = (1, 2, 5, 10, 20, 50)
N_BOOT = 1000


def transform(kind, d, lam):
    if kind == 'legacy_sigmoid':
        return sigmoid(d)
    if kind == 'interior_membership':
        return 1 - np.exp(-lam * np.maximum(d, 0))
    if kind == 'signed':
        return sigmoid(lam * d)
    raise ValueError(kind)


def kaggle_map(p, y):
    return float(indiv_scores(y.astype(np.uint8), (p >= 0.5).astype(np.uint8)).mean())


def paired_bootstrap(p_base, p_fused, y, rng, n_boot=N_BOOT):
    """Paired image bootstrap of fused - base: Kaggle mAP, HD95 and ECE (95% CIs)."""
    yb = y.astype(np.uint8)
    pred_b, pred_f = (p_base >= 0.5).astype(np.uint8), (p_fused >= 0.5).astype(np.uint8)
    map_b, map_f = indiv_scores(yb, pred_b), indiv_scores(yb, pred_f)
    ok = (yb.sum((1, 2)) > 0) & (pred_b.sum((1, 2)) > 0) & (pred_f.sum((1, 2)) > 0)
    hd_d = np.full(len(y), np.nan)
    hd_d[ok] = [hd95(f, g) - hd95(b, g) for b, f, g in zip(pred_b[ok], pred_f[ok], yb[ok])]
    st_b = np.stack([bin_stats(p.ravel(), t.ravel()) for p, t in zip(p_base, y)])
    st_f = np.stack([bin_stats(p.ravel(), t.ravel()) for p, t in zip(p_fused, y)])
    n = len(y)
    d_map, d_hd, d_ece = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d_map.append(map_f[i].mean() - map_b[i].mean())
        d_hd.append(np.nanmean(hd_d[i]))
        d_ece.append(100 * (ece_from_stats(st_f[i].sum(0)) - ece_from_stats(st_b[i].sum(0))))
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {'delta_map': float(map_f.mean() - map_b.mean()), 'delta_map_ci95': ci(d_map),
            'delta_hd95_px': float(np.nanmean(hd_d)), 'delta_hd95_ci95': ci(d_hd), 'n_hd95_images': int(ok.sum()),
            'delta_ece_pct': 100 * (ece_from_stats(st_f.sum(0)) - ece_from_stats(st_b.sum(0))),
            'delta_ece_ci95': ci(d_ece), 'n_boot': n_boot}


def load(split, set_name):
    get = lambda k: np.load(os.path.join(cache_dir(set_name), f'{split}_{k}.npy')).astype(np.float64)
    return get('mask'), sigmoid(get(f'z_det_{cached_members(set_name)[0]}')), get('sdm_det')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dtm', choices=('interior', 'signed'), default='interior',
                    help='target the cached model was trained with (legacy = interior)')
    ap.add_argument('--set', default='legacy', help="'legacy' or 'v2_<variant>'")
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    yv, pv, dv = load('val', args.set)
    yt, pt, dt = load('test', args.set)
    kinds = ['legacy_sigmoid', 'interior_membership'] if args.dtm == 'interior' else ['legacy_sigmoid', 'signed']

    out = {'set': args.set, 'dtm_target': args.dtm, 'regime': f'deterministic, {cached_members(args.set)[0]}',
           'transforms': {}}
    for kind in kinds:
        lams = (None,) if kind == 'legacy_sigmoid' else LAMBDAS
        # select (alpha, lam) on validation by Kaggle mAP (and, separately, by NLL)
        best, best_nll = None, None
        for lam in lams:
            for a in ALPHAS:
                fv = a * pv + (1 - a) * transform(kind, dv, lam)
                g = kaggle_map(fv, yv)
                if best is None or g > best[0] + 1e-9:
                    best = (g, a, lam)
                v = nll(fv.ravel(), yv.ravel())
                if best_nll is None or v < best_nll[0] - 1e-12:
                    best_nll = (v, a, lam)
        _, a_sel, lam_sel = best
        curve = []
        for a in ALPHAS:
            fv = a * pv + (1 - a) * transform(kind, dv, lam_sel)
            ft = a * pt + (1 - a) * transform(kind, dt, lam_sel)
            theta, _ = fit('temperature', logit(fv.ravel()), fv.ravel(), yv.ravel(), 1, rng)
            ft_cal = apply('temperature', theta, logit(ft.ravel()), ft.ravel())
            raw = calibration_metrics(ft.ravel(), yt.ravel())
            row = {'alpha': float(a), **geometry(ft, yt),
                   'ece_raw_pct': raw['ece_class1_pct'], 'nll_raw': raw['nll'],
                   'min_prob_background_pct50': float(np.median(ft[yt == 0])),
                   'post_fusion_T': float(theta[0]),
                   'ece_post_fusion_ts_pct': 100 * ece_from_stats(bin_stats(ft_cal, yt.ravel())),
                   'nll_post_fusion_ts': nll(ft_cal, yt.ravel())}
            curve.append(row)
        _, a_nll, lam_nll = best_nll
        boot = {'map_selected': paired_bootstrap(pt, a_sel * pt + (1 - a_sel) * transform(kind, dt, lam_sel), yt, rng),
                'nll_selected': paired_bootstrap(pt, a_nll * pt + (1 - a_nll) * transform(kind, dt, lam_nll), yt, rng)}
        out['transforms'][kind] = {'selected_on_val': {'alpha': float(a_sel), 'lambda': lam_sel,
                                                       'val_map': best[0]},
                                   'selected_on_val_nll': {'alpha': float(a_nll), 'lambda': lam_nll,
                                                           'val_nll': float(best_nll[0])},
                                   'paired_bootstrap_vs_unfused': boot,
                                   'test_curve': curve}
        sel = next(r for r in curve if r['alpha'] == a_sel)
        base = next(r for r in curve if r['alpha'] == 1.0)
        print(f"{kind:20s} val-selected alpha={a_sel} lam={lam_sel} | test mAP {base['kaggle_map_iou50_95']:.4f}"
              f" -> {sel['kaggle_map_iou50_95']:.4f}, HD95 {base['hd95_px_both_nonempty']:.2f} -> "
              f"{sel['hd95_px_both_nonempty']:.2f}, ECE raw {base['ece_raw_pct']:.2f}% -> {sel['ece_raw_pct']:.2f}%, "
              f"after post-fusion TS {sel['ece_post_fusion_ts_pct']:.2f}% (T={sel['post_fusion_T']:.2f})")
        for which, b in boot.items():
            print(f"    {which:13s} dmAP {b['delta_map']:+.4f} {np.round(b['delta_map_ci95'], 4)}  "
                  f"dHD95 {b['delta_hd95_px']:+.2f} {np.round(b['delta_hd95_ci95'], 2)}  "
                  f"dECE {b['delta_ece_pct']:+.2f} {np.round(b['delta_ece_ci95'], 2)}")

    out['provenance'] = provenance(__file__, args.seed, {'alphas': ALPHAS.tolist(), 'lambdas': LAMBDAS, 'n_boot': N_BOOT})
    write_json(out, result_file(f'fusion_{args.dtm}', args.set))


if __name__ == '__main__':
    main()
