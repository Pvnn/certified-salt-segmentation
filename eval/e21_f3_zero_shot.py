"""Zero-shot transfer to a real survey: TGS-trained models on Netherlands F3 salt tiles (E7). GPU.

Tiles from e20_f3_prepare.py (Zechstein = salt; 101 x 101; one third salt-free), passed
through the same validation transform as the TGS images. All models, calibrators,
thresholds and gate statistics are fitted on TGS only, except the explicitly
recalibrated conformal threshold below.
  segmentation      Kaggle mAP, IoU on salt tiles (single model = first member; ensemble)
  calibration       ECE, NLL, Brier raw and with the TGS-validation temperature
                    (results/calibration_<set>.json)
  shift detection   image-level AUROC, TGS test (clean) vs F3, of the e17 scores (maha, gda,
                    knn, amplitude, edge_mean, ens_mi, det_entropy), and the flag rate of the
                    e17 gates (95th percentile of TGS validation scores)
  conformal         missed-salt fraction on F3 salt tiles at the ensemble RCPS / CRC thresholds
                    calibrated on TGS validation; then RCPS / CRC recalibrated on the tiles of
                    the F3 benchmark's training volume and evaluated on its test1 + test2
                    volumes (no spatial overlap with the calibration tiles)
  referral          AURC and mAP of accepted tiles at 50% / 90% coverage, by ensemble MI,
                    ensemble entropy and random order
  pixel errors      error-detection AUROC of ensemble entropy, F3 vs TGS test
Labels are the Zechstein interval, not traced salt boundaries: no boundary metrics.
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from common import (RESULTS_DIR, ROOT, bin_stats, brier, cached_members, data_module, ece_from_stats, nll,
                    provenance, result_file, seed_everything, sigmoid, write_json)
from e14_conformal import crc_lambda, loss_curves, rcps_lambda
from e15_selective import aurc, rc_curve
from e17_shift_gate import Density, Runner, entropy_bits, image_scores
from src.datasets.salt_dataset import SaltDataset
from src.utils.metric import indiv_scores

TILES = os.path.join(ROOT, 'data_external', 'f3_facies', 'tiles', 'f3_tiles.npz')
ALPHAS = (0.05, 0.10, 0.20)
N_SUB = 400_000


def f3_images(dm, smoke):
    d = np.load(TILES)
    items = [{'input': np.repeat(im[..., None], 3, -1), 'mask': m, 'z': 0} for im, m in zip(d['images'], d['masks'])]
    if smoke:
        items, vol = items[:48] + items[-24:], np.r_[d['volume'][:48], d['volume'][-24:]]
    else:
        vol = d['volume']
    ds = SaltDataset(items, dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    x = np.stack([np.asarray(ds[i]['input']) for i in range(len(ds))]).astype(np.float32)
    y = np.stack([np.asarray(ds[i]['mask']) for i in range(len(ds))]) > 0
    return x, y, vol


def seg_cal(p, y, temp_z=None):
    pred = p >= 0.5
    salt = y.reshape(len(y), -1).any(1)
    inter = (pred & y).reshape(len(y), -1).sum(1)
    union = (pred | y).reshape(len(y), -1).sum(1)
    out = {'kaggle_map': float(indiv_scores(y.astype(np.uint8), pred.astype(np.uint8)).mean()),
           'iou_salt_tiles': float((inter[salt] / np.maximum(union[salt], 1)).mean()),
           'ece_pct': 100 * ece_from_stats(bin_stats(p.ravel(), y.ravel().astype(float))),
           'nll': nll(p.ravel(), y.ravel().astype(float)), 'brier': brier(p.ravel(), y.ravel().astype(float)),
           'predicted_salt_share': float(pred.mean()), 'true_salt_share': float(y.mean())}
    if temp_z is not None:
        q = sigmoid(temp_z)
        out.update({'ece_pct_ts': 100 * ece_from_stats(bin_stats(q.ravel(), y.ravel().astype(float))),
                    'nll_ts': nll(q.ravel(), y.ravel().astype(float))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='tiny subsets, no output file')
    ap.add_argument('--fit-split', default='val',
                    help="part that fits the gate thresholds: val (original) or calibration (clean protocol)")
    args = ap.parse_args()
    from common import check_fit_split, fit_loader
    check_fit_split(args.fit_split)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    members = cached_members(args.set)
    cal_path = os.path.join(RESULTS_DIR, result_file('calibration', args.set))
    if os.path.exists(cal_path):
        cal = json.load(open(cal_path))
        temps = {r: cal['regimes'][r]['calibrators']['temperature']['theta'][0] for r in ('deterministic', 'ensemble')}
    else:   # no post-hoc calibrator fitted for this set (clean protocol): the *_ts entries equal the raw ones
        temps = {'deterministic': 1.0, 'ensemble': 1.0}
    conf = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))))['regimes']['ensemble']
    # clean-protocol file stores the probability threshold (1 - lambda) instead of lambda_hat
    lam_of = lambda r: r['lambda_hat'] if 'lambda_hat' in r else 1 - r['probability_threshold']

    dm = data_module(batch_size=16)
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    tr_idx = range(600) if args.smoke else range(len(train_ds))
    items = [train_ds[i] for i in tqdm(tr_idx, desc='TGS train')]
    train = np.stack([np.asarray(it['input']) for it in items])
    train_cls = np.array([int(np.asarray(it['mask']).sum() > 0) for it in items])
    val = torch.cat([b['input'] for b in fit_loader(dm, args.fit_split)]).numpy()
    batches = list(dm.test_dataloader())
    tgs = torch.cat([b['input'] for b in batches]).numpy()
    y_tgs = torch.cat([b['mask'] for b in batches]).numpy() > 0
    x_f3, y_f3, vol = f3_images(dm, args.smoke)
    if args.smoke:
        val, tgs, y_tgs = val[:64], tgs[:64], y_tgs[:64]

    runner = Runner(members)
    dens = Density(runner(train, members=False)['feat'], train_cls)
    s_val = image_scores(runner(val, members=False), val, dens)
    run_tgs, run_f3 = runner(tgs), runner(x_f3)
    s_tgs, s_f3 = image_scores(run_tgs, tgs, dens), image_scores(run_f3, x_f3, dens)
    q95 = {k: float(np.quantile(s_val[k], 0.95)) for k in ('maha', 'gda', 'knn', 'amplitude')}
    gates = lambda s: {f'{g}+amplitude': (s[g] > q95[g]) | (s['amplitude'] > q95['amplitude'])
                       for g in ('maha', 'gda', 'knn')}

    out = {'set': args.set, 'members': members, 'fit_split': args.fit_split, 'temperatures': temps,
           'temperature_fitted': os.path.exists(cal_path), 'n_f3_tiles': int(len(x_f3)),
           'n_f3_salt_tiles': int(y_f3.reshape(len(y_f3), -1).any(1).sum()), 'segmentation_calibration': {}}
    z_f3, z_tgs = run_f3['z'], run_tgs['z']
    p_f3, p_tgs = sigmoid(z_f3).mean(0), sigmoid(z_tgs).mean(0)
    from common import logit
    for name, pf, pt, zf, zt, t in (
            ('deterministic', sigmoid(z_f3[0]), sigmoid(z_tgs[0]), z_f3[0], z_tgs[0], temps['deterministic']),
            ('ensemble', p_f3, p_tgs, logit(p_f3), logit(p_tgs), temps['ensemble'])):
        out['segmentation_calibration'][name] = {'f3': seg_cal(pf, y_f3, zf / t), 'tgs_test': seg_cal(pt, y_tgs, zt / t)}

    out['shift_detection_auroc'] = {k: float(roc_auc_score(np.r_[np.zeros(len(tgs)), np.ones(len(x_f3))],
                                                           np.r_[s_tgs[k], s_f3[k]])) for k in s_f3}
    out['gate_flag_rate'] = {'f3': {k: float(v.mean()) for k, v in gates(s_f3).items()},
                             'tgs_test': {k: float(v.mean()) for k, v in gates(s_tgs).items()}}

    salt = y_f3.reshape(len(y_f3), -1).any(1)
    L = loss_curves(p_f3[salt], y_f3[salt])
    idx = lambda lam: int(round(lam * 1000))
    calib_vol = (vol == 'train')[salt]
    eval_vol = ~calib_vol
    out['conformal'] = {'tgs_calibrated': {}, 'f3_recalibrated': {}}
    for a in ALPHAS:
        key = str(a)
        row = {}
        for method in ('crc', 'rcps'):
            lam_tgs = lam_of(conf[method][key]) if key in conf[method] else None
            if lam_tgs is not None:
                row[method] = {'threshold': 1 - lam_tgs, 'missed_salt_f3_all': float(L[:, idx(lam_tgs)].mean()),
                               'missed_salt_f3_eval_volumes': float(L[eval_vol, idx(lam_tgs)].mean())}
        out['conformal']['tgs_calibrated'][key] = row
        rec = {}
        for method, chooser in (('crc', crc_lambda), ('rcps', rcps_lambda)):
            if calib_vol.sum() and eval_vol.sum():
                lam = chooser(L[calib_vol], a)
                rec[method] = {'threshold': float(1 - lam), 'missed_salt_f3_eval_volumes': float(L[eval_vol, idx(lam)].mean()),
                               'n_calibration_tiles': int(calib_vol.sum()), 'n_eval_tiles': int(eval_vol.sum())}
        out['conformal']['f3_recalibrated'][key] = rec

    risk = 1 - indiv_scores(y_f3.astype(np.uint8), (p_f3 >= 0.5).astype(np.uint8))
    n = len(risk)
    cov = lambda sc, c: float(1 - rc_curve(sc, risk)[max(int(round(c * n)) - 1, 0)])
    sel = {'ens_mi': s_f3['ens_mi'], 'ens_entropy': entropy_bits(p_f3).mean((1, 2)), 'random': rng.random(n)}
    out['referral'] = {k: {'aurc': aurc(v, risk), 'map_at_50': cov(v, 0.5), 'map_at_90': cov(v, 0.9)} for k, v in sel.items()}

    def pix_auroc(p, y):
        e = ((p >= 0.5) != y).ravel()
        h = entropy_bits(p).ravel()
        i = rng.choice(e.size, min(N_SUB, e.size), replace=False)
        return float(roc_auc_score(e[i], h[i]))
    out['pixel_error_auroc_ens_entropy'] = {'f3': pix_auroc(p_f3, y_f3), 'tgs_test': pix_auroc(p_tgs, y_tgs)}

    for k in ('segmentation_calibration', 'shift_detection_auroc', 'gate_flag_rate', 'conformal', 'referral',
              'pixel_error_auroc_ens_entropy'):
        print(k, json.dumps(out[k], default=lambda o: round(o, 3))[:900])
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'tiles': TILES})
    if not args.smoke:
        write_json(out, result_file('f3_zero_shot', args.set))


if __name__ == '__main__':
    main()
