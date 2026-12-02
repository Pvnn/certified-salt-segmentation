"""Additional checks (CPU, from cached outputs). Deployed model by default.

  selection   is calibrating on the validation split (which also selected the checkpoint)
              biased? R = 500 random halves of the salt test images: RCPS / CRC (alpha 0.10)
              calibrated on one half, scored on the other half, against the published
              validation-calibrated threshold scored on the same half
  mmd7        MMD monitor on the same seven per-tile statistics as the KS monitor
              (standardized by the reference), Gaussian kernel, median bandwidth, 200
              permutations, alarm if p < 0.01; n = 50, 200 batches per condition
  f3_cost     RCPS versus CRC at alpha 0.10 on F3 after adaptation (from e34): threshold,
              missed salt, precision, salt-free tiles with salt, mAP
  monitor_after_power   power of the post-adaptation monitor against TGS tiles (from e34)
"""
import argparse
import json
import os

import numpy as np

from common import RESULTS_DIR, cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, write_json
from e14_conformal import crc_lambda, loss_curves, rcps_lambda
import e35_monitor_extended as e35

ALPHA = 0.10


def ensemble(split, set_name):
    members = cached_members(set_name)
    get = lambda k: np.load(os.path.join(cache_dir(set_name), f'{split}_{k}.npy'))
    y = get('mask').astype(bool)
    p = np.mean([sigmoid(get(f'z_det_{m}').astype(np.float32)) for m in members], 0)
    return p, y


def selection(set_name, rng, R=500):
    pv, yv = ensemble('val', set_name)
    pt, yt = ensemble('test', set_name)
    Lv = loss_curves(pv[yv.reshape(len(yv), -1).any(1)], yv[yv.reshape(len(yv), -1).any(1)])
    st = yt.reshape(len(yt), -1).any(1)
    Lt = loss_curves(pt[st], yt[st])
    lam_v = {'rcps': rcps_lambda(Lv, ALPHA), 'crc': crc_lambda(Lv, ALPHA)}
    out = {'n_val_salt': int(len(Lv)), 'n_test_salt': int(len(Lt)),
           'val_missed_at_val_rcps': float(Lv[:, int(round(lam_v['rcps'] * 1000))].mean()),
           'test_missed_at_val_rcps': float(Lt[:, int(round(lam_v['rcps'] * 1000))].mean()),
           'val_threshold': {m: float(1 - l) for m, l in lam_v.items()}}
    acc = {k: [] for k in ('rcps_val', 'rcps_test', 'crc_val', 'crc_test', 'thr_rcps_test', 'thr_crc_test')}
    n = len(Lt)
    for _ in range(R):
        perm = rng.permutation(n); cal, ev = perm[:n // 2], perm[n // 2:]
        for m, f in (('rcps', rcps_lambda), ('crc', crc_lambda)):
            lam = f(Lt[cal], ALPHA)
            acc[f'{m}_test'].append(Lt[ev][:, int(round(lam * 1000))].mean())
            acc[f'thr_{m}_test'].append(1 - lam)
            acc[f'{m}_val'].append(Lt[ev][:, int(round(lam_v[m] * 1000))].mean())
    for k, v in acc.items():
        v = np.array(v)
        out[k] = {'mean': float(v.mean()), 'share_above_alpha': float((v > ALPHA).mean())} if 'thr' not in k else \
            {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max())}
    return out


def mmd7(set_name, rng):
    conds = e35.load(os.path.join(cache_dir(set_name), 'monitor_extended_stats.npz'))
    ref = conds.pop('reference (validation)')
    R = np.stack([ref[k] for k in e35.STATS], 1)
    mu, sd = R.mean(0), R.std(0) + 1e-9
    m = e35.MMD(R)            # standardizes internally with the reference mean and sd
    out = {}
    for name, c in conds.items():
        X = np.stack([c[k] for k in e35.STATS], 1)
        out[name] = m.rate(X, rng)
        print(f'mmd7 {name:26s} {out[name]:.3f}', flush=True)
    return out


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    args = ap.parse_args()
    seed_everything(0)
    rng = np.random.default_rng(37)
    out = {'set': args.set, 'alpha': ALPHA}
    out['selection'] = selection(args.set, rng)
    print(json.dumps(out['selection'], indent=1), flush=True)

    blk = json.load(open(os.path.join(RESULTS_DIR, result_file('f3_blocked', args.set))))
    f3 = {}
    keys = ('threshold', 'missed_salt', 'salt_precision', 'empty_images_with_predicted_salt', 'kaggle_map',
            'predicted_area_over_gt_area')
    for K, rows in blk['protocol_P'].items():
        f3[f'P_{K}'] = [{m: {k: r['finetuned']['heldout'][f'{m}_0.1'][k] for k in keys} for m in ('rcps', 'crc')}
                        | {'monitor_power_tgs': r['monitor_after_adaptation']['power_tgs_test'],
                           'monitor_false_alarm_f3': r['monitor_after_adaptation']['false_alarm_heldout_f3']}
                        for r in rows]
    for K, rows in blk['protocol_T'].items():
        f3[f'T_{K}'] = [{m: {k: r['finetuned_train_volume_thresholds_on_eval'][f'{m}_0.1'][k] for k in keys}
                         for m in ('rcps', 'crc')} for r in rows]
    out['f3_cost'] = f3
    for k, rows in f3.items():
        for r in rows:
            print(k, {m: {kk: round(v, 3) for kk, v in r[m].items()} for m in ('rcps', 'crc')},
                  r.get('monitor_power_tgs', ''))

    out['clean_false_alarm_pooled_n50'] = {'alarms': 16 + 6, 'batches': 1000, 'rate': 0.022, 'wilson95': wilson(22, 1000),
                                          'note': 'e27 draw 16/500, e35 draw 6/500'}
    out['mmd7'] = mmd7(args.set, rng)
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0)
    write_json(out, result_file('deployed_checks', args.set))


if __name__ == '__main__':
    main()
