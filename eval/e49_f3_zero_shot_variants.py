"""Zero-shot F3 under alternative vertical sampling and amplitude mappings. GPU inference only.

Question: is the zero-shot failure on F3 (missed salt 0.84 at the TGS threshold) caused by the
appearance of the Zechstein salt itself, or by the way F3 is put into TGS form (sample interval /
frequency content and grey-level mapping)? The TGS acquisition and processing are not published,
so the right mapping is unknown; this script varies it. No training, no recalibration.
  tiles       the 588 tiles of e20 (same volume, orientation, section, lateral and depth offset),
              re-cut from the raw benchmark volumes; variant 'baseline' must reproduce the e20
              images exactly (checked)
  vertical    resampling factor s = input samples per output sample, s in {0.5, 0.75, 1.33, 2}:
              the 101-row tile covers 101 s input samples centred on the e20 tile centre (shifted
              inside the volume when needed), amplitudes by linear interpolation along depth, the
              Zechstein label by nearest sample; s < 1 stretches events (lower apparent frequency),
              s > 1 compresses them. Grey levels by the e20 survey-level linear map.
  amplitude   at s = 1: (a) per-tile standardisation, grey = 121.57 + 41.75 (amp - tile mean) /
              tile sd; (b) survey-level histogram match, F3 amplitude quantiles (every 10th inline
              of the three volumes) mapped to the grey-level quantiles of every 8th TGS training
              image (1001 quantiles, monotone); (c) reversed polarity, grey = 121.57 - 41.75 amp / sd
  model       deployed ensemble (set v2_mtl_cnaug_long), its TGS RCPS alpha = 0.10 threshold
  scored      all 588 tiles and the 284 test-volume tiles: mAP at 0.5, IoU on salt tiles, missed
              salt at the TGS threshold (mean over salt tiles), salt precision and predicted area
              over true area at that threshold, predicted and true salt share, mean ensemble MI
Output: results/f3_zero_shot_variants_<set>.json
"""
import argparse
import json
import os

import numpy as np

from common import RESULTS_DIR, cached_members, data_module, provenance, result_file, seed_everything, sigmoid, write_json
from e20_f3_prepare import SALT_CLASS, SRC, TGS_MEAN, TGS_STD, TILE, VOLUMES
from e21_f3_zero_shot import TILES

FACTORS = (0.5, 0.75, 1.33, 2.0)


def section(vols, v, orient, idx):
    seis, lab = vols[v]
    s = np.asarray(seis[idx] if orient == 'inline' else seis[:, idx]).T
    l = np.asarray(lab[idx] if orient == 'inline' else lab[:, idx]).T
    return s, l


def cut(sec, lsec, d0, x0, s):
    """101 x 101 amplitude window and salt mask with vertical resampling factor s."""
    if s == 1:
        return sec[d0:d0 + TILE, x0:x0 + TILE], lsec[d0:d0 + TILE, x0:x0 + TILE] == SALT_CLASS
    n = sec.shape[0]
    span = (TILE - 1) * s
    start = np.clip(d0 + (TILE - 1) / 2 - span / 2, 0, n - 1 - span)
    pos = start + np.arange(TILE) * s
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo)[:, None]
    amp = (1 - w) * sec[lo, x0:x0 + TILE] + w * sec[hi, x0:x0 + TILE]
    near = np.clip(np.round(pos).astype(int), 0, n - 1)
    return amp, lsec[near, x0:x0 + TILE] == SALT_CLASS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    seed_everything(0)
    from e14_conformal import costs
    from e17_shift_gate import Runner, entropy_bits
    from src.datasets.salt_dataset import SaltDataset
    from src.utils.metric import indiv_scores

    t = np.load(TILES)
    meta = list(zip(t['volume'], t['orientation'], t['section'], t['lateral'], t['depth']))
    if args.smoke:
        meta, ref_imgs = meta[:24] + meta[-12:], np.r_[t['images'][:24], t['images'][-12:]]
    else:
        ref_imgs = t['images']
    test_vol = np.array([m[0] != 'train' for m in meta])
    vols = {k: (np.load(f'{SRC}/{v}_seismic.npy', mmap_mode='r'), np.load(f'{SRC}/{v}_labels.npy', mmap_mode='r'))
            for k, v in VOLUMES.items()}
    sd = float(np.sqrt(np.mean([np.mean(np.asarray(s[::5]) ** 2) for s, _ in vols.values()])))

    dm = data_module(batch_size=16)
    tgs_grey = np.concatenate([np.asarray(dm.datasets[0][i]['input'])[..., 0].ravel()
                               for i in range(0, len(dm.datasets[0]), 8)]).astype(np.float64)
    qs = np.linspace(0, 1, 1001)
    f3_amp = np.concatenate([np.asarray(s[::10]).ravel() for s, _ in vols.values()])
    q_f3, q_tgs = np.quantile(f3_amp, qs), np.quantile(tgs_grey, qs)
    del f3_amp

    linear = lambda a: TGS_MEAN + TGS_STD * a / sd
    maps = {'baseline': (1, linear),
            'per_tile_standardised': (1, lambda a: TGS_MEAN + TGS_STD * (a - a.mean()) / (a.std() + 1e-12)),
            'histogram_matched': (1, lambda a: np.interp(a, q_f3, q_tgs)),
            'polarity_reversed': (1, lambda a: TGS_MEAN - TGS_STD * a / sd)}
    for s in FACTORS:
        maps[f'vertical_x{s}'] = (s, linear)

    # one pass over the sections: each raw section is read once, every variant cut from it
    imgs = {k: [None] * len(meta) for k in maps}
    masks = {k: [None] * len(meta) for k in maps}
    by_sec = {}
    for i, (v, o, idx, x0, d0) in enumerate(meta):
        by_sec.setdefault((v, o, int(idx)), []).append(i)
    for key, ids in by_sec.items():
        sec, lsec = section(vols, *key)
        for i in ids:
            x0, d0 = int(meta[i][3]), int(meta[i][4])
            for name, (fac, fmap) in maps.items():
                amp, m = cut(sec, lsec, d0, x0, fac)
                imgs[name][i] = np.clip(fmap(amp), 0, 255).round().astype(np.uint8)
                masks[name][i] = (m * 255).astype(np.uint8)
        del sec, lsec
    variants = {k: (np.stack(imgs[k]), np.stack(masks[k])) for k in maps}
    del imgs, masks
    base_diff = int(np.abs(variants['baseline'][0].astype(int) - ref_imgs.astype(int)).max())
    print('baseline vs e20 images, max abs grey difference:', base_diff, flush=True)

    conf = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))))['regimes']['ensemble']
    r = conf['rcps']['0.1']
    thr = 1 - r['lambda_hat'] if 'lambda_hat' in r else r['probability_threshold']  # clean file stores the threshold
    members = cached_members(args.set)
    runner = Runner(members)
    out = {'set': args.set, 'members': members, 'tgs_threshold_rcps_0.1': thr, 'n_tiles': len(meta),
           'n_test_volume_tiles': int(test_vol.sum()), 'baseline_max_abs_grey_difference_to_e20': base_diff,
           'amplitude_sd_f3': sd, 'variants': {}}
    for name, (imgs, masks) in variants.items():
        items = [{'input': np.repeat(im[..., None], 3, -1), 'mask': m, 'z': 0} for im, m in zip(imgs, masks)]
        ds = SaltDataset(items, dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
        x = np.stack([np.asarray(ds[i]['input']) for i in range(len(ds))]).astype(np.float32)
        y = np.stack([np.asarray(ds[i]['mask']) for i in range(len(ds))]) > 0
        y = y[:, 0] if y.ndim == 4 else y
        zs, mis = [], []
        for s0 in range(0, len(x), 100):
            run = runner(x[s0:s0 + 100])
            ps = sigmoid(run['z'])
            zs.append(ps.mean(0))
            pm = ps.mean(0)
            mis.append((entropy_bits(pm) - entropy_bits(ps).mean(0)).mean((1, 2)))
        p, mi = np.concatenate(zs), np.concatenate(mis)
        res = {'grey_mean': float(imgs.mean()), 'grey_std': float(imgs.std())}
        for part, sel in (('all', np.ones(len(p), bool)), ('test_volumes', test_vol)):
            pp, yy = p[sel], y[sel]
            salt = yy.reshape(len(yy), -1).any(1)
            pred = pp >= 0.5
            inter = (pred & yy).reshape(len(yy), -1).sum(1)
            union = (pred | yy).reshape(len(yy), -1).sum(1)
            missed = [1 - (pp[i][yy[i]] >= thr).mean() for i in np.flatnonzero(salt)]
            c = costs(pp, yy, thr)
            res[part] = {'n_tiles': int(sel.sum()), 'n_salt_tiles': int(salt.sum()),
                         'map_at_0.5': float(indiv_scores(yy.astype(np.uint8), pred.astype(np.uint8)).mean()),
                         'iou_salt_tiles_at_0.5': float((inter[salt] / np.maximum(union[salt], 1)).mean()),
                         'missed_salt_at_tgs_threshold': float(np.mean(missed)),
                         'salt_precision_at_tgs_threshold': c['salt_precision'],
                         'area_ratio_at_tgs_threshold': c['predicted_area_over_gt_area'],
                         'predicted_salt_share_at_0.5': float(pred.mean()), 'true_salt_share': float(yy.mean()),
                         'mean_ensemble_mi_bits': float(mi[sel].mean())}
        out['variants'][name] = res
        r = res['test_volumes']
        print(f"{name:24s} grey {res['grey_mean']:.1f}/{res['grey_std']:.1f} | test vols: missed {r['missed_salt_at_tgs_threshold']:.3f} "
              f"prec {r['salt_precision_at_tgs_threshold']:.2f} mAP {r['map_at_0.5']:.3f} IoU {r['iou_salt_tiles_at_0.5']:.3f} "
              f"pred share {r['predicted_salt_share_at_0.5']:.3f} (true {r['true_salt_share']:.3f}) MI {r['mean_ensemble_mi_bits']:.4f}",
              flush=True)
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'factors': FACTORS})
    if not args.smoke:
        write_json(out, result_file('f3_zero_shot_variants', args.set))


if __name__ == '__main__':
    main()
