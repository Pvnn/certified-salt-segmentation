"""Depth-only baseline for the F3 re-certification (depth-shortcut check). CPU.

On F3 the salt label (Zechstein interval) lies deep: no tile at the shallowest offset contains
salt, most tiles at the deepest offset do. A model could renew the certificate by learning
depth, not salt. This baseline sees no image at all. For every split of e34 (same sections,
same seeds), it estimates the salt frequency of each absolute depth sample (tile offset + row)
from the labels of the fine-tuning half and uses it as the probability for every pixel at that
depth. The same RCPS / CRC calibration and the same cost metrics as e34 are then applied on the
same held-out sections. If the depth prior certifies at a cost similar to the fine-tuned
ensemble, depth explains much of the F3 result; if it is far worse, the model uses the image.
Native 101 x 101 tiles (the e34 numbers are at 128 x 128; the comparison is approximate).
"""
import json
import numpy as np

import e34_f3_blocked as e34
from common import provenance, result_file, write_json
from e14_conformal import costs, crc_lambda, loss_curves, rcps_lambda
from e21_f3_zero_shot import TILES


def prior_probs(tiles, depth, masks, all_idx):
    rows = np.zeros(255 + 101); cnt = np.zeros(255 + 101)
    for t in tiles:
        r = depth[t] + np.arange(101)
        rows[r] += masks[t].mean(1); cnt[r] += 1
    freq = np.where(cnt > 0, rows / np.maximum(cnt, 1), 0.0)
    return {t: np.repeat(freq[depth[t] + np.arange(101)][:, None], 101, 1) for t in all_idx}


def certify(P, Y, cal, held, salt):
    cs, hs = cal[salt[cal]], held[salt[held]]
    out = {}
    for name, f in (('rcps', rcps_lambda), ('crc', crc_lambda)):
        lam = f(loss_curves(np.stack([P[t] for t in cs]), Y[cs]), 0.10)
        thr = float(1 - lam)
        p_h = np.stack([P[t] for t in held])
        r = {'threshold': thr,
             'missed_salt': float(loss_curves(np.stack([P[t] for t in hs]), Y[hs])[:, e34.e28.idx(lam)].mean())}
        r.update(costs(p_h, Y[held], thr))
        out[name] = r
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-draws', type=int, default=len(e34.DRAWS),
                    help='label draws per K (draws 0..n-1; 0-2 reproduce the 3-draw run)')
    ap.add_argument('--out-name', default='f3_depth_baseline')
    ap.add_argument('--set', default='v2_mtl_cnaug_long', help='only names the result file (the prior is model-free)')
    args = ap.parse_args()
    draws = tuple(range(args.n_draws))
    d = np.load(TILES)
    vol, depth = d['volume'], d['depth']
    Y = d['masks'] > 0
    salt = Y.reshape(len(Y), -1).any(1)
    inline = d['orientation'] == 'inline'
    block, ov = e34.footprints()
    ev = np.flatnonzero((vol != 'train') & inline)
    pool = np.flatnonzero((vol == 'train') & inline)
    out = {'salt_share_by_offset': {int(z): [int(salt[depth == z].sum()), int((depth == z).sum())]
                                    for z in np.unique(depth)}, 'P': {}, 'T': {}}
    for K in e34.KS_P:
        out['P'][str(K)] = []
        for r in draws:
            rng = np.random.default_rng([r, K, 34])
            lab = e34.take_blocks(ev, block, rng, salt, K)
            ft, cal = e34.halve(lab, block, salt, rng)
            cal = e34.purge(cal, ft, ov)
            held = e34.purge(np.setdiff1d(ev, lab), lab, ov)
            P = prior_probs(ft, depth, Y, np.r_[cal, held])
            res = certify(P, Y, cal, held, salt)
            out['P'][str(K)].append(res)
            print('P', K, r, {m: {k: round(v, 3) for k, v in x.items() if k in ('threshold', 'missed_salt', 'salt_precision', 'kaggle_map', 'empty_images_with_predicted_salt', 'predicted_area_over_gt_area')} for m, x in res.items()}, flush=True)
    for K in e34.KS_T:
        out['T'][str(K)] = []
        for r in draws:
            rng = np.random.default_rng([r, K, 43])
            lab = pool if K >= len(pool) else e34.take_blocks(pool, block, rng, salt, K)
            ft, cal = e34.halve(lab, block, salt, rng)
            cal = e34.purge(cal, ft, ov)
            P = prior_probs(ft, depth, Y, np.r_[cal, ev])
            res = certify(P, Y, cal, ev, salt)
            out['T'][str(K)].append(res)
            print('T', K, r, {m: {k: round(v, 3) for k, v in x.items() if k in ('threshold', 'missed_salt', 'salt_precision', 'kaggle_map', 'empty_images_with_predicted_salt', 'predicted_area_over_gt_area')} for m, x in res.items()}, flush=True)
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'tiles': TILES, 'draws': list(draws)})
    write_json(out, result_file(args.out_name, args.set))


if __name__ == '__main__':
    main()
