"""Control for e34 protocol T: same labelled tiles, random split instead of a split by section. GPU, ~70 min.

e34 protocol T draws inline tiles of the F3 training volume by section (K = 100 or all 164,
same seeds) and splits them into fine-tuning and calibration halves by whole section, so no
calibration tile shares a sample with a fine-tuning tile. Here the labelled set is identical
(same take_blocks call and seeds), and only the split changes: the tiles are split at random,
stratified by salt, as in the first F3 experiments (e28). Neighbouring tiles of a section
(lateral step 50, width 101) then fall into both halves. Everything else is as in e34:
fine-tuning (400 steps, TGS replay), RCPS / CRC thresholds from the calibration salt tiles,
missed salt and cost on the inline tiles of the test volumes. Any difference from e34 protocol T
is therefore due to the split rule alone.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import e28_f3_adapt as e28
import e34_f3_blocked as e34
from common import (RESULTS_DIR, cached_members, data_module, load_model, provenance, result_file, seed_everything,
                    sigmoid, write_json)
from e14_conformal import loss_curves
from e21_f3_zero_shot import TILES
from src.datasets.salt_dataset import SaltDataset
from src.utils.metric import indiv_scores


def random_halve(lab, salt, rng):
    ft, cal = [], []
    for stratum in (lab[salt[lab]], lab[~salt[lab]]):
        s = rng.permutation(stratum)
        ft += list(s[:len(s) // 2]); cal += list(s[len(s) // 2:])
    return np.array(ft, int), np.array(cal, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    ks, draws = (e34.KS_T[:1], e34.DRAWS[:1]) if args.smoke else (e34.KS_T, e34.DRAWS)
    if args.smoke:
        e28.STEPS = 5
    seed_everything(0)
    members = cached_members(args.set)
    block, ov = e34.footprints()
    dm = data_module(batch_size=16)
    ds_tgs_train = SaltDataset(dm.datasets[0], 101, 101, dm.train_transform, 'signed')
    x_tgs, y_tgs = e28.stack(dm.test_dataset)
    items, vol, salt = e28.f3_items()
    x_all, y_all = e28.stack(SaltDataset(items, 101, 101, dm.valid_transform))
    inline = np.load(TILES)['orientation'] == 'inline'
    ev = np.flatnonzero((vol != 'train') & inline)
    pool_train = np.flatnonzero((vol == 'train') & inline)

    out = {'set': args.set, 'members': members, 'steps': e28.STEPS, 'split': 'random tile split, stratified by salt',
           'protocol_T_random': {}}
    for K in ks:
        rows = []
        for r in draws:
            rng = np.random.default_rng([r, K, 43])                       # same stream as e34 protocol T
            lab = pool_train if K >= len(pool_train) else e34.take_blocks(pool_train, block, rng, salt, K)
            ft, cal = random_halve(lab, salt, np.random.default_rng([r, K, 36]))
            cs = cal[salt[cal]]
            shared = int(sum(ov[c, ft].any() for c in cs))
            t0 = time.time()
            ds_f3 = SaltDataset([items[i] for i in ft], 101, 101, dm.train_transform, 'signed')
            tuned = [e28.finetune(m, ds_f3, ds_tgs_train, seed=7000 + 1000 * r + K + j) for j, m in enumerate(members)]
            z, zt = e28.predict(tuned, x_all), e28.predict(tuned, x_tgs)
            del tuned
            torch.cuda.empty_cache()
            p = sigmoid(z).mean(0)
            thr = e34.thresholds(loss_curves(p[cs], y_all[cs]))
            # how much more certain the model is on its calibration tiles than on the evaluation tiles
            ev_s = ev[salt[ev]]
            row = {'draw': r, 'n_labelled': int(len(lab)), 'n_finetune': int(len(ft)), 'n_calibration': int(len(cal)),
                   'n_calibration_salt': int(len(cs)), 'calibration_salt_tiles_sharing_samples_with_finetune': shared,
                   'mean_missed_at_0.5_calibration_salt': float(loss_curves(p[cs], y_all[cs])[:, 500].mean()),
                   'mean_missed_at_0.5_eval_salt': float(loss_curves(p[ev_s], y_all[ev_s])[:, 500].mean()),
                   'thresholds_on_eval': e34.score_all(p[ev], y_all[ev], thr),
                   'tgs_map_after': float(indiv_scores(y_tgs.astype(np.uint8),
                                                       (sigmoid(zt).mean(0) >= 0.5).astype(np.uint8)).mean()),
                   'minutes': (time.time() - t0) / 60}
            rows.append(row)
            a = row['thresholds_on_eval']['rcps_0.1']
            print(f"T-random K={K} draw {r}: cal {len(cal)} ({len(cs)} salt, {shared} share samples with ft) | "
                  f"missed@0.5 cal {row['mean_missed_at_0.5_calibration_salt']:.3f} eval "
                  f"{row['mean_missed_at_0.5_eval_salt']:.3f} | RCPS 0.1 thr {a['threshold']:.3f} missed on eval "
                  f"{a['missed_salt']:.3f} prec {a['salt_precision']:.2f} | {row['minutes']:.1f} min", flush=True)
            out['protocol_T_random'][str(K)] = rows
            if not args.smoke:                                       # save after every draw
                out['provenance'] = provenance(__file__, 0, {'tiles': TILES})
                write_json(out, result_file('f3_random_split_control', args.set))
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'tiles': TILES})
    if not args.smoke:
        write_json(out, result_file('f3_random_split_control', args.set))


if __name__ == '__main__':
    main()
