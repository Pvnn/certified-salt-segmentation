"""MMD survey monitor of the clean protocol on the F3 tiles, zero-shot (GPU feature pass, then CPU).

Same monitor as e48 (seven per-tile statistics; encoder densities fitted on the clean train part;
reference = the 300 clean calibration tiles; Gaussian-kernel MMD, 200 permutations, alarm at
p < 0.01, batches of 50), applied to all 588 F3 tiles of e20 through the zero-shot clean ensemble
(set v2_mtl_cnaug_long_clean). Batches as e42.f3_batches: 500 random batches of all tiles, and per
volume and orientation every window of 50 consecutive tiles in survey order (section, lateral,
depth) plus 500 random batches of that pool. The reference statistics are recomputed here and
compared with e48's cache (they must agree up to GPU nondeterminism).
Output: results/clean_f3_monitor_<set>.json; statistics in <cache>/clean_f3_monitor_stats.npz.
Run with SALT_SPLIT=clean.
"""
import argparse
import os

import numpy as np

from common import cache_dir, provenance, result_file, seed_everything, write_json

SET = 'v2_mtl_cnaug_long_clean'
SEED = 58


def gpu_pass(cache, smoke):
    import torch
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    from common import data_module, model_set, sigmoid
    from e07_ood import entropy_bits
    from e17_shift_gate import Density, Runner, image_scores
    from e21_f3_zero_shot import f3_images
    from e35_monitor_extended import STATS
    from src.datasets.salt_dataset import SaltDataset

    dm = data_module(batch_size=16, split='clean')
    runner = Runner(model_set(SET))
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    feats, cls, seen = [], [], 0
    for b in tqdm(DataLoader(train_ds, batch_size=64), desc='train features'):
        x = b['input'].numpy()
        feats.append(runner(x, members=False)['feat'])
        cls.append((b['mask'].numpy().reshape(len(x), -1) > 0).any(1).astype(int))
        seen += len(x)
        if smoke and seen >= 256:
            break
    dens = Density(np.concatenate(feats), np.concatenate(cls))
    del feats

    def stats(imgs):
        out = {}
        for s0 in range(0, len(imgs), 100):
            run = runner(imgs[s0:s0 + 100])
            s = image_scores(run, imgs[s0:s0 + 100], dens)
            p = sigmoid(run['z']).mean(0)
            s['ens_entropy'] = entropy_bits(p).mean((1, 2))
            s['pred_share'] = (p >= 0.5).mean((1, 2))
            for k in STATS:
                out.setdefault(k, []).append(np.asarray(s[k], np.float64))
        return {k: np.concatenate(v) for k, v in out.items()}

    cal = np.concatenate([b['input'].numpy() for b in dm.calib_dataloader()]).astype(np.float32)
    x_f3, _, _ = f3_images(dm, smoke)
    if smoke:
        cal = cal[:64]
    conds = {'reference (calibration)': stats(cal), 'F3 (all tiles)': stats(x_f3)}
    del runner
    torch.cuda.empty_cache()
    np.savez_compressed(cache, **{f'{c}|{k}': v for c, d in conds.items() for k, v in d.items()})
    return conds


def main():
    import e42_mmd_monitor_final as e42
    from e39_clean_protocol import load_stats
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    seed_everything(SEED)
    cdir = cache_dir(SET)
    cache = os.path.join(cdir, 'clean_f3_monitor_smoke.npz' if args.smoke else 'clean_f3_monitor_stats.npz')
    conds = gpu_pass(cache, args.smoke)
    r3, _ = load_stats(os.path.join(cdir, 'clean_monitor_r3_stats.npz'))
    ref_old = r3['reference (calibration)']
    check = {k: float(np.max(np.abs(ref_old[k][:len(conds['reference (calibration)'][k])] - conds['reference (calibration)'][k])))
             for k in e42.STATS}
    print('max abs difference of the reference statistics to e48', check, flush=True)
    if args.smoke:
        return
    mmd = e42.MMD7(e42.matrix(ref_old))                 # the reference of record (e48)
    rng = np.random.default_rng(SEED)
    out = {'set': SET, 'reference': 'clean calibration part (e48 cache)', 'reference_check_vs_e48': check,
           'n': e42.N, 'level': e42.LEVEL, 'permutations': e42.PERM, 'f3': e42.f3_batches(mmd, conds['F3 (all tiles)'], rng)}
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, SEED)
    write_json(out, result_file('clean_f3_monitor', SET))


if __name__ == '__main__':
    main()
