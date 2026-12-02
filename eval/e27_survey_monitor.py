"""Survey-level shift monitor (framework item F9). GPU feature pass, then CPU.

Design fixed before any result. A per-tile gate (e17) misses
shifts that make tiles look MORE typical; a survey is a batch of tiles, and a two-sample
test of the batch against clean reference tiles is two-sided and pools evidence.
  reference   the 360 clean TGS validation tiles
  statistics  per tile, label-free: maha, gda, knn (encoder feature, e17 densities fitted on
              the clean training split), amplitude (column unevenness, e17), ens_mi,
              ens_entropy (image means), pred_share (share of pixels with ensemble P >= 0.5)
  test        two-sided two-sample Kolmogorov-Smirnov test per statistic (asymptotic p);
              alarm if min p x 7 < 0.01 (Bonferroni)
  batches     n = 10, 25, 50, 100 tiles without replacement, B = 500 per condition, seed 0
  conditions  clean TGS test (false-alarm rate); the 6 e07 perturbations and the e17
              coherent-noise sweep on the TGS test tiles, same seeds as e17 (power); F3, all
              588 tiles (power)
Secondary, per tile (exploratory, motivated by e17): two-sided gate, flag a tile if the
feature score or the amplitude score lies outside the central 95% of its validation scores;
flag rate and ensemble RCPS (alpha 0.10) missed salt on the accepted salt tiles.
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.stats import ks_2samp
from tqdm import tqdm

from common import RESULTS_DIR, cached_members, data_module, provenance, result_file, seed_everything, sigmoid, write_json
from e07_ood import PERTURBATIONS, entropy_bits, perturb
from e10_coherent_noise import AMPLITUDES, WAVELENGTHS, add_coherent_noise
from e14_conformal import loss_curves
from e17_shift_gate import ALPHA, Density, Runner, image_scores
from e21_f3_zero_shot import f3_images
from src.datasets.salt_dataset import SaltDataset

STATS = ('maha', 'gda', 'knn', 'amplitude', 'ens_mi', 'ens_entropy', 'pred_share')
BATCH_SIZES = (10, 25, 50, 100)
N_BATCHES = 500
FA_LEVEL = 0.01
GATE_FEATS = ('maha', 'gda', 'knn')


def tile_stats(runner, images, dens):
    run = runner(images)
    s = image_scores(run, images, dens)
    p = sigmoid(run['z']).mean(0)
    s['ens_entropy'] = entropy_bits(p).mean((1, 2))
    s['pred_share'] = (p >= 0.5).mean((1, 2))
    return {k: s[k] for k in STATS}, p


def monitor(ref, cond, rng, n_batches):
    """Alarm rate per batch size, and how often each statistic is significant (Bonferroni) at n = 50."""
    n_tiles = len(cond[STATS[0]])
    out = {}
    for n in BATCH_SIZES:
        if n > n_tiles:
            continue
        alarms, fired = 0, np.zeros(len(STATS))
        for _ in range(n_batches):
            idx = rng.choice(n_tiles, n, replace=False)
            p = np.array([ks_2samp(ref[k], cond[k][idx], method='asymp').pvalue for k in STATS])
            sig = p * len(STATS) < FA_LEVEL
            alarms += int(sig.any())
            fired += sig
        out[str(n)] = {'alarm_rate': alarms / n_batches,
                       'statistic_rate': {k: float(v / n_batches) for k, v in zip(STATS, fired)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='tiny subsets, few batches, no output file')
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    n_batches = 20 if args.smoke else N_BATCHES
    members = cached_members(args.set)
    with open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))) as f:
        thr = json.load(f)['regimes']['ensemble']['rcps'][ALPHA]['probability_threshold']
    col = int(round((1 - thr) * 1000))

    dm = data_module(batch_size=16)
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    items = [train_ds[i] for i in tqdm(range(600) if args.smoke else range(len(train_ds)), desc='train images')]
    train = np.stack([np.asarray(it['input']) for it in items])
    train_cls = np.array([int(np.asarray(it['mask']).sum() > 0) for it in items])
    del items
    val = torch.cat([b['input'] for b in dm.val_dataloader()]).numpy()
    batches = list(dm.test_dataloader())
    test = torch.cat([b['input'] for b in batches]).numpy()
    y = torch.cat([b['mask'] for b in batches]).numpy() > 0
    x_f3, y_f3, _ = f3_images(dm, args.smoke)
    if args.smoke:
        val, test, y = val[:120], test[:120], y[:120]

    runner = Runner(members)
    dens = Density(runner(train, members=False)['feat'], train_cls)
    del train
    ref, _ = tile_stats(runner, val, dens)
    lo = {k: float(np.quantile(ref[k], 0.025)) for k in GATE_FEATS + ('amplitude',)}
    hi = {k: float(np.quantile(ref[k], 0.975)) for k in GATE_FEATS + ('amplitude',)}
    outside = lambda s, k: (s[k] < lo[k]) | (s[k] > hi[k])

    def per_tile_gate(s, p, yy):
        salt = yy.reshape(len(yy), -1).any(1)
        miss = loss_curves(p[salt], yy[salt])[:, col]
        row = {'missed_salt_all': float(miss.mean())}
        for g in GATE_FEATS:
            flag = outside(s, g) | outside(s, 'amplitude')
            acc = ~flag[salt]
            row[f'{g}+amplitude'] = {'flag_rate': float(flag.mean()),
                                     'missed_salt_accepted': float(miss[acc].mean()) if acc.any() else None}
        return row

    out = {'set': args.set, 'members': members, 'statistics': list(STATS), 'batch_sizes': list(BATCH_SIZES),
           'n_batches': n_batches, 'false_alarm_level': FA_LEVEL, 'rcps_alpha': float(ALPHA), 'rcps_threshold': thr,
           'two_sided_gate_bounds_val': {'q025': lo, 'q975': hi}, 'conditions': []}

    def run_condition(label, images, yy, **extra):
        s, p = tile_stats(runner, images, dens)
        row = {'label': label, 'n_tiles': int(len(images)), **extra, 'monitor': monitor(ref, s, rng, n_batches),
               'per_tile_two_sided_gate': per_tile_gate(s, p, yy)}
        m = row['monitor']
        print(f"{label:26s} alarm rate " + ' '.join(f"n={n}: {v['alarm_rate']:.2f}" for n, v in m.items())
              + f" | per-tile flag (maha) {row['per_tile_two_sided_gate']['maha+amplitude']['flag_rate']:.2f}")
        out['conditions'].append(row)

    run_condition('clean TGS test', test, y)
    for kind in (PERTURBATIONS[:2] if args.smoke else PERTURBATIONS):
        prng = np.random.default_rng([args.seed, PERTURBATIONS.index(kind)])
        run_condition(kind, np.stack([perturb(test[i], kind, prng)[0] for i in range(len(test))]).astype(np.float32), y)
    for wavelength in (WAVELENGTHS[:1] if args.smoke else WAVELENGTHS):
        for amp in (AMPLITUDES[3:4] if args.smoke else AMPLITUDES[1:]):
            prng = np.random.default_rng([args.seed, int(amp * 1000), wavelength])
            run_condition(f'coherent A={amp} L={wavelength}',
                          add_coherent_noise(test, amp, wavelength, prng).astype(np.float32), y,
                          amplitude=amp, wavelength_px=wavelength)
    run_condition('F3 (all tiles)', x_f3, y_f3)

    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed)
    if not args.smoke:
        write_json(out, result_file('survey_monitor', args.set))


if __name__ == '__main__':
    main()
