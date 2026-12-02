"""Survey monitor and guarantee, extended analyses. One GPU feature pass, then CPU.

Recomputes, for the conditions of e27 (same perturbations and seeds), the per-tile monitor
statistics, the encoder features and the per-image missed salt at the clean RCPS threshold
(alpha 0.10), caches them, and runs four analyses:
  broken      is the guarantee broken? 95% bootstrap interval (2000 resamples of salt images)
              of the mean missed salt; 'broken' if the lower bound exceeds alpha, 'holds' if
              the upper bound is below alpha, otherwise 'inconclusive'
  no_column   monitor alarm rate without the amplitude (column) statistic: six statistics,
              Bonferroni over six, level 0.01
  mixed       batches of n = 50 in which a share f = 0.1, 0.2, 0.3, 0.5 of the tiles is
              perturbed (distinct images, the rest clean); alarm rate of the seven-statistic
              monitor, and missed salt of the mixed population with its 95% interval
  mmd         a multivariate baseline: kernel two-sample test (maximum mean discrepancy,
              Gaussian kernel on standardized encoder features, median-heuristic bandwidth)
              of a batch of n = 50 against the 360 validation tiles, permutation p-value
              (200 permutations), alarm if p < 0.01; 200 batches per condition
Batches: 500 per condition (200 for mmd), without replacement, seed 0.
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import ks_2samp

from common import RESULTS_DIR, cache_dir, cached_members, data_module, provenance, result_file, seed_everything, \
    sigmoid, write_json

ALPHA, N, B, B_MMD, PERM, LEVEL = 0.10, 50, 500, 200, 200, 0.01
FRACTIONS = (0.1, 0.2, 0.3, 0.5)
STATS = ('maha', 'gda', 'knn', 'amplitude', 'ens_mi', 'ens_entropy', 'pred_share')


# ---------------------------------------------------------------- GPU pass
def compute(set_name, cache):
    import torch  # noqa: F401
    from tqdm import tqdm
    from e07_ood import PERTURBATIONS, entropy_bits, perturb
    from e10_coherent_noise import AMPLITUDES, WAVELENGTHS, add_coherent_noise
    from e14_conformal import loss_curves
    from e17_shift_gate import Density, Runner, image_scores
    from e21_f3_zero_shot import f3_images
    from src.datasets.salt_dataset import SaltDataset

    members = cached_members(set_name)
    thr = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', set_name))))['regimes']['ensemble'][
        'rcps']['0.1']['probability_threshold']
    col = int(round((1 - thr) * 1000))
    dm = data_module(batch_size=16)
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    items = [train_ds[i] for i in tqdm(range(len(train_ds)), desc='train images')]
    train = np.stack([np.asarray(it['input']) for it in items])
    train_cls = np.array([int(np.asarray(it['mask']).sum() > 0) for it in items])
    del items
    val = torch.cat([b['input'] for b in dm.val_dataloader()]).numpy()
    batches = list(dm.test_dataloader())
    test = torch.cat([b['input'] for b in batches]).numpy()
    y = torch.cat([b['mask'] for b in batches]).numpy() > 0
    if y.ndim == 4:
        y = y[:, 0]
    x_f3, y_f3, _ = f3_images(dm, False)
    if y_f3.ndim == 4:
        y_f3 = y_f3[:, 0]

    runner = Runner(members)
    dens = Density(runner(train, members=False)['feat'], train_cls)
    del train

    def stats(images, yy):
        run = runner(images)
        s = image_scores(run, images, dens)
        p = sigmoid(run['z']).mean(0)
        s['ens_entropy'] = entropy_bits(p).mean((1, 2))
        s['pred_share'] = (p >= 0.5).mean((1, 2))
        out = {k: np.asarray(s[k], np.float64) for k in STATS}
        out['feat'] = run['feat'].astype(np.float32)
        if yy is not None:
            salt = yy.reshape(len(yy), -1).any(1)
            miss = np.full(len(yy), np.nan)
            miss[salt] = loss_curves(p[salt], yy[salt])[:, col]
            out['missed'] = miss
        return out

    conds = {'reference (validation)': stats(val, None), 'clean TGS test': stats(test, y)}
    for kind in PERTURBATIONS:
        prng = np.random.default_rng([0, PERTURBATIONS.index(kind)])
        conds[kind] = stats(np.stack([perturb(test[i], kind, prng)[0] for i in range(len(test))]).astype(np.float32), y)
        print(kind, flush=True)
    for wl in WAVELENGTHS:
        for amp in AMPLITUDES[1:]:
            prng = np.random.default_rng([0, int(amp * 1000), wl])
            conds[f'coherent A={amp} L={wl}'] = stats(add_coherent_noise(test, amp, wl, prng).astype(np.float32), y)
            print(f'coherent A={amp} L={wl}', flush=True)
    conds['F3 (all tiles)'] = stats(x_f3, y_f3)
    flat = {f'{c}|{k}': v for c, d in conds.items() for k, v in d.items()}
    np.savez_compressed(cache, **flat)
    return thr


def load(cache):
    d = np.load(cache)
    conds = {}
    for key in d.files:
        c, k = key.split('|')
        conds.setdefault(c, {})[k] = d[key]
    return conds


# ---------------------------------------------------------------- CPU analyses
def interval(v, rng, n_boot=2000):
    v = v[~np.isnan(v)]
    m = rng.choice(v, (n_boot, len(v))).mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def verdict(lo, hi):
    return 'broken' if lo > ALPHA else ('holds' if hi < ALPHA else 'inconclusive')


def ks_alarm(ref, batch, stats):
    p = np.array([ks_2samp(ref[k], batch[k], method='asymp').pvalue for k in stats])
    return bool((p * len(stats) < LEVEL).any())


def alarm_rate(ref, cond, stats, rng, n=N, b=B):
    n_t = len(cond[stats[0]])
    hits = 0
    for _ in range(b):
        i = rng.choice(n_t, n, replace=False)
        hits += ks_alarm(ref, {k: cond[k][i] for k in stats}, stats)
    return hits / b


def mixed_rate(ref, clean, pert, f, rng, n=N, b=B):
    n_t, m, hits = len(clean[STATS[0]]), int(round(f * N)), 0
    for _ in range(b):
        i = rng.choice(n_t, n, replace=False)
        ip, ic = i[:m], i[m:]
        hits += ks_alarm(ref, {k: np.r_[pert[k][ip], clean[k][ic]] for k in STATS}, STATS)
    return hits / b


class MMD:
    def __init__(self, ref_feat):
        self.mu, self.sd = ref_feat.mean(0), ref_feat.std(0) + 1e-6
        self.ref = (ref_feat - self.mu) / self.sd
        d2 = ((self.ref[:, None] - self.ref[None]) ** 2).sum(-1)
        self.gamma = 1.0 / np.median(d2[np.triu_indices(len(self.ref), 1)])

    def kernel(self, feat):
        z = np.r_[self.ref, (feat - self.mu) / self.sd]
        sq = (z ** 2).sum(1)
        return np.exp(-self.gamma * np.maximum(sq[:, None] + sq[None] - 2 * z @ z.T, 0))

    def rate(self, feat, rng, n=N, b=B_MMD, perms=PERM):
        Kfull, n_ref, hits = self.kernel(feat), len(self.ref), 0
        for _ in range(b):
            i = n_ref + rng.choice(len(feat), n, replace=False)
            idx = np.r_[np.arange(n_ref), i]
            K = Kfull[np.ix_(idx, idx)]
            lab = np.r_[np.zeros(n_ref, bool), np.ones(n, bool)]
            P = np.stack([lab] + [rng.permutation(lab) for _ in range(perms)], 1)        # (n_ref+n, perms+1)
            A = np.where(P, 1.0 / n, -1.0 / n_ref)
            mmd = np.einsum('ip,ij,jp->p', A, K, A)
            hits += int((mmd[1:] >= mmd[0]).mean() < LEVEL)
        return hits / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--from-cache', action='store_true', help='skip the GPU pass')
    args = ap.parse_args()
    seed_everything(0)
    cache = os.path.join(cache_dir(args.set), 'monitor_extended_stats.npz')
    if not args.from_cache or not os.path.exists(cache):
        compute(args.set, cache)
    conds = load(cache)
    ref, clean = conds.pop('reference (validation)'), conds['clean TGS test']
    rng = np.random.default_rng(0)
    mmd = MMD(ref['feat'])
    no_col = tuple(s for s in STATS if s != 'amplitude')
    out = {'set': args.set, 'alpha': ALPHA, 'n': N, 'conditions': []}
    for name, c in conds.items():
        m, lo, hi = interval(c['missed'], rng)
        row = {'label': name, 'missed_salt': m, 'missed_ci95': [lo, hi], 'verdict': verdict(lo, hi),
               'alarm_rate_7_stats': alarm_rate(ref, c, STATS, rng),
               'alarm_rate_without_column': alarm_rate(ref, c, no_col, rng),
               'alarm_rate_column_only': alarm_rate(ref, c, ('amplitude',), rng),
               'alarm_rate_mmd_features': mmd.rate(c['feat'], rng)}
        if name not in ('clean TGS test', 'F3 (all tiles)'):
            row['mixed'] = {}
            for f in FRACTIONS:
                mix = (1 - f) * clean['missed'] + f * c['missed']
                mm, mlo, mhi = interval(mix, rng)
                row['mixed'][str(f)] = {'alarm_rate': mixed_rate(ref, clean, c, f, rng), 'missed_salt': mm,
                                        'missed_ci95': [mlo, mhi], 'verdict': verdict(mlo, mhi)}
        out['conditions'].append(row)
        print(f"{name:26s} missed {m:.3f} [{lo:.3f},{hi:.3f}] {row['verdict']:12s} 7st {row['alarm_rate_7_stats']:.2f}"
              f" no-col {row['alarm_rate_without_column']:.2f} col {row['alarm_rate_column_only']:.2f}"
              f" mmd {row['alarm_rate_mmd_features']:.2f}"
              + (' | mixed ' + ' '.join(f"{f}:{v['alarm_rate']:.2f}/{v['verdict'][0]}" for f, v in row['mixed'].items())
                 if 'mixed' in row else ''), flush=True)
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'cache': cache})
    write_json(out, result_file('monitor_extended', args.set))


if __name__ == '__main__':
    main()
