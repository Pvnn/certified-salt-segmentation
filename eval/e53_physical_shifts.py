"""Physically motivated shifts for the fixed monitor on the clean protocol. GPU pass, then CPU.

Design fixed before any result was seen. Same models, reference (clean calibration part), monitor
(e42 MMD on seven statistics, n = 50, p < 0.01, two in a row) and harm rule as e48. Every
operation acts on each trace (image column = trace, rows = depth or time) of the [0, 1] image,
resized to 128 x 128, as the processing of a different survey would:
  phase rotation     zero-phase-free rotation of each mean-removed trace by theta via the analytic
                     signal, x cos(theta) - H[x] sin(theta), mean added back; theta = 45, 90, 180 deg
                     (180 = reversed polarity)
  vertical band-pass FFT filter along each trace, trace mean kept, filtered trace rescaled to the
                     original standard deviation: low-pass keeping |f| <= 0.25 or <= 0.12 cycles/px
                     (lower resolution), high-pass removing |f| < 0.04 cycles/px (low-cut)
  vertical resampling each image stretched (s = 0.75) or compressed (s = 1.33) in depth about its centre,
                     linear interpolation, edges reflected; the mask resampled the same way
                     (nearest sample), so missed salt is scored against the moved salt
Outputs: results/physical_shifts_<set>.json; cache clean_monitor_physical_stats.npz.
"""
import argparse
import json
import os
import time

import numpy as np

from common import cache_dir, provenance, seed_everything, write_json

SET = 'v2_mtl_cnaug_long_clean'
THR_CLEAN, THR_ORIG = 0.107, 0.215
B_COND, N_SURV, N_BOOT, SEED, ALPHA = 500, 100, 2000, 53, 0.10


def _raw(x):
    from e07_ood import MEAN, STD
    return x * STD[None] + MEAN[None]


def _norm(r):
    from e07_ood import MEAN, STD
    r = np.clip(r, 0, 1).astype(np.float32)
    return ((np.repeat(r[:, None], 3, 1) - MEAN[None]) / STD[None]).astype(np.float32)


def phase_rotate(test, deg):
    from scipy.signal import hilbert
    r = _raw(test)[:, 0]
    m = r.mean(1, keepdims=True)
    x = r - m
    h = np.imag(hilbert(x, axis=1))
    t = np.deg2rad(deg)
    return _norm(m + x * np.cos(t) - h * np.sin(t))


def bandpass(test, lo, hi):
    r = _raw(test)[:, 0]
    n = r.shape[1]
    f = np.abs(np.fft.fftfreq(n))[None, :, None]
    m = r.mean(1, keepdims=True)
    sd = r.std(1, keepdims=True)
    keep = (f >= lo) & (f <= hi)
    z = np.real(np.fft.ifft(np.fft.fft(r - m, axis=1) * keep, axis=1))
    z = z / (z.std(1, keepdims=True) + 1e-9) * sd
    return _norm(m + z)


def resample(test, y, s):
    r = _raw(test)[:, 0]
    n = r.shape[1]
    pos = (n - 1) / 2 + (np.arange(n) - (n - 1) / 2) * s
    pos = np.abs(pos)
    pos = np.where(pos > n - 1, 2 * (n - 1) - pos, pos)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, n - 1); w = (pos - lo)[None, :, None]
    out = (1 - w) * r[:, lo] + w * r[:, hi]
    near = np.clip(np.round(pos).astype(int), 0, n - 1)
    return _norm(out), y[:, near]


CONDS = ([(f'phase rotation {d} deg', 'phase', ('phase', d)) for d in (45, 90, 180)] +
         [('low-pass 0.25 cycles/px', 'band-pass', ('band', 0.0, 0.25)),
          ('low-pass 0.12 cycles/px', 'band-pass', ('band', 0.0, 0.12)),
          ('low-cut 0.04 cycles/px', 'band-pass', ('band', 0.04, 0.5))] +
         [(f'vertical stretch s={s}', 'resampling', ('resample', s)) for s in (0.75, 1.33)])


def gpu_stats(cache, limit=None):
    import torch
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    from common import data_module, model_set, sigmoid
    from e07_ood import entropy_bits
    from e14_conformal import loss_curves
    from e17_shift_gate import Density, Runner, image_scores
    from e35_monitor_extended import STATS
    from src.datasets.salt_dataset import SaltDataset

    members = model_set(SET)
    dm = data_module(batch_size=16, split='clean')
    runner = Runner(members)
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    feats, cls, seen = [], [], 0
    for b in tqdm(DataLoader(train_ds, batch_size=64), desc='train features'):
        x = b['input'].numpy()
        feats.append(runner(x, members=False)['feat'])
        cls.append((b['mask'].numpy().reshape(len(x), -1) > 0).any(1).astype(int))
        seen += len(x)
        if limit and seen >= 4 * limit:
            break
    dens = Density(np.concatenate(feats), np.concatenate(cls))
    del feats
    xs, ys = [], []
    for b in dm.test_dataloader():
        xs.append(b['input'].numpy()); ys.append(np.asarray(b['mask']) > 0)
        if limit and sum(len(v) for v in xs) >= limit:
            break
    test = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys); y = y[:, 0] if y.ndim == 4 else y

    def stats(imgs, yy):
        salt = yy.reshape(len(yy), -1).any(1)
        out = {}
        for s0 in range(0, len(imgs), 100):
            run = runner(imgs[s0:s0 + 100])
            s = image_scores(run, imgs[s0:s0 + 100], dens)
            p = sigmoid(run['z']).mean(0)
            s['ens_entropy'] = entropy_bits(p).mean((1, 2))
            s['pred_share'] = (p >= 0.5).mean((1, 2))
            part = {k: np.asarray(s[k], np.float64) for k in STATS}
            yc, sc = yy[s0:s0 + 100], salt[s0:s0 + 100]
            part['loss'] = loss_curves(p[sc], yc[sc]).astype(np.float16)
            for k, v in part.items():
                out.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}

    conds, groups = {}, {}
    for name, group, spec in CONDS:
        if spec[0] == 'phase':
            imgs, yy = phase_rotate(test, spec[1]), y
        elif spec[0] == 'band':
            imgs, yy = bandpass(test, spec[1], spec[2]), y
        else:
            imgs, yy = resample(test, y, spec[1])
        conds[name] = stats(imgs, yy)
        groups[name] = group
        print(name, flush=True)
    del runner
    torch.cuda.empty_cache()
    np.savez_compressed(cache, **{f'{c}|{k}': v for c, d in conds.items() for k, v in d.items()})
    with open(cache.replace('.npz', '_groups.json'), 'w') as f:
        json.dump(groups, f)


def main():
    import e42_mmd_monitor_final as e42
    from e14_conformal import GRID
    from e39_clean_protocol import load_stats, verdict
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    global B_COND, N_SURV, N_BOOT
    if args.smoke:
        B_COND, N_SURV, N_BOOT = 20, 2, 100
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    cdir = cache_dir(SET)
    cache = os.path.join(cdir, 'clean_monitor_physical_smoke.npz' if args.smoke else 'clean_monitor_physical_stats.npz')
    gpu_stats(cache, limit=112 if args.smoke else None)
    conds, groups = load_stats(cache)
    base, _ = load_stats(os.path.join(cdir, 'clean_monitor_r3_stats.npz'))
    ref = base['reference (calibration)']
    del base
    mmd = e42.MMD7(e42.matrix(ref))
    col = lambda thr: int(round((1 - thr) * (len(GRID) - 1)))

    def harm(loss, thr):
        v = loss[:, col(thr)].astype(np.float64)
        m = rng.choice(v, (N_BOOT, len(v))).mean(1)
        lo, hi = float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
        return {'missed_salt': float(v.mean()), 'missed_ci95': [lo, hi], 'verdict': verdict(lo, hi, ALPHA)}

    rows = []
    for name, c in conds.items():
        K = mmd.kernel(e42.matrix(c))
        n = len(c[e42.STATS[0]])
        p = e42.batch_pvalues(mmd, K, n, B_COND, rng)
        a = int((p < e42.LEVEL).sum())
        r = {'label': name, 'group': groups[name], 'alarm_rate': a / B_COND, 'wilson95': e42.wilson(a, B_COND),
             'harm_clean_thr': harm(c['loss'], THR_CLEAN), 'harm_orig_thr': harm(c['loss'], THR_ORIG)}
        if 'harmful' in (r['harm_clean_thr']['verdict'], r['harm_orig_thr']['verdict']):
            pv = e42.batch_pvalues(mmd, K, n, N_SURV * 20, rng, refine=True)
            r['survey_m20_two_in_a_row'] = e42.summarise_rules(pv, False)['20']['two_consecutive_0.01']['rate']
        rows.append(r)
        print(f"{name:26s} missed {r['harm_clean_thr']['missed_salt']:.3f} {r['harm_clean_thr']['verdict']:10s} | "
              f"@0.215 {r['harm_orig_thr']['missed_salt']:.3f} {r['harm_orig_thr']['verdict']:10s} | alarm {r['alarm_rate']:.3f}"
              f" | survey {r.get('survey_m20_two_in_a_row')}", flush=True)
    out = {'set': SET, 'conditions': rows, 'minutes': (time.time() - t0) / 60, 'definitions': __doc__,
           'provenance': provenance(__file__, SEED, {'B_cond': B_COND, 'surveys': N_SURV})}
    if args.smoke:
        print('smoke ok', f"{out['minutes']:.1f} min")
        return
    write_json(out, f'physical_shifts_{SET}.json')


if __name__ == '__main__':
    main()
