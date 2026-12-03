"""Adaptation and re-certification under the harmful synthetic shifts. GPU, about 2.5 h.

Why: the paper shows adapt + re-certify only on F3, where an image-blind depth prior also meets the
target. Here the same procedure as e34 protocol P is run on TGS test tiles that carry a shift
which clearly breaks the TGS certificate, so that no depth shortcut exists (TGS tiles have no
fixed depth) and the image must be used.

  shifts       coherent noise A = 0.3, L = 10 px (dip 20-60 deg; e10 parametrisation, missed salt 0.281
               at the TGS threshold) and random noise sigma = 0.1 (e07; missed salt 0.517), applied to
               the [0, 1] image after resizing to 128 x 128, as in the evaluation tables
  pool         the 400 TGS test images, every one carrying the shift (a shifted "new survey")
  labelled     K = 50, 100 tiles drawn at random, stratified by salt presence, split in half:
               fine-tuning half and calibration half; held-out = the other 400 - K shifted tiles
  fine-tune    exactly as e28 / e34 (400 steps, 8 shifted + 8 clean TGS training tiles, lr 1e-4);
               the shift is applied on the fly to the fine-tuning tiles after the training augmentation
  scored       on held-out shifted tiles: TGS threshold zero-shot; recalibration only (TGS ensemble,
               thresholds from the shifted calibration half); fine-tuned at 0.5 and at RCPS / CRC
               thresholds from the calibration half; resplits (fine-tuning half fixed, R = 200 random
               resplits of the remaining tiles into a calibration part with the same number of salt
               tiles and held-out); a position prior that ignores the image (salt frequency of each
               pixel position in the fine-tuning half, calibrated by the same RCPS / CRC), the analogue
               of the F3 depth prior; clean-image mAP of the adapted ensemble on the clean versions of
               the held-out tiles; monitor after adaptation as in e34 (reference = calibration half
               under the fine-tuned ensemble; four statistics; KS, Bonferroni, level 0.01): false alarms
               on held-out shifted batches, alarm rate on the clean versions of the held-out tiles
Scores at 128 x 128 as in every other table. Draws 0, 1, 2 per K and shift.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import e28_f3_adapt as e28
from common import (RESULTS_DIR, cached_members, data_module, load_model, provenance, result_file, seed_everything,
                    sigmoid, write_json)
from e07_ood import perturb
from e10_coherent_noise import add_coherent_noise
from e14_conformal import costs, crc_lambda, loss_curves, rcps_lambda
from e34_f3_blocked import ALPHAS, monitor, score_all, thresholds, tile_stats
from src.datasets.salt_dataset import SaltDataset
from src.utils.metric import indiv_scores

SHIFTS = ('coherent_A0.3_L10', 'random_noise')
# band-limited noise of e48 (clean-protocol family): 'band_A<amp>_L<wavelength>'; selectable with --shifts
BAND = lambda name: (float(name.split('_')[1][1:]), float(name.split('_')[2][1:]))


def band_field(h, w, wl, rng):
    """Unit-std band-limited Gaussian field, the e48 band_noise filter (radial band [1/(wl*sqrt2), sqrt2/wl])."""
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing='ij')
    fr = np.hypot(fy, fx)
    keep = (fr >= 1 / (wl * np.sqrt(2))) & (fr <= np.sqrt(2) / wl)
    z = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(h, w))) * keep))
    return z / (z.std() + 1e-12)
KS, DRAWS, R = (50, 100), (0, 1, 2), 200
SEED = 47


# ---------------------------------------------------------------- the shifts
def shift_tensor(x, shift, seed):
    """x: (n, 3, H, W) normalised inputs -> shifted, with the evaluation-table parametrisation."""
    rng = np.random.default_rng(seed)
    if shift == 'coherent_A0.3_L10':
        return add_coherent_noise(x, 0.3, 10, rng)
    if shift.startswith('band_'):
        from e48_clean_monitor import band_noise
        amp, wl = BAND(shift)
        return band_noise(x, amp, wl, rng).astype(np.float32)
    return np.stack([perturb(xi, 'random_noise', rng)[0] for xi in x]).astype(np.float32)


class ShiftOnTheFly:
    """Training-time version on the [0, 1] HWC image after resizing (same formulas as above)."""

    def __init__(self, shift):
        self.shift = shift

    def __call__(self, data):
        img = data['input']
        raw = img[..., 0].astype(np.float64)
        h, w = raw.shape
        if self.shift == 'coherent_A0.3_L10':
            yy, xx = np.mgrid[0:h, 0:w]
            dip = np.deg2rad(np.random.uniform(20, 60))
            raw = raw + 0.3 * np.sin(2 * np.pi * (xx * np.sin(dip) + yy * np.cos(dip)) / 10
                                     + np.random.uniform(0, 2 * np.pi))
        elif self.shift.startswith('band_'):
            amp, wl = BAND(self.shift)
            raw = raw + amp * band_field(h, w, wl, np.random.default_rng(np.random.randint(2 ** 31)))
        else:
            raw = raw + np.random.normal(0, 0.1, raw.shape)
        raw = np.clip(raw, 0, 1).astype(img.dtype)
        data['input'] = np.repeat(raw[..., None], img.shape[-1], -1)
        return data


def shifted_train_transform(dm, shift):
    """dm.train_transform with the shift inserted right after the resize / coherent-noise step."""
    import torchvision.transforms as T
    ts = list(dm.train_transform.transforms)
    pos = next(i for i, t in enumerate(ts) if type(t).__name__ == 'HWCtoCHW')
    return T.Compose(ts[:pos] + [ShiftOnTheFly(shift)] + ts[pos:])


# ---------------------------------------------------------------- helpers
def stratified_draw(salt, K, rng):
    lab_s = rng.permutation(np.flatnonzero(salt))[:int(round(K * salt.mean()))]
    lab_e = rng.permutation(np.flatnonzero(~salt))[:K - len(lab_s)]
    ft = np.r_[lab_s[:len(lab_s) // 2], lab_e[:len(lab_e) // 2]]
    cal = np.r_[lab_s[len(lab_s) // 2:], lab_e[len(lab_e) // 2:]]
    return np.sort(ft), np.sort(cal)


def position_prior(y_ft, n):
    """Salt frequency of each pixel position in the fine-tuning half, the same for every tile."""
    return np.repeat(y_ft.mean(0, keepdims=True).astype(np.float32), n, 0)


def resplits(probs, y, pool, n_cal_salt, salt, rng):
    acc = {}
    for _ in range(R):
        perm = rng.permutation(pool)
        s, e = perm[salt[perm]], perm[~salt[perm]]
        n_e = int(round(n_cal_salt * len(e) / max(len(s), 1)))
        cal, held = np.r_[s[:n_cal_salt], e[:n_e]], np.r_[s[n_cal_salt:], e[n_e:]]
        hs = held[salt[held]]
        for name, p in probs.items():
            L_cal = loss_curves(p[cal[salt[cal]]], y[cal[salt[cal]]])
            Lh = loss_curves(p[hs], y[hs])
            for a in ALPHAS:
                for m, f in (('rcps', rcps_lambda), ('crc', crc_lambda)):
                    lam = f(L_cal, a)
                    d = acc.setdefault((name, str(a), m), {'missed': [], 'thr': [], 'cost': []})
                    d['missed'].append(float(Lh[:, e28.idx(lam)].mean()))
                    d['thr'].append(float(1 - lam))
                    if m == 'rcps' and a == 0.10:
                        d['cost'].append(costs(p[held], y[held], 1 - lam))
    out = {}
    for (name, a, m), d in acc.items():
        r = {'n_splits': len(d['missed']), 'mean_missed': float(np.mean(d['missed'])),
             'share_splits_above_alpha': float(np.mean(np.array(d['missed']) > float(a))),
             'mean_threshold': float(np.mean(d['thr'])), 'min_threshold': float(np.min(d['thr'])),
             'max_threshold': float(np.max(d['thr']))}
        if d['cost']:
            r['cost_mean'] = {k: float(np.mean([c[k] for c in d['cost']])) for k in d['cost'][0]}
        out.setdefault(name, {}).setdefault(a, {})[m] = r
    return out


def tile_map(p, y):
    return float(indiv_scores(y.astype(np.uint8), (p >= 0.5).astype(np.uint8)).mean())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--smoke', action='store_true', help='one shift, K and draw, 5 steps, R = 5, no output file')
    ap.add_argument('--n-draws', type=int, default=len(DRAWS), help='draws 0..n-1 (0-2 reproduce the 3-draw run)')
    ap.add_argument('--out-name', default='tgs_shift_adapt', help='result file base name')
    ap.add_argument('--shifts', default=','.join(SHIFTS),
                    help="comma-separated shifts: coherent_A0.3_L10, random_noise, band_A<amp>_L<wl>")
    args = ap.parse_args()
    global R
    sel = tuple(args.shifts.split(','))
    shifts, ks, draws = (sel[:1], KS[-1:], DRAWS[:1]) if args.smoke else (sel, KS, tuple(range(args.n_draws)))
    if args.smoke:
        e28.STEPS, R = 5, 5
    seed_everything(0)
    members = cached_members(args.set)
    tgs_conf = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))))['regimes']['ensemble']
    tgs_thr = {f'{m}_{a}': tgs_conf[m][str(a)]['probability_threshold'] for m in ('rcps', 'crc') for a in ALPHAS
               if str(a) in tgs_conf[m]}

    dm = data_module(batch_size=16)
    ds_tgs_train = SaltDataset(dm.datasets[0], 101, 101, dm.train_transform, 'signed')
    test_items = dm.test_dataset.data
    x_clean, y = e28.stack(dm.test_dataset)
    salt = y.reshape(len(y), -1).any(1)
    n = len(y)

    xs = {shift: shift_tensor(x_clean, shift, SEED * 100 + si) for si, shift in enumerate(shifts)}
    base = [load_model(m) for m in members]
    p_clean0 = sigmoid(e28.predict(base, x_clean)).mean(0)
    p0s = {shift: sigmoid(e28.predict(base, xs[shift])).mean(0) for shift in shifts}
    del base
    torch.cuda.empty_cache()
    out = {'set': args.set, 'members': members, 'n_pool': int(n), 'n_pool_salt': int(salt.sum()), 'R': R,
           'steps': e28.STEPS, 'tgs_thresholds': tgs_thr, 'clean_map_before': tile_map(p_clean0, y), 'shifts': {}}

    for si, shift in enumerate(shifts):
        x, p0 = xs[shift], p0s[shift]
        sh = {'zero_shot_all_tiles': score_all(p0, y, {'default_0.5': 0.5} | tgs_thr), 'K': {}}
        print(f"{shift}: zero-shot missed at TGS RCPS 0.1 = {sh['zero_shot_all_tiles']['rcps_0.1']['missed_salt']:.3f}",
              flush=True)
        ttf = shifted_train_transform(dm, shift)
        for K in ks:
            rows = []
            for r in draws:
                rng = np.random.default_rng([SEED, si, K, r])
                ft, cal = stratified_draw(salt, K, rng)
                held = np.setdiff1d(np.arange(n), np.r_[ft, cal])
                t0 = time.time()
                ds_ft = SaltDataset([test_items[i] for i in ft], 101, 101, ttf, 'signed')
                tuned = [e28.finetune(m, ds_ft, ds_tgs_train, seed=9000 + 1000 * r + 10 * K + si + j)
                         for j, m in enumerate(members)]
                z, zc = e28.predict(tuned, x), e28.predict(tuned, x_clean)
                del tuned
                torch.cuda.empty_cache()
                p, pc = sigmoid(z).mean(0), sigmoid(zc).mean(0)
                cs = cal[salt[cal]]
                thr_ft = thresholds(loss_curves(p[cs], y[cs]))
                thr_0 = thresholds(loss_curves(p0[cs], y[cs]))
                pp = position_prior(y[ft], n)
                thr_pp = thresholds(loss_curves(pp[cs], y[cs]))
                mrng = np.random.default_rng([SEED, si, K, r, 99])
                st_ref, st_held = tile_stats(z[:, cal], x[cal]), tile_stats(z[:, held], x[held])
                st_clean = tile_stats(zc[:, held], x_clean[held])
                row = {'draw': r, 'n_finetune': int(len(ft)), 'n_calibration': int(len(cal)),
                       'n_calibration_salt': int(len(cs)), 'n_heldout': int(len(held)),
                       'n_heldout_salt': int(salt[held].sum()),
                       'zero_shot_tgs_thresholds_heldout': score_all(p0[held], y[held], tgs_thr),
                       'recalibration_only': {'thresholds': thr_0, 'heldout': score_all(p0[held], y[held], thr_0)},
                       'finetuned': {'thresholds': thr_ft,
                                     'heldout': score_all(p[held], y[held], {'default_0.5': 0.5} | thr_ft)},
                       'position_prior': {'thresholds': thr_pp, 'heldout': score_all(pp[held], y[held], thr_pp)},
                       'clean_map_after_heldout': tile_map(pc[held], y[held]),
                       'clean_map_before_heldout': tile_map(p_clean0[held], y[held]),
                       'shifted_map_before_heldout': tile_map(p0[held], y[held]),
                       'monitor_after_adaptation': {'false_alarm_heldout_shifted': monitor(st_ref, st_held, mrng),
                                                    'alarm_clean_heldout': monitor(st_ref, st_clean, mrng)},
                       'resplits': resplits({'finetuned': p, 'zero_shot': p0, 'position_prior': pp}, y,
                                            np.setdiff1d(np.arange(n), ft), len(cs), salt,
                                            np.random.default_rng([SEED, si, K, r, 7]))}
                row['minutes'] = (time.time() - t0) / 60
                rows.append(row)
                h = row['finetuned']['heldout']['rcps_0.1']
                q = row['position_prior']['heldout']['rcps_0.1']
                rs = row['resplits']['finetuned']['0.1']['rcps']
                print(f"{shift} K={K} draw {r}: cal {len(cal)} ({len(cs)} salt) held {len(held)} | RCPS 0.1 thr "
                      f"{h['threshold']:.3f} missed {h['missed_salt']:.3f} prec {h['salt_precision']:.2f} mAP "
                      f"{h['kaggle_map']:.3f} | resplits >a {rs['share_splits_above_alpha']:.2f} | prior missed "
                      f"{q['missed_salt']:.3f} prec {q['salt_precision']:.2f} | clean mAP after "
                      f"{row['clean_map_after_heldout']:.3f} | FA n=25 "
                      f"{row['monitor_after_adaptation']['false_alarm_heldout_shifted'].get('25')} | "
                      f"{row['minutes']:.1f} min", flush=True)
            sh['K'][str(K)] = rows
        out['shifts'][shift] = sh
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, SEED, {'R': R, 'steps': e28.STEPS, 'draws': list(draws)})
    if not args.smoke:
        write_json(out, result_file(args.out_name, args.set))


if __name__ == '__main__':
    main()
