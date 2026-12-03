"""F3 adaptation and re-certification with spatially blocked, purged splits. GPU, about 1.5 h per model set.

Why: e20 cuts tiles 101 samples wide at a lateral stride of 50, and inline and crossline
sections cross, so neighbouring tiles share samples. e28 / e31 split tiles at random, so
calibration, fine-tuning and held-out tiles overlap. Here every split is made by spatial
block and every held-out tile that shares a sample with a labelled tile is removed.

  footprint   a tile covers one inline (or crossline), 101 traces along the other axis and
              101 depth samples; two tiles overlap if their footprints share a sample
  tiles       inline tiles only (crossline tiles cross many inline tiles, and purging the
              crossings leaves too few salt tiles); 164 in the training volume (111 with salt),
              155 in test1 + test2 (108 with salt)
  blocks      whole inline sections: tiles of different inlines share no sample, so a split
              by section has no overlap (checked by the purge, which then removes nothing)
  purge       calibration tiles that overlap a fine-tuning tile, and held-out tiles that
              overlap any labelled tile, are dropped
  fine-tune   exactly as e28 (400 steps, 8 F3 + 8 TGS replay tiles, lr 1e-4)

Protocol P (the deployment protocol of Section III-L): the labelled tiles come from the
volumes to be interpreted (F3 test1 + test2). K = 80, 100 labelled tiles, 3 draws; the
labelled blocks are split into a fine-tuning half and a calibration half; evaluation on the
remaining purged test-volume tiles.
  - single split: RCPS / CRC thresholds from the calibration half, missed salt and cost
    (salt precision, predicted / true salt area, empty tiles with salt, mAP) on held-out
  - resplits: the fine-tuning half fixed, R = 200 block resplits of the other test-volume
    tiles into calibration (same number of salt tiles) and purged held-out
  - recalibration only: the same calibration with the TGS-trained ensemble (no fine-tuning)
  - monitor after adaptation: reference = calibration-half tiles under the fine-tuned
    ensemble; statistics amplitude, ens_mi, ens_entropy, pred_share (the four that do not
    need the TGS feature densities); two-sided KS, Bonferroni over four, level 0.01;
    false alarms on held-out batches, power on TGS test tiles
Protocol T (calibration on the F3 training volume, Tables X / XI redone with blocks): the
labelled tiles come from the training volume (K = 100, all 164), split by block into halves;
thresholds from the training-volume half scored on all test-volume tiles, and, paired over
R = 200 splits, against thresholds from test-volume blocks with the same number of salt tiles.
Scores at 128 x 128 as in every other table.
For the per-tile analyses of e51 and e54: --save-tiles DIR saves, per protocol-P draw, the
fine-tuned ensemble mean probability on all 588 tiles (float16), the labelled / fine-tuning /
calibration / held-out indices and the four monitor statistics of every tile under the
fine-tuned ensemble; --only-p skips protocol T; --out-name sets the result file, so the
original result is not overwritten.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.stats import ks_2samp

import e28_f3_adapt as e28
from common import (RESULTS_DIR, cached_members, data_module, load_model, provenance, result_file, seed_everything,
                    sigmoid, write_json)
from e07_ood import entropy_bits
from e14_conformal import costs, crc_lambda, loss_curves, rcps_lambda
from e17_shift_gate import amplitude_score
from e21_f3_zero_shot import TILES
from src.datasets.salt_dataset import SaltDataset
from src.utils.metric import indiv_scores

TILE = 101
KS_P, KS_T, DRAWS, R = (80, 100), (100, 164), (0, 1, 2), 200
ALPHAS = (0.05, 0.10, 0.20)
MON_STATS = ('amplitude', 'ens_mi', 'ens_entropy', 'pred_share')
MON_N, MON_B, MON_LEVEL = (10, 25, 50), 500, 0.01


# ---------------------------------------------------------------- geometry
def footprints():
    d = np.load(TILES)
    vol, o, s, l, z = d['volume'], d['orientation'], d['section'], d['lateral'], d['depth']
    inl = o == 'inline'
    i0 = np.where(inl, s, l); i1 = np.where(inl, s + 1, l + TILE)
    x0 = np.where(inl, l, s); x1 = np.where(inl, l + TILE, s + 1)
    box = np.stack([i0, i1, x0, x1, z, z + TILE], 1)
    block = np.array([f'{v}:{a}:{b}' for v, a, b in zip(vol, o, s)])          # whole sections
    same = vol[:, None] == vol[None]
    ov = same.copy()
    for a, b in ((0, 1), (2, 3), (4, 5)):
        ov &= (box[:, None, a] < box[None, :, b]) & (box[None, :, a] < box[:, None, b])
    return block, ov


def purge(cand, against, ov):
    """Candidates that share no sample with any tile in `against`."""
    if len(against) == 0:
        return np.asarray(cand)
    return np.asarray([c for c in cand if not ov[c, against].any()], dtype=int)


def take_blocks(pool, block, rng, salt, target, by='tiles'):
    """Whole blocks from `pool` in random order until `target` tiles (or salt tiles) are reached."""
    blocks = rng.permutation(np.unique(block[pool]))
    chosen, count = [], 0
    for b in blocks:
        if count >= target:
            break
        t = pool[block[pool] == b]
        chosen.append(t)
        count += len(t) if by == 'tiles' else int(salt[t].sum())
    return np.concatenate(chosen) if chosen else np.array([], int)


def halve(tiles, block, salt, rng):
    """Split tiles by block into two halves of about equal salt-tile count; purge is done by the caller."""
    a, b, na, nb = [], [], 0, 0
    for blk in rng.permutation(np.unique(block[tiles])):
        t = tiles[block[tiles] == blk]
        if na <= nb:
            a.append(t); na += int(salt[t].sum())
        else:
            b.append(t); nb += int(salt[t].sum())
    cat = lambda v: np.concatenate(v) if v else np.array([], int)
    return cat(a), cat(b)


# ---------------------------------------------------------------- scoring
def thresholds(L_cal):
    out = {}
    for a in ALPHAS:
        for m, f in (('rcps', rcps_lambda), ('crc', crc_lambda)):
            out[f'{m}_{a}'] = float(1 - f(L_cal, a)) if len(L_cal) else None
    return out


def score(p, y, thr):
    """Missed salt and cost at a probability threshold on the tiles p / y (salt and salt-free)."""
    salt = y.reshape(len(y), -1).any(1)
    L = loss_curves(p[salt], y[salt])
    r = {'threshold': thr, 'missed_salt': float(L[:, e28.idx(1 - thr)].mean())}
    r.update(costs(p, y, thr))
    r['predicted_salt_share'] = float((p >= thr).mean())
    r['true_salt_share'] = float(y.mean())
    return r


def score_all(p, y, thr_map):
    return {k: (score(p, y, t) if t is not None else None) for k, t in thr_map.items()}


def tile_stats(z, x):
    p = sigmoid(z).mean(0)
    return {'amplitude': amplitude_score(x),
            'ens_mi': (entropy_bits(p) - entropy_bits(sigmoid(z)).mean(0)).mean((1, 2)),
            'ens_entropy': entropy_bits(p).mean((1, 2)),
            'pred_share': (p >= 0.5).mean((1, 2))}


def monitor(ref, cond, rng):
    n_tiles, out = len(cond[MON_STATS[0]]), {}
    for n in MON_N:
        if n > n_tiles:
            continue
        alarms = 0
        for _ in range(MON_B):
            i = rng.choice(n_tiles, n, replace=False)
            pv = np.array([ks_2samp(ref[k], cond[k][i], method='asymp').pvalue for k in MON_STATS])
            alarms += int((pv * len(MON_STATS) < MON_LEVEL).any())
        out[str(n)] = alarms / MON_B
    return out


def resplits(P, y_all, pool, cal_fixed, n_cal_salt, block, salt, ov, rng, models):
    """R block resplits of `pool` into calibration (n_cal_salt salt tiles) and purged held-out.
    `models`: name -> ensemble mean probability over all 588 tiles. If cal_fixed is given, its
    thresholds are scored on the same held-out tiles (paired)."""
    acc = {}
    for _ in range(R):
        cal = take_blocks(pool, block, rng, salt, n_cal_salt, by='salt')
        held = purge(np.setdiff1d(pool, cal), cal, ov)
        if salt[held].sum() < 10:
            continue
        sources = {'eval_volumes': cal} | ({'train_volume': cal_fixed} if cal_fixed is not None else {})
        for mname, p in models.items():
            for src, c in sources.items():
                cs = c[salt[c]]
                L_cal = loss_curves(p[cs], y_all[cs])
                Lh = loss_curves(p[held[salt[held]]], y_all[held[salt[held]]])
                for a in ALPHAS:
                    for m, f in (('rcps', rcps_lambda), ('crc', crc_lambda)):
                        lam = f(L_cal, a)
                        key = (mname, src, str(a), m)
                        d = acc.setdefault(key, {'missed': [], 'thr': [], 'cost': [], 'n_held_salt': []})
                        d['missed'].append(float(Lh[:, e28.idx(lam)].mean()))
                        d['thr'].append(float(1 - lam))
                        d['n_held_salt'].append(int(salt[held].sum()))
                        if m == 'rcps' and a == 0.10:
                            c_ = costs(p[held], y_all[held], 1 - lam)
                            c_['predicted_salt_share'] = float((p[held] >= 1 - lam).mean())
                            d['cost'].append(c_)
    out = {}
    for (mname, src, a, m), d in acc.items():
        r = {'n_splits': len(d['missed']), 'mean_missed': float(np.mean(d['missed'])),
             'std_missed': float(np.std(d['missed'])),
             'share_splits_above_alpha': float(np.mean(np.array(d['missed']) > float(a))),
             'mean_threshold': float(np.mean(d['thr'])), 'min_threshold': float(np.min(d['thr'])),
             'max_threshold': float(np.max(d['thr'])), 'mean_n_heldout_salt': float(np.mean(d['n_held_salt']))}
        if d['cost']:
            r['cost_mean'] = {k: float(np.mean([c[k] for c in d['cost']])) for k in d['cost'][0]}
        out.setdefault(mname, {}).setdefault(src, {}).setdefault(a, {})[m] = r
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--smoke', action='store_true', help='one K and draw per protocol, 5 steps, R = 5, no output file')
    ap.add_argument('--save-tiles', default=None, help='directory for per-draw per-tile outputs (protocol P)')
    ap.add_argument('--only-p', action='store_true', help='skip protocol T')
    ap.add_argument('--out-name', default='f3_blocked', help='result file base name')
    ap.add_argument('--n-draws', type=int, default=len(DRAWS),
                    help='label draws per K (draws 0..n-1; draws 0-2 reproduce the 3-draw run)')
    args = ap.parse_args()
    if args.save_tiles:
        os.makedirs(args.save_tiles, exist_ok=True)
    global R, MON_B
    ks_p, ks_t, draws = (KS_P[:1], KS_T[:1], DRAWS[:1]) if args.smoke else (KS_P, KS_T, tuple(range(args.n_draws)))
    if args.smoke:
        e28.STEPS, R, MON_B = 5, 5, 20
    seed_everything(0)
    members = cached_members(args.set)
    tgs_conf = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))))['regimes']['ensemble']
    tgs_thr = {f'{m}_{a}': tgs_conf[m][str(a)]['probability_threshold'] for m in ('rcps', 'crc') for a in ALPHAS
               if str(a) in tgs_conf[m]}

    block, ov = footprints()
    dm = data_module(batch_size=16)
    ds_tgs_train = SaltDataset(dm.datasets[0], 101, 101, dm.train_transform, 'signed')
    x_tgs, y_tgs = e28.stack(dm.test_dataset)
    items, vol, salt = e28.f3_items()
    x_all, y_all = e28.stack(SaltDataset(items, 101, 101, dm.valid_transform))
    inline = np.load(TILES)['orientation'] == 'inline'
    ev = np.flatnonzero((vol != 'train') & inline)
    pool_train = np.flatnonzero((vol == 'train') & inline)

    base = [load_model(m) for m in members]
    z0 = e28.predict(base, x_all)
    del base
    torch.cuda.empty_cache()
    p0 = sigmoid(z0).mean(0)
    if args.save_tiles:
        np.savez_compressed(os.path.join(args.save_tiles, 'zero_shot.npz'), p=p0.astype(np.float16),
                            y=y_all.astype(np.uint8), **{f'stat_{k}': v for k, v in tile_stats(z0, x_all).items()})

    # how much the random splits of e28 overlapped (for the record)
    out = {'set': args.set, 'members': members, 'unit': 'inline section', 'R': R, 'steps': e28.STEPS,
           'n_blocks': {v: int(len(np.unique(block[vol == v]))) for v in np.unique(vol)},
           'eval_salt_tiles_overlapping_another_eval_salt_tile':
               int(sum(ov[i, np.setdiff1d(ev[salt[ev]], [i])].any() for i in ev[salt[ev]])),
           'zero_shot_eval': score_all(p0[ev], y_all[ev], {'default_0.5': 0.5} | tgs_thr),
           'protocol_P': {}, 'protocol_T': {}}

    def finetune_predict(ft, seed_base):
        ds_f3 = SaltDataset([items[i] for i in ft], 101, 101, dm.train_transform, 'signed')
        tuned = [e28.finetune(m, ds_f3, ds_tgs_train, seed=seed_base + j) for j, m in enumerate(members)]
        z, zt = e28.predict(tuned, x_all), e28.predict(tuned, x_tgs)
        del tuned
        torch.cuda.empty_cache()
        return z, zt

    # ------------------------------------------------ protocol P
    for K in ks_p:
        rows = []
        for r in draws:
            rng = np.random.default_rng([r, K, 34])
            lab = take_blocks(ev, block, rng, salt, K)
            ft, cal = halve(lab, block, salt, rng)
            cal = purge(cal, ft, ov)
            held = purge(np.setdiff1d(ev, lab), lab, ov)
            t0 = time.time()
            z, zt = finetune_predict(ft, 5000 + 1000 * r + K)
            p = sigmoid(z).mean(0)
            cs = cal[salt[cal]]
            thr_ft, thr_0 = thresholds(loss_curves(p[cs], y_all[cs])), thresholds(loss_curves(p0[cs], y_all[cs]))
            pool2 = purge(np.setdiff1d(ev, ft), ft, ov)
            st_ref, st_held = tile_stats(z[:, cal], x_all[cal]), tile_stats(z[:, held], x_all[held])
            st_tgs = tile_stats(zt, x_tgs)
            mrng = np.random.default_rng([r, K, 99])
            if args.save_tiles:
                np.savez_compressed(os.path.join(args.save_tiles, f'P_K{K}_draw{r}.npz'), p=p.astype(np.float16),
                                    lab=lab, ft=ft, cal=cal, held=held,
                                    **{f'stat_{k}': v for k, v in tile_stats(z, x_all).items()},
                                    **{f'tgsstat_{k}': v for k, v in st_tgs.items()})
            row = {'draw': r, 'n_labelled': int(len(lab)), 'n_finetune': int(len(ft)),
                   'n_calibration': int(len(cal)), 'n_calibration_salt': int(len(cs)),
                   'n_heldout': int(len(held)), 'n_heldout_salt': int(salt[held].sum()),
                   'finetuned': {'thresholds': thr_ft, 'heldout': score_all(p[held], y_all[held],
                                                                            {'default_0.5': 0.5} | thr_ft)},
                   'recalibration_only': {'thresholds': thr_0,
                                          'heldout': score_all(p0[held], y_all[held], thr_0)},
                   'zero_shot_tgs_thresholds_heldout': score_all(p0[held], y_all[held], tgs_thr),
                   'tgs_map_after': float(indiv_scores(y_tgs.astype(np.uint8),
                                                       (sigmoid(zt).mean(0) >= 0.5).astype(np.uint8)).mean()),
                   'monitor_after_adaptation': {'false_alarm_heldout_f3': monitor(st_ref, st_held, mrng),
                                                'power_tgs_test': monitor(st_ref, st_tgs, mrng)},
                   'resplits': resplits(None, y_all, pool2, None, len(cs), block, salt, ov,
                                        np.random.default_rng([r, K, 7]), {'finetuned': p, 'zero_shot': p0})}
            row['minutes'] = (time.time() - t0) / 60
            rows.append(row)
            h = row['finetuned']['heldout']['rcps_0.1']
            rs = row['resplits']['finetuned']['eval_volumes']['0.1']['rcps']
            print(f"P K={K} draw {r}: ft {len(ft)} cal {len(cal)} ({len(cs)} salt) held {len(held)} | RCPS 0.1 thr "
                  f"{h['threshold']:.3f} missed {h['missed_salt']:.3f} prec {h['salt_precision']:.2f} mAP "
                  f"{h['kaggle_map']:.3f} | resplits missed {rs['mean_missed']:.3f} >a {rs['share_splits_above_alpha']:.2f}"
                  f" | FA n=25 {row['monitor_after_adaptation']['false_alarm_heldout_f3'].get('25')}"
                  f" | TGS mAP {row['tgs_map_after']:.3f} | {row['minutes']:.1f} min", flush=True)
        out['protocol_P'][str(K)] = rows

    # ------------------------------------------------ protocol T
    for K in (() if args.only_p else ks_t):
        rows = []
        for r in draws:
            rng = np.random.default_rng([r, K, 43])
            lab = pool_train if K >= len(pool_train) else take_blocks(pool_train, block, rng, salt, K)
            ft, cal = halve(lab, block, salt, rng)
            n_cal_before = len(cal)
            cal = purge(cal, ft, ov)
            t0 = time.time()
            z, zt = finetune_predict(ft, 7000 + 1000 * r + K)
            p = sigmoid(z).mean(0)
            cs = cal[salt[cal]]
            thr_ft = thresholds(loss_curves(p[cs], y_all[cs]))
            row = {'draw': r, 'n_labelled': int(len(lab)), 'n_finetune': int(len(ft)),
                   'n_calibration': int(len(cal)), 'n_calibration_purged': int(n_cal_before - len(cal)),
                   'n_calibration_salt': int(len(cs)),
                   'finetuned_train_volume_thresholds_on_eval': score_all(p[ev], y_all[ev], thr_ft),
                   'tgs_map_after': float(indiv_scores(y_tgs.astype(np.uint8),
                                                       (sigmoid(zt).mean(0) >= 0.5).astype(np.uint8)).mean()),
                   'resplits': resplits(None, y_all, ev, cal, len(cs), block, salt, ov,
                                        np.random.default_rng([r, K, 8]), {'finetuned': p, 'zero_shot': p0})}
            row['minutes'] = (time.time() - t0) / 60
            rows.append(row)
            a = row['finetuned_train_volume_thresholds_on_eval']['rcps_0.1']
            rs = row['resplits']['finetuned']
            print(f"T K={K} draw {r}: cal {len(cal)} ({len(cs)} salt, {row['n_calibration_purged']} purged) | "
                  f"train-vol RCPS 0.1 on eval: thr {a['threshold'] if a else None} missed "
                  f"{a['missed_salt'] if a else None} | paired: train-vol "
                  f"{rs['train_volume']['0.1']['rcps']['mean_missed']:.3f}, eval-vol "
                  f"{rs['eval_volumes']['0.1']['rcps']['mean_missed']:.3f} (>a "
                  f"{rs['eval_volumes']['0.1']['rcps']['share_splits_above_alpha']:.2f}) | {row['minutes']:.1f} min",
                  flush=True)
        out['protocol_T'][str(K)] = rows

    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'tiles': TILES, 'R': R, 'draws': list(draws)})
    if not args.smoke:
        write_json(out, result_file(args.out_name, args.set))


if __name__ == '__main__':
    main()
