"""F3 re-certification with the inline SECTION as calibration unit, and a contiguous hold-out. GPU.

Builds on e34 (same tiles, footprints, purge, block = whole inline section, fine-tuning of e28:
400 steps, 8 F3 + 8 TGS replay tiles, lr 1e-4). Deployed set by default; scores at 128 x 128.

(1) Section-level conformal, protocol P (labels from F3 test1 + test2), K = 100, draws 0, 1, 2,
    with exactly the e34 seeds and splits (lab = take_blocks(rng[r, K, 34]); halve; purge;
    fine-tuning seeds 5000 + 1000 r + K). After fine-tuning:
      unit      an inline section with salt; its loss at lam is the missed-salt fraction pooled
                over the salt pixels of all its tiles, L_s(lam) = sum_i miss_i(lam) / sum_i |Y_i|
      fit       RCPS (Hoeffding-Bentkus, delta 0.1) and CRC at alpha 0.10 (and 0.20) with
                n = number of calibration sections with salt
      score     held-out tiles: tile-mean missed salt, section-mean (pooled) missed salt, and
                cost (salt precision, predicted / true salt area, salt-free tiles with predicted
                salt, Kaggle mAP), next to the tile-level thresholds from the same calibration tiles
      resplits  fine-tuned model fixed; R = 200 section resplits of the test-volume tiles not
                used for fine-tuning (purged) into calibration (same number of salt sections as
                the draw's calibration half) and held-out; both units, paired
(2) Contiguous hold-out. Per test volume, the inline range covered by the tiles is cut at two
    thirds; the inline tiles of the last third form the hold-out block. Labelled sections are
    drawn only from inlines <= cut - buffer (buffer 101 inlines, the tile width, as asked; and,
    as a sensitivity run, buffer 1: inline tiles of different inlines never share a sample, which
    the purge verifies). K = min(100, tiles available); the labelled set is split by section into a
    fine-tuning and a calibration half (seeded per draw), fine-tuned as in e34 (seeds
    9000 + 1000 r + buffer), recalibrated at tile and section level, scored on the block only.
    Also: recalibration only (TGS-trained ensemble, same calibration tiles) and the number of
    (salt) tiles and sections in the block.
(3) Per-tile statistics for CPU monitor analyses, every model (zero-shot and each fine-tuned
    ensemble) on all 588 F3 tiles and the 400 TGS test tiles: amplitude (column score, e17),
    ensemble MI, ensemble entropy, predicted salt share; with volume, orientation, section id,
    salt flag and each run's role per tile (0 unused, 1 fine-tune, 2 calibration, 3 held-out /
    block). Saved to results/cache/<set>/f3_section_level_stats.npz.
Output: results/f3_section_level_<set>.json. --dry-run checks the split logic on the CPU with
stand-in probabilities (no model, no data module, no output files).
"""
import argparse
import json
import os
import time

import numpy as np

from e14_conformal import costs, crc_lambda, loss_curves, rcps_lambda
from e21_f3_zero_shot import TILES
from e34_f3_blocked import footprints, halve, purge, take_blocks

K_P, DRAWS, R = 100, (0, 1, 2), 200
ALPHAS = (0.10, 0.20)
BUFFERS = (101, 1)
idx = lambda lam: int(round(lam * 1000))


# ---------------------------------------------------------------- losses
def tile_losses(p, y):
    """(n, 1001) missed-salt fraction per tile (nan rows for salt-free tiles) and salt pixels per tile."""
    npix = y.reshape(len(y), -1).sum(1).astype(float)
    L = np.full((len(y), 1001), np.nan)
    s = npix > 0
    if s.any():
        L[s] = loss_curves(p[s], y[s])
    return L, npix


def section_losses(tiles, L, npix, section):
    """Pooled loss per section over the salt tiles in `tiles`: (n_sections_with_salt, 1001), section ids."""
    t = tiles[npix[tiles] > 0]
    secs = np.unique(section[t])
    rows = [(L[t[section[t] == s]] * npix[t[section[t] == s], None]).sum(0) / npix[t[section[t] == s]].sum()
            for s in secs]
    return (np.array(rows) if rows else np.zeros((0, 1001))), secs


def fit(Lcal):
    out = {}
    for a in ALPHAS:
        for m, f in (('rcps', rcps_lambda), ('crc', crc_lambda)):
            out[f'{m}_{a}'] = float(f(Lcal, a)) if len(Lcal) else None
    return out


def evaluate(p, y, tiles, L, npix, section, lam_map):
    """Missed salt (tile mean, section mean, pixel pooled) and cost on `tiles` for each lam."""
    st = tiles[npix[tiles] > 0]
    Ls, _ = section_losses(tiles, L, npix, section)
    out = {}
    for k, lam in lam_map.items():
        if lam is None:
            out[k] = None
            continue
        j = idx(lam)
        r = {'threshold': float(1 - lam), 'missed_salt_tile_mean': float(L[st, j].mean()),
             'missed_salt_section_mean': float(Ls[:, j].mean()),
             'missed_salt_pixel_pooled': float((L[st, j] * npix[st]).sum() / npix[st].sum()),
             'share_tiles_above_alpha': None}
        a = None if k.startswith('default') else float(k.split('_')[-1])
        if a is not None:
            r['share_tiles_above_alpha'] = float((L[st, j] > a).mean())
            r['share_sections_above_alpha'] = float((Ls[:, j] > a).mean())
        if p is not None:
            r.update(costs(p[tiles], y[tiles], 1 - lam))
            r['predicted_salt_share'] = float((p[tiles] >= 1 - lam).mean())
        out[k] = r
    return out


def both_units(cal, L, npix, section):
    cs = cal[npix[cal] > 0]
    Lsec, secs = section_losses(cal, L, npix, section)
    lam = {f'tile_{k}': v for k, v in fit(L[cs]).items()} | {f'section_{k}': v for k, v in fit(Lsec).items()}
    return lam, {'n_calibration_salt_tiles': int(len(cs)), 'n_calibration_salt_sections': int(len(secs))}


def take_sections(pool, block, rng, salt, n_sec):
    """Whole sections from `pool` in random order until n_sec sections with salt are taken."""
    chosen, count = [], 0
    for b in rng.permutation(np.unique(block[pool])):
        if count >= n_sec:
            break
        t = pool[block[pool] == b]
        chosen.append(t)
        count += int(salt[t].any())
    return np.concatenate(chosen) if chosen else np.array([], int)


def section_resplits(p, y, pool, n_sec, block, salt, ov, L, npix, section, rng, with_cost=True):
    """R resplits of `pool` by section: calibration = n_sec salt sections, held-out = purged rest."""
    acc = {}
    for _ in range(R):
        cal = take_sections(pool, block, rng, salt, n_sec)
        held = purge(np.setdiff1d(pool, cal), cal, ov)
        if salt[held].sum() < 10:
            continue
        lam, info = both_units(cal, L, npix, section)
        ev = evaluate(p if with_cost else None, y, held, L, npix, section, lam)
        for k, r in ev.items():
            if r is None:
                continue
            d = acc.setdefault(k, {})
            for kk, v in r.items():
                if v is not None:
                    d.setdefault(kk, []).append(v)
            d.setdefault('n_calibration_salt_sections', []).append(info['n_calibration_salt_sections'])
            d.setdefault('n_calibration_salt_tiles', []).append(info['n_calibration_salt_tiles'])
            d.setdefault('n_heldout_salt_tiles', []).append(int(salt[held].sum()))
    out = {}
    for k, d in acc.items():
        a = float(k.split('_')[-1])
        r = {'n_splits': len(d['threshold'])}
        r.update({f'mean_{kk}': float(np.mean(v)) for kk, v in d.items()})
        r['min_threshold'], r['max_threshold'] = float(np.min(d['threshold'])), float(np.max(d['threshold']))
        r['share_splits_tile_mean_above_alpha'] = float(np.mean(np.array(d['missed_salt_tile_mean']) > a))
        r['share_splits_section_mean_above_alpha'] = float(np.mean(np.array(d['missed_salt_section_mean']) > a))
        r['share_splits_threshold_zero'] = float(np.mean(np.array(d['threshold']) <= 0))
        out[k] = r
    return out


# ---------------------------------------------------------------- geometry
def contiguous_split(vol, ori, section, buffer):
    """Hold-out block = inline tiles in the last third of each test volume's tiled inline range; labelled pool =
    inline tiles with inline <= cut - buffer."""
    block, pool, geo = [], [], {}
    for v in ('test1', 'test2'):
        inl = (vol == v) & (ori == 'inline')
        lo, hi = int(section[inl].min()), int(section[inl].max()) + 1
        cut = lo + int(np.ceil(2 * (hi - lo) / 3))
        b = np.flatnonzero(inl & (section >= cut))
        q = np.flatnonzero(inl & (section <= cut - buffer))
        block.append(b); pool.append(q)
        geo[v] = {'inline_range_tiled': [lo, hi - 1], 'cut': cut, 'pool_max_inline': cut - buffer,
                  'n_block_tiles': int(len(b)), 'n_pool_tiles': int(len(q)),
                  'block_sections': sorted(int(s) for s in np.unique(section[b])),
                  'n_pool_sections': int(len(np.unique(section[q])))}
    return np.concatenate(block), np.concatenate(pool), geo


# ---------------------------------------------------------------- per-tile statistics
def tile_stats(z):
    from common import sigmoid
    from e07_ood import entropy_bits
    p = sigmoid(z).mean(0)
    return {'ens_mi': (entropy_bits(p) - entropy_bits(sigmoid(z)).mean(0)).mean((1, 2)).astype(np.float32),
            'ens_entropy': entropy_bits(p).mean((1, 2)).astype(np.float32),
            'pred_share': (p >= 0.5).mean((1, 2)).astype(np.float32)}


# ---------------------------------------------------------------- main
def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long')
    ap.add_argument('--dry-run', action='store_true', help='CPU split logic with stand-in probabilities')
    ap.add_argument('--smoke', action='store_true', help='GPU, 5 steps, one draw, R = 5, no output')
    ap.add_argument('--n-draws', type=int, default=len(DRAWS), help='draws 0..n-1 (0-2 reproduce the 3-draw run)')
    ap.add_argument('--buffers', default=','.join(str(b) for b in BUFFERS),
                    help='contiguous hold-out buffers in inlines, comma-separated')
    ap.add_argument('--out-name', default='f3_section_level', help='result file base name (and stats npz)')
    ap.add_argument('--e34-name', default='f3_blocked', help='e34 result file compared by draw (same run only)')
    ap.add_argument('--save-tiles', default=None,
                    help='directory for per-run ensemble probabilities on all 588 tiles (float16)')
    args = ap.parse_args()
    buffers = tuple(int(b) for b in args.buffers.split(','))
    if args.save_tiles:
        os.makedirs(args.save_tiles, exist_ok=True)
    d = np.load(TILES)
    vol, ori, sec_no = d['volume'], d['orientation'], d['section']
    block, ov = footprints()
    salt = d['masks'].reshape(len(vol), -1).any(1)
    section = np.array([f'{v}:{o}:{s}' for v, o, s in zip(vol, ori, sec_no)])
    ev = np.flatnonzero((vol != 'train') & (ori == 'inline'))
    draws = DRAWS[:1] if args.smoke else tuple(range(args.n_draws))

    if args.dry_run:
        R = 20
        rng0 = np.random.default_rng(0)
        y_all = d['masks'].astype(bool)
        p0 = np.clip(y_all * 0.75 + rng0.normal(0.1, 0.15, y_all.shape), 0, 1).astype(np.float32)
        model_p = lambda ft, seed: np.clip(y_all * 0.8 + rng0.normal(0.08, 0.12, y_all.shape), 0, 1).astype(np.float32)
        x_all = x_tgs = None
    else:
        import torch
        import e28_f3_adapt as e28
        from common import cached_members, data_module, load_model, seed_everything, sigmoid
        from e17_shift_gate import amplitude_score
        from src.datasets.salt_dataset import SaltDataset
        if args.smoke:
            e28.STEPS, R = 5, 5
        seed_everything(0)
        members = cached_members(args.set)
        dm = data_module(batch_size=16)
        ds_tgs_train = SaltDataset(dm.datasets[0], 101, 101, dm.train_transform, 'signed')
        x_tgs, _ = e28.stack(dm.test_dataset)
        items, _, _ = e28.f3_items()
        x_all, y_all = e28.stack(SaltDataset(items, 101, 101, dm.valid_transform))
        base = [load_model(m) for m in members]
        z0, zt0 = e28.predict(base, x_all), e28.predict(base, x_tgs)
        del base
        torch.cuda.empty_cache()
        p0 = sigmoid(z0).mean(0)
        if args.save_tiles:
            np.savez_compressed(os.path.join(args.save_tiles, 'zero_shot.npz'), p=p0.astype(np.float16),
                                y=y_all.astype(np.uint8))
        stats = {'amplitude_f3': amplitude_score(x_all).astype(np.float32),
                 'amplitude_tgs_test': amplitude_score(x_tgs).astype(np.float32)}
        for k, v in tile_stats(z0).items():
            stats[f'zero_shot|f3|{k}'] = v
        for k, v in tile_stats(zt0).items():
            stats[f'zero_shot|tgs_test|{k}'] = v
        del z0, zt0

        def model_p(ft, seed, key):
            ds_f3 = SaltDataset([items[i] for i in ft], 101, 101, dm.train_transform, 'signed')
            tuned = [e28.finetune(m, ds_f3, ds_tgs_train, seed=seed + j) for j, m in enumerate(members)]
            z, zt = e28.predict(tuned, x_all), e28.predict(tuned, x_tgs)
            del tuned
            torch.cuda.empty_cache()
            for k, v in tile_stats(z).items():
                stats[f'{key}|f3|{k}'] = v
            for k, v in tile_stats(zt).items():
                stats[f'{key}|tgs_test|{k}'] = v
            p = sigmoid(z).mean(0)
            if args.save_tiles:
                np.savez_compressed(os.path.join(args.save_tiles, f'{key}.npz'), p=p.astype(np.float16))
            del z, zt
            return p

    L0, npix = tile_losses(p0, y_all)
    roles = {}
    out = {'set': args.set, 'unit': 'inline section', 'R': R, 'alphas': list(ALPHAS), 'delta': 0.1,
           'n_eval_inline_tiles': int(len(ev)), 'n_eval_inline_salt_tiles': int(salt[ev].sum()),
           'n_eval_inline_salt_sections': int(len(np.unique(section[ev][salt[ev]]))),
           'protocol_P_section_level': [], 'contiguous_holdout': {}}
    e34_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results',
                            f'{args.e34_name}_{args.set}.json')
    e34 = json.load(open(e34_path))['protocol_P'].get(str(K_P)) if os.path.exists(e34_path) else None

    # ------------------------------------------------ (1) section-level conformal, protocol P
    for r in draws:
        t0 = time.time()
        rng = np.random.default_rng([r, K_P, 34])
        lab = take_blocks(ev, block, rng, salt, K_P)
        ft, cal = halve(lab, block, salt, rng)
        cal = purge(cal, ft, ov)
        held = purge(np.setdiff1d(ev, lab), lab, ov)
        pool2 = purge(np.setdiff1d(ev, ft), ft, ov)
        key = f'P{K_P}_draw{r}'
        p = model_p(ft, 5000 + 1000 * r + K_P) if args.dry_run else model_p(ft, 5000 + 1000 * r + K_P, key)
        L, _ = tile_losses(p, y_all)
        lam, info = both_units(cal, L, npix, section)
        lam0, _ = both_units(cal, L0, npix, section)
        role = np.zeros(len(vol), np.int8); role[ft] = 1; role[cal] = 2; role[held] = 3; roles[key] = role
        row = {'draw': r, 'n_labelled': int(len(lab)), 'n_finetune': int(len(ft)), 'n_calibration': int(len(cal)),
               **info, 'n_heldout': int(len(held)), 'n_heldout_salt_tiles': int(salt[held].sum()),
               'n_heldout_salt_sections': int(len(np.unique(section[held][salt[held]]))),
               'lambda': lam, 'finetuned_heldout': evaluate(p, y_all, held, L, npix, section, lam | {'default_0.5': 0.5}),
               'recalibration_only_heldout': evaluate(p0, y_all, held, L0, npix, section, lam0),
               'resplits_finetuned': section_resplits(p, y_all, pool2, info['n_calibration_salt_sections'], block,
                                                      salt, ov, L, npix, section, np.random.default_rng([r, K_P, 41])),
               'e34_tile_level_rcps_0.1_heldout_missed': (e34[r]['finetuned']['heldout']['rcps_0.1']['missed_salt']
                                                          if e34 and r < len(e34) and not args.dry_run else None)}
        row['minutes'] = (time.time() - t0) / 60
        out['protocol_P_section_level'].append(row)
        h = row['finetuned_heldout']
        rs = row['resplits_finetuned']
        fmt = lambda x: 'n/a' if x is None else f"thr {x['threshold']:.3f} miss(tile) {x['missed_salt_tile_mean']:.3f}" \
                                                f" miss(sec) {x['missed_salt_section_mean']:.3f}"
        print(f"P draw {r}: ft {len(ft)} cal {len(cal)} ({info['n_calibration_salt_tiles']} salt tiles, "
              f"{info['n_calibration_salt_sections']} salt sections) held {len(held)} | tile RCPS0.1 "
              f"{fmt(h['tile_rcps_0.1'])} | section RCPS0.1 {fmt(h['section_rcps_0.1'])} | section CRC0.1 "
              f"{fmt(h['section_crc_0.1'])} | resplits section RCPS0.1 "
              f"{rs.get('section_rcps_0.1', {}).get('mean_missed_salt_section_mean', float('nan')):.3f} "
              f"thr0 share {rs.get('section_rcps_0.1', {}).get('share_splits_threshold_zero', float('nan')):.2f}"
              f" | {row['minutes']:.1f} min", flush=True)

    # ------------------------------------------------ (2) contiguous hold-out
    for buf in buffers:
        blk, pool, geo = contiguous_split(vol, ori, sec_no, buf)
        lab_all = purge(pool, blk, ov)
        assert len(lab_all) == len(pool), 'a labelled-pool tile overlaps the block'
        K = min(K_P, len(pool))
        res = {'buffer_inlines': buf, 'geometry': geo, 'K': K, 'n_block_tiles': int(len(blk)),
               'n_block_salt_tiles': int(salt[blk].sum()),
               'n_block_salt_sections': int(len(np.unique(section[blk][salt[blk]]))),
               'n_pool_tiles': int(len(pool)), 'n_pool_salt_tiles': int(salt[pool].sum()), 'draws': []}
        res['zero_shot_block'] = evaluate(p0, y_all, blk, L0, npix, section, {'default_0.5': 0.5})
        for r in draws:
            t0 = time.time()
            rng = np.random.default_rng([r, buf, 41])
            lab = pool if K >= len(pool) else take_blocks(pool, block, rng, salt, K)
            ft, cal = halve(lab, block, salt, rng)
            cal = purge(cal, ft, ov)
            held = purge(blk, lab, ov)
            assert len(held) == len(blk)
            key = f'C{buf}_draw{r}'
            p = model_p(ft, 9000 + 1000 * r + buf) if args.dry_run else model_p(ft, 9000 + 1000 * r + buf, key)
            L, _ = tile_losses(p, y_all)
            lam, info = both_units(cal, L, npix, section)
            lam0, _ = both_units(cal, L0, npix, section)
            role = np.zeros(len(vol), np.int8); role[ft] = 1; role[cal] = 2; role[held] = 3; roles[key] = role
            row = {'draw': r, 'n_labelled': int(len(lab)), 'n_finetune': int(len(ft)), 'n_calibration': int(len(cal)),
                   **info, 'lambda': lam,
                   'finetuned_block': evaluate(p, y_all, blk, L, npix, section, lam | {'default_0.5': 0.5}),
                   'recalibration_only_block': evaluate(p0, y_all, blk, L0, npix, section, lam0),
                   'block_by_volume': {v: evaluate(p, y_all, blk[vol[blk] == v], L, npix, section,
                                                   {'tile_rcps_0.1': lam['tile_rcps_0.1'],
                                                    'section_rcps_0.1': lam['section_rcps_0.1']})
                                       for v in ('test1', 'test2') if salt[blk[vol[blk] == v]].any()}}
            row['minutes'] = (time.time() - t0) / 60
            res['draws'].append(row)
            h = row['finetuned_block']
            print(f"C buffer {buf} draw {r}: pool {len(pool)} ft {len(ft)} cal {len(cal)} "
                  f"({info['n_calibration_salt_tiles']} salt tiles, {info['n_calibration_salt_sections']} sections) "
                  f"block {len(blk)} ({res['n_block_salt_tiles']} salt) | tile RCPS0.1 {fmt(h['tile_rcps_0.1'])} | "
                  f"section RCPS0.1 {fmt(h['section_rcps_0.1'])} | tile CRC0.1 {fmt(h['tile_crc_0.1'])} | "
                  f"{row['minutes']:.1f} min", flush=True)
        out['contiguous_holdout'][str(buf)] = res

    out['definitions'] = __doc__
    if args.dry_run or args.smoke:
        print('dry run ok' if args.dry_run else 'smoke ok')
        return
    from common import cache_dir, provenance, result_file, write_json
    for k, v in roles.items():
        stats[f'{k}|role'] = v
    np.savez_compressed(os.path.join(cache_dir(args.set), f'{args.out_name}_stats.npz'), volume=vol,
                        orientation=ori, section=sec_no, section_id=section, salt=salt,
                        **{k.replace('|', '__'): v for k, v in stats.items()})
    out['stats_npz'] = os.path.join(cache_dir(args.set), f'{args.out_name}_stats.npz')
    out['steps'] = e28.STEPS
    out['provenance'] = provenance(__file__, 0, {'tiles': TILES, 'R': R, 'draws': list(draws),
                                                 'buffers': list(buffers)})
    write_json(out, result_file(args.out_name, args.set))


if __name__ == '__main__':
    main()
