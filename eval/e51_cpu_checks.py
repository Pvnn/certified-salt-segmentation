"""Further CPU analyses (F3 after adaptation, RCPS confidence level, re-splits, workload). No GPU; reads cached outputs only.

Parts (run one at a time: python e51_cpu_checks.py <part>; each writes results/cpu_checks_<part>.json):
  f3        from the e34 re-run per-tile outputs (results/cache/v2_mtl_cnaug_long/f3_blocked_tiles,
            protocol P, K = 80 / 100, three draws each; the re-run reproduces the published
            ranges, see results/f3_blocked_rerun_*.json):
              monitor after adaptation (reference = calibration half, four statistics, KS,
                  Bonferroni, level 0.01, as e34) on held-out batches of n = 10 / 25 consecutive
                  tiles in survey order (volume, inline, lateral, depth) against random batches
              sections per draw (fine-tune / calibration / held-out); RCPS at alpha 0.10 with
                  delta 0.05 / 0.10 / 0.20: threshold, held-out missed salt and precision, and over
                  R = 200 block resplits of the non-fine-tuning tiles the share above alpha (Wilson)
              section-level RCPS with every test-volume inline section not used for fine-tuning
                  as calibration: number of salt sections, threshold; minimum number of units the
                  Hoeffding-Bentkus bound needs at zero loss
              model vs image-blind depth prior (e38 construction) on held-out tiles by depth
                  offset (0 / 77 / 154): missed salt, precision, area at each one's RCPS threshold;
                  pixel AUROC of the model within 10-sample depth bins (the prior is constant within
                  a bin, AUROC 0.5)
  tgsdelta  on TGS: RCPS alpha 0.10 at delta 0.05 / 0.10 / 0.20, original protocol (validation ->
            test) and clean protocol (calibration -> test); missed salt with 95% percentile
            image-bootstrap interval, precision, mAP
  resplits  clean protocol, models fixed: 1000 random re-splits of the 700 calibration + test images
            into 300 calibration and 400 test; RCPS and CRC alpha 0.10: share of re-splits with test
            missed salt above alpha (Wilson), threshold, missed salt, precision (2.5 / 50 / 97.5
            percentiles); mAP on the first 200 re-splits
  workload  per 1000 TGS test tiles at the certified threshold (original and clean):
            tiles with predicted salt, false-salt pixels per tile and per flagged tile; referral of
            the 10% most uncertain tiles (ensemble entropy): missed salt, false salt and mAP on the
            accepted 90%; F3 after adaptation (K = 100) per held-out section
  tgscontig on TGS: clean-protocol test tiles ordered by their TGS depth value; MMD monitor
            (e42, reference = calibration part) on all windows of 50 consecutive tiles vs random
            batches; surveys of 20 windows drawn at random starts (two-in-a-row rule)
  f3counts  F3 tile counts per depth offset, salt and salt-free
Intervals: Wilson 95% for rates, percentile bootstrap 95% for means.
"""
import json
import os
import sys

import numpy as np

from common import RESULTS_DIR, ROOT, cache_dir, cached_members, sigmoid, write_json

TILE_DIR = os.environ.get('F3_TILE_DIR', os.path.join(cache_dir('v2_mtl_cnaug_long'), 'f3_blocked_tiles'))
# F3_TILE_DIR / F3_N_DRAWS / F3_OUT_SUFFIX: run the F3 part on another e34 tile folder (e.g. the clean 10-draw run)
N_DRAWS = int(os.environ.get('F3_N_DRAWS', 3))
DRAWS = [(K, r) for K in (80, 100) for r in range(N_DRAWS)]
DELTAS = (0.05, 0.10, 0.20)
ALPHA = 0.10


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(c - h, 0)), float(min(c + h, 1))]


def boot(v, rng, B=2000):
    v = np.asarray(v, float)
    m = rng.choice(v, (B, len(v))).mean(1)
    return [float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def idx(lam):
    return int(round(lam * 1000))


# ------------------------------------------------------------------ F3
def part_f3():
    import e34_f3_blocked as e34
    from e14_conformal import costs, hb_pvalue, loss_curves, rcps_lambda
    from e21_f3_zero_shot import TILES
    from e38_f3_depth_baseline import prior_probs
    from e41_f3_section_level import section_losses, tile_losses
    from scipy.stats import ks_2samp
    from sklearn.metrics import roc_auc_score

    t = np.load(TILES)
    vol, ori, sec, lat, dep = t['volume'], t['orientation'], t['section'], t['lateral'], t['depth']
    masks101 = t['masks'] > 0
    block, ov = e34.footprints()
    z0 = np.load(os.path.join(TILE_DIR, 'zero_shot.npz'))
    y = z0['y'].astype(bool)
    y = y[:, 0] if y.ndim == 4 else y
    salt = y.reshape(len(y), -1).any(1)
    ev = np.flatnonzero((vol != 'train') & (ori == 'inline'))
    rng = np.random.default_rng(51)
    out = {'n_test_volume_inline_tiles': int(len(ev)),
           'n_test_volume_inline_salt_sections': int(len(np.unique(block[ev[salt[ev]]]))),
           'draws': {}}
    # minimum units for HB at zero loss
    n_min = {}
    for d in DELTAS:
        n = 1
        while hb_pvalue(np.array([0.0]), n, ALPHA)[0] >= d:
            n += 1
        n_min[str(d)] = n
    out['hb_min_units_zero_loss_alpha_0.10'] = n_min
    stats = ('amplitude', 'ens_mi', 'ens_entropy', 'pred_share')

    def ks_alarm(ref, cond, i):
        pv = np.array([ks_2samp(ref[k], cond[k][i], method='asymp').pvalue for k in stats])
        return bool((pv * len(stats) < 0.01).any())

    for K, r in DRAWS:
        d = np.load(os.path.join(TILE_DIR, f'P_K{K}_draw{r}.npz'))
        p = d['p'].astype(np.float32)
        ft, cal, held = d['ft'], d['cal'], d['held']
        st = {k: d[f'stat_{k}'] for k in stats}
        ref = {k: st[k][cal] for k in stats}
        row = {'sections': {'finetune': int(len(np.unique(block[ft]))), 'calibration': int(len(np.unique(block[cal]))),
                            'heldout': int(len(np.unique(block[held]))),
                            'calibration_salt': int(len(np.unique(block[cal[salt[cal]]]))),
                            'heldout_salt': int(len(np.unique(block[held[salt[held]]])))},
               'tiles': {'finetune': int(len(ft)), 'calibration': int(len(cal)), 'heldout': int(len(held))}}
        # consecutive vs random held-out batches
        order = held[np.lexsort((dep[held], lat[held], sec[held], vol[held]))]
        mon = {}
        for n in (10, 25):
            wins = [order[s:s + n] for s in range(len(order) - n + 1)]
            cont = [ks_alarm(ref, st, w) for w in wins]
            rnd = [ks_alarm(ref, st, rng.choice(held, n, replace=False)) for _ in range(500)]
            mon[str(n)] = {'contiguous_windows': len(wins), 'contiguous_alarm_rate': float(np.mean(cont)),
                           'contiguous_wilson95': wilson(int(np.sum(cont)), len(cont)),
                           'random_alarm_rate': float(np.mean(rnd)), 'random_wilson95': wilson(int(np.sum(rnd)), 500),
                           'sections_per_window_mean': float(np.mean([len(np.unique(sec[w])) for w in wins]))}
        row['monitor_heldout'] = mon
        # delta sweep, single split and resplits
        cs, hs = cal[salt[cal]], held[salt[held]]
        Lc, Lh = loss_curves(p[cs], y[cs]), loss_curves(p[hs], y[hs])
        pool2 = e34.purge(np.setdiff1d(ev, ft), ft, ov)
        Lall, npix = tile_losses(p, y)
        resp = {str(dd): [] for dd in DELTAS}
        rr = np.random.default_rng([r, K, 7])
        for _ in range(200):
            c2 = e34.take_blocks(pool2, block, rr, salt, len(cs), by='salt')
            h2 = e34.purge(np.setdiff1d(pool2, c2), c2, ov)
            if salt[h2].sum() < 10:
                continue
            c2s, h2s = c2[salt[c2]], h2[salt[h2]]
            for dd in DELTAS:
                lam = rcps_lambda(Lall[c2s], ALPHA, dd)
                resp[str(dd)].append(float(Lall[h2s, idx(lam)].mean()))
        row['delta_sweep'] = {}
        for dd in DELTAS:
            lam = rcps_lambda(Lc, ALPHA, dd)
            c = costs(p[held], y[held], 1 - lam)
            v = np.array(resp[str(dd)])
            row['delta_sweep'][str(dd)] = {'threshold': float(1 - lam), 'heldout_missed': float(Lh[:, idx(lam)].mean()),
                                           'heldout_precision': c['salt_precision'],
                                           'heldout_area': c['predicted_area_over_gt_area'],
                                           'resplits': int(len(v)), 'resplit_share_above_alpha': float((v > ALPHA).mean()),
                                           'resplit_wilson95': wilson(int((v > ALPHA).sum()), len(v)),
                                           'resplit_mean_missed': float(v.mean())}
        # section-level RCPS with all non-fine-tuning test-volume sections
        Ls, secs = section_losses(pool2, Lall, npix, sec)
        lam6 = rcps_lambda(Ls, ALPHA, 0.1)
        row['section_rcps_all_sections'] = {'n_salt_sections': int(len(secs)), 'threshold': float(1 - lam6),
                                            'calibration_section_mean_missed_at_threshold': float(Ls[:, idx(lam6)].mean())}
        # depth prior vs model by depth offset
        if K == 100:
            P = prior_probs(ft, dep, masks101, np.r_[cal, held])
            rows128 = np.minimum((np.arange(128) * 101 / 128).astype(int), 100)
            pp = {i: P[i][rows128][:, rows128] for i in np.r_[cal, held]}
            lam_m = rcps_lambda(Lc, ALPHA)
            Lpc = loss_curves(np.stack([pp[i] for i in cs]), y[cs])
            lam_p = rcps_lambda(Lpc, ALPHA)
            byd = {}
            for d0 in (0, 77, 154):
                hd = held[dep[held] == d0]
                if len(hd) == 0:
                    continue
                e = {'n_tiles': int(len(hd)), 'n_salt_tiles': int(salt[hd].sum())}
                for name, prob, lam in (('model', p[hd], lam_m), ('depth_prior', np.stack([pp[i] for i in hd]), lam_p)):
                    c = costs(prob, y[hd], 1 - lam)
                    hs2 = salt[hd]
                    miss = float(loss_curves(prob[hs2], y[hd][hs2])[:, idx(lam)].mean()) if hs2.any() else None
                    e[name] = {'threshold': float(1 - lam), 'missed': miss, 'precision': c['salt_precision'],
                               'area': c['predicted_area_over_gt_area'] if hs2.any() else None,
                               'predicted_share': float((prob >= 1 - lam).mean())}
                byd[str(d0)] = e
            # pixel AUROC within 10-sample depth bins
            absd = dep[held][:, None] + rows128[None, :] * 1.0          # (n, 128) depth per row
            P_ = p[held]; Y_ = y[held]
            aucs, ws = [], []
            for b0 in range(0, 260, 10):
                m = (absd >= b0) & (absd < b0 + 10)
                if not m.any():
                    continue
                pv = P_[np.repeat(m[:, :, None], 128, 2)]
                yv = Y_[np.repeat(m[:, :, None], 128, 2)]
                if yv.all() or not yv.any():
                    continue
                k = rng.choice(len(pv), min(len(pv), 200000), replace=False)
                aucs.append(roc_auc_score(yv[k], pv[k])); ws.append(int(yv.size))
            row['depth_comparison'] = {'by_offset': byd, 'model_threshold': float(1 - lam_m),
                                       'prior_threshold': float(1 - lam_p),
                                       'within_depth_bin_pixel_auroc_mean': float(np.average(aucs, weights=ws)),
                                       'within_depth_bin_pixel_auroc_range': [float(min(aucs)), float(max(aucs))],
                                       'n_bins': len(aucs)}
        out['draws'][f'K{K}_draw{r}'] = row
        print(f'K{K} draw{r}', json.dumps({k: v for k, v in row.items() if k in ('sections', 'monitor_heldout')})[:400],
              '| delta', {k: (round(v['heldout_missed'], 3), round(v['resplit_share_above_alpha'], 3)) for k, v in row['delta_sweep'].items()},
              '| section RCPS', row['section_rcps_all_sections'], flush=True)
    return out


# ------------------------------------------------------------------ TGS helpers
def ens(split, set_name):
    members = cached_members(set_name)
    cd = cache_dir(set_name)
    y = np.load(os.path.join(cd, f'{split}_mask.npy')) > 0
    p = np.mean([sigmoid(np.load(os.path.join(cd, f'{split}_z_det_{m}.npy')).astype(np.float32)) for m in members], 0)
    return y, p


def clean_parts():
    from common import model_set
    members = model_set('v2_mtl_cnaug_long_clean')
    cd = cache_dir('v2_mtl_cnaug_long_clean')
    out = {}
    for s in ('calibration', 'test'):
        y = np.load(os.path.join(cd, f'{s}_mask.npy')) > 0
        p = np.mean([sigmoid(np.load(os.path.join(cd, f'{s}_z_det_{m}.npy')).astype(np.float32)) for m in members], 0)
        out[s] = (y, p)
    return out


def part_tgsdelta():
    from e14_conformal import costs, loss_curves, rcps_lambda
    rng = np.random.default_rng(51)
    yv, pv = ens('val', 'v2_mtl_cnaug_long')
    yt, pt = ens('test', 'v2_mtl_cnaug_long')
    cp = clean_parts()
    out = {}
    for name, (yc, pc), (ye, pe) in (('original', (yv, pv), (yt, pt)), ('clean', cp['calibration'], cp['test'])):
        sc = yc.reshape(len(yc), -1).any(1); se = ye.reshape(len(ye), -1).any(1)
        Lc, Le = loss_curves(pc[sc], yc[sc]), loss_curves(pe[se], ye[se])
        out[name] = {}
        for d in DELTAS:
            lam = rcps_lambda(Lc, ALPHA, d)
            c = costs(pe, ye, 1 - lam)
            m, lo, hi = boot(Le[:, idx(lam)], rng)
            out[name][str(d)] = {'threshold': float(1 - lam), 'missed': m, 'missed_ci95': [lo, hi],
                                 'precision': c['salt_precision'], 'map': c['kaggle_map'],
                                 'empty_flagged': c['empty_images_with_predicted_salt']}
            print(name, d, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name][str(d)].items()}, flush=True)
    return out


def part_resplits():
    from e14_conformal import crc_lambda, loss_curves, rcps_lambda
    from src.utils.metric import indiv_scores
    cp = clean_parts()
    y = np.concatenate([cp['calibration'][0], cp['test'][0]])
    p = np.concatenate([cp['calibration'][1], cp['test'][1]])
    del cp
    n = len(y)
    salt = y.reshape(n, -1).any(1)
    L = np.full((n, 1001), np.nan)
    L[salt] = loss_curves(p[salt], y[salt])
    thr_grid = 1 - np.linspace(0, 1, 1001)
    tp = np.zeros((n, 1001)); pos = np.zeros((n, 1001))
    for i in range(n):
        a = np.sort(p[i][y[i]]); b = np.sort(p[i].ravel())
        tp[i] = len(a) - np.searchsorted(a, thr_grid, side='left')
        pos[i] = len(b) - np.searchsorted(b, thr_grid, side='left')
    rng = np.random.default_rng(55)
    res = {m: {'thr': [], 'missed': [], 'prec': [], 'map': []} for m in ('rcps', 'crc')}
    for it in range(1000):
        perm = rng.permutation(n)
        c, t = perm[:300], perm[300:]
        cs, ts = c[salt[c]], t[salt[t]]
        for m, f in (('rcps', lambda L_: rcps_lambda(L_, ALPHA)), ('crc', lambda L_: crc_lambda(L_, ALPHA))):
            lam = f(L[cs]); j = idx(lam)
            res[m]['thr'].append(1 - lam)
            res[m]['missed'].append(float(L[ts, j].mean()))
            res[m]['prec'].append(float(tp[t, j].sum() / max(pos[t, j].sum(), 1)))
            if it < 200:
                res[m]['map'].append(float(indiv_scores(y[t].astype(np.uint8), (p[t] >= 1 - lam).astype(np.uint8)).mean()))
    out = {'n_resplits': 1000, 'n_calibration': 300, 'n_test': 400, 'map_resplits': 200}
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.median(v)), float(np.quantile(v, 0.975))]
    for m, d in res.items():
        miss = np.array(d['missed'])
        k = int((miss > ALPHA).sum())
        out[m] = {'share_above_alpha': k / 1000, 'wilson95': wilson(k, 1000), 'threshold_q': q(d['thr']),
                  'missed_q': q(miss), 'missed_mean': float(miss.mean()), 'precision_q': q(d['prec']), 'map_q': q(d['map'])}
        print(m, out[m], flush=True)
    return out


def part_workload():
    from e14_conformal import loss_curves
    from e15_selective import entropy_bits
    from src.utils.metric import indiv_scores
    rows = {}
    yv, pv = ens('test', 'v2_mtl_cnaug_long')
    cp = clean_parts()
    for name, (y, p), thr in (('original', (yv, pv), 0.215), ('clean', cp['test'], 0.107)):
        n = len(y)
        salt = y.reshape(n, -1).any(1)
        pred = p >= thr
        fp = (pred & ~y).reshape(n, -1).sum(1)
        flagged = pred.reshape(n, -1).any(1)
        H = entropy_bits(p).mean((1, 2))
        acc = np.argsort(H, kind='stable')[:int(round(0.9 * n))]
        ref = np.setdiff1d(np.arange(n), acc)
        L = np.full(n, np.nan)
        L[salt] = loss_curves(p[salt], y[salt])[:, idx(1 - thr)]
        sc = 1000 / n
        r = {'threshold': thr, 'n_tiles': n,
             'flagged_per_1000': float(flagged.sum() * sc),
             'false_salt_px_per_tile': float(fp.mean()), 'false_salt_px_per_flagged_tile': float(fp[flagged].mean()),
             'empty_tiles_flagged_per_1000': float((flagged & ~salt).sum() * sc),
             'referred_per_1000_at_90pct': float(len(ref) * sc),
             'accepted': {'missed_salt': float(np.nanmean(L[acc])), 'false_salt_px_per_tile': float(fp[acc].mean()),
                          'flagged_per_1000_accepted': float(flagged[acc].mean() * 1000),
                          'map_at_threshold': float(indiv_scores(y[acc].astype(np.uint8), pred[acc].astype(np.uint8)).mean()),
                          'map_at_0.5': float(indiv_scores(y[acc].astype(np.uint8), (p[acc] >= 0.5).astype(np.uint8)).mean())},
             'referred': {'missed_salt': float(np.nanmean(L[ref])), 'false_salt_px_per_tile': float(fp[ref].mean())},
             'all': {'missed_salt': float(np.nanmean(L)),
                     'map_at_0.5': float(indiv_scores(y.astype(np.uint8), (p >= 0.5).astype(np.uint8)).mean())}}
        rows[name] = r
        print(name, json.dumps(r)[:600], flush=True)
    del cp
    # F3 after adaptation, per held-out section, K = 100
    from e14_conformal import rcps_lambda
    from e21_f3_zero_shot import TILES
    t = np.load(TILES)
    sec, vol = t['section'], t['volume']
    z0 = np.load(os.path.join(TILE_DIR, 'zero_shot.npz'))
    y = z0['y'].astype(bool); y = y[:, 0] if y.ndim == 4 else y
    salt = y.reshape(len(y), -1).any(1)
    f3 = []
    for r in (0, 1, 2):
        d = np.load(os.path.join(TILE_DIR, f'P_K100_draw{r}.npz'))
        p = d['p'].astype(np.float32); cal, held = d['cal'], d['held']
        cs = cal[salt[cal]]
        lam = rcps_lambda(loss_curves(p[cs], y[cs]), ALPHA)
        thr = 1 - lam
        keys = sorted(set(zip(vol[held], sec[held])))
        per = []
        for v, s in keys:
            h = held[(vol[held] == v) & (sec[held] == s)]
            pr = p[h] >= thr
            per.append({'tiles': int(len(h)), 'flagged': int(pr.reshape(len(h), -1).any(1).sum()),
                        'false_salt_px_per_tile': float((pr & ~y[h]).reshape(len(h), -1).sum(1).mean()),
                        'salt_tiles': int(salt[h].sum())})
        f3.append({'draw': r, 'threshold': float(thr), 'n_sections': len(per),
                   'tiles_per_section_mean': float(np.mean([q['tiles'] for q in per])),
                   'flagged_share': float(sum(q['flagged'] for q in per) / sum(q['tiles'] for q in per)),
                   'false_salt_px_per_tile': float(np.mean(np.concatenate([[q['false_salt_px_per_tile']] * q['tiles'] for q in per]))),
                   'salt_tile_share': float(sum(q['salt_tiles'] for q in per) / sum(q['tiles'] for q in per))})
        print('F3', f3[-1], flush=True)
    rows['f3_after_adaptation_K100'] = f3
    return rows


def part_tgscontig():
    import e42_mmd_monitor_final as e42
    from common import data_module
    from e39_clean_protocol import load_stats
    conds, _ = load_stats(os.path.join(cache_dir('v2_mtl_cnaug_long_clean'), 'clean_monitor_r3_stats.npz'))
    ref, clean = conds['reference (calibration)'], conds['clean test']
    del conds
    dm = data_module(batch_size=16, split='clean')
    test_items = dm.datasets[2]
    z = np.array([it['z'] for it in test_items], float)
    cov = np.array([(np.asarray(it['mask']) > 0).mean() for it in test_items])
    ycache = np.load(os.path.join(cache_dir('v2_mtl_cnaug_long_clean'), 'test_mask.npy')) > 0
    cov_cache = ycache.reshape(len(ycache), -1).mean(1)
    order_check = float(np.corrcoef(cov, cov_cache)[0, 1])
    print('order check (coverage correlation, dataset vs cache):', order_check, flush=True)
    del dm, test_items
    rng = np.random.default_rng(56)
    mmd = e42.MMD7(e42.matrix(ref))
    K = mmd.kernel(e42.matrix(clean))
    order = np.argsort(z, kind='stable')
    wins = [order[s:s + e42.N] for s in range(len(order) - e42.N + 1)]
    pw = np.array([mmd.pvalue(K, w, rng)[0] for w in wins])
    pr = e42.batch_pvalues(mmd, K, len(order), 1000, rng)
    starts = rng.integers(0, len(wins), (500, 20))
    seq = pw[starts]
    surv = e42.summarise_rules(seq.reshape(-1), True)
    out = {'order_check_coverage_correlation': order_check, 'n_windows': len(wins),
           'contiguous_alarm_rate': float((pw < e42.LEVEL).mean()),
           'contiguous_wilson95': wilson(int((pw < e42.LEVEL).sum()), len(pw)),
           'random_alarm_rate': float((pr < e42.LEVEL).mean()), 'random_wilson95': wilson(int((pr < e42.LEVEL).sum()), 1000),
           'depth_range_per_window_mean': float(np.mean([np.ptp(z[w]) for w in wins])), 'depth_range_all': float(np.ptp(z)),
           'surveys_of_random_windows': surv}
    print(json.dumps(out)[:800], flush=True)
    return out


def part_f3counts():
    from e21_f3_zero_shot import TILES
    t = np.load(TILES)
    salt = (t['masks'] > 0).reshape(len(t['masks']), -1).any(1)
    out = {}
    for d0 in (0, 77, 154):
        m = t['depth'] == d0
        out[str(d0)] = {'tiles': int(m.sum()), 'salt': int((m & salt).sum()), 'empty': int((m & ~salt).sum())}
    out['total'] = {'tiles': int(len(salt)), 'salt': int(salt.sum()), 'empty': int((~salt).sum())}
    s = json.load(open(os.path.join(ROOT, 'data_external', 'f3_facies', 'tiles', 'f3_tiles_summary.json')))
    out['candidates'] = s['candidates']
    print(out)
    return out


if __name__ == '__main__':
    part = sys.argv[1]
    res = {'f3': part_f3, 'tgsdelta': part_tgsdelta, 'resplits': part_resplits, 'workload': part_workload,
           'tgscontig': part_tgscontig, 'f3counts': part_f3counts}[part]()
    res['definitions'] = __doc__
    write_json(res, f'cpu_checks_{part}' + os.environ.get('F3_OUT_SUFFIX', '') + '.json')
