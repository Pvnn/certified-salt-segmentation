"""Cost of the missed-salt certificate against simple alternatives. CPU only, from the cache.

All rules are fitted on the 360 validation images and evaluated on the 400 test images
(128 x 128, ensemble probability = mean of the member sigmoids):
  rcps / crc        conformal thresholds of e14 (delta 0.1), threshold = 1 - lam_hat
  fixed_val         validation-tuned threshold: the largest probability threshold on the same
                    1001-point grid whose validation mean missed-salt fraction is <= alpha
                    (plug-in, no finite-sample correction, no guarantee)
  dilation_r        the default 0.5 mask dilated by a disk of radius r px; per alpha the
                    smallest r whose validation missed fraction is <= alpha is the fitted rule,
                    and the smallest r reaching alpha on test is reported for reference
  depth_hard        model-free: depth bins = validation deciles of the TGS per-image depth;
                    predict salt on the whole tile when the validation salt-presence rate of
                    its bin is >= cut; cut = largest value whose validation missed <= alpha
  depth_soft_rcps   model-free: per-pixel probability = validation salt frequency of the
                    tile's depth bin at that row (column-averaged), thresholded by RCPS
Metrics on test, for every rule: missed salt (mean over salt tiles, 95% image-bootstrap CI),
share of salt tiles whose own missed fraction exceeds alpha, salt precision, predicted/true
salt area on salt tiles, false-salt pixels per tile, share of salt-free tiles with predicted
salt, Kaggle mAP (src/utils/metric.indiv_scores), and interpreter workload: tiles to review
per 1000 tiles if every tile with predicted salt is checked, false-salt pixels per 1000 tiles.
The depth of each tile is not in the cache; the split of SaltDataModule (train_test_split,
random_state 42, no stratification, splits .8/.1/.1) is replayed on the image ids and checked
against the cached masks.
Clean protocol (--fit-split calibration): every rule is fitted on the 300 calibration images and
evaluated on the 400 clean test images; the clean split is replayed with e55.splits() and checked
against the cached masks in the same way.
"""
import argparse
import csv
import os

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from skimage import io
from sklearn.model_selection import train_test_split

from common import ROOT, cache_dir, cached_members, provenance, result_file, seed_everything, sigmoid, write_json
from e14_conformal import GRID, crc_lambda, loss_curves, rcps_lambda
from src.utils.metric import indiv_scores

ALPHAS = [0.02, 0.05, 0.10, 0.15, 0.20]
DELTA = 0.1
RADII = [1, 2, 3, 5, 8, 12, 16]          # 1-8 requested; 12, 16 added so low alphas can be reached
N_DEPTH_BINS = 10


# ------------------------------------------------------------------ data
def ensemble_prob(split, set_name):
    d = cache_dir(set_name)
    acc = None
    for m in cached_members(set_name):
        z = np.load(os.path.join(d, f'{split}_z_det_{m}.npy'), mmap_mode='r')
        s = sigmoid(np.asarray(z, np.float32))
        acc = s if acc is None else acc + s
        del z
    return acc / len(cached_members(set_name))


def load_mask(split, set_name):
    return np.load(os.path.join(cache_dir(set_name), f'{split}_mask.npy')).astype(bool)


def split_depths(y_val, y_test, fit_split='val'):
    """Replay SaltDataModule._load_data's split on ids; return depths aligned with the cache."""
    data = os.path.join(ROOT, 'data')
    with open(os.path.join(data, 'train.csv')) as f:
        ids = [row[0] for row in csv.reader(f)][1:]
    depths = pd.read_csv(os.path.join(data, 'depths.csv')).set_index('id')['z']
    z = np.array([int(depths.get(i, 0)) for i in ids])
    idx = np.arange(len(ids))
    if fit_split == 'calibration':
        from e55_cpu_checks3 import splits
        sp = splits()
        val_idx, test_idx = sp['clean_cal'], sp['clean_test']
    else:
        train_idx, test_idx = train_test_split(idx, test_size=0.1, random_state=42)
        _, val_idx = train_test_split(train_idx, test_size=0.1, random_state=42)
    check = {}
    for name, sel, y in (('val', val_idx, y_val), ('test', test_idx, y_test)):
        assert len(sel) == len(y), (name, len(sel), len(y))
        m = np.stack([cv2.resize((io.imread(os.path.join(data, 'train', 'masks', f'{ids[i]}.png'), as_gray=True) > 0)
                                 .astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) for i in sel]).astype(bool)
        check[name] = {'n': int(len(sel)), 'masks_identical': bool((m == y).all()),
                       'n_tiles_mismatch': int((m != y).reshape(len(y), -1).any(1).sum())}
        if not check[name]['masks_identical']:
            raise SystemExit(f'Split replay does not match cached {name} masks: {check[name]}')
    return z[val_idx], z[test_idx], check


# --------------------------------------------------------------- metrics
def per_image_missed(pred, y):
    salt = y.reshape(len(y), -1).any(1)
    tp = (pred[salt] & y[salt]).reshape(salt.sum(), -1).sum(1)
    return 1 - tp / y[salt].reshape(salt.sum(), -1).sum(1)


def evaluate(pred, y, alpha, rng, n_boot):
    n = len(y)
    salt = y.reshape(n, -1).any(1)
    missed = per_image_missed(pred, y)
    boot = [missed[rng.integers(0, len(missed), len(missed))].mean() for _ in range(n_boot)]
    fp = (pred & ~y).sum()
    any_pred = pred.reshape(n, -1).any(1)
    return {'test_missed_salt': float(missed.mean()),
            'test_missed_salt_ci95': [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            'test_share_salt_tiles_above_alpha': None if alpha is None else float((missed > alpha).mean()),
            'salt_precision': float((pred & y).sum() / max(pred.sum(), 1)),
            'predicted_area_over_gt_area': float(pred[salt].sum() / max(y[salt].sum(), 1)),
            'false_salt_pixels_per_tile': float(fp / n),
            'salt_free_tiles_with_predicted_salt': float(any_pred[~salt].mean()),
            'kaggle_map': float(indiv_scores(y.astype(np.uint8), pred.astype(np.uint8)).mean()),
            'tiles_to_review_per_1000': float(1000 * any_pred.mean()),
            'false_salt_pixels_per_1000_tiles': float(1000 * fp / n)}


def dilate(mask, r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx ** 2 + yy ** 2 <= r ** 2
    return np.stack([binary_dilation(m, disk) for m in mask])


def fixed_lambda(losses, alpha):
    ok = losses.mean(0) <= alpha
    return GRID[np.argmax(ok)] if ok.any() else 1.0


# ---------------------------------------------------------------- rules
def model_rules(set_name, rng, n_boot, fit_split='val'):
    y_val, y_test = load_mask(fit_split, set_name), load_mask('test', set_name)
    p_val = ensemble_prob(fit_split, set_name)
    sv = y_val.reshape(len(y_val), -1).any(1)
    Lv = loss_curves(p_val[sv], y_val[sv])
    m_val05 = p_val >= 0.5
    del p_val
    dil_val = {r: float(per_image_missed(dilate(m_val05, r), y_val).mean()) for r in RADII}
    del m_val05
    p_test = ensemble_prob('test', set_name)
    out = {'set': set_name, 'members': cached_members(set_name), 'fit_split': fit_split, 'n_val': int(len(y_val)),
           'n_test': int(len(y_test)), 'n_val_salt': int(sv.sum()),
           'n_test_salt': int(y_test.reshape(len(y_test), -1).any(1).sum()), 'rules': {}}
    R = out['rules']
    R['default_0.5'] = {'threshold': 0.5, **evaluate(p_test >= 0.5, y_test, None, rng, n_boot)}
    for method, chooser in (('rcps', lambda L, a: rcps_lambda(L, a, DELTA)), ('crc', crc_lambda),
                            ('fixed_val', fixed_lambda)):
        R[method] = {}
        for a in ALPHAS:
            lam = chooser(Lv, a)
            thr = 1 - lam
            R[method][str(a)] = {'probability_threshold': float(thr),
                                 'val_missed_salt': float(Lv[:, int(round(lam * (len(GRID) - 1)))].mean()),
                                 **evaluate(p_test >= thr, y_test, a, rng, n_boot)}
    m05 = p_test >= 0.5
    del p_test
    R['dilation'] = {'radii': {}, 'val_missed_salt': {str(r): v for r, v in dil_val.items()}}
    for r in RADII:
        R['dilation']['radii'][str(r)] = evaluate(dilate(m05, r), y_test, None, rng, n_boot)
    R['dilation']['by_alpha'] = {}
    for a in ALPHAS:
        r_val = next((r for r in RADII if dil_val[r] <= a), None)
        r_test = next((r for r in RADII if R['dilation']['radii'][str(r)]['test_missed_salt'] <= a), None)
        row = {'r_fitted_on_val': r_val, 'r_needed_on_test': r_test}
        if r_val is not None:
            row.update(R['dilation']['radii'][str(r_val)])
            row['test_share_salt_tiles_above_alpha'] = float((per_image_missed(dilate(m05, r_val), y_test) > a).mean())
        R['dilation']['by_alpha'][str(a)] = row
    return out, y_val, y_test


def depth_rules(y_val, y_test, z_val, z_test, rng, n_boot):
    edges = np.quantile(z_val, np.linspace(0, 1, N_DEPTH_BINS + 1))[1:-1]
    bv, bt = np.digitize(z_val, edges), np.digitize(z_test, edges)
    sv = y_val.reshape(len(y_val), -1).any(1)
    presence = np.array([sv[bv == b].mean() for b in range(N_DEPTH_BINS)])
    row_freq = np.stack([y_val[bv == b].mean((0, 2)) for b in range(N_DEPTH_BINS)])   # (bins, 128)
    out = {'bin_edges_ft': edges.tolist(), 'val_presence_rate_by_bin': presence.tolist(),
           'val_n_by_bin': np.bincount(bv, minlength=N_DEPTH_BINS).tolist(), 'hard': {}, 'soft_rcps': {}}
    # hard: whole tile is salt when its bin's presence rate >= cut
    for a in ALPHAS:
        chosen = None
        for cut in sorted(set(presence), reverse=True) + [0.0]:
            on = presence[bv] >= cut
            if (~on[sv]).mean() <= a:          # missed fraction = share of salt tiles not flagged
                chosen = cut
                break
        on_t = presence[bt] >= chosen
        pred = np.broadcast_to(on_t[:, None, None], y_test.shape)
        out['hard'][str(a)] = {'presence_cut': float(chosen), 'n_bins_flagged': int((presence >= chosen).sum()),
                               **evaluate(pred, y_test, a, rng, n_boot)}
    # soft: probability = validation salt frequency of (depth bin, row)
    pv = np.broadcast_to(row_freq[bv][:, :, None], y_val.shape).astype(np.float32)
    Lv = loss_curves(pv[sv], y_val[sv])
    del pv
    pt = np.broadcast_to(row_freq[bt][:, :, None], y_test.shape)
    for a in ALPHAS:
        lam = rcps_lambda(Lv, a, DELTA)
        out['soft_rcps'][str(a)] = {'probability_threshold': float(1 - lam),
                                    **evaluate(pt >= 1 - lam, y_test, a, rng, n_boot)}
    return out


# --------------------------------------------------------------- summary
COLS = [('test_missed_salt', 'missed', '{:.3f}'), ('ci', '95% CI', None),
        ('test_share_salt_tiles_above_alpha', '>a', '{:.2f}'), ('salt_precision', 'prec', '{:.2f}'),
        ('predicted_area_over_gt_area', 'area', '{:.2f}'), ('false_salt_pixels_per_tile', 'FP px/tile', '{:.0f}'),
        ('salt_free_tiles_with_predicted_salt', 'empty flagged', '{:.2f}'), ('kaggle_map', 'mAP', '{:.3f}'),
        ('tiles_to_review_per_1000', 'review/1000', '{:.0f}'), ('false_salt_pixels_per_1000_tiles', 'FP px/1000', '{:.0f}')]


def md_row(rule, alpha, setting, r):
    cells = [rule, alpha, setting]
    for k, _, fmt in COLS:
        if k == 'ci':
            cells.append('[{:.3f}, {:.3f}]'.format(*r['test_missed_salt_ci95']))
        else:
            v = r.get(k)
            cells.append('-' if v is None else fmt.format(v))
    return '| ' + ' | '.join(str(c) for c in cells) + ' |'


def summary_md(results):
    lines = ['# Cost of the missed-salt certificate vs simple rules (TGS test, 400 tiles; fitted on 360 val)', '',
             'Columns: missed = mean missed-salt fraction over salt tiles; >a = share of salt tiles whose own missed '
             'fraction exceeds alpha; prec = salt precision; area = predicted/true salt area on salt tiles; '
             'FP px/tile = false-salt pixels per tile (128x128); empty flagged = share of salt-free tiles with any '
             'predicted salt; review/1000 = tiles with predicted salt per 1000 tiles; FP px/1000 = false-salt pixels '
             'per 1000 tiles. Only RCPS carries a finite-sample guarantee (P(risk > alpha) <= 0.1); CRC bounds the '
             'expected risk; the other rules are plug-in fits.', '']
    hdr = '| rule | alpha | setting | ' + ' | '.join(c[1] for c in COLS) + ' |'
    sep = '|' + '---|' * (3 + len(COLS))
    for set_name, res in results['model_sets'].items():
        R = res['rules']
        lines += [f'## {set_name} ensemble ({", ".join(res["members"])})', '', hdr, sep,
                  md_row('default 0.5', '-', 'thr 0.500', R['default_0.5'])]
        for a in map(str, ALPHAS):
            lines.append(md_row('RCPS', a, f"thr {R['rcps'][a]['probability_threshold']:.3f}", R['rcps'][a]))
            lines.append(md_row('CRC', a, f"thr {R['crc'][a]['probability_threshold']:.3f}", R['crc'][a]))
            lines.append(md_row('fixed (val)', a, f"thr {R['fixed_val'][a]['probability_threshold']:.3f}",
                                R['fixed_val'][a]))
            d = R['dilation']['by_alpha'][a]
            if d['r_fitted_on_val'] is not None:
                lines.append(md_row('dilation (val)', a, f"r {d['r_fitted_on_val']} px (test needs "
                                    f"{d['r_needed_on_test'] if d['r_needed_on_test'] is not None else '>16'})", d))
            else:
                lines.append(f'| dilation (val) | {a} | r > 16 px needed | ' + ' | '.join(['-'] * len(COLS)) + ' |')
            if set_name in results.get('depth_prior', {}):
                dp = results['depth_prior'][set_name]
                lines.append(md_row('depth hard', a, f"cut {dp['hard'][a]['presence_cut']:.2f} "
                                    f"({dp['hard'][a]['n_bins_flagged']}/{N_DEPTH_BINS} bins)", dp['hard'][a]))
                lines.append(md_row('depth soft + RCPS', a, f"thr {dp['soft_rcps'][a]['probability_threshold']:.3f}",
                                    dp['soft_rcps'][a]))
        lines += ['', 'Dilation of the 0.5 mask, all radii (test):', '',
                  '| r (px) | val missed | ' + ' | '.join(c[1] for c in COLS) + ' |', '|' + '---|' * (2 + len(COLS))]
        for r, row in R['dilation']['radii'].items():
            lines.append(md_row(r, f"{R['dilation']['val_missed_salt'][r]:.3f}", '', row).replace(
                f'| {r} | ', f'| {r} | ', 1).replace(' |  | ', ' | ', 1))
        lines.append('')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='+', default=['v2_mtl_cnaug_long', 'v2_mtl_long'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--fit-split', default='val', help='val (original) or calibration (clean protocol)')
    args = ap.parse_args()
    from common import check_fit_split
    check_fit_split(args.fit_split)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    results = {'fit_split': args.fit_split, 'alphas': ALPHAS, 'delta': DELTA, 'radii': RADII, 'n_depth_bins': N_DEPTH_BINS,
               'model_sets': {}, 'depth_prior': {}}
    for i, s in enumerate(args.sets):
        if not os.path.isdir(cache_dir(s)):
            print(f'skip {s}: no cache')
            continue
        res, y_val, y_test = model_rules(s, rng, args.n_boot, args.fit_split)
        results['model_sets'][s] = res
        if i == 0:   # the depth prior is model-free; computed once, on the first (deployed) set's split
            z_val, z_test, check = split_depths(y_val, y_test, args.fit_split)
            results['split_replay_check'] = check
            results['depth_prior'][s] = depth_rules(y_val, y_test, z_val, z_test, rng, args.n_boot)
        del y_val, y_test
        rc = res['rules']['rcps']['0.1']
        print(f"{s}: RCPS a=0.10 thr {rc['probability_threshold']:.3f} missed {rc['test_missed_salt']:.3f} "
              f"prec {rc['salt_precision']:.3f} mAP {rc['kaggle_map']:.4f} empty {rc['salt_free_tiles_with_predicted_salt']:.3f}")

    results['definitions'] = __doc__
    results['provenance'] = provenance(__file__, args.seed, {'n_boot': args.n_boot, 'grid': len(GRID)})
    write_json(results, result_file('cost_baselines', args.sets[0]))
    path = os.path.join(ROOT, 'results', 'cost_baselines_summary.md' if args.fit_split == 'val'
                        else f'cost_baselines_summary_{args.sets[0]}.md')
    with open(path, 'w') as f:
        f.write(summary_md(results))
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
