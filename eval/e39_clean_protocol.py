"""Clean evaluation protocol (separate model-selection, calibration and test parts). GPU cache + feature pass, then CPU.

Design fixed before any result of this script was seen.
  split       SALT_SPLIT=clean (src/datasets/salt_data_module.py CLEAN_SPLIT): four disjoint parts
              of the 4000 labelled TGS images, stratified by salt coverage (0, (0,0.1], (0.1,0.5],
              >0.5), own seed: train 3000, model selection 300 (early stopping / checkpoint only),
              calibration 300 (thresholds and monitor reference only), test 400 (touched once, here).
  models      set v2_mtl_cnaug_long_clean: scripts/train.py --variant mtl_cnaug --recipe long
              --split clean, seeds 0, 1, 2; ensemble = mean of the members' P(salt).
  accuracy    on test: Kaggle mAP (IoU 0.50-0.95), class-1 ECE (15 bins), boundary-band ECE
              (5 px), HD95 (images where truth and prediction are non-empty), threshold 0.5;
              ensemble and per-seed mean (sd).
  guarantee   RCPS (Hoeffding-Bentkus, delta 0.1) and CRC thresholds on the missed-salt fraction,
              alpha 0.05 / 0.10 / 0.20, fitted on the calibration part's salt images only
              (e14 code); on test: missed salt with a 95% image-bootstrap interval (2000
              resamples of the salt images), salt precision, Kaggle mAP and the share of empty
              tiles with any predicted salt (empty-tile false-salt rate).
  monitor     seven per-tile statistics (e27/e35: maha, gda, knn from encoder densities fitted on
              the clean train part; amplitude; ens_mi; ens_entropy; pred_share). Reference = the
              calibration part. KS monitor: two-sided KS per statistic, Bonferroni over 7, alarm
              if min p x 7 < 0.01; MMD monitor: Gaussian-kernel MMD on the seven standardized
              statistics (e35 MMD class, 200 permutations), alarm if p < 0.01. Batches of n = 50
              without replacement: 500 (KS) / 200 (MMD) per condition, seed 0. Clean test gives
              the false-alarm rate; perturbed test gives the power.
  conditions  clean test; the six e07 perturbations (seeds as in e35); the e10 coherent sweep
              (dip 20-60 deg, L in {5, 10, 20}, A in {0.025 ... 0.3}, seeds as in e35); and a
              HELD-OUT family outside the augmentation range of the deployed model (training
              augmentation: dip 0-180 deg, L 4-30 px, A 0.02-0.2 on 30% of images): coherent
              noise (e10 generator) with L in {2, 3, 40, 60} px x A in {0.05, 0.1, 0.2}, and
              A = 0.3 at L = 10 px.
  verdict     per condition, missed salt at the clean RCPS alpha = 0.10 threshold with its 95%
              bootstrap interval: 'harmful' if the lower bound > alpha, 'borderline' if the
              interval contains alpha, 'within' if the upper bound <= alpha.
Outputs: results/clean_protocol_<set>.json and results/clean_protocol_summary.md.
"""
import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from common import (RESULTS_DIR, boundary_band, cache_dir, checkpoint_path, data_module, file_sha256, head_logit,
                    head_outputs_probabilities, load_model, model_set, provenance, seed_everything, sigmoid,
                    _json_default)

ALPHAS = (0.05, 0.10, 0.20)
DELTA = 0.1
MON_ALPHA = 0.10
N, B_KS, B_MMD, PERMS, LEVEL = 50, 500, 200, 200, 0.01
N_BOOT = 2000
HELD_OUT = [(amp, wl) for wl in (2, 3, 40, 60) for amp in (0.05, 0.1, 0.2)] + [(0.3, 10)]


# ------------------------------------------------------------------ cache
@torch.no_grad()
def cache_logits(set_name, members, dm, out_dir, limit=None):
    """Per-member deterministic logits (float16) and masks for the calibration and test parts."""
    os.makedirs(out_dir, exist_ok=True)
    models = {m: load_model(m) for m in members}
    for split, loader in (('calibration', dm.calib_dataloader()), ('test', dm.test_dataloader())):
        out = {'mask': []}
        out.update({f'z_det_{m}': [] for m in members})
        seen = 0
        for batch in tqdm(loader, desc=f'cache {split}'):
            x = batch['input'].cuda()
            out['mask'].append(np.asarray(batch['mask']).astype(np.uint8))
            for m, model in models.items():
                out[f'z_det_{m}'].append(head_logit(model(x)[0], head_outputs_probabilities(model))
                                         .cpu().numpy().astype(np.float16))
            seen += len(x)
            if limit and seen >= limit:
                break
        for k, v in out.items():
            arr = np.concatenate(v)
            if k == 'mask' and arr.ndim == 4:
                arr = arr[:, 0]
            np.save(os.path.join(out_dir, f'{split}_{k}.npy'), arr)
    with open(os.path.join(out_dir, 'members.json'), 'w') as f:
        json.dump(members, f)
    del models
    torch.cuda.empty_cache()


def load_split(out_dir, split, members):
    y = np.load(os.path.join(out_dir, f'{split}_mask.npy')) > 0
    p = {m: sigmoid(np.load(os.path.join(out_dir, f'{split}_z_det_{m}.npy')).astype(np.float32)) for m in members}
    return y, p


# ------------------------------------------------------------------ accuracy / calibration
def accuracy_block(p, y, band, seed):
    from e02_calibration import evaluate, geometry
    g = geometry(p, y)
    c = evaluate(p, y, band, 1000, seed)
    return {'kaggle_map': g['kaggle_map_iou50_95'], 'hd95_px': g['hd95_px_both_nonempty'],
            'ece_pct': c['ece_class1_pct'], 'ece_ci95_pct': c['ece_class1_ci95_pct'],
            'band_ece_pct': c.get('boundary_band_ece_pct'), 'n_images_hd95': g['n_images_both_nonempty']}


def boot_ci(v, rng, n_boot=N_BOOT):
    v = np.asarray(v, np.float64)
    v = v[~np.isnan(v)]
    m = rng.choice(v, (n_boot, len(v))).mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def verdict(lo, hi, alpha=MON_ALPHA):
    return 'harmful' if lo > alpha else ('within' if hi <= alpha else 'borderline')


# ------------------------------------------------------------------ monitor (GPU feature pass)
def monitor_stats(members, dm, thr, cache, limit=None, conds_subset=None):
    from e07_ood import PERTURBATIONS, entropy_bits, perturb
    from e10_coherent_noise import AMPLITUDES, WAVELENGTHS, add_coherent_noise
    from e14_conformal import loss_curves
    from e17_shift_gate import Density, Runner, image_scores
    from e35_monitor_extended import STATS
    from src.datasets.salt_dataset import SaltDataset
    from torch.utils.data import DataLoader

    col = int(round((1 - thr) * 1000))
    runner = Runner(members)
    # densities on the clean train part, features in chunks (low RAM)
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

    def images(loader):
        xs, ys = [], []
        for b in loader:
            xs.append(b['input'].numpy())
            ys.append(np.asarray(b['mask']) > 0)
            if limit and sum(len(v) for v in xs) >= limit:
                break
        y = np.concatenate(ys)
        return np.concatenate(xs).astype(np.float32), (y[:, 0] if y.ndim == 4 else y)

    cal, _ = images(dm.calib_dataloader())
    test, y = images(dm.test_dataloader())

    def stats(imgs, yy):
        out = {}
        for s0 in range(0, len(imgs), 100):          # chunks keep the (K, n, H, W) logits small
            run = runner(imgs[s0:s0 + 100])
            s = image_scores(run, imgs[s0:s0 + 100], dens)
            p = sigmoid(run['z']).mean(0)
            s['ens_entropy'] = entropy_bits(p).mean((1, 2))
            s['pred_share'] = (p >= 0.5).mean((1, 2))
            part = {k: np.asarray(s[k], np.float64) for k in STATS}
            if yy is not None:
                yc = yy[s0:s0 + 100]
                salt = yc.reshape(len(yc), -1).any(1)
                miss = np.full(len(yc), np.nan)
                if salt.any():
                    miss[salt] = loss_curves(p[salt], yc[salt])[:, col]
                part['missed'] = miss
            for k, v in part.items():
                out.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}

    conds = {'reference (calibration)': stats(cal, None), 'clean test': stats(test, y)}
    groups = {'clean test': 'clean'}
    # one generator per condition over all images, seeds as in e35
    todo = []
    for kind in PERTURBATIONS:
        def gen(kind=kind):
            prng = np.random.default_rng([0, PERTURBATIONS.index(kind)])
            return np.stack([perturb(test[i], kind, prng)[0] for i in range(len(test))]).astype(np.float32)
        todo.append((kind, 'e07 perturbation', gen))
    for wl in WAVELENGTHS:
        for amp in AMPLITUDES[1:]:
            def gen(amp=amp, wl=wl):
                return add_coherent_noise(test, amp, wl, np.random.default_rng([0, int(amp * 1000), wl])).astype(np.float32)
            todo.append((f'coherent A={amp} L={wl}', 'e10 coherent sweep', gen))
    for amp, wl in HELD_OUT:
        def gen(amp=amp, wl=wl):
            return add_coherent_noise(test, amp, wl, np.random.default_rng([1, int(amp * 1000), wl])).astype(np.float32)
        todo.append((f'held-out A={amp} L={wl}', 'held-out (outside augmentation range)', gen))
    if conds_subset:
        todo = [t for t in todo if t[0] in conds_subset]
    for name, group, gen in todo:
        conds[name] = stats(gen(), y)
        groups[name] = group
        print(name, flush=True)
    del runner
    torch.cuda.empty_cache()
    flat = {f'{c}|{k}': v for c, d in conds.items() for k, v in d.items()}
    np.savez_compressed(cache, **flat)
    with open(cache.replace('.npz', '_groups.json'), 'w') as f:
        json.dump(groups, f)


def load_stats(cache):
    d = np.load(cache)
    conds = {}
    for key in d.files:
        c, k = key.split('|')
        conds.setdefault(c, {})[k] = d[key]
    with open(cache.replace('.npz', '_groups.json')) as f:
        groups = json.load(f)
    return conds, groups


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_cnaug_long_clean')
    ap.add_argument('--recache', action='store_true', help='recompute logits and monitor statistics')
    ap.add_argument('--smoke', action='store_true',
                    help='tiny subsets and few batches; needs --members-set (no clean runs yet) and --out-dir')
    ap.add_argument('--members-set', default=None, help='smoke only: take checkpoints from this model set')
    ap.add_argument('--out-dir', default=RESULTS_DIR)
    args = ap.parse_args()
    seed_everything(0)
    rng = np.random.default_rng(0)
    if args.smoke and (not args.members_set or os.path.abspath(args.out_dir) == os.path.abspath(RESULTS_DIR)):
        raise SystemExit('--smoke needs --members-set and an --out-dir outside results/')

    members = model_set(args.members_set or args.set)
    limit = 48 if args.smoke else None
    n, b_ks, b_mmd, perms, n_boot = (10, 20, 10, 50, 100) if args.smoke else (N, B_KS, B_MMD, PERMS, N_BOOT)
    out_cache = os.path.join(args.out_dir, 'cache') if args.smoke else cache_dir(args.set)
    os.makedirs(out_cache, exist_ok=True)

    dm = data_module(batch_size=16, split='clean')
    have = all(os.path.exists(os.path.join(out_cache, f'{s}_z_det_{m}.npy'))
               for s in ('calibration', 'test') for m in members)
    if args.recache or not have:
        cache_logits(args.set, members, dm, out_cache, limit)

    y_cal, p_cal_m = load_split(out_cache, 'calibration', members)
    y_test, p_test_m = load_split(out_cache, 'test', members)
    p_cal = np.mean(list(p_cal_m.values()), 0)
    p_test = np.mean(list(p_test_m.values()), 0)
    band = np.stack([boundary_band(yi) for yi in y_test])

    out = {'set': args.set, 'members': members, 'smoke': args.smoke,
           'split': {'protocol': 'clean', 'sizes': [len(d) for d in dm.datasets],
                     'parts_order': '[train, model_selection, test, calibration]',
                     'coverage_class_counts': dm.split_coverage_counts,
                     'n_calibration_used': int(len(y_cal)), 'n_test_used': int(len(y_test))}}

    # accuracy / calibration on test
    acc = {'ensemble': accuracy_block(p_test, y_test, band, 0),
           'per_seed': {m: accuracy_block(p_test_m[m], y_test, band, 0) for m in members}}
    keys = ('kaggle_map', 'hd95_px', 'ece_pct', 'band_ece_pct')
    acc['per_seed_mean'] = {k: float(np.mean([acc['per_seed'][m][k] for m in members])) for k in keys}
    acc['per_seed_sd'] = {k: float(np.std([acc['per_seed'][m][k] for m in members], ddof=1)) if len(members) > 1
                          else None for k in keys}
    out['test_accuracy'] = acc
    print('ensemble', {k: round(acc['ensemble'][k], 4) for k in keys}, flush=True)
    print('per-seed mean', {k: round(v, 4) for k, v in acc['per_seed_mean'].items()}, flush=True)

    # conformal thresholds on the calibration part, evaluated on test
    from e14_conformal import GRID, costs, crc_lambda, loss_curves, rcps_lambda
    sc = y_cal.reshape(len(y_cal), -1).any(1)
    st = y_test.reshape(len(y_test), -1).any(1)
    Lc = loss_curves(p_cal[sc], y_cal[sc])
    Lt = loss_curves(p_test[st], y_test[st])
    idx = lambda lam: int(round(lam * (len(GRID) - 1)))
    conf = {'n_cal_salt_images': int(sc.sum()), 'n_test_salt_images': int(st.sum()), 'delta': DELTA,
            'default_threshold_0.5': {'test_missed_salt': float(Lt[:, 500].mean()), **costs(p_test, y_test, 0.5)}}
    for method, chooser in (('rcps', rcps_lambda), ('crc', crc_lambda)):
        conf[method] = {}
        for alpha in ALPHAS:
            lam = chooser(Lc, alpha) if method == 'crc' else chooser(Lc, alpha, DELTA)
            per = Lt[:, idx(lam)]
            m, lo, hi = boot_ci(per, rng, n_boot)
            c = costs(p_test, y_test, 1 - lam)
            conf[method][str(alpha)] = {
                'probability_threshold': float(1 - lam), 'test_missed_salt': m, 'test_missed_salt_ci95': [lo, hi],
                'salt_precision': c['salt_precision'], 'kaggle_map': c['kaggle_map'],
                'empty_tile_false_salt_rate': c['empty_images_with_predicted_salt'],
                'predicted_area_over_gt_area': c['predicted_area_over_gt_area']}
            print(f'{method} alpha {alpha}: thr {1 - lam:.3f} missed {m:.3f} [{lo:.3f},{hi:.3f}] '
                  f"prec {c['salt_precision']:.3f} mAP {c['kaggle_map']:.3f} "
                  f"empty-FP {c['empty_images_with_predicted_salt']:.3f}", flush=True)
    out['conformal'] = conf
    thr = conf['rcps'][str(MON_ALPHA)]['probability_threshold']

    # monitor and held-out shifts
    stats_cache = os.path.join(out_cache, 'clean_protocol_stats.npz')
    if args.recache or not os.path.exists(stats_cache):
        subset = None
        if args.smoke:
            subset = {'dead_traces', 'coherent A=0.1 L=10', 'held-out A=0.2 L=2', 'held-out A=0.3 L=10'}
        monitor_stats(members, dm, thr, stats_cache, limit, subset)
    import e35_monitor_extended as e35
    conds, groups = load_stats(stats_cache)
    ref = conds.pop('reference (calibration)')
    R = np.stack([ref[k] for k in e35.STATS], 1)
    mmd = e35.MMD(R)
    rows = []
    for name, c in conds.items():
        m, lo, hi = boot_ci(c['missed'], rng, n_boot)
        X = np.stack([c[k] for k in e35.STATS], 1)
        row = {'label': name, 'group': groups.get(name, ''), 'missed_salt': m, 'missed_ci95': [lo, hi],
               'verdict': verdict(lo, hi),
               'ks_alarm_rate': e35.alarm_rate(ref, c, e35.STATS, rng, n=n, b=b_ks),
               'mmd7_alarm_rate': mmd.rate(X, rng, n=n, b=b_mmd, perms=perms)}
        rows.append(row)
        print(f"{name:28s} missed {m:.3f} [{lo:.3f},{hi:.3f}] {row['verdict']:10s} "
              f"KS {row['ks_alarm_rate']:.3f} MMD7 {row['mmd7_alarm_rate']:.3f}", flush=True)
    out['monitor'] = {'reference': 'calibration part', 'n': n, 'batches_ks': b_ks, 'batches_mmd': b_mmd,
                      'permutations': perms, 'level': LEVEL, 'threshold_rcps_alpha_0.10': thr,
                      'alpha': MON_ALPHA, 'held_out_family': [{'amplitude': a, 'wavelength_px': w} for a, w in HELD_OUT],
                      'conditions': rows}
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {
        'checkpoints': {k: {'path': os.path.basename(checkpoint_path(k)), 'sha256': file_sha256(checkpoint_path(k))}
                        for k in members}})

    os.makedirs(args.out_dir, exist_ok=True)
    jpath = os.path.join(args.out_dir, f'clean_protocol_{args.set}.json')
    with open(jpath, 'w') as f:
        json.dump(out, f, indent=2, default=_json_default)
    print('Wrote', jpath)
    mpath = os.path.join(args.out_dir, 'clean_protocol_summary.md')
    with open(mpath, 'w', encoding='utf-8') as f:
        f.write(summary(out))
    print('Wrote', mpath)


def summary(o):
    a, s = o['test_accuracy'], o['split']
    L = [f"# Clean evaluation protocol: {o['set']}" + (' (SMOKE TEST, not a result)' if o['smoke'] else ''), '',
         f"Split (seed in CLEAN_SPLIT): train/model-selection/test/calibration = {s['sizes']}; "
         f"coverage classes per part {s['coverage_class_counts']}. Members: {', '.join(o['members'])}.", '',
         '## Test accuracy and calibration (threshold 0.5)', '',
         '| model | mAP | ECE % | band ECE % | HD95 px |', '|---|---|---|---|---|']
    e = a['ensemble']
    L.append(f"| ensemble | {e['kaggle_map']:.4f} | {e['ece_pct']:.2f} | {e['band_ece_pct']:.2f} | {e['hd95_px']:.2f} |")
    pm, ps = a['per_seed_mean'], a['per_seed_sd']
    f = lambda k, d: f"{pm[k]:.{d}f}" + (f" ({ps[k]:.{d}f})" if ps[k] is not None else '')
    L.append(f"| per-seed mean (sd) | {f('kaggle_map', 4)} | {f('ece_pct', 2)} | {f('band_ece_pct', 2)} | {f('hd95_px', 2)} |")
    c = o['conformal']
    L += ['', f"## Missed-salt guarantee (fitted on calibration, {c['n_cal_salt_images']} salt images; "
          f"test {c['n_test_salt_images']} salt images)", '',
          '| method | alpha | threshold | test missed salt [95% CI] | precision | mAP | empty-tile false salt |',
          '|---|---|---|---|---|---|---|']
    for m in ('rcps', 'crc'):
        for al, r in c[m].items():
            lo, hi = r['test_missed_salt_ci95']
            L.append(f"| {m.upper()} | {al} | {r['probability_threshold']:.3f} | {r['test_missed_salt']:.3f} "
                     f"[{lo:.3f}, {hi:.3f}] | {r['salt_precision']:.3f} | {r['kaggle_map']:.3f} | "
                     f"{r['empty_tile_false_salt_rate']:.3f} |")
    mo = o['monitor']
    L += ['', f"## Monitor (reference = calibration part, n = {mo['n']}, KS {mo['batches_ks']} / MMD "
          f"{mo['batches_mmd']} batches, level {mo['level']}) and missed salt at RCPS alpha = 0.10 "
          f"(threshold {mo['threshold_rcps_alpha_0.10']:.3f})", '',
          "Verdict: harmful if the lower 95% bound > 0.10; borderline if the interval contains 0.10; within otherwise. "
          "Clean-test alarm rates are false alarms; all others are power.", '',
          '| condition | group | missed salt [95% CI] | verdict | KS alarm | MMD-7 alarm |', '|---|---|---|---|---|---|']
    for r in mo['conditions']:
        lo, hi = r['missed_ci95']
        L.append(f"| {r['label']} | {r['group']} | {r['missed_salt']:.3f} [{lo:.3f}, {hi:.3f}] | {r['verdict']} | "
                 f"{r['ks_alarm_rate']:.3f} | {r['mmd7_alarm_rate']:.3f} |")
    L.append('')
    return '\n'.join(L)


if __name__ == '__main__':
    main()
