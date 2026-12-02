"""Loss ablation, paired comparison against the main model (V-G). GPU for uncached sets, then CPU.

For each ablation set (default: every v2 *_long set with three finished seeds), the
deterministic test logits of each seed are taken from the e01 cache when the set has one,
otherwise computed once and stored in results/cache/ablation/<member>_test_z.npy (keyed
by checkpoint SHA-256 in a sidecar JSON). Then, on the 400 test images:
  per seed     Kaggle mAP, HD95 (images where truth and prediction both contain salt),
               ECE and boundary-band ECE (5 px), raw probabilities
  ensemble     the same for the mean probability of the three seeds
  paired test  ensemble(variant) - ensemble(reference) by paired image bootstrap
               (B = 2000, 95% percentile CI) for mAP, HD95 (on images both models and the
               truth have salt), ECE and boundary-band ECE (ECE from resampled per-image
               bin statistics)
Seed-level summaries (mean ± std over three seeds) are reported alongside, since with
three seeds a test across seeds has little power; the image bootstrap measures test-set
sampling only, not seed variation.
Outputs: results/ablation_compare.json, results/ablation_compare.md,
figures/<reference>/Fig_Loss_Ablation.png (dot plot: seeds, seed mean, ensemble).
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from common import (CACHE_DIR, RESULTS_DIR, ROOT, bin_stats, boundary_band, cache_dir, cached_members,
                    checkpoint_path, data_module, ece_from_stats, file_sha256, head_logit,
                    head_outputs_probabilities, load_model, model_set, provenance, seed_everything, sigmoid,
                    write_json)
from src.utils.boundary_metrics import hd95
from src.utils.metric import indiv_scores

ABL_CACHE = os.path.join(CACHE_DIR, 'ablation')
N_BOOT = 2000
LABEL = {'v2_ce_long': 'CE', 'v2_ce_lovasz_long': 'CE + Lovász', 'v2_mtl_ce_long': 'Multi-task, CE mask loss',
         'v2_mtl_long': 'Multi-task (main)', 'v2_mtl_cnaug_long': 'Multi-task + noise aug.',
         'v2_mtl_svls_long': 'Multi-task + SVLS'}
GRID, MUTED, INK, MAIN = '#e4e3df', '#8a8984', '#52514e', '#2a78d6'
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})


@torch.no_grad()
def member_logits(name, loader):
    """Deterministic test logits of one checkpoint, cached by checkpoint hash."""
    os.makedirs(ABL_CACHE, exist_ok=True)
    arr, meta = os.path.join(ABL_CACHE, f'{name}_test_z.npy'), os.path.join(ABL_CACHE, f'{name}_test_z.json')
    sha = file_sha256(checkpoint_path(name))
    if os.path.exists(arr) and os.path.exists(meta) and json.load(open(meta)).get('sha256') == sha:
        return np.load(arr).astype(np.float32)
    model = load_model(name)
    probs = head_outputs_probabilities(model)
    z = np.concatenate([head_logit(model(b['input'].cuda())[0], probs).float().cpu().numpy()
                        for b in tqdm(loader, desc=name, leave=False)])
    del model
    torch.cuda.empty_cache()
    np.save(arr, z.astype(np.float16))
    json.dump({'sha256': sha}, open(meta, 'w'))
    return z


def set_logits(set_name, loader):
    cached = os.path.join(cache_dir(set_name), 'members.json')
    if os.path.exists(cached):
        return {m: np.load(os.path.join(cache_dir(set_name), f'test_z_det_{m}.npy')).astype(np.float32)
                for m in cached_members(set_name)}
    return {m: member_logits(m, loader) for m in model_set(set_name)}


class Scorer:
    """Per-image quantities from which every metric, and its bootstrap, is computed."""

    def __init__(self, y, band):
        self.y, self.band = y.astype(np.uint8), band

    def __call__(self, p):
        pred = (p >= 0.5).astype(np.uint8)
        y = self.y
        both = (y.sum((1, 2)) > 0) & (pred.sum((1, 2)) > 0)
        hd = np.full(len(y), np.nan)
        hd[both] = [hd95(a, b) for a, b in zip(pred[both], y[both])]
        st = np.stack([bin_stats(pi.ravel(), yi.ravel().astype(float)) for pi, yi in zip(p, y)])
        bst = np.stack([bin_stats(pi[bi], yi[bi].astype(float)) for pi, yi, bi in zip(p, y, self.band)])
        return {'map': indiv_scores(y, pred).astype(float), 'hd': hd, 'stats': st, 'band_stats': bst}


def summarise(s, idx=None):
    i = np.arange(len(s['map'])) if idx is None else idx
    return {'kaggle_map': float(s['map'][i].mean()), 'hd95_px': float(np.nanmean(s['hd'][i])),
            'ece_pct': 100 * ece_from_stats(s['stats'][i].sum(0)),
            'band_ece_pct': 100 * ece_from_stats(s['band_stats'][i].sum(0))}


def paired(s_var, s_ref, rng):
    n = len(s_ref['map'])
    ok = ~np.isnan(s_var['hd']) & ~np.isnan(s_ref['hd'])
    point = {k: summarise(s_var)[k] - summarise(s_ref)[k] for k in ('kaggle_map', 'ece_pct', 'band_ece_pct')}
    point['hd95_px'] = float((s_var['hd'][ok] - s_ref['hd'][ok]).mean())
    boot = {k: [] for k in point}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        a, b = summarise(s_var, i), summarise(s_ref, i)
        for k in ('kaggle_map', 'ece_pct', 'band_ece_pct'):
            boot[k].append(a[k] - b[k])
        j = i[ok[i]]
        boot['hd95_px'].append((s_var['hd'][j] - s_ref['hd'][j]).mean())
    return {k: {'delta': point[k], 'ci95': [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]}
            for k in point} | {'n_hd95_images': int(ok.sum())}


def figure(res, ref, out_dir):
    sets = list(res)
    panels = [('kaggle_map', 'Test mAP'), ('hd95_px', 'HD95 (px)'), ('band_ece_pct', 'Boundary-band ECE (%)')]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), gridspec_kw={'wspace': 0.45})
    rng = np.random.default_rng(0)
    for ax, (k, ylabel) in zip(axes, panels):
        for x, s in enumerate(sets):
            vals = [m[k] for m in res[s]['per_seed'].values()]
            color = MAIN if s == ref else INK
            ax.plot([x - 0.25, x + 0.25], [np.mean(vals)] * 2, color=color, lw=2.2, solid_capstyle='round', zorder=2)
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(vals)), vals, s=14, color=color, zorder=3,
                       edgecolor='white', linewidth=0.6)
            ax.plot([x - 0.25, x + 0.25], [res[s]['ensemble'][k]] * 2, color=color, lw=1.2, ls=(0, (2, 1.5)), zorder=2)
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([LABEL.get(s, s) for s in sets], rotation=35, ha='right')
        ax.set_ylabel(ylabel)
        vals_all = [m[k] for r in res.values() for m in r['per_seed'].values()] + [r['ensemble'][k] for r in res.values()]
        pad = 0.12 * (max(vals_all) - min(vals_all) + 1e-9)
        ax.set_ylim(min(vals_all) - pad, max(vals_all) + pad)
        ax.set_xlim(-0.6, len(sets) - 0.4)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.text(0.5, -0.32, 'Dots: seeds; solid tick: seed mean; dashed tick: 3-seed ensemble. Blue: main model.', ha='center',
             fontsize=6.5, color=INK)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, 'Fig_Loss_Ablation.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference', default='v2_mtl_long')
    ap.add_argument('--sets', nargs='*', default=None, help='default: every v2_*_long set with 3 checkpoints')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='', help='output suffix, e.g. _5seed: results/ablation_compare<tag>.{json,md}')
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    sets = args.sets
    if sets is None:
        ckpts = glob.glob(os.path.join(ROOT, 'checkpoints', 'v2', '*_long_seed*.ckpt'))
        variants = sorted({os.path.basename(c).split('_seed')[0] for c in ckpts})
        sets = [f'v2_{v}' for v in variants
                if len({os.path.basename(c).split('-')[0] for c in ckpts
                        if os.path.basename(c).startswith(v + '_seed')}) >= 3]
    order = [s for s in LABEL if s in sets] + sorted(s for s in sets if s not in LABEL)
    if args.reference not in order:
        order.append(args.reference)

    dm = data_module(batch_size=16)
    loader = dm.test_dataloader()
    y = np.concatenate([b['mask'].numpy() for b in loader]) > 0
    ref_cache = os.path.join(cache_dir(args.reference), 'test_mask.npy')
    if os.path.exists(ref_cache):
        assert np.array_equal(np.load(ref_cache) > 0, y), 'test order differs from the cache'
    band = np.stack([boundary_band(m) for m in y])
    score = Scorer(y, band)

    res, ens_scores = {}, {}
    for s in order:
        z = set_logits(s, loader)
        per = {m: score(sigmoid(v)) for m, v in z.items()}
        ens = score(np.mean([sigmoid(v) for v in z.values()], axis=0))
        ens_scores[s] = ens
        res[s] = {'members': list(z), 'per_seed': {m: summarise(v) for m, v in per.items()},
                  'ensemble': summarise(ens)}
        vals = {k: np.array([v[k] for v in res[s]['per_seed'].values()]) for k in res[s]['ensemble']}
        res[s]['seed_mean_std'] = {k: [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
                                   for k, v in vals.items()}
        print(s, {k: round(v, 4) for k, v in res[s]['ensemble'].items()})
    for s in order:
        if s != args.reference:
            res[s]['paired_vs_reference'] = paired(ens_scores[s], ens_scores[args.reference], rng)

    lines = [f'# Loss ablation vs {args.reference} (test split)', '',
             f'Seed columns: mean ± std over {len(res[args.reference]["members"])} seeds (single models). '
             'Ensemble: mean probability of the seeds. '
             'Δ: ensemble minus reference ensemble, paired image bootstrap 95% CI (B = 2000). Raw probabilities.', '',
             '| Model set | mAP seeds | HD95 seeds | band ECE % seeds | mAP ens | HD95 ens | ECE % ens | band ECE % ens '
             '| Δ mAP [CI] | Δ HD95 [CI] | Δ band ECE [CI] |', '|---|---|---|---|---|---|---|---|---|---|---|']
    f = lambda v, d: f'{v:.{d}f}'
    for s in order:
        r = res[s]
        sm, e = r['seed_mean_std'], r['ensemble']
        cells = [f"{f(sm['kaggle_map'][0], 3)} ± {f(sm['kaggle_map'][1], 3)}",
                 f"{f(sm['hd95_px'][0], 1)} ± {f(sm['hd95_px'][1], 1)}",
                 f"{f(sm['band_ece_pct'][0], 1)} ± {f(sm['band_ece_pct'][1], 1)}",
                 f(e['kaggle_map'], 3), f(e['hd95_px'], 1), f(e['ece_pct'], 2), f(e['band_ece_pct'], 1)]
        if 'paired_vs_reference' in r:
            p = r['paired_vs_reference']
            for k, d in (('kaggle_map', 3), ('hd95_px', 2), ('band_ece_pct', 1)):
                cells.append(f"{p[k]['delta']:+.{d}f} [{p[k]['ci95'][0]:+.{d}f}, {p[k]['ci95'][1]:+.{d}f}]")
        else:
            cells += ['reference'] * 3
        lines.append(f'| {LABEL.get(s, s)} | ' + ' | '.join(cells) + ' |')
    with open(os.path.join(RESULTS_DIR, f'ablation_compare{args.tag}.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    figure(res, args.reference, os.path.join(ROOT, 'figures', args.reference))
    write_json({'reference': args.reference, 'sets': res, 'n_boot': N_BOOT, 'definitions': __doc__,
                'provenance': provenance(__file__, args.seed)}, f'ablation_compare{args.tag}.json')


if __name__ == '__main__':
    main()
