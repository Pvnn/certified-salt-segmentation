"""Figures for the framework items (CPU; from results JSON and the cache).

  Fig_Conformal.png       missed-salt fraction on test vs target alpha, CRC (dashed) and RCPS
                          (solid) per regime, with the y = alpha line (results/conformal_<set>.json)
  Fig_Selective.png       risk-coverage curves, as mAP of the accepted images vs coverage, per
                          image-level uncertainty score; oracle order dotted, random order grey
                          (recomputed from the cache with e15.image_scores)
  Fig_Fusion_Alpha.png    test mAP, HD95 and ECE vs fusion weight alpha (alpha = 1: no fusion),
                          val-selected alpha marked (results/fusion_signed_<set>.json)
  Fig_Coherent_Aug.png    coherent-noise sweep with vs without coherent-noise training augmentation:
                          single-model mAP, ECE after TS and detection AUROC (single-model entropy)
                          vs amplitude, one column per wavelength (results/coherent_noise_<set>.json
                          and coherent_noise_<aug-set>.json); the shaded band is outside the
                          augmentation's amplitude range (> 0.2)
Series colours follow the entity across all figures: ensemble blue, MC dropout orange,
single model aqua (palette checked for colour-vision deficiency with the dataviz validator).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR, ROOT, result_file, seed_everything
from e15_selective import REGIME, image_scores, rc_curve

COLOR = {'ensemble': '#2a78d6', 'mc_dropout': '#eb6834', 'deterministic': '#1baf7a'}
LABEL = {'ensemble': 'Ensemble (N=3)', 'mc_dropout': 'MC dropout (T=30)', 'deterministic': 'Single model'}
GRID, MUTED, INK = '#e4e3df', '#8a8984', '#52514e'
plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'legend.fontsize': 6.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'lines.linewidth': 1.8})


def style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def conformal(set_name, out_dir):
    d = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', set_name))))
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    alphas = np.array(d['alphas'])
    ax.plot(alphas, alphas, color=MUTED, lw=1, ls=':', label='Target (y = α)')
    for regime in ('ensemble', 'mc_dropout', 'deterministic'):
        for method, ls in (('crc', '--'), ('rcps', '-')):
            b = d['regimes'][regime][method]
            y = [b[str(a)]['test_missed_salt'] for a in d['alphas']]
            ax.plot(alphas, y, ls, color=COLOR[regime], marker='o', ms=3.5,
                    label=f"{LABEL[regime]}, {method.upper()}")
    ax.set_xlabel('Target missed-salt rate α')
    ax.set_ylabel('Missed-salt fraction on test')
    # legend below the axes: inside, it covered the CRC curves near alpha = 0.1
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, columnspacing=1.0)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'Fig_Conformal.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def selective(set_name, out_dir, seed):
    s, risk = image_scores('test', set_name)
    n = len(risk['ensemble'])
    cov = np.arange(1, n + 1) / n
    show = [('ens_mi', 'ensemble', '-', 'Ensemble MI'), ('ens_entropy', 'ensemble', '--', 'Ensemble entropy'),
            ('det_entropy', 'deterministic', '-', 'Single-model entropy'), ('mc_mi', 'mc_dropout', '-', 'MC dropout MI')]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    rng = np.random.default_rng(seed)
    r = risk['ensemble']
    rand = np.mean([rc_curve(rng.random(n), r) for _ in range(200)], 0)
    ax.plot(cov, 1 - rand, color=MUTED, lw=1.2, ls='--', label='Random order (ensemble)')
    ax.plot(cov, 1 - rc_curve(r, r), color=MUTED, lw=1, ls=':', label='Oracle (ensemble)')
    for key, regime, ls, label in show:
        ax.plot(cov, 1 - rc_curve(s[key], risk[REGIME[key]]), ls, color=COLOR[regime], label=label)
    ax.set_xlim(0.2, 1)
    ax.set_ylim(0.65, 1.0)
    ax.set_xlabel('Coverage (share of images accepted)')
    ax.set_ylabel('mAP of accepted images')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=2, columnspacing=1.0)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'Fig_Selective.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def fusion(set_name, out_dir):
    d = json.load(open(os.path.join(RESULTS_DIR, result_file('fusion_signed', set_name))))['transforms']['signed']
    curve = sorted(d['test_curve'], key=lambda r: r['alpha'])
    a = np.array([r['alpha'] for r in curve])
    sel = d['selected_on_val']['alpha']
    # neutral y ranges, so a non-significant mAP change does not look like a large effect
    panels = [('kaggle_map_iou50_95', 'Test mAP', (0.75, 0.83)), ('hd95_px_both_nonempty', 'HD95 (px)', (10, 15)),
              ('ece_raw_pct', 'ECE (%)', (0, 32))]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, (key, lab, lim), tag in zip(axes, panels, 'abc'):
        y = np.array([r[key] for r in curve])
        ax.plot(a, y, '-o', color=COLOR['deterministic'], ms=3.5)
        ax.axvline(sel, color=MUTED, lw=1, ls='--')
        ax.axvline(1.0, color=MUTED, lw=1, ls=':')
        ax.set_xlabel(r'Fusion weight $\alpha_f$ (1 = network only)')
        ax.set_ylabel(lab)
        ax.set_ylim(*lim)
        ax.text(-0.22, 1.02, f'({tag})', transform=ax.transAxes, fontsize=8, va='bottom', color=INK)
        style(ax)
    axes[0].text(sel, 0.755, ' val-selected', color=INK, fontsize=6.5, va='bottom')
    fig.tight_layout(w_pad=2)
    fig.savefig(os.path.join(out_dir, 'Fig_Fusion_Alpha.png'), dpi=300)
    plt.close(fig)


def coherent_aug(set_name, aug_set, out_dir):
    runs = {}
    for name in (set_name, aug_set):
        path = os.path.join(RESULTS_DIR, result_file('coherent_noise', name))
        if not os.path.exists(path):
            print(f'missing {path}; skipping Fig_Coherent_Aug')
            return
        runs[name] = json.load(open(path))['rows']
    style_of = {set_name: dict(color=INK, ls='--', marker='o', label='Without augmentation'),
                aug_set: dict(color=COLOR['deterministic'], ls='-', marker='s', label='With coherent-noise augmentation')}
    metrics = [('mAP', lambda r: r['kaggle_map_det'], (0.3, 0.82)),
               ('ECE after TS (%)', lambda r: r['det']['ece_ts_pct'], (0, 28)),
               ('Detection AUROC\n(entropy)', lambda r: r['detection_auroc']['det_entropy'], (0, 1))]
    wls = (5, 10, 20)
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 4.6), sharex=True, gridspec_kw={'hspace': 0.18, 'wspace': 0.3})
    for j, wl in enumerate(wls):
        for i, (ylabel, get, ylim) in enumerate(metrics):
            ax = axes[i, j]
            ax.axvspan(0.2, 0.31, color=GRID, alpha=0.6, lw=0)
            if i == 2:
                ax.axhline(0.5, color=MUTED, lw=1, ls=':')
            for name, rows in runs.items():
                clean = next(r for r in rows if r['amplitude'] == 0)
                sel = ([] if i == 2 else [clean]) + [r for r in rows if r['wavelength_px'] == wl]
                ax.plot([r['amplitude'] for r in sel], [get(r) for r in sel], ms=3.5, **style_of[name])
            ax.set_ylim(*ylim)
            style(ax)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(f'Wavelength {wl} px', fontsize=7.5, color=INK)
            if i == 2:
                ax.set_xlabel('Noise amplitude')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(os.path.join(out_dir, 'Fig_Coherent_Aug.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--aug-set', default='v2_mtl_cnaug_long', help='model set trained with coherent-noise augmentation')
    ap.add_argument('--only', default='conformal,fusion,selective,coherent_aug',
                    help='comma-separated subset; the deployed (augmented) set uses conformal,selective')
    args = ap.parse_args()
    seed_everything(args.seed)
    out_dir = os.path.join(ROOT, 'figures', args.set)
    os.makedirs(out_dir, exist_ok=True)
    only = set(args.only.split(','))
    if 'conformal' in only:
        conformal(args.set, out_dir)
    if 'fusion' in only:
        fusion(args.set, out_dir)
    if 'selective' in only:
        selective(args.set, out_dir, args.seed)
    if 'coherent_aug' in only:
        coherent_aug(args.set, args.aug_set, out_dir)
    print('wrote', out_dir)


if __name__ == '__main__':
    main()
