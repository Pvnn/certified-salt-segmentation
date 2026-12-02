"""Figures and tables generated only from results/*.json.

Outputs:
  figures/Fig_Reliability_Test.png       reliability + bin-count histogram per regime
  figures/Fig_Calibrator_Comparison.png  test ECE and NLL per calibrator (error bar:
                                               std over validation-resample refits)
  results/tables.md                            every number in the figures, as tables
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR, ROOT, result_file

OUT = os.path.join(ROOT, 'figures')
SET = 'legacy'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
SERIES = {'uncalibrated': ('#2a78d6', 'o'), 'temperature': ('#eb6834', 's'),
          'platt': ('#1baf7a', '^'), 'vector': ('#eda100', 'D')}
REGIME_LABEL = {'deterministic': 'Deterministic', 'mc_dropout': 'MC dropout (T=30)',
                'ensemble': 'Deep ensemble (N=3)'}

plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def curve(stats):
    s = np.array(stats)
    nz = s[:, 0] > 0
    return s[nz, 1] / s[nz, 0], s[nz, 2] / s[nz, 0], s[:, 0]


def reliability(cal):
    regimes = list(cal['regimes'])
    fig, axes = plt.subplots(2, len(regimes), figsize=(7.16, 3.6), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08, 'wspace': 0.3})
    edges = np.linspace(0, 1, 16)
    for j, regime in enumerate(regimes):
        block = cal['regimes'][regime]
        ax, axh = axes[0, j], axes[1, j]
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls='--', label='Perfect calibration')
        for name, metrics in (('uncalibrated', block['uncalibrated']),
                              ('temperature', block['calibrators']['temperature']['test'])):
            conf, acc, counts = curve(metrics['bin_stats'])
            color, marker = SERIES[name]
            ax.plot(conf, acc, color=color, lw=2, marker=marker, ms=4, label=name)
            if name == 'uncalibrated':
                axh.bar(edges[:-1], np.maximum(counts, 1), width=1 / 15, align='edge',
                        color=color, edgecolor='white', linewidth=0.5)
        ece_u = block['uncalibrated']['ece_class1_pct']
        ece_t = block['calibrators']['temperature']['test']['ece_class1_pct']
        ax.set_title(f"{REGIME_LABEL[regime]}\nECE {ece_u:.2f}% → {ece_t:.2f}%", color=INK, fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(color=GRID, lw=0.5)
        axh.set_yscale('log')
        axh.set_xlabel('Predicted P(salt)')
        axh.grid(color=GRID, lw=0.5, axis='y')
        if j == 0:
            ax.set_ylabel('Observed salt frequency')
            axh.set_ylabel('Pixels')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.07))
    fig.savefig(os.path.join(OUT, 'Fig_Reliability_Test.png'))
    plt.close(fig)


def calibrator_bars(cal):
    regimes = list(cal['regimes'])
    names = list(SERIES)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4))
    x = np.arange(len(regimes))
    w = 0.2
    for k, (metric, label) in enumerate((('ece_class1_pct', 'Test ECE (%)'), ('nll', 'Test NLL'))):
        ax = axes[k]
        for i, name in enumerate(names):
            vals, errs = [], []
            for regime in regimes:
                block = cal['regimes'][regime]
                if name == 'uncalibrated':
                    vals.append(block['uncalibrated'][metric])
                    errs.append(0.0)
                else:
                    c = block['calibrators'][name]
                    vals.append(c['test'][metric])
                    stab = c['val_resample_stability']
                    errs.append(stab['test_ece_std_pct'] if metric == 'ece_class1_pct' else stab['test_nll_std'])
            color, _ = SERIES[name]
            ax.bar(x + (i - 1.5) * w, vals, w * 0.92, yerr=errs, color=color, label=name,
                          error_kw={'elinewidth': 0.8, 'ecolor': INK})
        ax.set_xticks(x, [REGIME_LABEL[r].replace(' (', '\n(') for r in regimes], fontsize=7.5)
        ax.set_ylabel(label)
        ax.grid(color=GRID, lw=0.5, axis='y')
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=7, frameon=False, ncol=4, loc='upper left', bbox_to_anchor=(0, 1.18))
    fig.savefig(os.path.join(OUT, 'Fig_Calibrator_Comparison.png'))
    plt.close(fig)


def tables(cal, thr):
    lines = ['# Tables generated from results/*.json', '',
             f"Calibration protocol: {cal['protocol']}. Source commit {cal['provenance']['git']['commit'][:10]}"
             f"{' (dirty tree)' if cal['provenance']['git']['dirty'] else ''}.", '',
             '## Calibration on the test split', '',
             '| Regime | Calibrator | ECE % [95% CI] | top-label ECE % | adaptive ECE % | boundary-band ECE % '
             '| NLL | Brier | refit ECE std % |',
             '|---|---|---|---|---|---|---|---|---|']
    for regime, block in cal['regimes'].items():
        rows = [('uncalibrated', block['uncalibrated'], None)]
        rows += [(n, c['test'], c['val_resample_stability']) for n, c in block['calibrators'].items()]
        for name, m, stab in rows:
            ci = m['ece_class1_ci95_pct']
            lines.append(f"| {REGIME_LABEL[regime]} | {name} | {m['ece_class1_pct']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] "
                         f"| {m['ece_toplabel_pct']:.2f} | {m['adaptive_ece_pct']:.2f} "
                         f"| {m.get('boundary_band_ece_pct', float('nan')):.2f} | {m['nll']:.4f} | {m['brier']:.4f} "
                         f"| {'' if stab is None else format(stab['test_ece_std_pct'], '.3f')} |")
    lines += ['', '## Fitted calibrator parameters (validation split)', '',
              '| Regime | Calibrator | parameters | restarts converged | val NLL spread across restarts |',
              '|---|---|---|---|---|']
    for regime, block in cal['regimes'].items():
        for name, c in block['calibrators'].items():
            nlls = [r['val_nll'] for r in c['restarts']]
            lines.append(f"| {REGIME_LABEL[regime]} | {name} | {np.round(c['theta'], 4).tolist()} "
                         f"| {sum(r['converged'] for r in c['restarts'])}/{len(c['restarts'])} "
                         f"| {max(nlls) - min(nlls):.2e} |")
    lines += ['', '## Segmentation quality on the test split (threshold 0.5)', '',
              '| Regime | Kaggle mAP (IoU 0.5-0.95) | IoU (non-empty GT) | Dice (non-empty GT) '
              '| HD95 px (both non-empty) | empty/non-empty mismatches |', '|---|---|---|---|---|---|']
    for regime, block in cal['regimes'].items():
        g = block['geometry']
        lines.append(f"| {REGIME_LABEL[regime]} | {g['kaggle_map_iou50_95']:.4f} | {g['mean_iou_nonempty_gt']:.4f} "
                     f"| {g['dice_nonempty_gt']:.4f} | {g['hd95_px_both_nonempty']:.2f} "
                     f"(n={g['n_images_both_nonempty']}) | {g['n_empty_mismatch']} |")
    leg = cal.get('legacy_reproduction')
    if leg:
        lines += ['', '## Legacy protocol reproduction (validation split, double softmax)', '',
                  '| Quantity | Paper | Reproduced from cache |', '|---|---|---|']
        for k, v in leg['paper_values_pct'].items():
            lines.append(f"| {k} | {v} | {leg['reproduced_pct'][k]:.2f} |")
        lines.append(f"\nLegacy P(salt) range: {np.round(leg['legacy_prob_range'], 3).tolist()}")
    if thr:
        lines += ['', '## Measured throughput (batch 1, 128x128)', '',
                  '| Configuration | FPS fp32 | FPS AMP fp16 |', '|---|---|---|']
        for key in thr['timing']['fp32']:
            lines.append(f"| {key} | {thr['timing']['fp32'][key]['fps']:.1f} "
                         f"| {thr['timing']['amp_fp16'][key]['fps']:.1f} |")
        lines += ['', f"Parameters per model: {thr['n_params_per_model']:,} "
                      f"({thr['weights_mib_per_model']:.1f} MiB fp32)", '',
                  '## Peak GPU memory (MiB, fp32, batch 1)', '', '| Tile | ' +
                  ' | '.join(next(iter(thr['memory_mib'].values())).keys()) + ' |',
                  '|---|' + '---|' * len(next(iter(thr['memory_mib'].values())))]
        for tile, entry in thr['memory_mib'].items():
            cells = [f'{v:.0f}' if isinstance(v, float) else 'OOM' for v in entry.values()]
            lines.append(f"| {tile} | " + ' | '.join(cells) + ' |')
    path = os.path.join(RESULTS_DIR, result_file('tables', SET)[:-len('.json')] + '.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Wrote', path)


def main():
    global OUT, SET
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy', help="'legacy' or 'v2_<variant>'")
    SET = ap.parse_args().set
    if SET != 'legacy':
        OUT = os.path.join(OUT, SET)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, result_file('calibration', SET))) as f:
        cal = json.load(f)
    REGIME_LABEL['ensemble'] = f"Deep ensemble (N={len(cal.get('members', [None] * 3))})"
    thr_path = os.path.join(RESULTS_DIR, result_file('throughput', SET))   # per-set timing if measured
    if not os.path.exists(thr_path):
        thr_path = os.path.join(RESULTS_DIR, 'throughput.json')
    thr = json.load(open(thr_path)) if os.path.exists(thr_path) else None
    reliability(cal)
    calibrator_bars(cal)
    tables(cal, thr)


if __name__ == '__main__':
    main()
