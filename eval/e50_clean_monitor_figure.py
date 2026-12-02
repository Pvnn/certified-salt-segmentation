"""Figure: alarm rate of the fixed MMD monitor against missed salt, clean protocol. CPU.

Reads results/clean_monitor_v2_mtl_cnaug_long_clean.json (e48). One point per condition: x = missed
salt with its 95% image-bootstrap interval, y = share of 500 batches of 50 tiles with an alarm,
Wilson 95% interval. Left: at the clean RCPS alpha = 0.10 threshold (0.107); right: at the
original-protocol threshold (0.215). Dashed: alpha. Output: figures/Fig_Clean_Monitor.png.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import RESULTS_DIR, ROOT

GROUPS = [('e07 perturbation', 'artifacts (e07)', '#555555', 's'),
          ('e10 coherent sweep', 'coherent sweep', '#2a78d6', 'o'),
          ('held-out coherent (outside augmentation range)', 'held-out coherent', '#8fb8ea', '^'),
          ('band-limited noise (new)', 'band-limited noise', '#eb6834', 'D')]


def main():
    d = json.load(open(os.path.join(RESULTS_DIR, 'clean_monitor_v2_mtl_cnaug_long_clean.json')))
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.edgecolor': '#888888'})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, key, title in ((axes[0], 'harm_clean_thr', 'clean threshold 0.107'),
                           (axes[1], 'harm_orig_thr', 'original threshold 0.215')):
        for g, label, col, mk in GROUPS:
            rs = [r for r in d['conditions'] if r['group'] == g]
            x = [r[key]['missed_salt'] for r in rs]
            y = [r['alarm_rate'] for r in rs]
            xe = [[max(r[key]['missed_salt'] - r[key]['missed_ci95'][0], 0) for r in rs],
                  [max(r[key]['missed_ci95'][1] - r[key]['missed_salt'], 0) for r in rs]]
            ye = [[max(r['alarm_rate'] - r['wilson95'][0], 0) for r in rs], [max(r['wilson95'][1] - r['alarm_rate'], 0) for r in rs]]
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=mk, ms=3.5, color=col, ecolor=col, elinewidth=0.6,
                        alpha=0.9, label=label, markeredgecolor='white', markeredgewidth=0.4)
        c = d['clean']
        ax.errorbar([c[key]['missed_salt']], [c['rate']], fmt='*', ms=6, color='black', label='clean test')
        ax.axvline(0.10, color='#999999', ls='--', lw=0.8)
        ax.set_xscale('symlog', linthresh=0.1)
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.05, 0.1, 0.2, 0.5, 1.0])
        ax.set_xticklabels(['0', '0.05', '0.1', '0.2', '0.5', '1'])
        ax.set_ylim(-0.03, 1.05)
        ax.grid(color='#e4e3df', lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f'Missed salt at the {title}', fontsize=7.5)
        ax.set_xlabel('Missed salt (95% interval)')
    axes[0].set_ylabel('Alarm rate, n = 50 (Wilson 95%)')
    axes[1].legend(loc='lower right', fontsize=6.5, frameon=False)
    fig.tight_layout()
    out = os.path.join(ROOT, 'figures', 'Fig_Clean_Monitor.png')
    fig.savefig(out, dpi=300)
    print('Wrote', out)


if __name__ == '__main__':
    main()
