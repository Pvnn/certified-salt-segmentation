"""Uncertainty figures and tables from results/uncertainty*.json, ood*.json, coherent_noise*.json.

Outputs (figures[/<set>]/):
  Fig_Sparsification.png   sparsification curves vs the oracle (AUSE in the legend)
  Fig_T_Ablation.png       AUSE(MI) vs number of MC passes, with the ensemble and
                           single-model references
  Fig_OOD_Detection.png    image-level detection AUROC per perturbation, and mAP drop
  Fig_Coherent_Noise.png   mAP, ECE after temperature scaling, and detection AUROC vs
                           coherent-noise amplitude, one line per wavelength
and results/uq_tables[_<set>].md with every plotted value.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR, ROOT, result_file

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
HATCH = ['', '//', '..', 'xx', '\\\\']
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def load(base, set_name):
    path = os.path.join(RESULTS_DIR, result_file(base, set_name))
    if not os.path.exists(path):
        print(f'missing {path}; skipping')
        return None
    with open(path) as f:
        return json.load(f)


def style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def sparsification_fig(unc, out, lines):
    if 'fractions' not in unc:
        print('uncertainty results have no stored curves (re-run e05); skipping sparsification figure')
        return
    f = np.array(unc['fractions'])
    ens = next(k for k in unc['point'] if k.startswith('ensemble'))
    series = [(ens, 'mutual_information', f'Ensemble MI'), ('mc_T5', 'mutual_information', 'MC dropout T=5 MI'),
              ('mc_T30', 'mutual_information', 'MC dropout T=30 MI'),
              ('deterministic', 'total_entropy', 'Single model entropy')]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, (m, key, label) in enumerate(series):
        if m not in unc['point']:
            continue
        pt = unc['point'][m]
        ax.plot(f, pt[f'curve_{key}'], color=PALETTE[i], lw=1.8, label=f"{label} (AUSE {pt[f'ause_{key}']:.4f})")
    ax.plot(f, unc['point'][ens]['curve_oracle'], color=INK2, lw=1.2, ls='--', label='Oracle')
    ax.set_xlabel('Fraction of most-uncertain pixels removed')
    ax.set_ylabel('Pixel error rate of remaining pixels')
    style(ax)
    ax.legend(fontsize=6.3, frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(-0.02, 1.0))
    fig.savefig(os.path.join(out, 'Fig_Sparsification.png'))
    plt.close(fig)
    lines += ['## AUSE and error-detection AUROC (test split)', '',
              '| Method | uncertainty | AUSE | 95% CI | error AUROC |', '|---|---|---|---|---|']
    for m, pt in unc['point'].items():
        for key in ('total_entropy', 'mutual_information'):
            if f'ause_{key}' in pt:
                ci = unc['bootstrap'].get(f'{m}_{key}', {}).get('ci95')
                ci_s = f'[{ci[0]:.4f}, {ci[1]:.4f}]' if ci else ''
                lines.append(f"| {m} | {key} | {pt[f'ause_{key}']:.4f} | {ci_s} | {pt[f'auroc_error_{key}']:.3f} |")
    lines += ['', '## Paired MC-vs-ensemble comparisons', '',
              '| Comparison | delta AUSE | 90% CI | margin | equivalent (TOST) |', '|---|---|---|---|---|']
    for name, c in unc['paired_comparisons'].items():
        lines.append(f"| {name} | {c['delta_point']:.4f} | [{c['delta_ci90'][0]:.4f}, {c['delta_ci90'][1]:.4f}] "
                     f"| ±{c['equivalence_margin']:.4f} | {c['tost_equivalent']} |")
    lines.append('')


def t_ablation_fig(unc, out, lines):
    ab = unc['t_ablation']
    ts = np.array([int(k[1:]) for k in ab])
    mean = np.array([v['ause_mi_mean'] for v in ab.values()])
    sd = np.array([v['ause_mi_std_pass_subsets'] for v in ab.values()])
    ci = np.array([v['ause_mi_ci95_bootstrap'] for v in ab.values()])
    ens = next(k for k in unc['point'] if k.startswith('ensemble'))
    ens_ci = unc['bootstrap'][f'{ens}_mutual_information']['ci95']
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.fill_between(ts, ci[:, 0], ci[:, 1], color=PALETTE[0], alpha=0.15, lw=0, label='MC dropout, 95% bootstrap CI')
    ax.errorbar(ts, mean, yerr=sd, color=PALETTE[0], marker='o', ms=4, lw=1.8, capsize=2,
                label='MC dropout MI (± std over pass subsets)')
    ax.axhspan(*ens_ci, color=PALETTE[2], alpha=0.2, lw=0)
    ens_label = f"Ensemble (N={ens.rsplit('N', 1)[1]}) MI, 95% CI band"
    ax.axhline(unc['point'][ens]['ause_mutual_information'], color=PALETTE[2], lw=1.5, label=ens_label)
    ax.axhline(unc['point']['deterministic']['ause_total_entropy'], color=PALETTE[1], lw=1.5, ls='--',
               label='Single model entropy')
    ax.set_xlabel('MC dropout passes T (log scale)')
    ax.set_ylabel('AUSE (lower is better)')
    ax.set_xscale('log')
    ax.set_xticks(ts, [str(t) for t in ts])
    ax.minorticks_off()
    style(ax)
    ax.legend(fontsize=6, frameon=False, loc='upper left', bbox_to_anchor=(0, 1.32), ncol=2)
    fig.savefig(os.path.join(out, 'Fig_T_Ablation.png'))
    plt.close(fig)
    lines += ['## MC-dropout pass ablation (AUSE of MI)', '', '| T | mean over pass subsets | std | 95% bootstrap CI |',
              '|---|---|---|---|']
    for t, m, s, c in zip(ts, mean, sd, ci):
        lines.append(f'| {t} | {m:.4f} | {s:.4f} | [{c[0]:.4f}, {c[1]:.4f}] |')
    lines.append('')


OOD_SCORES = [('deterministic/total_entropy', 'Single model entropy'),
              ('mc_dropout/mutual_information', 'MC dropout MI'),
              ('ensemble/mutual_information', 'Ensemble MI'),
              ('ensemble/aleatoric/calibrated', 'Ensemble aleatoric (calibrated)'),
              ('baseline/column_amplitude', 'Column-amplitude check (no model)')]


def ood_fig(ood, out, lines):
    perts = list(ood['perturbations'])
    labels = [p.replace('_', ' ') for p in perts]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={'width_ratios': [3, 1.3], 'wspace': 0.3})
    x = np.arange(len(perts))
    w = 0.16
    for i, (key, label) in enumerate(OOD_SCORES):
        vals = [ood['perturbations'][p]['scores'][key]['detection_auroc'] for p in perts]
        ax.bar(x + (i - 2) * w, vals, w * 0.92, color=PALETTE[i], hatch=HATCH[i], edgecolor='white', lw=0.3,
               label=label)
    ax.axhline(0.5, color=INK2, lw=1, ls='--')
    ax.text(-0.55, 0.51, 'chance', color=INK2, fontsize=6.5, ha='left', va='bottom')
    ax.set_xticks(x, labels, fontsize=7, rotation=20, ha='right')
    ax.set_ylabel('Detection AUROC')
    ax.set_ylim(0, 1)
    style(ax)
    ax.legend(fontsize=6, frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(0, 1.25))
    clean = [ood['perturbations'][p]['segmentation']['deterministic']['kaggle_map_clean'] for p in perts]
    pert = [ood['perturbations'][p]['segmentation']['deterministic']['kaggle_map_perturbed'] for p in perts]
    ax2.barh(x, pert, color=PALETTE[0], height=0.6)
    ax2.axvline(clean[0], color=INK2, lw=1, ls='--')
    ax2.text(clean[0], len(perts) - 0.4, ' clean', color=INK2, fontsize=6.5, va='bottom')
    ax2.set_yticks(x, labels, fontsize=7)
    ax2.invert_yaxis()
    ax2.set_xlabel('mAP under perturbation')
    ax2.set_xlim(0, 1)
    style(ax2)
    fig.savefig(os.path.join(out, 'Fig_OOD_Detection.png'))
    plt.close(fig)
    lines += ['## OOD stress test (image-level detection AUROC; ROI means in bits)', '',
              '| Perturbation | mAP clean -> perturbed | ' + ' | '.join(l for _, l in OOD_SCORES) + ' |',
              '|---|---|' + '---|' * len(OOD_SCORES)]
    for p, c, q in zip(perts, clean, pert):
        cells = [f"{ood['perturbations'][p]['scores'][k]['detection_auroc']:.3f}" for k, _ in OOD_SCORES]
        lines.append(f'| {p} | {c:.3f} -> {q:.3f} | ' + ' | '.join(cells) + ' |')
    lines.append('')


def coherent_fig(coh, out, lines):
    rows = coh['rows']
    clean = next(r for r in rows if r['amplitude'] == 0)
    wls = sorted({r['wavelength_px'] for r in rows if r['wavelength_px']})
    panels = [('kaggle_map_det', 'mAP (single model)', lambda r: r['kaggle_map_det']),
              ('ece_ts', 'ECE after TS (%)', lambda r: r['det']['ece_ts_pct']),
              ('auroc', 'Detection AUROC (ensemble MI)', lambda r: r['detection_auroc']['ens_mi'])]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw={'wspace': 0.35})
    for ax, (_, ylabel, get) in zip(axes, panels):
        for i, wl in enumerate(wls):
            sel = [clean] + [r for r in rows if r['wavelength_px'] == wl]
            amps = [r['amplitude'] for r in sel]
            vals = [get(r) if get(r) is not None else 0.5 for r in sel]
            ax.plot(amps, vals, color=PALETTE[i], marker='osD'[i], ms=3.5, lw=1.8, label=f'wavelength {wl} px')
        ax.set_ylabel(ylabel)
        style(ax)
    axes[2].axhline(0.5, color=INK2, lw=1, ls='--')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.06))
    fig.supxlabel('Coherent-noise amplitude (fraction of grey range)', fontsize=8.5, y=-0.04)
    fig.savefig(os.path.join(out, 'Fig_Coherent_Noise.png'))
    plt.close(fig)
    lines += ['## Coherent-noise severity sweep', '',
              '| amplitude | wavelength px | mAP single | mAP ensemble | ECE raw % | ECE after TS % | NLL after TS '
              '| ensemble MI bits | AUROC ensemble MI | AUROC single entropy |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        a = r['detection_auroc']
        lines.append(f"| {r['amplitude']} | {r['wavelength_px'] or '-'} | {r['kaggle_map_det']:.3f} | "
                     f"{r['kaggle_map_ens']:.3f} | {r['det']['ece_raw_pct']:.2f} | {r['det']['ece_ts_pct']:.2f} | "
                     f"{r['det']['nll_ts']:.3f} | {r['mean_uncertainty_bits']['ens_mi']:.4f} | "
                     f"{'-' if a['ens_mi'] is None else format(a['ens_mi'], '.3f')} | "
                     f"{'-' if a['det_entropy'] is None else format(a['det_entropy'], '.3f')} |")
    lines.append('')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy')
    set_name = ap.parse_args().set
    out = os.path.join(ROOT, 'figures') if set_name == 'legacy' else \
        os.path.join(ROOT, 'figures', set_name)
    os.makedirs(out, exist_ok=True)
    lines = [f'# Uncertainty tables ({set_name}) generated from results/*.json', '']
    unc = load('uncertainty', set_name)
    if unc:
        sparsification_fig(unc, out, lines)
        t_ablation_fig(unc, out, lines)
    ood = load('ood', set_name)
    if ood:
        ood_fig(ood, out, lines)
    coh = load('coherent_noise', set_name)
    if coh:
        coherent_fig(coh, out, lines)
    path = os.path.join(RESULTS_DIR, result_file('uq_tables', set_name)[:-len('.json')] + '.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Wrote', path)


if __name__ == '__main__':
    main()
