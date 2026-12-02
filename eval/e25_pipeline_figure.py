"""Deployment pipeline diagram (F8): Fig_Pipeline.png (CPU; no model or results needed).

Framework, as decided by the F-item results (2026-10-31): certify -> monitor -> adapt -> re-certify.
Per tile (main row):
  1 deep ensemble (mean probability of the seeds)
  2 conformal threshold for the missed-salt level alpha (RCPS; e14 thresholds the raw ensemble
    probability, so calibration is not a step before it)
  3 referral of the most uncertain tiles (ensemble mutual information, lowest AURC in V-H) at a
    coverage set on validation
  4 output: mask, probability map (default: the raw ensemble mean, no post-hoc calibrator; author
    decision 2026-10-31: for the deployed model no validation-fitted calibrator improved on it, V-A-b),
    attribution map (occlusion: the only method passing both
    faithfulness checks, F6)
Per survey (bottom row): the survey monitor (F9: two-sided KS tests of a batch of tiles against the
validation tiles) replaces the per-tile shift gate, which F4 showed cannot protect the guarantee; an
alarm triggers few-label adaptation and re-certification (F10) of the ensemble and the threshold.
"""
import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import ROOT

GRID, MUTED, INK, MAIN = '#e4e3df', '#8a8984', '#52514e', '#2a78d6'
FACE = '#f6f5f2'
plt.rcParams.update({'font.size': 7, 'text.color': INK})

W, H = 7.16, 2.55           # figure size, inches; the axes use inch coordinates
BW, BH, GAP = 1.12, 0.84, 0.34
Y = 1.0                      # bottom of the main row
YB, HB = 0.08, 0.5           # bottom row (survey level, interpreter)


def box(ax, x, y, w, h, title, lines, note=None, edge=MUTED, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=FACE, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h - 0.13, title, ha='center', va='center', fontsize=7.5, weight='bold', color=INK)
    ax.text(x + w / 2, y + h - 0.27, '\n'.join(lines), ha='center', va='top', fontsize=6.5, color=INK,
            linespacing=1.25)
    if note:
        ax.text(x + w / 2, y + 0.09, note, ha='center', va='center', fontsize=6, style='italic', color=MUTED)


def side_box(ax, x, y, w, h, text, dashed=True, fc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec=MUTED,
                                lw=0.8, linestyle=(0, (3, 2)) if dashed else '-'))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=6.5, color=INK, linespacing=1.2)


def arrow(ax, p, q, label=None, label_xy=None, dashed=False, color=INK, ha='center'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.8, color=color,
                                 linestyle=(0, (3, 2)) if dashed else '-', shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, ha=ha, va='center', fontsize=6, color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conformal', default='RCPS', choices=['RCPS', 'CRC'])
    ap.add_argument('--referral', default='ensemble MI', help='referral score (F2: lowest AURC in V-H)')
    ap.add_argument('--attribution', default='occlusion', help='attribution method that passes the checks (F6)')
    ap.add_argument('--calibration', default='none',
                    help="output calibrator fitted on val. ('none' = raw ensemble mean)")
    ap.add_argument('--with-aug', action='store_true', help='deployed model trained with coherent-noise augmentation')
    ap.add_argument('--set', default='v2_mtl_long', help='figure folder')
    args = ap.parse_args()

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    xs = [0.03 + i * (BW + GAP) for i in range(5)]
    steps = [
        ('Input', ['101 × 101 px tiles', 'of one survey'], None),
        ('1  Ensemble', ['3 seeds,', 'mean salt', 'probability'], None),
        ('2  Threshold', [f'{args.conformal}:', 'missed salt ≤ α', 'w.p. 1 − δ'], f'{args.conformal} on val.'),
        ('3  Referral', ['most uncertain', 'tiles by', args.referral], 'coverage on val.'),
        ('4  Output', ['mask, ensemble', 'probability,', f'{args.attribution} map'],
         None if args.calibration == 'none' else f'{args.calibration} on val.'),
    ]
    for i, (x, (title, lines, note)) in enumerate(zip(xs, steps)):
        box(ax, x, Y, BW, BH, title, lines, note, edge=MAIN if i == 1 else MUTED, lw=1.1 if i == 1 else 0.8)
    ym = Y + BH / 2
    for i in range(4):
        arrow(ax, (xs[i] + BW, ym), (xs[i + 1], ym))

    # training (before deployment) feeds the ensemble
    train = ['Training: CE + Lovász mask loss, edge and distance heads']
    if args.with_aug:
        train.append('+ coherent-noise augmentation')
    xt = xs[1] + BW / 2
    ax.text(xt, H - 0.2, '\n'.join(train), ha='center', va='center', fontsize=6.5, color=INK, linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=GRID, lw=0.8))
    arrow(ax, (xt, H - 0.2 - (0.2 if args.with_aug else 0.12)), (xt, Y + BH))

    # survey level: monitor under the input; an alarm triggers adaptation, which renews ensemble + threshold
    side_box(ax, xs[0], YB, BW, HB, 'Survey monitor\nKS tests, batch of\ntiles vs val.', dashed=False, fc=FACE)
    arrow(ax, (xs[0] + BW / 2, Y), (xs[0] + BW / 2, YB + HB))
    xa, wa = xs[1], xs[2] + BW - xs[1]
    side_box(ax, xa, YB, wa, HB, 'Adapt and re-certify:\nfine-tune on K labelled tiles, recalibrate threshold')
    arrow(ax, (xs[0] + BW, YB + HB / 2), (xa, YB + HB / 2), 'alarm', ((xs[0] + BW + xa) / 2, YB + HB / 2 + 0.1),
          dashed=True)
    for x in (xs[1], xs[2]):
        arrow(ax, (x + BW / 2, YB + HB), (x + BW / 2, Y), dashed=True)

    # referred tiles go to the interpreter
    side_box(ax, xs[3] + 0.06, YB, BW - 0.12, HB, 'Interpreter:\nuncertain tile')
    arrow(ax, (xs[3] + BW / 2, Y), (xs[3] + BW / 2, YB + HB), 'referred', (xs[3] + BW / 2 + 0.06, (Y + YB + HB) / 2),
          dashed=True, ha='left')

    ax.text(xs[4] + BW / 2, YB + HB / 2, 'Guarantee claimed while\nthe monitor is silent; after\nre-certification only for tiles\nlike the calibration tiles',
            ha='center', va='center', fontsize=6, style='italic', color=MUTED, linespacing=1.3)

    out_dir = os.path.join(ROOT, 'figures', args.set)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'Fig_Pipeline.png')
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace('.png', '.pdf'))
    print('Wrote', path)


if __name__ == '__main__':
    main()
