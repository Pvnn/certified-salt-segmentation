"""Network architecture diagram (CPU; no model or results needed): Fig_Architecture.{png,pdf}.

Drawn from the code, not from the paper text:
  encoder   MiT-B0 (smp `mit_b0`, ImageNet weights), four stages with 32, 64, 160, 256 channels
            at 1/4, 1/8, 1/16, 1/32 of the 128 x 128 input            (src/nets/saltformer.py:166)
  decoder   five U-Net blocks (x2 upsampling, skip concatenation, two 3x3 conv, scSE attention),
            channels 256, 128, 64, 32, 16                            (UnetDecoder, decoder_channels)
  heads     Dropout2d(p = 0.5) on the final decoder feature, then the mask head (2-class logits),
            edge head (2-class logits) and distance head (tanh)       (head_dropout, lines 221-239)
  training  five deep-supervision side logits (one per decoder block, upsampled to 128 x 128) and
            an image-level salt classifier on the pooled stage-4 feature (lines 180-218, 255-274)
Style follows eval/e25_pipeline_figure.py.
"""
import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import ROOT

GRID, MUTED, INK, MAIN = '#e4e3df', '#8a8984', '#52514e', '#2a78d6'
FACE, ENC, DEC = '#f6f5f2', '#e7eef8', '#f3efe6'
plt.rcParams.update({'font.size': 6.5, 'text.color': INK})

W, H = 7.16, 3.2
BW, BH = 0.58, 0.40


def box(ax, x, y, w, h, lines, fc=FACE, ec=MUTED, lw=0.8, dashed=False, fs_title=6.3, fs=5.7,
        bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc=fc, ec=ec,
                                lw=lw, linestyle=(0, (3, 2)) if dashed else '-'))
    step = 0.105
    cy = y + h / 2 + (len(lines) - 1) * step / 2
    for i, s in enumerate(lines):
        first = i == 0 and bold_first
        ax.text(x + w / 2, cy - i * step, s, ha='center', va='center', fontsize=fs_title if first else fs,
                weight='bold' if first else 'normal', color=INK)


def arrow(ax, p, q, dashed=False, color=INK, rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=6, lw=lw, color=color,
                                 linestyle=(0, (3, 2)) if dashed else '-', shrinkA=0, shrinkB=0,
                                 connectionstyle=f'arc3,rad={rad}'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long', help='figure folder')
    args = ap.parse_args()

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    ex = [0.85, 1.46, 2.07, 2.68]
    ey = [2.40, 1.95, 1.50, 1.05]
    dx = [3.36, 3.97, 4.58, 5.19, 5.80]
    dy = [1.50, 1.95, 2.40, 2.40, 2.40]
    hx, hw = 6.56, 0.58
    hy = [2.34, 1.79, 1.24]

    # group labels
    ax.text((ex[0] + ex[3] + BW) / 2, 3.07, 'Encoder: MiT-B0 (ImageNet-pretrained)', ha='center',
            fontsize=6.8, weight='bold')
    ax.text((dx[0] + dx[4] + BW) / 2, 3.07, 'Decoder: U-Net blocks with scSE', ha='center', fontsize=6.8,
            weight='bold')
    ax.text(hx + hw / 2, 3.07, 'Heads', ha='center', fontsize=6.8, weight='bold')

    # input
    box(ax, 0.03, 1.72, 0.66, 0.62, ['Input', 'seismic tile', '101 × 101', '→ 128 × 128'])
    arrow(ax, (0.69, 2.03), (ex[0], ey[0] + BH / 2))

    # encoder stages
    enc = [('Stage 1', '32 ch, 1/4'), ('Stage 2', '64 ch, 1/8'), ('Stage 3', '160 ch, 1/16'),
           ('Stage 4', '256 ch, 1/32')]
    for x, y, lines in zip(ex, ey, enc):
        box(ax, x, y, BW, BH, list(lines), fc=ENC, ec=MAIN, lw=0.9)
    for i in range(3):
        arrow(ax, (ex[i] + BW / 2, ey[i]), (ex[i + 1] + BW / 2, ey[i + 1] + BH))

    # decoder blocks
    dec = [('Block 1', '256 ch, 1/16'), ('Block 2', '128 ch, 1/8'), ('Block 3', '64 ch, 1/4'),
           ('Block 4', '32 ch, 1/2'), ('Block 5', '16 ch, 1/1')]
    for x, y, lines in zip(dx, dy, dec):
        box(ax, x, y, BW, BH, list(lines), fc=DEC)
    arrow(ax, (ex[3] + BW, ey[3] + BH / 2), (dx[0] + 0.12, dy[0]))
    for i in range(4):
        if dy[i + 1] > dy[i]:
            arrow(ax, (dx[i] + BW / 2, dy[i] + BH), (dx[i + 1] + BW / 2, dy[i + 1]))
        else:
            arrow(ax, (dx[i] + BW, dy[i] + BH / 2), (dx[i + 1], dy[i + 1] + BH / 2))
    for si, di in ((2, 0), (1, 1), (0, 2)):
        y = ey[si] + BH * 0.75
        arrow(ax, (ex[si] + BW, y), (dx[di], y), dashed=True, color=MUTED)
    ax.text(3.0, ey[0] + BH * 0.75 + 0.07, 'skip connections', fontsize=5.6, color=MUTED, ha='center')

    # dropout + heads
    src = (dx[4] + BW, dy[4] + BH / 2)
    jx = 6.47
    ax.plot([src[0], jx], [src[1], src[1]], color=INK, lw=0.8)
    ax.plot([jx, jx], [hy[2] + 0.22, src[1]], color=INK, lw=0.8)
    ax.add_patch(FancyBboxPatch((src[0] + 0.03, src[1] - 0.035), 0.07, 0.07, boxstyle='round,pad=0',
                                fc=MAIN, ec=MAIN))
    ax.text(src[0] + 0.065, src[1] + 0.27, 'Dropout2d\np = 0.5', fontsize=5.5, color=MAIN,
            ha='center', va='center', linespacing=1.1)
    for y in hy:
        arrow(ax, (jx, y + 0.22), (hx, y + 0.22))
    heads = [('Mask', '2-class logits', 'p = σ(z)'), ('Edge', '2-class logits', 'inner boundary'),
             ('Distance', 'tanh', 'SDM ∈ [−1, 1]')]
    for y, lines in zip(hy, heads):
        box(ax, hx, y, hw, 0.44, list(lines), fs=5.4)
    for y, note in zip(hy, ('BCE + Lovász', 'focal loss', 'Huber loss')):
        ax.text(hx + hw / 2, y - 0.07, note, fontsize=5.4, color=MUTED, ha='center', style='italic')

    # deep supervision (training only)
    box(ax, 3.36, 0.12, 3.78, 0.50,
        ['Deep supervision (training only)',
         'one side logit per decoder block, upsampled to 128 × 128 (Lovász loss);',
         'image-level salt classifier on the pooled stage-4 feature (BCE)'],
        fc='white', dashed=True)
    for x, y in zip(dx, dy):
        arrow(ax, (x + 0.1, y), (x + 0.1, 0.62), dashed=True, color=MUTED)
    arrow(ax, (ex[3] + BW / 2, ey[3]), (3.36, 0.37), dashed=True, color=MUTED, rad=0.25)

    # legend notes
    ax.text(0.05, 0.60, 'Decoder block: ×2 upsampling, skip concatenation,\ntwo 3 × 3 convolutions, scSE attention.',
            fontsize=5.6, color=MUTED, ha='left', va='center', style='italic')
    ax.text(0.05, 0.27, 'Training losses are combined with learned\nhomoscedastic weights.',
            fontsize=5.6, color=MUTED, ha='left', va='center', style='italic')

    out_dir = os.path.join(ROOT, 'figures', args.set)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out_dir, f'Fig_Architecture.{ext}'), dpi=300)
    plt.close(fig)
    print('Wrote', os.path.join(out_dir, 'Fig_Architecture.png'))


if __name__ == '__main__':
    main()
