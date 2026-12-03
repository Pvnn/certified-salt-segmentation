"""Qualitative figures from real tiles (GPU): Fig_Qualitative_TGS.png and Fig_Qualitative_Shift.png.

Fig_Qualitative_TGS   deployed ensemble (default v2_mtl_cnaug_long) on four TGS test tiles chosen by
                      per-image IoU rank (90th, 50th, 10th percentile among salt tiles) and one
                      salt-free tile: input, ground truth, ensemble probability, mask at the RCPS
                      threshold for alpha = 0.10 (ground-truth outline overlaid), ensemble entropy,
                      and occlusion map averaged over the ensemble members (16 x 16 window, stride 8,
                      blurred baseline, as in e18; each member explains the ensemble mask).
Both figures carry a colour bar under every colour-mapped column.
Fig_Qualitative_Shift one TGS test tile clean, the same tile with coherent noise (amplitude 0.1,
                      wavelength 5 px, as in e10), and one F3 test-volume tile: ensemble probability and
                      entropy of the analysis model (v2_mtl_long) and of the deployed model.
Tile choice is deterministic (fixed seed and rank rules); no tile is picked by eye.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.segmentation import find_boundaries

from common import (RESULTS_DIR, ROOT, cached_members, data_module, head_logit, head_outputs_probabilities,
                    load_model, result_file, seed_everything)
from e07_ood import MEAN, STD, entropy_bits
from e10_coherent_noise import add_coherent_noise
from e18_faithful_attribution import Scorer, blur, occlusion
from e28_f3_adapt import f3_items, stack
from src.datasets.salt_dataset import SaltDataset

INK, GT_COLOR = '#52514e', '#eb6834'
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'text.color': INK})


@torch.no_grad()
def ensemble_probs(models, x, batch=32):
    probs = head_outputs_probabilities(models[0])
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).cuda()
        out.append(np.stack([torch.sigmoid(head_logit(m(xb)[0], probs)).float().cpu().numpy() for m in models]))
    return np.concatenate(out, 1)                     # (members, n, H, W)


def gray(x):
    a = np.asarray(x)
    while a.ndim > 3:                                 # drop batch dimensions
        a = a[0]
    return a[0] * float(np.ravel(STD)[0]) + float(np.ravel(MEAN)[0])


def iou(p, y):
    a, b = p > 0.5, y > 0.5
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def panel(ax, img, cmap='gray', vmin=0, vmax=1, title=None, outline=None):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    if outline is not None:
        b = find_boundaries(outline > 0.5, mode='inner')
        ov = np.zeros((*b.shape, 4)); ov[b] = matplotlib.colors.to_rgba(GT_COLOR)
        ax.imshow(ov, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color('#8a8984')
    if title:
        ax.set_title(title, pad=3)
    return im


def colorbar(fig, ax, im, label, ticks):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.1 * pos.width, pos.y0 - 0.045, 0.8 * pos.width, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks)
    cb.ax.tick_params(labelsize=6, length=2, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label(label, fontsize=6, labelpad=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deployed', default='v2_mtl_cnaug_long')
    ap.add_argument('--analysis', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tgs-only', action='store_true',
                    help='only Fig_Qualitative_TGS (the shift figure compares the analysis model)')
    args = ap.parse_args()
    seed_everything(args.seed)
    out_dir = os.path.join(ROOT, 'figures', args.deployed)
    os.makedirs(out_dir, exist_ok=True)

    dep = [load_model(m) for m in cached_members(args.deployed)]
    ana = None if args.tgs_only else [load_model(m) for m in cached_members(args.analysis)]
    conf = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', args.deployed))))
    thr = conf['regimes']['ensemble']['rcps']['0.1']['probability_threshold']

    dm = data_module(batch_size=16)
    batches = list(dm.test_dataloader())
    x = torch.cat([b['input'] for b in batches]).numpy().astype(np.float32)
    y = torch.cat([b['mask'] for b in batches]).numpy().astype(np.float32)
    if y.ndim == 4:
        y = y[:, 0]

    # ---------------- Fig. A: deployed model on TGS test tiles ----------------
    pe = ensemble_probs(dep, x)
    pbar = pe.mean(0)
    salt = np.where(y.reshape(len(y), -1).mean(1) > 0.05)[0]
    ious = np.array([iou(pbar[i], y[i]) for i in salt])
    order = salt[np.argsort(ious)]
    picks = [order[int(q * (len(order) - 1))] for q in (0.9, 0.5, 0.1)]
    empty = np.where(y.reshape(len(y), -1).max(1) == 0)[0]
    picks.append(empty[np.argmax(entropy_bits(pbar[empty]).mean((1, 2)))])
    rows = ['high IoU', 'median IoU', 'low IoU', 'no salt']

    scorers = [Scorer(m) for m in dep]
    cols = ['Input', 'Ground truth', 'Probability', f'Mask (RCPS, $\\alpha$ = 0.10)', 'Entropy (bits)',
            'Occlusion (ensemble)']
    fig, axes = plt.subplots(len(picks), 6, figsize=(7.16, 1.22 * len(picks) + 0.55))
    ims = {}
    for r, i in enumerate(picks):
        xi = torch.from_numpy(x[i:i + 1]).cuda()
        pm = torch.from_numpy((pbar[i] >= 0.5).astype(np.float32)).cuda()
        occ = None
        if pm.sum() > 0:
            maps = []
            for sc in scorers:
                s0 = sc(xi, pm)[0]
                maps.append(np.clip(occlusion(sc, xi, blur(xi), pm, s0), 0, None))
            occ = np.mean(maps, 0); occ = occ / occ.max() if occ.max() > 0 else occ
        H = entropy_bits(pbar[i])
        panel(axes[r, 0], gray(x[i]), title=cols[0] if r == 0 else None)
        axes[r, 0].set_ylabel(rows[r], fontsize=7)
        panel(axes[r, 1], y[i], title=cols[1] if r == 0 else None)
        ims[2] = panel(axes[r, 2], pbar[i], cmap='viridis', title=cols[2] if r == 0 else None)
        panel(axes[r, 3], (pbar[i] >= thr).astype(float), outline=y[i], title=cols[3] if r == 0 else None)
        ims[4] = panel(axes[r, 4], H, cmap='magma', vmax=1, title=cols[4] if r == 0 else None)
        if occ is None:
            panel(axes[r, 5], np.zeros_like(H), cmap='inferno', title=cols[5] if r == 0 else None)
            axes[r, 5].text(64, 64, 'no salt\npredicted', ha='center', va='center', color='white', fontsize=6)
        else:
            ims[5] = panel(axes[r, 5], occ, cmap='inferno', title=cols[5] if r == 0 else None)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.955, bottom=0.085, wspace=0.04, hspace=0.06)
    colorbar(fig, axes[-1, 2], ims[2], 'P(salt)', [0, 0.5, 1])
    colorbar(fig, axes[-1, 4], ims[4], 'bits', [0, 0.5, 1])
    colorbar(fig, axes[-1, 5], ims[5], 'relative to tile maximum', [0, 0.5, 1])
    fig.savefig(os.path.join(out_dir, 'Fig_Qualitative_TGS.png'), dpi=300)
    plt.close(fig)
    if args.tgs_only:
        return
    print('TGS tiles', [int(i) for i in picks], 'IoU', [round(float(iou(pbar[i], y[i])), 3) for i in picks],
          'thr', round(thr, 3))

    # ---------------- Fig. B: clean vs coherent noise vs F3 ----------------
    pa = ensemble_probs(ana, x).mean(0)
    good = salt[np.argsort([-(iou(pa[i], y[i]) + iou(pbar[i], y[i])) for i in salt])]
    t = int(good[len(good) // 10])                    # a tile both models segment well when clean
    rng = np.random.default_rng(args.seed)
    xn = add_coherent_noise(x[t:t + 1], 0.1, 5, rng)

    items, vol, has_salt = f3_items()
    ev = np.flatnonzero((vol != 'train') & has_salt)
    xf, yf = stack(SaltDataset([items[i] for i in ev], 101, 101, dm.valid_transform))
    yf = yf.astype(np.float32)
    if yf.ndim == 4:
        yf = yf[:, 0]
    share = yf.reshape(len(yf), -1).mean(1)
    f = int(np.argmin(np.abs(share - 0.35)))

    cases = [('TGS, clean', x[t:t + 1], y[t]), ('TGS + coherent noise\n(A = 0.1, 5 px)', xn, y[t]),
             ('F3 test volume', xf[f:f + 1], yf[f])]
    cols = ['Input', 'Ground truth', 'Analysis model:\nprobability', 'Analysis model:\nentropy',
            'Deployed model:\nprobability', 'Deployed model:\nentropy']
    fig, axes = plt.subplots(3, 6, figsize=(7.16, 4.3))
    ims = {}
    for r, (name, xi, yi) in enumerate(cases):
        a = ensemble_probs(ana, xi).mean(0)[0]
        d = ensemble_probs(dep, xi).mean(0)[0]
        panel(axes[r, 0], gray(xi), title=cols[0] if r == 0 else None)
        axes[r, 0].set_ylabel(name, fontsize=7)
        panel(axes[r, 1], yi, title=cols[1] if r == 0 else None)
        ims[2] = panel(axes[r, 2], a, cmap='viridis', title=cols[2] if r == 0 else None)
        ims[3] = panel(axes[r, 3], entropy_bits(a), cmap='magma', vmax=1, title=cols[3] if r == 0 else None)
        ims[4] = panel(axes[r, 4], d, cmap='viridis', title=cols[4] if r == 0 else None)
        ims[5] = panel(axes[r, 5], entropy_bits(d), cmap='magma', vmax=1, title=cols[5] if r == 0 else None)
        print(name.replace('\n', ' '), 'IoU analysis', round(float(iou(a, yi)), 3), 'deployed',
              round(float(iou(d, yi)), 3), 'mean H analysis', round(float(entropy_bits(a).mean()), 4),
              'deployed', round(float(entropy_bits(d).mean()), 4))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.9, bottom=0.085, wspace=0.04, hspace=0.06)
    for c, lab in ((2, 'P(salt)'), (3, 'bits'), (4, 'P(salt)'), (5, 'bits')):
        colorbar(fig, axes[-1, c], ims[c], lab, [0, 0.5, 1])
    fig.savefig(os.path.join(out_dir, 'Fig_Qualitative_Shift.png'), dpi=300)
    plt.close(fig)
    print('shift tiles: TGS', t, 'F3 eval index', int(ev[f]))


if __name__ == '__main__':
    main()
