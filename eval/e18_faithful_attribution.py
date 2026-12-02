"""Perturbation-based attribution with a coherent baseline, plus sanity checks (framework item F6).

e11 found Grad-CAM and HiResCAM unfaithful under deletion. Two causes are separated here:
the attribution method, and the deletion baseline (scattered single-pixel replacement by
the median acts like impulse noise, to which the model is fragile).
Methods, single model (first member), same target as e11: mean salt probability over the
clean prediction's salt pixels.
  occlusion   a 16 x 16 window, stride 8 (225 positions), replaced by the baseline image;
              relevance of a pixel = mean drop of the target over the windows covering it
  rise        RISE (Petsiuk et al., BMVC 2018): N random masks (8 x 8 cell grid, keep
              probability 0.5, bilinear upsampling with a random sub-cell shift); pixels
              outside the mask take the baseline image; relevance = mean of the masks weighted by the
              target minus its mean over the N masks
  gradcam, hirescam   at the last decoder stage, as in e11 (reference)
Baseline image: the input blurred with a Gaussian of sigma 5 px (removes the local
reflectors but keeps the amplitude level), so occlusion, RISE and deletion all replace
content by a spatially coherent version of the same image instead of a constant.
Metrics on the e11 image set (salt and background in the ground truth, salt predicted):
boundary-band and salt enrichment (mass share / area share; mean and median), deletion
AUC with most-relevant-first (MoRF) and least-relevant-first (LeRF) order up to 50% of the
pixels, faithfulness gap = LeRF - MoRF, all with the blurred baseline; the median baseline
of e11 is also reported for the gradient methods for comparison.
Sanity check (Adebayo et al., NeurIPS 2018), on the first N_SANITY images: the maps are
recomputed after re-initialising (a) the decoder and heads and (b) the whole network
including the encoder; Spearman rank correlation of each map with the trained model's map
(a method that explains the model must change: low correlation).
Runs on the GPU if one is free, otherwise CPU.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from tqdm import tqdm

from common import (boundary_band, cached_members, checkpoint_path, data_module, head_logit,
                    head_outputs_probabilities, load_hparams, provenance, result_file, seed_everything, write_json)
from src.mt_module import MultiTaskModule

STEPS = np.linspace(0, 0.5, 11)
OCC_WIN, OCC_STRIDE = 16, 8
RISE_N, RISE_CELLS, RISE_P = 500, 8, 0.5
BLUR_SIGMA = 5.0
N_SANITY = 40
FWD_BATCH = 64


def load(name, device):
    kw = load_hparams() if name in ('baseline', 'seed42', 'seed100') else {}
    return MultiTaskModule.load_from_checkpoint(checkpoint_path(name), map_location=device, **kw).eval()


def blur(x, sigma=BLUR_SIGMA):
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, 1, -1)
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), g.expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


class Scorer:
    """Target score = mean salt probability over a fixed predicted-salt mask, batched."""

    def __init__(self, model):
        self.model = model
        self.probs = head_outputs_probabilities(model)

    @torch.no_grad()
    def __call__(self, xs, pred_mask):
        out = []
        for s in range(0, len(xs), FWD_BATCH):
            p = torch.sigmoid(head_logit(self.model(xs[s:s + FWD_BATCH])[0], self.probs))
            out.append((p * pred_mask).sum((1, 2)) / pred_mask.sum().clamp_min(1))
        return torch.cat(out)


def occlusion(scorer, x, base, pred_mask, s0):
    _, _, h, w = x.shape
    pos = [(i, j) for i in range(0, h - OCC_WIN + 1, OCC_STRIDE) for j in range(0, w - OCC_WIN + 1, OCC_STRIDE)]
    masks = torch.zeros(len(pos), 1, h, w, device=x.device)
    for k, (i, j) in enumerate(pos):
        masks[k, :, i:i + OCC_WIN, j:j + OCC_WIN] = 1
    xs = x * (1 - masks) + base * masks
    drop = s0 - scorer(xs, pred_mask)
    rel = (drop[:, None, None] * masks[:, 0]).sum(0) / masks[:, 0].sum(0).clamp_min(1)
    return rel.cpu().numpy()


def rise(scorer, x, base, pred_mask, gen):
    _, _, h, w = x.shape
    cell = int(np.ceil(h / RISE_CELLS))
    grid = (torch.rand(RISE_N, 1, RISE_CELLS, RISE_CELLS, generator=gen) < RISE_P).float()
    up = F.interpolate(grid, size=((RISE_CELLS + 1) * cell,) * 2, mode='bilinear', align_corners=False)
    sx, sy = torch.randint(0, cell, (2, RISE_N), generator=gen)
    masks = torch.stack([up[k, :, sx[k]:sx[k] + h, sy[k]:sy[k] + w] for k in range(RISE_N)]).to(x.device)
    sc = scorer(x * masks + base * (1 - masks), pred_mask)
    # centre the scores: with uncentred weights the map is dominated by the mean score times
    # the (nearly uniform) mask density, and its contrast vanishes
    return (((sc - sc.mean())[:, None, None] * masks[:, 0]).sum(0) / (RISE_N * RISE_P)).cpu().numpy()


def gradient_maps(model, x):
    """Grad-CAM and HiResCAM at the last decoder stage, logit target as in e11."""
    store = {}

    def keep_logit(module, inp, out):
        store['logit'] = out

    def keep_feature(module, inp, out):   # must return None, or the hook replaces the decoder output
        out[5].retain_grad()
        store['a'] = out[5]

    h1 = model.model.segmentation_head[0].register_forward_hook(keep_logit)
    h2 = model.model.decoder.register_forward_hook(keep_feature)
    model.zero_grad()
    with torch.enable_grad():
        model(x)
        z = (store['logit'][:, 1] - store['logit'][:, 0]).float()
        (z * (z > 0).float()).sum().backward()
    a, g = store['a'], store['a'].grad
    h1.remove()
    h2.remove()
    up = lambda m: F.interpolate(m, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0].detach().cpu().numpy()
    return {'gradcam': up(F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))),
            'hirescam': up(F.relu((g * a).sum(1, keepdim=True)))}


def deletion(scorer, x, base, cam, pred_mask, base_score, order):
    h, w = cam.shape
    idx = np.argsort(-cam.ravel() if order == 'morf' else cam.ravel(), kind='stable')
    keeps = []
    for frac in STEPS:
        keep = torch.ones(h * w, device=x.device)
        keep[torch.from_numpy(idx[:int(frac * h * w)]).to(x.device)] = 0
        keeps.append(keep.view(1, 1, h, w))
    keeps = torch.cat(keeps)
    curve = (scorer(x * keeps + base * (1 - keeps), pred_mask) / max(base_score, 1e-6)).cpu().numpy()
    return float(np.trapezoid(curve, STEPS) / STEPS[-1])


def reinit(model, part):
    m = copy.deepcopy(model)
    mods = [m.model.decoder, m.model.segmentation_head] if part == 'decoder_heads' else [m.model]
    for root in mods:
        for mod in root.modules():
            if hasattr(mod, 'reset_parameters'):
                mod.reset_parameters()
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--max-images', type=int, default=0, help='0 = all eligible test images (smoke: no output file)')
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    args = ap.parse_args()
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    gen = torch.Generator().manual_seed(args.seed)

    name = cached_members(args.set)[0]
    model = load(name, device)
    scorer = Scorer(model)
    dm = data_module(batch_size=16)
    xs = torch.cat([b['input'] for b in dm.test_dataloader()])
    ys = torch.cat([b['mask'] for b in dm.test_dataloader()]).numpy()

    methods = ('occlusion', 'rise', 'gradcam', 'hirescam')
    acc = {m: {k: [] for k in ('band_ratio', 'salt_ratio', 'auc_morf', 'auc_lerf', 'gap', 'auc_morf_median',
                               'auc_lerf_median', 'gap_median')} for m in methods}
    sanity = {part: {m: [] for m in methods} for part in ('decoder_heads', 'all')}
    randomised = {part: reinit(model, part) for part in sanity}
    used = 0
    for i in tqdm(range(len(xs)), desc='attribution'):
        y = ys[i]
        if y.all() or not y.any():
            continue
        x = xs[i:i + 1].to(device)
        with torch.no_grad():
            pred_mask = (head_logit(model(x)[0], scorer.probs) > 0).float()[0]
        if pred_mask.sum() == 0:
            continue
        if args.max_images and used >= args.max_images:
            break
        used += 1
        base = blur(x)
        med = x.flatten(2).median(2).values[:, :, None, None].expand_as(x)
        s0 = float(scorer(x, pred_mask)[0])
        maps = {'occlusion': occlusion(scorer, x, base, pred_mask, s0), 'rise': rise(scorer, x, base, pred_mask, gen),
                **gradient_maps(model, x)}
        band, salt = boundary_band(y), y.astype(bool)
        for m, cam in maps.items():
            cam_pos = np.maximum(cam, 0)
            mass = cam_pos.sum() + 1e-12
            acc[m]['band_ratio'].append(float((cam_pos * band).sum() / mass / band.mean()))
            acc[m]['salt_ratio'].append(float((cam_pos * salt).sum() / mass / salt.mean()))
            for suffix, b in (('', base), ('_median', med)):
                morf = deletion(scorer, x, b, cam, pred_mask, s0, 'morf')
                lerf = deletion(scorer, x, b, cam, pred_mask, s0, 'lerf')
                acc[m][f'auc_morf{suffix}'].append(morf)
                acc[m][f'auc_lerf{suffix}'].append(lerf)
                acc[m][f'gap{suffix}'].append(lerf - morf)
        if used <= N_SANITY:
            for part, rm in randomised.items():
                rs = Scorer(rm)
                rmaps = {'occlusion': occlusion(rs, x, base, pred_mask, float(rs(x, pred_mask)[0])),
                         'rise': rise(rs, x, base, pred_mask, gen),
                         **gradient_maps(rm, x)}
                for m in methods:
                    rho = spearmanr(maps[m].ravel(), rmaps[m].ravel())[0]
                    sanity[part][m].append(float(rho) if np.isfinite(rho) else 0.0)

    summ = lambda v: {'mean': float(np.mean(v)), 'median': float(np.median(v)), 'n': len(v)}
    out = {'set': args.set, 'model': name, 'n_images': used, 'device': device,
           'methods': {m: {k: summ(v) for k, v in d.items()} for m, d in acc.items()},
           'sanity_spearman_vs_trained': {p: {m: summ(v) for m, v in d.items()} for p, d in sanity.items()}}
    for m, d in out['methods'].items():
        print(f"{m:10s} band x{d['band_ratio']['mean']:.2f} (med {d['band_ratio']['median']:.2f})  "
              f"salt x{d['salt_ratio']['mean']:.2f}  gap blur {d['gap']['mean']:+.3f} (med {d['gap']['median']:+.3f})  "
              f"gap median-fill {d['gap_median']['mean']:+.3f}  | sanity rho dec {out['sanity_spearman_vs_trained']['decoder_heads'][m]['mean']:.2f}"
              f" all {out['sanity_spearman_vs_trained']['all'][m]['mean']:.2f}")
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'occlusion': [OCC_WIN, OCC_STRIDE], 'rise': [RISE_N, RISE_CELLS, RISE_P],
                                                        'blur_sigma': BLUR_SIGMA, 'n_sanity': N_SANITY})
    if not args.max_images:
        write_json(out, result_file('faithful_attribution', args.set))


if __name__ == '__main__':
    main()
