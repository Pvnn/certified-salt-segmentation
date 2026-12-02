"""Quantitative attribution evaluation (Grad-CAM vs HiResCAM) on the test split.

Runs on CPU by default so it can share the machine with a GPU training run.

Explained layers:
  dec_s1      final decoder feature (16 channels, 128x128, stride 1): the input of the
              mask, edge and distance heads
  dec_s4      decoder block 3 output (64 channels, 32x32, stride 4)
  vit_s16     MiT encoder stage 3 output (160 channels, 8x8, stride 16)
  vit_s32     MiT encoder stage 4 output (256 channels, 4x4, stride 32)
The legacy scripts explained segmentation_head[0], the final 3x3 convolution whose output
IS the 2-channel logit map. With a target built from z = l1 - l0, both Grad-CAM and
HiResCAM at that layer reduce to ReLU(z) on the predicted pixels (the prediction itself),
so it is not explained here. Before this fix (2026-10-30) the legacy logit was rebuilt as
log(clamp(p1)) - log(clamp(p0)) from the softmax output, and the clamp zeroed gradients
at saturated pixels, which made the two methods differ at that layer artificially.
Target score: sum of the salt logit z = l1 - l0 over the model's predicted-salt pixels
(images with no predicted salt are skipped; their count is reported). z is taken from the
pre-activation output of segmentation_head[0] for every model (legacy heads end in
Softmax), so no clamp enters the gradient. The legacy target (sum of softmax salt
probability over all pixels) is also reported for dec_s1.
Maps: Grad-CAM = ReLU(sum_k mean(dS/dA_k) A_k); HiResCAM = ReLU(sum_k dS/dA_k * A_k);
bilinearly upsampled to 128x128.
Metrics, on test images whose ground truth contains salt and background:
  band_mass / band_area       attribution mass inside the 5-px ground-truth boundary band,
                              divided by the band's share of the image (1.0 = uniform)
  salt_mass / salt_area       the same for the ground-truth salt region
  deletion AUC (MoRF / LeRF)  pixels are replaced by the image median in 10 steps of 5% (up to
                              50%), most-relevant first (MoRF) or least-relevant first (LeRF);
                              AUC of the mean salt probability over the clean prediction's
                              salt pixels, normalised by its clean value (bounded, so a few
                              images with a near-zero logit sum cannot dominate the mean).
                              Faithfulness gap = AUC_LeRF - AUC_MoRF (higher = more faithful);
                              both orders delete with the same spatial statistics. Random-order
                              deletion is reported for reference only: scattered single-pixel
                              replacement acts like impulse noise, to which this model is fragile.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import (boundary_band, cached_members, checkpoint_path, data_module, head_logit,
                    head_outputs_probabilities, load_hparams, provenance, result_file, seed_everything, write_json)
from src.mt_module import MultiTaskModule

ENC_LAYERS = {'vit_s16': 4, 'vit_s32': 5}   # index into encoder features
DEC_LAYERS = {'dec_s4': 3, 'dec_s1': 5}     # index into decoder outputs (6: centre + 5 blocks)
LAYERS = [*DEC_LAYERS, *ENC_LAYERS]
STEPS = np.linspace(0, 0.5, 11)


def load_cpu(name):
    if name in ('baseline', 'seed42', 'seed100'):
        m = MultiTaskModule.load_from_checkpoint(checkpoint_path(name), map_location='cpu', **load_hparams())
    else:
        m = MultiTaskModule.load_from_checkpoint(checkpoint_path(name), map_location='cpu')
    return m.eval()


class Explainer:
    def __init__(self, model):
        self.model = model
        self.probs = head_outputs_probabilities(model)
        self.acts = {}
        model.model.segmentation_head[0].register_forward_hook(self._logit_hook)
        model.model.encoder.register_forward_hook(self._hook(ENC_LAYERS))
        model.model.decoder.register_forward_hook(self._hook(DEC_LAYERS))

    def _logit_hook(self, module, inp, out):
        self.logits = out   # pre-activation 2-channel output of the mask head

    def _hook(self, layers):
        def hook(module, inp, out):
            for name, idx in layers.items():
                if out[idx].requires_grad:
                    out[idx].retain_grad()
                    self.acts[name] = out[idx]
        return hook

    def __call__(self, x, target='pred_logit'):
        self.model.zero_grad()
        masks = self.model(x)[0]
        z = (self.logits[:, 1] - self.logits[:, 0]).float()
        pred = (z > 0).float()
        if target == 'pred_logit':
            score = (z * pred).sum((1, 2))
        else:  # legacy: sum of salt probability over all pixels
            p = masks[:, 1] if self.probs else torch.softmax(masks, 1)[:, 1]
            score = p.sum((1, 2))
        score.sum().backward()
        maps = {}
        for name, a in self.acts.items():
            g = a.grad
            grad_cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            hires = F.relu((g * a).sum(1, keepdim=True))
            for method, m in (('gradcam', grad_cam), ('hirescam', hires)):
                maps[(name, method)] = F.interpolate(m, size=x.shape[-2:], mode='bilinear',
                                                     align_corners=False)[:, 0].detach().numpy()
        return maps, score.detach().numpy(), pred.sum((1, 2)).detach().numpy()


@torch.no_grad()
def target_score(model, probs, x, pred_mask):
    """Mean salt probability over the clean prediction's salt pixels."""
    p = torch.sigmoid(head_logit(model(x)[0], probs))
    return ((p * pred_mask).sum((1, 2)) / pred_mask.sum((1, 2)).clamp_min(1)).numpy()


def deletion_curve(model, probs, x, cam, pred_mask, base_score, rng, order_kind='morf'):
    n, _, h, w = x.shape
    med = x.flatten(2).median(2).values[:, :, None, None]
    pick = {'morf': lambda c: np.argsort(-c.ravel(), kind='stable'),
            'lerf': lambda c: np.argsort(c.ravel(), kind='stable'),
            'random': lambda c: rng.permutation(h * w)}[order_kind]
    order = np.stack([pick(c) for c in cam])
    curve = []
    for frac in STEPS:
        k = int(frac * h * w)
        keep = torch.ones(n, h * w)
        if k:
            keep.scatter_(1, torch.from_numpy(order[:, :k]), 0.0)
        keep = keep.view(n, 1, h, w)
        xd = x * keep + med * (1 - keep)
        curve.append(target_score(model, probs, xd, pred_mask) / np.maximum(base_score, 1e-6))
    curve = np.stack(curve, 1)
    return curve, np.trapezoid(curve, STEPS, axis=1) / STEPS[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-batches', type=int, default=0, help='0 = whole test split')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    name = cached_members(args.set)[0]
    model = load_cpu(name)
    probs = head_outputs_probabilities(model)
    explainer = Explainer(model)
    dm = data_module(batch_size=args.batch)

    keys = [(l, m) for l in LAYERS for m in ('gradcam', 'hirescam')]
    acc = {k: {'band_ratio': [], 'salt_ratio': [], 'auc_morf': [], 'auc_lerf': [], 'faithfulness_gap': []}
           for k in keys}
    acc_legacy = {m: {'band_ratio': [], 'salt_ratio': []} for m in ('gradcam', 'hirescam')}
    random_auc, n_skipped_no_pred, n_skipped_gt = [], 0, 0
    for bi, batch in enumerate(tqdm(dm.test_dataloader(), desc='attribution')):
        if args.max_batches and bi >= args.max_batches:
            break
        x, y = batch['input'], batch['mask'].numpy()
        maps, base, npred = explainer(x)
        legacy_maps, _, _ = explainer(x, target='legacy')
        valid = []
        for i in range(len(x)):
            frac = y[i].mean()
            if npred[i] == 0:
                n_skipped_no_pred += 1
            elif frac == 0 or frac == 1:
                n_skipped_gt += 1
            else:
                valid.append(i)
        if not valid:
            continue
        band = np.stack([boundary_band(y[i]) for i in valid])
        salt = y[valid].astype(bool)

        def ratios(cam):
            mass = cam.sum((1, 2)) + 1e-12
            return ((cam * band).sum((1, 2)) / mass) / band.mean((1, 2)), \
                   ((cam * salt).sum((1, 2)) / mass) / salt.mean((1, 2))

        xv = x[valid]
        with torch.no_grad():
            pred_mask = (head_logit(model(xv)[0], probs) > 0).float()
        base_v = target_score(model, probs, xv, pred_mask)
        for k in keys:
            cam = maps[k][valid]
            b, s = ratios(cam)
            acc[k]['band_ratio'] += b.tolist()
            acc[k]['salt_ratio'] += s.tolist()
            _, morf = deletion_curve(model, probs, xv, cam, pred_mask, base_v, rng, 'morf')
            _, lerf = deletion_curve(model, probs, xv, cam, pred_mask, base_v, rng, 'lerf')
            acc[k]['auc_morf'] += morf.tolist()
            acc[k]['auc_lerf'] += lerf.tolist()
            acc[k]['faithfulness_gap'] += (lerf - morf).tolist()
        for m in ('gradcam', 'hirescam'):
            b, s = ratios(legacy_maps[('dec_s1', m)][valid])
            acc_legacy[m]['band_ratio'] += b.tolist()
            acc_legacy[m]['salt_ratio'] += s.tolist()
        _, auc = deletion_curve(model, probs, xv, maps[keys[0]][valid], pred_mask, base_v, rng, 'random')
        random_auc += auc.tolist()

    def summ(v):
        v = np.array(v)
        return {'mean': float(v.mean()), 'median': float(np.median(v)), 'n': int(len(v))}

    out = {'model': name, 'set': args.set,
           'skipped': {'no_predicted_salt': n_skipped_no_pred, 'gt_empty_or_full': n_skipped_gt},
           'random_deletion_auc': summ(random_auc),
           'pred_logit_target': {f'{l}/{m}': {k: summ(v) for k, v in acc[(l, m)].items()} for l, m in keys},
           'legacy_target_dec_s1': {m: {k: summ(v) for k, v in d.items()} for m, d in acc_legacy.items()}}
    print(f"random deletion AUC {out['random_deletion_auc']['mean']:.3f}")
    for k, v in out['pred_logit_target'].items():
        print(f"{k:18s} band x{v['band_ratio']['mean']:.2f}  salt x{v['salt_ratio']['mean']:.2f}  "
              f"MoRF {v['auc_morf']['mean']:.3f} LeRF {v['auc_lerf']['mean']:.3f} "
              f"gap {v['faithfulness_gap']['mean']:+.3f}  (n={v['band_ratio']['n']})")
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'device': 'cpu', 'threads': args.threads})
    write_json(out, result_file('attribution', args.set))


if __name__ == '__main__':
    main()
