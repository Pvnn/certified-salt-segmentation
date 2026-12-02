"""OOD stress test on the test split with correct probabilities and simple baselines.

Perturbations are applied to the raw grey-scale image in [0, 1] (the network input is
re-normalised afterwards). "Zero amplitude" is the image median grey level. Each
perturbation has a region of interest (ROI); whole-image perturbations use the whole image.
  legacy_band        paper replication: an 8-px vertical band set to 0 in normalised input
                     space (= ImageNet mean grey), random position
  dead_traces        6 random single columns set to zero amplitude
  shadow_zone        16-px vertical band, amplitude about the median scaled by 0.2
  footprint          whole image, column amplitude modulated by 1 + 0.5 cos(2 pi x / 8)
  coherent_noise     whole image, dipping sinusoid (amplitude 0.15, wavelength 10 px, dip 20-60 deg)
  random_noise       whole image, Gaussian noise with sigma 0.1
Uncertainty scores (bits): deterministic total entropy (for two classes, max-probability
and entropy give the same ranking); MC dropout (T passes) and deep ensemble total,
aleatoric and mutual information. Scores are computed from raw probabilities and from
temperature-calibrated ones (per-regime T from the calibration results; for MC and the
ensemble T is applied to each member's logit). Non-learned baseline: column-amplitude
detector, score = -(standard deviation of the raw column), which flags dead traces.
Detection AUROC is image-level: mean score inside the ROI on the perturbed image vs the
same ROI on the clean image.
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from common import (RESULTS_DIR, cache_dir, cached_members, data_module, enable_mc_dropout, head_logit,
                    head_outputs_probabilities, load_model, provenance, result_file, seed_everything, sigmoid,
                    write_json)
from src.utils.metric import indiv_scores

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
PERTURBATIONS = ('legacy_band', 'dead_traces', 'shadow_zone', 'footprint', 'coherent_noise', 'random_noise')


def perturb(x_norm, kind, rng):
    """x_norm: (3, H, W) normalised input. Returns perturbed normalised input and ROI mask."""
    _, h, w = x_norm.shape
    roi = np.zeros((h, w), bool)
    if kind == 'legacy_band':
        x0 = rng.integers(10, w - 18)
        out = x_norm.copy()
        out[:, :, x0:x0 + 8] = 0.0
        roi[:, x0:x0 + 8] = True
        return out, roi
    raw = (x_norm * STD + MEAN)[0]
    med = np.median(raw)
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == 'dead_traces':
        cols = rng.choice(w, 6, replace=False)
        raw = raw.copy()
        raw[:, cols] = med
        roi[:, cols] = True
    elif kind == 'shadow_zone':
        x0 = rng.integers(0, w - 16)
        raw = raw.copy()
        raw[:, x0:x0 + 16] = med + 0.2 * (raw[:, x0:x0 + 16] - med)
        roi[:, x0:x0 + 16] = True
    elif kind == 'footprint':
        raw = med + (raw - med) * (1 + 0.5 * np.cos(2 * np.pi * xx / 8))
        roi[:] = True
    elif kind == 'coherent_noise':
        dip = np.deg2rad(rng.uniform(20, 60))
        raw = raw + 0.15 * np.sin(2 * np.pi * (xx * np.sin(dip) + yy * np.cos(dip)) / 10 + rng.uniform(0, 2 * np.pi))
        roi[:] = True
    elif kind == 'random_noise':
        raw = raw + rng.normal(0, 0.1, raw.shape)
        roi[:] = True
    raw = np.clip(raw, 0, 1).astype(np.float32)
    return (np.repeat(raw[None], 3, 0) - MEAN) / STD, roi


def entropy_bits(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def scores_from_logits(z_members, temp):
    """z_members: (K, n, H, W) logits. Returns dict of (n, H, W) maps and mean probability."""
    p = sigmoid(z_members / temp)
    pbar = p.mean(0)
    total = entropy_bits(pbar)
    out = {'total_entropy': total, 'pbar': pbar}
    if z_members.shape[0] > 1:
        alea = entropy_bits(p).mean(0)
        out['aleatoric'] = alea
        out['mutual_information'] = np.maximum(total - alea, 0)
    return out


def column_std_score(x_norm_batch):
    raw = (x_norm_batch * STD[None] + MEAN[None])[:, 0]           # (n, H, W)
    col_std = raw.std(axis=1, keepdims=True)                       # (n, 1, W)
    return np.broadcast_to(-col_std, raw.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy', help="'legacy' or 'v2_<variant>'")
    ap.add_argument('--mc-passes', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)

    members = cached_members(args.set)
    with open(os.path.join(RESULTS_DIR, result_file('calibration', args.set))) as f:
        cal = json.load(f)
    temps = {r: cal['regimes'][r]['calibrators']['temperature']['theta'][0] for r in cal['regimes']}

    cdir = cache_dir(args.set)
    clean_z = {'deterministic': np.load(os.path.join(cdir, f'test_z_det_{members[0]}.npy')).astype(np.float32)[None],
               'mc_dropout': np.load(os.path.join(cdir, 'test_z_mc.npy'))[:, :args.mc_passes].astype(np.float32)
               .transpose(1, 0, 2, 3),
               'ensemble': np.stack([np.load(os.path.join(cdir, f'test_z_det_{m}.npy')).astype(np.float32)
                                     for m in members])}
    mask = np.load(os.path.join(cdir, 'test_mask.npy'))

    models = {m: load_model(m) for m in members}
    primary = models[members[0]]
    probs = head_outputs_probabilities(primary)
    dm = data_module(batch_size=16)
    images = torch.cat([b['input'] for b in dm.test_dataloader()]).numpy()
    n = len(images)
    assert n == mask.shape[0]

    results = {'set': args.set, 'members': members, 'temperatures': temps, 'perturbations': {}}
    for kind in PERTURBATIONS:
        rng = np.random.default_rng([args.seed, PERTURBATIONS.index(kind)])
        pert, rois = zip(*(perturb(images[i], kind, rng) for i in range(n)))
        pert = np.stack(pert).astype(np.float32)
        rois = np.stack(rois)
        z_det, z_mc, z_ens = [], [], []
        with torch.no_grad():
            for s in tqdm(range(0, n, 16), desc=kind):
                x = torch.from_numpy(pert[s:s + 16]).cuda()
                zs = []
                for m in members:
                    models[m].eval()
                    zs.append(head_logit(models[m](x)[0], probs).cpu().numpy())
                z_ens.append(np.stack(zs))
                z_det.append(zs[0][None])
                enable_mc_dropout(primary)
                z_mc.append(np.stack([head_logit(primary(x)[0], probs).cpu().numpy()
                                      for _ in range(args.mc_passes)]))
                primary.eval()
        pert_z = {'deterministic': np.concatenate(z_det, 1), 'mc_dropout': np.concatenate(z_mc, 1),
                  'ensemble': np.concatenate(z_ens, 1)}

        entry = {'roi_fraction': float(rois.mean()), 'segmentation': {}, 'scores': {}}
        roi_mean = lambda a: np.array([a[i][rois[i]].mean() for i in range(n)])
        for regime in ('deterministic', 'mc_dropout', 'ensemble'):
            for calibrated in (False, True):
                t = temps[regime] if calibrated else 1.0
                sc_clean = scores_from_logits(clean_z[regime], t)
                sc_pert = scores_from_logits(pert_z[regime], t)
                if not calibrated:
                    pc, pp = (sc_clean['pbar'] >= 0.5), (sc_pert['pbar'] >= 0.5)
                    entry['segmentation'][regime] = {
                        'kaggle_map_clean': float(indiv_scores(mask, pc.astype(np.uint8)).mean()),
                        'kaggle_map_perturbed': float(indiv_scores(mask, pp.astype(np.uint8)).mean())}
                for key in ('total_entropy', 'aleatoric', 'mutual_information'):
                    if key not in sc_clean:
                        continue
                    c, p = roi_mean(sc_clean[key]), roi_mean(sc_pert[key])
                    label = f"{regime}/{key}{'/calibrated' if calibrated else ''}"
                    entry['scores'][label] = {
                        'roi_mean_clean_bits': float(c.mean()), 'roi_mean_perturbed_bits': float(p.mean()),
                        'abs_change_bits': float(p.mean() - c.mean()),
                        'rel_change_pct': float(100 * (p.mean() - c.mean()) / max(c.mean(), 1e-12)),
                        'detection_auroc': float(roc_auc_score(np.r_[np.zeros(n), np.ones(n)], np.r_[c, p]))}
        c = roi_mean(column_std_score(images))
        p = roi_mean(column_std_score(pert))
        entry['scores']['baseline/column_amplitude'] = {
            'detection_auroc': float(roc_auc_score(np.r_[np.zeros(n), np.ones(n)], np.r_[c, p]))}
        results['perturbations'][kind] = entry
        top = sorted(((v['detection_auroc'], k) for k, v in entry['scores'].items()), reverse=True)[:3]
        seg = entry['segmentation']['deterministic']
        print(f"{kind:15s} mAP {seg['kaggle_map_clean']:.3f}->{seg['kaggle_map_perturbed']:.3f} | best AUROC: "
              + ', '.join(f'{k}={a:.3f}' for a, k in top))

    results['definitions'] = __doc__
    results['provenance'] = provenance(__file__, args.seed, {'mc_passes': args.mc_passes})
    write_json(results, result_file('ood', args.set))


if __name__ == '__main__':
    main()
