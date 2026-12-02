"""Coherent-noise severity sweep: segmentation, calibration and uncertainty vs severity.

Dipping coherent noise is added to the raw grey-scale test image in [0, 1]:
  raw' = clip(raw + A * sin(2 pi (x sin(dip) + y cos(dip)) / L + phase), 0, 1)
with dip ~ U(20, 60) degrees and phase ~ U(0, 2 pi) per image (seeded), amplitude
A in AMPLITUDES and wavelength L in WAVELENGTHS (pixels). A = 0 is the clean image.
For each setting, on the test split:
  * Kaggle mAP of the deterministic model and of the ensemble
  * ECE and NLL of deterministic and ensemble probabilities, raw and after the
    temperature fitted on clean validation data (calibration under shift)
  * mean uncertainty over the image (bits): deterministic entropy, ensemble MI,
    MC-dropout MI (T passes); and image-level detection AUROC vs the clean image
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from common import (RESULTS_DIR, bin_stats, cached_members, data_module, ece_from_stats, enable_mc_dropout,
                    head_logit, head_outputs_probabilities, load_model, nll, provenance, result_file,
                    seed_everything, sigmoid, write_json)
from e07_ood import MEAN, STD, entropy_bits
from src.utils.metric import indiv_scores

AMPLITUDES = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3)
WAVELENGTHS = (5, 10, 20)


def add_coherent_noise(images, amp, wavelength, rng):
    if amp == 0:
        return images
    n, _, h, w = images.shape
    yy, xx = np.mgrid[0:h, 0:w]
    raw = images * STD[None] + MEAN[None]
    out = np.empty_like(images)
    for i in range(n):
        dip = np.deg2rad(rng.uniform(20, 60))
        r = raw[i, 0] + amp * np.sin(2 * np.pi * (xx * np.sin(dip) + yy * np.cos(dip)) / wavelength
                                     + rng.uniform(0, 2 * np.pi))
        r = np.clip(r, 0, 1).astype(np.float32)
        out[i] = (np.repeat(r[None], 3, 0) - MEAN) / STD
    return out


@torch.no_grad()
def run_models(images, models, primary, probs, mc_passes):
    det, ens, mc = [], [], []
    for s in range(0, len(images), 16):
        x = torch.from_numpy(images[s:s + 16]).cuda()
        ps = []
        for m in models.values():
            m.eval()
            ps.append(torch.sigmoid(head_logit(m(x)[0], probs)).cpu().numpy())
        ens.append(np.stack(ps))
        det.append(ps[0])
        enable_mc_dropout(primary)
        mc.append(np.stack([torch.sigmoid(head_logit(primary(x)[0], probs)).cpu().numpy()
                            for _ in range(mc_passes)]))
        primary.eval()
    return np.concatenate(det), np.concatenate(ens, 1), np.concatenate(mc, 1)


def mi(members):
    pbar = members.mean(0)
    return np.maximum(entropy_bits(pbar) - entropy_bits(members).mean(0), 0)


def calib(p, y, temp):
    z = np.log(np.clip(p, 1e-7, 1)) - np.log(np.clip(1 - p, 1e-7, 1))
    q = sigmoid(z / temp)
    return {'ece_raw_pct': 100 * ece_from_stats(bin_stats(p.ravel(), y.ravel())), 'nll_raw': nll(p.ravel(), y.ravel()),
            'ece_ts_pct': 100 * ece_from_stats(bin_stats(q.ravel(), y.ravel())), 'nll_ts': nll(q.ravel(), y.ravel())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy')
    ap.add_argument('--mc-passes', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)

    members = cached_members(args.set)
    with open(os.path.join(RESULTS_DIR, result_file('calibration', args.set))) as f:
        cal = json.load(f)
    temps = {r: cal['regimes'][r]['calibrators']['temperature']['theta'][0] for r in ('deterministic', 'ensemble')}
    models = {m: load_model(m) for m in members}
    primary = models[members[0]]
    probs = head_outputs_probabilities(primary)
    dm = data_module(batch_size=16)
    batches = list(dm.test_dataloader())
    clean = torch.cat([b['input'] for b in batches]).numpy()
    y = torch.cat([b['mask'] for b in batches]).numpy().astype(np.float64)
    n = len(clean)

    det0, ens0, mc0 = run_models(clean, models, primary, probs, args.mc_passes)
    clean_scores = {'det_entropy': entropy_bits(det0).mean((1, 2)), 'ens_mi': mi(ens0).mean((1, 2)),
                    'mc_mi': mi(mc0).mean((1, 2))}

    rows = []
    for wavelength in WAVELENGTHS:
        for amp in AMPLITUDES:
            if amp == 0 and wavelength != WAVELENGTHS[0]:
                continue
            rng = np.random.default_rng([args.seed, int(amp * 1000), wavelength])
            imgs = add_coherent_noise(clean, amp, wavelength, rng)
            det, ens, mc = (det0, ens0, mc0) if amp == 0 else run_models(imgs, models, primary, probs, args.mc_passes)
            pens = ens.mean(0)
            scores = {'det_entropy': entropy_bits(det).mean((1, 2)), 'ens_mi': mi(ens).mean((1, 2)),
                      'mc_mi': mi(mc).mean((1, 2))}
            row = {'amplitude': amp, 'wavelength_px': wavelength if amp else None,
                   'kaggle_map_det': float(indiv_scores(y.astype(np.uint8), (det >= 0.5).astype(np.uint8)).mean()),
                   'kaggle_map_ens': float(indiv_scores(y.astype(np.uint8), (pens >= 0.5).astype(np.uint8)).mean()),
                   'det': calib(det, y, temps['deterministic']), 'ens': calib(pens, y, temps['ensemble']),
                   'mean_uncertainty_bits': {k: float(v.mean()) for k, v in scores.items()},
                   'detection_auroc': {k: (float(roc_auc_score(np.r_[np.zeros(n), np.ones(n)],
                                                               np.r_[clean_scores[k], v])) if amp else None)
                                       for k, v in scores.items()}}
            rows.append(row)
            print(f"A={amp:<5} L={wavelength:<3} mAP det {row['kaggle_map_det']:.3f} ens {row['kaggle_map_ens']:.3f} | "
                  f"ECE det raw {row['det']['ece_raw_pct']:.2f}% TS {row['det']['ece_ts_pct']:.2f}% | "
                  f"ens MI {row['mean_uncertainty_bits']['ens_mi']:.4f} AUROC {row['detection_auroc']['ens_mi']}")

    write_json({'definitions': __doc__, 'set': args.set, 'members': members, 'temperatures': temps, 'rows': rows,
                'provenance': provenance(__file__, args.seed, {'mc_passes': args.mc_passes,
                                                               'amplitudes': AMPLITUDES,
                                                               'wavelengths_px': WAVELENGTHS})},
               result_file('coherent_noise', args.set))


if __name__ == '__main__':
    main()
