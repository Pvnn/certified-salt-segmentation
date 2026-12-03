"""Shift gate in front of the segmentation output (framework item F4; edge-head part of F3). GPU.

Uncertainty from the output layer fails under coherent noise (e07, e10): the model becomes
confidently wrong. A shift gate scores the INPUT instead, before the prediction is used:
  maha        Mahalanobis distance of the image's encoder feature (global mean of MiT stages
              3 and 4, 160 + 256 = 416 dims) to the clean training features, Ledoit-Wolf
              covariance (Lee et al., NeurIPS 2018)
  gda         class-conditional version (DDU, Mukhoti et al., CVPR 2023): one Gaussian per
              image class (salt present / absent), score = -log max_c N(f; mu_c, Sigma_c)
  knn         distance to the 10th nearest clean training feature after L2 normalisation
              (Sun et al., ICML 2022)
  amplitude   label-free input check: max over columns of |log(column std / median column std)|
  edge_mean   mean edge-head probability (edge part of F3)
  ens_mi, det_entropy   output-uncertainty references (image means), as in e07/e10
Density models are fitted on the clean training split (3240 images, validation transform,
no augmentation). Gates: flag an image if the feature score (maha, gda or knn: one gate
each) or the amplitude score exceeds the 95th percentile of its clean validation scores.
Evaluation on the test split, clean vs perturbed, with the same perturbations and seeds as
e07 (6 kinds) and e10 (coherent-noise amplitude x wavelength):
  image-level detection AUROC of every score; gate detection rate and clean false-alarm rate
  conformal guarantee under shift: the ensemble RCPS threshold for alpha = 0.10
  (results/conformal_<set>.json) is applied to the perturbed images; missed-salt fraction
  on all salt images vs on the salt images each gate accepts
Edge head on clean test (F3): among images with no predicted salt, AUROC of the maximum
edge probability for separating missed-salt images from correctly empty ones.
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from common import (RESULTS_DIR, cached_members, data_module, head_logit, head_outputs_probabilities, load_model,
                    provenance, result_file, seed_everything, sigmoid, write_json)
from e07_ood import MEAN, PERTURBATIONS, STD, entropy_bits, perturb
from e10_coherent_noise import AMPLITUDES, WAVELENGTHS, add_coherent_noise
from e14_conformal import loss_curves
from src.datasets.salt_dataset import SaltDataset

ENC_STAGES = (4, 5)
K_NN = 10
ALPHA = '0.1'


class Runner:
    """Runs every ensemble member; keeps the primary model's encoder features and edge head."""

    def __init__(self, members):
        self.models = {m: load_model(m) for m in members}
        self.primary = self.models[members[0]]
        self.probs = head_outputs_probabilities(self.primary)
        self.feat = None
        self.primary.model.encoder.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.feat = torch.cat([out[i].float().mean((2, 3)) for i in ENC_STAGES], 1)

    @torch.no_grad()
    def __call__(self, images, members=True, batch=32):
        feats, edge, zs = [], [], []
        for s in range(0, len(images), batch):
            x = torch.from_numpy(np.ascontiguousarray(images[s:s + batch])).cuda()
            masks, e, _, _, _ = self.primary(x)
            feats.append(self.feat.cpu().numpy())
            edge.append(torch.softmax(e.float(), 1)[:, 1].cpu().numpy())
            if members:
                zs.append(np.stack([head_logit(m(x)[0], self.probs).cpu().numpy() if m is not self.primary
                                    else head_logit(masks, self.probs).cpu().numpy() for m in self.models.values()]))
        out = {'feat': np.concatenate(feats), 'edge': np.concatenate(edge)}
        if members:
            out['z'] = np.concatenate(zs, 1)          # (K, n, H, W)
        return out


def amplitude_score(images):
    raw = (images * STD[None] + MEAN[None])[:, 0]
    col = raw.std(axis=1) + 1e-6                                 # (n, W)
    return np.abs(np.log(col / np.median(col, axis=1, keepdims=True))).max(1)


class Density:
    def __init__(self, f, cls):
        self.mu = f.mean(0)
        self.P = LedoitWolf().fit(f - self.mu).precision_
        self.cls = {}
        for c in (0, 1):
            fc = f[cls == c]
            lw = LedoitWolf().fit(fc - fc.mean(0))
            sign, logdet = np.linalg.slogdet(lw.covariance_)
            self.cls[c] = (fc.mean(0), lw.precision_, logdet)
        self.bank = f / np.linalg.norm(f, axis=1, keepdims=True)

    def scores(self, f):
        d = f - self.mu
        maha = np.sqrt(np.einsum('ij,jk,ik->i', d, self.P, d))
        ll = []
        for mu, P, logdet in self.cls.values():
            dc = f - mu
            ll.append(-0.5 * (np.einsum('ij,jk,ik->i', dc, P, dc) + logdet))
        gda = -logsumexp(np.stack(ll), axis=0)
        fn = f / np.linalg.norm(f, axis=1, keepdims=True)
        sim = fn @ self.bank.T
        knn = 1 - np.sort(sim, axis=1)[:, -K_NN]
        return {'maha': maha, 'gda': gda, 'knn': knn}


def image_scores(run, images, dens):
    s = dens.scores(run['feat'])
    s['amplitude'] = amplitude_score(images)
    s['edge_mean'] = run['edge'].mean((1, 2))
    if 'z' in run:
        p = sigmoid(run['z'])
        pbar = p.mean(0)
        s['ens_mi'] = (entropy_bits(pbar) - entropy_bits(p).mean(0)).mean((1, 2))
        s['det_entropy'] = entropy_bits(p[0]).mean((1, 2))
    return s


def auroc(clean, pert):
    return float(roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(pert))], np.r_[clean, pert]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='tiny subsets, one sweep setting, no output file')
    ap.add_argument('--fit-split', default='val',
                    help="part that fits the gate thresholds: val (original) or calibration (clean protocol)")
    args = ap.parse_args()
    from common import check_fit_split, fit_loader
    check_fit_split(args.fit_split)
    seed_everything(args.seed)
    members = cached_members(args.set)
    with open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))) as f:
        thr = json.load(f)['regimes']['ensemble']['rcps'][ALPHA]['probability_threshold']

    dm = data_module(batch_size=16)
    train_ds = SaltDataset(dm.datasets[0], dm.orig_img_size, dm.orig_img_size, dm.valid_transform)
    idx = range(600) if args.smoke else range(len(train_ds))
    items = [train_ds[i] for i in tqdm(idx, desc='train images')]
    train = np.stack([np.asarray(it['input']) for it in items])
    train_cls = np.array([int(np.asarray(it['mask']).sum() > 0) for it in items])
    val = torch.cat([b['input'] for b in fit_loader(dm, args.fit_split)]).numpy()
    batches = list(dm.test_dataloader())
    test = torch.cat([b['input'] for b in batches]).numpy()
    y = torch.cat([b['mask'] for b in batches]).numpy().astype(bool)
    if args.smoke:
        val, test, y = val[:64], test[:64], y[:64]
    n = len(test)
    salt = y.reshape(n, -1).any(1)

    runner = Runner(members)
    dens = Density(runner(train, members=False)['feat'], train_cls)
    s_val = image_scores(runner(val, members=False), val, dens)
    gate_thr = {k: float(np.quantile(s_val[k], 0.95)) for k in ('maha', 'gda', 'knn', 'amplitude')}
    GATES = ('maha', 'gda', 'knn')
    gates = lambda s: {f'{g}+amplitude': (s[g] > gate_thr[g]) | (s['amplitude'] > gate_thr['amplitude'])
                       for g in GATES}

    clean_run = runner(test)
    s_clean = image_scores(clean_run, test, dens)
    p_clean = sigmoid(clean_run['z']).mean(0)

    def evaluate(images, label):
        run = runner(images)
        s = image_scores(run, images, dens)
        p = sigmoid(run['z']).mean(0)
        miss = loss_curves(p[salt], y[salt])[:, int(round((1 - thr) * 1000))]
        row = {'label': label, 'detection_auroc': {k: auroc(s_clean[k], v) for k, v in s.items()},
               'missed_salt_all': float(miss.mean()), 'gates': {}}
        for name, g in gates(s).items():
            acc = ~g[salt]
            row['gates'][name] = {'flag_rate': float(g.mean()), 'share_salt_images_accepted': float(acc.mean()),
                                  'missed_salt_accepted': float(miss[acc].mean()) if acc.any() else None}
        print(f"{label:24s} missed salt {row['missed_salt_all']:.3f} | "
              + ' '.join(f"{k}: flag {v['flag_rate']:.2f} miss {v['missed_salt_accepted'] if v['missed_salt_accepted'] is None else round(v['missed_salt_accepted'], 3)}"
                         for k, v in row['gates'].items())
              + ' | AUROC ' + ' '.join(f"{k} {v:.2f}" for k, v in row['detection_auroc'].items()))
        return row

    miss0 = loss_curves(p_clean[salt], y[salt])[:, int(round((1 - thr) * 1000))]
    out = {'set': args.set, 'members': members, 'rcps_alpha': float(ALPHA), 'rcps_threshold': thr,
           'gate_thresholds_val_q95': gate_thr, 'fit_split': args.fit_split, 'clean': {'missed_salt_all': float(miss0.mean()), 'gates': {}},
           'perturbations': [], 'coherent_sweep': []}
    for name, g in gates(s_clean).items():
        out['clean']['gates'][name] = {'false_alarm_rate': float(g.mean()),
                                       'missed_salt_accepted': float(miss0[~g[salt]].mean())}
    print('clean: missed salt', round(float(miss0.mean()), 3), {k: round(v['false_alarm_rate'], 3)
                                                              for k, v in out['clean']['gates'].items()})
    for kind in (PERTURBATIONS[:2] if args.smoke else PERTURBATIONS):
        rng = np.random.default_rng([args.seed, PERTURBATIONS.index(kind)])
        pert = np.stack([perturb(test[i], kind, rng)[0] for i in range(n)]).astype(np.float32)
        out['perturbations'].append(evaluate(pert, kind))
    for wavelength in (WAVELENGTHS[:1] if args.smoke else WAVELENGTHS):
        for amp in (AMPLITUDES[3:4] if args.smoke else AMPLITUDES[1:]):
            rng = np.random.default_rng([args.seed, int(amp * 1000), wavelength])
            row = evaluate(add_coherent_noise(test, amp, wavelength, rng).astype(np.float32),
                           f'coherent A={amp} L={wavelength}')
            row.update(amplitude=amp, wavelength_px=wavelength)
            out['coherent_sweep'].append(row)

    # F3 edge part: does the edge head see salt the mask head missed?
    empty = ~(p_clean >= 0.5).reshape(n, -1).any(1)
    missed = salt[empty]
    emax = clean_run['edge'][empty].reshape(empty.sum(), -1).max(1)
    h = entropy_bits(p_clean[empty]).reshape(empty.sum(), -1).mean(1)       # ensemble entropy
    out['edge_head_missed_salt'] = {'n_empty_predictions': int(empty.sum()), 'n_missed_salt': int(missed.sum()),
                                    'auroc_edge_max': float(roc_auc_score(missed, emax)),
                                    'auroc_mask_entropy': float(roc_auc_score(missed, h))}
    print('edge head on empty predictions', out['edge_head_missed_salt'])
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'k_nn': K_NN, 'encoder_stages': ENC_STAGES})
    if not args.smoke:
        write_json(out, result_file('shift_gate', args.set))


if __name__ == '__main__':
    main()
