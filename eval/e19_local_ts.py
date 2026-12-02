"""Local temperature scaling: a small network predicts a temperature per pixel (framework item F7).

Local temperature scaling (Ding, Han, Liu, Niethammer; ICCV 2021, pp. 6889-6899) replaces the single
temperature by a map T(x) >= 0.05 predicted from the logits (and the image), so the
calibration can differ at the salt boundary. e13 showed that a temperature per bin of
distance to the predicted boundary does not lower boundary-band ECE; this tests whether
a learned, context-aware map does.
  lts_logit   input: the logit map z (scaled by 1/10)
  lts_image   input: z and the grey image
Network: 3x3 convolutions 16-16-16 with dilations 1, 2, 4, ReLU, a 1x1 output and
T = 0.05 + softplus(.), initialised so T equals the global temperature everywhere
(4.9 k parameters). Loss: pixel NLL of sigmoid(z / T). Adam, lr 1e-3, weight decay 1e-4,
full-batch epochs.
Data: the validation split (360 images) is the only labelled data not used for training
the segmentation model, so the number of epochs is chosen by 5-fold cross-fitting on
validation (median of the per-fold best epoch by held-out NLL); the final map is then fit
on all of validation and evaluated once on test.
Regimes: single model (first member) and the ensemble (logit of the mean probability).
Metrics on test: ECE, NLL, Brier, ECE and NLL in the 5-px ground-truth boundary band;
paired image bootstrap (B resamples) of the change in ECE and band ECE against global
temperature scaling (fitted by NLL on validation).
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from common import (bin_stats, boundary_band, brier, cache_dir, cached_members, data_module, ece_from_stats, logit,
                    nll, provenance, result_file, seed_everything, sigmoid, write_json)

MAX_EPOCHS = 400
FOLDS = 5
T_MIN = 0.05


class LTS(nn.Module):
    def __init__(self, c_in, t0):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c_in, 16, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, padding=4, dilation=4), nn.ReLU())
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, float(np.log(np.expm1(max(t0 - T_MIN, 1e-3)))))

    def forward(self, inp):
        return T_MIN + F.softplus(self.out(self.body(inp)))[:, 0]


def inputs(kind, z, img):
    zz = (z / 10)[:, None]
    return zz if kind == 'lts_logit' else torch.cat([zz, img[:, None]], 1)


def nll_t(z, y, T):
    return F.binary_cross_entropy_with_logits(z / T, y)


def train(kind, z, img, y, t0, epochs, device, z_val=None, img_val=None, y_val=None, seed=0):
    torch.manual_seed(seed)
    net = LTS(1 if kind == 'lts_logit' else 2, t0).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    x = inputs(kind, z, img)
    hist = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = nll_t(z, y, net(x))
        loss.backward()
        opt.step()
        if z_val is not None:
            with torch.no_grad():
                hist.append(float(nll_t(z_val, y_val, net(inputs(kind, z_val, img_val)))))
    return net, hist


def global_t(z, y):
    zt, yt = torch.as_tensor(z), torch.as_tensor(y)
    return float(minimize_scalar(lambda t: float(nll_t(zt, yt, torch.tensor(t))), bounds=(0.05, 20),
                                 method='bounded').x)


def metrics(p, y, band):
    return {'ece_pct': 100 * ece_from_stats(bin_stats(p.ravel(), y.ravel())), 'nll': nll(p.ravel(), y.ravel()),
            'brier': brier(p.ravel(), y.ravel()), 'band_ece_pct': 100 * ece_from_stats(bin_stats(p[band], y[band])),
            'band_nll': nll(p[band], y[band])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    ap.add_argument('--smoke', action='store_true', help='30 epochs, 2 folds, no output file')
    args = ap.parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    max_epochs, folds = (30, 2) if args.smoke else (MAX_EPOCHS, FOLDS)

    members = cached_members(args.set)
    get = lambda split, k: np.load(os.path.join(cache_dir(args.set), f'{split}_{k}.npy'))
    dm = data_module(batch_size=16)
    grey = {'val': torch.cat([b['input'][:, 0] for b in dm.val_dataloader()]),
            'test': torch.cat([b['input'][:, 0] for b in dm.test_dataloader()])}
    data = {}
    for split in ('val', 'test'):
        zs = [get(split, f'z_det_{m}').astype(np.float32) for m in members]
        data[split] = {'y': get(split, 'mask').astype(np.float32),
                       'z': {'deterministic': zs[0],
                             'ensemble': logit(np.mean([sigmoid(z) for z in zs], 0)).astype(np.float32)}}
    band = np.stack([boundary_band(m) for m in data['test']['y'].astype(np.uint8)])
    yt = data['test']['y']

    out = {'set': args.set, 'members': members, 'device': device, 'regimes': {}}
    for regime in ('deterministic', 'ensemble'):
        zv, zt = data['val']['z'][regime], data['test']['z'][regime]
        yv = data['val']['y']
        t0 = global_t(zv, yv)
        tens = lambda a: torch.as_tensor(a).to(device)
        calibrated = {'uncalibrated': sigmoid(zt), 'global_ts': sigmoid(zt / t0)}
        block = {'global_temperature': t0, 'lts': {}}
        for kind in ('lts_logit', 'lts_image'):
            # epochs by cross-fitting on validation
            idx = rng.permutation(len(zv))
            best = []
            for f in range(folds):
                ho = idx[f::folds]
                tr = np.setdiff1d(idx, ho)
                _, hist = train(kind, tens(zv[tr]), tens(grey['val'][tr]), tens(yv[tr]), t0, max_epochs, device,
                                tens(zv[ho]), tens(grey['val'][ho]), tens(yv[ho]), seed=args.seed + f)
                best.append(int(np.argmin(hist)) + 1)
            epochs = int(np.median(best))
            net, _ = train(kind, tens(zv), tens(grey['val']), tens(yv), t0, epochs, device, seed=args.seed)
            with torch.no_grad():
                T = net(inputs(kind, tens(zt), tens(grey['test']))).cpu().numpy()
            calibrated[kind] = sigmoid(zt / T)
            block['lts'][kind] = {'fold_best_epochs': best, 'epochs': epochs,
                                  'test_T_mean': float(T.mean()), 'test_T_band_mean': float(T[band].mean()),
                                  'test_T_outside_band_mean': float(T[~band].mean())}
        block['test'] = {k: metrics(p, yt, band) for k, p in calibrated.items()}

        per_img = lambda p, m=None: np.stack([bin_stats(pi[mi] if m is not None else pi.ravel(),
                                                        yi[mi] if m is not None else yi.ravel())
                                              for pi, yi, mi in zip(p, yt, band if m is not None else [None] * len(p))])
        base_all, base_band = per_img(calibrated['global_ts']), per_img(calibrated['global_ts'], True)
        block['paired_bootstrap_vs_global_ts'] = {}
        for kind in ('lts_logit', 'lts_image'):
            s_all, s_band = per_img(calibrated[kind]), per_img(calibrated[kind], True)
            d_all, d_band = [], []
            for _ in range(args.n_boot):
                i = rng.integers(0, len(yt), len(yt))
                d_all.append(100 * (ece_from_stats(s_all[i].sum(0)) - ece_from_stats(base_all[i].sum(0))))
                d_band.append(100 * (ece_from_stats(s_band[i].sum(0)) - ece_from_stats(base_band[i].sum(0))))
            ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
            block['paired_bootstrap_vs_global_ts'][kind] = {
                'delta_ece_pct': block['test'][kind]['ece_pct'] - block['test']['global_ts']['ece_pct'],
                'delta_ece_ci95': ci(d_all),
                'delta_band_ece_pct': block['test'][kind]['band_ece_pct'] - block['test']['global_ts']['band_ece_pct'],
                'delta_band_ece_ci95': ci(d_band)}
        out['regimes'][regime] = block
        print(f'== {args.set} {regime}  global T {t0:.3f}')
        for k, m in block['test'].items():
            print(f"  {k:12s} ECE {m['ece_pct']:.2f}  NLL {m['nll']:.4f}  band ECE {m['band_ece_pct']:.2f}  band NLL {m['band_nll']:.3f}")
        for k, b in block['paired_bootstrap_vs_global_ts'].items():
            print(f"  {k:12s} vs global: dECE {b['delta_ece_pct']:+.2f} {np.round(b['delta_ece_ci95'], 2)}  "
                  f"dBand {b['delta_band_ece_pct']:+.2f} {np.round(b['delta_band_ece_ci95'], 2)}  {block['lts'][k]}")
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, args.seed, {'max_epochs': max_epochs, 'folds': folds, 'n_boot': args.n_boot})
    if not args.smoke:
        write_json(out, result_file('local_ts', args.set))


if __name__ == '__main__':
    main()
