"""What the F3-recalibrated guarantee costs (E7 reading rule). Small GPU or CPU pass.

e21 recalibrates the ensemble RCPS / CRC threshold on the F3 training volume and reports
missed salt on the test1 + test2 volumes, but not what the low thresholds cost. The E7
reading rule (fixed 2026-10-30) says: if recalibration only works by driving the threshold
to about 0, report that the guarantee is met trivially, with the precision and mAP it
costs. For each threshold (0.5; the TGS-calibrated and the F3-recalibrated RCPS / CRC
thresholds of results/f3_zero_shot_<set>.json), on the F3 evaluation volumes:
  missed salt     mean over salt tiles of the missed fraction of salt pixels (as e21)
  precision       pixel precision of predicted salt, pooled
  predicted share share of all pixels predicted salt (true share alongside)
  empty tiles hit share of salt-free tiles with any predicted salt
  mAP             Kaggle mAP over all evaluation tiles
Ensemble = mean probability of the set's members, as in e21.
"""
import argparse
import json
import os

import numpy as np
import torch
import torchvision.transforms as T

from common import (RESULTS_DIR, cached_members, head_logit, head_outputs_probabilities, load_model, provenance,
                    result_file, seed_everything, sigmoid, write_json)
from e21_f3_zero_shot import TILES
from src.datasets.salt_data_module import SaltDataModule
from src.datasets.salt_dataset import SaltDataset
from src.transforms.unet_transforms import CHWNormalize, HWCtoCHW, PrepareImageAndMask, ResizeToNxN
from src.utils.metric import indiv_scores


def eval_inputs():
    """F3 test1 + test2 tiles through the validation transform, without loading the TGS data."""
    d = np.load(TILES)
    ev = np.flatnonzero(d['volume'] != 'train')
    items = [{'input': np.repeat(d['images'][i][..., None], 3, -1), 'mask': d['masks'][i], 'z': 0} for i in ev]
    tf = T.Compose([PrepareImageAndMask(), ResizeToNxN(SaltDataModule.img_size), HWCtoCHW(),
                    CHWNormalize(SaltDataModule.mean, SaltDataModule.std)])
    ds = SaltDataset(items, SaltDataModule.orig_img_size, SaltDataModule.orig_img_size, tf)
    x = np.stack([np.asarray(ds[i]['input']) for i in range(len(ds))]).astype(np.float32)
    y = np.stack([np.asarray(ds[i]['mask']) for i in range(len(ds))]) > 0
    return x, y


@torch.no_grad()
def ensemble_p(members, x, device, batch=64):
    ps = []
    for m in members:
        model = load_model(m).to(device).eval()
        probs = head_outputs_probabilities(model)
        z = [head_logit(model(torch.from_numpy(x[s:s + batch]).to(device))[0], probs).float().cpu().numpy()
             for s in range(0, len(x), batch)]
        ps.append(sigmoid(np.concatenate(z)))
        del model
    return np.mean(ps, 0)


def cost(p, y, thr):
    pred = p >= thr
    n = len(y)
    salt = y.reshape(n, -1).any(1)
    inter = (pred & y).reshape(n, -1).sum(1)
    missed = 1 - inter[salt] / y.reshape(n, -1).sum(1)[salt]
    tp, pp = inter.sum(), pred.sum()
    return {'threshold': float(thr), 'missed_salt': float(missed.mean()),
            'precision': float(tp / pp) if pp else None, 'predicted_salt_share': float(pred.mean()),
            'true_salt_share': float(y.mean()), 'empty_tiles_with_salt_predicted': float(pred[~salt].reshape((~salt).sum(), -1).any(1).mean()),
            'kaggle_map': float(indiv_scores(y.astype(np.uint8), pred.astype(np.uint8)).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    args = ap.parse_args()
    seed_everything(0)
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    members = cached_members(args.set)
    zs = json.load(open(os.path.join(RESULTS_DIR, result_file('f3_zero_shot', args.set))))['conformal']
    x, y = eval_inputs()
    p = ensemble_p(members, x, device)
    rows = [{'label': 'default 0.5', **cost(p, y, 0.5)}]
    for a in ('0.05', '0.1', '0.2'):
        for m in ('rcps', 'crc'):
            for src in ('tgs_calibrated', 'f3_recalibrated'):
                r = zs[src][a][m]
                row = {'label': f'{m} alpha {a} {src}', 'alpha': float(a), 'method': m, 'calibration': src, **cost(p, y, r['threshold'])}
                row['missed_salt_e21'] = r['missed_salt_f3_eval_volumes']
                rows.append(row)
    for r in rows:
        print(f"{r['label']:34s} thr {r['threshold']:.3f} missed {r['missed_salt']:.3f}"
              + (f" (e21 {r['missed_salt_e21']:.3f})" if 'missed_salt_e21' in r else '')
              + f" prec {r['precision'] if r['precision'] is None else round(r['precision'], 3)} share {r['predicted_salt_share']:.3f}"
              f" / {r['true_salt_share']:.3f} empty-hit {r['empty_tiles_with_salt_predicted']:.2f} mAP {r['kaggle_map']:.3f}")
    out = {'set': args.set, 'members': members, 'device': device, 'n_eval_tiles': int(len(y)),
           'n_eval_salt_tiles': int(y.reshape(len(y), -1).any(1).sum()), 'rows': rows,
           'definitions': __doc__, 'provenance': provenance(__file__, 0, {'tiles': TILES})}
    write_json(out, result_file('f3_recal_cost', args.set))


if __name__ == '__main__':
    main()
