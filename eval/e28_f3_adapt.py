"""Few-label adaptation to a new survey and re-certification (framework item F10). GPU.

Design fixed before any result.
  pool        F3 training volume (304 tiles, 194 with salt), from e20_f3_prepare.py
  evaluation  F3 test1 + test2 volumes (284 tiles, 198 with salt); never used for training,
              calibration or any choice
  draws       K = 25, 50, 100, 304 labelled tiles from the pool, stratified by salt presence,
              3 draws (seeds 0, 1, 2); each draw split in half, stratified: one half
              fine-tunes, the other calibrates
  fine-tune   every member of the model set from its checkpoint; the v2 multi-task loss
              (MultiTaskModule.training_step, signed DTM); AdamW lr 1e-4, weight decay 0.01;
              400 steps of batch 16 = 8 F3 tiles (with replacement) + 8 TGS training tiles
              (replay); v2 training augmentation; mixed precision; no early stopping
  baselines   zero-shot (no fine-tuning, TGS-calibrated thresholds); recalibration only (no
              fine-tuning, thresholds from the draw's calibration half)
  re-certify  RCPS and CRC (alpha 0.05, 0.10, 0.20) on the salt tiles of the calibration half
  metrics     F3 evaluation volumes: ensemble mAP, IoU on salt tiles, predicted / true salt
              share, ECE; missed salt at the TGS-calibrated and the recalibrated thresholds;
              referral AURC by ensemble MI. TGS test: mAP and missed salt at the TGS RCPS
              threshold (alpha 0.10) after adaptation (forgetting)
Scores at 128 x 128 as in every other table.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from common import (RESULTS_DIR, bin_stats, cached_members, data_module, ece_from_stats, head_logit,
                    head_outputs_probabilities, load_model, provenance, result_file, seed_everything, sigmoid,
                    write_json)
from e07_ood import entropy_bits
from e14_conformal import crc_lambda, loss_curves, rcps_lambda
from e15_selective import aurc
from e21_f3_zero_shot import TILES
from src.datasets.salt_dataset import SaltDataset
from src.utils.metric import indiv_scores

KS = (25, 50, 100, 304)
DRAWS = (0, 1, 2)
ALPHAS = (0.05, 0.10, 0.20)
STEPS, LR, WD, HALF_BATCH = 400, 1e-4, 0.01, 8
idx = lambda lam: int(round(lam * 1000))


def f3_items():
    d = np.load(TILES)
    items = [{'input': np.repeat(im[..., None], 3, -1), 'mask': m, 'z': 0} for im, m in zip(d['images'], d['masks'])]
    return items, d['volume'], d['masks'].reshape(len(items), -1).any(1)


def stack(ds):
    x = np.stack([np.asarray(ds[i]['input']) for i in range(len(ds))]).astype(np.float32)
    y = np.stack([np.asarray(ds[i]['mask']) for i in range(len(ds))]) > 0
    return x, y


def draw(pool, salt, K, seed):
    """K tiles from the pool stratified by salt presence, split in half per stratum: (fine-tune, calibrate)."""
    rng = np.random.default_rng([seed, K])
    ft, cal = [], []
    for stratum in (pool[salt[pool]], pool[~salt[pool]]):
        k = int(round(K * len(stratum) / len(pool)))
        chosen = rng.permutation(stratum)[:k]
        ft += list(chosen[:k // 2])
        cal += list(chosen[k // 2:])
    return np.array(ft), np.array(cal)


@torch.no_grad()
def predict(models, x, batch=64):
    probs = head_outputs_probabilities(models[0])
    z = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).cuda()
        z.append(np.stack([head_logit(m(xb)[0], probs).float().cpu().numpy() for m in models]))
    return np.concatenate(z, 1)                       # (members, n, H, W)


def finetune(member, ds_f3, ds_tgs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_model(member).train()
    opt = torch.optim.AdamW(model.model.parameters(), lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler('cuda')
    for step in range(STEPS):
        items = [ds_f3[i] for i in rng.integers(len(ds_f3), size=HALF_BATCH)] + \
                [ds_tgs[i] for i in rng.integers(len(ds_tgs), size=HALF_BATCH)]
        batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in default_collate(items).items()}
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model.training_step(batch, step)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    return model.eval()


def evaluate(z_f3, y_f3, z_tgs, y_tgs, L_cal, tgs_conf, tgs_rcps_lam):
    p, pt = sigmoid(z_f3).mean(0), sigmoid(z_tgs).mean(0)
    salt = y_f3.reshape(len(y_f3), -1).any(1)
    pred = p >= 0.5
    inter = (pred & y_f3).reshape(len(y_f3), -1).sum(1)
    union = (pred | y_f3).reshape(len(y_f3), -1).sum(1)
    tile_map = indiv_scores(y_f3.astype(np.uint8), pred.astype(np.uint8))
    mi = (entropy_bits(p) - entropy_bits(sigmoid(z_f3)).mean(0)).mean((1, 2))
    L_ev = loss_curves(p[salt], y_f3[salt])
    row = {'f3_map': float(tile_map.mean()), 'f3_iou_salt_tiles': float((inter[salt] / np.maximum(union[salt], 1)).mean()),
           'f3_predicted_salt_share': float(pred.mean()), 'f3_true_salt_share': float(y_f3.mean()),
           'f3_ece_pct': 100 * ece_from_stats(bin_stats(p.ravel(), y_f3.ravel().astype(float))),
           'f3_referral_aurc_ens_mi': aurc(mi, 1 - tile_map), 'missed_salt': {}}
    for a in ALPHAS:
        key = str(a)
        r = {f'{m}_tgs_calibrated': float(L_ev[:, idx(tgs_conf[m][key]['lambda_hat'])].mean())
             for m in ('rcps', 'crc') if key in tgs_conf[m]}
        if L_cal is not None:
            for m, chooser in (('rcps', rcps_lambda), ('crc', crc_lambda)):
                lam = chooser(L_cal, a)
                r[f'{m}_recalibrated'] = float(L_ev[:, idx(lam)].mean())
                r[f'{m}_recalibrated_threshold'] = float(1 - lam)
        row['missed_salt'][key] = r
    salt_t = y_tgs.reshape(len(y_tgs), -1).any(1)
    row['tgs_map'] = float(indiv_scores(y_tgs.astype(np.uint8), (pt >= 0.5).astype(np.uint8)).mean())
    row['tgs_missed_salt_rcps_0.1'] = float(loss_curves(pt[salt_t], y_tgs[salt_t])[:, idx(tgs_rcps_lam)].mean())
    return row


def summarise(rows):
    flat = lambda r, pre='': {f'{pre}{k}': v for k, v in r.items() if not isinstance(v, dict)} | \
        {kk: vv for k, v in r.items() if isinstance(v, dict) for kk, vv in flat(v, f'{pre}{k}.').items()}
    f = [flat(r) for r in rows]
    return {k: [float(np.mean([x[k] for x in f])), float(np.std([x[k] for x in f]))] for k in f[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--smoke', action='store_true', help='K = 25, one draw, 5 steps, no output file')
    args = ap.parse_args()
    global STEPS
    ks, draws = (KS[:1], DRAWS[:1]) if args.smoke else (KS, DRAWS)
    if args.smoke:
        STEPS = 5
    seed_everything(0)
    members = cached_members(args.set)
    tgs_conf = json.load(open(os.path.join(RESULTS_DIR, result_file('conformal', args.set))))['regimes']['ensemble']
    tgs_rcps_lam = tgs_conf['rcps']['0.1']['lambda_hat']

    dm = data_module(batch_size=16)
    ds_tgs_train = SaltDataset(dm.datasets[0], 101, 101, dm.train_transform, 'signed')
    x_tgs, y_tgs = stack(dm.test_dataset)
    items, vol, salt = f3_items()
    ev = np.flatnonzero(vol != 'train')
    pool = np.flatnonzero(vol == 'train')
    x_f3, y_f3 = stack(SaltDataset([items[i] for i in ev], 101, 101, dm.valid_transform))
    x_all, y_all = stack(SaltDataset(items, 101, 101, dm.valid_transform))     # all 588 tiles, global index

    base = [load_model(m) for m in members]
    z_f3_0, z_tgs_0, z_all_0 = predict(base, x_f3), predict(base, x_tgs), predict(base, x_all)
    del base
    torch.cuda.empty_cache()

    out = {'set': args.set, 'members': members, 'n_pool': int(len(pool)), 'n_pool_salt': int(salt[pool].sum()),
           'n_eval': int(len(ev)), 'n_eval_salt': int(salt[ev].sum()), 'steps': STEPS, 'lr': LR,
           'zero_shot': evaluate(z_f3_0, y_f3, z_tgs_0, y_tgs, None, tgs_conf, tgs_rcps_lam), 'by_K': {}}
    print('zero-shot', json.dumps(out['zero_shot'], default=lambda o: round(o, 3))[:600])

    for K in ks:
        rec_rows, ft_rows = [], []
        for r in draws:
            ft, cal = draw(pool, salt, K, r)
            cal_salt = cal[salt[cal]]
            # recalibration only: original models, thresholds from the calibration half
            L0 = loss_curves(sigmoid(z_all_0[:, cal_salt]).mean(0), y_all[cal_salt])
            rec_rows.append(evaluate(z_f3_0, y_f3, z_tgs_0, y_tgs, L0, tgs_conf, tgs_rcps_lam))
            # fine-tune every member on the fine-tuning half, then recalibrate
            t0 = time.time()
            ds_f3 = SaltDataset([items[i] for i in ft], 101, 101, dm.train_transform, 'signed')
            tuned = [finetune(m, ds_f3, ds_tgs_train, seed=1000 * r + K + j) for j, m in enumerate(members)]
            z_f3, z_tgs, z_cal = predict(tuned, x_f3), predict(tuned, x_tgs), predict(tuned, x_all[cal_salt])
            del tuned
            torch.cuda.empty_cache()
            L1 = loss_curves(sigmoid(z_cal).mean(0), y_all[cal_salt])
            row = evaluate(z_f3, y_f3, z_tgs, y_tgs, L1, tgs_conf, tgs_rcps_lam)
            row.update(draw=r, n_finetune=int(len(ft)), n_calibration=int(len(cal)),
                       n_calibration_salt=int(len(cal_salt)), minutes=(time.time() - t0) / 60)
            ft_rows.append(row)
            print(f"K={K} draw {r}: F3 mAP {row['f3_map']:.3f} (zero-shot {out['zero_shot']['f3_map']:.3f}), "
                  f"RCPS 0.1 missed {row['missed_salt']['0.1']['rcps_recalibrated']:.3f}, "
                  f"recal-only {rec_rows[-1]['missed_salt']['0.1']['rcps_recalibrated']:.3f}, "
                  f"TGS mAP {row['tgs_map']:.3f}, {row['minutes']:.1f} min")
        out['by_K'][str(K)] = {'finetune_recalibrate': {'draws': ft_rows, 'mean_std': summarise(ft_rows)},
                               'recalibrate_only': {'draws': rec_rows, 'mean_std': summarise(rec_rows)}}
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'tiles': TILES})
    if not args.smoke:
        write_json(out, result_file('f3_adapt', args.set))


if __name__ == '__main__':
    main()
