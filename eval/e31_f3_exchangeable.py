"""Exchangeable re-certification on F3 (framework item F10b). GPU, about 1 h.

Design fixed before any result. Tests why F10's recalibrated
RCPS threshold fails at K = 304: the calibration half comes from the F3 training volume,
the evaluation from the test1 + test2 volumes.
  fine-tune     exactly as e28 (same draw function, seeds and fine-tuning half), K = 100, 304,
                draws 0, 1, 2
  calibration   same number of salt tiles as e28's calibration half (32 / 97), from
                (a) 'train_volume': e28's calibration half (fixed)
                (b) 'eval_volumes': a random subset of the salt tiles of test1 + test2
  splits        R = 200 per draw; the remaining evaluation-volume salt tiles of each split are
                the held-out set for both (a) and (b) (paired)
  models        fine-tuned ensemble, and the zero-shot ensemble (recalibration only)
  reported      per K, draw, model and source: mean over splits of held-out missed salt at the
                RCPS and CRC thresholds (alpha 0.05, 0.10, 0.20), mean threshold, share of
                splits with held-out missed salt > alpha
Scores at 128 x 128 as in every other table.
"""
import argparse
import json
import time

import numpy as np
import torch

import e28_f3_adapt as e28
from common import data_module, load_model, cached_members, provenance, result_file, seed_everything, sigmoid, write_json
from e14_conformal import crc_lambda, loss_curves, rcps_lambda
from e21_f3_zero_shot import TILES
from src.datasets.salt_dataset import SaltDataset

KS = (100, 304)
R = 200


def recert(L_all, ev_salt_pos, cal_train_pos, n_cal, rng):
    """L_all: loss curves of every salt tile of interest, indexed by position. Returns per-source summaries."""
    res = {s: {str(a): {m: {'missed': [], 'thr': []} for m in ('rcps', 'crc')} for a in e28.ALPHAS}
           for s in ('train_volume', 'eval_volumes')}
    for _ in range(R):
        perm = rng.permutation(ev_salt_pos)
        cal_ev, held = perm[:n_cal], perm[n_cal:]
        for src, cal in (('train_volume', cal_train_pos), ('eval_volumes', cal_ev)):
            for a in e28.ALPHAS:
                for m, chooser in (('rcps', rcps_lambda), ('crc', crc_lambda)):
                    lam = chooser(L_all[cal], a)
                    d = res[src][str(a)][m]
                    d['missed'].append(float(L_all[held][:, e28.idx(lam)].mean()))
                    d['thr'].append(float(1 - lam))
    out = {}
    for src, by_a in res.items():
        out[src] = {}
        for a, by_m in by_a.items():
            out[src][a] = {m: {'mean_missed': float(np.mean(d['missed'])), 'std_missed': float(np.std(d['missed'])),
                               'share_splits_above_alpha': float(np.mean(np.array(d['missed']) > float(a))),
                               'mean_threshold': float(np.mean(d['thr'])), 'min_threshold': float(np.min(d['thr']))}
                           for m, d in by_m.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='v2_mtl_long')
    ap.add_argument('--smoke', action='store_true', help='K = 100, one draw, 5 steps, R = 5, no output file')
    args = ap.parse_args()
    global R
    ks, draws = (KS[:1], e28.DRAWS[:1]) if args.smoke else (KS, e28.DRAWS)
    if args.smoke:
        e28.STEPS, R = 5, 5
    seed_everything(0)
    members = cached_members(args.set)

    dm = data_module(batch_size=16)
    ds_tgs_train = SaltDataset(dm.datasets[0], 101, 101, dm.train_transform, 'signed')
    items, vol, salt = e28.f3_items()
    pool = np.flatnonzero(vol == 'train')
    ev_salt = np.flatnonzero((vol != 'train') & salt)
    x_all, y_all = e28.stack(SaltDataset(items, 101, 101, dm.valid_transform))

    base = [load_model(m) for m in members]
    z0 = e28.predict(base, x_all)
    del base
    torch.cuda.empty_cache()

    out = {'set': args.set, 'members': members, 'R': R, 'steps': e28.STEPS, 'n_eval_salt': int(len(ev_salt)),
           'by_K': {}}
    for K in ks:
        rows = []
        for r in draws:
            ft, cal = e28.draw(pool, salt, K, r)
            cal_salt = cal[salt[cal]]
            n_cal = len(cal_salt)
            keep = np.concatenate([cal_salt, ev_salt])          # global tile indices with salt
            pos_cal, pos_ev = np.arange(n_cal), np.arange(n_cal, len(keep))
            t0 = time.time()
            ds_f3 = SaltDataset([items[i] for i in ft], 101, 101, dm.train_transform, 'signed')
            tuned = [e28.finetune(m, ds_f3, ds_tgs_train, seed=1000 * r + K + j) for j, m in enumerate(members)]
            z1 = e28.predict(tuned, x_all[keep])
            del tuned
            torch.cuda.empty_cache()
            row = {'draw': r, 'n_calibration_salt': int(n_cal), 'n_heldout_salt': int(len(ev_salt) - n_cal)}
            for name, z in (('finetuned', z1), ('zero_shot', z0[:, keep])):
                L_all = loss_curves(sigmoid(z).mean(0), y_all[keep])
                row[name] = recert(L_all, pos_ev, pos_cal, n_cal, np.random.default_rng([r, K, 7]))
            row['minutes'] = (time.time() - t0) / 60
            rows.append(row)
            f = row['finetuned']
            print(f"K={K} draw {r} (cal {n_cal} salt tiles): RCPS 0.1 held-out missed "
                  f"train-vol {f['train_volume']['0.1']['rcps']['mean_missed']:.3f} "
                  f"(thr {f['train_volume']['0.1']['rcps']['mean_threshold']:.3f}), "
                  f"eval-vol {f['eval_volumes']['0.1']['rcps']['mean_missed']:.3f} "
                  f"(thr {f['eval_volumes']['0.1']['rcps']['mean_threshold']:.3f}, "
                  f"> alpha in {f['eval_volumes']['0.1']['rcps']['share_splits_above_alpha']:.2f}); "
                  f"zero-shot eval-vol {row['zero_shot']['eval_volumes']['0.1']['rcps']['mean_missed']:.3f} "
                  f"(thr {row['zero_shot']['eval_volumes']['0.1']['rcps']['mean_threshold']:.3f}); "
                  f"{row['minutes']:.1f} min", flush=True)
        out['by_K'][str(K)] = rows
    out['definitions'] = __doc__
    out['provenance'] = provenance(__file__, 0, {'tiles': TILES, 'R': R})
    if not args.smoke:
        write_json(out, result_file('f3_exchangeable', args.set))


if __name__ == '__main__':
    main()
