"""Loss-ablation table: what the training loss does to calibration, per seed.

For every checkpoint of every model set (legacy, v2_ce, v2_ce_lovasz, v2_mtl,
v2_mtl_ce), and for two inference modes (deterministic; MC-dropout mean of T
passes), compute on the test split:
  raw ECE (class-1, 15 bins), NLL, Brier, boundary-band ECE (5 px), Kaggle mAP, HD95,
  the temperature T fitted by NLL on validation (T > 1 = overconfident,
  T < 1 = underconfident), and ECE / NLL / boundary-band ECE after scaling.
Then aggregate mean and standard deviation across seeds per set and mode.
Per-checkpoint results are cached in results/ablation_runs/<member>.json (keyed by
checkpoint SHA-256), so re-running after new runs finish only evaluates new checkpoints.
"""
import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from common import (RESULTS_DIR, boundary_band, calibration_metrics, checkpoint_path, data_module,
                    enable_mc_dropout, file_sha256, head_logit, head_outputs_probabilities, load_model, logit,
                    model_set, provenance, seed_everything, sigmoid, v2_checkpoints, write_json)
from e02_calibration import apply, fit, geometry

RUNS_DIR = os.path.join(RESULTS_DIR, 'ablation_runs')
SUMMARY_KEYS = ('ece_raw_pct', 'nll_raw', 'band_ece_raw_pct', 'T', 'ece_cal_pct', 'nll_cal', 'band_ece_cal_pct',
                'kaggle_map', 'hd95_px')


@torch.no_grad()
def predict(model, loader, mc_passes, seed):
    probs = head_outputs_probabilities(model)
    seed_everything(seed)
    z_det, p_mc, masks = [], [], []
    for batch in tqdm(loader, leave=False):
        x = batch['input'].cuda()
        masks.append(batch['mask'].numpy())
        model.eval()
        z_det.append(head_logit(model(x)[0], probs).float().cpu().numpy())
        enable_mc_dropout(model)
        acc = torch.zeros_like(x[:, 0])
        for _ in range(mc_passes):
            acc += torch.sigmoid(head_logit(model(x)[0], probs).float())
        model.eval()
        p_mc.append((acc / mc_passes).cpu().numpy())
    return np.concatenate(masks).astype(np.float64), np.concatenate(z_det), np.concatenate(p_mc)


def evaluate_member(name, dm, mc_passes, seed, band_test):
    model = load_model(name)
    yv, zv_det, pv_mc = predict(model, dm.val_dataloader(), mc_passes, seed)
    yt, zt_det, pt_mc = predict(model, dm.test_dataloader(), mc_passes, seed)
    del model
    torch.cuda.empty_cache()
    rng = np.random.default_rng(seed)
    out = {}
    for mode, (zv, zt) in {'deterministic': (zv_det, zt_det),
                           'mc_dropout': (logit(pv_mc), logit(pt_mc))}.items():
        pv, pt = sigmoid(zv.astype(np.float64)), sigmoid(zt.astype(np.float64))
        raw = calibration_metrics(pt.ravel(), yt.ravel(), band_test.ravel())
        theta, _ = fit('temperature', zv.ravel().astype(np.float64), pv.ravel(), yv.ravel(), 3, rng)
        q = apply('temperature', theta, zt.ravel().astype(np.float64), pt.ravel())
        cal = calibration_metrics(q, yt.ravel(), band_test.ravel())
        g = geometry(pt, yt)
        out[mode] = {'ece_raw_pct': raw['ece_class1_pct'], 'nll_raw': raw['nll'], 'brier_raw': raw['brier'],
                     'band_ece_raw_pct': raw['boundary_band_ece_pct'], 'T': float(theta[0]),
                     'ece_cal_pct': cal['ece_class1_pct'], 'nll_cal': cal['nll'],
                     'band_ece_cal_pct': cal['boundary_band_ece_pct'],
                     'kaggle_map': g['kaggle_map_iou50_95'], 'hd95_px': g['hd95_px_both_nonempty']}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', nargs='*', default=None,
                    help='default: legacy plus every v2 variant with finished runs')
    ap.add_argument('--mc-passes', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    sets = args.sets
    if sets is None:
        variants = sorted({k.rsplit('_seed', 1)[0] for k in v2_checkpoints()})
        sets = ['legacy'] + [f'v2_{v}' for v in variants]
    os.makedirs(RUNS_DIR, exist_ok=True)
    dm = data_module(batch_size=16)
    band_test = np.stack([boundary_band(b['mask'][i].numpy()) for b in dm.test_dataloader()
                          for i in range(len(b['mask']))])

    table = {}
    for set_name in sets:
        per_seed = {}
        for name in model_set(set_name):
            sha = file_sha256(checkpoint_path(name))
            path = os.path.join(RUNS_DIR, f'{name}.json')
            if os.path.exists(path):
                with open(path) as f:
                    rec = json.load(f)
                if rec.get('checkpoint_sha256') == sha and rec.get('mc_passes') == args.mc_passes:
                    per_seed[name] = rec['metrics']
                    continue
            print(f'evaluating {set_name}/{name}')
            metrics = evaluate_member(name, dm, args.mc_passes, args.seed, band_test)
            with open(path, 'w') as f:
                json.dump({'checkpoint_sha256': sha, 'mc_passes': args.mc_passes, 'metrics': metrics}, f, indent=2)
            per_seed[name] = metrics
        summary = {}
        for mode in ('deterministic', 'mc_dropout'):
            summary[mode] = {}
            for k in SUMMARY_KEYS:
                v = np.array([per_seed[n][mode][k] for n in per_seed], dtype=float)
                summary[mode][k] = {'mean': float(v.mean()), 'std': float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                    'n': int(len(v))}
        table[set_name] = {'members': list(per_seed), 'per_seed': per_seed, 'summary': summary}

    lines = ['# Loss ablation (test split, mean ± std over seeds)', '',
             'T > 1: overconfident before scaling; T < 1: underconfident. T fitted by NLL on validation.', '',
             '| Model set | Inference | n | raw ECE % | raw NLL | raw band ECE % | T | ECE % after TS '
             '| NLL after TS | band ECE % after TS | Kaggle mAP | HD95 px |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    fmt = {'ece_raw_pct': 2, 'nll_raw': 3, 'band_ece_raw_pct': 1, 'T': 2, 'ece_cal_pct': 2, 'nll_cal': 3,
           'band_ece_cal_pct': 1, 'kaggle_map': 3, 'hd95_px': 1}
    for set_name, rec in table.items():
        for mode, s in rec['summary'].items():
            cells = [f"{s[k]['mean']:.{fmt[k]}f} ± {s[k]['std']:.{fmt[k]}f}" for k in SUMMARY_KEYS]
            lines.append(f"| {set_name} | {mode} | {s['T']['n']} | " + ' | '.join(cells) + ' |')
    with open(os.path.join(RESULTS_DIR, 'ablation_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    write_json({'definitions': __doc__, 'sets': table,
                'provenance': provenance(__file__, args.seed, {'mc_passes': args.mc_passes})}, 'ablation.json')


if __name__ == '__main__':
    main()
