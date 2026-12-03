"""Cache per-pixel predictions for the validation and test splits.

Writes <cache>/<split>_*.npy (cache = results/cache for --set legacy,
results/cache/<set> otherwise) so every downstream metric, table and figure is
computed from one stored set of predictions:
  mask             uint8  (N, H, W)      ground truth
  z_det_<member>   float16 (N, H, W)     deterministic head logit, per ensemble member
  z_mc             float16 (N, T, H, W)  MC-dropout logits, primary (first) member
  sdm_det          float16 (N, H, W)     deterministic DTM-head output (tanh range), primary
  sdm_mc_mean      float16 (N, H, W)     MC mean of the DTM-head output, primary
plus members.json (ordered member names; the first is the primary model).
"""
import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from common import (cache_dir, checkpoint_path, data_module, enable_mc_dropout, file_sha256, head_logit,
                    head_outputs_probabilities, load_model, model_set, provenance, result_file,
                    seed_everything, write_json)


@torch.no_grad()
def run_split(loader, models, mc_passes, seed):
    seed_everything(seed)
    primary = next(iter(models))
    out = {'mask': [], 'sdm_det': [], 'sdm_mc_mean': [], 'z_mc': []}
    out.update({f'z_det_{k}': [] for k in models})
    for batch in tqdm(loader):
        x = batch['input'].cuda()
        out['mask'].append(batch['mask'].numpy().astype(np.uint8))
        for name, model in models.items():
            model.eval()
            masks, _, sdm, _, _ = model(x)
            out[f'z_det_{name}'].append(
                head_logit(masks, head_outputs_probabilities(model)).cpu().numpy().astype(np.float16))
            if name == primary:
                out['sdm_det'].append(sdm[:, 0].cpu().numpy().astype(np.float16))
        base = models[primary]
        enable_mc_dropout(base)
        zs, sdms = [], []
        for _ in range(mc_passes):
            masks, _, sdm, _, _ = base(x)
            zs.append(head_logit(masks, head_outputs_probabilities(base)).cpu().numpy().astype(np.float16))
            sdms.append(sdm[:, 0].float().cpu().numpy())
        base.eval()
        out['z_mc'].append(np.stack(zs, axis=1))
        out['sdm_mc_mean'].append(np.mean(sdms, axis=0).astype(np.float16))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='legacy', help="'legacy' or 'v2_<variant>', e.g. v2_mtl")
    ap.add_argument('--mc-passes', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--splits', default='val,test',
                    help="comma-separated: val, test, calibration (clean protocol's calibration part)")
    ap.add_argument('--keys', default=None,
                    help='comma-separated array names to write (default all); existing files are never '
                         'overwritten when --keys is given')
    ap.add_argument('--manifest-name', default='cache_manifest', help='result file base name')
    args = ap.parse_args()
    keys = None if args.keys is None else set(args.keys.split(','))

    members = model_set(args.set)
    out_dir = cache_dir(args.set)
    os.makedirs(out_dir, exist_ok=True)
    dm = data_module(batch_size=16)
    models = {name: load_model(name) for name in members}
    make = {'val': lambda: dm.val_dataloader(num_workers=0), 'test': lambda: dm.test_dataloader(num_workers=0),
            'calibration': lambda: dm.calib_dataloader(num_workers=0)}
    loaders = {s: make[s]() for s in args.splits.split(',')}

    manifest = {'set': args.set, 'members': members, 'primary': members[0], 'splits': {}}
    for split, loader in loaders.items():
        arrays = run_split(loader, models, args.mc_passes, args.seed)
        if keys is not None:
            ref = os.path.join(out_dir, f'{split}_mask.npy')
            if os.path.exists(ref):     # same images in the same order as the existing cache
                assert np.array_equal(np.load(ref), arrays['mask']), f'{split}: mask order differs from cache'
            arrays = {k: v for k, v in arrays.items() if k in keys}
            for k in arrays:
                assert not os.path.exists(os.path.join(out_dir, f'{split}_{k}.npy')), f'{split}_{k} exists'
        for key, arr in arrays.items():
            np.save(os.path.join(out_dir, f'{split}_{key}.npy'), arr)
        manifest['splits'][split] = {k: list(v.shape) for k, v in arrays.items()}
        print(split, manifest['splits'][split])
    if keys is None:
        with open(os.path.join(out_dir, 'members.json'), 'w') as f:
            json.dump(members, f)

    manifest['provenance'] = provenance(__file__, args.seed, {
        'mc_passes': args.mc_passes,
        'checkpoints': {k: {'path': os.path.basename(checkpoint_path(k)), 'sha256': file_sha256(checkpoint_path(k))}
                        for k in members},
    })
    manifest['splits_requested'], manifest['keys'] = args.splits, args.keys
    write_json(manifest, result_file(args.manifest_name, args.set))


if __name__ == '__main__':
    main()
