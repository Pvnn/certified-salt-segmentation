"""Train a v2 model (raw-logit heads, explicit head dropout) for the loss ablation.

Examples:
  python scripts/train.py --variant mtl --seed 0
  python scripts/train.py --variant ce --seed 1
  python scripts/train.py --variant mtl --seed 0 --smoke   # 1 epoch, 5 batches, no checkpoint kept
  python scripts/train.py --variant mtl --seed 0 --recipe long   # recorded as variant 'mtl_long'

Recipes:
  base  max 50 epochs, plateau scheduler on the training loss (the runs so far)
  long  max 80 epochs, plateau scheduler on val_mAP (mode max); same early stopping.
        The run is recorded as '<variant>_long' so it forms its own model set (v2_<variant>_long).

Variants (mask loss x auxiliary tasks):
  ce         BCE/CE on the mask only
  ce_lovasz  CE + 0.5 * symmetric Lovasz hinge on the mask only
  mtl        ce_lovasz + deep supervision, edge and DTM heads under AWL
  mtl_ce     CE + deep supervision, edge and DTM heads under AWL
  mtl_cnaug  mtl + coherent-noise augmentation (p = 0.3; src/transforms/unet_transforms.py CoherentNoise)
  mtl_svls   mtl with spatially varying label smoothing on the CE term (3x3 Gaussian, sigma 1;
             src/mt_module.py svls_targets), framework item F5

Selection protocol is unchanged from the legacy runs: same 3240/360/400 split
(random_state=42), early stopping and checkpoint selection on val_mAP.

Clean protocol (opt-in, --split clean, equivalently SALT_SPLIT=clean): disjoint train 3000 /
model-selection 300 / calibration 300 / test 400 parts, stratified by salt coverage
(src/datasets/salt_data_module.py CLEAN_SPLIT). Early stopping, the LR plateau scheduler and
checkpointing see only the model-selection part (it is the validation loader); calibration
and test are never touched by training. The run is recorded as '<variant>[_long]_clean', so
it forms its own model set, e.g. v2_mtl_cnaug_long_clean:
  python scripts/train.py --variant mtl_cnaug --seed 0 --recipe long --split clean
Each run writes results/train_runs/<variant>_seed<seed>.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root

import argparse
import json
import os
import shutil
import time

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging

VARIANTS = {
    'ce': {'mask_loss': 'ce', 'aux_tasks': False},
    'ce_lovasz': {'mask_loss': 'ce_lovasz', 'aux_tasks': False},
    'mtl': {'mask_loss': 'ce_lovasz', 'aux_tasks': True},
    'mtl_ce': {'mask_loss': 'ce', 'aux_tasks': True},
    'mtl_cnaug': {'mask_loss': 'ce_lovasz', 'aux_tasks': True},
    'mtl_svls': {'mask_loss': 'ce_lovasz', 'aux_tasks': True, 'label_smoothing': 'svls', 'svls_sigma': 1.0},
}
# data-pipeline overrides per variant (merged into data_hparams from the config)
DATA_OVERRIDES = {
    'mtl_cnaug': {'coherent_noise_aug': 0.3},
}


def git_commit():
    import subprocess
    run = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()
    return {'commit': run('rev-parse', 'HEAD'), 'dirty': bool(run('status', '--porcelain'))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=sorted(VARIANTS), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--max-epochs', type=int, default=None, help='default: 50 (base) or 80 (long)')
    parser.add_argument('--recipe', choices=['base', 'long'], default='base')
    parser.add_argument('--config', default='src/config/saltformer_mtl_v2.yaml')
    parser.add_argument('--smoke', action='store_true', help='1 epoch, 5 train/val batches, checkpoint discarded')
    parser.add_argument('--split', choices=['default', 'clean'], default=None,
                        help="data split protocol; default: environment variable SALT_SPLIT, else 'default'")
    args = parser.parse_args()
    if args.max_epochs is None:
        args.max_epochs = 80 if args.recipe == 'long' else 50

    if args.split is None:
        args.split = os.environ.get('SALT_SPLIT', 'default') or 'default'
    os.environ['SALT_SPLIT'] = args.split          # any SaltDataModule built in this process agrees
    run_variant = args.variant + ('_long' if args.recipe == 'long' else '') + ('_clean' if args.split == 'clean' else '')
    tag = f'{run_variant}_seed{args.seed}' + ('_smoke' if args.smoke else '')
    pl.seed_everything(args.seed, workers=True)
    setup_logging(f'train_{tag}')

    with open(args.config) as f:
        hparams = yaml.safe_load(f)
    hparams['loss_hparams'].update(VARIANTS[args.variant])
    data_hparams = {**hparams.pop('data_hparams', {}), **DATA_OVERRIDES.get(args.variant, {})}
    if args.recipe == 'long':
        hparams['lr_scheduler_hparams'].update(lr_scheduler_monitor='val_mAP', lr_scheduler_mode='max')

    dm = SaltDataModule(data_dir='data', splits=[0.8, 0.1, 0.1], stratify=None, batch_size=16,
                        split_protocol=args.split, **data_hparams)
    model = MultiTaskModule(**hparams)

    ckpt_dir = os.path.join('checkpoints', 'v2_smoke' if args.smoke else 'v2')
    checkpoint = ModelCheckpoint(dirpath=ckpt_dir, filename=f'{tag}-{{epoch:02d}}-{{val_mAP:.4f}}',
                                 monitor='val_mAP', mode='max', save_top_k=1)
    early_stop = EarlyStopping(monitor='val_mAP', min_delta=0.001, patience=10, mode='max', verbose=True)
    trainer = pl.Trainer(
        max_epochs=1 if args.smoke else args.max_epochs,
        limit_train_batches=5 if args.smoke else 1.0,
        limit_val_batches=5 if args.smoke else 1.0,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        precision='16-mixed' if torch.cuda.is_available() else '32-true',
        logger=TensorBoardLogger('logs/', name=f'v2_{tag}'),
        callbacks=[checkpoint, early_stop],
        log_every_n_steps=5 if args.smoke else 10,
    )

    t0 = time.time()
    trainer.fit(model, datamodule=dm)
    record = {
        'variant': run_variant,
        'base_variant': args.variant,
        'recipe': args.recipe,
        'max_epochs': args.max_epochs,
        'lr_scheduler_hparams': hparams['lr_scheduler_hparams'],
        'seed': args.seed,
        'loss_hparams': hparams['loss_hparams'],
        'model_hparams': hparams['model_hparams'],
        'data_hparams': data_hparams,
        'best_checkpoint': checkpoint.best_model_path,
        'best_val_mAP': float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else None,
        'epochs_run': trainer.current_epoch,
        'stopped_early': early_stop.stopped_epoch > 0,
        'wall_clock_min': (time.time() - t0) / 60,
        'git': git_commit(),
        'config_file': args.config,
        'smoke': args.smoke,
        'split': args.split,
        'split_sizes': [len(d) for d in dm.datasets],
    }
    if args.split == 'clean':
        from src.datasets.salt_data_module import CLEAN_SPLIT
        record['clean_split'] = {**CLEAN_SPLIT, 'coverage_class_counts': dm.split_coverage_counts,
                                 'parts_order': 'datasets = [train, model_selection, test, calibration]'}
    print(json.dumps(record, indent=2))
    if args.smoke:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        return
    os.makedirs(os.path.join('results', 'train_runs'), exist_ok=True)
    with open(os.path.join('results', 'train_runs', f'{tag}.json'), 'w') as f:
        json.dump(record, f, indent=2)


if __name__ == '__main__':
    main()
