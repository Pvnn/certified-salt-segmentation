import os
import argparse
import torch
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, help='Random seed for ensemble training')
    args = parser.parse_args()

    # Seed everything for reproducibility
    pl.seed_everything(args.seed, workers=True)

    setup_logging(f"01b_train_ensemble_seed{args.seed}")
    print("="*50)
    print(f" ENSEMBLE TRAINING (mit_b0) - SEED {args.seed}")
    print("="*50)

    # Configuration
    data_dir = 'data'
    config_path = 'src/config/saltformer_mtl.yaml'
    
    if not os.path.exists(os.path.join(data_dir, 'train.csv')):
        print(f"CRITICAL: Dataset not found in {data_dir}.")
        return

    # Load Hyperparameters
    with open(config_path) as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    # Force configurations for local execution & Paper 1 baseline
    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['optimizer_hparams']['lr'] = 0.0005
    hparams['loss_hparams']['use_tversky'] = False 

    # Datamodule
    dm = SaltDataModule(
        data_dir=data_dir,
        splits=[0.8, 0.1, 0.1],
        stratify=None,
        batch_size=16  # Safe for RTX 4050 6GB
    )
    
    # Model
    model = MultiTaskModule(**hparams)

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints/',
        filename=f'mit_b0-seed{args.seed}-{{epoch:02d}}-{{val_mAP:.4f}}',
        monitor='val_mAP',
        mode='max',
        save_top_k=1,
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_mAP',
        min_delta=0.001,
        patience=10,
        verbose=True,
        mode='max'
    )

    logger = TensorBoardLogger('logs/', name=f'mit_b0_seed{args.seed}')

    # Trainer
    trainer = pl.Trainer(
        max_epochs=50,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        precision='16-mixed' if torch.cuda.is_available() else '32-true',
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10
    )

    # Train
    print(f"Starting training for seed {args.seed}...")
    trainer.fit(model, datamodule=dm)
    print(f"Training complete. Best checkpoint saved to: {checkpoint_callback.best_model_path}")

if __name__ == '__main__':
    main()
