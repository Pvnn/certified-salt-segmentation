import os
import torch
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule

from src.utils.logger import setup_logging

def main():
    setup_logging(os.path.basename(__file__).split('.')[0])
    print("="*50)
    print(" BASELINE TRAINING (mit_b0)")
    print("="*50)

    # Configuration
    data_dir = 'data'
    config_path = 'src/config/saltformer_mtl.yaml'
    
    if not os.path.exists(os.path.join(data_dir, 'train.csv')):
        print(f"CRITICAL: Dataset not found in {data_dir}. Please extract the TGS dataset there.")
        return

    # Load Hyperparameters
    with open(config_path) as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    # Force configurations for local execution & Paper 1 baseline
    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['optimizer_hparams']['lr'] = 0.0005
    # For baseline calibration comparison, we explicitly use BCE, not Tversky.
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
        filename='mit_b0-baseline-{epoch:02d}-{val_mAP:.4f}',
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

    logger = TensorBoardLogger('logs/', name='mit_b0_baseline')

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
    print("Starting training...")
    trainer.fit(model, datamodule=dm)
    print(f"Training complete. Best checkpoint saved to: {checkpoint_callback.best_model_path}")

if __name__ == '__main__':
    main()
