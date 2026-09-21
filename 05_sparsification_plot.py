import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import auc

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
MC_SAMPLES = 30
NUM_IMAGES = 100  # Subset to save RAM/time but enough for statistical significance

def calc_entropy(p):
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    p_bg = 1.0 - p
    return -(p * np.log2(p) + p_bg * np.log2(p_bg))

def main():
    setup_logging('05_sparsification')
    print("="*50)
    print(" PAPER 1: QUANTITATIVE UQ (Sparsification / AUSE)")
    print("="*50)
    os.makedirs('figures', exist_ok=True)

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    model = MultiTaskModule.load_from_checkpoint(CHECKPOINT_PATH, **hparams)
    model.eval()
    
    # Enable dropout
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()
            
    model.cuda()

    all_entropy = []
    all_errors = []
    
    print(f"Running MC Dropout (N={MC_SAMPLES}) on {NUM_IMAGES} Validation images...")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=NUM_IMAGES)):
            if i >= NUM_IMAGES: break
            
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            mc_preds_seg = []
            for _ in range(MC_SAMPLES):
                masks, _, _, _, _ = model(img)
                if masks.shape[1] == 2:
                    p_seg = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy()
                else:
                    p_seg = torch.sigmoid(masks).squeeze().cpu().numpy()
                mc_preds_seg.append(p_seg)
                
            mc_preds_seg = np.array(mc_preds_seg)
            mean_seg = np.mean(mc_preds_seg, axis=0)
            
            # Calculate Total Uncertainty (Entropy)
            entropy = calc_entropy(mean_seg)
            
            # Calculate Error (Absolute difference between prediction and ground truth)
            pred_binary = (mean_seg > 0.5).astype(np.float32)
            error = np.abs(pred_binary - mask)
            
            # Subsample 10% of pixels to prevent RAM crash during sorting
            flat_entropy = entropy.flatten()
            flat_error = error.flatten()
            idx = np.random.choice(len(flat_entropy), size=int(len(flat_entropy)*0.10), replace=False)
            
            all_entropy.extend(flat_entropy[idx])
            all_errors.extend(flat_error[idx])

    print("Calculating Sparsification Curves...")
    all_entropy = np.array(all_entropy)
    all_errors = np.array(all_errors)
    
    # 1. Model Uncertainty Sorting
    sort_idx_unc = np.argsort(-all_entropy) # Descending uncertainty
    sorted_errors_unc = all_errors[sort_idx_unc]
    
    # 2. Oracle Sorting (Perfect Uncertainty = True Error)
    sort_idx_oracle = np.argsort(-all_errors) # Descending error
    sorted_errors_oracle = all_errors[sort_idx_oracle]
    
    # Calculate cumulative mean error as we drop the top X% uncertain pixels
    fractions = np.linspace(0, 0.99, 100)
    unc_curve = []
    oracle_curve = []
    
    total_pixels = len(all_errors)
    for frac in fractions:
        drop_count = int(frac * total_pixels)
        if drop_count == total_pixels:
            unc_curve.append(0)
            oracle_curve.append(0)
            continue
            
        # Remaining pixels after dropping the most uncertain/erroneous
        rem_unc = sorted_errors_unc[drop_count:]
        rem_oracle = sorted_errors_oracle[drop_count:]
        
        unc_curve.append(np.mean(rem_unc))
        oracle_curve.append(np.mean(rem_oracle))
        
    # Calculate AUSE (Area Under Sparsification Error)
    ause = auc(fractions, unc_curve) - auc(fractions, oracle_curve)
    
    print(f"AUSE (Area Under Sparsification Error): {ause:.4f}")

    # Plotting
    plt.figure(figsize=(8, 6))
    plt.plot(fractions * 100, unc_curve, 'b-', linewidth=2.5, label='Model Uncertainty (MC Dropout)')
    plt.plot(fractions * 100, oracle_curve, 'g--', linewidth=2, label='Oracle (Perfect Uncertainty)')
    
    # Fill area between curves
    plt.fill_between(fractions * 100, unc_curve, oracle_curve, color='blue', alpha=0.1, label=f'AUSE = {ause:.4f}')
    
    plt.title('Sparsification Error Curve (Quantitative UQ)', fontsize=14)
    plt.xlabel('Percentage of Most Uncertain Pixels Removed (%)', fontsize=12)
    plt.ylabel('Error Rate on Remaining Pixels', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.7)
    
    save_path = 'figures/Fig_Sparsification_AUSE.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved {save_path}")
    print("PHASE 5 COMPLETE!")

if __name__ == '__main__':
    main()
