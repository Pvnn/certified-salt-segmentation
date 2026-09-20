import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"

def calc_entropy(p):
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

def sparsification_curve(errors, uncertainties, fractions):
    sorted_indices = np.argsort(uncertainties)[::-1]
    
    curve = []
    for f in fractions:
        drop_count = int(f * len(errors))
        if drop_count == len(errors):
            curve.append(0)
        else:
            remaining_errors = errors[sorted_indices[drop_count:]]
            curve.append(np.mean(remaining_errors))
            
    return np.array(curve)

def main():
    os.makedirs('figures', exist_ok=True)
    print("="*50)
    print(" PAPER 1: AUSE BASELINE COMPARISON")
    print("="*50)

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    model = MultiTaskModule.load_from_checkpoint(CHECKPOINT_PATH, **hparams)
    
    # We will do inference twice: once uncalibrated (no dropout), once with MC Dropout
    all_targets = []
    
    all_probs_baseline = []
    all_uncert_baseline = []
    
    all_probs_mc = []
    all_uncert_mc = []

    print("Extracting Predictions...")
    
    for i, batch in enumerate(tqdm(val_loader, total=100)):
        if i >= 100: break # Use 100 images for speed
        
        img = batch['input'].cuda()
        mask = batch['mask'].squeeze().numpy().flatten()
        all_targets.extend(mask)
        
        # 1. Baseline Inference (No Dropout)
        model.eval()
        with torch.no_grad():
            masks_b, _, _, _, _ = model(img)
            p_b = torch.softmax(masks_b, dim=1)[:, 1].squeeze().cpu().numpy().flatten()
            
            all_probs_baseline.extend(p_b)
            all_uncert_baseline.extend(calc_entropy(p_b))
            
        # 2. MC Dropout Inference
        model.eval()
        for m in model.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()
                
        mc_preds = []
        with torch.no_grad():
            for _ in range(20):
                masks_mc, _, _, _, _ = model(img)
                p_mc = torch.softmax(masks_mc, dim=1)[:, 1].squeeze().cpu().numpy().flatten()
                mc_preds.append(p_mc)
                
        mean_p_mc = np.mean(mc_preds, axis=0)
        total_entropy = calc_entropy(mean_p_mc)
        aleatoric = np.mean([calc_entropy(p) for p in mc_preds], axis=0)
        epistemic = total_entropy - aleatoric
        
        all_probs_mc.extend(mean_p_mc)
        all_uncert_mc.extend(epistemic)

    all_targets = np.array(all_targets)
    all_probs_baseline = np.array(all_probs_baseline)
    all_uncert_baseline = np.array(all_uncert_baseline)
    all_probs_mc = np.array(all_probs_mc)
    all_uncert_mc = np.array(all_uncert_mc)
    
    # Calculate Pixel-wise Error (Absolute difference)
    error_baseline = np.abs(all_targets - np.round(all_probs_baseline))
    error_mc = np.abs(all_targets - np.round(all_probs_mc))
    
    fractions = np.linspace(0, 1.0, 50)
    
    print("Calculating Sparsification Curves...")
    # Baseline Model curves
    curve_baseline_uncert = sparsification_curve(error_baseline, all_uncert_baseline, fractions)
    curve_baseline_oracle = sparsification_curve(error_baseline, error_baseline, fractions)
    
    # MC Dropout curves
    curve_mc_uncert = sparsification_curve(error_mc, all_uncert_mc, fractions)
    curve_mc_oracle = sparsification_curve(error_mc, error_mc, fractions)
    
    # Calculate AUSE
    ause_baseline = np.trapezoid(curve_baseline_uncert - curve_baseline_oracle, fractions)
    ause_mc = np.trapezoid(curve_mc_uncert - curve_mc_oracle, fractions)
    
    print(f"\nRESULTS:")
    print(f"Baseline AUSE (No UQ): {ause_baseline:.4f}")
    print(f"MC Dropout AUSE:       {ause_mc:.4f}")

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(fractions, curve_baseline_uncert, 'r--', label=f'Baseline Softmax Entropy (AUSE: {ause_baseline:.4f})')
    plt.plot(fractions, curve_mc_uncert, 'b-', linewidth=2, label=f'MC Dropout Epistemic (AUSE: {ause_mc:.4f})')
    plt.plot(fractions, curve_mc_oracle, 'k:', linewidth=2, label='Optimal Oracle')
    
    plt.xlabel('Fraction of Uncertain Pixels Removed')
    plt.ylabel('Remaining Segmentation Error (MAE)')
    plt.title('Sparsification Error: Baseline vs MC Dropout')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    save_path = 'figures/Fig_AUSE_Baseline_Comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved {save_path}")

if __name__ == '__main__':
    main()

