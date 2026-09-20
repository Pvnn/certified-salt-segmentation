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

CKPT_BASELINE = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"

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
    torch.manual_seed(42)
    np.random.seed(42)
    os.makedirs('figures', exist_ok=True)
    print("="*50)
    print(" PAPER 1: MC DROPOUT (T) ABLATION STUDY (FULL EVAL)")
    print("="*50)

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    model = MultiTaskModule.load_from_checkpoint(CKPT_BASELINE, **hparams).cuda()
    
    T_VALUES = [5, 10, 15, 20, 30, 40, 50]
    MAX_T = max(T_VALUES)
    
    all_targets = []
    # Store all 50 passes for each image to avoid re-running inference
    all_mc_passes = [] # Shape will be [100 images, MAX_T, N_pixels]

    print(f"Extracting {MAX_T} MC Dropout passes per image...")
    
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()
            
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=len(val_loader))):
            
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().cpu().numpy().flatten()
            all_targets.extend(mask)
            
            passes_for_img = []
            for _ in range(MAX_T):
                masks, _, _, _, _ = model(img)
                p = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy().flatten()
                passes_for_img.append(p)
            
            all_mc_passes.append(passes_for_img)

    all_targets = np.array(all_targets)
    fractions = np.linspace(0, 1.0, 50)
    
    ause_scores = []
    
    print("\nCalculating AUSE for different T values...")
    for T in T_VALUES:
        all_probs_t = []
        all_uncert_t = []
        
        # Calculate uncertainty using only the first T passes
        for passes_for_img in all_mc_passes:
            subset_passes = passes_for_img[:T]
            
            mean_p = np.mean(subset_passes, axis=0)
            total_entropy = calc_entropy(mean_p)
            aleatoric = np.mean([calc_entropy(p) for p in subset_passes], axis=0)
            epistemic = total_entropy - aleatoric
            
            all_probs_t.extend(mean_p)
            all_uncert_t.extend(epistemic)
            
        all_probs_t = np.array(all_probs_t)
        all_uncert_t = np.array(all_uncert_t)
        
        error_t = np.abs(all_targets - np.round(all_probs_t))
        
        curve_uncert = sparsification_curve(error_t, all_uncert_t, fractions)
        curve_oracle = sparsification_curve(error_t, error_t, fractions)
        
        ause = np.trapezoid(curve_uncert - curve_oracle, fractions)
        ause_scores.append(ause)
        print(f"T = {T:2d} | AUSE = {ause:.4f}")

    # Plot the Elbow Curve
    plt.figure(figsize=(8, 6))
    plt.plot(T_VALUES, ause_scores, 'bo-', linewidth=2.5, markersize=8)
    
    # Dynamically highlight the true Empirical Optimum (Minimum AUSE)
    best_idx = np.argmin(ause_scores)
    best_T = T_VALUES[best_idx]
    best_ause = ause_scores[best_idx]
    
    plt.plot(best_T, best_ause, 'ro', markersize=12, label=f"Empirical Optimum (T={best_T})")
    
    plt.xlabel('Number of MC Dropout Forward Passes (T)', fontsize=12)
    plt.ylabel('Area Under Sparsification Error (AUSE)', fontsize=12)
    plt.title('MC Dropout Ablation: AUSE vs. Compute Cost', fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    
    save_path = 'figures/Fig_MCDropout_Ablation.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved {save_path}")

if __name__ == '__main__':
    main()
