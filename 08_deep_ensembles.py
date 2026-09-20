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

# CHECKPOINT PATHS
CKPT_BASELINE = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
CKPT_SEED42 = r"checkpoints\mit_b0-seed42-epoch=47-val_mAP=0.8308.ckpt"
CKPT_SEED100 = r"checkpoints\mit_b0-seed100-epoch=48-val_mAP=0.8319.ckpt"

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
    print(" PAPER 1: DEEP ENSEMBLE vs MC DROPOUT UQ SHOWDOWN")
    print("="*50)

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    print("Loading Ensemble Models...")
    m1 = MultiTaskModule.load_from_checkpoint(CKPT_BASELINE, **hparams).cuda().eval()
    m2 = MultiTaskModule.load_from_checkpoint(CKPT_SEED42, **hparams).cuda().eval()
    m3 = MultiTaskModule.load_from_checkpoint(CKPT_SEED100, **hparams).cuda().eval()
    
    models = [m1, m2, m3]

    all_targets = []
    
    # Storage for Ensemble
    all_probs_ens = []
    all_uncert_ens = []
    
    # Storage for MC Dropout (using m1)
    all_probs_mc = []
    all_uncert_mc = []

    print("Extracting Predictions...")
    
    for i, batch in enumerate(tqdm(val_loader, total=100)):
        if i >= 100: break # Process 100 images for speed vs RAM trade-off
        
        img = batch['input'].cuda()
        mask = batch['mask'].squeeze().numpy().flatten()
        all_targets.extend(mask)
        
        # ---------------------------------------------------------
        # 1. DEEP ENSEMBLE INFERENCE (3 passes, 3 different models)
        # ---------------------------------------------------------
        ens_preds = []
        with torch.no_grad():
            for m in models:
                m.eval() # Ensure dropout is OFF
                masks, _, _, _, _ = m(img)
                p = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy().flatten()
                ens_preds.append(p)
                
        mean_p_ens = np.mean(ens_preds, axis=0)
        ens_total_entropy = calc_entropy(mean_p_ens)
        ens_aleatoric = np.mean([calc_entropy(p) for p in ens_preds], axis=0)
        ens_epistemic = ens_total_entropy - ens_aleatoric
        
        all_probs_ens.extend(mean_p_ens)
        all_uncert_ens.extend(ens_epistemic)
            
        # ---------------------------------------------------------
        # 2. MC DROPOUT INFERENCE (20 passes, 1 model)
        # ---------------------------------------------------------
        for m_layer in m1.modules():
            if m_layer.__class__.__name__.startswith('Dropout'):
                m_layer.train() # Turn dropout ON
                
        mc_preds = []
        with torch.no_grad():
            for _ in range(20):
                masks, _, _, _, _ = m1(img)
                p = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy().flatten()
                mc_preds.append(p)
                
        mean_p_mc = np.mean(mc_preds, axis=0)
        mc_total_entropy = calc_entropy(mean_p_mc)
        mc_aleatoric = np.mean([calc_entropy(p) for p in mc_preds], axis=0)
        mc_epistemic = mc_total_entropy - mc_aleatoric
        
        all_probs_mc.extend(mean_p_mc)
        all_uncert_mc.extend(mc_epistemic)
        
        # Turn dropout back OFF for next image
        m1.eval()

    # Convert to numpy arrays
    all_targets = np.array(all_targets)
    all_probs_ens = np.array(all_probs_ens)
    all_uncert_ens = np.array(all_uncert_ens)
    all_probs_mc = np.array(all_probs_mc)
    all_uncert_mc = np.array(all_uncert_mc)
    
    # Calculate Pixel-wise Error (Absolute difference)
    error_ens = np.abs(all_targets - np.round(all_probs_ens))
    error_mc = np.abs(all_targets - np.round(all_probs_mc))
    
    fractions = np.linspace(0, 1.0, 50)
    
    print("\nCalculating Sparsification Curves...")
    # Ensemble curves
    curve_ens_uncert = sparsification_curve(error_ens, all_uncert_ens, fractions)
    curve_ens_oracle = sparsification_curve(error_ens, error_ens, fractions)
    
    # MC Dropout curves
    curve_mc_uncert = sparsification_curve(error_mc, all_uncert_mc, fractions)
    curve_mc_oracle = sparsification_curve(error_mc, error_mc, fractions)
    
    # Calculate AUSE
    ause_ens = np.trapezoid(curve_ens_uncert - curve_ens_oracle, fractions)
    ause_mc = np.trapezoid(curve_mc_uncert - curve_mc_oracle, fractions)
    
    print(f"\nRESULTS:")
    print(f"Deep Ensemble AUSE: {ause_ens:.4f}")
    print(f"MC Dropout AUSE:    {ause_mc:.4f}")
    print(f"Difference:         {abs(ause_ens - ause_mc):.4f}")

    # Plot
    plt.figure(figsize=(10, 6))
    
    plt.plot(fractions, curve_ens_uncert, 'g-', linewidth=2.5, label=f'Deep Ensemble (AUSE: {ause_ens:.4f})')
    plt.plot(fractions, curve_mc_uncert, 'b--', linewidth=2, label=f'MC Dropout (AUSE: {ause_mc:.4f})')
    
    # Oracles (they should be nearly identical, so we plot just one to keep it clean)
    plt.plot(fractions, curve_ens_oracle, 'k:', linewidth=2, label='Oracle Curve')
    
    plt.xlabel('Fraction of Uncertain Pixels Removed')
    plt.ylabel('Remaining Segmentation Error (MAE)')
    plt.title('AUSE Benchmark: Deep Ensemble vs. MC Dropout')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    save_path = 'figures/Fig_Ensemble_vs_MCDropout.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved {save_path}")

if __name__ == '__main__':
    main()

