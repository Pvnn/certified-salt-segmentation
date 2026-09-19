import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import minimize_scalar

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule


# CONFIGURATION
CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
NUM_BINS = 10
SUBSAMPLE_PCT = 0.05  # 5% of pixels to fit in RAM easily

def expected_calibration_error(y_true, y_prob, num_bins=10):
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    accs, confs = [], []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = np.logical_and(y_prob > bin_lower, y_prob <= bin_upper)
        prob_in_bin = in_bin.mean()
        
        if prob_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prob_in_bin
            accs.append(accuracy_in_bin)
            confs.append(avg_confidence_in_bin)
        else:
            accs.append(np.nan)
            confs.append(np.nan)
            
    return ece, accs, confs

from src.utils.logger import setup_logging

def main():
    setup_logging(os.path.basename(__file__).split('.')[0])
    os.makedirs('figures', exist_ok=True)
    print("="*50)
    print(" PAPER 1: TEMPERATURE SCALING OPTIMIZATION")
    print("="*50)

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Checkpoint not found at: {CHECKPOINT_PATH}")
        return

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    model = MultiTaskModule.load_from_checkpoint(CHECKPOINT_PATH, **hparams)
    model.eval()
    model.cuda()

    all_logits = []
    all_targets = []
    is_2class = False
    
    print(f"Extracting Validation Logits...")
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            masks, _, _, _, _ = model(img)
            
            # Subsample to save RAM
            flat_mask = mask.flatten()
            idx = np.random.choice(len(flat_mask), size=int(len(flat_mask)*SUBSAMPLE_PCT), replace=False)
            all_targets.extend(flat_mask[idx])
            
            if masks.shape[1] == 2:
                is_2class = True
                # Logits shape [1, 2, 128, 128] -> [2, 16384]
                flat_logits = masks.squeeze().cpu().numpy().reshape(2, -1)
                all_logits.append(flat_logits[:, idx])
            else:
                flat_logits = masks.squeeze().cpu().numpy().flatten()
                all_logits.extend(flat_logits[idx])

    all_targets = np.array(all_targets)
    if is_2class:
        # Concatenate along the pixel dimension
        all_logits = np.concatenate(all_logits, axis=1) # shape: (2, N_pixels)
    else:
        all_logits = np.array(all_logits)

    print("\nOptimizing Temperature (T)...")
    
    # Define objective function (Negative Log Likelihood / BCE)
    def nll_objective(T):
        if T < 0.05: return 1e9 # Prevent division by zero
        
        logits_t = torch.tensor(all_logits / T, dtype=torch.float32)
        targets_t = torch.tensor(all_targets, dtype=torch.float32)
        
        if is_2class:
            probs = torch.softmax(logits_t.T, dim=1)[:, 1] # Transpose to (N_pixels, 2)
        else:
            probs = torch.sigmoid(logits_t)
            
        return torch.nn.functional.binary_cross_entropy(probs, targets_t).item()

    # Find optimal T
    res = minimize_scalar(nll_objective, bounds=(0.1, 5.0), method='bounded')
    best_T = res.x
    print(f"Optimal Temperature (T) found: {best_T:.4f}")

    # Calculate Uncalibrated Probabilities (T=1.0)
    logits_unscaled = torch.tensor(all_logits)
    if is_2class:
        probs_uncal = torch.softmax(logits_unscaled.T, dim=1)[:, 1].numpy()
    else:
        probs_uncal = torch.sigmoid(logits_unscaled).numpy()
        
    # Calculate Calibrated Probabilities (T = best_T)
    logits_scaled = torch.tensor(all_logits / best_T)
    if is_2class:
        probs_cal = torch.softmax(logits_scaled.T, dim=1)[:, 1].numpy()
    else:
        probs_cal = torch.sigmoid(logits_scaled).numpy()

    ece_uncal, acc_uncal, conf_uncal = expected_calibration_error(all_targets, probs_uncal, NUM_BINS)
    ece_cal, acc_cal, conf_cal = expected_calibration_error(all_targets, probs_cal, NUM_BINS)
    
    print(f"\nRESULTS:")
    print(f"Uncalibrated ECE (T=1.0): {ece_uncal:.4f}")
    print(f"Calibrated ECE (T={best_T:.4f}):   {ece_cal:.4f}")
    print(f"Calibration Improvement:    {((ece_uncal - ece_cal)/ece_uncal)*100:.1f}% reduction in error!")

    # Plot Reliability Diagram
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], 'k--', label="Perfect Calibration")
    
    plt.plot([c for c in conf_uncal if not np.isnan(c)], 
             [acc_uncal[i] for i, c in enumerate(conf_uncal) if not np.isnan(c)], 
             's-', color='red', linewidth=2, label=f"Uncalibrated (ECE: {ece_uncal:.4f})")
             
    plt.plot([c for c in conf_cal if not np.isnan(c)], 
             [acc_cal[i] for i, c in enumerate(conf_cal) if not np.isnan(c)], 
             'o-', color='green', linewidth=2, label=f"Temperature Scaled (ECE: {ece_cal:.4f})")
             
    plt.xlabel('Mean Predicted Confidence', fontsize=12)
    plt.ylabel('True Pixel Accuracy', fontsize=12)
    plt.title('Reliability Diagram: Standard vs Temperature Scaled', fontsize=14)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.savefig('figures/Fig_Temperature_Scaling.png', dpi=300, bbox_inches='tight')
    print("\nSaved Fig_Temperature_Scaling.png")

if __name__ == '__main__':
    main()
