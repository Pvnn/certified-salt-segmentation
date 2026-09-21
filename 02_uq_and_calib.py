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

# ONFIGURATION

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
MC_SAMPLES = 30
NUM_BINS = 10

def calc_entropy(p):
    # p is [Batch, H, W] representing probability of class 1 (Salt)
    # Add epsilon to avoid log(0)
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    p_bg = 1.0 - p
    return -(p * np.log2(p) + p_bg * np.log2(p_bg))

def expected_calibration_error(y_true, y_prob, num_bins=10):
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    accs = []
    confs = []
    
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
            
    return ece, accs, confs, bin_boundaries

def enable_dropout(model):
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

from src.utils.logger import setup_logging

def main():
    setup_logging(os.path.basename(__file__).split('.')[0])
    os.makedirs('figures', exist_ok=True)
    print("UQ DECOMPOSITION & CALIBRATION (ECE)")

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Checkpoint not found at: {CHECKPOINT_PATH}")
        return

    # Load Hyperparameters
    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    # Datamodule
    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    # Model
    model = MultiTaskModule.load_from_checkpoint(CHECKPOINT_PATH, **hparams)
    model.eval()
    enable_dropout(model) # Force dropout on for MC inference
    model.cuda()

    all_y_true = []
    all_y_prob_standard = []
    all_y_prob_fused = []
    
    print(f"Running MC Dropout (N={MC_SAMPLES}) on Validation Set...")
    
    saved_visual = False
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            mc_preds_seg = []
            mc_preds_sdm = []
            
            for _ in range(MC_SAMPLES):
                masks, edge, sdm, _, _ = model(img)
                # Apply sigmoid to convert logits to probabilities
                p_seg = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy() if masks.shape[1] == 2 else torch.sigmoid(masks).squeeze().cpu().numpy()
                p_sdm = torch.sigmoid(sdm)[:, 1].squeeze().cpu().numpy() if sdm.shape[1] == 2 else torch.sigmoid(sdm).squeeze().cpu().numpy()
                
                mc_preds_seg.append(p_seg)
                mc_preds_sdm.append(p_sdm)
                
            mc_preds_seg = np.array(mc_preds_seg) # Shape: [N, H, W]
            mc_preds_sdm = np.array(mc_preds_sdm)
            
            # Mean Probabilities
            mean_seg = np.mean(mc_preds_seg, axis=0)
            mean_sdm = np.mean(mc_preds_sdm, axis=0)
            fused_prob = 0.7 * mean_seg + 0.3 * mean_sdm
            
            # Subsample pixels to prevent Memory/RAM explosion when computing ECE over 400 images
            # 128x128 = 16k pixels. We take 10% (1.6k) random pixels per image for calibration stats
            flat_mask = mask.flatten()
            flat_seg = mean_seg.flatten()
            flat_fused = fused_prob.flatten()
            
            idx = np.random.choice(len(flat_mask), size=int(len(flat_mask)*0.10), replace=False)
            all_y_true.extend(flat_mask[idx])
            all_y_prob_standard.extend(flat_seg[idx])
            all_y_prob_fused.extend(flat_fused[idx])
            
            # Save 1 visual decomposition example (Hardcoded optimal visualization crop)
            if not saved_visual and i == 28:
                # 1. Total Uncertainty (Predictive Entropy)
                total_uq = calc_entropy(mean_seg)
                
                # 2. Aleatoric Uncertainty (Expected Entropy)
                entropies = np.array([calc_entropy(p) for p in mc_preds_seg])
                aleatoric_uq = np.mean(entropies, axis=0)
                
                # 3. Epistemic Uncertainty (Mutual Information)
                epistemic_uq = total_uq - aleatoric_uq
                
                # Normalize for visualization
                epistemic_uq = np.clip(epistemic_uq, 0, None)
                
                # Plot
                fig, axes = plt.subplots(1, 5, figsize=(20, 4))
                mean_arr = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std_arr = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                raw_img = img.squeeze().cpu().numpy().transpose(1, 2, 0)
                raw_img = (raw_img * std_arr) + mean_arr
                raw_img = (raw_img * 255).astype(np.uint8)
                
                axes[0].imshow(raw_img)
                axes[0].set_title("Seismic Crop")
                axes[1].imshow(mask, cmap='gray')
                axes[1].set_title("Ground Truth")
                axes[2].imshow(mean_seg > 0.5, cmap='gray')
                axes[2].set_title("MC Mean Prediction")
                
                im3 = axes[3].imshow(aleatoric_uq, cmap='inferno')
                axes[3].set_title("Aleatoric (Data Noise)")
                plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
                
                im4 = axes[4].imshow(epistemic_uq, cmap='viridis')
                axes[4].set_title("Epistemic (Model Ignorance)")
                plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)
                
                for ax in axes: ax.axis('off')
                plt.tight_layout()
                plt.savefig('figures/Fig_UQ_Decomposition.png', dpi=300, bbox_inches='tight')
                plt.close()
                saved_visual = True

    # Calibration Calculation
    print("Calculating Expected Calibration Error (ECE)...")
    all_y_true = np.array(all_y_true)
    all_y_prob_standard = np.array(all_y_prob_standard)
    all_y_prob_fused = np.array(all_y_prob_fused)
    
    ece_std, acc_std, conf_std, bins = expected_calibration_error(all_y_true, all_y_prob_standard, NUM_BINS)
    ece_fused, acc_fused, conf_fused, _ = expected_calibration_error(all_y_true, all_y_prob_fused, NUM_BINS)
    
    print(f"\nRESULTS:")
    print(f"Standard Model ECE: {ece_std:.4f}")
    print(f"SDM Fused Model ECE: {ece_fused:.4f}")
    print(f"Calibration Improvement: {((ece_std - ece_fused)/ece_std)*100:.1f}% reduction in error.")

    # Plot Reliability Diagram
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], 'k--', label="Perfect Calibration")
    
    plt.plot(confs_std_plot := [c for c in conf_std if not np.isnan(c)], 
             [acc_std[i] for i, c in enumerate(conf_std) if not np.isnan(c)], 
             's-', color='red', linewidth=2, label=f"Standard Inference (ECE: {ece_std:.4f})")
             
    plt.plot(confs_fused_plot := [c for c in conf_fused if not np.isnan(c)], 
             [acc_fused[i] for i, c in enumerate(conf_fused) if not np.isnan(c)], 
             'o-', color='blue', linewidth=2, label=f"SDM Probabilistic Fusion (ECE: {ece_fused:.4f})")
             
    plt.xlabel('Mean Predicted Confidence', fontsize=12)
    plt.ylabel('True Pixel Accuracy', fontsize=12)
    plt.title('Reliability Diagram: Standard vs SDM-Fused', fontsize=14)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.savefig('figures/Fig_Reliability_Diagram.png', dpi=300, bbox_inches='tight')
    print("\nSaved Fig_UQ_Decomposition.png")
    print("Saved Fig_Reliability_Diagram.png")
if __name__ == '__main__':
    main()
