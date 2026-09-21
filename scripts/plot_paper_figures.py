import os
import yaml
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.metric import calc_metric

# Ensure figures directory exists
os.makedirs('figures', exist_ok=True)

# --- 1. Fig 5: SDM Fusion Curve ---
def plot_fusion_curve():
    print("Loading model and validation set to compute SDM Fusion Curve...")
    
    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=4)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    checkpoint_path = r'checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt'
    if not os.path.exists(checkpoint_path):
        print("Checkpoint not found!")
        return

    model = MultiTaskModule.load_from_checkpoint(checkpoint_path, **hparams)
    model.eval()
    model.cuda()

    all_masks = []
    all_p_seg = []
    all_p_sdm = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Inference"):
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze(1).numpy() # shape [B, H, W]
            
            masks_logit, _, sdm_logit, _, _ = model(img)
            
            p_seg = torch.softmax(masks_logit, dim=1)[:, 1].cpu().numpy() if masks_logit.shape[1] == 2 else torch.sigmoid(masks_logit).squeeze(1).cpu().numpy()
            p_sdm = torch.sigmoid(sdm_logit)[:, 1].cpu().numpy() if sdm_logit.shape[1] == 2 else torch.sigmoid(sdm_logit).squeeze(1).cpu().numpy()
            
            all_masks.append(mask)
            all_p_seg.append(p_seg)
            all_p_sdm.append(p_sdm)
            
    all_masks = np.concatenate(all_masks, axis=0)
    all_p_seg = np.concatenate(all_p_seg, axis=0)
    all_p_sdm = np.concatenate(all_p_sdm, axis=0)

    weights = np.linspace(0.0, 1.0, 11)
    map_scores = []
    
    print("Computing Kaggle mAP for fusion weights...")
    for w in tqdm(weights):
        fused = w * all_p_seg + (1.0 - w) * all_p_sdm
        preds = (fused > 0.5).astype(np.float32)
        score = calc_metric(all_masks, preds, type='iou')
        map_scores.append(score)

    print("\n========================================")
    print(" SDM FUSION CURVE - COMPUTED VALUES TABLE")
    print("========================================")
    print(f"| {'Weight (w)':<12} | {'Validation mAP':<15} |")
    print("|--------------|-----------------|")
    for w, score in zip(weights, map_scores):
        print(f"| {w:<12.1f} | {score:<15.4f} |")
    print("========================================\n")

    # Also save the table to a txt file for the user
    with open('figures/SDM_Fusion_Values.txt', 'w') as f:
        f.write("Weight (w), Validation mAP\n")
        for w, score in zip(weights, map_scores):
            f.write(f"{w:.1f}, {score:.4f}\n")

    # Plotting
    plt.figure(figsize=(8, 5))
    plt.plot(weights, map_scores, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8)

    # Find the peak dynamically
    peak_idx = np.argmax(map_scores)
    peak_w = weights[peak_idx]
    peak_score = map_scores[peak_idx]
    
    heuristic_idx = int(0.7 * 10)
    heuristic_score = map_scores[heuristic_idx]

    plt.axvline(x=0.7, color='green', linestyle='--', alpha=0.5)
    plt.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5)
    
    # Text annotations
    plt.annotate(f'Optimal Deployed Heuristic (w=0.7)\nval_mAP: {map_scores[7]:.4f}', 
                 xy=(0.7, map_scores[7]), 
                 xytext=(0.45, map_scores[7] - 0.15),
                 arrowprops=dict(facecolor='green', shrink=0.05, alpha=0.5), 
                 fontsize=10, fontweight='bold', ha='center')
                 
    plt.annotate(f'Standard Baseline (w=1.0)\nval_mAP: {map_scores[10]:.4f}', 
                 xy=(1.0, map_scores[10]), 
                 xytext=(0.85, map_scores[10] - 0.25),
                 arrowprops=dict(facecolor='gray', shrink=0.05, alpha=0.5), 
                 fontsize=10, fontweight='bold', ha='center')

    plt.title('SDM Fusion Weight vs. Validation mAP', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Segmentation Weight (w)', fontsize=12)
    plt.ylabel('TGS mAP (IoU > 0.5)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('figures/Fig_SDM_Fusion_Curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figures/Fig_SDM_Fusion_Curve.png")

if __name__ == '__main__':
    plot_fusion_curve()

