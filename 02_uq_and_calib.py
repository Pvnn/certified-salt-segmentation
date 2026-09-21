import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.special import logit, expit

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
MC_SAMPLES = 30
NUM_BINS = 15

def calc_entropy(p):
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    p_bg = 1.0 - p
    return -(p * np.log2(p) + p_bg * np.log2(p_bg))

def get_reliability_curve(probs, targets, n_bins=15):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    accuracies = []
    confidences = []
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probs > bin_lower) & (probs <= bin_upper)
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = targets[in_bin].mean()
            avg_confidence_in_bin = probs[in_bin].mean()
            accuracies.append(accuracy_in_bin)
            confidences.append(avg_confidence_in_bin)
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return confidences, accuracies, ece * 100

def plot_ax(ax, conf, acc, ece, title, color):
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
    ax.plot(conf, acc, marker='o', color=color, linewidth=2, label='Model Curve')
    ax.set_title(f"{title}\n(ECE: {ece:.2f}%)", fontsize=11, fontweight='bold')
    ax.set_xlabel('Mean Predicted Probability', fontsize=10)
    ax.set_ylabel('Empirical Accuracy', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower right')

def enable_dropout(model):
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

def main():
    setup_logging(os.path.basename(__file__).split('.')[0])
    os.makedirs('figures', exist_ok=True)
    print("UQ DECOMPOSITION & CALIBRATION (ECE)")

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
    enable_dropout(model) 
    model.cuda()

    all_y_true = []
    all_p_seg = []
    all_p_sdm = []
    
    print(f"Running MC Dropout (N={MC_SAMPLES}) on Validation Set...")
    saved_visual = False
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            mc_preds_seg = []
            mc_preds_sdm = []
            
            for _ in range(MC_SAMPLES):
                masks, _, sdm, _, _ = model(img)
                p_seg = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy() if masks.shape[1] == 2 else torch.sigmoid(masks).squeeze().cpu().numpy()
                p_sdm = torch.sigmoid(sdm)[:, 1].squeeze().cpu().numpy() if sdm.shape[1] == 2 else torch.sigmoid(sdm).squeeze().cpu().numpy()
                
                mc_preds_seg.append(p_seg)
                mc_preds_sdm.append(p_sdm)
                
            mc_preds_seg = np.array(mc_preds_seg)
            mc_preds_sdm = np.array(mc_preds_sdm)
            
            mean_seg = np.mean(mc_preds_seg, axis=0)
            mean_sdm = np.mean(mc_preds_sdm, axis=0)
            
            flat_mask = mask.flatten()
            flat_seg = mean_seg.flatten()
            flat_sdm = mean_sdm.flatten()
            
            # Subsample 10% pixels
            idx = np.random.choice(len(flat_mask), size=int(len(flat_mask)*0.10), replace=False)
            all_y_true.extend(flat_mask[idx])
            all_p_seg.extend(flat_seg[idx])
            all_p_sdm.extend(flat_sdm[idx])
            
            if not saved_visual and i == 28:
                total_uq = calc_entropy(mean_seg)
                entropies = np.array([calc_entropy(p) for p in mc_preds_seg])
                aleatoric_uq = np.mean(entropies, axis=0)
                epistemic_uq = np.clip(total_uq - aleatoric_uq, 0, None)
                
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

    print("Calculating Post-Hoc Temperature Scaling & ECE...")
    targets = np.array(all_y_true)
    p_seg = np.array(all_p_seg)
    p_sdm = np.array(all_p_sdm)
    
    # 1. Raw Baseline
    conf_raw, acc_raw, ece_raw = get_reliability_curve(p_seg, targets, n_bins=NUM_BINS)
    print(f"1. Raw Baseline ECE: {ece_raw:.2f}%")
    
    # 2. Calibrated Baseline (Optimal T via Grid Search)
    logits_seg = logit(np.clip(p_seg, 1e-7, 1 - 1e-7))
    best_t_seg, best_ece_seg = 1.0, ece_raw
    for T in np.linspace(0.1, 3.0, 30):
        ece = get_reliability_curve(expit(logits_seg / T), targets, n_bins=NUM_BINS)[2]
        if ece < best_ece_seg: best_t_seg, best_ece_seg = T, ece
    
    p_calib = expit(logits_seg / best_t_seg)
    conf_cal, acc_cal, ece_cal = get_reliability_curve(p_calib, targets, n_bins=NUM_BINS)
    print(f"2. Calibrated Baseline (T={best_t_seg:.2f}): {ece_cal:.2f}%")
    
    # 3. Raw Fused
    p_fused = 0.7 * p_seg + 0.3 * p_sdm
    conf_fuse, acc_fuse, ece_fuse = get_reliability_curve(p_fused, targets, n_bins=NUM_BINS)
    print(f"3. Raw Fused ECE: {ece_fuse:.2f}%")
    
    # 4. Re-calibrated Fused
    logits_fused = logit(np.clip(p_fused, 1e-7, 1 - 1e-7))
    best_t_fused, best_ece_fused = 1.0, ece_fuse
    for T in np.linspace(0.1, 3.0, 30):
        ece = get_reliability_curve(expit(logits_fused / T), targets, n_bins=NUM_BINS)[2]
        if ece < best_ece_fused: best_t_fused, best_ece_fused = T, ece
        
    p_fuse_calib = expit(logits_fused / best_t_fused)
    conf_fuse_cal, acc_fuse_cal, ece_fuse_cal = get_reliability_curve(p_fuse_calib, targets, n_bins=NUM_BINS)
    print(f"4. Re-calibrated Fused ECE (T={best_t_fused:.2f}): {ece_fuse_cal:.2f}%")

    print("Generating Figure...")
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle('Probabilistic Diagnostics: Resolving the Topological Trade-off', fontsize=14, fontweight='bold')
    
    plot_ax(axs[0, 0], conf_raw, acc_raw, ece_raw, 'Raw ViT Baseline', '#d62728')
    plot_ax(axs[0, 1], conf_cal, acc_cal, ece_cal, f'Calibrated Baseline (T={best_t_seg:.2f})', '#2ca02c')
    plot_ax(axs[1, 0], conf_fuse, acc_fuse, ece_fuse, 'Raw SDM Fused (w=0.7)', '#ff7f0e')
    plot_ax(axs[1, 1], conf_fuse_cal, acc_fuse_cal, ece_fuse_cal, f'Post-Fusion Calibrated (T={best_t_fused:.2f})', '#1f77b4')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('figures/Fig_Reliability_Diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nSaved Fig_UQ_Decomposition.png")
    print("Saved Fig_Reliability_Diagram.png")

if __name__ == '__main__':
    main()
