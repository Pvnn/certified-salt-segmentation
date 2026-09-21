import os
import torch
import yaml
import numpy as np
from tqdm import tqdm
from sklearn.metrics import auc
import warnings
warnings.filterwarnings("ignore")

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule

CKPT_MAIN = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
MC_SAMPLES = 30
T_VALUES = [2, 5, 10, 15, 20, 25, 30]
ENS_CI_LOWER = 0.0104
ENS_CI_UPPER = 0.0278

def calc_entropy(p):
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    p_bg = 1.0 - p
    return -(p * np.log2(p) + p_bg * np.log2(p_bg))

def enable_dropout(model):
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

def compute_ause(error, uncertainty):
    sort_idx_unc = np.argsort(-uncertainty)
    sorted_errors_unc = error[sort_idx_unc]
    
    sort_idx_oracle = np.argsort(-error)
    sorted_errors_oracle = error[sort_idx_oracle]
    
    fractions = np.linspace(0, 0.99, 50)
    unc_curve = []
    oracle_curve = []
    
    total = len(error)
    for frac in fractions:
        drop_count = int(frac * total)
        if drop_count == total:
            unc_curve.append(0)
            oracle_curve.append(0)
            continue
        unc_curve.append(np.mean(sorted_errors_unc[drop_count:]))
        oracle_curve.append(np.mean(sorted_errors_oracle[drop_count:]))
        
    ause = auc(fractions, unc_curve) - auc(fractions, oracle_curve)
    return ause

def main():
    print("AUSE vs FPS ABLATION (Finding the Pareto Frontier)")

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)
    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    model = MultiTaskModule.load_from_checkpoint(CKPT_MAIN, **hparams).cuda().eval()
    enable_dropout(model)
    
    # Dictionaries to accumulate pixel data for each T
    all_errors = {t: [] for t in T_VALUES}
    all_uncert = {t: [] for t in T_VALUES}
    
    print("Running 30-pass inference block and dynamically slicing for ablation...")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            if i >= 400: break
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            # 1. Do all 30 passes upfront
            mc_preds = []
            for _ in range(MC_SAMPLES):
                masks, _, _, _, _ = model(img)
                p = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy() if masks.shape[1] == 2 else torch.sigmoid(masks).squeeze().cpu().numpy()
                mc_preds.append(p)
            mc_preds = np.array(mc_preds) # shape: (30, H, W)
            
            # 2. Slice for each T
            for t in T_VALUES:
                preds_t = mc_preds[:t, :, :]
                mean_t = np.mean(preds_t, axis=0)
                
                # Epistemic = Total - Aleatoric
                total_entropy_t = calc_entropy(mean_t)
                aleatoric_t = np.mean(np.array([calc_entropy(p) for p in preds_t]), axis=0)
                epistemic_t = np.clip(total_entropy_t - aleatoric_t, 0, None)
                
                err_t = np.abs((mean_t > 0.5).astype(np.float32) - mask)
                
                # Subsample 5% pixels to save RAM
                idx = np.random.choice(err_t.size, size=int(err_t.size * 0.05), replace=False)
                
                all_errors[t].append(err_t.flatten()[idx])
                all_uncert[t].append(epistemic_t.flatten()[idx])

    print("\n--- ABLATION RESULTS ---")
    print(f"Deep Ensemble 95% CI Target: [{ENS_CI_LOWER:.4f}, {ENS_CI_UPPER:.4f}]\n")
    print(f"{'Passes (T)':<12} | {'FPS':<6} | {'AUSE':<8} | {'In Ensemble CI?'}")
    print("-" * 50)
    
    best_t = None
    
    for t in T_VALUES:
        err_cat = np.concatenate(all_errors[t])
        unc_cat = np.concatenate(all_uncert[t])
        
        ause_t = compute_ause(err_cat, unc_cat)
        fps = 30.6 / t
        
        in_ci = (ENS_CI_LOWER <= ause_t <= ENS_CI_UPPER)
        if in_ci and best_t is None:
            best_t = t
            
        print(f"T={t:<10} | {fps:<4.1f} | {ause_t:.4f}   | {in_ci}")
        
    print("-" * 50)
    if best_t is not None:
        print(f"CONCLUSION: True Pareto plateau reached at T={best_t}. This is our optimal throughput.")
    else:
        print(f"CONCLUSION: None of the tested T values fell into the Ensemble CI.")
        
    with open('figures/Ablation_Results.txt', 'w') as f:
        f.write(f"Best T: {best_t}\n")

if __name__ == '__main__':
    main()
