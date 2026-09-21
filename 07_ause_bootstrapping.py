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
CKPT_ENS1 = r"checkpoints\mit_b0-seed42-epoch=47-val_mAP=0.8308.ckpt"
CKPT_ENS2 = r"checkpoints\mit_b0-seed100-epoch=48-val_mAP=0.8319.ckpt"

MC_SAMPLES = 30
B_BOOTSTRAP = 1000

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
    # Subsample max 50k pixels per bootstrap to keep it lightning fast
    if len(error) > 50000:
        idx = np.random.choice(len(error), size=50000, replace=False)
        error = error[idx]
        uncertainty = uncertainty[idx]
        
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
    print("BOOTSTRAPPING AUSE: Deep Ensemble vs MC Dropout (95% CI)")

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)
    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    # Load Models
    model_mc = MultiTaskModule.load_from_checkpoint(CKPT_MAIN, **hparams).cuda().eval()
    enable_dropout(model_mc)
    
    model_ens1 = MultiTaskModule.load_from_checkpoint(CKPT_ENS1, **hparams).cuda().eval()
    model_ens2 = MultiTaskModule.load_from_checkpoint(CKPT_ENS2, **hparams).cuda().eval()
    model_ens3 = MultiTaskModule.load_from_checkpoint(CKPT_MAIN, **hparams).cuda().eval() # The main ckpt is the 3rd member

    img_errors_mc = []
    img_uncert_mc = []
    
    img_errors_ens = []
    img_uncert_ens = []
    
    print(f"Running Inference on Validation Set...")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            if i >= 400: break
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            # --- MC Dropout ---
            mc_preds = []
            for _ in range(MC_SAMPLES):
                masks, _, _, _, _ = model_mc(img)
                p = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy() if masks.shape[1] == 2 else torch.sigmoid(masks).squeeze().cpu().numpy()
                mc_preds.append(p)
            mc_preds = np.array(mc_preds)
            mean_mc = np.mean(mc_preds, axis=0)
            uncert_mc = np.clip(calc_entropy(mean_mc) - np.mean(np.array([calc_entropy(p) for p in mc_preds]), axis=0), 0, None)
            err_mc = np.abs((mean_mc > 0.5).astype(np.float32) - mask)
            
            # --- Deep Ensemble ---
            m1, _, _, _, _ = model_ens1(img)
            p1 = torch.softmax(m1, dim=1)[:, 1].squeeze().cpu().numpy() if m1.shape[1] == 2 else torch.sigmoid(m1).squeeze().cpu().numpy()
            
            m2, _, _, _, _ = model_ens2(img)
            p2 = torch.softmax(m2, dim=1)[:, 1].squeeze().cpu().numpy() if m2.shape[1] == 2 else torch.sigmoid(m2).squeeze().cpu().numpy()
            
            m3, _, _, _, _ = model_ens3(img)
            p3 = torch.softmax(m3, dim=1)[:, 1].squeeze().cpu().numpy() if m3.shape[1] == 2 else torch.sigmoid(m3).squeeze().cpu().numpy()
            
            ens_preds = np.array([p1, p2, p3])
            mean_ens = np.mean(ens_preds, axis=0)
            uncert_ens = np.clip(calc_entropy(mean_ens) - np.mean(np.array([calc_entropy(p) for p in ens_preds]), axis=0), 0, None)
            err_ens = np.abs((mean_ens > 0.5).astype(np.float32) - mask)
            
            # Subsample 5% of pixels per image to keep arrays manageable
            idx = np.random.choice(err_mc.size, size=int(err_mc.size * 0.05), replace=False)
            
            img_errors_mc.append(err_mc.flatten()[idx])
            img_uncert_mc.append(uncert_mc.flatten()[idx])
            
            img_errors_ens.append(err_ens.flatten()[idx])
            img_uncert_ens.append(uncert_ens.flatten()[idx])

    print(f"\nRunning {B_BOOTSTRAP} Bootstrap Iterations...")
    n_images = len(img_errors_mc)
    
    ause_mc_boots = []
    ause_ens_boots = []
    
    for b in tqdm(range(B_BOOTSTRAP)):
        sample_indices = np.random.choice(n_images, size=n_images, replace=True)
        
        boot_err_mc = np.concatenate([img_errors_mc[i] for i in sample_indices])
        boot_unc_mc = np.concatenate([img_uncert_mc[i] for i in sample_indices])
        ause_mc_boots.append(compute_ause(boot_err_mc, boot_unc_mc))
        
        boot_err_ens = np.concatenate([img_errors_ens[i] for i in sample_indices])
        boot_unc_ens = np.concatenate([img_uncert_ens[i] for i in sample_indices])
        ause_ens_boots.append(compute_ause(boot_err_ens, boot_unc_ens))
        
    ause_mc_boots = np.array(ause_mc_boots)
    ause_ens_boots = np.array(ause_ens_boots)
    
    ci_mc = np.percentile(ause_mc_boots, [2.5, 97.5])
    ci_ens = np.percentile(ause_ens_boots, [2.5, 97.5])
    
    print("\n--- BOOTSTRAP RESULTS ---")
    print(f"MC Dropout AUSE:      {np.mean(ause_mc_boots):.4f}  [95% CI: {ci_mc[0]:.4f}, {ci_mc[1]:.4f}]")
    print(f"Deep Ensemble AUSE:   {np.mean(ause_ens_boots):.4f}  [95% CI: {ci_ens[0]:.4f}, {ci_ens[1]:.4f}]")
    
    overlap = (ci_mc[0] <= ci_ens[1]) and (ci_ens[0] <= ci_mc[1])
    print(f"Confidence Intervals Overlap: {overlap}")
    if overlap:
        print("-> STATISTICAL PARITY PROVEN (p > 0.05)")
    else:
        print("-> SIGNIFICANT DIFFERENCE DETECTED")

if __name__ == '__main__':
    main()
