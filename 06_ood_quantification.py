import os
import time
import torch
import yaml
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
MC_SAMPLES = 30

def calc_entropy(p):
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    p_bg = 1.0 - p
    return -(p * np.log2(p) + p_bg * np.log2(p_bg))

def enable_dropout(model):
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

def main():
    print("QUANTITATIVE OOD STRESS TEST & LATENCY BENCHMARK")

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

    clean_epi_vals = []
    ood_epi_vals = []
    
    clean_alea_vals = []
    ood_alea_vals = []
    
    print(f"Sweeping validation set for trace dropout anomalies...")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            if i >= 400: break
            img_clean = batch['input'].cuda()
            
            # 1. Clean Inference
            mc_preds_clean = []
            for _ in range(MC_SAMPLES):
                masks, _, _, _, _ = model(img_clean)
                p_seg = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy() if masks.shape[1] == 2 else torch.sigmoid(masks).squeeze().cpu().numpy()
                mc_preds_clean.append(p_seg)
                
            mc_preds_clean = np.array(mc_preds_clean)
            mean_clean = np.mean(mc_preds_clean, axis=0)
            total_uq_clean = calc_entropy(mean_clean)
            aleatoric_uq_clean = np.mean(np.array([calc_entropy(p) for p in mc_preds_clean]), axis=0)
            epistemic_uq_clean = np.clip(total_uq_clean - aleatoric_uq_clean, 0, None)
            
            # 2. Synthesize OOD Trace Artifact at RANDOM horizontal location
            img_ood = img_clean.clone()
            x_start = np.random.randint(10, 110)
            x_end = x_start + 8
            img_ood[:, :, :, x_start:x_end] = 0.0
            
            mc_preds_ood = []
            for _ in range(MC_SAMPLES):
                masks, _, _, _, _ = model(img_ood)
                p_seg = torch.softmax(masks, dim=1)[:, 1].squeeze().cpu().numpy() if masks.shape[1] == 2 else torch.sigmoid(masks).squeeze().cpu().numpy()
                mc_preds_ood.append(p_seg)
                
            mc_preds_ood = np.array(mc_preds_ood)
            mean_ood = np.mean(mc_preds_ood, axis=0)
            total_uq_ood = calc_entropy(mean_ood)
            aleatoric_uq_ood = np.mean(np.array([calc_entropy(p) for p in mc_preds_ood]), axis=0)
            epistemic_uq_ood = np.clip(total_uq_ood - aleatoric_uq_ood, 0, None)
            
            # Extract ROI stats
            clean_epi_vals.append(epistemic_uq_clean[:, x_start:x_end].mean())
            ood_epi_vals.append(epistemic_uq_ood[:, x_start:x_end].mean())
            
            clean_alea_vals.append(aleatoric_uq_clean[:, x_start:x_end].mean())
            ood_alea_vals.append(aleatoric_uq_ood[:, x_start:x_end].mean())

    # --- OOD METRICS ---
    mean_clean_epi = np.mean(clean_epi_vals)
    mean_ood_epi = np.mean(ood_epi_vals)
    spike_epi = ((mean_ood_epi - mean_clean_epi) / mean_clean_epi) * 100
    
    mean_clean_alea = np.mean(clean_alea_vals)
    mean_ood_alea = np.mean(ood_alea_vals)
    spike_alea = ((mean_ood_alea - mean_clean_alea) / mean_clean_alea) * 100

    y_true = np.concatenate([np.zeros(len(clean_epi_vals)), np.ones(len(ood_epi_vals))])
    y_scores = np.concatenate([clean_epi_vals, ood_epi_vals])
    auroc = roc_auc_score(y_true, y_scores)

    print("\n--- OOD STRESS TEST RESULTS ---")
    print(f"EPISTEMIC SPIKE: +{spike_epi:.1f}%  (Clean: {mean_clean_epi:.4f} -> OOD: {mean_ood_epi:.4f})")
    print(f"ALEATORIC SPIKE: {spike_alea:+.1f}%  (Clean: {mean_clean_alea:.4f} -> OOD: {mean_ood_alea:.4f})")
    print(f"EPISTEMIC OOD DETECTION AUROC: {auroc:.4f}")

    # --- LATENCY BENCHMARK ---
    print("\n--- LATENCY BENCHMARKING (Edge Device Simulation) ---")
    dummy_input = torch.randn(1, 3, 128, 128).cuda()
    model.eval()
    
    # Warmup
    for _ in range(20):
        _ = model(dummy_input)
    torch.cuda.synchronize()
    
    # Measure 100 passes
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time
    
    time_per_pass = total_time / 100
    
    fps_standard = 1 / time_per_pass
    fps_ensemble = 1 / (time_per_pass * 3) # N=3 sequential
    fps_mcdropout = 1 / (time_per_pass * MC_SAMPLES) # N=30 sequential
    
    print(f"Standard Inference (1 pass):   {fps_standard:.1f} FPS")
    print(f"Deep Ensemble (N=3 passes):    {fps_ensemble:.1f} FPS")
    print(f"MC Dropout (N=30 passes):      {fps_mcdropout:.1f} FPS")
    
    with open('figures/OOD_Quantification.txt', 'w') as f:
        f.write(f"EPISTEMIC SPIKE: +{spike_epi:.1f}%\n")
        f.write(f"ALEATORIC SPIKE: {spike_alea:+.1f}%\n")
        f.write(f"AUROC: {auroc:.4f}\n")
        f.write(f"FPS STD: {fps_standard:.1f}\n")
        f.write(f"FPS ENS: {fps_ensemble:.1f}\n")
        f.write(f"FPS MC: {fps_mcdropout:.1f}\n")

if __name__ == '__main__':
    main()
