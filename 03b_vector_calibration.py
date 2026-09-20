import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import minimize, minimize_scalar

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"
NUM_BINS = 10
SUBSAMPLE_PCT = 0.05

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

def main():
    os.makedirs('figures', exist_ok=True)
    print("="*50)
    print(" PAPER 1: SCALAR VS VECTOR TEMPERATURE SCALING")
    print("="*50)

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
    
    print("Extracting Validation Logits...")
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, total=400)):
            img = batch['input'].cuda()
            mask = batch['mask'].squeeze().numpy()
            
            masks, _, _, _, _ = model(img)
            
            flat_mask = mask.flatten()
            idx = np.random.choice(len(flat_mask), size=int(len(flat_mask)*SUBSAMPLE_PCT), replace=False)
            all_targets.extend(flat_mask[idx])
            
            flat_logits = masks.squeeze().cpu().numpy().reshape(2, -1)
            all_logits.append(flat_logits[:, idx])

    all_targets = np.array(all_targets)
    all_logits = np.concatenate(all_logits, axis=1) # (2, N)

    print("\nOptimizing Scalar Temperature...")
    def nll_scalar(T):
        if T < 0.05: return 1e9
        logits_t = torch.tensor(all_logits / T, dtype=torch.float32)
        targets_t = torch.tensor(all_targets, dtype=torch.float32)
        probs = torch.softmax(logits_t.T, dim=1)[:, 1]
        return torch.nn.functional.binary_cross_entropy(probs, targets_t).item()

    res_scalar = minimize_scalar(nll_scalar, bounds=(0.1, 5.0), method='bounded')
    T_scalar = res_scalar.x
    
    print("\nOptimizing Vector Temperature...")
    def nll_vector(T_vec):
        if T_vec[0] < 0.05 or T_vec[1] < 0.05: return 1e9
        # all_logits is (2, N). T_vec is (2,)
        scaled_logits = all_logits / np.expand_dims(T_vec, 1)
        logits_t = torch.tensor(scaled_logits, dtype=torch.float32)
        targets_t = torch.tensor(all_targets, dtype=torch.float32)
        probs = torch.softmax(logits_t.T, dim=1)[:, 1]
        return torch.nn.functional.binary_cross_entropy(probs, targets_t).item()

    res_vector = minimize(nll_vector, x0=[1.0, 1.0], bounds=[(0.1, 5.0), (0.1, 5.0)])
    T_vec = res_vector.x

    # Calculate Probabilities
    logits_unscaled = torch.tensor(all_logits)
    probs_uncal = torch.softmax(logits_unscaled.T, dim=1)[:, 1].numpy()
    
    logits_scaled = torch.tensor(all_logits / T_scalar)
    probs_scalar = torch.softmax(logits_scaled.T, dim=1)[:, 1].numpy()
    
    logits_vec = torch.tensor(all_logits / np.expand_dims(T_vec, 1))
    probs_vector = torch.softmax(logits_vec.T, dim=1)[:, 1].numpy()

    ece_uncal, _, _ = expected_calibration_error(all_targets, probs_uncal, NUM_BINS)
    ece_scalar, _, _ = expected_calibration_error(all_targets, probs_scalar, NUM_BINS)
    ece_vec, _, _ = expected_calibration_error(all_targets, probs_vector, NUM_BINS)
    
    print(f"\nRESULTS:")
    print(f"Uncalibrated ECE: {ece_uncal:.4f}")
    print(f"Scalar ECE (T={T_scalar:.4f}): {ece_scalar:.4f}")
    print(f"Vector ECE (T_bg={T_vec[0]:.4f}, T_salt={T_vec[1]:.4f}): {ece_vec:.4f}")

if __name__ == '__main__':
    main()
