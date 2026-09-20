import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging
import scipy.ndimage as ndimage

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"

class ExplainerHook:
    def __init__(self, module):
        self.activations = None
        self.gradients = None
        self.forward_hook = module.register_forward_hook(self.save_activation)
        self.backward_hook = module.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove(self):
        self.forward_hook.remove()
        self.backward_hook.remove()

def overlay_cam(img_np, cam_np):
    cam_resized = cv2.resize(cam_np, (img_np.shape[1], img_np.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255.0
    img_3c = np.stack((img_np.squeeze(),)*3, axis=-1) if len(img_np.shape) == 2 else img_np
    cam_result = heatmap * 0.4 + img_3c * 0.6
    return cam_result / np.max(cam_result)

def calc_entropy(p):
    eps = 1e-8
    p = np.clip(p, eps, 1.0 - eps)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

def main():
    setup_logging('06_ood_stress_test_shadow')
    print("="*50)
    print(" PAPER 1: REALISTIC OOD SHADOW ZONE TEST")
    print("="*50)
    os.makedirs('figures', exist_ok=True)

    with open('src/config/saltformer_mtl.yaml') as f:
        hparams = yaml.load(f, Loader=yaml.SafeLoader)

    hparams['model_hparams']['encoder_name'] = 'mit_b0'
    hparams['loss_hparams']['use_tversky'] = False 

    dm = SaltDataModule(data_dir='data', batch_size=1)
    dm.setup()
    val_loader = dm.val_dataloader(num_workers=2)
    
    model = MultiTaskModule.load_from_checkpoint(CHECKPOINT_PATH, **hparams)
    
    model.eval()
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()
    model.cuda()

    hook = ExplainerHook(model.model.segmentation_head[0])

    for i, batch in enumerate(val_loader):
        img_clean = batch['input'].cuda()
        mask = batch['mask'].squeeze().numpy()
        
        # Find an image with a good amount of salt, but not the whole image
        if 3000 < np.sum(mask) < 8000:
            break

    # 1. Synthesize OOD Artifact (Realistic Seismic Shadow Zone)
    img_ood = img_clean.clone().cpu().numpy()
    
    # Apply a Gaussian blur and amplitude dampening to a vertical strip (e.g., fault shadow)
    strip_start, strip_end = 40, 70
    
    # We blur the specific strip to simulate high-frequency loss
    blurred_strip = ndimage.gaussian_filter(img_ood[:, :, :, strip_start:strip_end], sigma=(0, 0, 3, 3))
    
    # We dampen the amplitude by 60%
    dampened_strip = blurred_strip * 0.4
    
    img_ood[:, :, :, strip_start:strip_end] = dampened_strip
    
    img_ood = torch.tensor(img_ood).cuda()
    img_ood.requires_grad = True

    # 2. Extract MC Dropout Uncertainty (Epistemic)
    print("Running MC Dropout to extract Epistemic Uncertainty on Shadow Zone...")
    mc_preds = []
    with torch.no_grad():
        for _ in range(20):
            masks, _, _, _, _ = model(img_ood)
            p = torch.softmax(masks, dim=1)[:, 1] if masks.shape[1] == 2 else torch.sigmoid(masks)
            mc_preds.append(p.squeeze().cpu().numpy())
            
    mean_seg = np.mean(mc_preds, axis=0)
    total_entropy = calc_entropy(mean_seg)
    aleatoric = np.mean([calc_entropy(p) for p in mc_preds], axis=0)
    epistemic = total_entropy - aleatoric
    epistemic = np.clip(epistemic, 0, None)
    epistemic_norm = epistemic / (np.max(epistemic) + 1e-8)

    # 3. Extract Explainability Gradients
    model.zero_grad()
    masks, _, _, _, _ = model(img_ood)
    salt_logits = masks[:, 1, :, :] if masks.shape[1] == 2 else masks[:, 0, :, :]
    
    score = salt_logits.sum()
    score.backward()
    
    gradients = hook.gradients  
    activations = hook.activations  
    
    # A. Standard Grad-CAM
    weights_gcam = torch.mean(gradients, dim=(2, 3), keepdim=True)
    cam_grad = torch.sum(weights_gcam * activations, dim=1).squeeze()
    cam_grad = torch.relu(cam_grad)
    cam_grad -= cam_grad.min()
    cam_grad /= (cam_grad.max() + 1e-8)
    
    # B. HiResCAM 
    cam_hires = torch.sum(gradients * activations, dim=1).squeeze()
    cam_hires = torch.relu(cam_hires)
    cam_hires -= cam_hires.min()
    cam_hires /= (cam_hires.max() + 1e-8)

    mean_arr = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std_arr = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    def process_img(t):
        raw = t.squeeze().detach().cpu().numpy().transpose(1, 2, 0)
        return np.clip((raw * std_arr) + mean_arr, 0, 1)
        
    vis_clean = process_img(img_clean)
    vis_ood = process_img(img_ood)
    
    overlay_grad = overlay_cam(vis_ood, cam_grad.detach().cpu().numpy())
    overlay_hires = overlay_cam(vis_ood, cam_hires.detach().cpu().numpy())

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    
    axes[0].imshow(vis_clean)
    axes[0].set_title("Clean Seismic Image", fontsize=14)
    
    axes[1].imshow(vis_ood)
    axes[1].set_title("Realistic OOD Shadow Zone\n(Amplitude Dampened & Blurred)", fontsize=14)
    
    im2 = axes[2].imshow(epistemic_norm, cmap='magma')
    axes[2].set_title("Epistemic Uncertainty\n(Model detects shadow)", fontsize=14)
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
    axes[3].imshow(overlay_grad)
    axes[3].set_title("Grad-CAM\n(Baseline XAI)", fontsize=14)
    
    axes[4].imshow(overlay_hires)
    axes[4].set_title("HiResCAM\n(Localized Multi-Explainer)", fontsize=14)
    
    for ax in axes: ax.axis('off')
    
    save_path = 'figures/Fig_OOD_Shadow_StressTest.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved {save_path}")
    hook.remove()

if __name__ == '__main__':
    main()
