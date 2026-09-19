import os
import torch
import torch.nn.functional as F
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging

# =============================================================================
# USER CONFIGURATION
# =============================================================================
CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"

class GradCamHelper:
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
    # Resize cam to match image if necessary
    cam_resized = cv2.resize(cam_np, (img_np.shape[1], img_np.shape[0]))
    # Convert to heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255.0
    
    # Overlay (convert grayscale img to 3 channel)
    if len(img_np.shape) == 2 or img_np.shape[2] == 1:
        img_3c = np.stack((img_np.squeeze(),)*3, axis=-1)
    else:
        img_3c = img_np
        
    cam_result = heatmap * 0.4 + img_3c * 0.6
    return cam_result / np.max(cam_result)

def main():
    setup_logging(os.path.basename(__file__).split('.')[0])
    print("="*50)
    print(" PAPER 1: INTERPRETABILITY (Grad-CAM)")
    print("="*50)
    os.makedirs('figures', exist_ok=True)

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

    # Hook into the UNet Decoder (Right before the segmentation head)
    # The SaltFormer wraps smp.Unet (or similar). MultiTaskModule -> self.model -> SMP Model -> self.decoder
    target_layer = model.model.segmentation_head[0]
    hook = GradCamHelper(target_layer)

    print("Generating Grad-CAM Overlays for Top Complex Samples...")
    
    # Track how many we saved
    saved_count = 0
    max_to_save = 3
    
    for i, batch in enumerate(val_loader):
        if saved_count >= max_to_save:
            break
            
        img = batch['input'].cuda()
        mask = batch['mask'].squeeze().numpy()
        
        # Only analyze complex samples with a decent amount of salt and boundaries
        if np.sum(mask) < 2000 or np.sum(mask) > 10000:
            continue
            
        # Enable gradients for the image to allow backprop
        img.requires_grad = True
        
        # Forward Pass
        masks, _, _, _, _ = model(img)
        
        if masks.shape[1] == 2:
            salt_logits = masks[:, 1, :, :]
            pred_mask = torch.softmax(masks, dim=1)[:, 1].squeeze().detach().cpu().numpy() > 0.5
        else:
            salt_logits = masks[:, 0, :, :]
            pred_mask = torch.sigmoid(masks).squeeze().detach().cpu().numpy() > 0.5
            
        # 1. Backpropagate the Salt Class score
        score = salt_logits.sum()
        model.zero_grad()
        score.backward()
        
        # 2. Extract hook data
        gradients = hook.gradients # [1, C, H, W]
        activations = hook.activations # [1, C, H, W]
        
        # 3. Compute Grad-CAM math
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1).squeeze()
        cam = torch.relu(cam) # Discard negative influence
        
        # Normalize
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        cam_np = cam.detach().cpu().numpy()
        
        # Plotting
        mean_arr = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std_arr = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        raw_img = img.squeeze().detach().cpu().numpy().transpose(1, 2, 0)
        raw_img = (raw_img * std_arr) + mean_arr
        raw_img = np.clip(raw_img, 0, 1)
        
        cam_overlay = overlay_cam(raw_img, cam_np)
        
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(raw_img)
        axes[0].set_title("Seismic Scan")
        
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title("Ground Truth")
        
        axes[2].imshow(pred_mask, cmap='gray')
        axes[2].set_title("Model Prediction")
        
        axes[3].imshow(cam_overlay)
        axes[3].set_title("Grad-CAM (Attention)")
        
        for ax in axes: ax.axis('off')
        
        save_path = f'figures/Fig_GradCAM_Sample_{saved_count+1}.png'
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved {save_path}")
        saved_count += 1
        
    hook.remove()
    print("PHASE 4 COMPLETE!")

if __name__ == '__main__':
    main()
