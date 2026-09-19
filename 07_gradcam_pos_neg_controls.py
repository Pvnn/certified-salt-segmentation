import os
import torch
import torch.nn.functional as F
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import cv2

from src.datasets.salt_data_module import SaltDataModule
from src.mt_module import MultiTaskModule
from src.utils.logger import setup_logging

CHECKPOINT_PATH = r"checkpoints\mit_b0-baseline-epoch=43-val_mAP=0.8375.ckpt"

class SegGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.forward_hook = target_layer.register_forward_hook(self.save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove(self):
        self.forward_hook.remove()
        self.backward_hook.remove()

    def __call__(self, x, class_idx=1):
        self.model.eval()
        self.model.zero_grad()
        masks, _, _, _, _ = self.model(x)
        
        if masks.shape[1] == 2:
            salt_logits = masks[:, class_idx, :, :]
            pred_tensor = masks
        else:
            salt_logits = masks[:, 0, :, :]
            pred_tensor = masks
            
        score = salt_logits.sum()
        score.backward()
        
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.detach().cpu().numpy(), pred_tensor.detach()

COLUMN_TITLES = ["Raw Seismic", "Ground Truth", "Model Prediction", "Grad-CAM Heatmap"]

def plot_gradcam(img_tensor, mask_tensor, cam, pred_tensor, row_label, ax_row, is_top_row):
    img = img_tensor.squeeze().detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = np.clip((std * img) + mean, 0, 1)

    mask = mask_tensor.squeeze().cpu().numpy()
    
    if pred_tensor.shape[1] == 2:
        pred = torch.softmax(pred_tensor, dim=1)[0, 1].cpu().numpy() > 0.5
    else:
        pred = torch.sigmoid(pred_tensor).squeeze().cpu().numpy() > 0.5

    cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    cam_overlay = np.clip(heatmap * 0.4 + img * 0.6, 0, 1)

    panels = [img, mask, pred, cam_overlay]
    cmaps = [None, 'gray', 'gray', None]

    for j, (panel, cmap_, ax) in enumerate(zip(panels, cmaps, ax_row)):
        if cmap_ is None:
            ax.imshow(panel)
        else:
            ax.imshow(panel, cmap=cmap_)
            
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        if is_top_row:
            ax.set_title(COLUMN_TITLES[j], fontsize=12, fontweight='bold', pad=8)

    ax_row[0].annotate(
        row_label,
        xy=(0, 0.5), xycoords='axes fraction',
        xytext=(-18, 0), textcoords='offset points',
        rotation=90, va='center', ha='center',
        fontsize=13, fontweight='bold'
    )

def main():
    setup_logging('07_gradcam_pos_neg_controls')
    print("="*50)
    print(" PAPER 1: GRAD-CAM CONTROLS (FILTERED)")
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
    model.eval().cuda()

    target_layer = model.model.segmentation_head[0]
    cam_extractor = SegGradCAM(model, target_layer)

    pos_img, pos_mask = None, None
    neg_img, neg_mask = None, None

    print("Searching for highly accurate Positive and Negative Control images...")
    
    with torch.no_grad():
        for batch in val_loader:
            img = batch['input'].cuda()
            mask = batch['mask']
            
            # Forward pass just to check accuracy
            masks, _, _, _, _ = model(img)
            if masks.shape[1] == 2:
                pred_binary = (torch.softmax(masks, dim=1)[:, 1] > 0.5).cpu().numpy().squeeze()
            else:
                pred_binary = (torch.sigmoid(masks) > 0.5).cpu().numpy().squeeze()
                
            gt_binary = mask.numpy().squeeze() > 0.5
            
            m_sum = gt_binary.sum()
            pred_sum = pred_binary.sum()
            
            # We want a positive sample that the mit_b0 baseline actually got right (IoU > 0.85)
            if m_sum > 3000 and pos_img is None:
                intersection = np.logical_and(pred_binary, gt_binary).sum()
                union = np.logical_or(pred_binary, gt_binary).sum()
                iou = intersection / (union + 1e-8)
                if iou > 0.85:
                    pos_img, pos_mask = img.clone(), mask.clone()
                    print(f"Found Positive Control! IoU: {iou:.3f}")
                    
            # We want a negative sample that the baseline correctly predicted 0 for
            elif m_sum == 0 and neg_img is None:
                if pred_sum == 0:
                    neg_img, neg_mask = img.clone(), mask.clone()
                    print("Found Negative Control (0 False Positives)!")

            if pos_img is not None and neg_img is not None:
                break

    print("Generating Heatmaps...")
    pos_img.requires_grad = True
    pos_cam, pos_pred = cam_extractor(pos_img)
    
    neg_img.requires_grad = True
    neg_cam, neg_pred = cam_extractor(neg_img)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)

    plot_gradcam(pos_img, pos_mask, pos_cam, pos_pred,
                 "Positive Control\n(Salt Present)", axes[0], is_top_row=True)
    plot_gradcam(neg_img, neg_mask, neg_cam, neg_pred,
                 "Negative Control\n(No Salt)", axes[1], is_top_row=False)

    sm = cm.ScalarMappable(cmap='jet', norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[:, 3], shrink=0.85, pad=0.02, fraction=0.05)
    cbar.set_label('Activation Intensity', fontsize=11, fontweight='bold')

    save_path = 'figures/Fig_GradCAM_Controls.png'
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved {save_path} (300 DPI Q1 Format)")
    
    cam_extractor.remove()

if __name__ == '__main__':
    main()
