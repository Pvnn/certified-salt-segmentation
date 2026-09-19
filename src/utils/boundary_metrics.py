"""
utils/boundary_metrics.py

Boundary quality metrics for salt dome segmentation evaluation.
Built in Phase 0 so every subsequent phase's runs are automatically scored.

Metrics:
  - boundary_f1  : F1 score on boundary pixels (precision/recall on inner boundary)
  - hd95         : 95th-percentile Hausdorff distance between predicted and GT boundaries

Usage (per-image):
    from src.utils.boundary_metrics import boundary_f1, hd95, batch_boundary_metrics

    f1  = boundary_f1(pred_mask, gt_mask)   # numpy H×W bool arrays
    h95 = hd95(pred_mask, gt_mask)

Usage (batch, during validation):
    results = batch_boundary_metrics(pred_batch, gt_batch)  # torch tensors B×H×W
    mean_f1, mean_hd95 = results['boundary_f1'], results['hd95']
"""

import numpy as np
import torch
from skimage.segmentation import find_boundaries
from scipy.spatial.distance import directed_hausdorff


# ---------------------------------------------------------------------------
# Per-image metrics (numpy arrays, binary masks)
# ---------------------------------------------------------------------------

def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """
    Compute boundary F1 score between predicted and ground-truth masks.

    Boundaries are extracted using skimage's inner boundary mode (same as
    salt_dataset.py's edge label generation — consistent with the training signal).

    Args:
        pred_mask : (H, W) bool or 0/1 numpy array — predicted segmentation
        gt_mask   : (H, W) bool or 0/1 numpy array — ground-truth segmentation
        eps       : small value to avoid division by zero

    Returns:
        float in [0, 1]
    """
    pred_b = find_boundaries(pred_mask.astype(bool), mode='inner')
    gt_b   = find_boundaries(gt_mask.astype(bool),   mode='inner')

    tp        = np.logical_and(pred_b, gt_b).sum()
    precision = tp / (pred_b.sum() + eps)
    recall    = tp / (gt_b.sum()   + eps)

    if precision + recall < eps:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def hd95(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    Compute the 95th-percentile symmetric Hausdorff distance between
    predicted and ground-truth boundary pixels.

    Args:
        pred_mask : (H, W) bool or 0/1 numpy array
        gt_mask   : (H, W) bool or 0/1 numpy array

    Returns:
        float — HD95 in pixels. Returns 0.0 when both masks are empty.
    """
    pred_pts = np.argwhere(find_boundaries(pred_mask.astype(bool), mode='inner'))
    gt_pts   = np.argwhere(find_boundaries(gt_mask.astype(bool),   mode='inner'))

    # Edge cases
    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return 0.0
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        # One boundary is empty — penalise with diagonal distance of the image
        h, w = pred_mask.shape
        return float(np.sqrt(h ** 2 + w ** 2))

    # All pairwise distances in both directions, then take 95th percentile
    # directed_hausdorff returns (distance, idx_u, idx_v)
    from scipy.spatial.distance import cdist
    dists_pred_to_gt = cdist(pred_pts, gt_pts).min(axis=1)
    dists_gt_to_pred = cdist(gt_pts, pred_pts).min(axis=1)
    all_dists = np.concatenate([dists_pred_to_gt, dists_gt_to_pred])
    return float(np.percentile(all_dists, 95))


# ---------------------------------------------------------------------------
# Batch helper for use inside validation_step
# ---------------------------------------------------------------------------

def batch_boundary_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> dict:
    """
    Compute mean boundary F1 and HD95 over a batch.

    Args:
        preds   : (B, H, W) int/bool tensor — predicted segmentation (0/1)
        targets : (B, H, W) int/bool tensor — ground-truth segmentation (0/1)

    Returns:
        dict with keys 'boundary_f1' (float) and 'hd95' (float)
    """
    preds_np   = preds.cpu().numpy().astype(bool)
    targets_np = targets.cpu().numpy().astype(bool)

    f1_scores  = []
    hd95_scores = []

    for pred, gt in zip(preds_np, targets_np):
        f1_scores.append(boundary_f1(pred, gt))
        hd95_scores.append(hd95(pred, gt))

    return {
        'boundary_f1': float(np.mean(f1_scores)),
        'hd95':        float(np.mean(hd95_scores)),
    }
