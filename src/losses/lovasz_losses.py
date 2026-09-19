"""
Lovász-Softmax loss — ported from the official reference implementation:
  Berman, Triki & Blaschko, "The Lovász-Softmax loss: A tractable surrogate
  for the optimization of the intersection-over-union measure in neural networks."
  CVPR 2018.  https://github.com/bermanmaxim/LovaszSoftmax

Only the binary/hinge variants are used by SaltFormer:
  - lovasz_hinge          : standard binary Lovász loss
  - lovasz_loss_ignore_empty : lovász_hinge that skips images with no salt pixels
"""

import torch
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def lovasz_grad(gt_sorted):
    """Compute gradient of the Lovász extension w.r.t. sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def flatten_binary_scores(scores, labels, ignore=None):
    """Flatten predictions and labels into 1-D vectors, optionally masking an ignore label."""
    scores = scores.view(-1)
    labels = labels.view(-1)
    if ignore is None:
        return scores, labels
    valid = labels != ignore
    vscores = scores[valid]
    vlabels = labels[valid]
    return vscores, vlabels


# ---------------------------------------------------------------------------
# Binary / hinge Lovász loss
# ---------------------------------------------------------------------------

def lovasz_hinge_flat(logits, labels):
    """
    Binary Lovász hinge loss on flattened predictions.

    Args:
        logits : (N,) float tensor — raw (un-sigmoided) scores
        labels : (N,) int tensor  — ground-truth binary labels {0, 1}
    """
    if len(labels) == 0:
        return logits.sum() * 0.0
    signs = 2.0 * labels.float() - 1.0          # {-1, +1}
    errors = 1.0 - logits * signs                # hinge errors
    errors_sorted, perm = torch.sort(errors, descending=True)
    perm = perm.data
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    loss = torch.dot(F.relu(errors_sorted), grad)
    return loss


def lovasz_hinge(logits, labels, per_image=True, ignore=None):
    """
    Binary Lovász hinge loss.

    Args:
        logits    : (B, H, W) or (B, 1, H, W) float tensor
        labels    : (B, H, W) int tensor — binary ground truth
        per_image : if True, average loss over images in the batch
        ignore    : optional label value to ignore
    """
    if per_image:
        loss = torch.stack([
            lovasz_hinge_flat(*flatten_binary_scores(log.unsqueeze(0), lab.unsqueeze(0), ignore))
            for log, lab in zip(logits, labels)
        ]).mean()
    else:
        loss = lovasz_hinge_flat(*flatten_binary_scores(logits, labels, ignore))
    return loss


# ---------------------------------------------------------------------------
# Lovász loss that ignores images with no foreground (empty masks)
# Used by SaltFormer's deep-supervision branch via symmetric_lovasz_ignore_empty
# ---------------------------------------------------------------------------

def lovasz_loss_ignore_empty(logits, labels, truth_image, per_image=True, ignore=None):
    """
    Binary Lovász hinge loss that skips images where the mask is entirely empty
    (i.e. no salt present), as indicated by truth_image == 0.

    Args:
        logits      : (B, H, W) float tensor
        labels      : (B, H, W) int tensor
        truth_image : (B,)      float tensor — 1 if salt present, 0 if absent
        per_image   : if True, average loss over images
        ignore      : optional label value to ignore
    """
    if per_image:
        losses = []
        for log, lab, has_salt in zip(logits, labels, truth_image):
            if has_salt.item() == 0:
                # Skip empty-mask images — Lovász is ill-conditioned on all-zero labels
                continue
            l = lovasz_hinge_flat(*flatten_binary_scores(
                log.unsqueeze(0), lab.unsqueeze(0), ignore))
            losses.append(l)
        if len(losses) == 0:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()
    else:
        return lovasz_hinge_flat(*flatten_binary_scores(logits, labels, ignore))
