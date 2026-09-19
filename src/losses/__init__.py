"""
losses/__init__.py

AutomaticWeightedLoss — homoscedastic uncertainty weighting for multi-task learning.

Based on:
  Kendall, Gal & Cipolla, "Multi-Task Learning Using Uncertainty to Weigh Losses
  for Scene Geometry and Semantics." CVPR 2018.
  https://arxiv.org/abs/1705.07115

For each task i, the combined loss is:
    L = Σ_i  [ 1 / (2 * σ_i²) * L_i  +  log(1 + σ_i²) ]

where σ_i² is a learnable (per-task) noise variance.
Using log(1 + σ_i²) rather than log(σ_i) for numerical stability and to prevent
σ_i from collapsing to 0 or diverging.

SaltFormer uses AutomaticWeightedLoss(4) over:
    [loss0 (deep-supervision), loss1 (salt), loss2 (edge), loss3 (sdm)]
"""

import torch
import torch.nn as nn

from .lovasz_losses import lovasz_hinge, lovasz_loss_ignore_empty  # re-export for convenience

__all__ = ["AutomaticWeightedLoss"]


class AutomaticWeightedLoss(nn.Module):
    """
    Learnable multi-task loss combiner via homoscedastic uncertainty weighting.

    Args:
        num (int): number of tasks / loss terms.

    Usage:
        awl = AutomaticWeightedLoss(4)
        loss = awl(loss0, loss1, loss2, loss3)
    """

    def __init__(self, num: int = 4):
        super().__init__()
        # Initialise log-variance params to 0  (i.e. σ² = 1, weight = 0.5)
        # Stored as unconstrained params; σ² = params² to ensure positivity.
        params = torch.ones(num, requires_grad=True)
        self.params = nn.Parameter(params)

    def forward(self, *losses):
        if len(losses) != len(self.params):
            raise ValueError(
                f"AutomaticWeightedLoss expected {len(self.params)} losses, "
                f"got {len(losses)}."
            )
        total = 0.0
        for i, loss in enumerate(losses):
            # σ² = params[i]²  (positive by construction)
            sigma_sq = self.params[i] ** 2
            total = total + (0.5 / sigma_sq) * loss + torch.log(1.0 + sigma_sq)
        return total

    def extra_repr(self):
        return f"num_tasks={len(self.params)}"
