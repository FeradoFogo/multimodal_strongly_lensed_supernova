from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, torch.full_like(targets, self.alpha), torch.full_like(targets, 1 - self.alpha))
        loss = alpha_t * (1 - pt).pow(self.gamma) * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(train_cfg: dict, y_train: torch.Tensor | None = None) -> nn.Module:
    loss_name = train_cfg.get("loss", "bce")
    if loss_name == "focal":
        return BinaryFocalLoss(
            alpha=float(train_cfg.get("focal_alpha", 0.25)),
            gamma=float(train_cfg.get("focal_gamma", 2.0)),
        )

    pos_weight_value = train_cfg.get("pos_weight", None)
    if pos_weight_value is None and y_train is not None:
        positives = float((y_train == 1).sum().item())
        negatives = float((y_train == 0).sum().item())
        if positives > 0:
            pos_weight_value = negatives / positives

    if pos_weight_value is not None:
        pos_weight = torch.tensor(float(pos_weight_value), dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    return nn.BCEWithLogitsLoss()
