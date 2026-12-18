import torch
import torch.nn.functional as F
from torch import nn


class CrossEntropyLoss(nn.Module):
    """
    Wrapper over PyTorch CrossEntropyLoss
    """

    def __init__(self, label_smoothing=0.0):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        soft_labels=None,
        is_train=True,
        **batch
    ):
        """
        Loss function calculation logic.

        Args:
            logits (Tensor): model output predictions.
            labels (Tensor): ground-truth labels.
        Returns:
            losses (dict): dict containing calculated loss functions.
        """
        if not is_train:
            return {"loss": F.cross_entropy(logits, labels)}

        targets = labels if soft_labels is None else soft_labels

        return {"loss": self.loss(logits, targets)}
