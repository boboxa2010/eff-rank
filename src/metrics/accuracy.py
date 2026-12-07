import torch

from src.metrics.base_metric import BaseMetric


class AccuracyMetric(BaseMetric):
    def __init__(self, *args, **kwargs):
        """
        Accuracy Metric
        """
        super().__init__(*args, **kwargs)

    def __call__(
        self, logits: torch.Tensor, labels: torch.Tensor, soft_labels=None, **kwargs
    ):
        """
        Metric calculation logic.

        Args:
            logits (Tensor): model output predictions.
            labels (Tensor): ground-truth labels.
        Returns:
            accuracy (float): calculated metric.
        """
        classes = logits.argmax(dim=-1)
        if soft_labels is not None:
            return soft_labels.gather(1, classes[:, None]).mean().item()
        return (classes == labels).mean(dtype=torch.float32).item()
