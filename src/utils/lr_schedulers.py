import math

from torch.optim.lr_scheduler import LRScheduler


class WarmupCosineRestarts(LRScheduler):
    def __init__(
        self,
        optimizer,
        max_lr=1e-3,
        min_lr=1e-6,
        cycle_epochs=50,
        warmup_epochs=10,
        gamma=1.0,
        last_epoch=-1,
    ):
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.cycle_epochs = cycle_epochs
        self.warmup_epochs = warmup_epochs
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        cycle, position = divmod(self.last_epoch, self.cycle_epochs)
        peak = self.max_lr * self.gamma**cycle
        if position < self.warmup_epochs:
            factor = position / self.warmup_epochs
        else:
            progress = (position - self.warmup_epochs) / (
                self.cycle_epochs - self.warmup_epochs
            )
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        value = self.min_lr + (peak - self.min_lr) * factor
        return [value for _ in self.optimizer.param_groups]
