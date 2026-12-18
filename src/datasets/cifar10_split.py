import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, CIFAR100

from src.utils.io_utils import ROOT_PATH


def _balanced_indices(targets, size, seed):
    classes = np.unique(targets)
    if not 0 < size < len(targets) or size % len(classes):
        raise ValueError(
            f"Split size must be a positive multiple of {len(classes)} below {len(targets)}"
        )
    rng = np.random.default_rng(seed)
    per_class = size // len(classes)
    # Interleave classes to keep calibration prefixes balanced.
    return np.stack(
        [rng.permutation(np.flatnonzero(targets == c))[:per_class] for c in classes],
        axis=1,
    ).ravel()


class _CIFARSplit(Dataset):
    """Use the same calibration_size for 'cal' and 'val' to divide the holdout."""

    def __init__(
        self,
        split="train",
        validation_size=5000,
        split_seed=42,
        instance_transforms=None,
        download=True,
        calibration_size=0,
    ):
        if split not in ("train", "val", "cal", "test"):
            raise ValueError(f"Unknown CIFAR split: {split}")
        dataset = self.dataset_class(
            root=str(ROOT_PATH / "data" / self.data_dir),
            train=split != "test",
            download=download,
        )
        targets = np.asarray(dataset.targets)
        indices = np.arange(len(targets))
        if split != "test":
            holdout = np.sort(_balanced_indices(targets, validation_size, split_seed))
            if split == "train":
                indices = np.setdiff1d(indices, holdout)
            elif split == "cal" or calibration_size:
                positions = _balanced_indices(
                    targets[holdout], calibration_size, split_seed
                )
                cal = holdout[positions]
                indices = cal if split == "cal" else np.setdiff1d(holdout, cal)
            else:
                indices = holdout
        self.indices = indices
        self.data = dataset.data[indices]
        self.targets = targets[indices]
        self.instance_transforms = instance_transforms

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image = torch.from_numpy(self.data[index]).permute(2, 0, 1).float().div_(255)
        item = {"img": image, "labels": int(self.targets[index])}
        if self.instance_transforms is not None:
            for name, transform in self.instance_transforms.items():
                item[name] = transform(item[name])
        return item


class CIFAR10Split(_CIFARSplit):
    dataset_class = CIFAR10
    data_dir = "cifar10_raw"


class CIFAR100Split(_CIFARSplit):
    dataset_class = CIFAR100
    data_dir = "cifar100_raw"
