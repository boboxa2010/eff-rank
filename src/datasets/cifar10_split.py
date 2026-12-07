import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

from src.utils.io_utils import ROOT_PATH


class CIFAR10Split(Dataset):
    def __init__(
        self,
        split="train",
        validation_size=5000,
        split_seed=42,
        instance_transforms=None,
        download=True,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown CIFAR-10 split: {split}")
        dataset = CIFAR10(
            root=str(ROOT_PATH / "data" / "cifar10_raw"),
            train=split != "test",
            download=download,
        )
        targets = np.asarray(dataset.targets)
        indices = np.arange(len(targets))
        if split != "test":
            if not 0 < validation_size < len(targets) or validation_size % 10:
                raise ValueError(
                    "validation_size must be a positive multiple of 10 below 50000"
                )
            rng = np.random.default_rng(split_seed)
            validation_indices = np.concatenate(
                [
                    rng.permutation(np.flatnonzero(targets == label))[
                        : validation_size // 10
                    ]
                    for label in range(10)
                ]
            )
            if split == "val":
                indices = np.sort(validation_indices)
            else:
                indices = np.setdiff1d(indices, validation_indices)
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
