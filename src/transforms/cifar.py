import torch
from torchvision.transforms import InterpolationMode, v2


def cifar_trivial_augment(mean, std, erasing_probability=0.1):
    return v2.Compose(
        [
            v2.ToDtype(torch.uint8, scale=True),
            v2.TrivialAugmentWide(interpolation=InterpolationMode.BILINEAR),
            v2.RandomHorizontalFlip(),
            v2.RandomCrop(32, padding=4),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomErasing(p=erasing_probability),
            v2.Normalize(mean=mean, std=std),
        ]
    )
