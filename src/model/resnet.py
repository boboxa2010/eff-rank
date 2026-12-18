import torchvision
from torch import nn
from torchvision.models.resnet import BasicBlock, conv1x1, conv3x3

from src.compression.utils import blocks_to_resize


class ResNetModel(nn.Module):
    """
    Wrapper over torchvision ResNets.
    """

    def __init__(
        self,
        n_class: int,
        in_channels: int = 3,
        subsampling_kernel: int = 3,
        subsampling_stride: int = 1,
        disable_subsampling_max_pool: bool = False,
        depth: int = 18,
        widths: list[int] | dict[str, int] | None = None,
    ):
        """
        Args:
            n_class (int): number of classes.
            subsampling_kernel (int): kernel size of subsampling layer in resnet
            subsampling_stride (int): stride of subsampling layer in resnet
            depth (int): ResNet depth (18, 34, 50, 101 or 152).
            widths: output channels of conv1 by block order or name.
        """
        super().__init__()

        self.model = torchvision.models.get_model(f"resnet{depth}")

        if disable_subsampling_max_pool:
            self.model.maxpool = nn.Identity()

        self.model.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=self.model.conv1.out_channels,
            kernel_size=subsampling_kernel,
            stride=subsampling_stride,
            padding=(subsampling_kernel - 1) // 2,
        )

        self.model.fc = nn.Linear(self.model.fc.in_features, n_class)

        for block, width in blocks_to_resize(self, widths):
            first, second = block.conv1, block.conv2
            conv = conv3x3 if isinstance(block, BasicBlock) else conv1x1
            block.conv1 = conv(first.in_channels, width, first.stride)
            block.bn1 = nn.BatchNorm2d(width)
            block.conv2 = conv3x3(width, second.out_channels, second.stride)
            for layer in (block.conv1, block.conv2):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )

    def forward(self, img, **batch):
        """
        Model forward method.

        Args:
            img (Tensor): input img.
        Returns:
            output (dict): output dict containing logits.
        """
        return {"logits": self.model(img)}

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
