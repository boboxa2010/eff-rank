import torch
import torchvision
from torch import nn
from torchvision.models.vision_transformer import MLPBlock
from torchvision.ops import StochasticDepth

from src.compression.utils import blocks_to_resize


class ViTModel(nn.Module):
    """
    Wrapper over torchvision's Vision Transformer.
    """

    def __init__(
        self,
        n_class: int,
        image_size: int = 32,
        patch_size: int = 4,
        num_layers: int = 6,
        num_heads: int = 4,
        hidden_dim: int = 256,
        mlp_dim: int = 1024,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        drop_path_rate: float = 0.0,
        widths: list[int] | dict[str, int] | None = None,
    ):
        """
        Args:
            n_class (int): number of classes.
            image_size (int): side length of the input image in pixels.
            patch_size (int): side length of each patch in pixels.
            num_layers (int): number of encoder blocks.
            num_heads (int): number of attention heads per block.
            hidden_dim (int): token embedding dimension.
            mlp_dim (int): hidden dimension of each block's MLP.
            dropout (float): dropout probability for embeddings and encoder layers.
            attention_dropout (float): dropout probability for attention weights.
            drop_path_rate (float): maximum stochastic depth probability.
            widths: hidden MLP dimensions by block order or name.
        """
        super().__init__()

        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1)")

        self.model = torchvision.models.VisionTransformer(
            image_size=image_size,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_dim=hidden_dim,
            mlp_dim=mlp_dim,
            dropout=dropout,
            attention_dropout=attention_dropout,
            num_classes=n_class,
        )

        for block, width in blocks_to_resize(self, widths):
            block.mlp = MLPBlock(hidden_dim, width, dropout)

        rates = torch.linspace(0, drop_path_rate, num_layers).tolist()
        for block, probability in zip(self.model.encoder.layers, rates):
            if probability > 0:
                block.dropout = nn.Sequential(
                    block.dropout, StochasticDepth(probability, mode="row")
                )
                block.mlp.add_module(
                    "stochastic_depth", StochasticDepth(probability, mode="row")
                )

    def forward(self, img, **batch):
        """
        Args:
            img (Tensor): batch of input images.
        Returns:
            output (dict): class logits for each image.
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
