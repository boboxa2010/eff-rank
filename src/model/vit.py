import torch
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.ops import StochasticDepth


class ViTModel(nn.Module):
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
    ):
        super().__init__()
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1)")
        self.model = VisionTransformer(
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
        return {"logits": self.model(img)}
