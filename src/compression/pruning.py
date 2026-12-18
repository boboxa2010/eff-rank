from copy import deepcopy

import torch
from torch import nn
from torchvision.models.vision_transformer import EncoderBlock

from src.compression.utils import get_layers


def _select(parameter, indices, dim=0):
    values = parameter.index_select(dim, indices)
    return nn.Parameter(values, requires_grad=parameter.requires_grad)


@torch.no_grad()
def prune(model, channels):
    pruned = deepcopy(model)
    layers = get_layers(pruned)

    for name, indices in channels.items():
        block = pruned.get_submodule(name)
        second = layers[name]
        indices = torch.as_tensor(indices)
        width = len(indices)
        if not width or indices.unique().numel() != width:
            raise ValueError(f"Expected nonempty, unique channel indices for {name}")
        indices = indices.to(second.weight.device)

        if isinstance(block, EncoderBlock):
            first = block.mlp[0]
            first.out_features = second.in_features = width
            first.bias = _select(first.bias, indices)
        else:
            first, bn = block.conv1, block.bn1
            first.out_channels = second.in_channels = bn.num_features = width
            bn.weight = _select(bn.weight, indices)
            bn.bias = _select(bn.bias, indices)
            bn.running_mean = bn.running_mean[indices]
            bn.running_var = bn.running_var[indices]

        first.weight = _select(first.weight, indices)
        second.weight = _select(second.weight, indices, dim=1)

    return pruned
