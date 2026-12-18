from copy import deepcopy

import torch
from torch import nn


def _select(parameter, indices, dim=0):
    values = parameter.index_select(dim, indices)
    return nn.Parameter(values, requires_grad=parameter.requires_grad)


@torch.no_grad()
def prune(model, channels):
    pruned = deepcopy(model)

    for name, indices in channels.items():
        mlp = pruned.get_submodule(name).mlp
        first, second = mlp.expand, mlp.project
        indices = torch.as_tensor(indices, device=second.weight.device)
        width = len(indices)

        first.out_features = second.in_features = width
        mlp.expansion_factor = width / mlp.hidden_dim
        if first.bias is not None:
            first.bias = _select(first.bias, indices)
        first.weight = _select(first.weight, indices)
        second.weight = _select(second.weight, indices, dim=1)

    return pruned
