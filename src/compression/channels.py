import torch
from torch.nn import functional as F

from src.compression.utils import collect_inputs, get_layers


def random_scores(model, seed=42):
    rng = torch.Generator().manual_seed(seed)
    return {
        name: torch.rand(layer.weight.size(1), generator=rng)
        for name, layer in get_layers(model).items()
    }


@torch.no_grad()
def l1_scores(model):
    return {
        name: model.get_submodule(name).mlp.expand.weight.abs().sum(1).cpu()
        for name in get_layers(model)
    }


@torch.enable_grad()
def taylor_scores(model, loader):
    layers = get_layers(model)
    activations = {}
    scores = {layer: 0 for layer in layers.values()}
    count = 0

    def collect(layer, inputs):
        activations[layer] = inputs[0].requires_grad_()

    device = next(model.parameters()).device
    with collect_inputs(model, layers, collect):
        for batch in loader:
            logits = model(batch["input_ids"].to(device))["logits"]
            labels = batch["labels"].to(device)
            loss = F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), reduction="sum"
            )
            grads = torch.autograd.grad(loss, tuple(activations.values()))
            for layer, grad in zip(activations, grads):
                x = activations[layer].detach()
                scores[layer] += (x * grad).sum(1).square().sum(0)
            count += len(labels)

    if not count:
        raise ValueError("Empty calibration loader")
    return {name: (scores[layer] / count).cpu() for name, layer in layers.items()}


def select_channels(widths, scores):
    selected = {}
    for name, k in widths.items():
        order = scores[name].argsort(descending=True, stable=True)
        if not 1 <= k <= len(order):
            raise ValueError(f"Invalid width for {name}: {k}")
        selected[name] = order[:k].sort().values
    return selected
