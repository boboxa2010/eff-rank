import torch
from torch.nn import functional as F
from torchvision.models.vision_transformer import EncoderBlock

from src.compression.utils import collect_inputs, get_layers, get_resnet_layers


def random_scores(model, seed=42):
    rng = torch.Generator().manual_seed(seed)
    return {
        name: torch.rand(layer.weight.size(1), generator=rng)
        for name, layer in get_layers(model).items()
    }


@torch.no_grad()
def l1_scores(model):
    scores = {}
    for name in get_layers(model):
        block = model.get_submodule(name)
        first = block.mlp[0] if isinstance(block, EncoderBlock) else block.conv1
        scores[name] = first.weight.flatten(1).abs().sum(1).cpu()
    return scores


@torch.no_grad()
def gamma_scores(model):
    return {
        name: model.get_submodule(name).bn1.weight.abs().cpu()
        for name in get_resnet_layers(model)
    }


@torch.no_grad()
def hrank_scores(model, loader):
    layers = get_resnet_layers(model)
    ranks = {layer: 0 for layer in layers.values()}
    count = 0

    def collect(layer, inputs):
        ranks[layer] += torch.linalg.matrix_rank(inputs[0].float()).sum(0)

    param = next(model.parameters())
    with collect_inputs(model, layers, collect):
        for batch in loader:
            model(batch["img"].to(param))
            count += len(batch["img"])

    return {name: (ranks[layer] / count).cpu() for name, layer in layers.items()}


@torch.enable_grad()
def taylor_scores(model, loader):
    layers = get_layers(model)
    activations = {}
    scores = {layer: 0 for layer in layers.values()}
    count = 0

    def collect(layer, inputs):
        activations[layer] = inputs[0].requires_grad_()

    param = next(model.parameters())
    with collect_inputs(model, layers, collect):
        for batch in loader:
            logits = model(batch["img"].to(param))["logits"]
            labels = batch["labels"].to(param.device)
            loss = F.cross_entropy(logits, labels, reduction="sum")
            grads = torch.autograd.grad(loss, tuple(activations.values()))
            for layer, grad in zip(activations, grads):
                x = activations[layer].detach()
                dims = (2, 3) if x.ndim == 4 else 1
                scores[layer] += (x * grad).sum(dims).square().sum(0)
            count += len(labels)

    return {name: (scores[layer] / count).cpu() for name, layer in layers.items()}


def select_channels(widths, scores):
    selected = {}
    for name, k in widths.items():
        order = scores[name].argsort(descending=True, stable=True)
        if not 1 <= k <= len(order):
            raise ValueError(f"Invalid width for {name}: {k}")
        selected[name] = order[:k].sort().values
    return selected
