import torch

from src.compression.utils import collect_inputs, get_layers


def effective_rank(matrix, *, is_gram=False):
    matrix = matrix.double()

    if is_gram:
        values = torch.linalg.eigvalsh(matrix).clamp_min(0).sqrt()
    else:
        values = torch.linalg.svdvals(matrix)

    total = values.sum()
    if total == 0:
        return 0.0

    return torch.special.entr(values / total).sum().exp().item()


def weighted_effective_rank(cov, weight):
    w = weight.double()
    return effective_rank(w @ cov.double() @ w.T, is_gram=True)


@torch.inference_mode()
def measure_ranks(model, loader, *, method="erank"):
    if method not in ("erank", "centered_erank", "weighted_erank"):
        raise ValueError(f"Unknown rank method: {method}")

    layers = get_layers(model)
    centered = method != "erank"
    grams = {}
    moments = {}

    def collect(layer, inputs):
        x = inputs[0].flatten(0, 1).double()
        if layer not in grams:
            grams[layer] = x.new_zeros((x.size(1), x.size(1)))
            if centered:
                moments[layer] = x[0].clone(), 0, 0
        if centered:
            origin, total, count = moments[layer]
            x = x - origin
            moments[layer] = origin, total + x.sum(0), count + x.size(0)
        grams[layer].addmm_(x.T, x)

    device = next(model.parameters()).device
    with collect_inputs(model, layers, collect):
        for batch in loader:
            model(batch["input_ids"].to(device))

    if not grams:
        raise ValueError("Empty calibration loader")

    results = {}
    for name, layer in layers.items():
        gram = grams[layer]
        width = gram.size(0)
        if centered:
            _, total, count = moments[layer]
            mean = total / count
            gram = gram / count - torch.outer(mean, mean)
        if method == "weighted_erank":
            rank = weighted_effective_rank(gram, layer.weight)
        else:
            rank = effective_rank(gram, is_gram=True)
        results[name] = {"width": width, "rank": rank, "ratio": rank / width}

    return results
