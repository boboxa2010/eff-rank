import torch
from torchvision.models.resnet import BasicBlock, Bottleneck
from torchvision.models.vision_transformer import EncoderBlock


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


def get_layers(model):
    layers = {}
    for name, block in model.named_modules():
        if isinstance(block, (BasicBlock, Bottleneck)):
            layers[name] = block.conv2
        elif isinstance(block, EncoderBlock):
            layers[name] = block.mlp[3]
    return layers


@torch.inference_mode()
def measure_ranks(model, loader):
    layers = get_layers(model)

    grams = {}

    def collect(layer, inputs):
        x = inputs[0]
        x = x.movedim(1, -1) if x.ndim == 4 else x[:, 1:]  # Skip CLS token
        x = x.reshape(-1, x.size(-1)).double()
        if layer not in grams:
            grams[layer] = x.new_zeros((x.size(1), x.size(1)))
        grams[layer].addmm_(x.T, x)

    param = next(model.parameters())
    modes = {module: module.training for module in model.modules()}
    handles = [layer.register_forward_pre_hook(collect) for layer in layers.values()]

    try:
        model.eval()
        for batch in loader:
            model(batch["img"].to(param))
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes.items():
            module.training = training

    results = {}
    for name, layer in layers.items():
        width = grams[layer].size(0)
        rank = effective_rank(grams[layer], is_gram=True)
        results[name] = {"width": width, "rank": rank, "ratio": rank / width}

    return results
