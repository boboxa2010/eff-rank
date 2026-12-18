from collections.abc import Mapping
from contextlib import contextmanager

from torch.nn import Conv2d
from torchvision.models.resnet import BasicBlock, Bottleneck
from torchvision.models.vision_transformer import EncoderBlock


def get_layers(model):
    layers = {}
    for name, block in model.named_modules():
        if isinstance(block, (BasicBlock, Bottleneck)):
            layers[name] = block.conv2
        elif isinstance(block, EncoderBlock):
            layers[name] = block.mlp[3]
    return layers


def get_resnet_layers(model):
    layers = get_layers(model)
    if any(not isinstance(layer, Conv2d) for layer in layers.values()):
        raise ValueError("Gamma and HRank require ResNet blocks")
    return layers


def blocks_to_resize(model, widths):
    if widths is None:
        return

    layers = get_layers(model)
    if isinstance(widths, Mapping):
        if set(widths) != set(layers):
            raise ValueError("Provide one width per block")
        widths = [widths[name] for name in layers]

    for (name, layer), width in zip(layers.items(), widths, strict=True):
        if type(width) is not int or width < 1:
            raise ValueError(f"Invalid width for {name}: {width}")
        if width != layer.weight.size(1):
            yield model.get_submodule(name), width


@contextmanager
def collect_inputs(model, layers, hook):
    modes = {module: module.training for module in model.modules()}
    handles = [layer.register_forward_pre_hook(hook) for layer in layers.values()]
    try:
        model.eval()
        yield
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes.items():
            module.training = training
