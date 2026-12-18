from contextlib import contextmanager

from src.model.gpt import GPTBlock


def get_layers(model):
    return {
        name: block.mlp.project
        for name, block in model.named_modules()
        if isinstance(block, GPTBlock)
    }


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
