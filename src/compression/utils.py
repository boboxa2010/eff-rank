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
