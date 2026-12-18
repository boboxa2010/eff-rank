import numpy as np
from scipy.optimize import brentq

from src.compression.utils import get_layers


def _round_widths(desired, widths, budget):
    # Reserve one neuron per block, then minimize squared relative error.
    block = np.repeat(np.arange(len(widths)), widths - 1)
    k = np.concatenate([np.arange(2, width + 1) for width in widths])
    d = desired[block]
    delta = (2 * (k - d) - 1) / d**2
    selected = np.argsort(delta, kind="stable")[: budget - len(widths)]
    return 1 + np.bincount(block[selected], minlength=len(widths))


def allocate_widths(model, keep, ranks=None):
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")

    layers = get_layers(model)
    widths = np.array([layer.in_features for layer in layers.values()])
    uniform = np.maximum(1, np.rint(widths * keep).astype(int))
    if ranks is None or np.array_equal(uniform, widths) or np.all(uniform == 1):
        return dict(zip(layers, uniform.tolist()))

    scores = np.maximum(1.0, [ranks[name]["rank"] for name in layers])
    budget = uniform.sum()

    def scaled(factor):
        return np.clip(scores * factor, 1, widths)

    scale = brentq(lambda x: scaled(x).sum() - budget, 0, 1 + max(widths / scores))
    result = _round_widths(scaled(scale), widths, budget)
    return dict(zip(layers, result.tolist()))
