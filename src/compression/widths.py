import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, milp
from torchvision.models.vision_transformer import EncoderBlock

from src.compression.utils import get_layers


def _channel_cost(block):
    if isinstance(block, EncoderBlock):
        return block.mlp[0].in_features + block.mlp[3].out_features + 1  # bias
    return block.conv1.weight[0].numel() + block.conv2.weight[:, 0].numel() + 2  # BN


def _select_increments(costs, delta, budget, count):
    prices = np.unique(costs)
    order = np.argsort(delta, kind="stable")
    if len(prices) <= 1:
        return order[:count]

    n, m = len(prices), len(costs)
    eq = np.zeros((n + 2, m + n + 1))
    eq[:n, :m] = prices[:, None] == costs
    eq[:n, m:-1] = -np.eye(n)
    eq[n, m:-1] = prices

    # Fixing the channel count modulo this period speeds up the solver.
    eq[-1, m:-1] = 1
    eq[-1, -1] = -np.gcd.reduce(prices - prices.min()) // np.gcd.reduce(prices)
    target = np.r_[np.zeros(n), budget, count]

    result = milp(
        np.r_[delta, np.zeros(n + 1)],
        integrality=np.r_[np.zeros(m), np.ones(n + 1)],
        bounds=Bounds(
            np.r_[np.zeros(m + n), -np.inf], np.r_[np.ones(m), np.full(n + 1, np.inf)]
        ),
        constraints=LinearConstraint(eq, target, target),
        options={"mip_rel_gap": 1e-8},
    )
    if not result.success:
        raise RuntimeError(result.message)

    counts = np.rint(result.x[m:-1]).astype(int)
    return np.concatenate(
        [order[costs[order] == p][:k] for p, k in zip(prices, counts)]
    )


def _round_widths(desired, widths, costs, uniform):
    # Reserve one channel per block and minimize squared relative error.
    block = np.repeat(np.arange(len(widths)), widths - 1)
    k = np.concatenate([np.arange(2, width + 1) for width in widths])
    d = desired[block]
    delta = (2 * (k - d) - 1) * (desired.max() / d) ** 2
    extra = uniform - 1
    selected = _select_increments(costs[block], delta, costs @ extra, extra.sum())
    return 1 + np.bincount(block[selected], minlength=len(widths))


def allocate_widths(model, keep, ranks=None):
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")

    layers = get_layers(model)
    widths = np.array([layer.weight.size(1) for layer in layers.values()])
    uniform = np.maximum(1, np.rint(widths * keep).astype(int))
    if ranks is None or np.array_equal(uniform, widths) or np.all(uniform == 1):
        return dict(zip(layers, uniform.tolist()))

    costs = np.array([_channel_cost(model.get_submodule(name)) for name in layers])
    scores = np.maximum(1.0, [ranks[name]["rank"] for name in layers])
    budget = costs @ uniform

    def scaled(factor):
        return np.clip(scores * factor, 1, widths)

    scale = brentq(lambda x: costs @ scaled(x) - budget, 0, 1 + max(widths / scores))
    result = _round_widths(scaled(scale), widths, costs, uniform)
    return dict(zip(layers, result.tolist()))
