import math
from pathlib import Path
from statistics import median
from timeit import repeat

import hydra
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path

from src.datasets.data_utils import get_eval_loader
from src.utils.init_utils import load_model
from src.utils.io_utils import write_json


@torch.inference_mode()
def profile_model(model, input_ids):
    def forward():
        model(input_ids)
        if input_ids.is_mps:
            torch.mps.synchronize()

    if input_ids.is_cuda:
        from triton.testing import do_bench

        with torch.cuda.device(input_ids.device):
            latency = do_bench(forward, return_mode="median")
    else:
        for _ in range(5):
            forward()
        latency = 1000 * median(repeat(forward, number=1, repeat=20))

    # One full context, counting linear layers and both dense attention products.
    length = input_ids.size(1)
    linear = sum(
        m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear)
    )
    attention = 4 * length**2 * model.hidden_dim * model.n_layers
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "flops": 2 * length * linear + attention,
        "latency_ms": latency,
        "context_length": length,
        "device": str(input_ids.device),
    }


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    device = next(model.parameters()).device
    total_loss, tokens = 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].flatten().to(device)
        logits = model(input_ids)["logits"].flatten(0, 1)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        tokens += (labels != -100).sum().item()

    if not tokens:
        raise ValueError("No target tokens to evaluate")
    loss = total_loss / tokens
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "tokens": tokens,
        **profile_model(model, input_ids[:1]),
    }


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(cfg):
    model, source = load_model(cfg.checkpoint, cfg.device)
    if cfg.data_dir is not None:
        source.data_dir = to_absolute_path(cfg.data_dir)
    loader = get_eval_loader(source, cfg.split)
    metrics = evaluate(model, loader)
    output = Path(HydraConfig.get().runtime.output_dir) / "metrics.json"
    write_json({cfg.split: metrics}, output)
    for name, value in metrics.items():
        print(f"{cfg.split}_{name}: {value}")
    print(output)


if __name__ == "__main__":
    main()
