from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from omegaconf import OmegaConf, open_dict

from src.compression import channels
from src.compression.pruning import prune
from src.compression.rank import measure_ranks
from src.compression.widths import allocate_widths
from src.datasets.collate import collate_fn
from src.utils.init_utils import set_random_seed


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint.get("config") or OmegaConf.load(path.with_name("config.yaml"))
    source = OmegaConf.create(source)
    model = instantiate(source.model)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), source


@hydra.main(version_base=None, config_path="src/configs", config_name="prune")
def main(cfg):
    set_random_seed(cfg.seed)

    output = Path(HydraConfig.get().runtime.output_dir)

    model, source = load_model(Path(to_absolute_path(cfg.checkpoint)), cfg.device)
    size = cfg.calibration_size

    use_rank = cfg.allocation != "uniform"
    use_activations = cfg.criterion in ("taylor", "hrank")
    if use_rank or use_activations:
        dataset = instantiate(source.datasets.val, split="cal", calibration_size=size)
        loader = instantiate(source.dataloader, dataset=dataset, collate_fn=collate_fn)

    ranks = measure_ranks(model, loader, method=cfg.allocation) if use_rank else None
    widths = allocate_widths(model, cfg.keep, ranks)

    score = getattr(channels, f"{cfg.criterion}_scores")
    if use_activations:
        scores = score(model, loader)
    elif cfg.criterion == "random":
        scores = score(model, cfg.seed)
    else:
        scores = score(model)

    selected = channels.select_channels(widths, scores)
    compressed = prune(model, selected)

    with open_dict(source):
        source.model.widths = list(widths.values())
        source.pruning = cfg
        val = OmegaConf.select(source, "datasets.val")
        if val is not None:
            val.calibration_size = max(val.get("calibration_size", 0), size)

    state = compressed.cpu().state_dict()
    OmegaConf.save(source, output / "config.yaml")
    torch.save(
        dict(state_dict=state, config=source, ranks=ranks, channels=selected),
        output / "model_pruned.pth",
    )


if __name__ == "__main__":
    main()
