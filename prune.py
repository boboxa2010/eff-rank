from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf, open_dict

from src.compression import channels
from src.compression.pruning import prune
from src.compression.rank import measure_ranks
from src.compression.widths import allocate_widths
from src.datasets.data_utils import get_eval_loader
from src.utils.init_utils import load_model, set_random_seed


@hydra.main(version_base=None, config_path="src/configs", config_name="prune")
def main(cfg):
    set_random_seed(cfg.seed)
    output = Path(HydraConfig.get().runtime.output_dir)
    model, source = load_model(cfg.checkpoint, cfg.device)
    if cfg.data_dir is not None:
        source.data_dir = to_absolute_path(cfg.data_dir)

    use_rank = cfg.allocation != "uniform"
    if use_rank or cfg.criterion == "taylor":
        loader = get_eval_loader(source, "cal", cfg.calibration_size)

    ranks = measure_ranks(model, loader, method=cfg.allocation) if use_rank else None
    widths = allocate_widths(model, cfg.keep, ranks)

    score = getattr(channels, f"{cfg.criterion}_scores")
    if cfg.criterion == "taylor":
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
        if "writer" in source:
            source.writer.run_id = None

    state = compressed.cpu().state_dict()
    OmegaConf.save(source, output / "config.yaml")
    torch.save(
        dict(state_dict=state, config=source, ranks=ranks, channels=selected),
        output / "model_pruned.pth",
    )


if __name__ == "__main__":
    main()
