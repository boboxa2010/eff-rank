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
from src.utils.init_utils import set_random_seed


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    source = checkpoint.get("config")
    if source is None:
        config_path = Path(path).with_name("config.yaml")
        source = (
            OmegaConf.load(config_path)
            if config_path.is_file()
            else hydra.compose(config_name="shakespeare_char")
        )
    source = OmegaConf.create(source)
    source.model.vocab_size = state["lm_head.weight"].size(0)
    model = instantiate(source.model)
    model.load_state_dict(state)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), source


@hydra.main(version_base=None, config_path="src/configs", config_name="prune")
def main(cfg):
    set_random_seed(cfg.seed)
    output = Path(HydraConfig.get().runtime.output_dir)
    model, source = load_model(to_absolute_path(cfg.checkpoint), cfg.device)
    if cfg.data_dir is not None:
        source.data_dir = to_absolute_path(cfg.data_dir)

    use_rank = cfg.allocation != "uniform"
    if use_rank or cfg.criterion == "taylor":
        dataset = instantiate(
            source.datasets.val, split="cal", limit=cfg.calibration_size
        )
        loader = instantiate(source.dataloader, dataset=dataset)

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
