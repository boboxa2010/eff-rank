import logging
import os
import random
import shutil
import subprocess
from contextlib import contextmanager

import numpy as np
import torch
from hydra.utils import instantiate, to_absolute_path
from omegaconf import OmegaConf

from src.logger.logger import setup_logging
from src.utils.io_utils import ROOT_PATH


def set_worker_seed(worker_id):
    """
    Set seed for each dataloader worker.

    For more info, see https://pytorch.org/docs/stable/notes/randomness.html

    Args:
        worker_id (int): id of the worker.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_random_seed(seed):
    """
    Set random seed for model training or inference.

    Args:
        seed (int): defines which seed to use.
    """
    # fix random seeds for reproducibility
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    # benchmark=True works faster but reproducibility decreases
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_model(path, device):
    checkpoint = torch.load(
        to_absolute_path(path), map_location="cpu", weights_only=False
    )
    config = checkpoint["config"]
    model = instantiate(config.model)
    model.load_state_dict(checkpoint["state_dict"])

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), config


def log_git_commit_and_patch(save_dir):
    """
    Log current git commit and patch to save dir.
    Improves reproducibility by allowing to run the same code version:
        git checkout commit_hash_from_commit_path
        git apply patch_path

    If you created new files and want to have them in patch,
    stage them via git add before running the script.

    Patch can be applied via the following command:
        git apply patch_path

    Args:
        save_dir (Path): directory to save patch and commit in
    """
    print("Logging git commit and patch...")
    commit_path = save_dir / "git_commit.txt"
    patch_path = save_dir / "git_diff.patch"
    with commit_path.open("w") as f:
        subprocess.call(["git", "rev-parse", "HEAD"], stdout=f)
    with patch_path.open("w") as f:
        subprocess.call(["git", "diff", "HEAD"], stdout=f)


@contextmanager
def setup_saving_and_logging(config):
    save_dir = ROOT_PATH / config.trainer.save_dir / config.writer.run_name
    resume = config.trainer.get("resume_from") is not None
    if resume:
        previous = OmegaConf.load(save_dir / "config.yaml").writer
        if previous._target_ == config.writer._target_:
            config.writer.run_id = previous.run_id
    elif save_dir.exists():
        if not config.trainer.override:
            raise ValueError(
                "Save directory exists. Change the name or set override=True"
            )
        shutil.rmtree(save_dir)

    save_dir.mkdir(exist_ok=True, parents=True)
    log_git_commit_and_patch(save_dir)
    setup_logging(save_dir, append=resume)
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)

    with instantiate(config.writer) as writer:
        config.writer.run_id = writer.run_id
        logger.info("MLflow run %s", writer.run_id)
        OmegaConf.save(config, save_dir / "config.yaml")
        writer.log_config(OmegaConf.to_container(config, resolve=True))
        yield logger, writer
