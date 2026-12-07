import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="train")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)

    # OneCycleLR needs the actual number of batches for epoch-based training.
    if (
        "steps_per_epoch" in config.lr_scheduler
        and config.lr_scheduler.steps_per_epoch is None
    ):
        config.lr_scheduler.steps_per_epoch = len(dataloaders["train"])

    logger = setup_saving_and_logging(config)
    project_config = OmegaConf.to_container(config, resolve=True)
    writer = instantiate(config.writer, logger, project_config)

    # build model architecture
    model = instantiate(config.model).to(device)

    # get function handles of loss and metrics
    loss_function = instantiate(config.loss_function).to(device)
    metrics = instantiate(config.metrics)

    # build optimizer, learning rate scheduler
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = instantiate(config.optimizer, params=trainable_params)
    lr_scheduler = instantiate(config.lr_scheduler, optimizer=optimizer)

    # epoch_len = number of iterations for iteration-based training
    # epoch_len = None or len(dataloader) for epoch-based training
    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
        use_amp=config.trainer.get("use_amp", False),
        batch_mixing=instantiate(config.get("batch_mixing")),
    )
    # in order to print trainable parameters (after freezing)
    logger.info(model)

    try:
        trainer.train()
    except BaseException as error:
        if hasattr(writer, "close"):
            writer.close(
                status="KILLED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            )
        raise
    else:
        if hasattr(writer, "close"):
            writer.close()


if __name__ == "__main__":
    main()
