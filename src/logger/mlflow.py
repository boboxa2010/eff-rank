import json
import os
from pathlib import Path

import numpy as np

from src.utils.io_utils import ROOT_PATH


class MLflowWriter:
    """Track metrics, images and checkpoints locally or on an MLflow server."""

    def __init__(
        self,
        logger,
        project_config,
        project_name="eff-rank",
        run_name=None,
        run_id=None,
        tracking_uri=None,
        **kwargs,
    ):
        from mlflow import MlflowClient, set_tracking_uri

        tracking_uri = (
            tracking_uri
            or os.environ.get("MLFLOW_TRACKING_URI")
            or (ROOT_PATH / "mlruns").as_uri()
        )
        set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)
        experiment = self.client.get_experiment_by_name(project_name)
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else self.client.create_experiment(project_name)
        )
        runs = []
        if run_id:
            escaped = str(run_id).replace("\\", "\\\\").replace("'", "\\'")
            runs = self.client.search_runs(
                [experiment_id],
                filter_string=f"tags.project_run_id = '{escaped}'",
                max_results=2,
            )
        if len(runs) > 1:
            raise ValueError(f"Multiple MLflow runs match project run ID {run_id}")
        if runs:
            run = runs[0]
            self.client.update_run(run.info.run_id, status="RUNNING")
        else:
            tags = {"mlflow.runName": run_name or "training"}
            if run_id:
                tags["project_run_id"] = str(run_id)
            run = self.client.create_run(experiment_id, tags=tags)
        self.run_id = run.info.run_id
        self.step, self.mode = 0, "train"
        self.closed = False
        try:
            self.client.log_dict(self.run_id, project_config, "config.json")
            if not runs:
                for key, value in self._flatten(project_config):
                    self.client.log_param(self.run_id, key, value)
            logger.info("MLflow run %s; tracking URI: %s", self.run_id, tracking_uri)
        except BaseException:
            self.close(status="FAILED")
            raise

    @classmethod
    def _flatten(cls, config, prefix=""):
        for key, value in config.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                yield from cls._flatten(value, name)
            else:
                text = (
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, list)
                    else str(value)
                )
                yield name, text[:6000]

    def set_step(self, step, mode="train"):
        self.step, self.mode = int(step), mode

    def _object_name(self, name):
        return f"{name}_{self.mode}"

    def add_scalar(self, scalar_name, scalar):
        if hasattr(scalar, "detach"):
            scalar = scalar.detach().item()
        self.client.log_metric(
            self.run_id, self._object_name(scalar_name), float(scalar), step=self.step
        )

    def add_scalars(self, scalars):
        for name, value in scalars.items():
            self.add_scalar(name, value)

    def add_image(self, image_name, image):
        image = np.asarray(image)
        if np.issubdtype(image.dtype, np.floating):
            # CIFAR transforms normalize RGB with mean=std=0.5.
            if image.size and image.min() < 0:
                image = (image + 1.0) / 2.0
            image = np.clip(image, 0.0, 1.0)
        name = Path(image_name).name
        self.client.log_image(
            self.run_id, image, f"{self.mode}/step-{self.step}/{name}.png"
        )

    def add_table(self, table_name, table):
        self.client.log_table(
            self.run_id,
            table,
            f"{self.mode}/step-{self.step}/{Path(table_name).name}.json",
        )

    def add_text(self, text_name, text):
        self.client.log_text(
            self.run_id,
            str(text),
            f"{self.mode}/step-{self.step}/{Path(text_name).name}.txt",
        )

    def add_checkpoint(self, checkpoint_path, save_dir):
        checkpoint = Path(checkpoint_path).resolve()
        relative = checkpoint.relative_to(Path(save_dir).resolve())
        destination = (Path("checkpoints") / relative.parent).as_posix()
        self.client.log_artifact(self.run_id, str(checkpoint), destination)

    def close(self, status="FINISHED"):
        if not self.closed:
            self.client.set_terminated(self.run_id, status=status)
            self.closed = True
