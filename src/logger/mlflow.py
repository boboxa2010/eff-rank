import os
from pathlib import Path

import mlflow
import pandas as pd

from src.utils.io_utils import ROOT_PATH


class MLflowWriter:
    def __init__(
        self, project_name, run_name, run_id=None, tracking_uri=None, **kwargs
    ):
        mlflow.set_tracking_uri(
            tracking_uri
            or os.environ.get("MLFLOW_TRACKING_URI")
            or (ROOT_PATH / "mlruns").as_uri()
        )
        mlflow.set_experiment(project_name)
        self.run_name = run_name
        self.run_id = run_id
        self.resuming = run_id is not None
        self.step, self.mode = 0, "train"

    def __enter__(self):
        run = mlflow.start_run(run_id=self.run_id, run_name=self.run_name)
        self.run_id = run.info.run_id
        return self

    def __exit__(self, exc_type, exc, traceback):
        status = "FINISHED" if exc is None else "FAILED"
        if isinstance(exc, KeyboardInterrupt):
            status = "KILLED"
        mlflow.end_run(status)

    def log_config(self, config):
        mlflow.log_dict(config, "config.json")
        if not self.resuming:
            mlflow.log_params(pd.json_normalize(config).iloc[0].to_dict())

    def set_step(self, step, mode="train"):
        self.step, self.mode = int(step), mode

    def add_scalar(self, scalar_name, scalar):
        mlflow.log_metric(f"{scalar_name}_{self.mode}", float(scalar), step=self.step)

    def add_checkpoint(self, checkpoint_path, save_dir):
        relative = Path(checkpoint_path).resolve().relative_to(Path(save_dir).resolve())
        mlflow.log_artifact(
            checkpoint_path, (Path("checkpoints") / relative.parent).as_posix()
        )
