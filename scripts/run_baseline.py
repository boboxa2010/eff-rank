"""Train a baseline, then evaluate its validation-selected checkpoint on test."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_status(path, status):
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(path)


def evaluate(checkpoint_path, config_path):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    config = OmegaConf.load(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = instantiate(config.model).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    dataset_config = OmegaConf.to_container(config.datasets.val, resolve=True)
    dataset_config["split"] = "test"
    dataset = instantiate(dataset_config)
    loader = DataLoader(
        dataset,
        batch_size=config.dataloader.batch_size,
        num_workers=config.dataloader.num_workers,
        pin_memory=device == "cuda",
        shuffle=False,
    )
    correct, count, loss = 0, 0, 0.0
    with torch.inference_mode():
        for batch in loader:
            images = batch["img"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            logits = model(img=images)["logits"]
            loss += torch.nn.functional.cross_entropy(
                logits, labels, reduction="sum"
            ).item()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            count += labels.numel()
    return {
        "best_epoch": checkpoint["epoch"],
        "best_validation_accuracy": float(checkpoint["monitor_best"]),
        "test_accuracy": correct / count,
        "test_loss": loss / count,
        "test_examples": count,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "seed": config.trainer.seed,
        "split_seed": config.datasets.train.split_seed,
        "validation_examples": config.datasets.train.validation_size,
        "test_precision": "float32",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("resnet", "vit"), required=True)
    parser.add_argument("--config-name", default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    args.result_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.result_dir / f"{args.model}_seed{args.seed}.json"
    if status_path.exists():
        raise FileExistsError(f"Result already exists: {status_path}")
    run_dir = ROOT / "saved" / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    config_name = args.config_name or f"baseline_{args.model}"
    command = [
        sys.executable,
        str(ROOT / "train.py"),
        f"--config-name={config_name}",
        f"writer.run_name={args.run_name}",
        f"writer.tracking_uri={(ROOT / 'mlruns').as_uri()}",
        f"trainer.seed={args.seed}",
        f"trainer.n_epochs={args.epochs}",
    ]
    status = {
        "state": "training",
        "model": args.model,
        "config_name": config_name,
        "run_name": args.run_name,
        "epochs": args.epochs,
        "seed": args.seed,
        "runner_pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "metrics": str(run_dir / "metrics.jsonl"),
    }
    started = time.monotonic()
    write_status(status_path, status)
    try:
        print("Starting:", " ".join(command), flush=True)
        with subprocess.Popen(command, cwd=ROOT) as process:
            status["training_pid"] = process.pid
            write_status(status_path, status)
            if process.wait() != 0:
                raise RuntimeError(f"Training exited with code {process.returncode}")
        status["state"] = "evaluating_test"
        write_status(status_path, status)
        status.update(evaluate(run_dir / "model_best.pth", run_dir / "config.yaml"))
        status["state"] = "finished"
        status["elapsed_seconds"] = time.monotonic() - started
        write_status(status_path, status)
        print(json.dumps(status, indent=2), flush=True)
    except BaseException as error:
        status["state"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        write_status(status_path, status)
        raise


if __name__ == "__main__":
    main()
