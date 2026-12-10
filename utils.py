from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn


class Logger:


    def __init__(self, output_dir: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history: dict[str, list[tuple[int, float]]] = {}

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(message)s",
            datefmt="%H:%M:%S",
            handlers=[
                logging.FileHandler(self.output_dir / "log.txt"),
                logging.StreamHandler(),
            ],
        )

    def log_scalar(self, name: str, value: float, step: int) -> None:
        self.history.setdefault(name, []).append((step, value))
        logging.info("Step %d | %s: %.4f", step, name, value)

    def save_metrics(self, metrics: dict, filename: str = "metrics.json") -> None:
        path = self.output_dir / filename
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        logging.info("Metrics saved to %s", path)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    output_dir: str,
    name: str = "checkpoint",
    save_optimizer: bool = False,
) -> None:

    path = Path(output_dir) / f"{name}.pt"
    ckpt: dict = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
    }
    if save_optimizer and optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(ckpt, path)
    sz = path.stat().st_size / 1e9
    logging.info("Checkpoint saved to %s (%.1f GB)", path, sz)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("epoch", 0)
