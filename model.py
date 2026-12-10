from __future__ import annotations

import logging
from pathlib import Path

import torch
from sam3.model_builder import build_sam3_image_model
from yacs.config import CfgNode as CN


def build_grounding_model(cfg: CN, *, eval_mode: bool) -> torch.nn.Module:

    extra_checkpoint = cfg.TEST.CHECKPOINT if eval_mode else cfg.TRAIN.RESUME
    model = build_sam3_image_model(
        checkpoint_path=cfg.MODEL.CHECKPOINT_PATH,
        eval_mode=eval_mode,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
    )

    if extra_checkpoint:
        checkpoint_path = Path(extra_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        logging.info("Loading trained weights from %s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=False)

    return model


__all__ = ["build_grounding_model"]
