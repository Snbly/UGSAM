from __future__ import annotations

import logging
import random

import numpy as np
import torch
from tqdm import tqdm
from yacs.config import CfgNode as CN

from collator import collate_for_sam3
from engine import forward_with_loss_grounding
from model import build_grounding_model


def install_fused_training_patch() -> None:

    try:
        import sam3.model.vitdet as vitdet
        import sam3.perflib.fused as fused
    except ModuleNotFoundError:
        return

    original = fused.addmm_act
    if getattr(original, "_ugsam_patched", False):
        return

    def patched(activation, linear, matrix):
        if torch.is_grad_enabled():
            return activation()(linear(matrix))
        return original(activation, linear, matrix)

    patched._ugsam_patched = True
    fused.addmm_act = patched
    vitdet.addmm_act = patched


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loss_wrapper(cfg: CN):
    from sam3.train.loss.loss_fns import Boxes, IABCEMdetr, Masks
    from sam3.train.loss.sam3_loss import Sam3LossWrapper
    from sam3.train.matcher import BinaryHungarianMatcherV2

    matcher = BinaryHungarianMatcherV2(
        focal=cfg.MATCHER.FOCAL,
        cost_class=cfg.MATCHER.COST_CLASS,
        cost_bbox=cfg.MATCHER.COST_BBOX,
        cost_giou=cfg.MATCHER.COST_GIOU,
        alpha=cfg.MATCHER.ALPHA,
        gamma=cfg.MATCHER.GAMMA,
    )
    return Sam3LossWrapper(
        loss_fns_find=[


            IABCEMdetr(
                pos_weight=1.0,
                weight_dict={
                    "loss_ce": cfg.LOSS.LOSS_CE,
                    "presence_loss": cfg.LOSS.PRESENCE_LOSS,
                },
            ),
            Boxes(
                weight_dict={
                    "loss_bbox": cfg.LOSS.LOSS_BBOX,
                    "loss_giou": cfg.LOSS.LOSS_GIOU,
                }
            ),
            Masks(
                weight_dict={
                    "loss_mask": cfg.LOSS.LOSS_MASK,
                    "loss_dice": cfg.LOSS.LOSS_DICE,
                }
            ),
        ],
        normalization="local",
        matcher=matcher,
        o2m_matcher=matcher,
        o2m_weight=0.0,
    )


def freeze_backbone(model: torch.nn.Module) -> int:
    frozen = 0
    frozen_prefixes = ("backbone", "segmentation_head", "inst_interactive_predictor")
    for name, parameter in model.named_parameters():
        if name.startswith(frozen_prefixes):
            parameter.requires_grad = False
            frozen += 1
    if frozen == 0:
        raise RuntimeError("No frozen parameters were found.")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(
        "Frozen backbone and mask decoder: %d parameter tensors; trainable parameters: %d.",
        frozen,
        trainable,
    )
    return frozen


def build_optimizer(model: torch.nn.Module, cfg: CN) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("No trainable parameters remain after freezing the backbone.")
    return torch.optim.AdamW(parameters, lr=cfg.TRAIN.LR, weight_decay=cfg.TRAIN.WEIGHT_DECAY)


def move_batch_to_device(batch, device: torch.device):
    batch.img_batch = batch.img_batch.to(device, non_blocking=True)
    for find_input in batch.find_inputs:
        for name in (
            "input_boxes",
            "input_points",
            "input_boxes_mask",
            "input_points_mask",
            "input_boxes_label",
            "img_ids",
            "text_ids",
        ):
            value = getattr(find_input, name, None)
            if isinstance(value, torch.Tensor):
                setattr(find_input, name, value.to(device, non_blocking=True))
    for target in batch.find_targets:
        for name in (
            "boxes",
            "boxes_padded",
            "segments",
            "num_boxes",
            "is_exhaustive",
            "is_valid_segment",
            "object_ids",
            "object_ids_padded",
            "repeated_boxes",
        ):
            value = getattr(target, name, None)
            if isinstance(value, torch.Tensor):
                setattr(target, name, value.to(device, non_blocking=True))
    return batch


def batch_dice(result: dict, batch) -> float:
    output = result["output"].output[0][0]
    pred_masks = output["pred_masks"]
    gt_masks = batch.find_targets[0].segments.float()
    indices = output.get("indices")
    if indices is None or len(indices) < 2:
        return 0.0

    batch_indices, source_indices = indices[0], indices[1]
    upsampled = torch.nn.functional.interpolate(
        pred_masks, size=gt_masks.shape[-2:], mode="bilinear", align_corners=False
    )
    dice_sum = 0.0
    for batch_index in range(pred_masks.shape[0]):
        matches = (batch_index == batch_indices).nonzero(as_tuple=True)[0]
        if len(matches) == 0:
            continue
        query_index = source_indices[matches[0]]
        prediction = (upsampled[batch_index, query_index] > 0).float()
        ground_truth = gt_masks[batch_index]
        intersection = (prediction * ground_truth).sum()
        dice_sum += float((2 * intersection + 1) / (prediction.sum() + ground_truth.sum() + 1))
    return dice_sum / max(pred_masks.shape[0], 1)


def train_epoch(
    model,
    loader,
    loss_wrapper,
    optimizer,
    prompt_generator,
    device,
    cfg,
    epoch,
):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    batch_count = len(loader)
    amp_enabled = bool(cfg.TRAIN.AMP and device.type == "cuda")

    progress = tqdm(enumerate(loader), total=batch_count, desc=f"Epoch {epoch}", unit="step")
    for batch_index, samples in progress:
        batch = collate_for_sam3(samples, prompt_generator, device)
        move_batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            result = forward_with_loss_grounding(model, batch, loss_wrapper, device)
            loss = result["loss"]["core_loss"] / cfg.TRAIN.ACCUM_STEPS
        loss.backward()
        if (batch_index + 1) % cfg.TRAIN.ACCUM_STEPS == 0 or batch_index + 1 == batch_count:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.CLIP_MAX_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        loss_value = loss.item() * cfg.TRAIN.ACCUM_STEPS
        total_loss += loss_value
        progress.set_postfix(loss=f"{loss_value:.4f}", dice=f"{batch_dice(result, batch):.4f}")

    return total_loss / max(batch_count, 1)


install_fused_training_patch()


__all__ = [
    "build_grounding_model",
    "build_loss_wrapper",
    "build_optimizer",
    "freeze_backbone",
    "move_batch_to_device",
    "seed_worker",
    "set_seed",
    "train_epoch",
]
