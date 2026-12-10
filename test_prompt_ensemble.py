#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from skimage.transform import resize as sk_resize
from tqdm import tqdm

_PROJECT = Path(__file__).resolve().parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from collator import collate_for_sam3
from config import get_cfg_defaults
from dataset import (
    build_praNet_test_dataset,
    disable_bbox_leak_check,
    enable_bbox_leak_check,
    get_dataset_cls,
    get_praNet_dataset_root,
    list_praNet_test_sources,
)
from engine import run_model_grounding, run_model_grounding_top1_masks
from metrics import compute_segmentation_metrics
from model import build_grounding_model
from training_utils import move_batch_to_device


DEFAULT_VARIANTS = (
    "all_filtered:0.35,"
    "top_duration_3:0.15,"
    "cluster_3:0.15,"
    "drop70_a:0.10,"
    "drop70_b:0.10,"
    "drop50:0.05,"
    "top_duration_1:0.05,"
    "centroid:0.05"
)

QUICK_VARIANTS = "all_filtered:0.55,top_duration_3:0.20,cluster_3:0.15,drop70_a:0.10"


@dataclass(frozen=True)
class VariantSpec:
    name: str
    weight: float


@dataclass(frozen=True)
class PromptVariant:
    name: str
    weight: float
    points: np.ndarray


class FixedPointPromptGenerator:


    def __init__(self, points: np.ndarray) -> None:
        points = np.asarray(points, dtype=np.float32)
        if points.size == 0:
            points = np.zeros((0, 2), dtype=np.float32)
        self.points = points.reshape(-1, 2)

    def generate(self, image_info: dict, annotations: dict) -> dict:
        if len(self.points) == 0:
            return {}
        return {
            "points": self.points.astype(np.float32),
            "point_labels": np.ones(len(self.points), dtype=np.int64),
        }


def _str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    value = str(v).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {v!r}")


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text)


def _stable_seed(base_seed: int, *parts: str) -> int:
    token = "::".join(parts).encode("utf-8")
    return (int(base_seed) + zlib.crc32(token)) % (2**32 - 1)


def parse_variant_spec(spec: str) -> list[VariantSpec]:
    if spec == "default":
        spec = DEFAULT_VARIANTS
    elif spec == "quick":
        spec = QUICK_VARIANTS

    result: list[VariantSpec] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, weight_s = item.split(":", 1)
            weight = float(weight_s)
        else:
            name, weight = item, 1.0
        name = name.strip()
        if weight <= 0:
            raise ValueError(f"Variant weight must be positive: {item!r}")
        result.append(VariantSpec(name=name, weight=weight))
    if not result:
        raise ValueError("At least one prompt variant is required.")
    return result


def filter_fixations(
    fixations: np.ndarray | None,
    duration_filter: bool,
) -> np.ndarray:

    if fixations is None or len(fixations) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    arr = np.asarray(fixations, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 2:
        return np.zeros((0, 2), dtype=np.float32)

    finite_xy = np.isfinite(arr[:, :2]).all(axis=1)
    arr = arr[finite_xy]
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    arr = arr.copy()
    arr[:, :2] = np.clip(arr[:, :2], 0.0, 1.0)

    if duration_filter and arr.shape[1] >= 3:
        durations = arr[:, 2]
        mean_dur = float(np.nanmean(durations))
        keep = durations >= mean_dur
        arr = arr[keep]
        if len(arr) == 0:
            return np.zeros((0, 2), dtype=np.float32)

    return arr.astype(np.float32)


def _duration_order(fixations: np.ndarray) -> np.ndarray:
    if fixations.shape[1] >= 3:
        return np.argsort(-fixations[:, 2], kind="mergesort")
    return np.arange(len(fixations))


def _top_duration(fixations: np.ndarray, k: int) -> np.ndarray:
    if len(fixations) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    order = _duration_order(fixations)
    return fixations[order[: min(k, len(order))], :2].astype(np.float32)


def _weighted_centroid(fixations: np.ndarray) -> np.ndarray:
    if len(fixations) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    coords = fixations[:, :2].astype(np.float32)
    if fixations.shape[1] >= 3 and np.sum(fixations[:, 2]) > 0:
        weights = np.maximum(fixations[:, 2].astype(np.float64), 0.0)
        weights = weights / max(float(weights.sum()), 1e-12)
        center = np.sum(coords.astype(np.float64) * weights[:, None], axis=0)
    else:
        center = coords.mean(axis=0)
    return np.clip(center, 0.0, 1.0).reshape(1, 2).astype(np.float32)


def _simple_kmeans_centers(coords: np.ndarray, k: int, iterations: int = 8) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    n = len(coords)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if k >= n:
        return coords.copy()

    k = max(1, int(k))
    centroid = coords.mean(axis=0, keepdims=True)
    first = int(np.argmin(np.sum((coords - centroid) ** 2, axis=1)))
    selected = [first]
    while len(selected) < k:
        selected_coords = coords[selected]
        d2 = np.min(
            np.sum((coords[:, None, :] - selected_coords[None, :, :]) ** 2, axis=2),
            axis=1,
        )
        selected.append(int(np.argmax(d2)))

    centers = coords[selected].copy()
    for _ in range(iterations):
        d2 = np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            members = coords[labels == j]
            if len(members) > 0:
                new_centers[j] = members.mean(axis=0)
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return np.clip(centers, 0.0, 1.0).astype(np.float32)


def _random_keep(
    fixations: np.ndarray,
    keep_ratio: float,
    seed: int,
) -> np.ndarray:
    n = len(fixations)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    keep_n = max(1, int(round(n * keep_ratio)))
    keep_n = min(n, max(1, keep_n))
    if keep_n >= n:
        return fixations[:, :2].astype(np.float32)
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n, keep_n, replace=False))
    return fixations[idx, :2].astype(np.float32)


def _drop_ratio_from_name(name: str) -> float | None:
    aliases = {
        "drop70": 0.70,
        "drop70_a": 0.70,
        "drop70_b": 0.70,
        "drop50": 0.50,
        "drop50_a": 0.50,
        "drop50_b": 0.50,
        "random_keep_70": 0.70,
        "random_keep_50": 0.50,
    }
    if name in aliases:
        return aliases[name]
    for prefix in ("drop", "random_keep_"):
        if name.startswith(prefix):
            tail = name[len(prefix):].split("_", 1)[0]
            try:
                value = float(tail)
            except ValueError:
                return None
            return value / 100.0 if value > 1.0 else value
    return None


def build_prompt_variants(
    fixations: np.ndarray,
    specs: Iterable[VariantSpec],
    image_name: str,
    seed: int,
) -> list[PromptVariant]:
    variants: list[PromptVariant] = []
    for spec in specs:
        name = spec.name
        if name in {"all", "all_filtered"}:
            points = fixations[:, :2].astype(np.float32)
        elif name in {"single_top", "top_duration_1"}:
            points = _top_duration(fixations, 1)
        elif name.startswith("top_duration_"):
            k = int(name.rsplit("_", 1)[1])
            points = _top_duration(fixations, k)
        elif name.startswith("cluster_"):
            k = int(name.rsplit("_", 1)[1])
            points = _simple_kmeans_centers(fixations[:, :2], k)
        elif name == "centroid":
            points = _weighted_centroid(fixations)
        else:
            keep_ratio = _drop_ratio_from_name(name)
            if keep_ratio is None:
                raise ValueError(f"Unknown prompt variant: {name!r}")
            v_seed = _stable_seed(seed, image_name, name)
            points = _random_keep(fixations, keep_ratio, seed=v_seed)

        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        points = np.clip(points, 0.0, 1.0)
        variants.append(PromptVariant(name=name, weight=spec.weight, points=points))

    return variants


def predict_prob_grounding(
    model: torch.nn.Module,
    sample: dict,
    points: np.ndarray,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, float, int]:
    orig_h, orig_w = sample["orig_size"]
    prompt_gen = FixedPointPromptGenerator(points)
    batch = collate_for_sam3([sample], prompt_gen, device, training=False)
    move_batch_to_device(batch, device)

    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        out = run_model_grounding(model, batch, device)

    pred_logits = out["pred_logits"].detach()
    pred_masks = out["pred_masks"].detach()

    scores = pred_logits[0].sigmoid().float().squeeze()
    if scores.ndim == 0:
        scores = scores.reshape(1)
    best_idx = int(torch.argmax(scores).item())
    best_score = float(scores[best_idx].item())

    mask_logits = pred_masks[0, best_idx].float().cpu()
    while mask_logits.ndim > 2 and mask_logits.shape[0] == 1:
        mask_logits = mask_logits.squeeze(0)
    if mask_logits.ndim != 2:
        mask_logits = mask_logits.squeeze()
    mask_prob = mask_logits.sigmoid().numpy()
    mask_prob_orig = sk_resize(
        mask_prob,
        (orig_h, orig_w),
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    ).astype(np.float32)
    mask_prob_orig = np.clip(mask_prob_orig, 0.0, 1.0)
    return mask_prob_orig, best_score, best_idx


def predict_probabilities_grounding_batched(
    model: torch.nn.Module,
    sample: dict,
    variants: list[PromptVariant],
    device: torch.device,
    use_amp: bool,
) -> tuple[list[np.ndarray], list[float], list[int]]:

    if not variants:
        raise ValueError("At least one prompt hypothesis is required.")

    orig_h, orig_w = sample["orig_size"]
    empty_points = np.zeros((0, 2), dtype=np.float32)
    prompt_generator = FixedPointPromptGenerator(empty_points)
    batch = collate_for_sam3([sample], prompt_generator, device, training=False)
    find_input = batch.find_inputs[0]

    num_hypotheses = len(variants)
    max_points = max(len(variant.points) for variant in variants)
    points = torch.zeros(max_points, num_hypotheses, 2, dtype=torch.float32)
    points_mask = torch.ones(num_hypotheses, max_points, dtype=torch.bool)
    for hypothesis_index, variant in enumerate(variants):
        num_points = len(variant.points)
        if num_points == 0:
            continue
        points[:num_points, hypothesis_index] = torch.as_tensor(
            variant.points,
            dtype=torch.float32,
        )
        points_mask[hypothesis_index, :num_points] = False

    image_id = int(find_input.img_ids[0].item())
    text_id = int(find_input.text_ids[0].item())
    find_input.img_ids = torch.full(
        (num_hypotheses,), image_id, dtype=torch.long
    )
    find_input.text_ids = torch.full(
        (num_hypotheses,), text_id, dtype=torch.long
    )
    find_input.input_points = points
    find_input.input_points_mask = points_mask
    find_input.input_boxes = torch.zeros(
        0, num_hypotheses, 4, dtype=torch.float32
    )
    find_input.input_boxes_mask = torch.zeros(
        num_hypotheses, 0, dtype=torch.bool
    )
    find_input.input_boxes_label = torch.zeros(
        0, num_hypotheses, dtype=torch.long
    )
    move_batch_to_device(batch, device)

    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=amp_enabled,
    ):
        output = run_model_grounding_top1_masks(model, batch, device)
    best_indices = output["best_query_indices"]
    best_scores = output["best_query_scores"]


    mask_logits_np = output["pred_masks"][:, 0].float().cpu()
    score_and_index_np = torch.stack(
        (best_scores.float(), best_indices.float()), dim=1
    ).cpu().numpy()

    probabilities: list[np.ndarray] = []
    for mask_logits in mask_logits_np:
        while mask_logits.ndim > 2 and mask_logits.shape[0] == 1:
            mask_logits = mask_logits.squeeze(0)
        if mask_logits.ndim != 2:
            mask_logits = mask_logits.squeeze()
        mask_probability = mask_logits.sigmoid().numpy()
        original_probability = sk_resize(
            mask_probability,
            (orig_h, orig_w),
            order=1,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float32)
        probabilities.append(np.clip(original_probability, 0.0, 1.0))

    return (
        probabilities,
        score_and_index_np[:, 0].astype(float).tolist(),
        score_and_index_np[:, 1].astype(int).tolist(),
    )


def fuse_probabilities(
    probs: list[np.ndarray],
    base_weights: list[float],
    scores: list[float],
    score_power: float,
    min_score_weight: float,
) -> tuple[np.ndarray, list[float]]:
    if not probs:
        raise ValueError("No probabilities to fuse.")
    effective: list[float] = []
    for weight, score in zip(base_weights, scores):
        score_factor = max(float(score), float(min_score_weight)) ** float(score_power)
        effective.append(float(weight) * score_factor)
    denom = max(float(sum(effective)), 1e-12)
    fused = np.zeros_like(probs[0], dtype=np.float32)
    for prob, weight in zip(probs, effective):
        fused += prob.astype(np.float32) * float(weight / denom)
    return np.clip(fused, 0.0, 1.0), effective


def resolve_datasets(args, cfg) -> list[tuple[str, object, Path]]:

    requests: list[tuple[str, str | None]] = []
    known = set(list_praNet_test_sources())

    if args.dataset == "all":
        requests = [(name, None) for name in list_praNet_test_sources()]
    elif args.dataset in known:
        requests = [(args.dataset, None)]
    elif Path(args.dataset).exists():
        requests = [(Path(args.dataset).name, args.dataset)]
    else:
        raise ValueError(
            f"Unknown dataset {args.dataset!r}. Use one of {list_praNet_test_sources()!r}, "
            "'all', or pass a dataset directory path."
        )

    resolved = []
    for name, root_override in requests:
        if root_override is None:
            root = get_praNet_dataset_root(name)
            ds = build_praNet_test_dataset(
                name,
                image_size=cfg.MODEL.IMAGE_SIZE,
                split_mode=args.split_mode,
                train_ratio=cfg.DATA.TRAIN_RATIO,
                val_ratio=cfg.DATA.VAL_RATIO,
                seed=cfg.DATA.SEED,
                no_bbox=True,
                no_mask=False,
            )
        else:
            root = Path(root_override)
            dataset_cls = get_dataset_cls(str(root))
            ds = dataset_cls(
                root=str(root),
                split="test",
                image_size=cfg.MODEL.IMAGE_SIZE,
                split_mode=args.split_mode,
                train_ratio=cfg.DATA.TRAIN_RATIO,
                val_ratio=cfg.DATA.VAL_RATIO,
                seed=cfg.DATA.SEED,
                no_bbox=True,
                no_mask=False,
            )
        resolved.append((name, ds, Path(root)))
    return resolved


@torch.no_grad()
def evaluate_dataset(
    cfg,
    model: torch.nn.Module,
    dataset_name: str,
    dataset,
    root: Path,
    args,
    variant_specs: list[VariantSpec],
    save_dir: Path,
) -> dict:
    device = torch.device(cfg.MODEL.DEVICE if torch.cuda.is_available() else "cpu")
    model.eval()

    all_preds: list[np.ndarray] = []
    all_gts: list[np.ndarray] = []
    per_image: list[dict] = []
    running_dice = 0.0

    enable_bbox_leak_check(str(root))
    try:
        pbar = tqdm(range(len(dataset)), desc=f"Ensemble {dataset_name}", unit="img")
        for idx in pbar:
            sample = dataset[idx]
            orig_h, orig_w = sample["orig_size"]
            gt = sample["mask_orig"].squeeze(0).numpy().astype(np.uint8)
            fixations = filter_fixations(
                sample["annotations"].get("fixations"),
                duration_filter=False,
            )

            variants = build_prompt_variants(
                fixations=fixations,
                specs=variant_specs,
                image_name=sample["image_name"],
                seed=args.seed,
            )

            probs, scores, query_indices = predict_probabilities_grounding_batched(
                model=model,
                sample=sample,
                variants=variants,
                device=device,
                use_amp=args.amp,
            )
            base_weights = [variant.weight for variant in variants]
            point_counts = [int(len(variant.points)) for variant in variants]

            fused_prob, effective_weights = fuse_probabilities(
                probs,
                base_weights=base_weights,
                scores=scores,
                score_power=args.score_power,
                min_score_weight=args.min_score_weight,
            )
            mask = (fused_prob > cfg.TEST.CONFIDENCE_THRESHOLD).astype(np.uint8)

            all_preds.append(mask)
            all_gts.append(gt)

            inter = (mask.astype(bool) & gt.astype(bool)).sum()
            single_dice = (2 * inter + 1) / (mask.sum() + gt.sum() + 1)
            running_dice += float(single_dice)
            pbar.set_postfix(dice=f"{running_dice / (idx + 1):.4f}")

            if args.save_per_image:
                per_image.append({
                    "image_name": sample["image_name"],
                    "dice": float(single_dice),
                    "num_filtered_fixations": int(len(fixations)),
                    "variant_names": [v.name for v in variants],
                    "variant_point_counts": point_counts,
                    "variant_scores": scores,
                    "variant_best_queries": query_indices,
                    "effective_weights": effective_weights,
                })

    finally:
        disable_bbox_leak_check()

    metrics = compute_segmentation_metrics(all_preds, all_gts)
    ckpt_name = Path(cfg.TEST.CHECKPOINT).stem if cfg.TEST.CHECKPOINT else Path(cfg.MODEL.CHECKPOINT_PATH).stem
    result = {
        "pipeline": "grounding",
        "method": "prompt_ensemble",
        "dataset": dataset_name,
        "dataset_root": str(root),
        "num_images": len(dataset),
        "checkpoint": cfg.TEST.CHECKPOINT,
        "base_checkpoint": cfg.MODEL.CHECKPOINT_PATH,
        "duration_filter": bool(args.duration_filter),
        "fixation_type_filter": "all",
        "confidence_threshold": float(cfg.TEST.CONFIDENCE_THRESHOLD),
        "score_power": float(args.score_power),
        "min_score_weight": float(args.min_score_weight),
        "max_points": -1,
        "min_keep": 1,
        "backbone_cache": "once_per_image",
        "hypothesis_execution": "single_batch",
        "mask_queries_per_hypothesis": 1,
        "variants": [{"name": v.name, "weight": v.weight} for v in variant_specs],
        "metrics": metrics,
    }
    if args.save_per_image:
        result["per_image"] = per_image

    save_dir.mkdir(parents=True, exist_ok=True)
    fname = (
        f"{ckpt_name}_prompt_ensemble_{_slug(dataset_name)}"
        f"_thr{float(cfg.TEST.CONFIDENCE_THRESHOLD):.2f}"
        "_dur"
        "_all.json"
    )
    out_path = save_dir / fname
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logging.info("Saved %s", out_path)
    return result


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SAM3 grounding prompt-ensemble evaluation")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset", default="all",
                   help="PraNet test name, 'all', or a dataset directory path.")
    p.add_argument("--split-mode", default="file", choices=["file", "random"])
    p.add_argument("--checkpoint", required=True,
                   help="Trained checkpoint loaded on top of MODEL.CHECKPOINT_PATH.")
    p.add_argument("--model-checkpoint", default=None,
                   help="Override MODEL.CHECKPOINT_PATH, e.g. checkpoint/sam3.pt.")
    p.add_argument("--output-dir", default="outputs/prompt_ensemble")
    p.add_argument("--device", default="cuda")
    p.add_argument("--image-size", type=int, default=1008)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--duration-filter", type=_str2bool, default=True)
    p.add_argument("--variants", default="default",
                   help="default, quick, or comma list like name:weight,name:weight.")
    p.add_argument("--score-power", type=float, default=0.5,
                   help="0 uses fixed weights only; 0.5 softly upweights high-score variants.")
    p.add_argument("--min-score-weight", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", type=_str2bool, default=True)
    p.add_argument("--save-per-image", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    args.duration_filter = False
    logging.basicConfig(level=getattr(logging, args.log_level.upper()),
                        format="[%(levelname)s] %(message)s")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Refusing to silently evaluate base SAM3."
        )

    overrides = [
        "MODEL.PIPELINE", "grounding",
        "MODEL.DEVICE", args.device,
        "MODEL.IMAGE_SIZE", str(args.image_size),
        "PROMPT.TYPE", "point",
        "PROMPT.NUM_POINTS", "-1",
        "PROMPT.SAMPLE_STRATEGY", "first",
        "PROMPT.POINT_SOURCE", "fixation",
        "PROMPT.BOX_SOURCE", "bbox",
        "PROMPT.DURATION_FILTER", str(bool(args.duration_filter)),
        "PROMPT.FIXATION_TYPE_FILTER", "all",
        "DATA.SPLIT_MODE", args.split_mode,
        "DATA.SEED", str(args.seed),
        "TEST.CHECKPOINT", str(ckpt_path),
        "TEST.CONFIDENCE_THRESHOLD", str(args.threshold),
        "TEST.OUTPUT_DIR", args.output_dir,
    ]
    if args.model_checkpoint is not None:
        overrides += ["MODEL.CHECKPOINT_PATH", args.model_checkpoint]

    cfg = get_cfg_defaults()
    cfg.defrost()
    if not hasattr(cfg.PROMPT, "FIXATION_TYPE_FILTER"):
        cfg.PROMPT.FIXATION_TYPE_FILTER = "all"
    if args.config is not None:
        config_path = Path(args.config)
        if config_path.exists():
            cfg.merge_from_file(str(config_path))
        else:
            logging.warning("Config file not found at %s, using defaults", config_path)
    cfg.merge_from_list(overrides)
    cfg.freeze()
    variant_specs = parse_variant_spec(args.variants)

    logging.info("Prompt ensemble variants: %s",
                 ", ".join(f"{v.name}:{v.weight:g}" for v in variant_specs))
    logging.info(
        "Duration filter=%s, type filter=all, max points=-1, min keep=1",
        args.duration_filter,
    )

    device = torch.device(cfg.MODEL.DEVICE if torch.cuda.is_available() else "cpu")
    model = build_grounding_model(cfg, eval_mode=True).to(device)
    model.eval()

    datasets = resolve_datasets(args, cfg)
    multi_dataset = len(datasets) > 1
    output_dir = Path(args.output_dir)

    results = []
    for dataset_name, dataset, root in datasets:
        save_dir = output_dir / _slug(dataset_name) if multi_dataset else output_dir
        logging.info("Evaluating %s (%d images) from %s",
                     dataset_name, len(dataset), root)
        results.append(
            evaluate_dataset(
                cfg=cfg,
                model=model,
                dataset_name=dataset_name,
                dataset=dataset,
                root=root,
                args=args,
                variant_specs=variant_specs,
                save_dir=save_dir,
            )
        )

    if multi_dataset:
        macro = {}
        for key in ["dice", "iou", "precision", "recall", "assd", "hd95"]:
            values = [r["metrics"][key] for r in results]
            macro[key] = float(np.mean(values))
            macro[key + "_std_across_datasets"] = float(np.std(values))
        summary = {
            "method": "prompt_ensemble",
            "checkpoint": str(ckpt_path),
            "datasets": [
                {
                    "dataset": r["dataset"],
                    "num_images": r["num_images"],
                    "metrics": r["metrics"],
                }
                for r in results
            ],
            "macro_metrics": macro,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / f"{ckpt_path.stem}_prompt_ensemble_all_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logging.info("Saved summary %s", summary_path)

    print("\nPrompt Ensemble Results")
    print("=" * 56)
    for r in results:
        m = r["metrics"]
        print(
            f"{r['dataset']:>14s} | "
            f"Dice {m['dice']:.4f} | IoU {m['iou']:.4f} | "
            f"Precision {m['precision']:.4f} | Recall {m['recall']:.4f} | "
            f"ASSD {m['assd']:.2f}px | HD95 {m['hd95']:.2f}px"
        )


if __name__ == "__main__":
    main()
