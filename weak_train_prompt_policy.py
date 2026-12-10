#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from yacs.config import CfgNode as CN

from dataset import CVCClinicDBDataset, KvasirSEGDataset, MedicalSegDataset, PraNetConcatDataset
from prompt import PointPromptGenerator
from training_utils import (
    build_grounding_model,
    build_loss_wrapper,
    build_optimizer,
    freeze_backbone,
    seed_worker,
    set_seed,
    train_epoch,
)
from utils import Logger, save_checkpoint
from weak_supervision import (
    build_partial_labels,
    disable_mask_leak_check,
    enable_mask_leak_check,
    generate_gaze_heatmap,
)


DEFAULT_POLICY_SPEC = (
    "all_filtered:0.35,"
    "drop70:0.25,"
    "drop50:0.15,"
    "top_duration_3:0.10,"
    "cluster_3:0.10,"
    "single_top:0.05"
)
DATASET_BASE = Path(__file__).resolve().parent.parent / "datasets"


def _identity_collate(batch):
    return batch


@dataclass(frozen=True)
class PromptPolicySpec:
    name: str
    probability: float


def _str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def _stable_seed(base_seed: int, *parts: str) -> int:
    token = "::".join(parts).encode("utf-8")
    return (int(base_seed) + zlib.crc32(token)) % (2**32 - 1)


def parse_policy_spec(spec: str) -> list[PromptPolicySpec]:

    if spec == "default":
        spec = DEFAULT_POLICY_SPEC

    policies: list[PromptPolicySpec] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, probability_text = item.split(":", 1)
            probability = float(probability_text)
        else:
            name, probability = item, 1.0
        if probability <= 0:
            raise ValueError(f"Policy probability must be positive: {item!r}")
        policies.append(PromptPolicySpec(name.strip(), probability))

    if not policies:
        raise ValueError("At least one prompt policy is required.")
    total = sum(policy.probability for policy in policies)
    return [PromptPolicySpec(policy.name, policy.probability / total) for policy in policies]


def _duration_order(fixations: np.ndarray) -> np.ndarray:
    if len(fixations) == 0:
        return np.zeros(0, dtype=np.int64)
    if fixations.shape[1] >= 3:
        return np.argsort(-fixations[:, 2], kind="mergesort")
    return np.arange(len(fixations), dtype=np.int64)


def _random_keep(
    fixations: np.ndarray,
    keep_ratio: float,
    rng: np.random.RandomState,
) -> np.ndarray:

    count = len(fixations)
    if count == 0:
        return fixations
    keep_count = min(count, max(1, int(round(count * keep_ratio))))
    if keep_count >= count:
        return fixations
    indices = np.sort(rng.choice(count, keep_count, replace=False))
    return fixations[indices]


def _simple_kmeans_centers(coords: np.ndarray, k: int, iterations: int = 8) -> np.ndarray:

    coords = np.asarray(coords, dtype=np.float32)
    count = len(coords)
    if count == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if k >= count:
        return coords.copy()

    k = max(1, int(k))
    centroid = coords.mean(axis=0, keepdims=True)
    selected = [int(np.argmin(np.sum((coords - centroid) ** 2, axis=1)))]
    while len(selected) < k:
        selected_coords = coords[selected]
        squared_distance = np.min(
            np.sum((coords[:, None, :] - selected_coords[None, :, :]) ** 2, axis=2),
            axis=1,
        )
        selected.append(int(np.argmax(squared_distance)))

    centers = coords[selected].copy()
    for _ in range(iterations):
        squared_distance = np.sum((coords[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(squared_distance, axis=1)
        new_centers = centers.copy()
        for cluster_index in range(k):
            members = coords[labels == cluster_index]
            if len(members) > 0:
                new_centers[cluster_index] = members.mean(axis=0)
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return np.clip(centers, 0.0, 1.0).astype(np.float32)


def _drop_ratio_from_name(name: str) -> float | None:
    aliases = {"drop70": 0.70, "drop50": 0.50, "random_keep_70": 0.70, "random_keep_50": 0.50}
    if name in aliases:
        return aliases[name]
    for prefix in ("drop", "random_keep_"):
        if name.startswith(prefix):
            token = name[len(prefix):].split("_", 1)[0]
            try:
                value = float(token)
            except ValueError:
                return None
            return value / 100.0 if value > 1.0 else value
    return None


def apply_prompt_policy(
    fixations: np.ndarray,
    policy_name: str,
    rng: np.random.RandomState,
) -> np.ndarray:

    if fixations is None or len(fixations) == 0:
        return fixations
    array = np.asarray(fixations, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)

    if policy_name in {"all", "all_filtered"}:
        return array
    if policy_name in {"single_top", "top_duration_1"}:
        return array[_duration_order(array)[:1]]
    if policy_name.startswith("top_duration_"):
        count = int(policy_name.rsplit("_", 1)[1])
        order = _duration_order(array)
        return array[order[: min(count, len(order))]]
    if policy_name.startswith("cluster_"):
        count = int(policy_name.rsplit("_", 1)[1])
        centers = _simple_kmeans_centers(array[:, :2], count)
        if array.shape[1] <= 2:
            return centers
        duration = np.full((len(centers), 1), float(np.mean(array[:, 2])), dtype=np.float32)
        if array.shape[1] >= 4:
            type_code = np.full((len(centers), 1), -1.0, dtype=np.float32)
            return np.concatenate([centers, duration, type_code], axis=1)
        return np.concatenate([centers, duration], axis=1)

    keep_ratio = _drop_ratio_from_name(policy_name)
    if keep_ratio is not None:
        return _random_keep(array, keep_ratio, rng)
    raise ValueError(f"Unknown prompt policy: {policy_name!r}")


class PromptPolicyHeatmapWrapper(torch.utils.data.Dataset):


    def __init__(
        self,
        base_dataset,
        *,
        sigma_ratio: float,
        gamma: float,
        eps: float,
        tau_core: float,
        tau_bg: float,
        bg_min_distance_ratio: float,
        policy_spec: str,
        seed: int,
    ) -> None:
        self._base = base_dataset
        self._sigma_ratio = sigma_ratio
        self._gamma = gamma
        self._eps = eps
        self._tau_core = tau_core
        self._tau_bg = tau_bg
        self._bg_min_distance_ratio = bg_min_distance_ratio
        self._policies = parse_policy_spec(policy_spec)
        self._policy_names = [policy.name for policy in self._policies]
        self._policy_probabilities = np.array(
            [policy.probability for policy in self._policies], dtype=np.float64
        )
        self._rng = np.random.RandomState(
            _stable_seed(seed, str(base_dataset.root), base_dataset.split, "prompt_policy")
        )

    def __len__(self) -> int:
        return len(self._base)

    @property
    def policy_summary(self) -> str:
        return ", ".join(
            f"{policy.name}:{policy.probability:.3f}" for policy in self._policies
        )

    def __getitem__(self, index: int) -> dict:
        image_path, _mask_path = self._base.samples[index]
        image = MedicalSegDataset._load_image_pil(image_path)
        original_width, original_height = image.size
        image_tensor = self._base.image_transforms(image)
        annotations = self._base._load_annotations(index)
        fixations = annotations.get("fixations")

        if fixations is not None and len(fixations) > 0:
            fixations = np.asarray(fixations, dtype=np.float32)
            heatmap = generate_gaze_heatmap(
                fixations,
                original_height,
                original_width,
                self._sigma_ratio,
                self._gamma,
                self._eps,
            )
            points_px = fixations[:, :2] * np.array([original_width, original_height])
            partial_label, valid_mask, stats = build_partial_labels(
                heatmap,
                points_px,
                self._tau_core,
                self._tau_bg,
                self._bg_min_distance_ratio * min(original_height, original_width),
            )
            policy_index = int(
                self._rng.choice(len(self._policy_names), p=self._policy_probabilities)
            )
            policy_name = self._policy_names[policy_index]
            prompt_fixations = apply_prompt_policy(fixations, policy_name, self._rng)
            annotations["fixations"] = prompt_fixations
            stats.update(
                prompt_policy=policy_name,
                num_prompt_points=int(len(prompt_fixations)),
                num_prompt_before_policy=int(len(fixations)),
            )
            skip = False
        else:
            partial_label = np.zeros((original_height, original_width), dtype=np.uint8)
            valid_mask = np.zeros((original_height, original_width), dtype=bool)
            stats = {
                "num_pos": 0,
                "num_bg": 0,
                "num_ignore": original_height * original_width,
                "valid_ratio": 0.0,
                "prompt_policy": "none",
                "num_prompt_points": 0,
                "num_prompt_before_policy": 0,
            }
            skip = True

        partial_tensor = torch.from_numpy(partial_label).unsqueeze(0).float()
        valid_tensor = torch.from_numpy(valid_mask).unsqueeze(0)
        resize = torchvision.transforms.v2.Resize(
            (self._base.image_size, self._base.image_size),
            interpolation=torchvision.transforms.v2.InterpolationMode.NEAREST,
        )
        annotations["orig_size"] = (original_height, original_width)
        annotations["mask"] = partial_label
        return {
            "image": image_tensor,
            "mask": resize(partial_tensor),
            "mask_orig": partial_tensor,
            "valid_mask": valid_tensor,
            "valid_mask_resized": resize(valid_tensor),
            "partial_stats": stats,
            "skip_sample": skip,
            "orig_size": (original_height, original_width),
            "image_name": image_path.name,
            "annotations": annotations,
        }


def build_train_dataset(cfg: CN) -> PraNetConcatDataset:
    wrapped = []
    for dataset_name, dataset_class in (
        ("Kvasir-SEG", KvasirSEGDataset),
        ("CVC-ClinicDB", CVCClinicDBDataset),
    ):
        base_dataset = dataset_class(
            root=str(DATASET_BASE / dataset_name),
            split="train",
            image_size=cfg.MODEL.IMAGE_SIZE,
            split_mode="file",
            no_bbox=True,
            no_mask=True,
        )
        if base_dataset.split != "train":
            raise RuntimeError(f"Training dataset unexpectedly uses split={base_dataset.split!r}")
        dataset = PromptPolicyHeatmapWrapper(
            base_dataset,
            sigma_ratio=cfg.TRAIN.PARTIAL_SIGMA_RATIO,
            gamma=cfg.TRAIN.PARTIAL_GAMMA,
            eps=cfg.TRAIN.PARTIAL_EPS,
            tau_core=cfg.TRAIN.PARTIAL_TAU_CORE,
            tau_bg=cfg.TRAIN.PARTIAL_TAU_BG,
            bg_min_distance_ratio=cfg.TRAIN.PARTIAL_BG_MIN_DISTANCE_RATIO,
            policy_spec=cfg.TRAIN.PROMPT_POLICY_SPEC,
            seed=cfg.DATA.SEED,
        )
        wrapped.append(dataset)
        logging.info("%s prompt policies: %s", dataset_name, dataset.policy_summary)

    logging.info(
        "PraNet training split: Kvasir-SEG (%d) + CVC-ClinicDB (%d) = %d samples",
        len(wrapped[0]),
        len(wrapped[1]),
        len(wrapped[0]) + len(wrapped[1]),
    )
    return PraNetConcatDataset(wrapped)


def weak_train_prompt_policy(cfg: CN) -> torch.nn.Module:

    set_seed(cfg.TRAIN.SEED)
    generator = torch.Generator().manual_seed(cfg.TRAIN.SEED)
    device = torch.device(cfg.MODEL.DEVICE if torch.cuda.is_available() else "cpu")

    model = build_grounding_model(cfg, eval_mode=False).to(device)
    freeze_backbone(model)
    optimizer = build_optimizer(model, cfg)
    loss_wrapper = build_loss_wrapper(cfg).to(device)
    dataset = build_train_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.DATA.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.DATA.NUM_WORKERS,
        pin_memory=cfg.DATA.PIN_MEMORY,
        collate_fn=_identity_collate,
        generator=generator,
        worker_init_fn=seed_worker,
    )
    prompt_generator = PointPromptGenerator()
    logger = Logger(cfg.TRAIN.OUTPUT_DIR)

    epoch = 1
    loss = train_epoch(
        model,
        loader,
        loss_wrapper,
        optimizer,
        prompt_generator,
        device,
        cfg,
        epoch,
    )
    logger.log_scalar("train/loss", loss, epoch)
    logging.info("Epoch %d | train %.4f | lr %.2e", epoch, loss, optimizer.param_groups[0]["lr"])
    if epoch % cfg.TRAIN.SAVE_INTERVAL == 0:
        save_checkpoint(
            model,
            optimizer,
            epoch,
            cfg.TRAIN.OUTPUT_DIR,
            name="prompt_policy_epoch001_point_fixation",
            save_optimizer=False,
        )

    save_checkpoint(
        model,
        optimizer,
        epoch,
        cfg.TRAIN.OUTPUT_DIR,
        name="prompt_policy_last_point_fixation",
        save_optimizer=False,
    )
    return model


def weak_train_prompt_policy_cli(
    *,
    config_path: str,
    overrides: list[str],
    sigma_ratio: float,
    gamma: float,
    eps: float,
    tau_core: float,
    tau_bg: float,
    bg_min_distance_ratio: float,
    policy_spec: str,
) -> torch.nn.Module:

    from config import get_cfg_defaults

    cfg = get_cfg_defaults()
    config_file = Path(config_path)
    if config_file.exists():
        cfg.merge_from_file(str(config_file))
    if overrides:
        cfg.merge_from_list(overrides)


    cfg.MODEL.PIPELINE = "grounding"
    cfg.PROMPT.TYPE = "point"
    cfg.PROMPT.NUM_POINTS = -1
    cfg.PROMPT.DURATION_FILTER = True
    cfg.PROMPT.FIXATION_TYPE_FILTER = "all"
    cfg.TRAIN.LR_BACKBONE_RATIO = 1e-5
    cfg.TRAIN.FREEZE_BACKBONE = True
    cfg.TRAIN.EPOCHS = 1
    cfg.TRAIN.PARTIAL_SIGMA_RATIO = sigma_ratio
    cfg.TRAIN.PARTIAL_GAMMA = gamma
    cfg.TRAIN.PARTIAL_EPS = eps
    cfg.TRAIN.PARTIAL_TAU_CORE = tau_core
    cfg.TRAIN.PARTIAL_TAU_BG = tau_bg
    cfg.TRAIN.PARTIAL_BG_MIN_DISTANCE_RATIO = bg_min_distance_ratio
    cfg.TRAIN.PARTIAL_DURATION_FILTER = True
    cfg.TRAIN.PARTIAL_FIXATION_TYPE_FILTER = "all"
    cfg.TRAIN.PROMPT_POLICY_SPEC = policy_spec
    cfg.TRAIN.PROMPT_POLICY_MIN_KEEP = 1
    cfg.freeze()

    enable_mask_leak_check()
    try:
        return weak_train_prompt_policy(cfg)
    finally:
        disable_mask_leak_check()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UGSam prompt-policy weak training")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=1)
    parser.add_argument("--output-dir", default="checkpoints/main")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--amp", type=_str2bool, default=True)
    parser.add_argument("--sigma-ratio", type=float, default=0.035)
    parser.add_argument("--gamma", type=float, default=1.8)
    parser.add_argument("--heatmap-eps", type=float, default=1e-6)
    parser.add_argument("--tau-core", type=float, default=0.40)
    parser.add_argument("--tau-bg", type=float, default=0.05)
    parser.add_argument("--bg-min-distance-ratio", type=float, default=0.06)
    parser.add_argument("--policy-spec", default=DEFAULT_POLICY_SPEC)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    overrides = [
        "MODEL.DEVICE", args.device,
        "DATA.BATCH_SIZE", str(args.batch_size),
        "DATA.SEED", str(args.seed),
        "TRAIN.LR", str(args.lr),
        "TRAIN.ACCUM_STEPS", str(args.accum_steps),
        "TRAIN.LOG_INTERVAL", "10",
        "TRAIN.SAVE_INTERVAL", str(args.save_interval),
        "TRAIN.OUTPUT_DIR", args.output_dir,
        "TRAIN.SEED", str(args.seed),
        "TRAIN.AMP", str(args.amp),
        "LOSS.LOSS_BBOX", "0.0",
        "LOSS.LOSS_GIOU", "0.0",
        "LOSS.LOSS_MASK", "0.0",
        "LOSS.LOSS_DICE", "0.0",
        "LOSS.PRESENCE_LOSS", "0.0",
    ]
    weak_train_prompt_policy_cli(
        config_path=args.config,
        overrides=overrides,
        sigma_ratio=args.sigma_ratio,
        gamma=args.gamma,
        eps=args.heatmap_eps,
        tau_core=args.tau_core,
        tau_bg=args.tau_bg,
        bg_min_distance_ratio=args.bg_min_distance_ratio,
        policy_spec=args.policy_spec,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_POLICY_SPEC",
    "PromptPolicyHeatmapWrapper",
    "apply_prompt_policy",
    "parse_policy_spec",
    "weak_train_prompt_policy",
    "weak_train_prompt_policy_cli",
]
