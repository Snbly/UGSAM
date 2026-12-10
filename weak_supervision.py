from __future__ import annotations

import logging

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def generate_gaze_heatmap(
    fixations: np.ndarray,
    height: int,
    width: int,
    sigma_ratio: float,
    gamma: float,
    eps: float,
) -> np.ndarray:

    if len(fixations) == 0:
        return np.zeros((height, width), dtype=np.float32)

    points_px = fixations[:, :2] * np.array([width, height])
    if fixations.shape[1] >= 3:
        weights = np.log1p(fixations[:, 2].astype(np.float32))
        max_weight = weights.max()
        if max_weight > eps:
            weights = weights / (max_weight + eps)
    else:
        weights = np.ones(len(fixations), dtype=np.float32)

    sigma = sigma_ratio * min(width, height)
    yy, xx = np.ogrid[:height, :width]
    heatmap = np.zeros((height, width), dtype=np.float64)
    two_sigma_squared = 2.0 * float(sigma) * float(sigma)
    for point, weight in zip(points_px, weights):
        dx = xx - float(point[0])
        dy = yy - float(point[1])
        heatmap += float(weight) * np.exp(-(dx * dx + dy * dy) / two_sigma_squared)

    maximum = heatmap.max()
    if maximum > eps:
        heatmap = heatmap / (maximum + eps)
    return np.power(heatmap.astype(np.float32), gamma)


def build_partial_labels(
    heatmap: np.ndarray,
    fixations_px: np.ndarray,
    tau_core: float,
    tau_bg: float,
    bg_min_distance: float,
) -> tuple[np.ndarray, np.ndarray, dict]:

    height, width = heatmap.shape
    positive = heatmap >= tau_core

    if len(fixations_px) == 0:
        distance = np.full((height, width), np.inf, dtype=np.float32)
    else:
        points = np.round(fixations_px).astype(int)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        point_map = np.zeros((height, width), dtype=np.uint8)
        point_map[points[:, 1], points[:, 0]] = 1
        distance = distance_transform_edt(1 - point_map).astype(np.float32)

    background = (heatmap <= tau_bg) & (distance >= bg_min_distance)
    valid = positive | background
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[positive] = 1
    stats = {
        "num_pos": int(positive.sum()),
        "num_bg": int(background.sum()),
        "num_ignore": int((~valid).sum()),
        "valid_ratio": float(valid.sum()) / max(height * width, 1),
    }
    return labels, valid, stats


_ORIGINAL_IMAGE_OPEN = None


def enable_mask_leak_check() -> None:

    global _ORIGINAL_IMAGE_OPEN
    if _ORIGINAL_IMAGE_OPEN is not None:
        return
    _ORIGINAL_IMAGE_OPEN = Image.open

    def guarded_open(path, *args, **kwargs):
        normalized = str(path).replace("\\", "/").lower()
        if "/masks/" in normalized:
            raise RuntimeError(f"Ground-truth mask opened during weak training: {path}")
        return _ORIGINAL_IMAGE_OPEN(path, *args, **kwargs)

    Image.open = guarded_open
    logging.info("Ground-truth mask leak check enabled.")


def disable_mask_leak_check() -> None:

    global _ORIGINAL_IMAGE_OPEN
    if _ORIGINAL_IMAGE_OPEN is not None:
        Image.open = _ORIGINAL_IMAGE_OPEN
        _ORIGINAL_IMAGE_OPEN = None
        logging.info("Ground-truth mask leak check disabled.")


__all__ = [
    "build_partial_labels",
    "disable_mask_leak_check",
    "enable_mask_leak_check",
    "generate_gaze_heatmap",
]
