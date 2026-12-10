from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def _surface_distances(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:

    footprint = generate_binary_structure(source.ndim, 1)
    source_surface = source ^ binary_erosion(source, structure=footprint, iterations=1)
    target_surface = target ^ binary_erosion(target, structure=footprint, iterations=1)
    target_distance = distance_transform_edt(~target_surface)
    return target_distance[source_surface]


def compute_surface_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[float, float]:

    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shapes must match, got {pred.shape} and {gt.shape}")
    if pred.ndim < 1:
        raise ValueError("Masks must have at least one dimension")

    pred_nonempty = bool(np.any(pred))
    gt_nonempty = bool(np.any(gt))
    if not pred_nonempty and not gt_nonempty:
        return 0.0, 0.0
    if not pred_nonempty or not gt_nonempty:
        diagonal = float(np.linalg.norm(np.asarray(pred.shape, dtype=np.float64)))
        return diagonal, diagonal

    pred_to_gt = _surface_distances(pred, gt)
    gt_to_pred = _surface_distances(gt, pred)
    distances = np.concatenate((pred_to_gt, gt_to_pred))
    assd = 0.5 * (float(np.mean(pred_to_gt)) + float(np.mean(gt_to_pred)))
    return assd, float(np.percentile(distances, 95))


def compute_segmentation_metrics(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
    eps: float = 1e-7,
) -> dict[str, float]:

    assert len(pred_masks) == len(gt_masks)
    N = len(pred_masks)

    dices = np.empty(N, dtype=np.float64)
    ious = np.empty(N, dtype=np.float64)
    precisions = np.empty(N, dtype=np.float64)
    recalls = np.empty(N, dtype=np.float64)
    assds = np.empty(N, dtype=np.float64)
    hd95s = np.empty(N, dtype=np.float64)

    for i in range(N):
        pred = pred_masks[i].astype(bool)
        gt = gt_masks[i].astype(bool)

        inter = np.sum(pred & gt, dtype=np.float64)
        pred_sum = np.sum(pred, dtype=np.float64)
        gt_sum = np.sum(gt, dtype=np.float64)
        union = pred_sum + gt_sum - inter

        ious[i] = inter / (union + eps)
        dices[i] = (2.0 * inter) / (pred_sum + gt_sum + eps)
        precisions[i] = inter / (pred_sum + eps)
        recalls[i] = inter / (gt_sum + eps)
        assds[i], hd95s[i] = compute_surface_metrics(pred, gt)

    return {
        "dice": float(np.mean(dices)),
        "dice_std": float(np.std(dices)),
        "dice_min": float(np.min(dices)),
        "dice_max": float(np.max(dices)),
        "iou": float(np.mean(ious)),
        "iou_std": float(np.std(ious)),
        "iou_min": float(np.min(ious)),
        "iou_max": float(np.max(ious)),
        "precision": float(np.mean(precisions)),
        "precision_std": float(np.std(precisions)),
        "precision_min": float(np.min(precisions)),
        "precision_max": float(np.max(precisions)),
        "recall": float(np.mean(recalls)),
        "recall_std": float(np.std(recalls)),
        "recall_min": float(np.min(recalls)),
        "recall_max": float(np.max(recalls)),
        "assd": float(np.mean(assds)),
        "assd_std": float(np.std(assds)),
        "assd_min": float(np.min(assds)),
        "assd_max": float(np.max(assds)),
        "hd95": float(np.mean(hd95s)),
        "hd95_std": float(np.std(hd95s)),
        "hd95_min": float(np.min(hd95s)),
        "hd95_max": float(np.max(hd95s)),
    }
