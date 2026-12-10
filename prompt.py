from __future__ import annotations

import numpy as np


class PointPromptGenerator:


    def generate(self, image_info: dict, annotations: dict) -> dict:
        del image_info
        fixations = annotations.get("fixations")
        if fixations is None or len(fixations) == 0:
            return {}
        points = np.asarray(fixations, dtype=np.float32)
        if points.ndim == 1:
            points = points.reshape(1, -1)
        points = points[:, :2]
        return {
            "points": points,
            "point_labels": np.ones(len(points), dtype=np.int64),
        }


__all__ = ["PointPromptGenerator"]
