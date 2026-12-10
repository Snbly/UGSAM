from __future__ import annotations

import numpy as np
import torch

from sam3.model.data_misc import (
    BatchedDatapoint,
    BatchedFindTarget,
    BatchedInferenceMetadata,
    FindStage,
)


def collate_for_sam3(
    batch: list[dict],
    prompt_generator,
    device: str | torch.device = "cuda",
    training: bool = True,
) -> BatchedDatapoint:

    B = len(batch)
    S = 1008


    img_batch = torch.stack([s["image"] for s in batch])


    all_boxes: list[torch.Tensor] = []
    all_box_labels: list[torch.Tensor] = []
    all_points: list[torch.Tensor] = []
    all_point_labels: list[torch.Tensor] = []
    all_target_boxes: list[torch.Tensor] = []
    all_segments: list[torch.Tensor] = []
    all_orig_sizes: list[tuple[int, int]] = []

    for sample in batch:
        image_info = {
            "image_name": sample["image_name"],
            "width": sample["orig_size"][1],
            "height": sample["orig_size"][0],
        }
        prompt_data = prompt_generator.generate(image_info, sample["annotations"])


        boxes_arr = prompt_data.get("boxes")
        box_lbl = prompt_data.get("box_labels")
        if boxes_arr is None or len(boxes_arr) == 0:
            all_boxes.append(torch.zeros(0, 4))
            all_box_labels.append(torch.zeros(0, dtype=torch.long))
        else:
            all_boxes.append(torch.from_numpy(boxes_arr).float())
            all_box_labels.append(
                torch.from_numpy(box_lbl).long()
                if box_lbl is not None
                else torch.ones(len(boxes_arr), dtype=torch.long)
            )


        pts_arr = prompt_data.get("points")
        pt_lbl = prompt_data.get("point_labels")
        if pts_arr is None or len(pts_arr) == 0:
            all_points.append(torch.zeros(0, 2))
            all_point_labels.append(torch.zeros(0, dtype=torch.long))
        else:
            all_points.append(torch.from_numpy(pts_arr).float())
            all_point_labels.append(
                torch.from_numpy(pt_lbl).long()
                if pt_lbl is not None
                else torch.ones(len(pts_arr), dtype=torch.long)
            )


        if training:
            mask_np = sample["mask"].squeeze(0).numpy()
            ys, xs = np.where(mask_np > 0.5)
            if len(xs) > 0:
                x1, x2 = xs.min(), xs.max()
                y1, y2 = ys.min(), ys.max()
                cx = float((x1 + x2) / 2.0) / S
                cy = float((y1 + y2) / 2.0) / S
                bw = float(x2 - x1) / S
                bh = float(y2 - y1) / S
                target_box = torch.tensor([cx, cy, bw, bh], dtype=torch.float32)
            else:
                target_box = torch.zeros(4, dtype=torch.float32)
            all_segments.append(sample["mask"].squeeze(0).bool())
        else:

            target_box = torch.zeros(4, dtype=torch.float32)
            all_segments.append(torch.zeros(S, S, dtype=torch.bool))

        all_target_boxes.append(target_box)
        all_orig_sizes.append(sample["orig_size"])


    def _pad_seq_first(tensors: list[torch.Tensor], max_n: int,
                       pad_val: float) -> torch.Tensor:
        padded = []
        for t in tensors:
            if t.shape[0] < max_n:
                sh = list(t.shape)
                sh[0] = max_n - t.shape[0]
                t = torch.cat([t, t.new_full(sh, pad_val)])
            padded.append(t)
        return torch.stack(padded, dim=1)

    def _pad_mask(tensors: list[torch.Tensor], max_n: int) -> torch.Tensor:
        mask = torch.zeros(len(tensors), max_n, dtype=torch.bool)
        for i, t in enumerate(tensors):
            mask[i, t.shape[0]:] = True
        return mask

    max_boxes = max(b.shape[0] for b in all_boxes) if all_boxes else 0
    max_points = max(p.shape[0] for p in all_points) if all_points else 0

    input_boxes = _pad_seq_first(all_boxes, max_boxes, 0.0) if max_boxes > 0 else torch.zeros(0, B, 4)
    input_boxes_label = _pad_seq_first(all_box_labels, max_boxes, 0) if max_boxes > 0 else torch.zeros(0, B, dtype=torch.long)
    input_boxes_mask = _pad_mask(all_boxes, max_boxes) if max_boxes > 0 else torch.zeros(B, 0, dtype=torch.bool)

    input_points = _pad_seq_first(all_points, max_points, 0.0) if max_points > 0 else torch.zeros(0, B, 2)
    input_points_mask = _pad_mask(all_points, max_points) if max_points > 0 else torch.zeros(B, 0, dtype=torch.bool)


    find_stage = FindStage(
        img_ids=torch.arange(B, dtype=torch.long),
        text_ids=torch.zeros(B, dtype=torch.long),
        input_boxes=input_boxes,
        input_boxes_mask=input_boxes_mask,
        input_boxes_label=input_boxes_label,
        input_points=input_points,
        input_points_mask=input_points_mask,
    )


    target_boxes_packed = torch.stack(all_target_boxes)
    target_boxes_padded = target_boxes_packed.unsqueeze(1)
    target_segments = torch.stack(all_segments)

    find_target = BatchedFindTarget(
        num_boxes=torch.ones(B, dtype=torch.long),
        boxes=target_boxes_packed,
        boxes_padded=target_boxes_padded,
        repeated_boxes=target_boxes_packed.clone(),
        segments=target_segments,
        semantic_segments=None,
        is_valid_segment=torch.ones(B, dtype=torch.bool),
        is_exhaustive=torch.ones(B, dtype=torch.bool),
        object_ids=torch.arange(B, dtype=torch.long),
        object_ids_padded=torch.arange(B, dtype=torch.long).unsqueeze(1),
    )


    find_metadata = BatchedInferenceMetadata(
        coco_image_id=torch.arange(B, dtype=torch.long),
        original_image_id=torch.arange(B, dtype=torch.long),
        original_category_id=torch.ones(B, dtype=torch.int),
        original_size=torch.tensor(
            [[s[0], s[1]] for s in all_orig_sizes], dtype=torch.long
        ),
        object_id=torch.zeros(B, dtype=torch.long),
        frame_index=torch.zeros(B, dtype=torch.long),
        is_conditioning_only=[None] * B,
    )


    return BatchedDatapoint(
        img_batch=img_batch,
        find_text_batch=[""],
        find_inputs=[find_stage],
        find_targets=[find_target],
        find_metadatas=[find_metadata],
    )
