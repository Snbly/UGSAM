from __future__ import annotations

import torch
import torch.nn as nn
from sam3.model.data_misc import BatchedDatapoint
from sam3.model.geometry_encoders import Prompt


def run_model_grounding(
    model: nn.Module,
    batch: BatchedDatapoint,
    device: torch.device,
) -> dict:

    find_input = batch.find_inputs[0]
    find_target = batch.find_targets[0]

    backbone_output: dict = {"img_batch_all_stages": batch.img_batch}
    backbone_output.update(model.backbone.forward_image(batch.img_batch))


    text_output = model.backbone.forward_text(batch.find_text_batch, device=device)
    text_output["language_features"] = torch.zeros_like(text_output["language_features"])
    backbone_output.update(text_output)

    prompt_kwargs: dict = {}
    points = find_input.input_points
    if points is not None and points.numel() > 0 and points.shape[0] > 0:
        prompt_kwargs["point_embeddings"] = points
        prompt_kwargs["point_mask"] = find_input.input_points_mask
        prompt_kwargs["point_labels"] = torch.ones(
            points.shape[0],
            points.shape[1],
            dtype=torch.long,
            device=points.device,
        )

    geometric_prompt = Prompt(**prompt_kwargs)
    return model.forward_grounding(
        backbone_out=backbone_output,
        find_input=find_input,
        find_target=find_target,
        geometric_prompt=geometric_prompt.clone(),
    )


@torch.no_grad()
def run_model_grounding_top1_masks(
    model: nn.Module,
    batch: BatchedDatapoint,
    device: torch.device,
) -> dict:

    if model.training:
        raise RuntimeError("Top-1 mask grounding is an evaluation-only forward.")

    find_input = batch.find_inputs[0]

    backbone_output: dict = {"img_batch_all_stages": batch.img_batch}
    backbone_output.update(model.backbone.forward_image(batch.img_batch))

    text_output = model.backbone.forward_text(batch.find_text_batch, device=device)
    text_output["language_features"] = torch.zeros_like(text_output["language_features"])
    backbone_output.update(text_output)

    prompt_kwargs: dict = {}
    points = find_input.input_points
    if points is not None and points.numel() > 0 and points.shape[0] > 0:
        prompt_kwargs["point_embeddings"] = points
        prompt_kwargs["point_mask"] = find_input.input_points_mask
        prompt_kwargs["point_labels"] = torch.ones(
            points.shape[0],
            points.shape[1],
            dtype=torch.long,
            device=points.device,
        )
    geometric_prompt = Prompt(**prompt_kwargs)

    with torch.profiler.record_function("SAM3Image._encode_prompt"):
        prompt, prompt_mask, backbone_output = model._encode_prompt(
            backbone_output,
            find_input,
            geometric_prompt.clone(),
        )

    with torch.profiler.record_function("SAM3Image._run_encoder"):
        backbone_output, encoder_output, _ = model._run_encoder(
            backbone_output,
            find_input,
            prompt,
            prompt_mask,
        )

    output = {
        "encoder_hidden_states": encoder_output["encoder_hidden_states"],
        "prev_encoder_out": {
            "encoder_out": encoder_output,
            "backbone_out": backbone_output,
        },
    }
    with torch.profiler.record_function("SAM3Image._run_decoder"):
        output, decoded_queries = model._run_decoder(
            memory=output["encoder_hidden_states"],
            pos_embed=encoder_output["pos_embed"],
            src_mask=encoder_output["padding_mask"],
            out=output,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_output,
        )


    with torch.autocast(device_type=device.type, enabled=False):
        query_scores = output["pred_logits"].sigmoid()
    if query_scores.ndim == 3 and query_scores.shape[-1] == 1:
        query_scores = query_scores[..., 0]
    if query_scores.ndim != 2:
        raise RuntimeError(
            "Expected one grounding score per query with shape (B, Q) or "
            f"(B, Q, 1), got {tuple(output['pred_logits'].shape)}."
        )
    best_query_indices = query_scores.argmax(dim=1)
    gather_index = best_query_indices.view(1, -1, 1, 1).expand(
        decoded_queries.shape[0],
        decoded_queries.shape[1],
        1,
        decoded_queries.shape[-1],
    )
    top_queries = decoded_queries.gather(dim=2, index=gather_index)

    with torch.profiler.record_function("SAM3Image._run_segmentation_heads_top1"):
        segmentation_image_ids = find_input.img_ids
        if (
            "id_mapping" in backbone_output
            and backbone_output["id_mapping"] is not None
        ):
            segmentation_image_ids = backbone_output["id_mapping"][
                segmentation_image_ids
            ]
        model._run_segmentation_heads(
            out=output,
            backbone_out=backbone_output,
            img_ids=segmentation_image_ids,
            vis_feat_sizes=encoder_output["vis_feat_sizes"],
            encoder_hidden_states=output["encoder_hidden_states"],
            prompt=prompt,
            prompt_mask=prompt_mask,
            hs=top_queries,
        )

    output["best_query_indices"] = best_query_indices
    output["best_query_scores"] = query_scores.gather(
        1, best_query_indices[:, None]
    ).squeeze(1)
    return output


def forward_with_loss_grounding(
    model: nn.Module,
    batch: BatchedDatapoint,
    loss_wrapper: nn.Module,
    device: torch.device,
) -> dict:

    from sam3.model.model_misc import SAM3Output

    output_dict = run_model_grounding(model, batch, device)
    targets = model.back_convert(batch.find_targets[0])
    if "indices" not in output_dict:
        model._compute_matching(output_dict, targets)
        for auxiliary_output in output_dict.get("aux_outputs", []):
            model._compute_matching(auxiliary_output, targets)

    output = SAM3Output(
        output=[[output_dict]],
        iter_mode=SAM3Output.IterMode.LAST_STEP_PER_STAGE,
    )
    return {"output": output, "loss": loss_wrapper(output, [targets])}


__all__ = [
    "forward_with_loss_grounding",
    "run_model_grounding",
    "run_model_grounding_top1_masks",
]
