# Project HoloBrain
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Losses for the HoloBrain discrete decoder.

Cross-entropy over codebook indices, weighted per quantizer stage, and
the composite with the shared action loss for the finetune path.
"""

import logging

import torch
from torch import nn

from holobrain.utils.build import build

logger = logging.getLogger(__name__)

__all__ = ["DiscreteTokenLoss", "DiscreteTokenWithActionLoss"]


class DiscreteTokenLoss(nn.Module):
    """Per-stage cross-entropy with label smoothing and stage weights.

    Earlier stages carry the coarse structure and are weighted above
    the later, finer ones.

    Shapes below use ``B`` for the batch, ``J`` for token rows (real or
    virtual joints), ``T_c`` for latent chunks and ``Q`` for quantizer
    stages.

    Args:
        label_smoothing (float): Label smoothing factor. Defaults to 0.1.
        stage_weights (List[float]): Loss weight per quantizer stage.
            A stage beyond the list reuses the last entry. Defaults to
            ``[1.0, 0.8, 0.6]``.
        ignore_index (int): Target index excluded from the loss.
            Defaults to -100.
        mtp_loss_weight (float): Weight of the mean auxiliary horizon loss.
            Defaults to 0.3.
    """

    def __init__(
        self,
        label_smoothing: float = 0.1,
        stage_weights: list[float] | None = None,
        ignore_index: int = -100,
        mtp_loss_weight: float = 0.3,
        **kwargs,
    ):
        super().__init__()
        if len(kwargs) != 0:
            logger.warning(f"Got unexpected arguments: {kwargs}")

        self.label_smoothing = label_smoothing
        self.stage_weights = stage_weights or [1.0, 0.8, 0.6]
        self.ignore_index = ignore_index
        self.mtp_loss_weight = mtp_loss_weight
        self.ce_loss = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing,
            ignore_index=ignore_index,
            reduction="none",
        )

    def forward(self, model_outs: dict, inputs: dict, **kwargs) -> dict:
        """Compute one loss term per quantizer stage.

        Args:
            model_outs: Must carry ``logits``
                ``(B, J, T_c, Q, codebook_size)`` and ``target_indices``
                ``(B, J, T_c, Q)``. May carry ``token_corruption_mask``
                of the target's shape, True where the input token was
                corrupted. Optional ``mtp_logits`` contains stage-0 future
                logits ``(B, J, T_c-k, codebook_size)`` for each offset ``k``.
            inputs: May carry ``token_pred_mask`` ``(B, J, T_c)``, True
                where the latent chunk that token encodes covers only
                valid timesteps. This is token space, not the dataset's
                per-timestep ``pred_mask``.

        Returns:
            Per-stage ``loss_token_stage_{q}`` scalars and, when MTP is
            enabled, ``loss_mtp_offset_{k}_stage_0`` scalars. The batch
            processor sums them.
        """
        logits = model_outs["logits"]  # (B, J, T_c, Q, C)
        target_indices = model_outs["target_indices"]  # (B, J, T_c, Q)

        stage_count = logits.shape[-2]
        codebook_size = logits.shape[-1]
        # Every axis but the stage axis is reduced away, so the loss is
        # indifferent to how the token axes are split -- it only requires
        # that logits and targets agree on the split.
        token_axes = tuple(range(target_indices.ndim - 1))

        per_element_loss = self.ce_loss(
            logits.reshape(-1, codebook_size),
            target_indices.reshape(-1).long(),
        ).reshape(target_indices.shape)

        # Handle ignore_index
        valid_mask = target_indices != self.ignore_index

        # Cascading corruption mask
        corruption_mask = model_outs.get("token_corruption_mask")
        if corruption_mask is not None:
            # True at stage q if any stage in [0, q] was corrupted...
            cumulative = corruption_mask.cummax(dim=-1).values
            # ...then shifted, so a corrupted stage still trains and only
            # the stages that depend on it are dropped.
            cascade = torch.zeros_like(corruption_mask)
            cascade[..., 1:] = cumulative[..., :-1]
            per_element_loss[cascade] = 0.0
            valid_mask = valid_mask & ~cascade

        # Token-level pred mask
        token_pred_mask = inputs.get("token_pred_mask")
        if token_pred_mask is not None:
            per_element_loss = per_element_loss * token_pred_mask.unsqueeze(-1)
            valid_mask = valid_mask & token_pred_mask.unsqueeze(-1)

        valid_count = valid_mask.sum(dim=token_axes).clamp(min=1)
        per_stage_loss = per_element_loss.sum(dim=token_axes) / valid_count

        # Build weight tensor and apply
        weight_count = len(self.stage_weights)
        weights = logits.new_tensor(
            [
                self.stage_weights[min(i, weight_count - 1)]
                for i in range(stage_count)
            ]
        )
        weighted = weights * per_stage_loss
        loss_terms = {
            f"loss_token_stage_{i}": weighted[i] for i in range(stage_count)
        }

        mtp_logits = model_outs.get("mtp_logits", ())
        for offset, future_logits in enumerate(mtp_logits, start=1):
            # Pair source chunk t with the same-row stage-0 target at t+k.
            targets = target_indices[:, :, offset:, 0]
            # Both endpoint labels and masks must be valid; interior chunks
            # do not affect pair validity.
            valid = (
                target_indices[:, :, :-offset, 0] != self.ignore_index
            ) & (targets != self.ignore_index)
            if token_pred_mask is not None:
                valid = valid & (
                    token_pred_mask[:, :, :-offset]
                    & token_pred_mask[:, :, offset:]
                )
            ce = self.ce_loss(
                future_logits.reshape(-1, codebook_size),
                targets.reshape(-1).long(),
            ).reshape(targets.shape)
            # Each horizon uses its own valid-pair mean. Masking before
            # reduction keeps empty populations as differentiable zeros.
            future_loss = ce.masked_fill(~valid, 0).sum()
            future_loss = future_loss / valid.sum().clamp(min=1)
            # Scale by the stage-0 and auxiliary weights, then average over
            # all horizons, including those with no valid pairs.
            loss_terms[f"loss_mtp_offset_{offset}_stage_0"] = (
                future_loss
                * weights[0]
                * self.mtp_loss_weight
                / len(mtp_logits)
            )

        return loss_terms


class DiscreteTokenWithActionLoss(nn.Module):
    """Token cross-entropy plus an action-reconstruction term.

    Finetuning the tokenizer puts action decoding back in the graph, so
    the reconstruction error can reach its weights. The model outputs
    must carry the decoded ``pred``/``target`` pair.

    Args:
        token_loss (dict): Config for :class:`DiscreteTokenLoss`.
        action_loss (dict): Config for the shared HoloBrain action
            loss, scored over the decoded ``pred``/``target`` pair.
        action_loss_weight (float): Scale applied to every action term.
            Defaults to 1.0.
    """

    def __init__(
        self,
        token_loss: dict,
        action_loss: dict,
        action_loss_weight: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        if len(kwargs) != 0:
            logger.warning(f"Got unexpected arguments: {kwargs}")

        self.token_loss_fn = build(token_loss)
        self.action_loss_fn = build(action_loss)
        self.action_loss_weight = action_loss_weight

    def forward(self, model_outs: dict, inputs: dict, **kwargs) -> dict:
        """Compute the token terms and the action terms."""
        out = self.token_loss_fn(model_outs, inputs, **kwargs)

        if "pred" not in model_outs or "target" not in model_outs:
            raise KeyError(
                "DiscreteTokenWithActionLoss needs the decoded "
                "'pred'/'target' pair in the model outputs; got keys "
                f"{sorted(model_outs)}. The finetune flags decide "
                "whether the model emits the pair, so a composite loss "
                "over a batch without one is a wiring bug."
            )
        action_terms = self.action_loss_fn(model_outs, inputs, **kwargs)
        for name, term in action_terms.items():
            out[name] = term * self.action_loss_weight
        return out
