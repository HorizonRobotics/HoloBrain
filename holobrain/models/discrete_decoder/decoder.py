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

"""The schedule-driven HoloBrain discrete decoder.

One transformer over a two-stream token grid: every output cell owns a
*code* position carrying its quantizer code and a *cue* position carrying
only its identity, and logits are read from the cue. Which grid axes
order decoding, and how, is a configuration value resolved by composing a
:class:`~holobrain.models.discrete_decoder.layout.TokenGridLayout`.

The robot state is attended in concat form throughout: the state prefix
and the token grid share one flattened key axis of ``V*P + J*T_h``
columns. Every key column is its own joint, so the hop-distance gate is
indexed per column and a virtual joint can tell one real joint from
another.

Shape symbols follow
:mod:`holobrain.models.discrete_decoder.layout`: ``V``,
``T_c``, ``Q``, ``Q_in``, ``D``, ``P``, ``L``, ``J``, ``T_h`` and ``C``.
``N`` counts the positions one call selects, and is not the ``N`` of
:mod:`holobrain.models.layers`, which counts query
joints.
"""

import logging
from typing import Optional, Tuple

import torch
from torch import nn

from holobrain.models.discrete_decoder.base_decoder import (
    HoloBrainDiscreteDecoderBase,
)
from holobrain.models.discrete_decoder.decoder_configs import (  # noqa: E501
    MODULE_TYPE,
    HoloBrainDiscreteDecoderBaseConfig,
    HoloBrainDiscreteDecoderTrainingConfig,
    HoloBrainDiscreteDecoderTransformerConfig,
)
from holobrain.models.discrete_decoder.kv_cache import (
    DecodeKVCache,
)
from holobrain.models.discrete_decoder.layout import (
    TokenGridLayout,
    TokenGridLayoutBuilder,
    assert_token_grid_matches,
    infer_virtual_joint_count,
    resolve_chain_context,
    virtual_joint_hop_distances,
)
from holobrain.models.discrete_decoder.schedule import (
    DecodeSchedule,
)
from holobrain.models.discrete_decoder.utils import (
    corrupt_token_indices,
    select_token_from_logits,
)
from holobrain.utils.build import build

logger = logging.getLogger(__name__)

__all__ = ["HoloBrainDiscreteDecoder"]


class HoloBrainDiscreteDecoder(HoloBrainDiscreteDecoderBase):
    """Predicts action tokens under a configurable decode schedule.

    Every parameter this class adds lives under the single ``grid``
    submodule. A diffusion
    :class:`~holobrain.models.action_decoder.HoloBrainActionDecoder`
    shares ``layers`` and ``robot_encoder`` with this class and nothing
    else, so loading one checkpoint into the other reports exactly
    ``grid.*`` as its unexpected keys.

    No parameter shape depends on the virtual-joint count: every bank is
    indexed by quantizer stage and, for MTP, future offset. Hop distance
    distinguishes virtual joints on the attention path, so one checkpoint
    serves embodiments with different ``V``.
    """

    def __init__(
        self,
        transformer_cfg: HoloBrainDiscreteDecoderTransformerConfig,
        base_cfg: HoloBrainDiscreteDecoderBaseConfig,
        robot_encoder: MODULE_TYPE,
        tokenizer: MODULE_TYPE,
        training_cfg: Optional[HoloBrainDiscreteDecoderTrainingConfig] = None,
        **kwargs,
    ):
        super().__init__(
            transformer_cfg,
            base_cfg,
            robot_encoder,
            tokenizer,
            training_cfg,
            **kwargs,
        )
        base_cfg = self.base_cfg

        stage_count = int(self.num_quantizers)
        input_stage_count = (
            base_cfg.num_input_quantizer_stages
            if base_cfg.num_input_quantizer_stages is not None
            else stage_count
        )
        self.input_quantizer_stage_count = int(input_stage_count)

        self.layouts = TokenGridLayoutBuilder(
            latent_chunk_count=int(self.num_latent_chunks),
            quantizer_stage_count=stage_count,
            input_quantizer_stage_count=self.input_quantizer_stage_count,
            schedule=DecodeSchedule.from_config(
                base_cfg.decode_axis_order, base_cfg.decode_axis_mode
            ),
            causal_along_latent_chunk=base_cfg.causal_along_latent_chunk,
            causal_along_virtual_joint=base_cfg.causal_along_virtual_joint,
            causal_along_quantizer_stage=base_cfg.causal_along_quantizer_stage,
            virtual_joint_delay_order_by=base_cfg.virtual_joint_delay_order_by,
            virtual_joint_delay_reverse=base_cfg.virtual_joint_delay_reverse,
        )

        self.mtp_num_future_chunks = base_cfg.mtp_num_future_chunks
        self.mtp_head_mode = base_cfg.mtp_head_mode
        if not 0 <= self.mtp_num_future_chunks < self.num_latent_chunks:
            raise ValueError(
                "mtp_num_future_chunks must be nonnegative and less than "
                "num_latent_chunks"
            )
        if (
            self.mtp_num_future_chunks
            and not base_cfg.causal_along_latent_chunk
        ):
            raise ValueError("Temporal MTP requires causal_along_latent_chunk")

        self._build_grid_parameters(stage_count)
        self._assert_rope_tables_fit()

    def _build_grid_parameters(self, stage_count: int) -> None:
        """Build every parameter this predictor adds beyond the base."""
        embed_dims = int(self.embed_dims)
        self.grid = nn.Module()
        self.grid.code_embedding = nn.Embedding(self.codebook_size, embed_dims)
        # The codebook is stage-agnostic, so a code token says which
        # residual stage it came from only through this bias. Only stages
        # below Q_in reach the code stream.
        self.grid.code_stage_embed = nn.Embedding(
            self.input_quantizer_stage_count, embed_dims
        )
        # A cue carries no value, so its embedding *is* its identity: the
        # stage vector, placed by RoPE and separated from other rows by
        # the hop gate.
        self.grid.cue_stage_embed = nn.Embedding(stage_count, embed_dims)
        self.grid.code_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dims, embed_dims),
                    build(self._classification_act_cfg),
                    nn.Linear(embed_dims, self.codebook_size),
                )
                for _ in range(stage_count)
            ]
        )

        if self.mtp_num_future_chunks:
            self.grid.mtp_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(embed_dims, embed_dims),
                        build(self._classification_act_cfg),
                        nn.Linear(embed_dims, self.codebook_size)
                        if self.mtp_head_mode == "independent"
                        else nn.Identity(),
                    )
                    for _ in range(self.mtp_num_future_chunks)
                ]
            )

    def _assert_rope_tables_fit(self) -> None:
        """Assert every rotary table can index this sequence.

        Both streams carry the cell's latent-chunk index, so the peak
        position is ``T_c - 1`` regardless of ``V`` or of the schedule.

        Two tables are checked, each at the offset its branch applies::

            temporal-joint (concat): latent_chunk_idx + T_h
            image cross-attention  : latent_chunk_idx + 1

        Text is not checked: its offset is the runtime text length, which
        is not knowable here, and its table is far larger in practice.
        """
        peak = self.layouts.max_position
        for op, layer in zip(self.operation_order, self.layers, strict=True):
            if layer is None:
                continue
            checks: list[tuple[str, nn.Module, int]] = []
            if op == "temp_joint_attn":
                checks.append(
                    (op, layer.temporal_position_encoder, int(self.hist_steps))
                )
            elif op == "multi_modal_attn":
                checks.append(
                    (
                        "multi_modal_attn.temp_joint_attn",
                        layer.temp_joint_attn.temporal_position_encoder,
                        int(self.hist_steps),
                    )
                )
                checks.append(
                    (
                        "multi_modal_attn.img_cross_attn",
                        layer.img_cross_attn.position_encoder,
                        1,
                    )
                )
            elif op == "img_cross_attn":
                checks.append((op, layer.position_encoder, 1))
            else:
                continue

            for name, encoder, offset in checks:
                largest = peak + offset
                capacity = encoder.max_position_embeddings
                assert largest < capacity, (
                    f"the {name} rotary table cannot fit this sequence: max "
                    f"query position {largest} (T_c-1={peak} + offset "
                    f"{offset}) reaches or exceeds "
                    f"max_position_embeddings={capacity}. Raise "
                    f"{name}.max_position_embeddings in the transformer "
                    "config."
                )

    # ------------------------------------------------------------------
    # Per-batch geometry
    # ------------------------------------------------------------------

    def _layout_for(self, inputs: dict, real_joint_count: int, device):
        """Resolve this batch's virtual-joint count and sequence layout."""
        inputs = {**inputs, **inputs.get("_model_geometry", {})}
        virtual_joint_count = infer_virtual_joint_count(
            inputs, real_joint_count
        )
        assert_token_grid_matches(
            inputs, virtual_joint_count, int(self.num_latent_chunks)
        )
        chain_context = (
            resolve_chain_context(inputs, virtual_joint_count)
            if self.layouts.needs_chain_context
            else None
        )
        return self.layouts.build(virtual_joint_count, device, chain_context)

    # ------------------------------------------------------------------
    # Sequence embedding
    # ------------------------------------------------------------------

    def _embed_code_tokens(
        self, codes: torch.Tensor, stage_index: torch.Tensor
    ) -> torch.Tensor:
        """Embed code-stream token codes.

        Args:
            codes: Token codes ``(B, N)``.
            stage_index: Quantizer stage of each token ``(N,)``.

        Returns:
            ``(B, N, C)``.
        """
        return (
            self.grid.code_embedding(codes.clamp(min=0))
            + self.grid.code_stage_embed(stage_index)[None]
        )

    def _embed_sequence(
        self, action_indices: torch.Tensor, layout: TokenGridLayout
    ) -> torch.Tensor:
        """Build the teacher-forced input sequence ``(B, L, C)``.

        Args:
            action_indices: Ground-truth, optionally corrupted, token
                codes ``(B, V, T_c, Q)``.
            layout: Geometry for this batch's ``V``.
        """
        batch_size = action_indices.shape[0]
        embedded = action_indices.new_zeros(
            batch_size,
            layout.total_pos_count,
            self.embed_dims,
            dtype=self.grid.cue_stage_embed.weight.dtype,
        )

        code_flat = layout.code_grid_to_flat_idx  # (T_c, V, Q)
        # Scatter codes into their flat positions.
        # The layout grid and the batch grid permute differently:
        # code_flat is (T_c, V, Q), the batch is (B, V, T_c, Q).
        valid = code_flat >= 0
        code_positions = code_flat[valid]  # (N,)
        # action_indices is (B, V, T_c, Q); the grid is (T_c, V, Q).
        codes = action_indices.permute(0, 2, 1, 3)[:, valid]  # (B, N)
        embedded[:, code_positions, :] = self._embed_code_tokens(
            codes, layout.quantizer_stage_idx[code_positions]
        )

        cue_positions = layout.cue_grid_to_flat_idx.reshape(-1)
        cue_embed = self.grid.cue_stage_embed(
            layout.quantizer_stage_idx[cue_positions]
        )  # (N_cue, C)
        embedded[:, cue_positions, :] = cue_embed[None].expand(
            batch_size, -1, -1
        )
        return embedded

    def _logits_from_cue_features(
        self, cue_features: torch.Tensor, stage_index: torch.Tensor
    ) -> torch.Tensor:
        """Map cue hidden states to codebook logits.

        Each cue reads exactly one head, selected by its quantizer stage.
        Heads run stage by stage over the positions they serve, so no
        head is ever evaluated on a feature it does not own.

        Args:
            cue_features: ``(B, N, C)``.
            stage_index: Quantizer stage of each cue ``(N,)``.

        Returns:
            ``(B, N, codebook_size)``.
        """
        batch_size, position_count, _ = cue_features.shape
        logits = cue_features.new_zeros(
            batch_size, position_count, self.codebook_size
        )
        for stage in range(len(self.grid.code_heads)):
            selected = (stage_index == stage).nonzero().flatten()
            if selected.numel() == 0:
                continue
            logits[:, selected, :] = self.grid.code_heads[stage](
                cue_features[:, selected, :]
            )
        return logits

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------

    def _forward_training(
        self,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        inputs: dict,
    ) -> dict:
        """Teacher-forced forward.

        Builds the whole sequence from ground-truth tokens, runs one
        transformer pass over ``L`` positions under the schedule's mask,
        and reads logits from the cue positions.

        Enabled temporal heads additionally return ``mtp_logits`` as a tuple.
        Entry ``k-1`` has shape ``(B, V, T_c-k, codebook_size)`` and predicts
        stage-0 token targets at ``t+k`` from the stage-0 source cue at ``t``.
        """
        target_indices = inputs["action_tokens"]
        batch_size, real_joint_count = robot_feature.shape[:2]
        layout = self._layout_for(
            inputs, real_joint_count, target_indices.device
        )

        embed_indices, corruption_mask = corrupt_token_indices(
            target_indices,
            self.training_cfg.token_corrupt_ratio,
            self.input_quantizer_stage_count,
            self.tokenizer.fsq.levels,
        )

        x_in = self._embed_sequence(embed_indices, layout)
        hop = virtual_joint_hop_distances(
            inputs.get("_model_geometry", inputs),
            real_joint_count,
            layout.virtual_joint_count,
            x_in.device,
        )

        features = self._run_layers_full_sequence(
            x_in,
            img_feature,
            text_dict,
            robot_feature,
            batch_size,
            layout,
            hop,
        )

        cue_positions = layout.cue_grid_to_flat_idx.reshape(-1)
        cue_features = features[:, cue_positions, :]
        logits = self._logits_from_cue_features(
            cue_features, layout.quantizer_stage_idx[cue_positions]
        )
        # (B, T_c*V*Q, C) -> (B, T_c, V, Q, C).
        logits = logits.reshape(
            batch_size,
            int(self.num_latent_chunks),
            layout.virtual_joint_count,
            int(self.num_quantizers),
            self.codebook_size,
        )
        # (T_c, V, Q) -> (V, T_c, Q): the loss consumes joint-major,
        # matching the batch dict's target layout.
        logits = logits.permute(0, 2, 1, 3, 4).contiguous()

        out = {
            "logits": logits,
            "pred_indices": select_token_from_logits(
                logits,
                inputs.get("sample_temperature", self.temperature),
                inputs.get("sample_top_k", self.top_k),
                inputs.get("sample_top_p", self.top_p),
            ),
            "target_indices": target_indices,
            "token_corruption_mask": corruption_mask,
        }

        if self.mtp_num_future_chunks:
            cue_features = cue_features.reshape(
                batch_size,
                int(self.num_latent_chunks),
                layout.virtual_joint_count,
                int(self.num_quantizers),
                int(self.embed_dims),
            ).permute(0, 2, 1, 3, 4)
            mtp_logits = []
            for offset, head in enumerate(self.grid.mtp_heads, start=1):
                future_logits = head(cue_features[:, :, :-offset, 0])
                if self.mtp_head_mode == "shared_output":
                    # Reuse the final projection of the primary stage-0 head.
                    future_logits = self.grid.code_heads[0][-1](future_logits)
                mtp_logits.append(future_logits)
            out["mtp_logits"] = tuple(mtp_logits)

        self._attach_tokenizer_finetune_outputs(out, target_indices, inputs)
        return out

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _forward_inference(
        self,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        inputs: dict,
    ) -> dict:
        """Decode autoregressively, optionally forcing known chunks."""
        real_joint_count = int(robot_feature.shape[1])
        layout = self._layout_for(inputs, real_joint_count, img_feature.device)

        forced_codes = self._encode_remaining_action_tokens(inputs)

        hop = virtual_joint_hop_distances(
            inputs.get("_model_geometry", inputs),
            real_joint_count,
            layout.virtual_joint_count,
            img_feature.device,
        )
        pred_indices, logits = self._run_autoregressive_inference(
            img_feature=img_feature,
            text_dict=text_dict,
            robot_feature=robot_feature,
            layout=layout,
            hop=hop,
            forced_codes=forced_codes,
            temperature=inputs.get("sample_temperature", self.temperature),
            top_k=inputs.get("sample_top_k", self.top_k),
            top_p=inputs.get("sample_top_p", self.top_p),
        )
        output = {"logits": logits, "pred_indices": pred_indices}
        if forced_codes is not None:
            forced = torch.zeros_like(pred_indices, dtype=torch.bool)
            forced[:, :, : forced_codes.shape[2]] = True
            output["forced_token_mask"] = forced
        if "action_tokens" in inputs:
            output["target_indices"] = inputs["action_tokens"]
            if self.base_cfg.eval_reconstruction:
                output["recon_actions"] = self._decode_indices_to_actions(
                    inputs["action_tokens"], inputs
                )
        output["pred_actions"], pred_mobile = self._decode_indices_to_actions(
            pred_indices, inputs, return_mobile_traj=True
        )
        if pred_mobile is not None:
            output["pred_mobile_trajs"] = pred_mobile
        return output

    def _embed_incremental_chunk(
        self,
        new_flat_indices: torch.Tensor,
        pred_codes: torch.Tensor,
        layout: TokenGridLayout,
    ) -> torch.Tensor:
        """Embed one decode step's new positions, ``(B, n_new, C)``.

        Code positions read their code from ``pred_codes``; cue
        positions carry only their stage embedding. Both use exactly the
        embeddings the teacher-forced path builds for them.
        """
        batch_size = pred_codes.shape[0]
        out = pred_codes.new_zeros(
            batch_size,
            int(new_flat_indices.shape[0]),
            self.embed_dims,
            dtype=self.grid.cue_stage_embed.weight.dtype,
        )
        is_cue = layout.is_cue[new_flat_indices]

        cue_local = is_cue.nonzero().flatten()
        if cue_local.numel() > 0:
            stage = layout.quantizer_stage_idx[new_flat_indices[cue_local]]
            out[:, cue_local, :] = self.grid.cue_stage_embed(stage)[None]

        code_local = (~is_cue).nonzero().flatten()
        if code_local.numel() == 0:
            return out
        code_positions = new_flat_indices[code_local]
        stage = layout.quantizer_stage_idx[code_positions]
        assert bool((stage < self.input_quantizer_stage_count).all()), (
            "code positions must carry stages below Q_in; stages at or "
            "beyond it are predicted but never fed back."
        )
        codes = pred_codes[
            :,
            layout.virtual_joint_idx[code_positions],
            layout.latent_chunk_idx[code_positions],
            stage,
        ]  # (B, N)
        out[:, code_local, :] = self._embed_code_tokens(codes, stage)
        return out

    def _run_autoregressive_inference(
        self,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        layout: TokenGridLayout,
        hop: Tuple[torch.Tensor, torch.Tensor],
        forced_codes: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode one action chunk in ``D`` sequential passes.

        Step ``d`` carries two blocks in one pass, in this order:

        - **code** -- cells settled at step ``d-1`` whose stage is
          below ``Q_in``, embedded from the codes just sampled. Empty at
          ``d = 0``.
        - **cue** -- cells scheduled at step ``d``. These produce the
          logits.

        The mask rows, the cache write slots and the logits gather all
        assume code-then-cue.

        Cue keys are written into the decode cache like any other, and
        the mask is what keeps them private: a cue is read by itself,
        and by cues at the same decode step.

        ``forced_codes`` pins the plan to motion already in flight: a
        ``(B, vJ, K, Q)`` grid whose leading ``K`` chunks overwrite the
        loop's own samples, so a new plan agrees with the ``K`` chunks
        already executing. Tokens are picked with ``temperature`` /
        ``top_k`` / ``top_p``; the defaults decode greedily.
        """
        latent_chunk_count = int(self.num_latent_chunks)
        stage_count = int(self.num_quantizers)
        virtual_joint_count = layout.virtual_joint_count
        batch_size = img_feature.shape[0]
        device = img_feature.device
        real_joint_count = int(robot_feature.shape[1])

        layer_caches = self._prepare_layer_caches(
            img_feature=img_feature,
            text_dict=text_dict,
            robot_feature=robot_feature,
            batch_size=batch_size,
            layout=layout,
        )
        has_text = text_dict.get("embedded") is not None

        # Every cell's code and logits, filled in as the loop settles
        # them.
        pred_codes = torch.zeros(
            batch_size,
            virtual_joint_count,
            latent_chunk_count,
            stage_count,
            dtype=torch.long,
            device=device,
        )
        logits_out = torch.zeros(
            batch_size,
            virtual_joint_count,
            latent_chunk_count,
            stage_count,
            self.codebook_size,
            device=device,
        )

        for step in range(layout.delay_level_count):
            # Code block: cells settled at step d-1, below Q_in.
            # Cue block: cells scheduled now. Code first, then cue.
            cue_flat = layout.cues_at(step)
            code_flat = layout.code_settled_at(step - 1)
            new_flat_indices = torch.cat([code_flat, cue_flat])

            x_new = self._embed_incremental_chunk(
                new_flat_indices, pred_codes, layout
            )

            out_features = self._run_layers_decode_step(
                x_new,
                new_flat_indices,
                layer_caches,
                has_text,
                real_joint_count,
                layout,
                hop,
            )

            # Cues are always the trailing entries of the chunk.
            cue_features = out_features[:, -int(cue_flat.shape[0]) :, :]
            step_logits = self._logits_from_cue_features(
                cue_features, layout.quantizer_stage_idx[cue_flat]
            )  # (B, n_cue, codebook_size)

            # Sample this step's cues.
            sampled = select_token_from_logits(
                step_logits, temperature, top_k, top_p
            )
            cell_v = layout.virtual_joint_idx[cue_flat]
            cell_t = layout.latent_chunk_idx[cue_flat]
            cell_q = layout.quantizer_stage_idx[cue_flat]
            pred_codes[:, cell_v, cell_t, cell_q] = sampled
            logits_out[:, cell_v, cell_t, cell_q, :] = step_logits

            if forced_codes is not None:
                forced = cell_t < forced_codes.shape[2]
                if bool(forced.any()):
                    # The tokenizer returns int32 indices, so the cast
                    # keeps the caller's dtype from deciding whether this
                    # assignment is legal.
                    pred_codes[
                        :, cell_v[forced], cell_t[forced], cell_q[forced]
                    ] = forced_codes[
                        :, cell_v[forced], cell_t[forced], cell_q[forced]
                    ].to(pred_codes.dtype)

        return pred_codes, logits_out

    def _run_layers_decode_step(
        self,
        x_new: torch.Tensor,
        new_flat_indices: torch.Tensor,
        layer_caches: dict,
        has_text: bool,
        real_joint_count: int,
        layout: TokenGridLayout,
        hop: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run every layer over one decode step's new positions.

        The decode twin of :meth:`_run_layers_full_sequence`: the same
        op dispatch, reading each layer's pre-computed cache instead of
        projecting fresh.

        Args:
            x_new: Embeddings for the new tokens ``(B, n_new, C)``.
            new_flat_indices: Their flat sequence indices ``(n_new,)``.
            layer_caches: :meth:`_prepare_layer_caches`'s per-layer
                entries plus the text metadata keys.
            has_text: Skip the text branch when the batch carries none.
            real_joint_count: ``J``.
            layout: This batch's geometry.
            hop: Virtual-joint hop blocks.

        Returns:
            Features ``(B, n_new, C)``.
        """
        # The step's chunk indices drive the cross-attention RoPE.
        new_latent_chunk_idx = layout.latent_chunk_idx[new_flat_indices][
            None
        ].expand(x_new.shape[0], -1)
        text_query_pos = (
            new_latent_chunk_idx + layer_caches["_text_token_count"]
            if has_text
            else None
        )
        img_query_pos = new_latent_chunk_idx + 1

        x = x_new
        identity = x if self.pre_norm else None
        for idx, (op, layer) in enumerate(
            zip(self.operation_order, self.layers, strict=True)
        ):
            if layer is None:
                continue
            if op == "norm":
                if self.pre_norm:
                    identity = x
                x = layer(x)
            elif op in ("temp_joint_attn", "multi_modal_attn"):
                # Keys come from the decode cache, not fresh
                # projections.
                x = self._attend_state_branch(
                    layer,
                    x,
                    identity,
                    fused=op == "multi_modal_attn",
                    incremental=True,
                    layout=layout,
                    hop=hop,
                    real_joint_count=real_joint_count,
                    hist_steps=int(self.hist_steps),
                    new_flat_indices=new_flat_indices,
                    cache=layer_caches[idx],
                    text_key_padding_mask=layer_caches.get(
                        "_text_key_padding_mask"
                    ),
                    text_query_pos=text_query_pos,
                    img_query_pos=img_query_pos,
                )
            elif op == "img_cross_attn":
                img_k, img_v = layer_caches[idx]
                x = layer.attend(
                    x,
                    img_k,
                    img_v,
                    query_pos=img_query_pos,
                    identity=identity,
                )
            elif op == "text_cross_attn":
                if not has_text:
                    continue
                text_k, text_v = layer_caches[idx]
                x = layer.attend(
                    x,
                    text_k,
                    text_v,
                    query_pos=text_query_pos,
                    key_padding_mask=layer_caches["_text_key_padding_mask"],
                    identity=identity,
                )
            elif op == "ffn":
                if identity is not None:
                    x = layer(x, identity=identity)
                else:
                    x = layer(x)
        return x

    def _run_layers_full_sequence(
        self,
        x: torch.Tensor,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        batch_size: int,
        layout: TokenGridLayout,
        hop: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Run every layer once over the whole sequence, for training.

        The training twin of :meth:`_run_layers_decode_step`: the same
        op dispatch, projecting every branch fresh.
        """
        assert x.shape[1] == layout.total_pos_count, (
            f"the full-sequence forward expects L={layout.total_pos_count}, "
            f"got {x.shape[1]}."
        )
        assert int(robot_feature.shape[2]) == int(self.hist_steps), (
            f"forward received T_h={int(robot_feature.shape[2])} but the "
            f"predictor was built with hist_steps={self.hist_steps}; history "
            "length must be constant."
        )

        # Self-attention RoPE: the same latent-chunk index for Q and K,
        # so every cell of one chunk shares a rotary angle.
        query_latent_chunk_idx = layout.latent_chunk_idx[None].expand(
            batch_size, -1
        )
        text_feature, text_key_padding_mask, text_key_pos, text_token_count = (
            self._text_context(text_dict, batch_size)
        )
        text_query_pos = (
            None
            if text_feature is None
            else query_latent_chunk_idx + text_token_count
        )
        img_query_pos = query_latent_chunk_idx + 1

        identity = x if self.pre_norm else None

        for op, layer in zip(self.operation_order, self.layers, strict=True):
            if layer is None:
                continue
            if op == "norm":
                if self.pre_norm:
                    identity = x
                x = layer(x)
            elif op == "temp_joint_attn":
                x = self._attend_state_branch(
                    layer,
                    x,
                    identity,
                    fused=False,
                    incremental=False,
                    layout=layout,
                    hop=hop,
                    real_joint_count=int(robot_feature.shape[1]),
                    hist_steps=int(robot_feature.shape[2]),
                    robot_feature=robot_feature,
                )
            elif op == "multi_modal_attn":
                x = self._attend_state_branch(
                    layer,
                    x,
                    identity,
                    fused=True,
                    incremental=False,
                    layout=layout,
                    hop=hop,
                    real_joint_count=int(robot_feature.shape[1]),
                    hist_steps=int(robot_feature.shape[2]),
                    robot_feature=robot_feature,
                    text_feature=text_feature,
                    text_key_padding_mask=text_key_padding_mask,
                    text_query_pos=text_query_pos,
                    text_key_pos=text_key_pos,
                    img_feature=img_feature,
                    img_query_pos=img_query_pos,
                )
            elif op == "img_cross_attn":
                x = layer(
                    query=x,
                    key=img_feature,
                    value=img_feature,
                    query_pos=img_query_pos,
                    key_pos=None,
                    identity=identity,
                )
            elif op == "text_cross_attn":
                if text_feature is None:
                    continue
                x = layer(
                    query=x,
                    key=text_feature,
                    value=text_feature,
                    key_padding_mask=text_key_padding_mask,
                    query_pos=text_query_pos,
                    key_pos=text_key_pos,
                    identity=identity,
                )
            elif op == "ffn":
                if identity is not None:
                    x = layer(x, identity=identity)
                else:
                    x = layer(x)
        return x

    # ------------------------------------------------------------------
    # Cross-attention context
    # ------------------------------------------------------------------

    def _text_context(self, text_dict: dict, batch_size: int) -> tuple:
        """Unpack the text branch's feature, padding mask and key RoPE.

        Returns ``(feature, key_padding_mask, key_pos, token_count)``,
        with ``feature`` None and ``token_count`` zero when the batch
        carries no text.
        """
        feature = text_dict.get("embedded")
        token_mask = text_dict.get("text_token_mask")
        key_padding_mask = None if token_mask is None else ~token_mask
        if feature is None:
            return None, key_padding_mask, None, 0
        token_count = feature.shape[1]
        key_pos = torch.arange(token_count, device=feature.device)[
            None
        ].expand(batch_size, -1)
        return feature, key_padding_mask, key_pos, token_count

    def _prepare_layer_caches(
        self,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        batch_size: int,
        layout: TokenGridLayout,
    ) -> dict:
        """Pre-compute every K/V the decode loop reuses.

        Image, text and the robot-state prefix are constant across decode
        steps, so their projections are computed once. The sequence half
        of the temporal-joint cache is *pre-allocated* at its final
        ``V*P`` width and left zero; columns are written in place as the
        loop produces them.

        Pre-allocation is what makes the write pattern expressible: the
        loop appends a different number of columns per row per step, so
        there is no rectangular block to concatenate, but there is always
        a well-defined slot. It is sound because the mask blocks every
        not-yet-written column -- a query at step ``d`` sees only keys at
        steps below ``d``, all already written -- so a zeroed slot never
        reaches a softmax.

        Returns:
            A dict keyed by layer index, plus the text metadata the step
            loop needs under ``"_text_key_padding_mask"`` and
            ``"_text_token_count"``. The temporal-joint entry is a
            :class:`DecodeKVCache` with the state prefix written; the
            image and text entries are plain ``(k, v)`` pairs.
        """
        device = robot_feature.device
        real_joint_count, hist_steps, channels = robot_feature.shape[1:4]
        assert int(hist_steps) == int(self.hist_steps), (
            f"robot_feature carries T_h={int(hist_steps)} but the predictor "
            f"was built with hist_steps={self.hist_steps}; history length "
            "must be constant."
        )
        virtual_joint_count = layout.virtual_joint_count
        p = layout.pos_per_virtual_joint

        text_feature, text_key_padding_mask, text_key_pos, text_token_count = (
            self._text_context(text_dict, batch_size)
        )

        columns_per_joint, key_pos = layout.action_and_state_key_layout(
            batch_size, int(real_joint_count), int(hist_steps), device
        )
        # Sequence columns start zeroed; the state prefix is flattened
        # joint-major to match the trailing block of the key layout, and
        # is written once because it never changes.
        key = torch.cat(
            [
                robot_feature.new_zeros(
                    batch_size, virtual_joint_count * p, 1, channels
                ),
                robot_feature.reshape(
                    batch_size,
                    int(real_joint_count) * int(hist_steps),
                    1,
                    channels,
                ),
            ],
            dim=1,
        )

        caches: dict = {}
        for idx, (op, layer) in enumerate(
            zip(self.operation_order, self.layers, strict=True)
        ):
            if layer is None:
                continue
            if op == "img_cross_attn":
                caches[idx] = layer.project_kv(
                    key=img_feature, value=img_feature, key_pos=None
                )
            elif op == "text_cross_attn":
                if text_feature is None:
                    continue
                caches[idx] = layer.project_kv(
                    key=text_feature, value=text_feature, key_pos=text_key_pos
                )
            elif op == "temp_joint_attn":
                k, v = layer.project_kv(key=key, temporal_pos_k=key_pos)
                caches[idx] = DecodeKVCache(
                    k, v, prefix_len=int(real_joint_count) * int(hist_steps)
                )
            elif op == "multi_modal_attn":
                branch_kv = layer.project_kv(
                    state_feature=key,
                    temporal_pos_k=key_pos,
                    text_feature=text_feature,
                    tca_key_pos=text_key_pos,
                    img_feature=img_feature,
                )
                branch_kv["temp_joint"] = DecodeKVCache(
                    *branch_kv["temp_joint"],
                    prefix_len=int(real_joint_count) * int(hist_steps),
                )
                caches[idx] = branch_kv

        caches["_text_key_padding_mask"] = text_key_padding_mask
        caches["_text_token_count"] = text_token_count
        return caches

    # ------------------------------------------------------------------
    # State-branch attention
    # ------------------------------------------------------------------

    def _state_inputs_full(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        identity: Optional[torch.Tensor],
        *,
        fused: bool,
        layout: TokenGridLayout,
        hop: Tuple[torch.Tensor, torch.Tensor],
        real_joint_count: int,
        hist_steps: int,
        robot_feature: torch.Tensor,
        text_feature: Optional[torch.Tensor] = None,
        text_key_pos: Optional[torch.Tensor] = None,
        img_feature: Optional[torch.Tensor] = None,
    ):
        """Prepare the training pass's state-branch operands.

        The queries are the whole grid; the keys are that same grid in
        virtual-joint-major order followed by the all-visible robot
        state, projected fresh.

        Returns:
            ``(x_4d, identity_4d, query_pos, attn_mask, joint_pe,
            temp_joint_kv, img_kv, text_kv)`` -- the operands
            :meth:`_attend_state_branch` consumes, in this order for
            both read paths.
        """
        temp_joint = layer.temp_joint_attn if fused else layer
        batch_size = x.shape[0]
        channels = x.shape[-1]
        virtual_joint_count = layout.virtual_joint_count
        p = layout.pos_per_virtual_joint
        device = x.device

        # Queries and residual on the (V, P) grid.
        x_4d = x.reshape(batch_size, virtual_joint_count, p, channels)
        identity_4d = (
            identity.reshape(batch_size, virtual_joint_count, p, channels)
            if identity is not None
            else None
        )
        query_pos = layout.query_positions(int(hist_steps))[None].expand(
            batch_size, -1
        )

        # Key axis = the sequence grid, then the state prefix.
        joint_distance = layout.joint_distances(
            hop, batch_size, real_joint_count, device
        )
        columns_per_joint, key_pos = layout.action_and_state_key_layout(
            batch_size, real_joint_count, hist_steps, device
        )
        key = torch.cat(
            [
                x.reshape(batch_size, virtual_joint_count * p, 1, channels),
                robot_feature.reshape(batch_size, -1, 1, channels),
            ],
            dim=1,
        )

        # Training mask: the schedule's visibility, plus state dropout
        # on a sampled subset of the batch.
        attn_mask = layout.action_and_state_mask_full(
            int(real_joint_count), int(hist_steps), device
        )
        drop = self._temporal_attn_drop
        if drop is not None and self.training and drop > 0.0:
            # Whole prefix blocked for the dropped samples.
            # Sequence columns untouched.
            dropped = torch.rand(batch_size, device=device) < drop
            state_block = dropped[:, None, None, None, None].expand(
                batch_size,
                virtual_joint_count,
                p,
                int(real_joint_count) * int(hist_steps),
                1,
            )
            attn_mask = torch.cat(
                [
                    attn_mask[None, :, :, : virtual_joint_count * p].expand(
                        batch_size, -1, -1, -1, -1
                    ),
                    state_block,
                ],
                dim=3,
            )

        # The hop gate, widened to the flattened key axis.
        joint_pe = temp_joint.encode_joint_pe(
            joint_distance,
            batch_size,
            virtual_joint_count,
            joint_distance.shape[2],
            channels,
            columns_per_joint,
        )

        # Per-branch K/V, projected fresh.
        if fused:
            branch_kv = layer.project_kv(
                state_feature=key,
                temporal_pos_k=key_pos,
                text_feature=text_feature,
                tca_key_pos=text_key_pos,
                img_feature=img_feature,
            )
            temp_joint_kv = branch_kv["temp_joint"]
            img_kv = branch_kv["img"]
            text_kv = branch_kv["text"]
        else:
            temp_joint_kv = temp_joint.project_kv(
                key=key, temporal_pos_k=key_pos
            )
            img_kv = text_kv = None

        return (
            x_4d,
            identity_4d,
            query_pos,
            attn_mask,
            joint_pe,
            temp_joint_kv,
            img_kv,
            text_kv,
        )

    def _state_inputs_step(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        identity: Optional[torch.Tensor],
        *,
        fused: bool,
        layout: TokenGridLayout,
        hop: Tuple[torch.Tensor, torch.Tensor],
        real_joint_count: int,
        hist_steps: int,
        new_flat_indices: torch.Tensor,
        cache=None,
    ):
        """Prepare one decode step's state-branch operands.

        The keys come from the caller's :class:`DecodeKVCache`, which
        holds the state prefix and every settled token; this step's new
        tokens are written into it first. Decode must put each key in
        the slot training put it in -- otherwise the per-column gate
        multiplies the wrong keys.

        Returns:
            The same operand order as :meth:`_state_inputs_full`.
        """
        temp_joint = layer.temp_joint_attn if fused else layer
        batch_size = x.shape[0]
        n_new = x.shape[1]
        channels = x.shape[-1]
        virtual_joint_count = layout.virtual_joint_count
        p = layout.pos_per_virtual_joint
        device = x.device

        state_cache = cache["temp_joint"] if fused else cache
        key_width = virtual_joint_count * p + real_joint_count * hist_steps
        assert state_cache.num_joints == key_width, (
            "the decode cache must be pre-allocated at M=V*P + J*T_h="
            f"{key_width}; got M={state_cache.num_joints}."
        )

        # Queries and residual as a single-column grid.
        # Tokens ride the joint axis, T_q collapses to 1.
        x_4d = x.reshape(batch_size, n_new, 1, channels)
        identity_4d = (
            identity.reshape(batch_size, n_new, 1, channels)
            if identity is not None
            else None
        )

        # Rank matters here.
        # RotaryEmbedding varies positions along the axis just before
        # channels and broadcasts over everything to its left, so a
        # 2-D (B, n_new) position tensor would broadcast against the
        # joint axis and blow (B, H, n_new, 1, hd) up to (B, H, n_new,
        # n_new, hd). A 3-D (B, n_new, 1) tensor keeps positions on
        # the time axis.
        query_pos = (layout.latent_chunk_idx[new_flat_indices] + hist_steps)[
            None, :, None
        ].expand(batch_size, -1, -1)

        # The gate rows of this step's own tokens only.
        token_rows = torch.div(new_flat_indices, p, rounding_mode="floor")
        joint_distance = layout.joint_distances(
            hop, batch_size, real_joint_count, device
        )[:, token_rows, :]
        columns_per_joint, _ = layout.action_and_state_key_layout(
            batch_size, real_joint_count, hist_steps, device
        )
        attn_mask = layout.action_and_state_mask_incremental(
            new_flat_indices, real_joint_count, hist_steps
        )

        # The new keys are the new tokens themselves.
        # Scatter them into the slots their flat positions own.
        new_k, new_v = temp_joint.project_kv(
            key=x_4d, temporal_pos_k=query_pos
        )
        state_cache.write(
            new_k, new_v, layout.cache_write_indices(new_flat_indices)
        )

        temp_joint_kv = state_cache.read()
        img_kv = cache["img"] if fused else None
        text_kv = cache["text"] if fused else None

        joint_pe = temp_joint.encode_joint_pe(
            joint_distance,
            batch_size,
            n_new,
            joint_distance.shape[2],
            channels,
            columns_per_joint,
        )
        return (
            x_4d,
            identity_4d,
            query_pos,
            attn_mask,
            joint_pe,
            temp_joint_kv,
            img_kv,
            text_kv,
        )

    def _attend_state_branch(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        identity: Optional[torch.Tensor],
        *,
        fused: bool,
        incremental: bool,
        layout: TokenGridLayout,
        hop: Tuple[torch.Tensor, torch.Tensor],
        real_joint_count: int,
        hist_steps: int,
        robot_feature: Optional[torch.Tensor] = None,
        text_feature: Optional[torch.Tensor] = None,
        text_key_padding_mask: Optional[torch.Tensor] = None,
        text_query_pos: Optional[torch.Tensor] = None,
        text_key_pos: Optional[torch.Tensor] = None,
        img_feature: Optional[torch.Tensor] = None,
        img_query_pos: Optional[torch.Tensor] = None,
        new_flat_indices: Optional[torch.Tensor] = None,
        cache=None,
    ) -> torch.Tensor:
        """Attend the token sequence against the flattened state axis.

        Both read paths share this one attention, differing only in
        where the keys come from; :meth:`_state_inputs_full` and
        :meth:`_state_inputs_step` prepare the operands and the
        attend dispatch below is written once.

        - Training (``incremental=False``): queries are the whole
          ``(B, V, P, C)`` grid, keys are that grid joint-major plus
          the robot state, projected fresh. Scores are ``(B, H, V, P,
          V*P + J*T_h, 1)``.
        - Decode (``incremental=True``): queries are this step's new
          tokens ``(B, n_new, 1, C)``, keys are the caller's
          :class:`DecodeKVCache` holding the prefix and every settled
          token. No query row may end up fully masked -- softmax over
          an all-blocked row is NaN.

        The joint gate is re-derived on every call because it is
        indexed by the query joint count, which differs between the
        two paths and changes per decode step; only the projected
        keys are reused.

        Args:
            layer: A temporal-joint layer, or the fused multi-modal
                layer when ``fused``.
            x: Queries. ``(B, V*P, C)`` when not incremental, else
                this step's new tokens ``(B, n_new, C)``.
            identity: Residual identity, or None under post-norm.
            fused: Whether ``layer`` is the fused router.
            incremental: Decode mode; read the keys from ``cache``.
            layout: This batch's geometry.
            hop: Virtual-joint hop blocks gating the key axis.
            real_joint_count: ``J``.
            hist_steps: ``T_h``.
            robot_feature: ``(B, J, T_h, C)``; required when not
                incremental.
            text_feature, text_key_padding_mask, text_query_pos,
                text_key_pos, img_feature, img_query_pos: Forwarded to
                the fused layer's own branches; unused otherwise.
            new_flat_indices: Flat position of each new token;
                required when incremental.
            cache: When incremental, the layer's entry from
                :meth:`_prepare_layer_caches`.

        Returns:
            Features shaped like ``x``.
        """
        if incremental:
            operands = self._state_inputs_step(
                layer,
                x,
                identity,
                fused=fused,
                layout=layout,
                hop=hop,
                real_joint_count=real_joint_count,
                hist_steps=hist_steps,
                new_flat_indices=new_flat_indices,
                cache=cache,
            )
        else:
            operands = self._state_inputs_full(
                layer,
                x,
                identity,
                fused=fused,
                layout=layout,
                hop=hop,
                real_joint_count=real_joint_count,
                hist_steps=hist_steps,
                robot_feature=robot_feature,
                text_feature=text_feature,
                text_key_pos=text_key_pos,
                img_feature=img_feature,
            )
        (
            x_4d,
            identity_4d,
            query_pos,
            attn_mask,
            joint_pe,
            temp_joint_kv,
            img_kv,
            text_kv,
        ) = operands

        # Every key column carries a single time step.
        # Folding the gate key-side avoids materialising a query-time
        # axis it does not need.
        if fused:
            out = layer.attend_branches(
                x_4d,
                joint_pe,
                temp_joint_kv,
                img_kv,
                text_kv=text_kv,
                temporal_pos_q=query_pos,
                temporal_attn_mask=attn_mask,
                identity=identity_4d,
                text_key_padding_mask=text_key_padding_mask,
                tca_query_pos=text_query_pos,
                img_query_pos=img_query_pos,
                fold_joint_pe="key",
            )
        else:
            k, v = temp_joint_kv
            out = layer.attend(
                x_4d,
                k,
                v,
                joint_pe=joint_pe,
                temporal_pos_q=query_pos,
                temporal_attn_mask=attn_mask,
                identity=identity_4d,
                fold_joint_pe="key",
            )
        return out.reshape(x.shape)
