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

"""Action sequence tokenizer built on a residual FSQ bottleneck.

Compresses robot action trajectories into discrete tokens and
reconstructs them.
"""

import logging
import os
from typing import List, Literal, Optional, Union

import torch
from robo_orchard_core.utils.config import Config
from torch import nn

from holobrain.models.action_tokenizer.transforms import (
    ActionTokenizerTransformsMixin,
    JointNormSpace,
)
from holobrain.models.layers import (
    RobotStateEmbedding,
    linear_act_ln,
)
from holobrain.models.mixin import (
    ClassType_co,
    ModelMixin,
    TorchModuleCfg,
    TorchModuleCfgType_co,
)
from holobrain.models.mobile_joint import (
    append_mobile_pose,
    mobile_enabled,
    mobile_joint_graph,
    pad_mobile_features,
    split_mobile_pose,
    validate_mobile_pose,
)
from holobrain.models.utils import (
    apply_joint_mask,
    apply_scale_shift,
)
from holobrain.utils.build import DelayInitDictType, build

logger = logging.getLogger(__name__)

MODULE_TYPE = TorchModuleCfgType_co | DelayInitDictType

# The shared loss denormalizes every joint class before forward
# kinematics, so the joint-angle loss lives in a space where every class
# carries scale/shift. This matches the diffusion policy's decoder.
LOSS_JOINT_NORM: JointNormSpace = "both"


class HoloBrainTokenizerTransformerConfig(Config):
    """Transformer config for HoloBrainActionTokenizer.

    Args:
        temp_joint_attn (MODULE_TYPE): Joint-temporal attention module,
            shared by encoder and decoder.
        norm_layer (MODULE_TYPE): Normalization layer.
        ffn (MODULE_TYPE): Feed-forward network.
        encoder_operation_order (List[Union[str, None]]): Sequence of
            operations in encoder transformer layers.
        decoder_operation_order (List[Union[str, None]]): Sequence of
            operations in decoder transformer layers.
        token_cross_attn (Optional[MODULE_TYPE]): Cross-attention module
            between robot features and virtual joint tokens in decoder.
            Required when use_virtual_joint is True.
        pre_norm (bool): Use pre-normalization. Defaults to True.
        encode_causal (bool): Use causal attention mask in encoder.
            Defaults to True.
        decode_causal (bool): Use causal attention mask in decoder.
            Defaults to True.
    """

    temp_joint_attn: MODULE_TYPE
    norm_layer: MODULE_TYPE
    ffn: MODULE_TYPE
    encoder_operation_order: List[Union[str, None]]
    decoder_operation_order: List[Union[str, None]]
    token_cross_attn: Optional[MODULE_TYPE] = None
    pre_norm: bool = True
    encode_causal: bool = True
    decode_causal: bool = True

    @property
    def op_config_map(self) -> dict:
        return {
            "temp_joint_attn": self.temp_joint_attn,
            "token_cross_attn": self.token_cross_attn,
            "norm": self.norm_layer,
            "ffn": self.ffn,
        }


class HoloBrainTokenizerBaseConfig(Config):
    """Base config for HoloBrainActionTokenizer.

    Args:
        embed_dims (int): Feature embedding dimension. Defaults to 256.
        input_steps (int): Number of input timesteps. Defaults to 64.
        state_dims (int): Dimension of each joint state. Defaults to 8,
            corresponding to [joint_angle, x, y, z, qw, qx, qy, qz].
        chunk_size (int): Timesteps grouped per chunk. Defaults to 8.
        act_cfg (Optional[MODULE_TYPE]): Activation function config.
        fsq (MODULE_TYPE): Config for RobustResidualFSQ quantizer.
        head (MODULE_TYPE): Config for the chunk-to-step output head.
        use_state_feature (str): Controls whether encoder and/or decoder
            attends to historical robot state features. Options: "none",
            "encoder", "decoder", "both". Defaults to "none".
        hist_chunk_size (int): Chunk size for historical robot state.
            Defaults to 1.
        mask_input_joint (bool): Hide joint angles in the action sequence
            the encoder reads. History angles are hidden whenever a
            `joint_mask` is supplied, independently of this. Defaults to
            False.
        use_mask_token (bool): Represent a hidden joint angle with a
            learned token rather than the constant -1. Takes effect on the
            encoder input only when ``mask_input_joint`` is also set; the
            robot state encoder carries its own field of the same name,
            which must be set to match. Defaults to False.
        robot_encoder (Optional[MODULE_TYPE]): Config for
            HoloBrainRobotStateEncoder. Required when use_state_feature is
            not "none", ignored otherwise.
        use_virtual_joint (bool): Enable per-embodiment virtual joints. When
            True, the tokenizer requires a `virtual_joint_relative_pos` batch
            key of shape `(B, J+V, J+V)`, holding hop-count distances over
            real and virtual joints. V is inferred per batch as
            `virtual_joint_relative_pos.shape[1] - num_joint` and may vary
            across datasets. The encoder outputs only virtual joint tokens
            and the decoder cross-attends from robot features to these
            tokens. Defaults to False (disabled).
        prefix_reconstruction_loss_weights (Optional[list[float]]): Per-stage
            weights for progressive prefix reconstruction losses. One entry
            per quantizer stage. The last entry is required by the length
            check and never read: the final stage's prefix is the whole code,
            which the main reconstruction loss already supervises at an
            implicit weight of 1.0. Defaults to None (disabled).
    """

    embed_dims: int = 256
    input_steps: int = 64
    state_dims: int = 8
    chunk_size: int = 8
    act_cfg: Optional[MODULE_TYPE] = None
    fsq: MODULE_TYPE
    head: MODULE_TYPE
    use_state_feature: Literal["none", "encoder", "decoder", "both"] = "none"
    hist_chunk_size: int = 1
    mask_input_joint: bool = False
    use_mask_token: bool = False
    robot_encoder: Optional[MODULE_TYPE] = None
    use_virtual_joint: bool = False
    prefix_reconstruction_loss_weights: Optional[list[float]] = None


class HoloBrainTokenizerTransformConfig(Config):
    """Normalization and coordinate transform config for the tokenizer.

    Args:
        input_type (str): Encoder input transform type relative to
            hist_robot_state. Defaults to
            "absolute_joint_absolute_pose".
        prediction_type (str): Decoder output type. Same options as
            input_type. A gripper's joint angle is always predicted as
            absolute; its pose follows the ``relative_pose`` half like
            any other joint. Defaults to "relative_joint_relative_pose".
        input_joint_norm (str): Joint classes normalized in the encoder
            input. One of "joint", "gripper", "both", "none". Defaults to
            "both".
        output_joint_norm (str): Joint classes normalized in the decoder
            output. Same options as input_joint_norm. This is the
            decoder's internal space: ``decode_from_indices`` denormalizes
            out of it to original scale, and the loss reprojects to
            ``LOSS_JOINT_NORM``. Defaults to "gripper".
        use_position_centering (bool): Subtract the mean joint xyz of the
            last history frame. Defaults to False.
        use_position_scaling (bool): Divide xyz by the embodiment's
            ``arm_length`` before quantization, so one codebook serves
            robots of different sizes. Poses are still compared in the
            robot's own metric space. Requires an `arm_length` batch key.
            Defaults to False.
        use_rotation_aug (Optional[str]): Rotation augmentation strategy.
            Options: "full_so3" (uniform SO(3)), "small_angle" (±15°
            perturbations), "axis_flip" (axis permutation + sign flips),
            or None. Defaults to None.
        eval_rotation_axis_flip (bool): Apply axis_flip + small noise
            during evaluation for robustness. Turning it on makes
            tokenization non-reproducible: the same action chunk encodes
            to different codes across runs. Defaults to False.
        ensure_quaternion_hemisphere (bool): Enforce quaternion w >= 0 by
            flipping sign. Defaults to False.
        relative_quat_mode (str): Mode for computing relative quaternion.
            "add-sub" uses simple addition/subtraction (linear in R^4).
            "so3-mult" uses proper SO(3) quaternion multiplication.
            Defaults to "add-sub".
    """

    input_type: Literal[
        "absolute_joint_absolute_pose",
        "absolute_joint_relative_pose",
        "relative_joint_absolute_pose",
        "relative_joint_relative_pose",
    ] = "absolute_joint_absolute_pose"
    prediction_type: Literal[
        "absolute_joint_absolute_pose",
        "absolute_joint_relative_pose",
        "relative_joint_absolute_pose",
        "relative_joint_relative_pose",
    ] = "relative_joint_relative_pose"
    input_joint_norm: JointNormSpace = "both"
    output_joint_norm: JointNormSpace = "gripper"
    use_position_centering: bool = False
    use_position_scaling: bool = False
    use_rotation_aug: Optional[
        Literal["full_so3", "small_angle", "axis_flip"]
    ] = None
    eval_rotation_axis_flip: bool = False
    ensure_quaternion_hemisphere: bool = False
    relative_quat_mode: Literal["add-sub", "so3-mult"] = "add-sub"


class HoloBrainTokenizerTrainingConfig(Config):
    """Training config for HoloBrainActionTokenizer.

    Args:
        loss (Optional[MODULE_TYPE]): Loss function config.
    """

    loss: Optional[MODULE_TYPE] = None


def chunk_collapse_pred_mask(
    pred_mask: Optional[torch.Tensor], chunk_steps: int
) -> Optional[torch.Tensor]:
    """Mark a frame valid only when every frame in its chunk is valid.

    A chunk is quantized into one token, so a chunk holding any
    invalid frame yields a token that encodes partly meaningless input.
    Callers apply the returned mask; this function only computes it.

    Args:
        pred_mask: ``(B, T)`` per-step validity, or ``None``.
        chunk_steps: Frames per chunk. ``T`` must be a multiple of it.

    Returns:
        ``(B, T)`` bool mask, or ``None`` when ``pred_mask`` is ``None``.
    """
    if pred_mask is None:
        return None
    pred_mask = pred_mask.to(bool)
    batch_size, steps = pred_mask.shape
    return (
        pred_mask.reshape(batch_size, steps // chunk_steps, chunk_steps)
        .all(dim=-1)
        .unsqueeze(-1)
        .expand(-1, -1, chunk_steps)
        .reshape(batch_size, steps)
    )


class HoloBrainActionTokenizer(ActionTokenizerTransformsMixin, ModelMixin):
    """Action sequence tokenizer using Residual FSQ.

    Compresses robot action trajectories into discrete tokens and reconstructs
    them.

    Architecture Overview::

        Input: (B, input_steps, num_joint, state_dims)
            ↓ Encoder (temp_joint_attn layers)
        Encoded: (B, num_token_joint, num_chunk, embed_dims)
            ↓ Residual FSQ Quantization
        Quantized: (B, num_token_joint, num_chunk, embed_dims)
        Indices: (B, num_token_joint, num_chunk, num_quantizers)
            ↓ Decoder (temp_joint_attn, plus token_cross_attn when
              ``use_virtual_joint``)
        Decoded: (B, num_joint, num_chunk, embed_dims)
            ↓ CausalUpsampleHead
        Output: (B, input_steps, num_joint, state_dims)

    ``num_token_joint`` is the virtual joints the encoder derives when
    ``use_virtual_joint`` is set, and the real joints otherwise. The
    tokens carry that indexing; the decoder queries real joints and
    reaches the tokens through ``token_cross_attn``, so everything from
    the decoder onward is indexed by real joints.

    Mobile encoding appends one source row and, with virtual compression,
    one virtual row. The same projection, FSQ and output head serve both;
    physical metadata and coordinate transforms retain their original shapes.
    """

    def __init__(self, cfg: "HoloBrainActionTokenizerConfig"):
        """Initialize the action tokenizer.

        Args:
            cfg: Model config holding four sub-configs:

                - ``transformer_cfg``: transformer architecture — attention
                  and FFN modules, encoder/decoder operation orders, causal
                  flags, and pre-norm setting.
                - ``base_cfg``: base architecture — embedding dims, sequence
                  length, FSQ quantizer, upsample head, and robot state
                  encoder.
                - ``transform_cfg``: coordinate transform and normalization
                  strategy — input/prediction types, joint normalization,
                  position centering/scaling, rotation augmentation, and
                  quaternion mode.
                - ``training_cfg``: loss function. Defaults to no loss
                  (inference-only mode).
        """
        super().__init__(cfg)

        transformer_cfg = HoloBrainTokenizerTransformerConfig.model_validate(
            cfg.transformer_cfg
        )
        base_cfg = HoloBrainTokenizerBaseConfig.model_validate(cfg.base_cfg)
        transform_cfg = HoloBrainTokenizerTransformConfig.model_validate(
            cfg.transform_cfg
        )
        if cfg.training_cfg is None:
            training_cfg = HoloBrainTokenizerTrainingConfig()
        else:
            training_cfg = HoloBrainTokenizerTrainingConfig.model_validate(
                cfg.training_cfg
            )

        # ── Unpack base_cfg ──────────────────────────────────────────────────
        self.embed_dims = base_cfg.embed_dims
        self.input_steps = base_cfg.input_steps
        self.state_dims = base_cfg.state_dims
        self.chunk_size = base_cfg.chunk_size
        self.use_state_feature = base_cfg.use_state_feature
        self.hist_chunk_size = base_cfg.hist_chunk_size
        self.mask_input_joint = base_cfg.mask_input_joint
        self.use_virtual_joint = base_cfg.use_virtual_joint
        self.prefix_reconstruction_loss_weights = (
            base_cfg.prefix_reconstruction_loss_weights
        )

        self._use_state_feature_encoder = base_cfg.use_state_feature in (
            "encoder",
            "both",
        )
        self._use_state_feature_decoder = base_cfg.use_state_feature in (
            "decoder",
            "both",
        )

        # ── Unpack transformer_cfg ───────────────────────────────────────────
        self.pre_norm = transformer_cfg.pre_norm
        self.encode_causal = transformer_cfg.encode_causal
        self.decode_causal = transformer_cfg.decode_causal

        # ── Unpack transform_cfg ─────────────────────────────────────────────
        self.input_type = transform_cfg.input_type
        self.prediction_type = transform_cfg.prediction_type
        self.input_joint_norm = transform_cfg.input_joint_norm
        self.output_joint_norm = transform_cfg.output_joint_norm
        self.use_position_centering = transform_cfg.use_position_centering
        self.use_position_scaling = transform_cfg.use_position_scaling
        self.use_rotation_aug = transform_cfg.use_rotation_aug
        self.eval_rotation_axis_flip = transform_cfg.eval_rotation_axis_flip
        self.ensure_quaternion_hemisphere = (
            transform_cfg.ensure_quaternion_hemisphere
        )
        self.relative_quat_mode = transform_cfg.relative_quat_mode

        # Compute derived dimensions
        self.num_chunk = base_cfg.input_steps // base_cfg.chunk_size

        # ============== Encoder Components ==============
        # Input projection: raw states -> embeddings.
        # `RobotStateEmbedding` projects into embed_dims itself, so what
        # follows it must not project again.
        self.state_embed = None
        if base_cfg.use_mask_token and base_cfg.mask_input_joint:
            self.state_embed = RobotStateEmbedding(
                base_cfg.embed_dims,
                base_cfg.state_dims,
                base_cfg.chunk_size,
            )
        self.encoder_input_fc = nn.Sequential(
            *linear_act_ln(
                base_cfg.embed_dims,
                in_loops=2,
                out_loops=2,
                input_dims=(
                    None
                    if self.state_embed is not None
                    else base_cfg.chunk_size * base_cfg.state_dims
                ),
                act_cfg=base_cfg.act_cfg,
            ),
            nn.Linear(base_cfg.embed_dims, base_cfg.embed_dims),
        )

        # Virtual joint embedding for joint compression. Shape is a single
        # `(embed_dims,)` seed vector — it is expanded to V slots per forward
        # pass, where V is inferred from `virtual_joint_relative_pos` supplied
        # by kinematics (varies per embodiment). Slot differentiation comes
        # from `virtual_joint_relative_pos` via attention's positional
        # encoding rather than per-slot learnable weights.
        if self.use_virtual_joint:
            assert self._use_state_feature_decoder, (
                "use_state_feature must include decoder ('decoder' or "
                "'both') when use_virtual_joint is True"
            )
            self.virtual_joint_embed = nn.Parameter(
                torch.empty(
                    base_cfg.embed_dims,
                )
            )
            nn.init.normal_(self.virtual_joint_embed, std=0.02)

        # Robot state encoder (for historical state interaction)
        if base_cfg.use_state_feature != "none":
            assert base_cfg.robot_encoder is not None, (
                "robot_encoder is required when use_state_feature is "
                "not 'none'"
            )
            self.robot_encoder = build(base_cfg.robot_encoder)

        # Encoder transformer layers
        self.encoder_operation_order = transformer_cfg.encoder_operation_order
        self.encoder_layers = nn.ModuleList(
            [
                build(transformer_cfg.op_config_map.get(op))
                for op in self.encoder_operation_order
            ]
        )

        # ============== Quantizer ==============
        self.fsq = build(base_cfg.fsq)

        # ============== Decoder Components ==============
        self.decoder_operation_order = transformer_cfg.decoder_operation_order
        self.decoder_layers = nn.ModuleList(
            [
                build(transformer_cfg.op_config_map.get(op))
                for op in self.decoder_operation_order
            ]
        )

        # Output head: upsample + project to state_dims
        self.head = build(base_cfg.head)

        # Loss function
        self.loss_fn = build(training_cfg.loss)

    def _run_encoder(
        self,
        action_sequence: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        joint_mask: Optional[torch.Tensor] = None,
        robot_feature: Optional[torch.Tensor] = None,
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
        with_mobile: bool = False,
    ) -> torch.Tensor:
        """Encode action sequence into latent representation.

        Args:
            action_sequence: Robot action trajectory
                Shape: (B, input_steps, num_joint, state_dims)
            joint_relative_pos: Pairwise distances between real joints
                Shape: (B, num_joint, num_joint)
            joint_mask: Optional mask for joints vs grippers
                Shape: (B, num_joint)
            robot_feature: Optional embedded historical robot state
                Shape: (B, num_joint, num_hist_chunk, embed_dims)
                When provided, enables cross-attention to historical states.
            virtual_joint_rela_pos: Pairwise distances over real +
                virtual joints, shape `(B, num_joint + V, num_joint + V)`.
                Required when `self.use_virtual_joint` is True. V is
                inferred as `shape[1] - num_joint` and may vary per
                batch (per dataset).

        Returns:
            Encoded features
                Shape: (B, num_joint, num_chunk, embed_dims)
                    when use_virtual_joint is False
                Shape: (B, V, num_chunk, embed_dims)
                    when use_virtual_joint is True
        """
        bs, _, num_joint, _ = action_sequence.shape

        # Reshape and chunk
        # (B, input_steps, num_joint, state_dims) ->
        # (B, num_joint, input_steps, state_dims)
        x = action_sequence.permute(0, 2, 1, 3)

        # Chunk the temporal dimension and project into embed_dims.
        # (B, num_joint, input_steps, state_dims) ->
        # (B, num_joint, num_chunk, embed_dims)
        # `state_embed` exists only when `mask_input_joint` is set, so it
        # is built exactly when there is something to hide.
        if self.state_embed is not None:
            x = self.encoder_input_fc(self.state_embed(x, joint_mask))
        else:
            if (
                self.mask_input_joint or with_mobile
            ) and joint_mask is not None:
                x = apply_joint_mask(x, joint_mask)
            x = x.reshape(bs, num_joint, self.num_chunk, -1)
            x = self.encoder_input_fc(x)

        # Append virtual joint embeddings if enabled
        if self.use_virtual_joint:
            assert virtual_joint_rela_pos is not None, (
                "virtual_joint_rela_pos is required when "
                "use_virtual_joint is True"
            )
            num_token_joint = virtual_joint_rela_pos.shape[1] - num_joint
            assert num_token_joint > 0, (
                "virtual_joint_rela_pos must include at least one "
                f"virtual joint slot; got shape "
                f"{tuple(virtual_joint_rela_pos.shape)} for "
                f"num_joint={num_joint}"
            )
            # Expand single seed vector to (B, V, num_chunk, embed_dims).
            virtual_embed = self.virtual_joint_embed[
                None, None, None, :
            ].expand(bs, num_token_joint, self.num_chunk, -1)
            # (B, num_joint + V, num_chunk, embed_dims)
            x = torch.cat([x, virtual_embed], dim=1)

            # Pad robot_feature with virtual joint embeddings so dim=1 matches
            if robot_feature is not None:
                num_hist_chunk_rf = robot_feature.shape[2]
                virtual_rf = self.virtual_joint_embed[
                    None, None, None, :
                ].expand(bs, num_token_joint, num_hist_chunk_rf, -1)
                robot_feature = torch.cat([robot_feature, virtual_rf], dim=1)

            # Use kinematics-supplied hop-count matrix over real + virtual
            # joints as the attention joint_distance. Overrides the input
            # `joint_relative_pos` (real J×J) for the remainder of encode.
            joint_relative_pos = virtual_joint_rela_pos

        # Prepare positional encoding inputs
        # Temporal positions for query: (B, num_chunk)
        temp_query_pos = torch.arange(self.num_chunk, device=x.device)
        temp_query_pos = temp_query_pos[None].expand(bs, -1)

        # Prepare key positions and causal mask
        # num_hist_chunk=0 when robot_feature is None (standard self-attention)
        num_hist_chunk = (
            robot_feature.shape[2] if robot_feature is not None else 0
        )
        num_kv_chunk = num_hist_chunk + self.num_chunk

        # RotaryEmbedding indexes a table, so every position must be
        # non-negative. History occupies [0, num_hist_chunk) and the current
        # chunks follow it.
        temp_query_pos = temp_query_pos + num_hist_chunk
        temp_key_pos = torch.arange(num_kv_chunk, device=x.device)
        temp_key_pos = temp_key_pos[None].expand(bs, -1)

        # Causal mask with diagonal shift for historical chunks
        # diagonal=num_hist_chunk shifts the diagonal right, making all
        # historical columns visible while maintaining causal mask on current
        # When num_hist_chunk=0, this is standard causal self-attention mask
        if self.encode_causal:
            temp_attn_mask = ~torch.tril(
                torch.ones(
                    self.num_chunk,
                    num_kv_chunk,
                    dtype=torch.bool,
                    device=x.device,
                ),
                diagonal=num_hist_chunk,
            )
            temp_attn_mask = temp_attn_mask[None].expand(bs, -1, -1)
        else:
            temp_attn_mask = None

        if self.pre_norm:
            identity = x
        else:
            identity = None

        # Encoder transformer layers
        for op, layer in zip(
            self.encoder_operation_order, self.encoder_layers, strict=False
        ):
            if layer is None:
                continue
            elif op == "temp_joint_attn":
                # Prepare key/value: concat robot_feature with x if provided
                # When robot_feature is None, kv = x (standard self-attention)
                kv = (
                    torch.cat([robot_feature, x], dim=2)
                    if robot_feature is not None
                    else x
                )

                # Attention with temporal and joint PE + causal mask
                x = layer(
                    query=x,
                    key=kv,
                    joint_distance=joint_relative_pos,
                    temporal_pos_q=temp_query_pos,
                    temporal_pos_k=temp_key_pos,
                    temporal_attn_mask=temp_attn_mask,
                    identity=identity,
                )
            elif op == "ffn":
                x = layer(x, identity=identity)
            elif op == "norm":
                if self.pre_norm:
                    identity = x
                x = layer(x)

        # Strip real joints; keep only virtual:
        # (B, V, num_chunk, embed_dims)
        if self.use_virtual_joint:
            x = x[:, num_joint:, :, :]

        return x

    def _run_quantizer(
        self,
        encoded: torch.Tensor,
        *,
        return_all_codes: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Quantize encoder features using Residual FSQ.

        Args:
            encoded: Encoder output
                Shape: (B, num_token_joint, num_chunk, embed_dims)
            return_all_codes: Also return each stage's contribution.

        Returns:
            quantized: Quantized features
                Shape: (B, num_token_joint, num_chunk, embed_dims)
            indices: Codebook indices
                Shape: (B, num_token_joint, num_chunk,
                num_quantizers)
            all_codes: Per-stage contributions when `return_all_codes`,
                else None. Shape: (num_quantizers, B, num_token_joint,
                num_chunk, embed_dims)
        """
        bs, num_token_joint, num_chunk, embed_dims = encoded.shape
        num_tokens = num_token_joint * num_chunk

        # Flatten joint and temporal dimensions for FSQ
        x = encoded.reshape(bs, num_tokens, embed_dims)

        # Apply Residual FSQ.
        if return_all_codes:
            quantized, indices, all_codes = self.fsq(x, return_all_codes=True)
        else:
            quantized, indices = self.fsq(x)
            all_codes = None

        # Reshape back
        quantized = quantized.reshape(
            bs, num_token_joint, num_chunk, embed_dims
        )
        # Joint-major, matching `quantized`.
        indices = indices.reshape(bs, num_token_joint, num_chunk, -1)

        if all_codes is not None:
            all_codes = all_codes.reshape(
                self.num_quantizers,
                bs,
                num_token_joint,
                num_chunk,
                embed_dims,
            )

        return quantized, indices, all_codes

    def _run_decoder(
        self,
        quantized: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        robot_feature: Optional[torch.Tensor] = None,
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode quantized features back to action sequence.

        This decoder uses self-attention, optionally with cross-attention
        to historical robot state features.

        When use_virtual_joint is True, the quantized tokens serve as
        cross-attention context (from V virtual joints), while robot_feature
        initializes the main decoding flow.

        Args:
            quantized: Quantized features
                Shape: (B, num_joint, num_chunk, embed_dims)
                    when use_virtual_joint is False
                Shape: (B, V, num_chunk, embed_dims)
                    when use_virtual_joint is True
            joint_relative_pos: Pairwise distances between real joints
                Shape: (B, num_joint, num_joint)
            robot_feature: Optional embedded historical robot state
                Shape: (B, num_joint, num_hist_chunk, embed_dims)
                Required when use_virtual_joint is True.
            virtual_joint_rela_pos: Pairwise distances over real +
                virtual joints, shape `(B, num_joint + V, num_joint + V)`.
                Required when use_virtual_joint is True. Its real→virtual
                block `[:, :num_joint, num_joint:]` provides the joint
                distance for the decoder's token_cross_attn.

        Returns:
            Reconstructed action sequence
                Shape: (B, input_steps, num_joint, state_dims)
        """
        bs, _, num_chunk, _ = quantized.shape

        # Temporal positions for query: (B, num_chunk)
        temp_query_pos = torch.arange(num_chunk, device=quantized.device)[
            None
        ].expand(bs, -1)

        if self.use_virtual_joint:
            assert robot_feature is not None
            assert virtual_joint_rela_pos is not None, (
                "virtual_joint_rela_pos is required when "
                "use_virtual_joint is True"
            )
            x = (
                robot_feature[:, :, -1:, :]
                .expand(-1, -1, num_chunk, -1)
                .contiguous()
            )
            temp_key_pos = temp_query_pos

            # real→virtual block of the kinematics-supplied hop-count matrix:
            # (B, num_joint, V), cast to match x's dtype.
            num_joint = robot_feature.shape[1]
            token_joint_dist = virtual_joint_rela_pos[
                :, :num_joint, num_joint:
            ].to(x.dtype)

            if self.decode_causal:
                temp_attn_mask = ~torch.tril(
                    torch.ones(
                        num_chunk,
                        num_chunk,
                        dtype=torch.bool,
                        device=x.device,
                    ),
                )
                temp_attn_mask = temp_attn_mask[None].expand(bs, -1, -1)
            else:
                temp_attn_mask = None
        else:
            x = quantized

            # num_hist_chunk=0 when robot_feature is None (self-attention)
            num_hist_chunk = (
                robot_feature.shape[2] if robot_feature is not None else 0
            )

            # RotaryEmbedding indexes a table, so every position must be
            # non-negative. History occupies [0, num_hist_chunk) and the
            # current chunks follow it.
            temp_query_pos = temp_query_pos + num_hist_chunk
            temp_key_pos = torch.arange(
                num_hist_chunk + num_chunk, device=x.device
            )[None].expand(bs, -1)

            if self.decode_causal:
                num_kv_chunk = num_hist_chunk + num_chunk
                temp_attn_mask = ~torch.tril(
                    torch.ones(
                        num_chunk,
                        num_kv_chunk,
                        dtype=torch.bool,
                        device=x.device,
                    ),
                    diagonal=num_hist_chunk,
                )
                temp_attn_mask = temp_attn_mask[None].expand(bs, -1, -1)
            else:
                temp_attn_mask = None

        if self.pre_norm:
            identity = x
        else:
            identity = None

        # Decoder transformer layers
        for op, layer in zip(
            self.decoder_operation_order, self.decoder_layers, strict=False
        ):
            if layer is None:
                continue
            elif op == "token_cross_attn":
                x = layer(
                    query=x,
                    key=quantized,
                    joint_distance=token_joint_dist,
                    temporal_pos_q=temp_query_pos,
                    temporal_pos_k=temp_query_pos,
                    temporal_attn_mask=temp_attn_mask,
                    identity=identity,
                )
            elif op == "temp_joint_attn":
                kv = (
                    torch.cat([robot_feature, x], dim=2)
                    if not self.use_virtual_joint and robot_feature is not None
                    else x
                )
                x = layer(
                    query=x,
                    key=kv,
                    joint_distance=joint_relative_pos,
                    temporal_pos_q=temp_query_pos,
                    temporal_pos_k=temp_key_pos,
                    temporal_attn_mask=temp_attn_mask,
                    identity=identity,
                )
            elif op == "ffn":
                x = layer(x, identity=identity)
            elif op == "norm":
                if self.pre_norm:
                    identity = x
                x = layer(x)

        # Upsample head: (B, num_joint, num_chunk, embed_dims) ->
        # (B, num_joint, input_steps, state_dims)
        x = self.head(x)

        # Permute to output shape: (B, input_steps, num_joint, state_dims)
        x = x.permute(0, 2, 1, 3)

        return x

    def _encode_actions(
        self,
        action_sequence: torch.Tensor,
        hist_robot_state: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        *,
        joint_mask: Optional[torch.Tensor] = None,
        joint_scale_shift: Optional[torch.Tensor] = None,
        pose_center: Optional[torch.Tensor] = None,
        pose_scale: Optional[torch.Tensor] = None,
        rotation_aug: Optional[torch.Tensor] = None,
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
        mobile_traj: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]
    ]:
        """Normalize an action sequence and run it through the encoder.

        :meth:`forward` and :meth:`encode_to_indices` both encode through
        here, so their tokens come from one implementation.

        Returns:
            encoded: Encoder output, in the encoder's own space.
            hist_norm: History in the input space, augmented.
            action_norm: Actions in the input space, augmented.
            robot_feature: State embedding, or None when the encoder
                does not use history features.
        """
        hist_norm = self.normalize(
            hist_robot_state,
            joint_scale_shift,
            joint_mask,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=rotation_aug,
            joint_norm=self.input_joint_norm,
        )
        action_norm = self.normalize(
            action_sequence,
            joint_scale_shift,
            joint_mask,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=rotation_aug,
            joint_norm=self.input_joint_norm,
        )
        encoder_input = self.to_relative(
            action_norm,
            hist_norm[:, -1:, :, :],
            self.input_type,
            joint_mask,
            inverse=False,
        )

        robot_feature = None
        if self._use_state_feature_encoder:
            robot_feature = self.robot_encoder(
                hist_norm,
                joint_distance=joint_relative_pos,
                joint_mask=joint_mask,
            )

        with_mobile = mobile_traj is not None
        if with_mobile:
            encoder_input = append_mobile_pose(encoder_input, mobile_traj)
            robot_feature = pad_mobile_features(robot_feature)
            joint_relative_pos, virtual_joint_rela_pos = mobile_joint_graph(
                joint_relative_pos, virtual_joint_rela_pos
            )
            # Physical angle masking is independent of the always-hidden
            # mobile angle. Keep the physical mask for normalization and FK.
            encoder_mask = torch.zeros(
                encoder_input.shape[0],
                encoder_input.shape[2],
                dtype=torch.bool,
                device=encoder_input.device,
            )
            if self.mask_input_joint and joint_mask is not None:
                encoder_mask[:, :-1] = joint_mask
            encoder_mask[:, -1] = True
        else:
            encoder_mask = joint_mask

        encoded = self._run_encoder(
            encoder_input,
            joint_relative_pos,
            encoder_mask,
            robot_feature,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
            with_mobile=with_mobile,
        )
        return encoded, hist_norm, action_norm, robot_feature

    def _decoder_reference(
        self,
        hist_robot_state: torch.Tensor,
        hist_norm_encoder: torch.Tensor,
        joint_scale_shift: Optional[torch.Tensor],
        joint_mask: Optional[torch.Tensor],
        pose_center: Optional[torch.Tensor] = None,
        pose_scale: Optional[torch.Tensor] = None,
        rotation_aug: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Last history frame, in the decoder's space.

        The decoder predicts relative to this frame. It is the encoder's
        normalization when the two spaces agree, and its own otherwise.
        """
        if self.output_joint_norm == self.input_joint_norm:
            hist_norm_decoder = hist_norm_encoder
        else:
            hist_norm_decoder = self.normalize(
                hist_robot_state,
                joint_scale_shift,
                joint_mask,
                pose_center=pose_center,
                pose_scale=pose_scale,
                rotation_aug=rotation_aug,
                joint_norm=self.output_joint_norm,
            )
        return hist_norm_decoder[:, -1:, :, :]

    def _decode_actions(
        self,
        quantized: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        joint_mask: Optional[torch.Tensor],
        ref_state_decoder: torch.Tensor,
        robot_feature: Optional[torch.Tensor],
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
        if_mobile: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Decode quantized codes into an absolute action sequence.

        :meth:`forward`, the prefix-reconstruction losses and
        :meth:`decode_from_indices` all decode through here, so their
        predictions share a space: the decoder's, absolute.
        """
        if if_mobile:
            joint_relative_pos, virtual_joint_rela_pos = mobile_joint_graph(
                joint_relative_pos, virtual_joint_rela_pos
            )
        decoded_raw = self._run_decoder(
            quantized,
            joint_relative_pos,
            robot_feature if self._use_state_feature_decoder else None,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
        )
        decoded_raw, mobile_traj = split_mobile_pose(decoded_raw, if_mobile)
        physical = self.to_relative(
            decoded_raw,
            ref_state_decoder,
            self.prediction_type,
            joint_mask,
            inverse=True,  # relative → absolute
        )
        return physical, mobile_traj

    @property
    def encode_path_module_names(self) -> tuple[str, ...]:
        """Top-level module names ``encode_to_indices`` flows through.

        ``state_embed`` appears only when ``mask_input_joint`` builds
        one; ``virtual_joint_embed`` when virtual joints are on, since
        the encode path concatenates it onto the token rows;
        ``robot_encoder`` when ``use_state_feature`` includes the
        encoder. Every other encode-side module is unconditional.
        """
        names: list[str] = []
        if self.state_embed is not None:
            names.append("state_embed")
        names.extend(["encoder_input_fc", "encoder_layers", "fsq.project_in"])
        if self.use_virtual_joint:
            names.append("virtual_joint_embed")
        if self._use_state_feature_encoder:
            names.append("robot_encoder")
        return tuple(names)

    @property
    def decode_path_module_names(self) -> tuple[str, ...]:
        """Top-level module names ``decode_from_indices`` flows through.

        The decode flow seeds from ``robot_encoder``'s last history
        step.
        """
        names: list[str] = [
            "fsq.project_out",
            "decoder_layers",
            "head",
        ]
        if self._use_state_feature_decoder:
            names.append("robot_encoder")
        return tuple(names)

    def encode_to_indices(
        self,
        action_sequence: torch.Tensor,
        hist_robot_state: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        joint_mask: Optional[torch.Tensor] = None,
        joint_scale_shift: Optional[torch.Tensor] = None,
        arm_length: Optional[torch.Tensor] = None,
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
        mobile_traj: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministically encode raw actions into codebook indices.

        Runs the encoding half of :meth:`forward` WITHOUT rotation
        augmentation or loss computation, so in `eval` mode the indices
        are bit-equivalent to those `forward` produces on the same batch
        with augmentation disabled.

        Notes on gradients and eval semantics:

        - This method does not toggle `self.training` or call
          `torch.no_grad()`. Callers control both, e.g. wrap with
          `torch.no_grad()` for the default inference-style path, or
          keep gradients enabled to finetune the FSQ encoder with the
          Straight-Through Estimator from
          :func:`~vector_quantize_pytorch.finite_scalar_quantization.round_ste`.
        - Encoding is deterministic regardless of surrounding state
          only in eval mode; call `self.eval()` before invoking.

        Args:
            action_sequence: Robot action trajectory (absolute, original
                scale). Shape: (B, input_steps, num_joint, state_dims)
            hist_robot_state: Historical robot state (reference frame,
                original scale).
                Shape: (B, hist_steps, num_joint, state_dims)
            joint_relative_pos: Pairwise distances between joints.
                Shape: (B, num_joint, num_joint)
            joint_mask: Optional mask for joints vs grippers.
                Shape: (B, num_joint)
            joint_scale_shift: Scale and shift for joint normalization.
                Shape: (B, num_joint, 2)
            arm_length: Per-sample position scale, (B,) or (B, 1, 1, 1).
                Required when ``use_position_scaling`` is set.
            virtual_joint_rela_pos: Pairwise distances over real +
                virtual joints, shape `(B, num_joint + V, num_joint + V)`.
                Required when `self.use_virtual_joint` is True.
            mobile_traj: Optional raw ego-relative xyz + wxyz poses,
                `(B, input_steps, 7)`. Supplying this enables mobile encoding,
                adding one token row in either tokenizer mode. Physical
                transforms do not touch these poses or their quaternion signs.

        Returns:
            Tuple `(indices, quantized)` where:

            - `indices`: Shape `(B, num_token_joint, num_chunk,
              num_quantizers)`. Discrete codebook indices.
            - `quantized`: Shape `(B, num_token_joint, num_chunk,
              embed_dims)`. Post-FSQ continuous features. Carries STE
              gradients back to the encoder when `grad` is enabled; pass
              to :meth:`decode_from_indices` via `quantized_override` to
              preserve the gradient path through the decoder.
        """
        if mobile_traj is not None:
            validate_mobile_pose(mobile_traj, *action_sequence.shape[:2])
        pose_center, pose_scale = self.get_pose_params(
            hist_robot_state,
            arm_length,
        )
        # No rotation augmentation, so the same batch always encodes the
        # same way.
        encoded, _, _, _ = self._encode_actions(
            action_sequence,
            hist_robot_state,
            joint_relative_pos,
            joint_mask=joint_mask,
            joint_scale_shift=joint_scale_shift,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=None,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
            mobile_traj=mobile_traj,
        )
        quantized, indices, _ = self._run_quantizer(encoded)
        return indices, quantized

    def decode_from_indices(
        self,
        indices: torch.Tensor,
        hist_robot_state: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        joint_mask: Optional[torch.Tensor] = None,
        joint_scale_shift: Optional[torch.Tensor] = None,
        arm_length: Optional[torch.Tensor] = None,
        quantized_override: Optional[torch.Tensor] = None,
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
        if_mobile: bool = False,
        return_mobile_traj: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Decode action sequence directly from codebook indices.

        No rotation augmentation is applied, and the result is returned in
        the original scale.

        Args:
            indices: Codebook indices from the tokenizer or discrete decoder
                Shape: (B, num_token_joint, num_chunk,
                num_quantizers)
            hist_robot_state: Historical robot state (reference frame),
                in ORIGINAL scale, not normalized.
                Shape: (B, hist_steps, num_joint, state_dims)
            joint_relative_pos: Pairwise distances between joints
                Shape: (B, num_joint, num_joint)
            joint_mask: Optional mask for joints vs grippers
                Shape: (B, num_joint)
            joint_scale_shift: Scale and shift for joint normalization
                Shape: (B, num_joint, 2)
            arm_length: Per-sample position scale, (B,) or (B, 1, 1, 1).
                Required when ``use_position_scaling`` is set.
            quantized_override: Optional pre-computed quantized features
                Shape: (B, num_token_joint, num_chunk, embed_dims), as
                returned by :meth:`encode_to_indices`.
                When provided, this tensor replaces the `indices` dequantize
                step. Useful to preserve a Straight-Through-Estimator gradient
                path from the FSQ encoder (`encode_to_indices`) through the
                decoder.
            virtual_joint_rela_pos: Pairwise distances over real +
                virtual joints, shape `(B, num_joint + V, num_joint + V)`.
                Required when `self.use_virtual_joint` is True. V is
                inferred from `shape[1] - num_joint`.
            if_mobile: Decode the additional mobile token row. Geometry and
                history arguments still describe physical joints only.
            return_mobile_traj: Return `(physical_actions, mobile_traj)`;
                the latter is `(B, input_steps, 7)` when enabled, else None.
                The default return remains the physical action tensor.

        Returns:
            Reconstructed action sequence
                Shape: (B, input_steps, num_joint, state_dims)
        """
        if_mobile = mobile_enabled({"if_mobile": if_mobile})
        bs = hist_robot_state.shape[0]
        num_joint = joint_relative_pos.shape[1]

        # ============== Get pose params from kinematics (no rotation aug) ====
        pose_center, pose_scale = self.get_pose_params(
            hist_robot_state,
            arm_length=arm_length,
        )

        # Infer token geometry from physical metadata.
        if self.use_virtual_joint:
            assert virtual_joint_rela_pos is not None, (
                "virtual_joint_rela_pos is required for "
                "decode_from_indices when use_virtual_joint is True"
            )
            num_token_joint = virtual_joint_rela_pos.shape[1] - num_joint
        else:
            num_token_joint = num_joint
        # Mobile decoding adds one token row.
        num_token_joint += int(if_mobile)
        expected = (bs, num_token_joint, self.num_chunk, self.num_quantizers)
        if tuple(indices.shape) != expected:
            raise ValueError(f"indices must have shape {expected}")

        # The override keeps STE gradients from a prior encode pass alive.
        if quantized_override is not None:
            expected_features = (*expected[:3], self.embed_dims)
            if tuple(quantized_override.shape) != expected_features:
                raise ValueError(
                    f"quantized_override must have shape {expected_features}"
                )
            dequantized = quantized_override
        else:
            dequantized = self.fsq.get_output_from_indices(indices)

        dequantized = dequantized.reshape(
            bs, num_token_joint, self.num_chunk, self.embed_dims
        )

        # ============== Normalize for encoder (robot state embedding) ======
        hist_norm_encoder = self.normalize(
            hist_robot_state,
            joint_scale_shift,
            joint_mask,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=None,  # No augmentation at inference
            joint_norm=self.input_joint_norm,
        )

        # ============== Embed robot state if decoder needs it ==============
        robot_feature = None
        if self._use_state_feature_decoder:
            robot_feature = self.robot_encoder(
                hist_norm_encoder,
                joint_distance=joint_relative_pos,
                joint_mask=joint_mask,
            )

        # ============== Decode ==============
        ref_state_decoder = self._decoder_reference(
            hist_robot_state,
            hist_norm_encoder,
            joint_scale_shift,
            joint_mask,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=None,
        )
        if if_mobile:
            robot_feature = pad_mobile_features(robot_feature)
        pred, mobile_traj = self._decode_actions(
            dequantized,
            joint_relative_pos,
            joint_mask,
            ref_state_decoder,
            robot_feature,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
            if_mobile=if_mobile,
        )

        # ============== Denormalize to original scale ==============
        pred = self.denormalize(
            pred,
            joint_scale_shift,
            joint_mask,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=None,
            joint_norm=self.output_joint_norm,
        )
        return (pred, mobile_traj) if return_mobile_traj else pred

    def _decode_to_loss_space(
        self,
        quantized: torch.Tensor,
        joint_relative_pos: torch.Tensor,
        joint_mask: Optional[torch.Tensor],
        ref_state_decoder: torch.Tensor,
        robot_feature: Optional[torch.Tensor],
        joint_scale_shift: Optional[torch.Tensor],
        pose_center: Optional[torch.Tensor] = None,
        pose_scale: Optional[torch.Tensor] = None,
        rotation_aug: Optional[torch.Tensor] = None,
        virtual_joint_rela_pos: Optional[torch.Tensor] = None,
        if_mobile: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Decode codes and move the result into the space losses use.

        Returns:
            Absolute robot state, joint angles in ``LOSS_JOINT_NORM`` and
            poses in the robot's own metric space, which is what forward
            kinematics returns. Both the reconstruction and every prefix
            stage are scored there.
        """
        absolute, mobile_traj = self._decode_actions(
            quantized,
            joint_relative_pos,
            joint_mask,
            ref_state_decoder,
            robot_feature,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
            if_mobile=if_mobile,
        )
        reprojected = self._reproject_joint_norm(
            absolute,
            self.output_joint_norm,
            LOSS_JOINT_NORM,
            joint_scale_shift,
            joint_mask,
        )
        pred = self.denormalize(
            reprojected,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=rotation_aug,
            joint_norm="none",
        )
        return pred, mobile_traj

    def _prefix_reconstruction_losses(
        self,
        all_codes: torch.Tensor,
        output: dict,
        inputs: dict,
        **decode_kwargs,
    ) -> dict:
        """Score the reconstruction each quantizer prefix already supports.

        A prefix is scored by the same loss as the full reconstruction, so
        it carries the forward-kinematics and consistency terms too
        wherever the batch enables them. Forward kinematics therefore runs
        once per scored stage.

        Args:
            all_codes: Per-stage codes, stage-major.
            output: The reconstruction dictionary, reused as the loss's
                model outputs with ``pred`` replaced per stage.
            inputs: The batch the main loss is given, including any
                chunk-collapsed ``pred_mask``.
            **decode_kwargs: Forwarded to :meth:`_decode_to_loss_space`.

        Returns:
            One ``loss_prefix_q<stage>_*`` entry per term per scored stage,
            scaled by that stage's weight. Empty when prefix losses are
            disabled.
        """
        if (
            self.prefix_reconstruction_loss_weights is None
            or self.loss_fn is None
        ):
            return {}

        loss_dict = {}
        prefix_quantized = torch.zeros_like(all_codes[0])
        for stage, weight in enumerate(
            self.prefix_reconstruction_loss_weights
        ):
            prefix_quantized = prefix_quantized + all_codes[stage]
            if stage == self.num_quantizers - 1 or weight == 0.0:
                continue

            prefix_reconstructed, prefix_mobile = self._decode_to_loss_space(
                prefix_quantized, **decode_kwargs
            )
            stage_losses = self.loss_fn(
                {
                    **output,
                    "pred": prefix_reconstructed,
                    "pred_mobile_traj": prefix_mobile,
                },
                inputs,
            )
            for key, value in stage_losses.items():
                name = key.removeprefix("loss_")
                loss_dict[f"loss_prefix_q{stage + 1}_{name}"] = value * weight
        return loss_dict

    def forward(self, inputs: dict) -> Union[dict, List[dict]]:
        """Reconstruct an action sequence, and score it while training.

        Args:
            inputs: Batch dictionary containing:

                - pred_robot_state: (B, input_steps, num_joint, state_dims)
                  Robot action trajectory (absolute values, original scale)
                - hist_robot_state: (B, hist_steps, num_joint, state_dims)
                  Historical robot state (reference frame)
                - joint_relative_pos: (B, num_joint, num_joint)
                  Pairwise distances between joints. Falls back to
                  ``kinematics`` when absent.
                - virtual_joint_relative_pos: (B, J+V, J+V)
                  Required when ``use_virtual_joint``; a ``KeyError``
                  otherwise.
                - arm_length: (B,)
                  Required when ``use_position_scaling``; a
                  ``ValueError`` otherwise.
                - kinematics: List of kinematics objects, optional
                  Read only as the ``joint_relative_pos`` fallback and
                  to build ``embodiment_mat`` for the loss
                - joint_mask: (B, num_joint) optional
                  Mask for joints (True) vs grippers (False)
                - joint_scale_shift: (B, num_joint, 2) optional
                  Scale and shift for joint normalization
                - pred_mask: (B, input_steps) optional
                  Per-step validity, collapsed to chunks for the loss
                - if_mobile: Homogeneous boolean flag, missing means False
                - mobile_traj: (B, input_steps, 7), required when enabled;
                  raw ego-relative xyz + wxyz, bypassing physical transforms
                - state_loss_weights, embodiment_mat: optional, passed
                  through to the loss

        Returns:
            While training, a dictionary holding:

                - pred: Reconstruction, absolute, in the loss space
                - target: Target, absolute, in the loss space
                - indices: Codebook indices
                - pred_mobile_traj, target_mobile_traj: Raw mobile poses,
                  or None when disabled. Physical pred/target stay unchanged.
                - timesteps, num_parallel: None, read by the shared loss
                - loss_* : Loss terms

            Otherwise the per-sample prediction list
            :meth:`post_process` builds.
        """
        output = self._reconstruct(inputs)
        if self.training:
            return output
        return self.post_process(output, inputs)

    def _reconstruct(self, inputs: dict) -> dict:
        """Encode an action sequence, quantize it, and reconstruct it.

        Args:
            inputs: Batch dictionary; :meth:`forward` lists the keys read.

        Returns:
            The loss-facing dictionary :meth:`forward` documents, without
            the loss terms outside training mode.
        """
        # Extract components from batch dict
        action_sequence = inputs["pred_robot_state"]
        hist_robot_state = inputs["hist_robot_state"]
        joint_scale_shift = inputs.get("joint_scale_shift")
        joint_mask = inputs.get("joint_mask")
        with_mobile = mobile_enabled(inputs)
        mobile_traj = inputs.get("mobile_traj") if with_mobile else None
        if with_mobile:
            validate_mobile_pose(mobile_traj, *action_sequence.shape[:2])

        # Get joint relative positions from kinematics
        if "joint_relative_pos" in inputs:
            joint_relative_pos = inputs["joint_relative_pos"]
        else:
            joint_relative_pos = torch.stack(
                [k.joint_relative_pos for k in inputs["kinematics"]]
            ).to(action_sequence)

        # V (= virtual_joint_rela_pos.shape[1] - num_joint) is per-batch
        # and per-embodiment; batches are dataset-homogeneous by the sampler
        # so V is constant within a single forward pass.
        virtual_joint_rela_pos = None
        if self.use_virtual_joint:
            virtual_joint_rela_pos = inputs["virtual_joint_relative_pos"]

        # ============== Normalize and encode ==============
        bs = action_sequence.shape[0]

        q_aug = self.generate_rotation_augmentation(
            bs, action_sequence.device, action_sequence.dtype
        )
        pose_center, pose_scale = self.get_pose_params(
            hist_robot_state,
            inputs.get("arm_length"),
        )
        (
            encoded,
            hist_norm_encoder,
            action_norm_encoder,
            robot_feature,
        ) = self._encode_actions(
            action_sequence,
            hist_robot_state,
            joint_relative_pos,
            joint_mask=joint_mask,
            joint_scale_shift=joint_scale_shift,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=q_aug,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
            mobile_traj=mobile_traj,
        )

        # ============== Quantize ==============
        use_prefix_losses = (
            self.training
            and self.prefix_reconstruction_loss_weights is not None
            and self.loss_fn is not None
        )
        quantized, indices, all_codes = self._run_quantizer(
            encoded, return_all_codes=use_prefix_losses
        )

        # ============== Decode ==============
        # Decoder-only state features are computed here.
        if self.use_state_feature == "decoder":
            robot_feature = self.robot_encoder(
                hist_norm_encoder,
                joint_distance=joint_relative_pos,
                joint_mask=joint_mask,
            )
            if with_mobile:
                robot_feature = pad_mobile_features(robot_feature)

        ref_state_decoder = self._decoder_reference(
            hist_robot_state,
            hist_norm_encoder,
            joint_scale_shift,
            joint_mask,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=q_aug,
        )
        decode_kwargs = dict(
            joint_relative_pos=joint_relative_pos,
            joint_mask=joint_mask,
            ref_state_decoder=ref_state_decoder,
            robot_feature=robot_feature,
            joint_scale_shift=joint_scale_shift,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=q_aug,
            virtual_joint_rela_pos=virtual_joint_rela_pos,
            if_mobile=with_mobile,
        )
        reconstructed, pred_mobile = self._decode_to_loss_space(
            quantized, **decode_kwargs
        )

        # ============== Loss ==============
        # The target starts in the encoder's space.
        target = self._reproject_joint_norm(
            action_norm_encoder,
            self.input_joint_norm,
            LOSS_JOINT_NORM,
            joint_scale_shift,
            joint_mask,
        )
        target = self.denormalize(
            target,
            pose_center=pose_center,
            pose_scale=pose_scale,
            rotation_aug=q_aug,
            joint_norm="none",
        )

        output = {
            "pred": reconstructed,  # loss space, absolute
            "target": target,  # loss space, absolute
            "indices": indices,
            "pred_mobile_traj": pred_mobile,
            "target_mobile_traj": mobile_traj,
            # No diffusion timestep and no parallel sampling here.
            "timesteps": None,
            "num_parallel": None,
        }
        # Compute loss if in training mode
        if self.training:
            if self.loss_fn is None:
                raise ValueError(
                    "training requires a loss; set `training_cfg.loss`"
                )
            loss_inputs = inputs
            # A token either encodes a usable span or it does not,
            # so validity is decided per chunk.
            collapsed = chunk_collapse_pred_mask(
                inputs.get("pred_mask"), self.chunk_size
            )
            if collapsed is not None:
                loss_inputs = {**loss_inputs, "pred_mask": collapsed}
            loss_dict = self.loss_fn(output, loss_inputs)
            if all_codes is not None:
                loss_dict.update(
                    self._prefix_reconstruction_losses(
                        all_codes, output, loss_inputs, **decode_kwargs
                    )
                )
            output.update(loss_dict)

        return output

    def post_process(self, model_outs: dict, inputs: dict) -> List[dict]:
        """Split a reconstruction into per-sample predictions.

        Args:
            model_outs: A reconstruction dictionary, holding ``pred`` in
                the loss space.
            inputs: Batch dictionary, read for ``joint_scale_shift``.

        Returns:
            One dictionary per sample, each holding ``pred_actions`` of
            shape (num_traj, num_steps, num_joint, state_dims) in the
            robot's own units. ``num_traj`` is 1: one trajectory is
            reconstructed per sample. When present, ``indices`` carries
            the token-row/chunk/stage grid for codebook diagnostics.
        """
        pred = model_outs["pred"]
        joint_scale_shift = inputs.get("joint_scale_shift")
        results = []
        for i in range(pred.shape[0]):
            pred_actions = pred[i][None]
            # Poses leave the loss space already metric; only the
            # joint-angle channel carries a scale and shift.
            if joint_scale_shift is not None:
                pred_actions = apply_scale_shift(
                    pred_actions,
                    joint_scale_shift[i][None],
                    inverse=True,
                )
            entry = dict(pred_actions=pred_actions)
            if "indices" in model_outs:
                entry["indices"] = model_outs["indices"][i]
            if model_outs.get("pred_mobile_traj") is not None:
                entry["pred_mobile_trajs"] = model_outs["pred_mobile_traj"][i][
                    None
                ]
            results.append(entry)
        return results

    @property
    def codebook_size(self) -> int:
        """Return the codebook size of the FSQ quantizer."""
        return self.fsq.codebook_size

    @property
    def num_quantizers(self) -> int:
        """Return the number of residual quantizer stages."""
        return self.fsq.num_quantizers

    def save_pretrained(self, save_path: str):
        """Save model checkpoint.

        Args:
            save_path: Path to save the checkpoint (.pt or .safetensors)
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if save_path.endswith(".safetensors"):
            from safetensors.torch import save_model

            save_model(self, save_path)
        else:
            torch.save({"state_dict": self.state_dict()}, save_path)

        logger.info(f"Model saved to {save_path}")


class HoloBrainActionTokenizerConfig(TorchModuleCfg[HoloBrainActionTokenizer]):
    """Config for :class:`HoloBrainActionTokenizer`."""

    class_type: ClassType_co[HoloBrainActionTokenizer] = (
        HoloBrainActionTokenizer
    )
    transformer_cfg: HoloBrainTokenizerTransformerConfig
    """Attention/FFN modules, operation orders, causal and pre-norm flags."""
    base_cfg: HoloBrainTokenizerBaseConfig
    """Dims, sequence length, FSQ quantizer, head, robot state encoder."""
    transform_cfg: HoloBrainTokenizerTransformConfig
    """Coordinate transform and normalization strategy."""
    training_cfg: Optional[HoloBrainTokenizerTrainingConfig] = None
    """Loss function. `None` means inference-only."""
