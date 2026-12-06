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

"""Configuration data classes for the HoloBrain discrete decoder.

Pure data containers, kept in their own module so the logic files stay
free of circular imports.
"""

from typing import Dict, List, Literal, Optional, Union

from robo_orchard_core.utils.config import Config

from holobrain.models.mixin import TorchModuleCfgType_co
from holobrain.utils.build import DelayInitDictType

MODULE_TYPE = TorchModuleCfgType_co | DelayInitDictType

#: Operations the discrete decoder's layer loop knows how to run. A `None`
#: entry in `operation_order` is a structural placeholder, kept so the
#: per-layer slot indices line up with a diffusion HoloBrain's.
DISCRETE_DECODER_OPS = (
    "norm",
    "ffn",
    "img_cross_attn",
    "text_cross_attn",
    "temp_joint_attn",
    "multi_modal_attn",
)


class HoloBrainDiscreteDecoderTransformerConfig(Config):
    """Transformer config of the HoloBrain discrete decoder.

    The robot state is always attended in *concat* form: the state prefix
    and the query sequence are concatenated on the temporal axis inside
    the ``temp_joint`` sub-branch, so that branch subsumes both query
    self-attention and state cross-attention. There is therefore no
    separate self-attention slot.

    Args:
        img_cross_attn (MODULE_TYPE): Cross attention between query and
            image features.
        text_cross_attn (MODULE_TYPE): Cross attention between query and
            text features.
        temp_joint_attn (MODULE_TYPE): Temporal-joint attention, carrying
            both the spatial gate and the temporal RoPE.
        norm_layer (MODULE_TYPE): Normalization layer.
        ffn (MODULE_TYPE): Feed-forward network.
        multi_modal_attn (Optional[MODULE_TYPE]): Router-based fused
            attention over image, text and temp-joint. When given and
            named in ``operation_order``, one fused layer covers the
            three separate slots. Defaults to None.
        operation_order (List[str | None]): Operations per layer, each
            one of :data:`DISCRETE_DECODER_OPS` or None.
        num_layers (int): Number of transformer layers.
        pre_norm (bool): Use pre-normalization. Defaults to True.
    """

    img_cross_attn: MODULE_TYPE
    text_cross_attn: MODULE_TYPE
    temp_joint_attn: MODULE_TYPE
    norm_layer: MODULE_TYPE
    ffn: MODULE_TYPE
    multi_modal_attn: Optional[MODULE_TYPE] = None
    operation_order: List[Union[str, None]]
    num_layers: int
    pre_norm: bool = True

    @property
    def op_config_map(self) -> dict:
        """Module config per operation name."""
        return {
            "img_cross_attn": self.img_cross_attn,
            "text_cross_attn": self.text_cross_attn,
            "temp_joint_attn": self.temp_joint_attn,
            "multi_modal_attn": self.multi_modal_attn,
            "norm": self.norm_layer,
            "ffn": self.ffn,
        }


class HoloBrainDiscreteDecoderBaseConfig(Config):
    """Base config of the HoloBrain discrete decoder.

    Args:
        embed_dims (int): Feature embedding dimension. Defaults to 256.
        num_latent_chunks (int): Number of temporal latent chunks ``T_c``.
            Defaults to 8.
        num_quantizers (int): Number of quantizer stages ``Q``. Defaults
            to 4.
        codebook_size (int): Classes per quantizer stage. Must equal the
            product of the tokenizer's FSQ levels.
        feature_level (Union[int, List[int]]): Image feature level(s).
        state_dims (int): Robot state width. Defaults to 8.
        hist_steps (int): History length ``T_h``. Defaults to 1.
        act_cfg (Optional[MODULE_TYPE]): Activation for the
            classification heads.
        state_norm_as_tokenizer (bool): Whether the robot encoder sees
            the history in the tokenizer's input space. True (default):
            joint angles scaled by ``joint_scale_shift``, poses centered
            on the last history frame and divided by ``arm_length``,
            quaternions hemisphere-standardized. False: the diffusion
            decoder's space -- ``apply_scale_shift`` alone, poses in the
            robot's own metric units.
        temperature (float): Logit temperature when sampling tokens.
            0 (default) decodes greedily by argmax; any positive value
            samples from the tempered distribution.
        top_k (int): If above 0, sample only from the top-k tokens.
            Defaults to 0.
        top_p (float): Nucleus threshold. Defaults to 1.0.
        eval_reconstruction (bool): Also decode ground-truth tokens during
            supervised evaluation, for tokenizer reconstruction metrics.
            Defaults to False; adds no decoding to training or deployment.
        num_input_quantizer_stages (Optional[int]): Caps how many stages
            ``Q_in`` feed the code stream. Output heads and losses
            still use all ``Q``. Defaults to None, meaning all of them.
        decode_axis_order (List[str]): The axis names ``"Tc"``, ``"vJ"``
            and ``"Q"`` in decode priority, most major first.
        decode_axis_mode (Dict[str, str]): Decode role per axis, keyed by
            those names. ``"ar"`` gives the axis its own autoregressive
            level, nested below every ``"ar"`` axis above it; ``"delay"``
            puts it on the single shared wavefront, and at least two axes
            must take it; ``"parallel"`` leaves it unordered.
        causal_along_latent_chunk (bool): When True, a position reads no
            key from a later latent chunk; its own chunk stays open.
            Applied on top of the schedule, not implied by it. Defaults
            to False.
        causal_along_virtual_joint (bool): The same along the
            virtual-joint axis. Row order follows the layout grid and
            carries no kinematic meaning. Defaults to False.
        causal_along_quantizer_stage (bool): The same along the
            quantizer-stage axis. Defaults to False.
        virtual_joint_delay_order_by (str): Which ordinal each virtual
            joint takes on the ``vJ`` axis. ``"virtual_joint_index"``
            (default) is the layout row order. ``"chain_pos"`` is the
            position within the joint's own chain, tied across chains,
            which caps the axis span at ``max_chain_length-1``.
            ``"chain_pos_then_chain"`` breaks
            that tie by chain; ``"chain_then_chain_pos"`` runs whole
            chains one after another. The last three read
            ``virtual_joint_chain_index`` and
            ``virtual_joint_chain_offset`` from the batch.
        virtual_joint_delay_reverse (bool): Count each chain's ordinal
            from the end of its link list rather than the start. That
            list order is a declaration convention, not a kinematic root,
            which is what this flag exists to ablate. Defaults to False.
        mtp_num_future_chunks (int): Number of auxiliary stage-0 future-chunk
            prediction horizons. Defaults to 0, disabling MTP. Must be less
            than ``num_latent_chunks``; positive values require
            ``causal_along_latent_chunk``.
        mtp_head_mode (Literal["independent", "shared_output"]): In
            "independent" mode, each future-offset head has its own vocabulary
            projection. "shared_output" reuses the primary stage-0 head's final
            vocabulary projection. Defaults to "independent"; only used when
            MTP is enabled.
        load_tokenizer_separately (bool): Load the tokenizer from
            ``tokenizer_checkpoint``. Set False when a full policy
            checkpoint already carries those weights. Defaults to True.
        tokenizer_checkpoint (Optional[str]): Path or URL to a trained
            tokenizer checkpoint.
        init_robot_encoder_from_tokenizer (bool): Initialize the
            predictor's ``robot_encoder`` from the tokenizer's at build
            time, when ``load_tokenizer_separately`` is True.
    """

    embed_dims: int = 256
    num_latent_chunks: int = 8
    num_quantizers: int = 4
    codebook_size: int = 1000
    feature_level: int | List[int] = 0
    state_dims: int = 8
    hist_steps: int = 1
    act_cfg: Optional[MODULE_TYPE] = None
    state_norm_as_tokenizer: bool = True
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    eval_reconstruction: bool = False
    num_input_quantizer_stages: Optional[int] = None

    decode_axis_order: List[str]
    decode_axis_mode: Dict[str, str]

    causal_along_latent_chunk: bool = False
    causal_along_virtual_joint: bool = False
    causal_along_quantizer_stage: bool = False
    virtual_joint_delay_order_by: Literal[
        "virtual_joint_index",
        "chain_pos",
        "chain_pos_then_chain",
        "chain_then_chain_pos",
    ] = "virtual_joint_index"
    virtual_joint_delay_reverse: bool = False

    mtp_num_future_chunks: int = 0
    mtp_head_mode: Literal["independent", "shared_output"] = "independent"

    load_tokenizer_separately: bool = True
    tokenizer_checkpoint: Optional[str] = None
    init_robot_encoder_from_tokenizer: bool = False


class HoloBrainDiscreteDecoderTrainingConfig(Config):
    """Training config for the HoloBrain discrete decoder.

    Args:
        loss (Optional[MODULE_TYPE]): Loss module configuration.
        temporal_attn_drop (Optional[float]): Per-sample probability of
            blocking the whole robot-state prefix, as a regularizer.
        token_corrupt_ratio (float | List[float]): Probability of
            replacing each ground-truth token index with its adjacent
            lattice point -- one FSQ digit moved by ``+-1``. Either a
            scalar shared by every quantizer stage, or one ratio per
            stage; a short list is padded with its last value. Defaults
            to 0.0.
        joint_noise_corrupt_prob (float): Per-sample probability of
            joint-space, FK-grounded corruption: a contiguous span of
            latent chunks is perturbed and re-tokenized online. Defaults
            to 0.0, which disables the path.
        joint_noise_chunk_min (int): Minimum span in latent chunks,
            inclusive. At least 2. Training-only.
        joint_noise_chunk_max (int): Maximum span in latent chunks,
            inclusive, capped by ``num_latent_chunks`` at runtime.
        freeze_robot_encoder (bool): Disable parameter gradients for
            ``robot_encoder``. Training-only.
        finetune_tokenizer_encoder (bool): Unfreeze the tokenizer's encode path
            for end-to-end finetuning, so straight-through gradients
            reach it. Requires an action loss.
        finetune_tokenizer_decoder (bool): Unfreeze the tokenizer's decode
            path. Requires an action loss.
    """

    loss: Optional[MODULE_TYPE] = None
    temporal_attn_drop: Optional[float] = None
    token_corrupt_ratio: float | List[float] = 0.0
    joint_noise_corrupt_prob: float = 0.0
    joint_noise_chunk_min: int = 2
    joint_noise_chunk_max: int = 4
    freeze_robot_encoder: bool = False
    finetune_tokenizer_encoder: bool = False
    finetune_tokenizer_decoder: bool = False
