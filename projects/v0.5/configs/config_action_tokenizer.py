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

"""Configuration for action tokenizer pretraining.

Compresses robot action sequences into discrete tokens with a residual
FSQ bottleneck.

Usage:
    python train.py --config configs/config_action_tokenizer.py
"""

config = dict(
    # Data configuration
    pred_steps=64,
    hist_steps=1,
    state_dims=8,
    # Model architecture
    embed_dims=384,
    chunk_size=4,
    encoder_layers=4,
    decoder_layers=4,
    encode_causal=True,
    decode_causal=True,
    # use_causal_head: expand chunks into steps with CausalUpsampleHead, so
    # an output step never reads a later chunk. False selects UpsampleHead.
    use_causal_head=True,
    # virtual_joint_ratio: per-arm joints per virtual joint; 0 disables
    # placement. Above 0 every batch must carry
    # `virtual_joint_relative_pos`, which `AddVirtualJoints` supplies.
    virtual_joint_ratio=6,
    # joint_relative_range: must cover the widest joint graph in the mix.
    joint_relative_range=60,
    num_heads=8,
    ffn_dim=3072,
    # use_state_feature: whether attending to historical robot state features.
    # Options: "none", "encoder", "decoder", "both".
    use_state_feature="decoder",
    robot_encoder_layers=4,
    # FSQ configuration
    fsq_levels=[8, 5, 5, 5],  # target size 1000
    # fsq_levels=[7, 5, 5, 5, 5],  # target size 4375
    # fsq_levels=[8, 8, 8, 6, 5],  # target size 15360
    # fsq_levels=[8, 8, 8, 5, 5, 5],  # target size 64000
    num_quantizers=3,
    residual_in_hidden=False,
    continuous_bottleneck=False,
    prefix_reconstruction_loss_weights=[0.25, 0.5, 1.0],
    # Normalization & Prediction Settings
    # {input,output}_joint_norm: which joint classes carry scale/shift
    # normalization in the encoder input and the decoder output. The
    # decoder space is internal: deploy denormalizes out of it and the
    # loss reprojects to its own space.
    # Options: joint, gripper, both, none.
    input_joint_norm="both",
    output_joint_norm="gripper",
    # use_mask_token: represent a hidden joint angle with a learned token.
    # Covers the encoder input and the history state; `mask_input_joint`
    # decides whether the encoder input hides anything at all.
    use_mask_token=True,
    mask_input_joint=False,
    # input_type: Transform encoder input relative to hist_robot_state
    # Options: absolute_joint_absolute_pose, absolute_joint_relative_pose,
    #          relative_joint_absolute_pose, relative_joint_relative_pose
    input_type="absolute_joint_absolute_pose",
    # prediction_type: How decoder output relates to target
    # Same options as input_type. Grippers always predicted as absolute.
    prediction_type="relative_joint_relative_pose",
    # Position normalization: center on the current sample, then divide by
    # the embodiment's `arm_length`.
    use_position_centering=True,
    use_position_scaling=True,
    # use_rotation_aug: "full_so3", "small_angle", "axis_flip", or None
    use_rotation_aug=None,
    # eval_rotation_axis_flip: Apply axis_flip augmentation during inference
    eval_rotation_axis_flip=False,
    # ensure_quaternion_hemisphere: Enforce quaternion w >= 0
    ensure_quaternion_hemisphere=True,
    # relative_quat_mode: Mode for computing relative quaternion
    # Options: add-sub, so3-mult
    relative_quat_mode="so3-mult",
    # Training configuration
    batch_size=40,
    max_step=int(40e4),
    warmup_step=int(1e3),
    lr=1e-5,
    weight_decay=0.0005,
    step_log_freq=100,
    save_step_freq=int(1e4),
    num_workers=8,
    # Loss configuration
    # Per-component weights (state_loss_weights) come from dataset config
    loss_mode="smooth_l1",
    smooth_l1_beta=1e-4,
    with_consistent_loss=True,
    # Dataset loading flags
    # The tokenizer reads no pixels.
    load_image=False,
    load_depth=False,
    with_depth=False,
    # Data sources
    dataset_specs="dataset_specs",
    use_dataset_sample_weights=False,
    freeze_gc_after_init=True,
)

DEFAULT_MODEL_VERSION = "holobrain-0.5-tokenizer"

MODEL_VERSIONS = {
    "holobrain-0.5-tokenizer": dict(
        use_mask_token=True,
        use_causal_head=True,
        joint_relative_range=60,
        ffn_dim=2048,
        batch_size=60,
        checkpoint="https://huggingface.co/HorizonRobotics/HoloBrain-v0.5-Discrete/resolve/main/tokenizer/model.safetensors",
    ),
}


def build_model_cfg(config):
    """Build the model's typed config from a flat configuration dictionary.

    Constructs all four typed Config objects, computes encoder/decoder
    operation orders from layer counts, and builds sub-module configs,
    stopping short of instantiating the model.

    Args:
        config: Flat model configuration dict. Supported keys:

            Architecture:

                - embed_dims (int): Defaults to 256.
                - pred_steps (int): Action horizon. Defaults to 64.
                - state_dims (int): Defaults to 8.
                - chunk_size (int): Defaults to 8.
                - virtual_joint_ratio (int): Above 0 enables virtual
                  joints, and every batch must then carry
                  `virtual_joint_relative_pos`. Defaults to 0.
                - encoder_layers (int): Defaults to 4.
                - decoder_layers (int): Defaults to 4.
                - num_heads (int): Defaults to 8.
                - ffn_dim (int): Defaults to 2048.
                - pre_norm (bool): Defaults to True.
                - encode_causal (bool): Defaults to True.
                - decode_causal (bool): Defaults to True.
                - joint_relative_range (int|None): Hop-count span the
                  joint-distance embedding resolves. None keeps the
                  default band. Defaults to None.
                - use_causal_head (bool): Expand chunks into steps with
                  `CausalUpsampleHead`, so an output step never reads
                  a later chunk. False selects `UpsampleHead`.
                  Defaults to True.

            FSQ / Head:

                - fsq_levels (list): Defaults to [8, 5, 5, 5].
                - num_quantizers (int): Defaults to 4.
                - residual_in_hidden (bool): Subtract decoded stage
                  contributions in `embed_dims` rather than in the
                  small FSQ codebook dimension. Defaults to False.
                - continuous_bottleneck (bool): Use continuous FSQ
                  bottleneck instead of discrete. Defaults to False.
                - prefix_reconstruction_loss_weights (list): Optional
                  progressive reconstruction weights, one per
                  quantizer. See
                  ``HoloBrainTokenizerBaseConfig`` for the length
                  rule and the unread final entry.

            Robot state encoder:

                - use_state_feature (str): Options: "none", "encoder",
                  "decoder", "both". Defaults to "none".
                - robot_encoder_layers (int): Defaults to 4.
                - hist_steps (int): Defaults to 1.
                - hist_chunk_size (int): Defaults to min(chunk_size,
                  hist_steps).
                - mask_input_joint (bool): Defaults to False.
                - use_mask_token (bool): Represent a hidden joint angle
                  with a learned token rather than the constant -1.
                  Defaults to False.

            Transform / normalization:

                - input_type (str): Defaults to
                  "absolute_joint_absolute_pose".
                - prediction_type (str): Defaults to
                  "relative_joint_relative_pose".
                - input_joint_norm (str): Defaults to "both".
                - output_joint_norm (str): Defaults to "gripper".
                - use_position_centering (bool): Defaults to False.
                - use_position_scaling (bool): Defaults to False.
                - use_rotation_aug (str|None): Defaults to None.
                - eval_rotation_axis_flip (bool): Defaults to False.
                - ensure_quaternion_hemisphere (bool): Defaults to False.
                - relative_quat_mode (str): Defaults to "add-sub".

            Training / loss:

                - loss_mode (str): Passed to HoloBrainActionLoss. When
                  present, a loss is automatically configured.
                - smooth_l1_beta (float): Passed to the same loss.
                - with_consistent_loss (bool): Defaults to False.

    Returns:
        HoloBrainActionTokenizerConfig, ready to instantiate.
    """
    import math

    from torch import nn

    from holobrain.models.action_tokenizer.robust_residual_fsq import (  # noqa: E501
        RobustResidualFSQ,
    )
    from holobrain.models.action_tokenizer.tokenizer import (
        HoloBrainActionTokenizerConfig,
        HoloBrainTokenizerBaseConfig,
        HoloBrainTokenizerTrainingConfig,
        HoloBrainTokenizerTransformConfig,
        HoloBrainTokenizerTransformerConfig,
    )
    from holobrain.models.layers import (
        CausalUpsampleHead,
        JointGraphAttention,
        RotaryAttention,
        TemporalJointGraphAttention,
        UpsampleHead,
    )
    from holobrain.models.layers.transformer_layers import FFN
    from holobrain.models.robot_state_encoder import (
        HoloBrainEncoderBaseConfig,
        HoloBrainEncoderTransformerConfig,
        HoloBrainRobotStateEncoder,
    )

    # ── Derived scalars ──────────────────────────────────────────────────
    embed_dims = config.get("embed_dims", 256)
    # `pred_steps` is the action horizon the project configs declare;
    # `input_steps` is this model's own field name for the same span.
    input_steps = config.get("pred_steps", 64)
    chunk_size = config.get("chunk_size", 8)
    use_causal_head = config.get("use_causal_head", True)
    if use_causal_head and chunk_size % 2 != 0:
        raise ValueError(
            f"chunk_size must be even, got {chunk_size}. The causal "
            "head expands a chunk in two stages, by 2 and then by "
            "chunk_size // 2."
        )
    num_heads = config.get("num_heads", 8)
    ffn_dim = config.get("ffn_dim", 2048)
    state_dims = config.get("state_dims", 8)
    hist_steps = config.get("hist_steps", 1)
    hist_chunk_size = config.get(
        "hist_chunk_size", min(chunk_size, hist_steps)
    )
    encoder_layers = config.get("encoder_layers", 4)
    decoder_layers = config.get("decoder_layers", 4)
    use_virtual_joint = config.get("virtual_joint_ratio", 0) > 0
    use_mask_token = config.get("use_mask_token", False)
    joint_relative_range = config.get("joint_relative_range")
    # Residual-branch scaling: each block adds to the residual stream, so
    # a depth-independent output scale lets its variance grow with depth.
    attn_init_cfg = dict(
        output_proj_init="normal",
        output_proj_std=0.02 / math.sqrt(2 * decoder_layers),
    )
    # The FFN starts at exactly zero, making each block identity at init.
    ffn_init_cfg = dict(final_linear_init="zero")

    # ── Robot state encoder sub-config ───────────────────────────────────
    robot_encoder_cfg = None
    if config.get("use_state_feature", "none") != "none":
        robot_encoder_layers = config.get("robot_encoder_layers", 4)
        robot_encoder_cfg = dict(
            type=HoloBrainRobotStateEncoder,
            transformer_cfg=HoloBrainEncoderTransformerConfig(
                joint_self_attn=dict(
                    type=JointGraphAttention,
                    embed_dims=embed_dims,
                    num_heads=num_heads,
                    joint_relative_range=joint_relative_range,
                    **attn_init_cfg,
                ),
                norm_layer=dict(
                    type=nn.RMSNorm,
                    normalized_shape=embed_dims,
                ),
                ffn=dict(
                    type=FFN,
                    embed_dims=embed_dims,
                    feedforward_channels=ffn_dim,
                    act_cfg=dict(type=nn.SiLU, inplace=True),
                    **ffn_init_cfg,
                ),
                temp_self_attn=dict(
                    type=RotaryAttention,
                    embed_dims=embed_dims,
                    num_heads=num_heads,
                    max_position_embeddings=32,
                    **attn_init_cfg,
                ),
                operation_order=(
                    ["norm", "joint_self_attn", None, None, "norm", "ffn"]
                    * robot_encoder_layers
                    + ["norm"]
                ),
            ),
            base_cfg=HoloBrainEncoderBaseConfig(
                embed_dims=embed_dims,
                chunk_size=hist_chunk_size,
                act_cfg=dict(type=nn.SiLU, inplace=True),
                state_dims=state_dims,
                use_mask_token=use_mask_token,
            ),
        )

    # ── TransformerConfig ────────────────────────────────────────────────
    token_cross_attn_cfg = None
    if use_virtual_joint:
        token_cross_attn_cfg = dict(
            type=TemporalJointGraphAttention,
            embed_dims=embed_dims,
            num_heads=num_heads,
            max_position_embeddings=32,
            joint_relative_range=joint_relative_range,
            **attn_init_cfg,
        )
        decoder_op_order = [
            "norm",
            "token_cross_attn",
            "norm",
            "temp_joint_attn",
            "norm",
            "ffn",
        ] * decoder_layers + ["norm"]
    else:
        decoder_op_order = [
            "norm",
            "temp_joint_attn",
            "norm",
            "ffn",
        ] * decoder_layers + ["norm"]

    transformer_cfg = HoloBrainTokenizerTransformerConfig(
        temp_joint_attn=dict(
            type=TemporalJointGraphAttention,
            embed_dims=embed_dims,
            num_heads=num_heads,
            max_position_embeddings=32,
            joint_relative_range=joint_relative_range,
            **attn_init_cfg,
        ),
        token_cross_attn=token_cross_attn_cfg,
        norm_layer=dict(
            type=nn.RMSNorm,
            normalized_shape=embed_dims,
        ),
        ffn=dict(
            type=FFN,
            embed_dims=embed_dims,
            feedforward_channels=ffn_dim,
            act_cfg=dict(type=nn.SiLU, inplace=True),
            **ffn_init_cfg,
        ),
        encoder_operation_order=(
            ["norm", "temp_joint_attn", "norm", "ffn"] * encoder_layers
            + ["norm"]
        ),
        decoder_operation_order=decoder_op_order,
        pre_norm=config.get("pre_norm", True),
        encode_causal=config.get("encode_causal", True),
        decode_causal=config.get("decode_causal", True),
    )

    # ── Output head ──────────────────────────────────────────────────────
    # Both heads expand chunks back into steps. The causal one does it
    # in two `upsample_scales` stages behind a left-padded convolution,
    # so an output step never reads a later chunk; `UpsampleHead` sizes
    # its stages absolutely and its convolution is centred.
    head_kwargs = dict(
        input_dim=embed_dims,
        dims=[128, 64],
        norm=dict(type=nn.RMSNorm),
        act=dict(type=nn.SiLU, inplace=True),
        norm_act_idx=[0, 1],
        num_output_layers=2,
        out_dim=state_dims,
    )
    if use_causal_head:
        head_cfg = dict(
            type=CausalUpsampleHead,
            upsample_scales=[2, chunk_size // 2],
            **head_kwargs,
        )
    else:
        head_cfg = dict(
            type=UpsampleHead,
            upsample_sizes=[input_steps // chunk_size * 2, input_steps],
            **head_kwargs,
        )

    # ── BaseConfig ───────────────────────────────────────────────────────
    prefix_reconstruction_loss_weights = config.get(
        "prefix_reconstruction_loss_weights", None
    )
    if prefix_reconstruction_loss_weights is not None:
        if len(prefix_reconstruction_loss_weights) != config.get(
            "num_quantizers", 4
        ):
            raise ValueError(
                "prefix_reconstruction_loss_weights length must match "
                "num_quantizers"
            )
        if any(weight < 0.0 for weight in prefix_reconstruction_loss_weights):
            raise ValueError(
                "prefix_reconstruction_loss_weights must be non-negative"
            )
        prefix_reconstruction_loss_weights = [
            float(weight) for weight in prefix_reconstruction_loss_weights
        ]

    base_cfg = HoloBrainTokenizerBaseConfig(
        embed_dims=embed_dims,
        input_steps=input_steps,
        state_dims=state_dims,
        chunk_size=chunk_size,
        act_cfg=dict(type=nn.SiLU, inplace=True),
        fsq=dict(
            type=RobustResidualFSQ,
            levels=config.get("fsq_levels", [8, 5, 5, 5]),
            num_quantizers=config.get("num_quantizers", 4),
            dim=embed_dims,
            residual_in_hidden=config.get("residual_in_hidden", False),
            continuous_bottleneck=config.get("continuous_bottleneck", False),
        ),
        head=head_cfg,
        use_state_feature=config.get("use_state_feature", "none"),
        hist_chunk_size=hist_chunk_size,
        mask_input_joint=config.get("mask_input_joint", False),
        use_mask_token=use_mask_token,
        robot_encoder=robot_encoder_cfg,
        use_virtual_joint=use_virtual_joint,
        prefix_reconstruction_loss_weights=(
            prefix_reconstruction_loss_weights
        ),
    )

    # ── TransformConfig ──────────────────────────────────────────────────
    transform_cfg = HoloBrainTokenizerTransformConfig(
        input_type=config.get("input_type", "absolute_joint_absolute_pose"),
        prediction_type=config.get(
            "prediction_type", "relative_joint_relative_pose"
        ),
        input_joint_norm=config.get("input_joint_norm", "both"),
        output_joint_norm=config.get("output_joint_norm", "gripper"),
        use_position_centering=bool(
            config.get("use_position_centering", False)
        ),
        use_position_scaling=bool(config.get("use_position_scaling", False)),
        use_rotation_aug=config.get("use_rotation_aug", None),
        eval_rotation_axis_flip=config.get("eval_rotation_axis_flip", False),
        ensure_quaternion_hemisphere=config.get(
            "ensure_quaternion_hemisphere", False
        ),
        relative_quat_mode=config.get("relative_quat_mode", "add-sub"),
    )

    # ── TrainingConfig ───────────────────────────────────────────────────
    loss_cfg = None
    if "loss_mode" in config:
        from holobrain.models.loss import (
            HoloBrainActionLoss,
        )

        loss_cfg = dict(
            type=HoloBrainActionLoss,
            loss_mode=config["loss_mode"],
            smooth_l1_beta=config.get("smooth_l1_beta", 1.0),
            with_consistent_loss=config.get("with_consistent_loss", False),
        )
    elif "loss" in config:
        loss_cfg = config["loss"]

    training_cfg = HoloBrainTokenizerTrainingConfig(
        loss=loss_cfg,
    )

    return HoloBrainActionTokenizerConfig(
        transformer_cfg=transformer_cfg,
        base_cfg=base_cfg,
        transform_cfg=transform_cfg,
        training_cfg=training_cfg,
    )


def build_model(config):
    """Build the tokenizer from a flat configuration dictionary."""
    from holobrain.models.action_tokenizer import (
        HoloBrainActionTokenizer,
    )

    return HoloBrainActionTokenizer(build_model_cfg(config))


def build_training_dataset(config, lazy_init=False):
    """Build the training dataset.

    Uses the same datasets as HoloBrain but only needs action sequences,
    not images or text.
    """
    from dataset_factory import build_training_dataset as build

    return build(config, lazy_init)


def build_validation_datasets(config, lazy_init=False):
    """Build one validation dataset per spec, keyed by dataset name.

    Returns None if no validation_datasets are configured.
    """
    from dataset_factory import build_validation_datasets as build

    return build(config, lazy_init)


def build_validation_metrics(config):
    import math

    from dataset_factory import build_validation_metrics as build

    from holobrain.metrics.action import ActionMetric
    from holobrain.metrics.base import MetricDict
    from holobrain.metrics.discrete import CodebookUsageMetric

    def action_metric(**kwargs):
        metrics = {"": ActionMetric(**kwargs)}
        if not config.get("continuous_bottleneck", False):
            metrics["codebook"] = CodebookUsageMetric(
                codebook_size=math.prod(config["fsq_levels"]),
                num_quantizers=config["num_quantizers"],
                chunk_size=config["chunk_size"],
            )
        return MetricDict(metrics)

    return build(config, action_metric_override=action_metric)


def build_optimizer(config, model):
    """Build optimizer and learning rate scheduler."""
    from torch import optim

    base_lr = config["lr"]
    max_step = config["max_step"]
    warmup_step = config.get("warmup_step", int(max_step * 0.05))

    optimizer = optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=config.get("weight_decay", 0.0005),
    )

    lr_scheduler = optim.lr_scheduler.ChainedScheduler(
        [
            optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.001, total_iters=warmup_step
            ),
            optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[int(max_step * 0.95)],
                gamma=0.2,
            ),
        ]
    )

    return optimizer, lr_scheduler


def build_processors(config):
    """Build deploy processors. Empty without `deploy_specs`."""
    from dataset_factory import build_processors as build

    return build(config)
