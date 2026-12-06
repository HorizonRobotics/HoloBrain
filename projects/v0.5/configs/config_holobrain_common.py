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

from holobrain.dataset.collates import collate_batch_dict

collate_fn = collate_batch_dict

config = dict(
    hist_steps=1,
    pred_steps=64,
    chunk_size=4,
    embed_dims=256,
    with_depth=True,
    with_depth_loss=True,
    with_color_jitter=False,
    min_depth=0.01,
    max_depth=1.2,
    num_depth=128,
    batch_size=16,
    max_step=int(1e5),
    lr_decay_milestones=[0.9],
    gradient_accumulation_steps=1,
    # Recompute action-decoder transformer layers to save memory.
    decoder_with_cp=False,
    step_log_freq=100,
    save_step_freq=5000,
    num_workers=16,
    freeze_gc_after_init=True,
    lr=1e-4,
    training_with_subtask=False,
    with_cot=False,
    chunkwise_t_enabled=False,
    # Keep diffusion as the default; set True to use flow matching.
    use_flow_matching=False,
    dataset_specs="dataset_specs",
    deploy_specs="deploy_specs",
    use_dataset_sample_weights=False,
    # Only "catalog" enables online MD5 filtering; None disables QC.
    qc_source=None,
    # Evaluate the validation datasets during training, one pass per
    # dataset every `step_eval_freq`. Off by default: the pass costs real
    # time and most runs do not need one. `--eval_only` asks for it by
    # itself.
    enable_validation=False,
    vlm_pretrain="./ckpt/Qwen3.5-2B",
    num_vlm_layers=1,
    freeze_vlm=False,
    checkpoint=None,
)


DEFAULT_MODEL_VERSION = "holobrain-0.5-continuous"
MODEL_VERSIONS = {
    "holobrain-0.5-continuous": dict(
        num_vlm_layers=4,
        embed_dims=384,
        decoder_layers=10,
        multi_modal_attn=True,
        vlm_pretrain="./ckpt/Qwen3.5-2B",
        dst_wh=(352, 256),
        patch_size=32,
        image_first=False,
        checkpoint="https://huggingface.co/HorizonRobotics/HoloBrain_v0.5/resolve/main/model.safetensors",
    ),
}


def build_model(config):
    import math

    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from diffusers.schedulers.scheduling_dpmsolver_multistep import (
        DPMSolverMultistepScheduler,
    )
    from torch import nn

    from holobrain.models import (
        AdaRMSNorm,
        CausalUpsampleHead,
        FlowMatchingScheduler,
        HoloBrain_Qwen2_5_VL,
        HoloBrain_Qwen2_5_VLConfig,
        HoloBrain_Qwen3_5_VL,
        HoloBrain_Qwen3_5_VLConfig,
        HoloBrainActionDecoder,
        HoloBrainActionLoss,
        HoloBrainDecoderBaseConfig,
        HoloBrainDecoderTransformerConfig,
        HoloBrainEncoderBaseConfig,
        HoloBrainEncoderTransformerConfig,
        HoloBrainRobotStateEncoder,
        HoloBrainTrainingConfig,
        JointGraphAttention,
        MultiModalAttention,
        RotaryAttention,
        TemporalJointGraphAttention,
        TextTemplate,
        UpsampleHead,
    )
    from holobrain.models.bip3d.spatial_enhancer import (
        BatchDepthProbGTGenerator,
        DepthFusionSpatialEnhancer,
    )
    from holobrain.models.layers.data_preprocessors import (
        BaseDataPreprocessor,
    )
    from holobrain.models.layers.transformer_layers import (
        FFN,
    )
    from holobrain.models.modules.swin_transformer import (
        SwinTransformer,
    )

    if config.get("use_flow_matching", False):
        training_noise_scheduler = dict(
            type=FlowMatchingScheduler,
            num_train_timesteps=1000,
            prediction_type="sample",
        )
        test_noise_scheduler = dict(
            type=FlowMatchingScheduler,
            num_train_timesteps=1000,
            prediction_type="sample",
        )
    else:
        training_noise_scheduler = dict(
            type=DDPMScheduler,
            num_train_timesteps=1000,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="sample",
            clip_sample=False,
        )
        test_noise_scheduler = dict(
            type=DPMSolverMultistepScheduler,
            num_train_timesteps=1000,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="sample",
        )

    vlm_pretrain = config["vlm_pretrain"].lower()
    if "qwen3.5" in vlm_pretrain or "qwen3_5" in vlm_pretrain:
        patch_size = 32
        model_class = HoloBrain_Qwen3_5_VL
        model_config = HoloBrain_Qwen3_5_VLConfig
    else:
        patch_size = 28
        model_class = HoloBrain_Qwen2_5_VL
        model_config = HoloBrain_Qwen2_5_VLConfig

    embed_dims = config["embed_dims"]
    decoder_norm = nn.RMSNorm

    num_chunk = config["pred_steps"] // config["chunk_size"]
    state_dims = 8  # [joint_angle, x, y, z, qw, qx, qy, qz]

    if config.get("use_causal_head"):
        head = dict(
            type=CausalUpsampleHead,
            upsample_scales=[2, 2],
            input_dim=embed_dims,
            dims=[128, 64],
            norm=dict(type=decoder_norm, normalized_shape=embed_dims),
            act=dict(type=nn.SiLU, inplace=True),
            norm_act_idx=[0, 1],
            num_output_layers=2,
            out_dim=state_dims,
        )
    else:
        head = dict(
            type=UpsampleHead,
            upsample_sizes=[num_chunk * 2, config["pred_steps"]],
            input_dim=embed_dims,
            dims=[128, 64],
            norm=dict(type=decoder_norm, normalized_shape=embed_dims),
            act=dict(type=nn.SiLU, inplace=True),
            norm_act_idx=[0, 1],
            num_output_layers=2,
            out_dim=state_dims,
        )

    decoder_layers = config.get("decoder_layers", 6)
    attn_output_proj_init_cfg = dict(
        output_proj_init="normal",
        output_proj_std=0.02 / math.sqrt(2 * decoder_layers),
    )
    decoder_ffn_init_cfg = dict(final_linear_init="zero")
    num_heads = config.get("num_heads", 8)
    multi_modal_attn = config.get("multi_modal_attn", False)
    if not multi_modal_attn:
        decoder_block = [
            "t_norm",
            "temp_joint_attn",
            "gate_msa",
            "norm",
            "img_cross_attn",
            "norm",
            "text_cross_attn",
            "norm",
            "scale_shift",
            "ffn",
            "gate_mlp",
        ]
    else:
        decoder_block = [
            "t_norm",
            "multi_modal_attn",
            "gate_msa",
            "norm",
            "scale_shift",
            "ffn",
            "gate_mlp",
        ]
    decoder_operation_order = decoder_block * decoder_layers

    model = model_class(
        cfg=model_config(
            with_cot=config["with_cot"],
            vlm_pretrain=config["vlm_pretrain"],
            num_vlm_layers=config.get("num_vlm_layers"),
            freeze_vlm=config.get("freeze_vlm", True),
            use_state_dict_with_vlm=not config.get("freeze_vlm", True),
            action_feature_layer_indices=config.get(
                "action_feature_layer_indices"
            ),
            text_loss_weight=config.get("text_loss_weight", 1),
            text_loss_chunk_size=config.get("text_loss_chunk_size"),
            enable_thinking=config.get("enable_thinking", False),
            vlm_max_new_tokens=config.get("vlm_max_new_tokens", 256),
            data_preprocessor=dict(
                type=BaseDataPreprocessor,
                # input image should in BGR convention, it will be converted to RGB here  # noqa: E501
                channel_flip=True,
                unsqueeze_depth_channel=True,
                batch_transforms=[
                    dict(
                        type=BatchDepthProbGTGenerator,
                        min_depth=config["min_depth"],
                        max_depth=config["max_depth"],
                        num_depth=config["num_depth"],
                        origin_stride=2,
                        valid_threshold=0.5,
                        stride=(patch_size,),
                    ),
                    dict(
                        type=TextTemplate,
                        with_subtask=config["training_with_subtask"],
                        image_first=config.get("image_first", True),
                    ),
                ],
            ),
            backbone_3d=(
                dict(
                    type=SwinTransformer,
                    in_channels=1,
                    embed_dims=32,
                    depths=[2, 6, 2],
                    num_heads=[2, 4, 8],
                    window_size=8,
                    patch_size=patch_size // 4,
                    strides=[patch_size // 4, 2, 2],
                    mlp_ratio=4,
                    qkv_bias=True,
                    qk_scale=None,
                    drop_rate=0.0,
                    attn_drop_rate=0.0,
                    out_indices=(2,),
                    with_cp=True,
                    convert_weights=False,
                )
                if config.get("with_depth")
                else None
            ),
            spatial_enhancer=dict(
                type=DepthFusionSpatialEnhancer,
                embed_dims=embed_dims,
                feature_3d_dim=128,
                num_depth_layers=2,
                min_depth=config["min_depth"],
                max_depth=config["max_depth"],
                num_depth=config["num_depth"],
                with_feature_3d=config.get("with_depth"),
                loss_depth_weight=(
                    config.get("loss_depth_weight", 1.0)
                    if config.get("with_depth_loss")
                    else -1
                ),
            ),
            decoder=dict(
                type=HoloBrainActionDecoder,
                head=head,
                align_timestep_range=config.get("align_timestep_range", False),
                transformer_cfg=HoloBrainDecoderTransformerConfig(
                    with_cp=config.get("decoder_with_cp", False),
                    img_cross_attn=dict(
                        type=RotaryAttention,
                        embed_dims=embed_dims,
                        num_heads=num_heads,
                        max_position_embeddings=32,
                        **attn_output_proj_init_cfg,
                    ),
                    temp_joint_attn=dict(
                        type=TemporalJointGraphAttention,
                        embed_dims=embed_dims,
                        num_heads=num_heads,
                        max_position_embeddings=32,
                        joint_relative_range=config.get(
                            "joint_relative_range"
                        ),
                        **attn_output_proj_init_cfg,
                    ),
                    norm_layer=dict(
                        type=decoder_norm,
                        normalized_shape=embed_dims,
                    ),
                    ffn=dict(
                        type=FFN,
                        embed_dims=embed_dims,
                        feedforward_channels=embed_dims * 8,
                        act_cfg=dict(type=nn.SiLU, inplace=True),
                        **decoder_ffn_init_cfg,
                    ),
                    joint_self_attn=dict(
                        type=JointGraphAttention,
                        embed_dims=embed_dims,
                        num_heads=num_heads,
                        joint_relative_range=config.get(
                            "joint_relative_range"
                        ),
                        **attn_output_proj_init_cfg,
                    ),
                    temp_cross_attn=dict(
                        type=RotaryAttention,
                        embed_dims=embed_dims,
                        num_heads=num_heads,
                        max_position_embeddings=32,
                        **attn_output_proj_init_cfg,
                    ),
                    text_cross_attn=dict(
                        type=RotaryAttention,
                        embed_dims=embed_dims,
                        num_heads=num_heads,
                        max_position_embeddings=512,
                        **attn_output_proj_init_cfg,
                    ),
                    timestep_norm_layer=dict(
                        type=AdaRMSNorm,
                        normalized_shape=embed_dims,
                        condition_dims=256,
                        zero=True,
                        ada_init="identity",
                        gate_bias=1.0,
                    ),
                    multi_modal_attn=dict(
                        type=MultiModalAttention,
                        embed_dims=embed_dims,
                        img_cross_attn=dict(
                            type=RotaryAttention,
                            embed_dims=embed_dims,
                            num_heads=num_heads,
                            max_position_embeddings=32,
                            **attn_output_proj_init_cfg,
                        ),
                        text_cross_attn=dict(
                            type=RotaryAttention,
                            embed_dims=embed_dims,
                            num_heads=num_heads,
                            max_position_embeddings=512,
                            **attn_output_proj_init_cfg,
                        ),
                        temp_joint_attn=dict(
                            type=TemporalJointGraphAttention,
                            embed_dims=embed_dims,
                            num_heads=num_heads,
                            max_position_embeddings=32,
                            joint_relative_range=config.get(
                                "joint_relative_range"
                            ),
                            **attn_output_proj_init_cfg,
                        ),
                    ),
                    operation_order=decoder_operation_order,
                ),
                base_cfg=HoloBrainDecoderBaseConfig(
                    chunk_size=config.get("chunk_size", 8),
                    chunkwise_t_enabled=config.get(
                        "chunkwise_t_enabled", False
                    ),
                    use_joint_mask=True,
                    noise_type="local_joint",
                    pred_scaled_joint=False,
                    prediction_type="relative_joint_relative_pose",
                    pred_steps=config["pred_steps"],
                    state_dims=state_dims,
                    embed_dims=embed_dims,
                    use_mask_token=config.get("use_mask_token", False),
                    training_noise_scheduler=training_noise_scheduler,
                    test_noise_scheduler=test_noise_scheduler,
                    num_inference_timesteps=10,
                    feature_level=[0],
                    act_cfg=dict(type=nn.SiLU, inplace=True),
                ),
                training_cfg=HoloBrainTrainingConfig(
                    temporal_attn_drop=0.05,
                    num_parallel_training_sample=4,
                    teacher_forcing_rate=config.get(
                        "teacher_forcing_rate", 0.02
                    ),
                    teacher_forcing_max_steps=config.get(
                        "teacher_forcing_max_steps"
                    ),
                    teancher_force_dist=config.get(
                        "teancher_force_dist", "uniform"
                    ),
                    loss=dict(
                        type=HoloBrainActionLoss,
                        timestep_loss_weight=1000,
                        parallel_loss_weight=0.1,
                        smooth_l1_beta=0.04,
                        loss_mode="smooth_l1",
                    ),
                ),
                robot_encoder=dict(
                    type=HoloBrainRobotStateEncoder,
                    transformer_cfg=HoloBrainEncoderTransformerConfig(
                        joint_self_attn=dict(
                            type=JointGraphAttention,
                            embed_dims=embed_dims,
                            num_heads=num_heads,
                            joint_relative_range=config.get(
                                "joint_relative_range"
                            ),
                            **attn_output_proj_init_cfg,
                        ),
                        norm_layer=dict(
                            type=decoder_norm,
                            normalized_shape=embed_dims,
                        ),
                        ffn=dict(
                            type=FFN,
                            embed_dims=embed_dims,
                            feedforward_channels=2048,
                            act_cfg=dict(type=nn.SiLU, inplace=True),
                            **decoder_ffn_init_cfg,
                        ),
                        temp_self_attn=dict(
                            type=RotaryAttention,
                            embed_dims=embed_dims,
                            num_heads=num_heads,
                            max_position_embeddings=32,
                            **attn_output_proj_init_cfg,
                        ),
                        operation_order=[
                            "norm",
                            "joint_self_attn",
                            None,
                            None,
                            "norm",
                            "ffn",
                        ]
                        * 4
                        + ["norm"],
                    ),
                    base_cfg=HoloBrainEncoderBaseConfig(
                        embed_dims=embed_dims,
                        chunk_size=min(8, config["hist_steps"]),
                        act_cfg=dict(type=nn.SiLU, inplace=True),
                        state_dims=state_dims,
                    ),
                ),
            ),
        )
    )
    return model


def build_optimizer(config, model):
    import math

    import torch
    from torch import optim

    base_lr = config["lr"]
    max_step = config["max_step"]
    warmup_step = config.get("warmup_step", 500)

    vlm_params = []
    bit16_params = []
    other_params = []
    for name, p in model.named_parameters():
        if "vlm." in name:
            if p.requires_grad:
                vlm_params.append(p)
        elif p.dtype == torch.float16 or p.dtype == torch.bfloat16:
            bit16_params.append(p)
        else:
            other_params.append(p)
    optim_params = [
        {"params": bit16_params},
        {"params": other_params},
    ]
    if len(vlm_params) > 0:
        optim_params.append(
            {"params": vlm_params, "lr": base_lr * 0.1},
        )
    optimizer = optim.AdamW(
        optim_params,
        lr=base_lr,
        weight_decay=config.get("weight_decay", 0.0005),
    )

    scheduler = config.get("scheduler", "multistep")
    lr_schedulers = [
        optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.001 if warmup_step else 1.0,
            total_iters=warmup_step,
        ),
    ]
    if scheduler == "cosine":
        if not 0 <= warmup_step < max_step:
            raise ValueError("Cosine LR requires 0 <= warmup_step < max_step.")

        def cosine_factor(step):
            progress = min(step / max_step, 1.0)
            return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))

        lr_schedulers.append(
            optim.lr_scheduler.MultiplicativeLR(
                optimizer,
                lambda step: cosine_factor(step) / cosine_factor(step - 1),
            )
        )
    elif scheduler == "multistep":
        lr_decay_milestones = config.get("lr_decay_milestones")
        if lr_decay_milestones is not None:
            lr_schedulers.append(
                optim.lr_scheduler.MultiStepLR(
                    optimizer,
                    milestones=[
                        int(max_step * x) for x in lr_decay_milestones
                    ],
                    gamma=0.1,
                )
            )
    else:
        raise ValueError(
            f"Unknown scheduler: {scheduler!r}. "
            "Expected 'cosine' or 'multistep'."
        )
    return optimizer, optim.lr_scheduler.ChainedScheduler(lr_schedulers)


def build_training_dataset(config, lazy_init=False):
    from dataset_factory import build_training_dataset as build

    return build(config, lazy_init)


def build_validation_datasets(config, lazy_init=False):
    from dataset_factory import build_validation_datasets as build

    return build(config, lazy_init)


def build_validation_metrics(config):
    from dataset_factory import build_validation_metrics as build

    return build(config)


def build_processors(config):
    from dataset_factory import build_processors as build

    return build(config)
