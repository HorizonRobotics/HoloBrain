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

"""Configuration for HoloBrain discrete-decoder training.

Stage 2: a VLM-conditioned transformer predicts the action tokens a
frozen stage-1 tokenizer defines, and the tokenizer decodes them back to
a trajectory. The tokenizer's config module defines the architecture
this tree accepts; a checkpoint's own saved config is loaded beside it
and every difference is logged.
"""

from holobrain.dataset.collates import collate_batch_dict

collate_fn = collate_batch_dict

config = dict(
    # Base settings
    hist_steps=1,
    pred_steps=64,
    chunk_size=4,
    image_first=False,
    with_reference_imgs=True,
    embed_dims=384,
    state_dims=8,
    with_depth=True,
    with_depth_loss=True,
    with_color_jitter=False,
    min_depth=0.01,
    max_depth=1.2,
    num_depth=128,
    # Discrete decoder
    # The robot encoder sees the history in the tokenizer's input
    # space; False is the diffusion decoder's space.
    state_norm_as_tokenizer=True,
    # Per-stage fraction of ground-truth codes replaced before the
    # teacher-forced pass; a replaced code moves to its adjacent FSQ
    # lattice point.
    token_corrupt_ratio=[0.2, 0.5, 0.7],
    # Fraction of samples whose whole history gets joint-angle noise;
    # 0 disables.
    joint_noise_corrupt_prob=0.0,
    # Inference token sampling: temperature 0 decodes greedily; a
    # positive temperature samples, optionally narrowed by top_k/top_p.
    temperature=0.0,
    # The decode schedule.
    #   "ar"       its own autoregressive level, nested below the
    #              axes ranked above it. Steps multiply.
    #   "delay"    rides the single shared wavefront. Spans add; at
    #              least two axes must take it.
    #   "parallel" does not order decoding at all.
    # The axes are listed strongest-causality-first
    decode_axis_order=["Q", "Tc", "vJ"],
    decode_axis_mode=dict(Tc="delay", vJ="delay", Q="delay"),
    # Each forbids reading past the query's own coordinate on one axis,
    # independently of the schedule. Temporal causality from here is what
    # lets Tc be parallel in the schedule and still ordered in time.
    causal_along_latent_chunk=True,
    causal_along_virtual_joint=False,
    causal_along_quantizer_stage=True,
    # Which ordinal each virtual joint takes on the vJ axis, and
    # whether to count it from the far end of its chain.
    virtual_joint_delay_order_by="chain_pos_then_chain",
    virtual_joint_delay_reverse=True,
    # Only stages below this count feed the code stream; None means
    # all of them. Heads and losses still use every stage.
    num_input_quantizer_stages=None,
    # Auxiliary future-chunk multi-token prediction.
    mtp_num_future_chunks=2,
    mtp_head_mode="shared_output",
    mtp_loss_weight=0.3,
    num_layers=10,
    # One fused MultiModalAttention per layer instead of three slots.
    multi_modal_attn=True,
    num_heads=8,
    # Token geometry. Must equal the tokenizer's own config;
    # build_model asserts that rather than trusting it.
    num_quantizers=3,
    # Must equal the tokenizer's prod(fsq.levels).
    codebook_size=1000,
    # Optional extra ground-truth-token decode during validation.
    eval_reconstruction=True,
    # Additional per-stage accuracy within each token joint/chunk.
    token_metric_breakdowns=False,
    # One virtual joint per this many links on the kinematic graph.
    # The count itself comes from each batch's hop matrix.
    virtual_joint_ratio=6,
    # The frozen stage-1 tokenizer. The architecture is always the
    # named config module's. The checkpoint's own saved config sits
    # beside the weights file and every difference in it is logged.
    tokenizer_checkpoint=None,
    tokenizer_config_name="config_action_tokenizer.py",
    # The tokenizer module's model version. None keeps its default.
    tokenizer_model_version="holobrain-0.5-tokenizer",
    # None loads separately only without `checkpoint` or `resume_from`:
    # both restore the tokenizer's weights with the policy.
    # Explicit True/False is followed verbatim.
    load_tokenizer_separately=None,
    # True: the predictor's robot_encoder reuses the tokenizer's
    # architecture and copies its weights. False: the predictor
    # declares the diffusion path's own encoder.
    init_robot_encoder_from_tokenizer=True,
    freeze_robot_encoder=False,
    # Training
    batch_size=16,
    lr=2e-4,
    max_step=int(10e4),
    lr_decay_milestones=[0.9],
    gradient_accumulation_steps=1,
    step_log_freq=200,
    save_step_freq=5000,
    num_workers=8,
    checkpoint=None,
    # Loss
    label_smoothing=0.1,
    # Coarse quantizer stage first; one beyond the list reuses the last.
    stage_weights=[1.0, 0.8, 0.6],
    # Text supervision
    text_loss_weight=1.0,
    find_unused_parameters=True,
    # VLM
    vlm_pretrain="./ckpt/Qwen3.5-2B",
    dst_wh=(352, 256),
    patch_size=32,
    # The checkpoint uses the first five action features but retains all
    # 24 VLM layers (its saved configuration has num_vlm_layers=None).
    num_vlm_layers=None,
    action_feature_layer_indices=(0, 1, 2, 3, 4),
    joint_relative_range=60,
    vlm_lr=1e-5,
    freeze_vlm=False,
    training_with_subtask=False,
    with_cot=False,
    # Data sources
    dataset_specs="dataset_specs",
    deploy_specs="deploy_specs",
    use_dataset_sample_weights=False,
    freeze_gc_after_init=True,
)

DEFAULT_MODEL_VERSION = "holobrain-0.5-discrete"

MODEL_VERSIONS = {
    "holobrain-0.5-discrete": dict(
        tokenizer_model_version="holobrain-0.5-tokenizer",
        tokenizer_checkpoint="https://huggingface.co/HorizonRobotics/HoloBrain-v0.5-Discrete/resolve/main/tokenizer/model.safetensors",
        checkpoint="https://huggingface.co/HorizonRobotics/HoloBrain-v0.5-Discrete/resolve/main/model.safetensors",
    ),
}

# Applied on top of the model version when `--pretrain` is passed. It
# always wins over the model version, which is what clears the version's
# finetuned `checkpoint` and its lr decay.
PRETRAIN = dict(
    warmup_step=1000,
    with_reference_imgs=True,
    max_step=int(40e4),
    save_step_freq=int(1e4),
    num_workers=4,
    batch_size=8,
    lr=3e-4,
    checkpoint=None,
    use_dataset_sample_weights=True,
    lr_decay_milestones=None,
    gradient_accumulation_steps=2,
    num_vlm_layers=None,
    with_color_jitter=True,
    save_limit=100,
    enable_validation=True,
    step_eval_freq=int(4e4),
    token_corrupt_ratio=[0.2, 0.5, 0.7],
    joint_noise_corrupt_prob=0.0,
)


def _load_tokenizer(config, load_weights: bool):
    """Build the tokenizer's typed config and resolve its local weights.

    The tokenizer defines the token grid the predictor learns over: its
    chunking, stage count and codebook size are cross-checked against
    this config, so a disagreement fails the build naming the two
    values.

    The architecture comes from the ``tokenizer_config_name`` module at
    ``tokenizer_model_version``; when ``tokenizer_checkpoint`` names a
    weights file, the checkpoint's own saved config sits beside it and
    every differing field is logged.

    Returns:
        The tokenizer's ``HoloBrainActionTokenizerConfig``, and the
        local path to the checkpoint's weights file -- None when
        ``load_weights`` is unset or no checkpoint is named.
    """
    cfg = _tokenizer_cfg_from_module(
        config["tokenizer_config_name"],
        config.get("tokenizer_model_version"),
    )

    checkpoint = config.get("tokenizer_checkpoint")
    weights = None
    if checkpoint:
        assert checkpoint.endswith((".safetensors", ".pt", ".pth")), (
            f"tokenizer_checkpoint must name the weights file, "
            f"got {checkpoint!r}."
        )
        _warn_against_checkpoint_config(cfg, checkpoint)
        if load_weights:
            import os

            local_dir = _fetch_checkpoint_files(
                checkpoint,
                files=(
                    os.path.basename(checkpoint),
                    "model.config.json",
                ),
            )
            weights = os.path.join(local_dir, os.path.basename(checkpoint))

    _check_token_grid(config, cfg)
    return cfg, weights


def _tokenizer_cfg_from_module(config_name: str, model_version=None):
    """Build the typed tokenizer config from its config module.

    The module is resolved next to this file. ``model_version`` selects
    an entry of the module's own MODEL_VERSIONS; None keeps the
    module's default.
    """
    import importlib.util
    import os
    import sys

    from holobrain.utils.holobrain_utils import resolve_config

    assert config_name.endswith(".py"), "Config file must be a .py file"
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), config_name
    )
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Tokenizer config file not found next to this config: "
            f"{config_path}."
        )

    config_dir, module_name = os.path.split(config_path)
    sys.path.insert(0, config_dir)
    spec = importlib.util.spec_from_file_location(
        module_name[:-3], config_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.build_model_cfg(
        resolve_config(module, model_version=model_version)
    )


def _warn_against_checkpoint_config(cfg, weights_path):
    """Log every field where ``cfg`` differs from the checkpoint's own.

    A training checkpoint written by ``SaveCheckpoint`` carries
    ``model.config.json`` beside the weights file; the JSON is the
    config the checkpoint's weights were trained under. It is loaded
    and compared field by field, and every difference.
    """
    import json
    import logging
    import os

    from robo_orchard_core.utils.config import load_config_class

    from holobrain.legacy import prepare_legacy_bundle
    from holobrain.models.action_tokenizer import (
        HoloBrainActionTokenizerConfig,
    )

    local_dir = _fetch_checkpoint_files(
        weights_path, files=("model.config.json",)
    )
    local_dir = prepare_legacy_bundle(
        local_dir, config_names=("model.config.json",)
    )
    config_path = os.path.join(local_dir, "model.config.json")
    with open(config_path) as f:
        reference = load_config_class(f.read())
    if not isinstance(reference, HoloBrainActionTokenizerConfig):
        raise TypeError(
            f"{config_path} holds a {type(reference).__name__}; the token "
            "predictor needs a tokenizer checkpoint's config."
        )

    logger = logging.getLogger(__name__)

    def _walk(built, saved, path):
        if isinstance(built, dict) and isinstance(saved, dict):
            for key in sorted(set(built) | set(saved)):
                if key not in built or key not in saved:
                    logger.warning(
                        "tokenizer config differs at %s.%s: module %r "
                        "vs checkpoint %r",
                        path,
                        key,
                        built.get(key, "<absent>"),
                        saved.get(key, "<absent>"),
                    )
                else:
                    _walk(built[key], saved[key], f"{path}.{key}")
            return
        if built != saved:
            logger.warning(
                "tokenizer config differs at %s: module %r vs checkpoint %r",
                path,
                built,
                saved,
            )

    _walk(
        json.loads(cfg.model_dump_json()),
        json.loads(reference.model_dump_json()),
        "tokenizer",
    )


def _fetch_checkpoint_files(weights_path, files=()):
    """Return the local directory holding the checkpoint's files.

    A local path's own directory is used in place. An ``http`` URL is
    fetched into the working directory under a cache name derived
    from the URL; every named ``file`` beside the weights URL is
    fetched, and nothing else.

    The cache name ends in a digest of the full URL because its last
    segment alone -- ``checkpoint_1``, ``model`` -- collides across
    jobs.
    """
    import hashlib
    import os

    if not weights_path.startswith("http"):
        return os.path.dirname(os.path.abspath(weights_path))

    from holobrain.utils.holobrain_utils import download_file

    base = weights_path.rstrip("/")
    digest = hashlib.md5(base.encode()).hexdigest()[:12]
    cache = "_tokenizer_ckpt_" + digest
    directory = base.rsplit("/", 1)[0]
    for name in files:
        download_file(f"{directory}/{name}", os.path.join(cache, name))
    return cache


def _check_token_grid(config, built):
    """Assert the tokenizer's grid matches the predictor's declared one."""
    import math

    assert built.base_cfg.chunk_size == config["chunk_size"], (
        "chunk_size differs between the tokenizer and this config: "
        f"{built.base_cfg.chunk_size} != {config['chunk_size']}."
    )
    assert built.base_cfg.input_steps == config["pred_steps"], (
        "pred_steps differs between the tokenizer and this config: "
        f"{built.base_cfg.input_steps} != {config['pred_steps']}; the "
        "two would disagree on the latent chunk count."
    )
    levels = built.base_cfg.fsq["levels"]
    assert math.prod(levels) == config["codebook_size"], (
        f"codebook_size {config['codebook_size']} is not the product of "
        f"the tokenizer's fsq levels {levels} ({math.prod(levels)})."
    )
    assert built.base_cfg.fsq["num_quantizers"] == config["num_quantizers"], (
        "num_quantizers differs between the tokenizer and this config: "
        f"{built.base_cfg.fsq['num_quantizers']} != "
        f"{config['num_quantizers']}."
    )
    # The history encoder is shared between the two models, so its width
    # must be theirs.
    transformer = built.transformer_cfg
    assert transformer.temp_joint_attn["embed_dims"] == config["embed_dims"], (
        "embed_dims differs between the tokenizer and this config: "
        f"{transformer.temp_joint_attn['embed_dims']} != "
        f"{config['embed_dims']}; the shared history encoder cannot be "
        "both widths."
    )
    # Virtual joints must exist on both sides; the count itself is
    # per-batch data, so presence is the invariant.
    assert (
        built.base_cfg.use_virtual_joint
        and config.get("virtual_joint_ratio", 0) > 0
    ), (
        "the discrete decoder needs virtual joints on both sides; got "
        f"tokenizer use_virtual_joint="
        f"{built.base_cfg.use_virtual_joint} and predictor "
        f"virtual_joint_ratio={config.get('virtual_joint_ratio', 0)}."
    )


def build_model(config):
    """Build the HoloBrain discrete decoder."""
    import math

    from torch import nn

    from holobrain.models import (
        JointGraphAttention,
        MultiModalAttention,
        RotaryAttention,
        TemporalJointGraphAttention,
        TextTemplate,
    )
    from holobrain.models.bip3d.spatial_enhancer import (
        BatchDepthProbGTGenerator,
        DepthFusionSpatialEnhancer,
    )
    from holobrain.models.discrete_decoder import (
        DiscreteTokenLoss,
        DiscreteTokenWithActionLoss,
        HoloBrain_Discrete_Qwen2_5_VL,
        HoloBrain_Discrete_Qwen2_5_VLConfig,
        HoloBrain_Discrete_Qwen3_5_VL,
        HoloBrain_Discrete_Qwen3_5_VLConfig,
        HoloBrainDiscreteDecoder,
        HoloBrainDiscreteDecoderBaseConfig,
        HoloBrainDiscreteDecoderTrainingConfig,
        HoloBrainDiscreteDecoderTransformerConfig,
    )
    from holobrain.models.layers.data_preprocessors import (
        BaseDataPreprocessor,
    )
    from holobrain.models.layers.transformer_layers import FFN
    from holobrain.models.loss import HoloBrainActionLoss
    from holobrain.models.modules.swin_transformer import (
        SwinTransformer,
    )
    from holobrain.models.robot_state_encoder import (
        HoloBrainEncoderBaseConfig,
        HoloBrainEncoderTransformerConfig,
        HoloBrainRobotStateEncoder,
    )

    vlm_pretrain = config["vlm_pretrain"].lower()
    if "qwen3.5" in vlm_pretrain or "qwen3_5" in vlm_pretrain:
        patch_size = 32
        structure_class = HoloBrain_Discrete_Qwen3_5_VL
        structure_config = HoloBrain_Discrete_Qwen3_5_VLConfig
    else:
        patch_size = 28
        structure_class = HoloBrain_Discrete_Qwen2_5_VL
        structure_config = HoloBrain_Discrete_Qwen2_5_VLConfig

    embed_dims = config["embed_dims"]
    decoder_norm = nn.RMSNorm
    num_latent_chunks = config["pred_steps"] // config["chunk_size"]

    num_layers = config.get("num_layers", 7)
    num_heads = config.get("num_heads", 8)
    multi_modal_attn = config.get("multi_modal_attn", False)
    attn_output_proj_init_cfg = dict(
        output_proj_init="normal",
        output_proj_std=0.02 / math.sqrt(2 * num_layers),
    )
    decoder_ffn_init_cfg = dict(final_linear_init="zero")

    if multi_modal_attn:
        # The 8-slot shape matches a diffusion HoloBrain layer, so the
        # per-layer weights of the two can be shared. Slots 1/3/5/7 hold
        # the diffusion side's timestep conditioning and stay empty here.
        single_layer_ops = [
            "norm",
            None,
            "multi_modal_attn",
            None,
            "norm",
            None,
            "ffn",
            None,
        ]
    else:
        single_layer_ops = [
            "norm",
            "temp_joint_attn",
            "norm",
            "img_cross_attn",
            "norm",
            "text_cross_attn",
            "norm",
            "ffn",
        ]
    # One trailing norm for the classification heads.
    decoder_operation_order = (single_layer_ops * num_layers) + ["norm"]

    load_tokenizer_separately = config.get("load_tokenizer_separately")
    if load_tokenizer_separately is None:
        # Both policy loading paths restore the tokenizer's weights.
        load_tokenizer_separately = (
            config.get("checkpoint") is None
            and config.get("resume_from") is None
        )
    finetune_decoder = config.get("finetune_tokenizer_decoder", False)
    finetune_encoder = config.get("finetune_tokenizer_encoder", False)
    tokenizer_cfg, tokenizer_checkpoint = _load_tokenizer(
        config, load_weights=load_tokenizer_separately
    )
    if config.get("init_robot_encoder_from_tokenizer", False):
        assert tokenizer_cfg.base_cfg.robot_encoder is not None, (
            "init_robot_encoder_from_tokenizer needs the tokenizer's own "
            "history encoder, but the tokenizer config builds none. Clear "
            "the flag so the predictor declares its own encoder."
        )

    token_loss = dict(
        type=DiscreteTokenLoss,
        label_smoothing=config.get("label_smoothing", 0.1),
        stage_weights=config.get("stage_weights", [1.0, 0.8, 0.6]),
        ignore_index=config.get("ignore_index", -100),
        mtp_loss_weight=config.get("mtp_loss_weight", 0.3),
    )
    action_loss = dict(
        type=HoloBrainActionLoss,
        loss_mode=config.get("loss_mode", "l2"),
        smooth_l1_beta=config.get("smooth_l1_beta", 1.0),
        with_consistent_loss=config.get("with_consistent_loss", False),
    )

    if not (finetune_decoder or finetune_encoder):
        loss = token_loss
    else:
        loss = dict(
            type=DiscreteTokenWithActionLoss,
            token_loss=token_loss,
            action_loss=action_loss,
            action_loss_weight=config.get("action_loss_weight", 1.0),
        )

    return structure_class(
        cfg=structure_config(
            with_cot=config.get("with_cot", False),
            vlm_pretrain=config["vlm_pretrain"],
            num_vlm_layers=config.get("num_vlm_layers"),
            freeze_vlm=config.get("freeze_vlm", True),
            use_state_dict_with_vlm=not config.get("freeze_vlm", True),
            action_feature_layer_indices=config.get(
                "action_feature_layer_indices"
            ),
            text_loss_weight=config.get("text_loss_weight", 1.0),
            enable_thinking=config.get("enable_thinking", False),
            data_preprocessor=dict(
                type=BaseDataPreprocessor,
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
                        with_subtask=config.get(
                            "training_with_subtask", False
                        ),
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
                type=HoloBrainDiscreteDecoder,
                transformer_cfg=HoloBrainDiscreteDecoderTransformerConfig(
                    img_cross_attn=dict(
                        type=RotaryAttention,
                        embed_dims=embed_dims,
                        num_heads=num_heads,
                        max_position_embeddings=64,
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
                        max_position_embeddings=64,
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
                    multi_modal_attn=(
                        dict(
                            type=MultiModalAttention,
                            embed_dims=embed_dims,
                            num_heads=num_heads,
                            img_cross_attn=dict(
                                type=RotaryAttention,
                                embed_dims=embed_dims,
                                num_heads=num_heads,
                                max_position_embeddings=64,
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
                                max_position_embeddings=64,
                                joint_relative_range=config.get(
                                    "joint_relative_range"
                                ),
                                **attn_output_proj_init_cfg,
                            ),
                        )
                        if multi_modal_attn
                        else None
                    ),
                    operation_order=decoder_operation_order,
                    num_layers=num_layers,
                ),
                base_cfg=HoloBrainDiscreteDecoderBaseConfig(
                    state_dims=config.get("state_dims", 8),
                    hist_steps=config["hist_steps"],
                    embed_dims=embed_dims,
                    num_latent_chunks=num_latent_chunks,
                    mtp_num_future_chunks=config.get(
                        "mtp_num_future_chunks", 0
                    ),
                    mtp_head_mode=config.get("mtp_head_mode", "independent"),
                    num_quantizers=config["num_quantizers"],
                    codebook_size=config["codebook_size"],
                    state_norm_as_tokenizer=config.get(
                        "state_norm_as_tokenizer", True
                    ),
                    temperature=config.get("temperature", 0.0),
                    top_k=config.get("top_k", 0),
                    top_p=config.get("top_p", 1.0),
                    eval_reconstruction=config.get(
                        "eval_reconstruction", False
                    ),
                    feature_level=[0],
                    act_cfg=dict(type=nn.SiLU, inplace=True),
                    num_input_quantizer_stages=config.get(
                        "num_input_quantizer_stages", None
                    ),
                    decode_axis_order=config["decode_axis_order"],
                    decode_axis_mode=config["decode_axis_mode"],
                    causal_along_latent_chunk=config.get(
                        "causal_along_latent_chunk", False
                    ),
                    causal_along_virtual_joint=config.get(
                        "causal_along_virtual_joint", False
                    ),
                    causal_along_quantizer_stage=config.get(
                        "causal_along_quantizer_stage", False
                    ),
                    virtual_joint_delay_order_by=config.get(
                        "virtual_joint_delay_order_by", "virtual_joint_index"
                    ),
                    virtual_joint_delay_reverse=config.get(
                        "virtual_joint_delay_reverse", False
                    ),
                    tokenizer_checkpoint=tokenizer_checkpoint,
                    load_tokenizer_separately=load_tokenizer_separately,
                    init_robot_encoder_from_tokenizer=config.get(
                        "init_robot_encoder_from_tokenizer", False
                    ),
                ),
                training_cfg=HoloBrainDiscreteDecoderTrainingConfig(
                    temporal_attn_drop=config.get("temporal_attn_drop", 0.05),
                    freeze_robot_encoder=config.get(
                        "freeze_robot_encoder", False
                    ),
                    finetune_tokenizer_decoder=finetune_decoder,
                    finetune_tokenizer_encoder=finetune_encoder,
                    token_corrupt_ratio=config.get("token_corrupt_ratio", 0.0),
                    loss=loss,
                    joint_noise_corrupt_prob=config.get(
                        "joint_noise_corrupt_prob", 0.0
                    ),
                    joint_noise_chunk_min=config.get(
                        "joint_noise_chunk_min", 2
                    ),
                    joint_noise_chunk_max=config.get(
                        "joint_noise_chunk_max", 4
                    ),
                ),
                robot_encoder=(
                    tokenizer_cfg.base_cfg.robot_encoder
                    if config.get("init_robot_encoder_from_tokenizer", False)
                    else dict(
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
                            state_dims=config["state_dims"],
                        ),
                    )
                ),
                tokenizer=tokenizer_cfg,
            ),
        )
    )


def build_optimizer(config, model):
    """Build the optimizer and its learning-rate schedule.

    The VLM uses an explicit ``vlm_lr`` or defaults to 0.1x base
    rate. Tokenizer paths under finetuning use ``tokenizer_finetune_lr`` or
    the same 0.1x fallback.
    """
    import torch
    from torch import optim

    base_lr = config["lr"]
    max_step = config["max_step"]
    warmup_step = config.get("warmup_step", 500)

    # The tokenizer names its own encode/decode module lists.
    def _prefix(name: str) -> str:
        return f"decoder.tokenizer.{name}"

    tokenizer_prefixes: list[str] = []
    if config.get("finetune_tokenizer_decoder", False):
        tokenizer_prefixes += [
            _prefix(name)
            for name in model.decoder.tokenizer.decode_path_module_names
        ]
    if config.get("finetune_tokenizer_encoder", False):
        tokenizer_prefixes += [
            _prefix(name)
            for name in model.decoder.tokenizer.encode_path_module_names
        ]

    vlm_params, bit16_params, other_params, tokenizer_params = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "vlm." in name:
            vlm_params.append(param)
        elif any(prefix in name for prefix in tokenizer_prefixes):
            tokenizer_params.append(param)
        elif param.dtype in (torch.float16, torch.bfloat16):
            bit16_params.append(param)
        else:
            other_params.append(param)

    optim_params = [{"params": bit16_params}, {"params": other_params}]
    if len(vlm_params) > 0:
        optim_params.append(
            {"params": vlm_params, "lr": config.get("vlm_lr", base_lr * 0.1)}
        )
    if len(tokenizer_params) > 0:
        tokenizer_lr = config.get("tokenizer_finetune_lr", base_lr * 0.1)
        optim_params.append({"params": tokenizer_params, "lr": tokenizer_lr})

    optimizer = optim.AdamW(
        optim_params,
        lr=base_lr,
        weight_decay=config.get("weight_decay", 0.0005),
    )

    lr_decay_milestones = config.get("lr_decay_milestones", None)
    lr_scheduler = optim.lr_scheduler.ChainedScheduler(
        [
            optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.001, total_iters=warmup_step
            ),
        ]
        + (
            []
            if lr_decay_milestones is None
            else [
                optim.lr_scheduler.MultiStepLR(
                    optimizer,
                    milestones=[
                        int(max_step * x) for x in lr_decay_milestones
                    ],
                    gamma=0.1,
                ),
            ]
        )
    )
    return optimizer, lr_scheduler


def build_training_dataset(config, lazy_init=False):
    """Build the training dataset.

    Action tokens are produced by the tokenizer during the forward pass,
    so the dataset supplies trajectories rather than precomputed tokens.
    """
    from dataset_factory import build_training_dataset as build

    return build(config, lazy_init)


def build_validation_datasets(config, lazy_init=False):
    """Build one dataset per validation spec, or None when none is set."""
    from dataset_factory import build_validation_datasets as build

    return build(config, lazy_init)


def build_validation_metrics(config):
    from dataset_factory import build_validation_metrics as build

    from holobrain.metrics.action import ActionMetric
    from holobrain.metrics.base import MetricDict
    from holobrain.metrics.discrete import DiscreteTokenMetric

    def action_metric(**kwargs):
        metrics = {
            "": ActionMetric(**kwargs),
            "token": DiscreteTokenMetric(
                chunk_size=config["chunk_size"],
                num_quantizers=config["num_quantizers"],
                codebook_size=config["codebook_size"],
                ignore_index=config.get("ignore_index", -100),
                breakdowns=config.get("token_metric_breakdowns", False),
            ),
        }
        if config.get("eval_reconstruction", False):
            metrics["reconstruction"] = ActionMetric(
                **{**kwargs, "prediction_key": "recon_actions"}
            )
        return MetricDict(metrics)

    return build(config, action_metric_override=action_metric)


def build_processors(config):
    """Build the deploy processors named by `deploy_specs`."""
    from dataset_factory import build_processors as build

    return build(config)
