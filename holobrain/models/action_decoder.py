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

import logging
import math
from typing import Any, List, Literal, Optional, Union

import torch
import torch.nn.functional as F
from pydantic import Field, model_validator
from robo_orchard_core.utils.config import Config
from torch import nn
from torch.utils.checkpoint import checkpoint

from holobrain.models.bip3d.utils import deformable_format
from holobrain.models.layers import (
    RobotStateEmbedding,
    ScalarEmbedder,
    linear_act_ln,
)
from holobrain.models.mixin import TorchModuleCfgType_co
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
    recompute,
)
from holobrain.utils import as_sequence, build
from holobrain.utils.build import DelayInitDictType

logger = logging.getLogger(__name__)


MODULE_TYPE = TorchModuleCfgType_co | DelayInitDictType
VALID_NOISE_TYPES = (
    "global_joint",
    "local_joint",
    "global_joint_global_pose",
    "global_joint_local_pose",
    "local_joint_global_pose",
    "local_joint_local_pose",
)
VALID_PREDICTION_TYPES = (
    "absolute_joint_absolute_pose",
    "absolute_joint_relative_pose",
    "relative_joint_absolute_pose",
    "relative_joint_relative_pose",
)


class HoloBrainDecoderTransformerConfig(Config):
    """Transformer config of HoloBrain decoder.

    Args:
        img_cross_attn (MODULE_TYPE):
            Cross attention module between action and image features.
        norm_layer (MODULE_TYPE): Normalization layer.
        ffn (MODULE_TYPE): Feed-forward network.
        operation_order (Optional[List[str]]): Sequence of operations
            (attn/FFN/norm) in transformer decoder.
        joint_self_attn (Optional[MODULE_TYPE]): Joint dimension self-attention
            module.
        temp_cross_attn (Optional[MODULE_TYPE]): Causal temporal attention
            module across time steps.
        text_cross_attn (Optional[MODULE_TYPE]): Cross attention between action
            and text features.
        temp_joint_attn (Optional[MODULE_TYPE]): Joint-temporal attention
            module (causal in temporal dimension).
        timestep_norm_layer (Optional[MODULE_TYPE]): Normalization layer for
            encoding diffusion timesteps.
        pre_norm (bool): Use pre-normalization or post-normalization.
        with_cp (bool): Checkpoint each transformer layer during
            training. Defaults to False.
    """

    img_cross_attn: MODULE_TYPE
    norm_layer: MODULE_TYPE
    ffn: MODULE_TYPE
    operation_order: List[Union[str, None]]
    joint_self_attn: Optional[MODULE_TYPE] = None
    temp_cross_attn: Optional[MODULE_TYPE] = None
    text_cross_attn: Optional[MODULE_TYPE] = None
    temp_joint_attn: Optional[MODULE_TYPE] = None
    timestep_norm_layer: Optional[MODULE_TYPE] = None
    multi_modal_attn: Optional[MODULE_TYPE] = None
    pre_norm: bool = True
    with_cp: bool = False

    @property
    def op_config_map(self) -> dict:
        return {
            "img_cross_attn": self.img_cross_attn,
            "norm": self.norm_layer,
            "ffn": self.ffn,
            "joint_self_attn": self.joint_self_attn,
            "temp_joint_attn": self.temp_joint_attn,
            "t_norm": self.timestep_norm_layer,
            "text_cross_attn": self.text_cross_attn,
            "temp_cross_attn": self.temp_cross_attn,
            "multi_modal_attn": self.multi_modal_attn,
        }


class HoloBrainDecoderBaseConfig(Config):
    """Base config of HoloBrain decoder.

    Args:
        training_noise_scheduler (Optional[Any]): Noise scheduler for training,
            such as DDPMScheduler or FlowMatchingScheduler (supports "sample"
            prediction only).
        test_noise_scheduler (Optional[Any]): Noise scheduler for inference,
            such as DPMSolverMultistepScheduler or FlowMatchingScheduler
            (supports "sample" prediction only).
        num_inference_timesteps (int): Num of denoising steps during inference.
        feature_level (Union[int, List[int]]): Image feature level(s) to use.
        state_dims (int): Dimension size of robot state. Defaults to 8, refer
            to [a, x, y, z, qw, qx, qy, qz].
        embed_dims (int): Embedding dimension size. Defaults to 256.
        pred_steps (int): Number of future steps to predict. Defaults to 30.
        act_cfg (Optional[MODULE_TYPE]): Activation function configuration.
        num_test_traj (int): Number of trajectories to sample during inference.
        temperature (float): Standard-deviation multiplier for initial
            inference noise. Zero starts at the noise mean. Defaults to 1.
        top_p (float): Central probability mass retained per Gaussian
            component of initial inference noise. Defaults to 1 (untruncated).
        chunk_size (int): Step size for chunking prediction horizon.
        chunkwise_t_enabled (bool): Use per-chunk timesteps instead of one
            timestep per sample. When enabled, teacher-forced prefix chunks
            get ``t = 0`` while the remaining chunks share a per-sample
            timestep. Async inference seeds the prefix into the initial noise
            and re-merges it after each scheduler step only when this is on;
            otherwise ``async_inference_plugin`` merges into the clean
            prediction before the step.
        force_kinematics (bool): Apply forward kinematics before state input.
        use_joint_mask (bool): Mask joint angle information. Defaults to False.
        use_mask_token (bool): Embed masked joint angles with a learned token
            instead of overwriting them with a constant. Defaults to False,
            which keeps the layout of checkpoints trained before this option
            existed.
        noise_type (str): Noise sampling space identifier.
        pred_scaled_joint (bool): Predict joint angles scaled to [-1,1].
        prediction_type (str): Prediction space specification.
    """

    training_noise_scheduler: Optional[MODULE_TYPE] = None
    test_noise_scheduler: Optional[MODULE_TYPE] = None
    num_inference_timesteps: int = 10
    feature_level: int | List[int] = 1
    state_dims: int = 8
    embed_dims: int = 256
    pred_steps: int = 64
    act_cfg: Optional[MODULE_TYPE] = None
    num_test_traj: int = 1
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    chunk_size: int = 8
    chunkwise_t_enabled: bool = False
    force_kinematics: bool = False
    use_joint_mask: bool = False
    use_mask_token: bool = False
    noise_type: Literal[VALID_NOISE_TYPES] = "global_joint"
    pred_scaled_joint: bool = True
    prediction_type: Literal[VALID_PREDICTION_TYPES] = (
        "absolute_joint_absolute_pose"
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_mobile_fields(cls, data: Any) -> Any:
        """Accept inactive legacy fields but reject the old mobile branch.

        Pydantic ignores unknown keys, so a stale ``with_mobile=True`` would
        otherwise train a non-mobile model without any warning.
        """
        if isinstance(data, dict):
            removed = sorted(
                {"with_mobile", "mobile_traj_state_dims"} & set(data)
            )
            if removed:
                # Old exports include these fields even without a mobile
                # branch; the trajectory width is unused when it is disabled.
                if data.get("with_mobile") is False or (
                    "with_mobile" not in data
                    and data.get("mobile_traj_state_dims") == 0
                ):
                    return {
                        key: value
                        for key, value in data.items()
                        if key not in removed
                    }
                raise ValueError(
                    f"{removed} were removed from the decoder config. Mobile "
                    "prediction is now selected per batch by "
                    "inputs['if_mobile'], and poses are state_dims - 1 wide."
                )
        return data


class HoloBrainTrainingConfig(Config):
    """HoloBrain training config.

    Args:
        loss (Optional[MODULE_TYPE]): Loss module.
        temporal_attn_drop (Optional[float]): Ratio of random dropout for
            current robot state during training.
        num_parallel_training_sample (Optional[int]): Number of trajectories
            sampled per training example.
        teacher_forcing_rate (Optional[float]): Probability that a sample
            receives a clean-GT prefix during training.
        teacher_forcing_max_steps (Optional[int]): Upper bound for the
            teacher-forced prefix length in step units. In chunkwise mode it
            is rounded down to a whole number of chunks.
        teancher_force_dist (str): Distribution for the prefix length,
            ``'uniform'``, ``'poisson'``, or ``'exponential'``. Exponential
            samples chunk counts with weights proportional to ``0.5 ** k``.
            Defaults to ``'uniform'``.
        mask_teacher_loss (bool): Drop teacher-forced prefix slots from the
            regression loss, where the model would only be copying its input.
            Defaults to True.
    """

    loss: Optional[MODULE_TYPE] = None
    temporal_attn_drop: Optional[float] = None
    num_parallel_training_sample: Optional[int] = None
    teacher_forcing_rate: Optional[float] = None
    teacher_forcing_max_steps: Optional[int] = None
    teancher_force_dist: Literal["uniform", "poisson", "exponential"] = (
        "uniform"
    )
    mask_teacher_loss: bool = True


class HoloBrainActionDecoder(nn.Module):
    """Spatial Enhanced Manipulation (HoloBrain) Action Decoder.

    Decoder implementation from the paper https://arxiv.org/abs/2505.16196

    Args:
        transformer_cfg (HoloBrainDecoderTransformerConfig): Config of
            transformer layers.
        head (MODULE_TYPE): Output head for action prediction.
        base_cfg (HoloBrainDecoderBaseConfig): base config of holobrain.
        training_cfg (HoloBrainTrainingConfig): training config of holobrain
            decoder.
        robot_encoder (Optional[MODULE_TYPE]): Encoder for processing robot
            state inputs.
        async_inference_plugin (Optional[MODULE_TYPE]): Plugin for aggregating
            predicted/remaining actions for async inference.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        transformer_cfg: HoloBrainDecoderTransformerConfig,
        head: MODULE_TYPE,
        base_cfg: HoloBrainDecoderBaseConfig,
        training_cfg: Optional[HoloBrainTrainingConfig] = None,
        robot_encoder: Optional[MODULE_TYPE] = None,
        async_inference_plugin: Optional[MODULE_TYPE] = None,
        align_timestep_range: bool = False,
        **kwargs,
    ):
        super().__init__()
        if kwargs.pop("mobile_head", None) is not None:
            raise ValueError(
                "mobile_head was removed. The mobile pose is predicted by the "
                "shared head through a virtual joint."
            )
        if len(kwargs) != 0:
            logger.warning(f"Get unexpected arguments: {kwargs}")
        transformer_cfg = HoloBrainDecoderTransformerConfig.model_validate(
            transformer_cfg
        )
        base_cfg = HoloBrainDecoderBaseConfig.model_validate(base_cfg)

        # base config
        self.training_noise_scheduler = build(
            base_cfg.training_noise_scheduler
        )
        self.test_noise_scheduler = build(base_cfg.test_noise_scheduler)
        # Multistep schedulers retain separate physical and mobile histories.
        self.mobile_test_noise_scheduler = build(base_cfg.test_noise_scheduler)
        assert self.training_noise_scheduler.config.prediction_type == "sample"
        assert self.test_noise_scheduler.config.prediction_type == "sample"
        self.num_train_timesteps = (
            self.training_noise_scheduler.config.num_train_timesteps
        )
        self.num_inference_timesteps = base_cfg.num_inference_timesteps
        self.feature_level = as_sequence(base_cfg.feature_level)
        self.pred_steps = base_cfg.pred_steps
        self.chunk_size = base_cfg.chunk_size
        self.num_test_traj = base_cfg.num_test_traj
        self.temperature = base_cfg.temperature
        self.top_p = base_cfg.top_p
        self.force_kinematics = base_cfg.force_kinematics
        self.chunkwise_t_enabled = base_cfg.chunkwise_t_enabled
        self.state_dims = base_cfg.state_dims
        self.embed_dims = base_cfg.embed_dims
        self.use_joint_mask = base_cfg.use_joint_mask
        self.noise_type = base_cfg.noise_type
        self.pred_scaled_joint = base_cfg.pred_scaled_joint
        self.prediction_type = base_cfg.prediction_type

        # training config
        self.training_cfg = None
        if training_cfg is not None:
            training_cfg = HoloBrainTrainingConfig.model_validate(training_cfg)
            self.training_cfg = training_cfg
            self.loss = build(training_cfg.loss)
            if (
                training_cfg.teacher_forcing_rate is not None
                and training_cfg.teacher_forcing_max_steps is None
            ):
                logger.warning(
                    "Use default teacher_forcing_max_steps: "
                    f"{max(1, self.pred_steps // 4)}"
                )
                training_cfg.teacher_forcing_max_steps = max(
                    1, self.pred_steps // 4
                )

        # build modules
        self.robot_encoder = build(robot_encoder)
        self.operation_order = transformer_cfg.operation_order
        self.pre_norm = transformer_cfg.pre_norm
        self.with_cp = transformer_cfg.with_cp
        self.layers = nn.ModuleList(
            [
                build(transformer_cfg.op_config_map.get(op, None))
                for op in self.operation_order
            ]
        )
        self.state_embed = None
        if base_cfg.use_mask_token:
            self.state_embed = RobotStateEmbedding(
                self.embed_dims, self.state_dims, self.chunk_size
            )
            self.input_layers = nn.Sequential(
                *linear_act_ln(
                    self.embed_dims, 2, 2, act_cfg=base_cfg.act_cfg
                ),
            )
        else:
            self.input_layers = nn.Sequential(
                nn.Linear(self.chunk_size * self.state_dims, self.embed_dims),
                *linear_act_ln(
                    self.embed_dims, 2, 2, act_cfg=base_cfg.act_cfg
                ),
            )
        self.head = build(head)
        if not align_timestep_range:
            self.t_embed = ScalarEmbedder(
                transformer_cfg.timestep_norm_layer["condition_dims"]
            )
        else:
            self.t_embed = ScalarEmbedder(
                transformer_cfg.timestep_norm_layer["condition_dims"],
                max_period=self.num_train_timesteps,
                input_range=self.num_train_timesteps,
            )

        self.async_inference_plugin = build(async_inference_plugin)

    def format_img_feature_maps(
        self, feature_maps: Union[list[torch.Tensor], torch.Tensor]
    ):
        """Formats multi-scale image feature maps.

        Args:
            feature_maps (list[torch.Tensor] | torch.Tensor): Multi-scale
                feature as list of [bs, c, h, w] tensors, or single tensor.

        Returns:
            torch.Tensor: Flattened features [bs, n, c] if input was list,
                otherwise original tensor.
        """
        if isinstance(feature_maps, (list, tuple)):
            feature_maps = [feature_maps[i] for i in self.feature_level]
            img_feature = deformable_format(feature_maps)[0].flatten(1, 2)
        else:
            img_feature = feature_maps
        return img_feature

    @staticmethod
    def _sample_gaussian(
        shape: List[int],
        reference: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Sample a scaled Gaussian, optionally conditioned on its center."""
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("sample_temperature must be finite and >= 0.")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("sample_top_p must be finite and in (0, 1].")
        if temperature == 0:
            return torch.zeros(shape).to(reference)
        if top_p == 1:
            # Preserve the original draws and RNG sequence at the defaults.
            noise = torch.randn(shape)
        else:
            # For Z ~ N(0, 1), erf(Z / sqrt(2)) is uniform on (-1, 1).
            # Restricting that uniform to (-p, p) retains central mass p.
            noise = torch.empty(shape).uniform_(-top_p, top_p)
            limit = 1 - torch.finfo(noise.dtype).eps
            noise.clamp_(-limit, limit).erfinv_().mul_(math.sqrt(2))
        if temperature != 1:
            noise.mul_(temperature)
        return noise.to(reference)

    def sample_noise(
        self,
        noise_shape: List[int],
        hist_robot_state: torch.Tensor,
        noise_type: Literal[VALID_NOISE_TYPES],
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        """Samples noise based on noise_shape and noise_type.

        Args:
            noise_shape (tuple[int, ...]): Shape of the output noise tensor
                (e.g., [bs, num_steps, num_joint, state_dims]).
            hist_robot_state (torch.Tensor): Historical robot state tensor,
                used when get "local" noise_type.
            noise_type (VALID_NOISE_TYPE): Type of noise to sample.
            temperature (float): Gaussian scale, applied before local offsets.
            top_p (float): Central Gaussian mass; 1 disables truncation.
                Defaults keep training noise unchanged.

        Returns:
            torch.Tensor: Sampled noise tensor of shape noise_shape.
        """
        if not noise_type.endswith("pose"):
            noise_shape = [*noise_shape[:-1], 1]
        noise = self._sample_gaussian(
            noise_shape, hist_robot_state, temperature, top_p
        )
        if noise_type.startswith("local_joint"):
            noise[..., :1] = noise[..., :1] + hist_robot_state[:, -1:, :, :1]
        if noise_type.endswith("local_pose"):
            noise[..., 1:] = noise[..., 1:] + hist_robot_state[:, -1:, :, 1:]
        return noise

    def get_prediction(
        self,
        model_pred: torch.Tensor,
        hist_robot_state: torch.Tensor,
        joint_scale_shift: torch.Tensor,
        joint_mask: torch.Tensor,
    ):
        """Adjusts model_pred to absolute result based on prediction_type.

        Args:
            model_pred (torch.Tensor): Model output, shape [bs, num_steps,
                num_joint, c] (channel 0 = joint position).
            hist_robot_state (torch.Tensor): Historical robot state, shape
                [bs, num_hist_steps, num_joint, c].
            joint_scale_shift (torch.Tensor): Scale/shift params for
                joint position normalization, shape [bs, num_joint].
            joint_mask (torch.Tensor): Boolean mask for joints, shape
                [bs, num_joint].

        Returns:
            torch.Tensor: Absolute prediction tensor (normalized joint
                position), shape same as model_pred.
        """

        origin_model_pred = model_pred.clone()
        if not self.pred_scaled_joint:
            model_pred = apply_scale_shift(
                model_pred, joint_scale_shift, scale_only=True
            )

        if self.prediction_type == "absolute_joint_absolute_pose":
            pred = model_pred
        elif self.prediction_type == "absolute_joint_relative_pose":
            pred = torch.cat(
                [
                    model_pred[..., :1],
                    model_pred[..., 1:] + hist_robot_state[:, -1:, :, 1:],
                ],
                dim=-1,
            )
        elif self.prediction_type == "relative_joint_absolute_pose":
            pred = torch.cat(
                [
                    model_pred[..., :1] + hist_robot_state[:, -1:, :, :1],
                    model_pred[..., 1:],
                ],
                dim=-1,
            )
        elif self.prediction_type == "relative_joint_relative_pose":
            pred = model_pred + hist_robot_state[:, -1:]

        if joint_mask is not None and self.prediction_type.startswith(
            "relative"
        ):
            pred_joint_state = torch.where(
                joint_mask[:, None, :, None],
                pred[..., :1],
                origin_model_pred[..., :1],
            )
            pred = torch.cat([pred_joint_state, pred[..., 1:]], dim=-1)
        return pred

    def _repeat(self, n: int, *inputs):
        """Repeats each input tensor along the batch dimension.

        Args:
            n (int): Number of repetitions along batch dimension.
            *inputs (torch.Tensor): Tensors to repeat, each of shape [bs, ...].

        Returns:
            tuple[torch.Tensor, ...]: Repeated tensors, each of shape
                [bs * n, ...].
        """

        output = []
        for x in inputs:
            if x is None:
                output.append(None)
            else:
                output.append(x.repeat_interleave(n, dim=0))
        if len(output) == 0:
            return output[0]
        return output

    def forward(self, feature_maps, inputs, text_dict=None, **kwargs):
        """Forward pass of HoloBrain decoder for trajectory prediction.

        Encodes historical robot state from inputs via self.robot_encoder, then
        processes through diffusion-based denoising network.
        Branches based on training mode:

        ``inputs["if_mobile"]`` enables a virtual prediction joint for a
        homogeneous batch. Its pose uses the physical joints' pose layout
        (normally xyz + wxyz): future ego poses relative to the current ego
        frame, with the current base-to-ego offset held fixed. Training
        requires ``mobile_traj`` of shape [bs, steps, state_dims - 1].
        RTC ``remaining_actions`` contains full states [bs, steps, joints,
        state_dims] or legacy scalars [bs, steps, joints] after unwrapping.
        Noise types ending in "pose" require full states because they do not
        recompute pose channels from joint actions.
        Only channel 0 is normalized; full-state tails also pin pose channels.
        Mobile RTC inference also requires ``remaining_mobile_traj``, wrapped
        like ``remaining_actions``, with shape [bs, remaining_steps,
        state_dims - 1] after unwrapping. Its steps must align with the
        remaining actions and its poses must be in the current ego frame.

        - Training: Applies single noise step, executes forward_layers once to
          predict  num_parallel_training_sample trajectories per sample.
        - Inference: Iteratively refines predictions over
          num_inference_timesteps steps, outputting num_test_traj
          trajectories per sample.
        """
        inputs = inputs.copy()
        with_mobile = mobile_enabled(inputs)
        text_dict = text_dict.copy() if text_dict is not None else {}
        img_feature = self.format_img_feature_maps(feature_maps)

        if "hist_robot_state" not in inputs:
            hist_robot_state = self.joint_state_to_robot_state(
                inputs["hist_joint_state"], inputs
            )
        else:
            hist_robot_state = inputs["hist_robot_state"]

        joint_scale_shift = inputs.get("joint_scale_shift")
        hist_robot_state = apply_scale_shift(
            hist_robot_state, joint_scale_shift
        )
        bs, hist_steps, num_joint, state_dims = hist_robot_state.shape

        if "joint_relative_pos" in inputs:
            joint_relative_pos = inputs["joint_relative_pos"]
        else:
            joint_relative_pos = torch.stack(
                [k.joint_relative_pos for k in inputs["kinematics"]]
            )
        joint_relative_pos = joint_relative_pos.to(hist_robot_state)

        if not self.use_joint_mask:
            joint_mask = None
        else:
            joint_mask = inputs.get("joint_mask")
            if joint_mask is None:
                logger.warning(f"Miss `joint_mask`, uuid:{inputs.get('uuid')}")

        if self.robot_encoder is not None:
            robot_feature = self.robot_encoder(
                hist_robot_state, joint_relative_pos, joint_mask
            )
        else:
            robot_feature = None

        if "noise_type" in inputs:
            noise_type = inputs["noise_type"][0]
            assert noise_type in VALID_NOISE_TYPES, noise_type
        else:
            noise_type = self.noise_type

        if self.training:
            pred_robot_state = apply_scale_shift(
                inputs["pred_robot_state"], joint_scale_shift
            )
            pred_steps = pred_robot_state.shape[1]
            if with_mobile:
                validate_mobile_pose(
                    inputs.get("mobile_traj"),
                    bs,
                    pred_steps,
                    pose_dims=self.state_dims - 1,
                )
            sample_timesteps = getattr(
                self.training_noise_scheduler, "sample_timesteps", None
            )
            if sample_timesteps is not None:
                timesteps = sample_timesteps(bs, device=img_feature.device)
            else:
                timesteps = torch.randint(
                    0,
                    self.num_train_timesteps,
                    (bs,),
                    device=img_feature.device,
                ).long()

            if (
                self.training_cfg.num_parallel_training_sample is not None
                and self.training_cfg.num_parallel_training_sample > 1
            ):
                bs = self.training_cfg.num_parallel_training_sample * bs
                (
                    pred_robot_state,
                    hist_robot_state,
                    img_feature,
                    robot_feature,
                    joint_relative_pos,
                    timesteps,
                    joint_scale_shift,
                    joint_mask,
                    inputs["mobile_traj"],
                    inputs["embodiment_mat"],
                    text_dict["embedded"],
                    text_dict["text_token_mask"],
                ) = self._repeat(
                    self.training_cfg.num_parallel_training_sample,
                    pred_robot_state,
                    hist_robot_state,
                    img_feature,
                    robot_feature,
                    joint_relative_pos,
                    timesteps,
                    joint_scale_shift,
                    joint_mask,
                    inputs.get("mobile_traj"),
                    inputs["embodiment_mat"],
                    text_dict.get("embedded"),
                    text_dict.get("text_token_mask"),
                )
                inputs["joint_scale_shift"] = joint_scale_shift

            noise = self.sample_noise(
                [bs, pred_steps, num_joint, state_dims],
                hist_robot_state,
                noise_type,
            )

            if not noise_type.endswith("pose"):
                noisy_action = self.training_noise_scheduler.add_noise(
                    pred_robot_state[..., :1], noise, timesteps
                )
                noisy_action = recompute(noisy_action, inputs)
            else:
                noisy_action = self.training_noise_scheduler.add_noise(
                    pred_robot_state, noise, timesteps
                )

            teacher_forcing_mask = None
            chunkwise_t = None
            if (
                self.training_cfg.teacher_forcing_rate is not None
                and self.training_cfg.teacher_forcing_rate > 0
            ):
                num_chunk = pred_steps // self.chunk_size
                max_prefix = min(
                    num_chunk,
                    max(
                        0,
                        int(self.training_cfg.teacher_forcing_max_steps or 0)
                        // self.chunk_size,
                    ),
                )
                if self.training_cfg.teancher_force_dist == "uniform":
                    prefix_chunks = torch.randint(
                        low=0,
                        high=max_prefix + 1,
                        size=(bs,),
                        device=timesteps.device,
                    )
                elif self.training_cfg.teancher_force_dist == "poisson":
                    prefix_chunks = (
                        torch.poisson(
                            torch.full(
                                (bs,),
                                max_prefix / 2.0,
                                device=timesteps.device,
                                dtype=torch.float32,
                            )
                        )
                        .clamp(0, max_prefix)
                        .long()
                    )
                elif self.training_cfg.teancher_force_dist == "exponential":
                    prefix_weights = 0.5 ** torch.arange(
                        max_prefix + 1,
                        device=timesteps.device,
                        dtype=torch.float32,
                    )
                    prefix_chunks = torch.multinomial(
                        prefix_weights, num_samples=bs, replacement=True
                    )
                else:
                    raise ValueError(
                        "Unknown teancher_force_dist: "
                        f"{self.training_cfg.teancher_force_dist}"
                    )

                sample_gate = (
                    torch.rand(bs, device=timesteps.device)
                    < self.training_cfg.teacher_forcing_rate
                )
                prefix_chunks = torch.where(
                    sample_gate,
                    prefix_chunks,
                    torch.zeros_like(prefix_chunks),
                )

                chunk_idx = torch.arange(num_chunk, device=timesteps.device)[
                    None
                ]  # [1, num_chunk]
                is_prefix_chunk = chunk_idx < prefix_chunks[:, None]  # [bs, C]
                teacher_forcing_mask = is_prefix_chunk.repeat_interleave(
                    self.chunk_size, dim=1
                )  # [bs, pred_steps] bool
                noisy_action = torch.where(
                    teacher_forcing_mask[..., None, None],
                    pred_robot_state,
                    noisy_action,
                )

                if self.chunkwise_t_enabled:
                    chunkwise_t = torch.where(
                        is_prefix_chunk,
                        torch.zeros_like(
                            is_prefix_chunk, dtype=timesteps.dtype
                        ),
                        timesteps[:, None].expand(-1, num_chunk),
                    )  # [bs, num_chunk] long

            if with_mobile:
                target_mobile_traj = inputs["mobile_traj"]
                noisy_mobile_traj = self.training_noise_scheduler.add_noise(
                    target_mobile_traj,
                    torch.randn_like(target_mobile_traj),
                    timesteps,
                )
                if teacher_forcing_mask is not None:
                    noisy_mobile_traj = torch.where(
                        teacher_forcing_mask[..., None],
                        target_mobile_traj,
                        noisy_mobile_traj,
                    )
            else:
                noisy_mobile_traj = None

            pred, pred_mobile_traj = self.forward_layers(
                noisy_action,
                img_feature,
                text_dict,
                robot_feature,
                chunkwise_t if chunkwise_t is not None else timesteps,
                joint_relative_pos,
                noisy_mobile_traj,
                joint_mask,
            )
            pred = self.get_prediction(
                pred, hist_robot_state, joint_scale_shift, joint_mask
            )
            return {
                "pred": pred,
                "target": pred_robot_state,
                "pred_mobile_traj": pred_mobile_traj,
                "target_mobile_traj": (
                    inputs["mobile_traj"] if with_mobile else None
                ),
                "timesteps": timesteps,
                "num_parallel": self.training_cfg.num_parallel_training_sample,
                # Prefix slots, dropped from the loss when
                # ``mask_teacher_loss`` is on.
                "teacher_forcing_mask": (
                    teacher_forcing_mask
                    if teacher_forcing_mask is not None
                    and self.training_cfg.mask_teacher_loss
                    else None
                ),
            }
        else:  # inference
            remaining_mobile_traj = None
            if (
                self.async_inference_plugin is not None
                and "remaining_actions" in inputs
                and "delay_horizon" in inputs
            ):
                remaining_actions = inputs["remaining_actions"][0].to(
                    img_feature
                )
                if remaining_actions.ndim == 3:
                    remaining_actions = remaining_actions.unsqueeze(-1)
                valid_state_dims = (
                    (state_dims,)
                    if noise_type.endswith("pose")
                    else (1, state_dims)
                )
                if (
                    remaining_actions.ndim != 4
                    or remaining_actions.shape[0] != bs
                    or remaining_actions.shape[2] != num_joint
                    or remaining_actions.shape[3] not in valid_state_dims
                ):
                    raise ValueError(
                        "remaining_actions must have shape [B, T, J] or "
                        "[B, T, J, C] after unwrapping, with C in "
                        f"{valid_state_dims} for noise_type={noise_type!r}; "
                        f"got {tuple(remaining_actions.shape)}"
                    )
                remaining_actions = apply_scale_shift(
                    remaining_actions,
                    joint_scale_shift,
                )
                delay_horizon = inputs["delay_horizon"][0]
                if with_mobile:
                    if inputs.get("remaining_mobile_traj") is None:
                        raise ValueError(
                            "Mobile RTC inference requires "
                            "remaining_mobile_traj"
                        )
                    remaining_mobile_traj = inputs["remaining_mobile_traj"][
                        0
                    ].to(img_feature)
                    expected_shape = (
                        bs,
                        remaining_actions.shape[1],
                        self.state_dims - 1,
                    )
                    if remaining_mobile_traj.shape != expected_shape:
                        raise ValueError(
                            "remaining_mobile_traj must align with "
                            "remaining_actions and have shape "
                            f"{expected_shape}"
                        )
            else:
                remaining_actions = None
                delay_horizon = None

            if self.num_test_traj > 1:
                bs = self.num_test_traj * bs
                (
                    img_feature,
                    robot_feature,
                    joint_relative_pos,
                    hist_robot_state,
                    joint_scale_shift,
                    joint_mask,
                    remaining_actions,
                    remaining_mobile_traj,
                    inputs["embodiment_mat"],
                    text_dict["embedded"],
                    text_dict["text_token_mask"],
                ) = self._repeat(
                    self.num_test_traj,
                    img_feature,
                    robot_feature,
                    joint_relative_pos,
                    hist_robot_state,
                    joint_scale_shift,
                    joint_mask,
                    remaining_actions,
                    remaining_mobile_traj,
                    inputs["embodiment_mat"],
                    text_dict.get("embedded"),
                    text_dict.get("text_token_mask"),
                )
                inputs["joint_scale_shift"] = joint_scale_shift

            temperature = inputs.get("sample_temperature", self.temperature)
            top_p = inputs.get("sample_top_p", self.top_p)
            noisy_action = self.sample_noise(
                [bs, self.pred_steps, num_joint, state_dims],
                hist_robot_state,
                noise_type,
                temperature=temperature,
                top_p=top_p,
            )
            if with_mobile:
                noisy_mobile_traj = self._sample_gaussian(
                    [bs, self.pred_steps, self.state_dims - 1],
                    img_feature,
                    temperature,
                    top_p,
                )
            else:
                noisy_mobile_traj = None
            self.test_noise_scheduler.set_timesteps(
                self.num_inference_timesteps,
                device=img_feature.device,
            )
            if with_mobile:
                self.mobile_test_noise_scheduler.set_timesteps(
                    self.num_inference_timesteps,
                    device=img_feature.device,
                )

            # Async inference: there are unexecuted actions to merge in. A
            # chunkwise-trained model seeds them into the initial noise, reads
            # them as clean ``t = 0`` context and re-merges after each
            # scheduler step; otherwise they are merged into the clean
            # prediction and the scheduler renoises them along with it.
            use_async_infer = remaining_actions is not None
            use_chunkwise_t_infer = (
                self.chunkwise_t_enabled and use_async_infer
            )
            if use_chunkwise_t_infer:
                # Joint-only noise has one channel until recompute adds FK.
                # Seed that channel, retaining the full tail for later merges.
                noisy_action = self.async_inference_plugin(
                    noisy_action,
                    remaining_actions[..., : noisy_action.shape[-1]],
                    delay_horizon,
                    self.chunk_size,
                )
                if with_mobile:
                    noisy_mobile_traj = self.async_inference_plugin(
                        noisy_mobile_traj.unsqueeze(2),
                        remaining_mobile_traj.unsqueeze(2),
                        delay_horizon,
                        self.chunk_size,
                    ).squeeze(2)

            self._set_attn_cache(True, clear=True)
            for t in self.test_noise_scheduler.timesteps:
                if not noise_type.endswith("pose"):
                    noisy_action = recompute(noisy_action, inputs)
                t_dev = t.to(device=noisy_action.device)
                if use_chunkwise_t_infer:
                    t_arg = self.async_inference_plugin.chunkwise_timesteps(
                        t_dev, bs, remaining_actions, delay_horizon
                    )
                else:
                    t_arg = t_dev.tile(bs)

                pred, pred_mobile_traj = self.forward_layers(
                    noisy_action,
                    img_feature,
                    text_dict,
                    robot_feature,
                    t_arg,
                    joint_relative_pos,
                    noisy_mobile_traj,
                    joint_mask,
                )
                pred = self.get_prediction(
                    pred, hist_robot_state, joint_scale_shift, joint_mask
                )
                if use_async_infer and not use_chunkwise_t_infer:
                    pred = self.async_inference_plugin(
                        pred,
                        remaining_actions,
                        delay_horizon,
                        self.chunk_size,
                    )
                    if with_mobile:
                        pred_mobile_traj = self.async_inference_plugin(
                            pred_mobile_traj.unsqueeze(2),
                            remaining_mobile_traj.unsqueeze(2),
                            delay_horizon,
                            self.chunk_size,
                        ).squeeze(2)
                if not noise_type.endswith("pose"):
                    noisy_action = self.test_noise_scheduler.step(
                        pred[..., :1], t, noisy_action[..., :1]
                    ).prev_sample
                    noisy_action = torch.cat(
                        [noisy_action, pred[..., 1:]], dim=-1
                    )
                else:
                    noisy_action = self.test_noise_scheduler.step(
                        pred, t, noisy_action
                    ).prev_sample
                if use_chunkwise_t_infer:
                    noisy_action = self.async_inference_plugin(
                        noisy_action,
                        remaining_actions,
                        delay_horizon,
                        self.chunk_size,
                    )
                if with_mobile:
                    noisy_mobile_traj = self.mobile_test_noise_scheduler.step(
                        pred_mobile_traj, t, noisy_mobile_traj
                    ).prev_sample
                    if use_chunkwise_t_infer:
                        noisy_mobile_traj = self.async_inference_plugin(
                            noisy_mobile_traj.unsqueeze(2),
                            remaining_mobile_traj.unsqueeze(2),
                            delay_horizon,
                            self.chunk_size,
                        ).squeeze(2)

            self._set_attn_cache(False, clear=True)
            pred_actions = noisy_action
            pred_mobile_trajs = noisy_mobile_traj
            if self.num_test_traj > 1:
                if joint_scale_shift is not None:
                    inputs["joint_scale_shift"] = joint_scale_shift.unflatten(
                        0, (-1, self.num_test_traj)
                    )[:, 0]
                pred_actions = pred_actions.unflatten(
                    0, (-1, self.num_test_traj)
                )
                if with_mobile:
                    pred_mobile_trajs = pred_mobile_trajs.unflatten(
                        0, (-1, self.num_test_traj)
                    )
            else:  # only one trajectory for one sample
                pred_actions = pred_actions.unsqueeze(1)
                if with_mobile:
                    pred_mobile_trajs = pred_mobile_trajs.unsqueeze(1)

            return {
                "pred_actions": pred_actions,
                "pred_mobile_trajs": pred_mobile_trajs,
            }

    def enable_torch_compile(self, **compile_kwargs):
        """Compile with :func:`torch.compile` for faster inference.

        The default mode is ``"default"`` (inductor with operator fusion).
        ``"reduce-overhead"`` (CUDA graphs) is **not** compatible with the
        KV / joint-distance caches inside attention layers, because CUDA
        graphs manage tensor memory across replays and cached tensors get
        overwritten.

        Example::

            decoder = HoloBrainActionDecoder(...)
            decoder.eval()
            decoder.enable_torch_compile()  # default mode
            decoder.enable_torch_compile(mode="max-autotune-no-cudagraphs")
            # faster run

        Args:
            **compile_kwargs: Forwarded to :func:`torch.compile`.
                Defaults to ``mode="default"`` if *mode* is not specified.
        """
        compile_kwargs.setdefault("mode", "default")
        if compile_kwargs["mode"] not in (
            "default",
            "max-autotune-no-cudagraphs",
        ):
            raise NotImplementedError
        self.forward_layers = torch.compile(  # type: ignore[method-assign]
            self.forward_layers, **compile_kwargs
        )
        self.robot_encoder.forward = torch.compile(
            self.robot_encoder.forward, **compile_kwargs
        )

    def _set_attn_cache(self, enable: bool, clear: bool = False):
        """Toggle KV/joint-distance caching on attention layers.

        Args:
            enable: Passed to each layer's ``do_cache`` method.
            clear: If True, also call ``clear_cache`` to release stored
                tensors.
        """
        cacheable_ops = (
            "img_cross_attn",
            "text_cross_attn",
            "temp_joint_attn",
            "multi_modal_attn",
        )
        for op, layer in zip(self.operation_order, self.layers, strict=True):
            if op in cacheable_ops and layer is not None:
                layer.do_cache(enable)
                if clear:
                    layer.clear_cache()

    def _forward_layer(
        self, layer: nn.Module, *args, **kwargs
    ) -> Union[torch.Tensor, tuple]:
        """Run a transformer layer with RNG-preserving recomputation."""
        if not (self.with_cp and self.training and torch.is_grad_enabled()):
            return layer(*args, **kwargs)

        def forward(inputs, keyword_inputs):
            return layer(*inputs, **keyword_inputs)

        # checkpoint infers CUDA devices from positional inputs only.
        # Carry keyword tensors as a positional tree to preserve dropout RNG.
        return checkpoint(forward, args, kwargs, use_reentrant=False)

    def forward_layers(
        self,
        noisy_action: torch.Tensor,
        img_feature,
        text_dict=None,
        robot_feature=None,
        timesteps=None,
        joint_relative_pos=None,
        noisy_mobile_traj=None,
        joint_mask=None,
    ):
        """Forward holobrain transformer decoder and head.

        Args:
            noisy_action (torch.Tensor): Noisy action [bs, steps, joints, c].
            img_feature (torch.Tensor): Flattened img feature [bs, n, c].
            text_dict (dict, optional): Dict with text embeddings [bs, m, c]
                and token_mask [bs, m].
            robot_feature (torch.Tensor, optional): Robot state features
                [bs, num_hist_chunk, c]. Defaults to None.
            timesteps (torch.Tensor, optional): Timestep indicators for
                diffusion, [bs] in legacy mode or [bs, num_chunk] when
                ``chunkwise_t_enabled`` is active.
            joint_relative_pos (torch.Tensor, optional): Relative joint
                positions [bs, joints, joints]. Defaults to None.
            noisy_mobile_traj (torch.Tensor, optional): Noisy mobile trajectory
                [bs, steps, state_dims - 1]. Defaults to None.
            joint_mask (torch.Tensor, optional): Boolean joint mask
                [bs, joints]. Defaults to None.

        Returns:
            pred (torch.Tensor): Predicted robot state
                [bs, steps, joints, state_dims].
            pred_mobile_traj (torch.Tensor): Predicted mobile trajectory
                [bs, steps, state_dims - 1]. None without a mobile input.
        """
        bs, pred_steps, num_joint, state_dims = noisy_action.shape
        num_chunk = pred_steps // self.chunk_size
        with_mobile = noisy_mobile_traj is not None
        if with_mobile:
            noisy_action = append_mobile_pose(noisy_action, noisy_mobile_traj)
            if joint_mask is None:
                joint_mask = torch.zeros(
                    bs, num_joint, dtype=torch.bool, device=noisy_action.device
                )
            joint_mask = F.pad(joint_mask, (0, 1), value=True)
            joint_relative_pos, _ = mobile_joint_graph(joint_relative_pos)
            num_joint += 1

        noisy_action = noisy_action.permute(0, 2, 1, 3)
        if self.state_embed is not None:
            x = self.input_layers(self.state_embed(noisy_action, joint_mask))
        else:
            if joint_mask is not None:
                noisy_action = apply_joint_mask(noisy_action, joint_mask)
            noisy_action = noisy_action.reshape(bs, num_joint, num_chunk, -1)
            x = self.input_layers(noisy_action)

        x = x.reshape(bs, num_joint * num_chunk, -1)

        t_embed = self.t_embed(timesteps)  # [bs, num_chunk, c] or [bs, c]
        # Tile the per-chunk conditioning across x's token layout
        # [bs, num_joint * num_chunk, cond] -- joint-major, chunk-minor.
        if t_embed.dim() == 3:
            t_embed = t_embed.repeat(1, num_joint, 1)

        if robot_feature is not None:
            num_hist_chunk = robot_feature.shape[2]
            if robot_feature.shape[1] == num_joint - 1:
                robot_feature = pad_mobile_features(robot_feature)
            robot_feature = robot_feature.flatten(0, 1)
            # bs*num_joint, num_hist_chunk, c
        else:
            num_hist_chunk = 0

        temp_attn_mask = ~torch.tril(
            torch.ones(
                num_chunk,
                num_hist_chunk + num_chunk,
                dtype=torch.bool,
                device=x.device,
            ),
            num_hist_chunk,
        )
        if (
            self.training
            and self.training_cfg is not None
            and self.training_cfg.temporal_attn_drop is not None
        ):
            attn_drop = torch.rand(bs) < self.training_cfg.temporal_attn_drop
            attn_drop = attn_drop[:, None, None].to(x.device)
            temp_attn_mask = temp_attn_mask[None].repeat(bs, 1, 1)
            temp_attn_mask[..., :num_hist_chunk] = attn_drop

        if (
            "temp_cross_attn" in self.operation_order
            or "multi_modal_attn" in self.operation_order
        ):
            temp_query_pos = (
                torch.arange(num_chunk)[None].tile(bs * num_joint, 1).to(x)
                + num_hist_chunk
            )
            temp_key_pos = (
                torch.arange(num_hist_chunk + num_chunk)
                .tile(bs * num_joint, 1)
                .to(x)
            )

        if (
            "text_cross_attn" in self.operation_order
            or "multi_modal_attn" in self.operation_order
        ):
            text_feature = text_dict.get("embedded")
            assert text_feature is not None
            num_text_token = text_feature.shape[1]
            tca_query_pos = torch.arange(num_chunk).to(x)[None, None]
            tca_query_pos = tca_query_pos.tile(bs, num_joint, 1).flatten(1, 2)
            tca_query_pos += num_text_token
            tca_key_pos = torch.arange(num_text_token).to(x)[None].tile(bs, 1)
            text_key_padding_mask = text_dict.get("text_token_mask")
            if text_key_padding_mask is not None:
                text_key_padding_mask = ~text_key_padding_mask

        if (
            "img_cross_attn" in self.operation_order
            or "multi_modal_attn" in self.operation_order
        ):
            ica_query_pos = torch.arange(num_chunk).to(x)[None, None]
            ica_query_pos = ica_query_pos.tile(bs, num_joint, 1).flatten(1, 2)
            ica_query_pos += 1
            ica_key_pos = None

        if (
            "temp_joint_attn" in self.operation_order
            or "multi_modal_attn" in self.operation_order
        ):
            temp_query_pos_wojoint = (
                torch.arange(num_chunk)[None].tile(bs, 1).to(x)
                + num_hist_chunk
            )
            temp_key_pos_wojoint = (
                torch.arange(num_hist_chunk + num_chunk).tile(bs, 1).to(x)
            )
            joint_relative_pos_wochunk = joint_relative_pos

        # Chunks are folded into the batch in (sample, chunk) order.
        joint_relative_pos = joint_relative_pos.repeat_interleave(
            num_chunk, dim=0
        )

        if self.pre_norm:
            identity = x
        else:
            identity = None

        for i, (op, layer) in enumerate(
            zip(self.operation_order, self.layers, strict=False)
        ):
            if op == "joint_self_attn":
                x = (
                    x.reshape(bs, num_joint, num_chunk, -1)
                    .permute(0, 2, 1, 3)
                    .flatten(0, 1)
                )
                if identity is not None:
                    _identity = (
                        identity.reshape(bs, num_joint, num_chunk, -1)
                        .permute(0, 2, 1, 3)
                        .flatten(0, 1)
                    )
                else:
                    _identity = None
                x = self._forward_layer(
                    layer,
                    query=x,
                    key=x,
                    value=x,
                    query_pos=joint_relative_pos,
                    identity=_identity,
                )
                x = (
                    x.reshape(bs, num_chunk, num_joint, -1)
                    .permute(0, 2, 1, 3)
                    .flatten(1, 2)
                )
            elif op == "temp_cross_attn":
                x = x.reshape(bs * num_joint, num_chunk, -1)
                if robot_feature is not None:
                    kv = torch.cat([robot_feature, x], dim=1)
                else:
                    kv = x
                if identity is not None:
                    _identity = identity.reshape(bs * num_joint, num_chunk, -1)
                else:
                    _identity = None
                x = self._forward_layer(
                    layer,
                    query=x,
                    key=kv,
                    value=kv,
                    query_pos=temp_query_pos,
                    key_pos=temp_key_pos,
                    attn_mask=temp_attn_mask,
                    identity=_identity,
                )
                x = x.reshape(bs, num_joint * num_chunk, -1)
            elif op == "temp_joint_attn":
                x = x.reshape(bs, num_joint, num_chunk, -1)
                kv = torch.cat(
                    [robot_feature.unflatten(0, (bs, num_joint)), x], dim=2
                )
                if identity is not None:
                    _identity = identity.reshape(bs, num_joint, num_chunk, -1)
                else:
                    _identity = None
                kwargs = dict(
                    query=x,
                    key=kv,
                    joint_distance=joint_relative_pos_wochunk,
                    temporal_pos_q=temp_query_pos_wojoint,
                    temporal_pos_k=temp_key_pos_wojoint,
                    temporal_attn_mask=temp_attn_mask,
                    identity=_identity,
                )
                x = self._forward_layer(layer, **kwargs)
                x = x.reshape(bs, num_joint * num_chunk, -1)

            elif op == "multi_modal_attn":
                x = x.reshape(bs, num_joint, num_chunk, -1)
                state_feature = torch.cat(
                    [robot_feature.unflatten(0, (bs, num_joint)), x], dim=2
                )
                if identity is not None:
                    _identity = identity.reshape(bs, num_joint, num_chunk, -1)
                else:
                    _identity = None
                kwargs = dict(
                    query=x,
                    state_feature=state_feature,
                    joint_distance=joint_relative_pos_wochunk,
                    temporal_pos_q=temp_query_pos_wojoint,
                    temporal_pos_k=temp_key_pos_wojoint,
                    temporal_attn_mask=temp_attn_mask,
                    text_feature=text_feature,
                    text_key_padding_mask=text_key_padding_mask,
                    tca_query_pos=tca_query_pos,
                    tca_key_pos=tca_key_pos,
                    img_feature=img_feature,
                    ica_query_pos=ica_query_pos,
                    ica_key_pos=ica_key_pos,
                    identity=_identity,
                )
                x = self._forward_layer(layer, **kwargs)
                x = x.reshape(bs, num_joint * num_chunk, -1)
            elif op == "text_cross_attn":
                x = self._forward_layer(
                    layer,
                    query=x,
                    key=text_feature,
                    value=text_feature,
                    key_padding_mask=text_key_padding_mask,
                    query_pos=tca_query_pos,
                    key_pos=tca_key_pos,
                    identity=identity,
                )
            elif op == "img_cross_attn":
                x = self._forward_layer(
                    layer,
                    query=x,
                    key=img_feature,
                    value=img_feature,
                    query_pos=ica_query_pos,
                    key_pos=ica_key_pos,
                    identity=identity,
                )
            elif op == "ffn":
                x = self._forward_layer(layer, x, identity=identity)
            elif op == "norm":
                if self.pre_norm:
                    identity = x
                x = self._forward_layer(layer, x)
            elif op == "t_norm":
                if self.pre_norm:
                    identity = x
                x, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                    self._forward_layer(layer, x, t_embed)
                )
            elif op == "gate_msa":
                x = gate_msa * x
            elif op == "gate_mlp":
                x = gate_mlp * x
            elif op == "scale_shift":
                x = x * (1 + scale_mlp) + shift_mlp
            elif self.layers[i] is None:
                continue

        x = x.reshape(bs, num_joint, num_chunk, -1)
        pred, pred_mobile_traj = self.predict_states(x, with_mobile)
        return pred, pred_mobile_traj

    def predict_states(
        self, features: torch.Tensor, with_mobile: bool
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply the shared head and discard the virtual joint's angle."""
        pred = self.head(features).permute(0, 2, 1, 3)
        return split_mobile_pose(pred, with_mobile)

    def post_process(self, model_outs, inputs, **kwargs):
        """Post-processes model inference outputs.

        Converts raw model outputs (dict) from inference mode into a list of
        dictionaries, each corresponding to a sample in the batch. Denormalize
        the joint position.

        Args:
            model_outs (dict): Model inference outputs (dict), containing
                raw predicted action and mobile trajectory.
            inputs (dict): Input data contains joint_scale_shift.

        Returns:
            list[dict]: Per-sample prediction results, length = batch size.
                Each dict contains:
                - pred_actions (torch.Tensor): Predicted robot action, shape
                [num_traj, num_steps, num_joint, state_dim].
                - pred_mobile_trajs (torch.Tensor): Predicted mobile
                local poses, shape [num_traj, num_steps, state_dims - 1].
        """

        bs = model_outs["pred_actions"].shape[0]
        results = []
        for i in range(bs):
            pred_actions = model_outs["pred_actions"][i]
            if "joint_scale_shift" in inputs:
                pred_actions = apply_scale_shift(
                    pred_actions,
                    inputs["joint_scale_shift"][i][None],
                    inverse=True,
                )
            results.append(dict(pred_actions=pred_actions))

            if model_outs.get("pred_mobile_trajs") is not None:
                results[-1]["pred_mobile_trajs"] = model_outs[
                    "pred_mobile_trajs"
                ][i]
        return results
