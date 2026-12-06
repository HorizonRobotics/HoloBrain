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

"""Shared machinery for discrete-token action decoders.

Owns the tokenizer lifecycle, input encoding, token corruption, sampling,
and the loss and inference output contracts. A subclass supplies only the
transformer forward graph, through :meth:`_forward_training` and
:meth:`_forward_inference`.
"""

import logging
from typing import Optional

import torch
from safetensors.torch import load_model
from torch import nn

from holobrain.models.action_tokenizer import (
    chunk_collapse_pred_mask,
)
from holobrain.models.bip3d.utils import deformable_format
from holobrain.models.discrete_decoder.decoder_configs import (  # noqa: E501
    DISCRETE_DECODER_OPS,
    MODULE_TYPE,
    HoloBrainDiscreteDecoderBaseConfig,
    HoloBrainDiscreteDecoderTrainingConfig,
    HoloBrainDiscreteDecoderTransformerConfig,
)
from holobrain.models.discrete_decoder.utils import (
    as_config,
    corrupt_action_trajectory,
    ensure_joint_relative_pos,
    resolve_module,
)
from holobrain.models.mobile_joint import (
    mobile_enabled,
    mobile_model_geometry,
    pad_mobile_features,
    validate_mobile_pose,
)
from holobrain.models.utils import (
    apply_scale_shift,
    forward_kinematics,
)
from holobrain.utils import as_sequence, build

logger = logging.getLogger(__name__)


class HoloBrainDiscreteDecoderBase(nn.Module):
    """Base class for discrete-token action decoders.

    The model spans two spaces, and every tensor belongs to one of them:

    - Token space, ``(B, J, T_c, Q)``: ``J`` token joints, ``T_c`` latent
      chunks, ``Q`` residual-FSQ stages. ``logits``, ``pred_indices``,
      ``target_indices`` and ``token_pred_mask`` live here; ``logits``
      carries a trailing codebook axis and ``token_pred_mask`` has no
      ``Q`` axis.
    - Action space, ``(B, T, num_joint, state_dims)``: ``T`` raw
      timesteps. ``pred_robot_state``, ``pred_mask`` and every decoded
      action live here.

    The tokenizer's ``decode_from_indices`` crosses from the first to the
    second, so a mask valid in one is the wrong length in the other.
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
        super().__init__()
        if len(kwargs) != 0:
            logger.warning(f"Got unexpected arguments: {kwargs}")

        # ---- Configs -------------------------------------------------
        transformer_cfg = (
            HoloBrainDiscreteDecoderTransformerConfig.model_validate(
                transformer_cfg
            )
        )
        base_cfg = HoloBrainDiscreteDecoderBaseConfig.model_validate(base_cfg)
        training_cfg = HoloBrainDiscreteDecoderTrainingConfig.model_validate(
            training_cfg
        )
        self.base_cfg = base_cfg

        # ---- Scalar fields the forward paths read at runtime ---------
        self.embed_dims = base_cfg.embed_dims
        self.num_latent_chunks = base_cfg.num_latent_chunks
        self.num_quantizers = base_cfg.num_quantizers
        self.num_input_quantizer_stages = base_cfg.num_input_quantizer_stages
        self.codebook_size = base_cfg.codebook_size
        self.feature_level = as_sequence(base_cfg.feature_level)
        self.hist_steps = base_cfg.hist_steps
        self.state_norm_as_tokenizer = base_cfg.state_norm_as_tokenizer
        self.temperature = base_cfg.temperature
        self.top_k = base_cfg.top_k
        self.top_p = base_cfg.top_p
        self._classification_act_cfg = base_cfg.act_cfg or dict(type=nn.SiLU)

        # ---- Modules -------------------------------------------------
        self.training_cfg = training_cfg
        self.loss_fn = build(training_cfg.loss)
        self._temporal_attn_drop = training_cfg.temporal_attn_drop
        self.robot_encoder = build(robot_encoder)
        self.tokenizer = build(as_config(tokenizer))

        # ---- Tokenizer freeze policy ---------------------------------
        # The tokenizer is forced to eval and frozen around every encode
        # call -- no dropout, no rotation augmentation, no gradient --
        # so its indices are deterministic. Either finetune flag
        # reopens its own path.
        if base_cfg.load_tokenizer_separately:
            self._load_tokenizer_checkpoint(base_cfg.tokenizer_checkpoint)
        self.tokenizer.eval()
        self.tokenizer.requires_grad_(False)
        if training_cfg.finetune_tokenizer_encoder:
            self._unfreeze_tokenizer_encode_path()
        if training_cfg.finetune_tokenizer_decoder:
            self._unfreeze_tokenizer_decode_path()
        if training_cfg.joint_noise_corrupt_prob > 0.0:
            assert (
                2
                <= training_cfg.joint_noise_chunk_min
                <= training_cfg.joint_noise_chunk_max
                <= self.num_latent_chunks
            ), (
                "joint_noise_chunk_min/max must satisfy 2 <= min <= max <= "
                f"num_latent_chunks({self.num_latent_chunks}), got "
                f"min={training_cfg.joint_noise_chunk_min}, "
                f"max={training_cfg.joint_noise_chunk_max}."
            )

        # ---- Robot-encoder warm start --------------------------------
        if base_cfg.init_robot_encoder_from_tokenizer:
            if base_cfg.load_tokenizer_separately:
                self._init_robot_encoder_from_tokenizer()
            else:
                logger.info(
                    "Skipping robot_encoder init from tokenizer: "
                    "tokenizer weights were not separately loaded."
                )
        if training_cfg.freeze_robot_encoder:
            self.robot_encoder.eval()
            self.robot_encoder.requires_grad_(False)
            logger.info("Predictor robot_encoder frozen.")

        # ---- Layer stack ----------------------------------------------
        self.operation_order = transformer_cfg.operation_order
        self.pre_norm = transformer_cfg.pre_norm
        unknown = sorted(
            {
                op
                for op in self.operation_order
                if op is not None and op not in DISCRETE_DECODER_OPS
            }
        )
        if unknown:
            raise ValueError(
                f"operation_order names unknown operations {unknown}; the "
                f"discrete decoder runs {list(DISCRETE_DECODER_OPS)} and None."
            )
        self.layers = nn.ModuleList(
            [
                build(transformer_cfg.op_config_map.get(op, None))
                for op in self.operation_order
            ]
        )

    def train(self, mode: bool = True):
        """Set this module's mode, keeping the tokenizer in ``eval``.

        ``nn.Module.train`` recurses into every submodule, so a
        trainer's ``model.train()`` would otherwise flip the tokenizer
        into train mode -- where its rotation augmentation and dropout
        make its indices non-deterministic. The tokenizer stays frozen
        and deterministic regardless of this module's own mode.
        """
        super().train(mode)
        self.tokenizer.eval()
        return self

    # ------------------------------------------------------------------
    # Tokenizer lifecycle
    # ------------------------------------------------------------------

    def _load_tokenizer_checkpoint(self, checkpoint_path: str):
        """Load trained tokenizer weights from a checkpoint.

        Args:
            checkpoint_path: Local path to a ``.safetensors`` or ``.pt``
                file. Remote locations are resolved by the config module
                before the model is built, so no network access happens
                here.
        """
        assert checkpoint_path is not None, (
            "load_tokenizer_separately is set, so tokenizer_checkpoint must "
            "name a trained tokenizer. Set it, or set "
            "load_tokenizer_separately=False when the policy checkpoint "
            "already carries those weights."
        )
        logger.info(f"Loading pretrained tokenizer from {checkpoint_path}")

        if checkpoint_path.endswith(".safetensors"):
            load_model(self.tokenizer, checkpoint_path)
        else:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            self.tokenizer.load_state_dict(state_dict)

        logger.info("Pretrained tokenizer loaded successfully")

    def _unfreeze_tokenizer_encode_path(self):
        """Unfreeze the tokenizer's encode path for finetuning.

        The module list is the tokenizer's own
        ``encode_path_module_names``; each entry is either a module or
        a bare parameter, and both take ``requires_grad_``.
        """
        for name in self.tokenizer.encode_path_module_names:
            resolve_module(self.tokenizer, name).requires_grad_(True)
            logger.info("Encoder: unfroze tokenizer.%s", name)

    def _unfreeze_tokenizer_decode_path(self):
        """Unfreeze the tokenizer's decode path for finetuning.

        The module list is the tokenizer's own
        ``decode_path_module_names``.
        """
        for name in self.tokenizer.decode_path_module_names:
            resolve_module(self.tokenizer, name).requires_grad_(True)
            logger.info("Decoder: unfroze tokenizer.%s", name)

    def _init_robot_encoder_from_tokenizer(self):
        """Copy the tokenizer's ``robot_encoder`` weights into this model.

        Loads non-strictly: matching keys are taken and mismatches are
        logged, because the two encoders are configured separately and
        need not agree in depth.
        """
        src = getattr(self.tokenizer, "robot_encoder", None)
        dst = self.robot_encoder

        if src is None:
            logger.warning(
                "Tokenizer has no robot_encoder; skipping robot_encoder "
                "initialization."
            )
            return
        src_sd = src.state_dict()
        incompatible = dst.load_state_dict(src_sd, strict=False)

        if incompatible.missing_keys:
            logger.warning(
                "Keys in predictor robot_encoder but not in tokenizer: "
                f"{incompatible.missing_keys}"
            )
        if incompatible.unexpected_keys:
            logger.warning(
                "Keys in tokenizer robot_encoder but not in predictor: "
                f"{incompatible.unexpected_keys}"
            )

        loaded = set(src_sd) - set(incompatible.unexpected_keys)
        logger.info(
            f"Initialized robot_encoder from tokenizer "
            f"({len(loaded)}/{len(dst.state_dict())} keys loaded)."
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        feature_maps,
        inputs: dict,
        text_dict: dict = None,
        **kwargs,
    ) -> dict:
        """Encode the shared inputs, then dispatch on training mode.

        Args:
            feature_maps: Image features from the VLM backbone.
            inputs: Batch dict. Must carry ``hist_robot_state``, and
                either ``joint_relative_pos`` or ``kinematics``. Training
                additionally needs ``pred_robot_state``, from which the
                action tokens are computed. A homogeneous ``if_mobile``
                flag adds mobile poses; target encoding then also requires
                ``mobile_traj`` of shape ``(B, T, 7)``. All supplied joint
                metadata remains physical-only. Mobile RTC is unsupported.
            text_dict: Text embeddings from the VLM.

        Returns:
            Training: a dict of logits and token targets. Inference: a dict
            of predictions for :meth:`post_process` to split per sample.
        """
        inputs = inputs.copy()
        text_dict = text_dict.copy() if text_dict is not None else {}

        img_feature = self.format_img_feature_maps(feature_maps)
        hist_robot_state = inputs["hist_robot_state"]
        with_mobile = mobile_enabled(inputs)
        if with_mobile and (
            "remaining_actions" in inputs
            or "remaining_mobile_traj" in inputs
            or "delay_horizon" in inputs
        ):
            raise ValueError(
                "mobile RTC is not supported by the discrete decoder"
            )

        inputs = ensure_joint_relative_pos(inputs)
        joint_relative_pos = inputs["joint_relative_pos"]

        # Training and open-loop-eval batches carry the ground-truth
        # trajectory, from which the tokenizer's encoder derives the
        # target tokens in the same forward.
        if "pred_robot_state" in inputs:
            if self.training:
                corrupt_action_trajectory(
                    inputs,
                    corrupt_prob=self.training_cfg.joint_noise_corrupt_prob,
                    chunk_min=self.training_cfg.joint_noise_chunk_min,
                    chunk_max=self.training_cfg.joint_noise_chunk_max,
                    num_latent_chunks=int(self.num_latent_chunks),
                )
            self.compute_online_action_tokens(inputs)

        joint_mask = inputs.get("joint_mask")
        joint_scale_shift = inputs.get("joint_scale_shift")

        if self.state_norm_as_tokenizer:
            # The encoder from the tokenizer was trained on this input.
            pose_center, pose_scale = self.tokenizer.get_pose_params(
                hist_robot_state,
                arm_length=inputs.get("arm_length"),
            )
            hist_for_robot_encoder = self.tokenizer.normalize(
                hist_robot_state,
                joint_scale_shift,
                joint_mask,
                pose_center=pose_center,
                pose_scale=pose_scale,
                rotation_aug=None,
                joint_norm=self.tokenizer.input_joint_norm,
            )
        else:
            hist_for_robot_encoder = apply_scale_shift(
                hist_robot_state, joint_scale_shift
            )

        robot_feature = self.robot_encoder(
            hist_for_robot_encoder, joint_relative_pos, joint_mask
        )

        if with_mobile:
            robot_feature = pad_mobile_features(robot_feature)
            # Keep dataset and tokenizer metadata physical. Only scheduling
            # and attention use this separately prepared model geometry.
            inputs["_model_geometry"] = mobile_model_geometry(inputs)

        if self.training:
            model_outs = self._forward_training(
                img_feature=img_feature,
                text_dict=text_dict,
                robot_feature=robot_feature,
                inputs=inputs,
            )
            joint_noise_mask = inputs.get("_joint_noise_chunk_mask")
            if joint_noise_mask is not None:
                model_outs["joint_noise_chunk_mask"] = joint_noise_mask
            return model_outs
        return self._forward_inference(
            img_feature=img_feature,
            text_dict=text_dict,
            robot_feature=robot_feature,
            inputs=inputs,
        )

    def _forward_training(
        self,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        inputs: dict,
    ) -> dict:
        raise NotImplementedError(
            "Subclasses must implement _forward_training"
        )

    def _forward_inference(
        self,
        img_feature: torch.Tensor,
        text_dict: dict,
        robot_feature: torch.Tensor,
        inputs: dict,
    ) -> dict:
        raise NotImplementedError(
            "Subclasses must implement _forward_inference"
        )

    # ------------------------------------------------------------------
    # Input formatting
    # ------------------------------------------------------------------

    def format_img_feature_maps(
        self, feature_maps: list[torch.Tensor] | torch.Tensor
    ):
        """Flatten multi-scale image features to ``(B, N, C)``.

        Args:
            feature_maps: Either a list of ``(B, C, H, W)`` maps, of which
                ``feature_level`` selects some, or an already-flat tensor.

        Returns:
            The flattened features, or the input tensor unchanged.
        """
        if isinstance(feature_maps, (list, tuple)):
            feature_maps = [feature_maps[i] for i in self.feature_level]
            return deformable_format(feature_maps)[0].flatten(1, 2)
        return feature_maps

    # ------------------------------------------------------------------
    # Action tokens
    # ------------------------------------------------------------------

    def _encode_action_to_indices(
        self, action_sequence: torch.Tensor, inputs: dict, enable_grad: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize an action sequence through the frozen tokenizer.

        The tokenizer runs in ``eval`` regardless of the model's own
        mode, so the indices carry no dropout or rotation augmentation;
        gradients flow only when ``enable_grad`` is set.

        Args:
            action_sequence: ``(B, T, num_joint, state_dims)`` raw state.
            inputs: Batch dict, supplying every normalization key.
            enable_grad: Keep the straight-through gradient path alive
                through the FSQ step. Set only by the finetuning encode
                pass; every other call site wants the frozen indices.

        Returns:
            The tokenizer's ``(indices, quantized)`` pair.
        """
        self.tokenizer.eval()
        with_mobile = mobile_enabled(inputs)
        mobile_traj = inputs.get("mobile_traj") if with_mobile else None
        if with_mobile:
            validate_mobile_pose(mobile_traj, *action_sequence.shape[:2])
        with torch.set_grad_enabled(enable_grad):
            indices, quantized = self.tokenizer.encode_to_indices(
                action_sequence=action_sequence,
                hist_robot_state=inputs["hist_robot_state"],
                joint_relative_pos=inputs["joint_relative_pos"],
                joint_mask=inputs.get("joint_mask"),
                joint_scale_shift=inputs.get("joint_scale_shift"),
                arm_length=inputs.get("arm_length"),
                mobile_traj=mobile_traj,
                virtual_joint_rela_pos=inputs.get(
                    "virtual_joint_relative_pos"
                ),
            )
        return indices, quantized

    def _decode_indices_to_actions(
        self,
        indices: torch.Tensor,
        inputs: dict,
        quantized_override: Optional[torch.Tensor] = None,
        return_mobile_traj: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Decode token indices to continuous actions.

        The tokenizer's decode ends in its own denormalization, so the
        result is already in the robot's raw, deployable units -- do not
        apply an inverse ``joint_scale_shift`` on top of it.

        Args:
            indices: Token indices ``(B, vJ, T_c, Q)``.
            inputs: Batch dict.
            quantized_override: Pre-quantized features from an online
                encode pass. Supplying them keeps the straight-through
                gradient path through the FSQ step alive.
            return_mobile_traj: Return physical actions and raw mobile poses
                as a pair; the mobile entry is None when disabled.

        Returns:
            ``(B, T, num_joint, state_dims)`` in raw units.
        """
        return self.tokenizer.decode_from_indices(
            indices=indices,
            joint_relative_pos=inputs["joint_relative_pos"],
            hist_robot_state=inputs["hist_robot_state"],
            joint_mask=inputs.get("joint_mask"),
            joint_scale_shift=inputs.get("joint_scale_shift"),
            arm_length=inputs.get("arm_length"),
            quantized_override=quantized_override,
            virtual_joint_rela_pos=inputs.get("virtual_joint_relative_pos"),
            if_mobile=mobile_enabled(inputs),
            return_mobile_traj=return_mobile_traj,
        )

    def compute_online_action_tokens(self, inputs: dict) -> None:
        """Populate ``inputs['action_tokens']`` from the tokenizer.

        Args:
            inputs: Batch dict. ``pred_robot_state`` holds the
                ground-truth trajectory to tokenize; the key
                ``action_tokens`` is added, plus ``_online_quantized``
                when the encode path is being finetuned.
        """
        indices, quantized = self._encode_action_to_indices(
            inputs["pred_robot_state"],
            inputs,
            enable_grad=(
                self.training and self.training_cfg.finetune_tokenizer_encoder
            ),
        )
        inputs["action_tokens"] = indices
        if self.training and self.training_cfg.finetune_tokenizer_encoder:
            # Only the encoder-finetune path needs these; a decoder-only
            # finetune re-derives features from the indices.
            inputs["_online_quantized"] = quantized

    def _encode_remaining_action_tokens(
        self, inputs: dict
    ) -> Optional[torch.Tensor]:
        """Re-encode unexecuted actions into the token grid, for RTC.

        Full-state ``remaining_actions`` are tokenized directly. Legacy
        joint-angle tails use forward kinematics to recover the pose channels.
        Both are padded or truncated to the tokenizer's input horizon. The
        codes replace the model's own samples so the new plan agrees with
        the motion already in flight.

        Full states use [1, 1, T, J, C], including the processor's outer
        wrapper, in raw units and model coordinates. This avoids ambiguity
        with legacy [1, 1, T, J] scalar tails.

        Returns:
            ``forced_codes`` ``(B, vJ, K, Q)`` -- the leading ``K`` latent
            chunks to pin, ``K`` limited by both the coverage of
            ``remaining_actions`` and the requested ``delay_horizon``.
            None when the batch carries no RTC inputs or they are
            unusable.
        """
        if mobile_enabled(inputs) and any(
            key in inputs
            for key in (
                "remaining_actions",
                "remaining_mobile_traj",
                "delay_horizon",
            )
        ):
            raise ValueError(
                "mobile RTC is not supported by the discrete decoder"
            )
        if "remaining_actions" not in inputs or "delay_horizon" not in inputs:
            return None

        hist_robot_state = inputs["hist_robot_state"]
        device = hist_robot_state.device
        dtype = hist_robot_state.dtype

        ra = inputs["remaining_actions"]
        if not isinstance(ra, torch.Tensor):
            ra = torch.as_tensor(ra, device=device, dtype=dtype)
        else:
            ra = ra.to(device=device, dtype=dtype)

        # Full-state tails are (1, 1, T, J, C) after UnsqueezeBatch. Keep
        # the wrapper explicit to distinguish them from legacy angle tails.
        full_state = None
        if ra.ndim == 5:
            if (
                ra.shape[:2] != (1, 1)
                or ra.shape[-2:] != hist_robot_state.shape[-2:]
            ):
                raise ValueError(
                    "Full-state remaining_actions must have shape "
                    "[1, 1, T, J, C] matching hist_robot_state; got "
                    f"{tuple(ra.shape)}"
                )
            full_state = ra[0]
            ra = full_state[..., 0]

        # Legacy producers ship (1, T, J), (1, 1, T, J) after
        # UnsqueezeBatch, and a bare (T, J); anything with a real batch
        # dim is refused.
        if ra.ndim == 4:
            if ra.shape[0] != 1:
                logger.warning(
                    "remaining_actions shape %s is unsupported; expected "
                    "(1, 1, T, J).",
                    tuple(ra.shape),
                )
                return None
            ra = ra[0]
        if ra.ndim == 2:
            ra = ra.unsqueeze(0)
        if ra.ndim != 3 or ra.shape[0] != 1:
            logger.warning(
                "remaining_actions shape %s is unsupported; expected "
                "(1, T, J) after batch parse.",
                tuple(ra.shape),
            )
            return None
        if ra.numel() == 0 or ra.shape[1] == 0:
            return None

        if full_state is None:
            full_state = forward_kinematics(ra, inputs)

        # The tokenizer consumes a full horizon; a short tail is padded
        # by repeating its last frame. The padding decodes as "hold
        # still", and the forced-chunk count below never reaches into
        # it, so only real tail frames shape the plan.
        B = ra.shape[0]  # noqa: N806
        n_remaining = ra.shape[1]
        input_steps = self.tokenizer.num_chunk * self.tokenizer.chunk_size
        if n_remaining >= input_steps:
            window = full_state[:, :input_steps]
        else:
            pad = full_state[:, -1:].expand(
                B, input_steps - n_remaining, -1, -1
            )
            window = torch.cat([full_state, pad], dim=1)

        # No gradient reaches the frozen tokenizer from a forced prefix.
        indices, _ = self._encode_action_to_indices(
            window, inputs, enable_grad=False
        )

        forced_codes = indices.long()

        # The number of chunks to pin, each constraint answering one
        # question:
        #   covered_chunks  how many whole chunks the tail spans;
        #   horizon_chunks  how many the latency window asks to hold,
        #                   rounded up so a partial chunk inside the
        #                   window is held whole;
        #   num_latent_chunks  the grid's own depth.
        # A tail shorter than one chunk pins nothing and the plan
        # replans from scratch.
        frames_per_chunk = self.tokenizer.chunk_size
        covered_chunks = n_remaining // frames_per_chunk

        delay_horizon_raw = inputs["delay_horizon"]
        delay_horizon = int(
            delay_horizon_raw[0]
            if isinstance(delay_horizon_raw, (list, tuple))
            else delay_horizon_raw
        )
        horizon_chunks = (
            delay_horizon + frames_per_chunk - 1
        ) // frames_per_chunk
        forced_chunks = min(
            max(0, min(covered_chunks, horizon_chunks)),
            self.num_latent_chunks,
        )

        if n_remaining > 0 and forced_chunks == 0:
            logger.warning(
                "remaining_actions too short for token RTC forcing "
                "(remaining_steps=%d, frames_per_chunk=%d); no chunks will "
                "be forced.",
                n_remaining,
                frames_per_chunk,
            )
        elif n_remaining < delay_horizon:
            logger.warning(
                "remaining_actions shorter than delay_horizon "
                "(remaining_steps=%d, delay_horizon=%d); forcing limited to "
                "%d chunk(s).",
                n_remaining,
                delay_horizon,
                forced_chunks,
            )

        return forced_codes[:, :, :forced_chunks]

    def _attach_tokenizer_finetune_outputs(
        self, out: dict, target_indices: torch.Tensor, inputs: dict
    ) -> None:
        """Attach the decoded pair an action loss scores, when finetuning.

        Decodes the ground-truth indices back to actions so gradients
        reach the tokenizer. ``finetune_tokenizer_decoder`` routes them
        through the decode-side parameters; ``finetune_tokenizer_encoder``
        through the straight-through estimator on the cached quantized
        features.

        The pair is written in loss space, matching the diffusion
        decoder's: channel 0 normalized by ``apply_scale_shift``, the
        pose channels in the robot's own metric units -- not the
        deployable space :meth:`post_process` emits.
        """
        cfg = self.training_cfg
        if not (
            cfg.finetune_tokenizer_decoder or cfg.finetune_tokenizer_encoder
        ):
            return

        quantized_override = (
            inputs.get("_online_quantized")
            if cfg.finetune_tokenizer_encoder
            else None
        )
        pred_actions_raw, pred_mobile = self._decode_indices_to_actions(
            target_indices,
            inputs,
            quantized_override=quantized_override,
            return_mobile_traj=True,
        )
        out["pred_mobile_traj"] = pred_mobile
        out["target_mobile_traj"] = (
            inputs.get("mobile_traj") if mobile_enabled(inputs) else None
        )

        joint_scale_shift = inputs.get("joint_scale_shift")
        out["pred"] = apply_scale_shift(pred_actions_raw, joint_scale_shift)
        # The shared action loss reads both keys.
        out["timesteps"] = None
        out["num_parallel"] = None
        if "pred_robot_state" in inputs:
            out["target"] = apply_scale_shift(
                inputs["pred_robot_state"], joint_scale_shift
            )

    # ------------------------------------------------------------------
    # Inference output and loss
    # ------------------------------------------------------------------

    def post_process(self, model_outs: dict, inputs: dict, **kwargs) -> list:
        """Shape inference outputs as the per-sample list deploy expects.

        Matches
        :meth:`~holobrain.models.action_decoder.HoloBrainActionDecoder.post_process`:
        a list with one dict per sample, whose ``pred_actions`` carries a
        leading trajectory axis of size 1. The processor selects a
        trajectory before slicing time, so the axis is load-bearing
        even at size 1.

        No inverse ``joint_scale_shift`` is applied: the tokenizer's
        decode already ends in its own denormalization, so the actions
        arrive in raw units.

        Args:
            model_outs: The batched dict from the inference forward.
            inputs: Batch dict. Ground truth, when present, adds the
                target entries that open-loop metrics read.

        Returns:
            ``list[dict]`` of length ``B``. Each dict carries
            ``pred_actions`` ``(1, T, num_joint, state_dims)`` and
            ``indices``; batches with ground truth also carry
            ``target_actions``, ``target_indices`` and ``logits``
            ``(vJ, T_c, Q, codebook_size)``.
            With ``eval_reconstruction`` enabled, ``recon_actions`` carries
            the decoded ground-truth tokens in the same shape and units
            as ``pred_actions``. ``forced_token_mask``, when present,
            marks supplied RTC codes to exclude from prediction metrics.
            Mobile batches also carry ``pred_mobile_trajs`` ``(1, T, 7)``.
        """
        pred_actions = model_outs["pred_actions"]
        pred_indices = model_outs.get("pred_indices")
        target_indices = model_outs.get("target_indices")
        if target_indices is None:
            target_indices = inputs.get("action_tokens")
        target_actions = inputs.get("pred_robot_state")
        logits = (
            model_outs.get("logits") if target_indices is not None else None
        )

        results = []
        for i in range(pred_actions.shape[0]):
            entry = {"pred_actions": pred_actions[i].unsqueeze(0)}
            if model_outs.get("pred_mobile_trajs") is not None:
                entry["pred_mobile_trajs"] = model_outs["pred_mobile_trajs"][
                    i
                ][None]
            if pred_indices is not None:
                entry["indices"] = pred_indices[i]
            if target_indices is not None:
                entry["target_indices"] = target_indices[i]
            if logits is not None:
                entry["logits"] = logits[i]
            if target_actions is not None:
                entry["target_actions"] = target_actions[i]
            if "recon_actions" in model_outs:
                entry["recon_actions"] = model_outs["recon_actions"][i][None]
            if "forced_token_mask" in model_outs:
                entry["forced_token_mask"] = model_outs["forced_token_mask"][i]
            results.append(entry)
        return results

    def loss(self, model_outs: dict, inputs: dict, **kwargs) -> dict:
        """Compute the training loss.

        Two validity masks each live in the space their loss scores:

        - ``token_pred_mask`` ``(B, J, T_c)``, one entry per predicted
          token, masking the cross-entropy over codebook indices. A
          chunk is valid only when every frame it covers is valid in
          the dataset's ``pred_mask``, when supplied. The forward's
          ``joint_noise_chunk_mask`` ``(B, T_c)`` uses True for supervised
          chunks and excludes the noise ramp-up. It intersects dataset
          validity, or applies alone when ``pred_mask`` is absent. ``J`` is
          read off the logits rather than the config, so the mask lines
          up whether the rows are real joints or virtual ones.
        - ``pred_mask`` collapsed per chunk, for the action loss on the
          tokenizer finetune path.

        The first indexes token rows, the second action timesteps, so
        the two cannot substitute for each other.

        Args:
            model_outs: The dict from the training forward.
            inputs: Batch dict. Gains ``token_pred_mask``; the collapsed
                ``pred_mask`` is passed on without being written back.

        Returns:
            The loss terms the configured loss module returns.
        """
        pred_mask = inputs.get("pred_mask")
        T_c = self.num_latent_chunks  # noqa: N806
        B = inputs["hist_robot_state"].shape[0]  # noqa: N806
        J = int(model_outs["logits"].shape[1])  # noqa: N806

        token_pred_mask = None
        if pred_mask is not None:
            pred_mask = pred_mask.to(dtype=torch.bool)
            steps_per_chunk = pred_mask.shape[1] // T_c
            chunk_mask = pred_mask.reshape(B, T_c, steps_per_chunk).all(dim=-1)
            token_pred_mask = chunk_mask.unsqueeze(1).expand(-1, J, -1)

        joint_noise_mask = model_outs.get("joint_noise_chunk_mask")
        if joint_noise_mask is not None:
            noise_token_mask = joint_noise_mask.unsqueeze(1).expand(-1, J, -1)
            token_pred_mask = (
                noise_token_mask
                if token_pred_mask is None
                else token_pred_mask & noise_token_mask
            )
        if token_pred_mask is not None:
            inputs["token_pred_mask"] = token_pred_mask

        loss_inputs = inputs
        collapsed = chunk_collapse_pred_mask(
            inputs.get("pred_mask"), self.tokenizer.chunk_size
        )
        if collapsed is not None:
            loss_inputs = {**inputs, "pred_mask": collapsed}
        return self.loss_fn(model_outs, loss_inputs, **kwargs)
