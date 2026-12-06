# Project HoloBrain
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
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

"""Shared resource preparation, model loading and policy inference."""

import atexit
import copy
import logging
from abc import ABC, abstractmethod
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch

from holobrain.dataset.horizon_manipulation.transforms import ItemSelection
from holobrain.models.mixin import ModelMixin
from holobrain.models.processor import (
    HoloBrainProcessor,
    MultiArmManipulationInput,
    MultiArmManipulationOutput,
)
from holobrain.models.rtc_plugin.rtc_plugin import RTCInferencePlugin
from holobrain.policies.resources import (
    DEFAULT_MODEL_CACHE_DIR,
    prepare_model_dir,
)

logger = logging.getLogger(__name__)


class FFmpegVideoWriter:
    def __init__(
        self,
        output_path: str,
        frame_size: tuple[int, int],
        fps: int = 10,
    ):
        import imageio_ffmpeg

        self._generator = imageio_ffmpeg.write_frames(
            str(output_path),
            frame_size,
            fps=fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="warning",
            output_params=["-movflags", "+faststart"],
        )
        self._generator.send(None)
        atexit.register(self.release)

    def write(self, frame: np.ndarray) -> None:
        self._generator.send(np.ascontiguousarray(frame, dtype=np.uint8))

    def release(self) -> None:
        if self._generator is not None:
            self._generator.close()
            self._generator = None
            atexit.unregister(self.release)


class BaseHoloBrainPolicy(ABC):
    """Adapt environment observations and actions around HoloBrain inference.

    The base prepares resources and loads the processor and model. Subclasses
    implement observation conversion in ``_data_preprocess``. The base applies
    clipping, interpolation and action-delta limits before environment hooks.
    Default ``_data_postprocess`` returns structured NumPy outputs; adapters
    can override it for environment-specific action conversion.
    A supplied pipeline owns processor/model execution and returns processor
    output. Otherwise this class runs both processor stages around the model.
    """

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        clip_action_len: int | None = None,
        adaptive_clip_action_threshold: float | None = None,
        simulated_delay_horizon: int | None = None,
        compile_decoder: bool = False,
        sample_temperature: float | None = None,
        sample_top_k: int | None = None,
        sample_top_p: float | None = None,
        interpolation: float = 1.0,
        max_action_delta: float | None = None,
        visualize_output_file: str | Path | None = None,
        model_url: str | None = None,
        processor_name: str = "processor",
        model_prefix: str = "model",
        load_impl: str = "native",
        cache_dir: str = DEFAULT_MODEL_CACHE_DIR,
        vlm_ckpt_dir: str | None = None,
        urdf_dir: str | None = None,
        default_ckpt_dir: str | None = None,
        with_urdf: bool = True,
        device: str | torch.device | None = None,
        model_load_kwargs: dict[str, Any] | None = None,
        processor: HoloBrainProcessor | None = None,
        model: Any | None = None,
        pipeline: Any | None = None,
    ) -> None:
        if clip_action_len is not None:
            if (
                isinstance(clip_action_len, bool)
                or not isinstance(clip_action_len, Integral)
                or clip_action_len <= 0
            ):
                raise ValueError(
                    "clip_action_len must be a positive integer or None."
                )
            clip_action_len = int(clip_action_len)
        if simulated_delay_horizon is not None:
            if (
                isinstance(simulated_delay_horizon, bool)
                or not isinstance(simulated_delay_horizon, Integral)
                or simulated_delay_horizon < 0
            ):
                raise ValueError(
                    "simulated_delay_horizon must be a nonnegative integer "
                    "or None."
                )
            simulated_delay_horizon = int(simulated_delay_horizon)
        if not np.isfinite(interpolation) or interpolation <= 0:
            raise ValueError("interpolation must be finite and positive.")
        if max_action_delta is not None and (
            not np.isfinite(max_action_delta) or max_action_delta <= 0
        ):
            raise ValueError("max_action_delta must be finite and positive.")
        self.clip_action_len = clip_action_len
        self.adaptive_clip_action_threshold = adaptive_clip_action_threshold
        self.simulated_delay_horizon = simulated_delay_horizon
        self.compile_decoder = compile_decoder
        self.sample_temperature = sample_temperature
        self.sample_top_k = sample_top_k
        self.sample_top_p = sample_top_p
        self.interpolation = interpolation
        self.max_action_delta = max_action_delta
        self.visualize_output_file = visualize_output_file or None
        self.video_writer = None
        if self.visualize_output_file is not None and pipeline is not None:
            raise ValueError(
                "Trajectory visualization requires processor metadata; "
                "custom pipelines do not expose it."
            )
        self.remaining_output = None
        self.model_dir = model_dir
        self.processor_name = processor_name
        self.processor = processor
        self.model = model
        self.pipeline = pipeline
        self.device = torch.device(device) if device is not None else None

        if pipeline is not None:
            self.processor = getattr(pipeline, "processor", processor)
            self.model = getattr(pipeline, "model", model)
            if self.model is not None:
                self.model.eval()
            self._configure_decoder()
            return

        if self.processor is None or self.model is None:
            if model_dir is None:
                raise ValueError("model_dir must be provided.")
            self.model_dir = prepare_model_dir(
                model_dir,
                processor_name,
                model_prefix,
                cache_dir,
                model_url=model_url,
                with_urdf=with_urdf,
                vlm_ckpt_dir=vlm_ckpt_dir,
                urdf_dir=urdf_dir,
                default_ckpt_dir=default_ckpt_dir,
            )
            if self.processor is None:
                self.processor = self._load_processor(self.model_dir)
            if self.model is None:
                self.model = ModelMixin.load_model(
                    self.model_dir,
                    model_prefix=model_prefix,
                    load_impl=load_impl,
                    **(model_load_kwargs or {}),
                )
                self.model.eval()
                self.model.requires_grad_(False)
                if self.device is None:
                    self.device = torch.device(
                        "cuda" if torch.cuda.is_available() else "cpu"
                    )
                self.model.to(self.device)
        self._configure_decoder()

    def _configure_decoder(self) -> None:
        decoder = getattr(self.model, "decoder", None)
        if decoder is not None:
            decoder.num_test_traj = 1
        overrides = {
            name: value
            for name, value in {
                "temperature": self.sample_temperature,
                "top_k": self.sample_top_k,
                "top_p": self.sample_top_p,
            }.items()
            if value is not None
        }
        missing = [name for name in overrides if not hasattr(decoder, name)]
        if missing:
            raise ValueError(
                f"the loaded decoder carries no sampling parameter(s) "
                f"{sorted(missing)}; temperature and top_p require a "
                "diffusion or discrete decoder, and top_k requires a "
                "discrete decoder."
            )
        for name, value in overrides.items():
            setattr(decoder, name, value)
        if overrides:
            logger.info("Sampling overrides applied: %s", overrides)
        if self.simulated_delay_horizon:
            self._configure_rtc()
        if self.compile_decoder:
            if not callable(getattr(decoder, "enable_torch_compile", None)):
                raise ValueError(
                    "The loaded decoder does not support compilation."
                )
            decoder.enable_torch_compile()
        logger.info("Decoder compilation enabled: %s", self.compile_decoder)

    def _configure_rtc(self) -> None:
        """Enable RTC and retain its inputs in exported processors."""
        decoder = getattr(self.model, "decoder", None)
        if (
            hasattr(decoder, "async_inference_plugin")
            and decoder.async_inference_plugin is None
        ):
            chunkwise = bool(getattr(decoder, "chunkwise_t_enabled", False))
            decoder.async_inference_plugin = RTCInferencePlugin(
                max_horizon=None if chunkwise else 32
            )
        for transform in getattr(self.processor, "transforms", ()):
            if isinstance(transform, ItemSelection):
                for key in (
                    "remaining_actions",
                    "remaining_mobile_traj",
                    "delay_horizon",
                ):
                    if key not in transform.keys:
                        transform.keys.append(key)

    def reset(self) -> None:
        """Discard the previous prediction suffix at episode boundaries."""
        self.remaining_output = None

    def _apply_simulated_delay(self, data):
        """Use the unissued prediction suffix as RTC input for a sync call.

        Full robot states and mobile poses retain their model-space values
        and prediction rate. Each caller-provided tail field takes precedence.
        """
        if not self.simulated_delay_horizon:
            return data
        if isinstance(self.remaining_output, (np.ndarray, torch.Tensor)):
            action = self.remaining_output
        else:
            action = getattr(self.remaining_output, "pose", None)
            if action is None:
                action = getattr(self.remaining_output, "action", None)
        cached = {
            "remaining_actions": action,
            "remaining_mobile_traj": getattr(
                self.remaining_output, "mobile_traj", None
            ),
        }
        updates = {
            name: self._to_numpy(value)[None].copy()
            for name, value in cached.items()
            if getattr(data, name) is None and value is not None and len(value)
        }
        if not updates:
            return data
        if "remaining_actions" in updates:
            updates["delay_horizon"] = self.simulated_delay_horizon
        data = copy.copy(data)
        for name, value in updates.items():
            setattr(data, name, value)
        return data

    def _load_processor(self, model_dir: str) -> HoloBrainProcessor:
        """Resolve processors in exports and training checkpoints."""
        processor_file = f"{self.processor_name}.json"
        model_path = Path(model_dir)
        candidates = [
            model_path / processor_file,
            model_path.parent / processor_file,
            model_path.parent.parent / processor_file,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return HoloBrainProcessor.load(
                    str(candidate.parent), candidate.name
                )
        raise FileNotFoundError(
            f"Cannot find processor `{processor_file}` under {candidates}."
        )

    @abstractmethod
    def _data_preprocess(
        self, *args: Any, **kwargs: Any
    ) -> MultiArmManipulationInput:
        """Convert environment observations into processor input."""

    @staticmethod
    def _map_output(output, transform):
        """Preserve structured outputs and supported array-only pipelines."""
        if isinstance(output, (np.ndarray, torch.Tensor)):
            return transform(output, "action")
        result = copy.copy(output)
        for name in ("action", "pose", "mobile_traj"):
            value = getattr(output, name, None)
            if value is not None:
                setattr(result, name, transform(value, name))
        return result

    def _clip_output(self, output, model_input=None):
        """Optionally extend the prefix over leading static steps."""
        self.remaining_output = None
        if self.clip_action_len is None:
            return output
        clip_action_len = self.clip_action_len
        history = (
            model_input.get("hist_robot_state")
            if isinstance(model_input, dict)
            else None
        )
        action = (
            output
            if isinstance(output, (np.ndarray, torch.Tensor))
            else getattr(output, "action", None)
        )
        threshold = self.adaptive_clip_action_threshold
        if (
            threshold is not None
            and threshold > 0
            and history is not None
            and action is not None
            and len(action)
        ):
            # Compare processor joint order/units before adapter conversion.
            current_joint = self._to_numpy(history[0][-1])[..., 0]
            distance = np.abs(self._to_numpy(action) - current_joint)
            moving = np.any(distance > threshold, axis=-1)
            first_motion_step = (
                int(moving.argmax()) if moving.any() else len(action)
            )
            clip_action_len = max(clip_action_len, first_motion_step)
        prefix = self._map_output(
            output, lambda value, name: value[:clip_action_len]
        )

        def copy_suffix(value, name):
            value = value[clip_action_len:]
            return (
                value.clone()
                if isinstance(value, torch.Tensor)
                else value.copy()
            )

        suffix = self._map_output(output, copy_suffix)
        values = (
            [suffix]
            if isinstance(suffix, (np.ndarray, torch.Tensor))
            else [
                getattr(suffix, name, None)
                for name in ("action", "pose", "mobile_traj")
            ]
        )
        if any(value is not None and len(value) for value in values):
            self.remaining_output = suffix
        return prefix

    @staticmethod
    def _resample_array(value, positions, name):
        """Interpolate time, using shortest-arc SLERP for pose quaternions."""
        was_numpy = isinstance(value, np.ndarray)
        tensor = torch.as_tensor(value)
        if not tensor.is_floating_point():
            tensor = tensor.float()
        positions = torch.as_tensor(
            positions, dtype=torch.float64, device=tensor.device
        ).clamp(0, len(tensor) - 1)
        left = positions.floor().long()
        right = (left + 1).clamp(max=len(tensor) - 1)
        weight = (
            (positions - left)
            .to(tensor.dtype)
            .reshape((-1,) + (1,) * (tensor.ndim - 1))
        )
        start, end = tensor[left], tensor[right]
        result = start + weight * (end - start)
        quaternion_start = {"pose": 4, "mobile_traj": 3}.get(name)
        if (
            quaternion_start is not None
            and tensor.shape[-1] == quaternion_start + 4
        ):
            q0 = torch.nn.functional.normalize(
                start[..., quaternion_start:], dim=-1
            )
            q1 = torch.nn.functional.normalize(
                end[..., quaternion_start:], dim=-1
            )
            dot = (q0 * q1).sum(dim=-1, keepdim=True)
            q1 = torch.where(dot < 0, -q1, q1)
            angle = dot.abs().clamp(max=1).acos()
            sine = angle.sin().clamp(min=1e-7)
            slerp = ((1 - weight) * angle).sin() / sine * q0 + (
                weight * angle
            ).sin() / sine * q1
            quaternion = torch.where(
                angle < 1e-4, q0 + weight * (q1 - q0), slerp
            )
            result[..., quaternion_start:] = torch.nn.functional.normalize(
                quaternion, dim=-1
            )
        return result.detach().cpu().numpy() if was_numpy else result

    def _refine_output(self, output):
        """Refine actions before environment conversion."""
        if self.interpolation == 1 and self.max_action_delta is None:
            return output
        action = (
            output
            if isinstance(output, (np.ndarray, torch.Tensor))
            else getattr(output, "action", None)
        )
        reference = action if action is not None else output.pose
        steps = len(reference)
        if not steps:
            return output

        def resample(current, positions, source_steps):
            def transform(value, name):
                if len(value) != source_steps:
                    raise ValueError(
                        "Output fields must share a time dimension for "
                        f"interpolation: {name} has {len(value)}, "
                        f"expected {source_steps}."
                    )
                return self._resample_array(value, positions, name)

            return self._map_output(current, transform)

        if self.interpolation != 1:
            target_steps = max(int(steps * self.interpolation), 1)
            output = resample(
                output, np.linspace(0, steps - 1, target_steps), steps
            )
            steps = target_steps
        if self.max_action_delta is not None and steps > 1:
            action = (
                output
                if isinstance(output, (np.ndarray, torch.Tensor))
                else getattr(output, "action", None)
            )
            if action is None:
                raise ValueError("max_action_delta requires an action output.")
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()
            delta = (
                np.abs(np.diff(action, axis=0))
                .reshape(steps - 1, -1)
                .max(axis=1)
            )
            if not np.isfinite(delta).all():
                raise ValueError(
                    "Actions must be finite to limit action deltas."
                )
            counts = np.maximum(
                np.ceil(delta / self.max_action_delta).astype(np.int64), 1
            )
            if np.any(counts > 1):
                segments = np.repeat(np.arange(steps - 1), counts)
                offsets = (
                    np.arange(counts.sum())
                    - np.repeat(np.r_[0, np.cumsum(counts[:-1])], counts)
                    + 1
                )
                positions = np.r_[0, segments + offsets / counts[segments]]
                output = resample(output, positions, steps)
        return output

    def restore_remaining_actions(self, actions):
        """Restore uploaded [B, T, J] tails to the prediction frequency."""
        if actions is None or self.interpolation == 1:
            return actions
        tensor = torch.as_tensor(actions)
        steps = tensor.shape[1]
        if not steps:
            return None
        restored = torch.nn.functional.interpolate(
            tensor.permute(0, 2, 1),
            size=max(int(steps / self.interpolation), 1),
            mode="linear",
            align_corners=True,
        ).permute(0, 2, 1)
        return (
            restored.numpy() if isinstance(actions, np.ndarray) else restored
        )

    @staticmethod
    def _to_numpy(value):
        """Convert optional tensor/array outputs for environment adapters."""
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def _data_postprocess(
        self,
        output: MultiArmManipulationOutput,
        data: MultiArmManipulationInput,
        model_input: dict[str, Any] | None,
        *args: Any,
        **kwargs: Any,
    ) -> MultiArmManipulationOutput:
        """Return action, pose and optional mobile trajectory as NumPy arrays.

        The base forward path has already clipped and refined these outputs.
        This hook only converts arrays, preserving joint order and frames.
        Subclasses can override it without handling shared runtime options.

        ``data`` is the result of the environment preprocessing hook.
        ``model_input`` contains processor metadata such as coordinate
        transforms, or is None when a custom pipeline owns inference.
        Remaining arguments are the original arguments passed to ``forward``.
        """

        return MultiArmManipulationOutput(
            action=self._to_numpy(output.action),
            pose=self._to_numpy(output.pose),
            mobile_traj=self._to_numpy(output.mobile_traj),
        )

    def vis_callback(self, data, actions):
        """Project observed and predicted joints into camera views."""
        required = (
            "imgs",
            "projection_mat",
            "hist_robot_state",
            "embodiment_mat",
            "kinematics",
        )
        missing = [
            name for name in required if data is None or name not in data
        ]
        if missing:
            raise ValueError(
                "Trajectory visualization requires processor fields: "
                f"{missing}."
            )
        from holobrain.dataset.horizon_manipulation import (
            HorizonManipulationLmdbDataset,
        )

        # The renderer draws in place; preserve processor inputs for adapters.
        imgs = data["imgs"][0]
        imgs = imgs.clone() if isinstance(imgs, torch.Tensor) else imgs.copy()
        projection_mat = data["projection_mat"][0]
        current_robot_state = data["hist_robot_state"][0]
        embodiment_mat = data["embodiment_mat"][0]

        future_robot_state = data["kinematics"][0].joint_state_to_robot_state(
            torch.as_tensor(actions).to(current_robot_state),
            embodiment_mat=embodiment_mat,
        )
        all_robot_state = torch.cat([current_robot_state, future_robot_state])
        all_robot_state = all_robot_state.flatten(0, 1)

        vis_img = HorizonManipulationLmdbDataset.get_vis_imgs(
            imgs, projection_mat, all_robot_state, channel_conversion=True
        )

        if self.video_writer is None:
            self.video_writer = FFmpegVideoWriter(
                self.visualize_output_file,
                frame_size=(vis_img.shape[1], vis_img.shape[0]),
            )
        self.video_writer.write(vis_img)

    def close(self) -> None:
        """Finalize the trajectory video; also finalized at process exit."""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

    def data_preprocess(
        self, *args: Any, **kwargs: Any
    ) -> MultiArmManipulationInput:
        """Expose observation conversion to environment integrations."""
        return self._apply_simulated_delay(
            self._data_preprocess(*args, **kwargs)
        )

    @torch.inference_mode()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Convert observations, run HoloBrain, and convert actions."""
        try:
            data = self.data_preprocess(*args, **kwargs)
            if self.pipeline is not None:
                output = self.pipeline(data)
                model_input = None
            else:
                model_input = self.processor.pre_process(data)
                model_output = self.model(model_input)
                output = self.processor.post_process(model_output, model_input)
            output = self._refine_output(
                self._clip_output(output, model_input)
            )
            if self.visualize_output_file is not None:
                self.vis_callback(model_input, output.action)
            return self._data_postprocess(
                output, data, model_input, *args, **kwargs
            )
        except Exception:
            # Failed predictions must not seed the next call.
            self.reset()
            raise

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)
