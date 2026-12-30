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

"""Horizon real-world observations and actions around shared inference."""

import json
import logging
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import numpy as np
import torch

from holobrain.dataset.transforms.pose import (
    mobile_pose_to_planar,
    mobile_traj_to_pose,
    transform_relative_pose,
)
from holobrain.models.mobile_joint import mobile_enabled
from holobrain.models.processor import MultiArmManipulationInput
from holobrain.policies.base import BaseHoloBrainPolicy

logger = logging.getLogger(__name__)


@dataclass
class _RealworldInput(MultiArmManipulationInput):
    """Keep request joint groups with the input throughout inference.

    The processor consumes only the base fields. Group metadata remains local
    to each request and maps model joints back to the caller's action layout.
    """

    joint_groups: dict[str, list[int]] = field(default_factory=dict)


def _load_npy_field(request_data: dict[str, Any], key: str) -> np.ndarray:
    """Decode one uploaded array, tolerating a one-byte shortfall.

    Some uploads arrive exactly one byte short and raise ``EOF: reading
    array data``. The client's own byte counts are correct, and the middle
    camera never fails while left and right do -- in the same request, over
    the same connection -- so the loss happens per-part, below this layer.
    It does not reproduce against a local gevent/Flask server with the same
    payload sizes.

    Anything shorter than one byte still raises, so a genuine truncation is
    not masked.
    """
    raw = request_data[key].read()
    try:
        return np.load(BytesIO(raw))
    except ValueError as exc:
        if "EOF: reading array data" not in str(exc):
            raise
        # Pad and re-parse rather than pick the header apart by hand: the
        # header length is alignment-padded and varies with the dtype, and
        # the public reader is the only thing that knows where it ends.
        patched = np.load(BytesIO(raw + b"\x00"))
        logger.warning(
            "field %s arrived 1 byte short (%d); padded the tail",
            key,
            len(raw),
        )
        return patched


# Only old Piper/PiperX processors may omit joint-name metadata.
PIPER_JOINT_NAMES = [
    f"{side}_{name}"
    for side in ("left", "right")
    for name in (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "gripper",
    )
]


def _decode_joint_state(
    request_data: dict[str, Any],
    model_names: list[str],
) -> tuple[np.ndarray, dict[str, list[int]]]:
    """Decode state and retain each group's joint indices in request order."""
    observations = {
        key.removesuffix("_state"): json.loads(value)
        for key, value in request_data.items()
        if key not in ("instruction", "delay_horizon")
        and isinstance(value, str)
    }
    if not observations:
        # Unnamed legacy uploads are supported only for Piper/PiperX.
        if set(model_names) != set(PIPER_JOINT_NAMES):
            raise ValueError("This processor requires named joint groups.")
        observations = {
            f"{side}_arm": {
                "name": PIPER_JOINT_NAMES[offset : offset + 7],
                "position": _load_npy_field(request_data, f"{side}_arm_state"),
            }
            for side, offset in (("left", 0), ("right", 7))
        }

    names, positions, groups = [], [], {}
    for group, observation in observations.items():
        group_names = observation["name"]
        group_positions = np.asarray(observation["position"], dtype=np.float32)
        if not group_names or group_positions.shape != (len(group_names),):
            raise ValueError(f"Invalid joint positions for group {group}.")
        names.extend(group_names)
        positions.extend(group_positions)
        groups[group] = [model_names.index(name) for name in group_names]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate joint names in observations.")
    if set(names) != set(model_names):
        raise ValueError("Joint groups must cover all processor joints.")
    indices = [index for group in groups.values() for index in group]
    state = np.asarray(positions, dtype=np.float32)[np.argsort(indices)]
    return state[None], groups


def _decode_remaining_actions(
    request_data: dict[str, Any],
    groups: dict[str, list[int]],
) -> np.ndarray | None:
    """Decode RTC tails in each request group's joint order into model order.

    A merged tail concatenates groups in request order, with columns in each
    group's declared joint-name order. Legacy uploads remain left then right.
    The first tail frame corresponds to the first prediction frame.
    """
    if request_data.get("remaining_actions") is None:
        fields = [f"{group}_remaining_actions" for group in groups]
        present = [key for key in fields if request_data.get(key) is not None]
        if not present:
            return None
        if len(present) != len(fields):
            logger.error("[RTC] Incomplete group tails; refusing to pin.")
            return None
        parts = []
        for key, indices in zip(fields, groups.values(), strict=True):
            part = _load_npy_field(request_data, key).astype(np.float32)
            if part.ndim != 2 or part.shape[1] != len(indices):
                raise ValueError(f"{key} must have shape (T, {len(indices)}).")
            parts.append(part)
        if len({part.shape[0] for part in parts}) != 1:
            logger.error(
                "[RTC] Group tails differ in length; refusing to pin."
            )
            return None
        remaining_actions = np.concatenate(parts, axis=1)
    else:
        remaining_actions = _load_npy_field(
            request_data, "remaining_actions"
        ).astype(np.float32)
    indices = [index for group in groups.values() for index in group]
    if remaining_actions.ndim != 2 or remaining_actions.shape[1] != len(
        indices
    ):
        raise ValueError(
            f"remaining_actions must have shape (T, {len(indices)})."
        )
    if not len(remaining_actions):
        return None
    return remaining_actions[:, np.argsort(indices)][None]


def _decode_remaining_mobile_traj(
    request_data: dict[str, Any],
) -> np.ndarray | None:
    """Read an uploaded sequence of current ego poses."""
    if "remaining_mobile_traj" not in request_data:
        return None
    poses = _load_npy_field(request_data, "remaining_mobile_traj").astype(
        np.float32
    )
    if poses.ndim != 2 or poses.shape[1] != 7 or not len(poses):
        raise ValueError(
            "remaining_mobile_traj must be a nonempty array of shape (T, 7)."
        )
    if not np.isfinite(poses).all() or not poses[:, 3:].any(axis=1).all():
        raise ValueError(
            "remaining_mobile_traj must contain finite poses with nonzero "
            "quaternions."
        )
    return poses


class HoloBrainPolicy(BaseHoloBrainPolicy):
    """Load a HoloBrain model and run real-world inference requests."""

    def __init__(
        self,
        *,
        processor_file: str,
        interpolation: float = 200 / 30,
        adaptive_clip_action_threshold: float | None = 0.1,
        **policy_kwargs: Any,
    ) -> None:
        super().__init__(
            processor_name=processor_file.removesuffix(".json"),
            interpolation=interpolation,
            adaptive_clip_action_threshold=adaptive_clip_action_threshold,
            **policy_kwargs,
        )

        self.if_mobile = any(
            transform.get("if_mobile", False)
            for transform in self.processor.cfg.transforms or ()
        )
        self._configure_rtc()
        logger.info(
            "Model initialized successfully, model_dir: %s", self.model_dir
        )

    @property
    def model_joint_names(self) -> list[str]:
        return self.processor.cfg.joint_names or PIPER_JOINT_NAMES

    def _data_preprocess(
        self, request_data: dict[str, Any]
    ) -> _RealworldInput:
        images, depths, intrinsics = {}, {}, {}
        for name in self.processor.cfg.cam_names:
            images[name] = [
                _load_npy_field(request_data, f"{name}_color").astype(np.uint8)
            ]
            depths[name] = [
                _load_npy_field(request_data, f"{name}_depth").astype(
                    np.float64
                )
                / 1000.0
            ]
            intrinsics[name] = np.eye(4)
            intrinsics[name][:3] = _load_npy_field(
                request_data, f"{name}_intrinsic"
            )

        joint_state, groups = _decode_joint_state(
            request_data, self.model_joint_names
        )

        actions = _decode_remaining_actions(request_data, groups)
        remaining_actions = self.restore_remaining_actions(actions)

        remaining_mobile_traj = None
        if self.if_mobile:
            mobile_tail = _decode_remaining_mobile_traj(request_data)
            if actions is None or mobile_tail is None:
                if actions is not None or mobile_tail is not None:
                    logger.warning(
                        "[RTC] Mobile RTC requires both remaining_actions and "
                        "remaining_mobile_traj. Skipping client RTC."
                    )
                # A missing tail disables all client RTC tails.
                remaining_actions = None
            elif len(mobile_tail) != actions.shape[1]:
                logger.warning(
                    "[RTC] Mobile RTC tails have different frame counts "
                    "(remaining_actions=%d, remaining_mobile_traj=%d). "
                    "Skipping client RTC.",
                    actions.shape[1],
                    len(mobile_tail),
                )
                remaining_actions = None
            else:
                steps = len(mobile_tail)
                positions = np.linspace(
                    0, steps - 1, max(int(steps / self.interpolation), 1)
                )
                remaining_mobile_traj = self._resample_array(
                    mobile_tail, positions, "mobile_traj"
                )[None]

        instruction = request_data.get("instruction", "")
        logger.info("Received instruction: %s", instruction)

        return _RealworldInput(
            joint_groups=groups,
            image=images,
            depth=depths,
            history_joint_state=joint_state,
            intrinsic=intrinsics,
            instruction=instruction,
            remaining_actions=remaining_actions,
            remaining_mobile_traj=remaining_mobile_traj,
            delay_horizon=int(request_data.get("delay_horizon", 0)),
        )

    def get_action(self, request_data: dict[str, Any]) -> dict[str, Any]:
        return self.forward(request_data)

    def _data_postprocess(
        self,
        output: Any,
        data: _RealworldInput,
        model_input: dict[str, Any] | None,
        request_data: dict[str, Any],
    ) -> dict[str, Any]:
        actions = output.action
        groups = data.joint_groups

        if actions.ndim != 2 or actions.shape[1] != len(
            self.model_joint_names
        ):
            raise ValueError(
                "Action dimensions do not match processor joints."
            )
        if "joint1" in self.model_joint_names:
            # The Hexfellow lift driver fails on negative targets.
            actions = actions.clone()
            actions[:, self.model_joint_names.index("joint1")].clamp_(min=0)

        result = {
            f"{group}_actions": actions[:, indices].cpu().numpy().tolist()
            for group, indices in groups.items()
        }

        if model_input is not None and mobile_enabled(model_input):
            if output.mobile_traj is None:
                raise ValueError("Mobile processor requires predicted poses.")
            mobile = output.mobile_traj.float()
            ego_to_root = torch.linalg.inv(
                model_input["embodiment_mat"][0].to(mobile)
            )
            root_traj = transform_relative_pose(mobile, ego_to_root).cpu()
            planar_root_traj = torch.from_numpy(
                mobile_traj_to_pose(mobile_pose_to_planar(root_traj.numpy()))
            )
            # The left-arm root is 0.3 m left of the chassis center.
            root_to_chassis = torch.eye(4, dtype=planar_root_traj.dtype)
            root_to_chassis[1, 3] = 0.3
            result["mobile_traj"] = transform_relative_pose(
                planar_root_traj, root_to_chassis
            ).tolist()
        logger.info(
            "Inference succeeded, action_shape=%s", tuple(actions.shape)
        )
        return result
