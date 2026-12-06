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

import numpy as np
import torch
from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix
from scipy.spatial.transform import Rotation


def inverse_transform_robot_state(
    robot_state: torch.Tensor,
    transform: torch.Tensor,
    transform_right: torch.Tensor | None = None,
) -> torch.Tensor:
    """Undo ``transform @ pose @ transform_right`` for [..., 8] states.

    Preserve joint values, shape, dtype, and device. Both transforms may
    include translation and rotation; input states remain unchanged.
    """
    state = robot_state.reshape(-1, 8)
    if state.dtype in (torch.float16, torch.bfloat16):
        state = state.float()  # Linear solves require float32 or float64.
    matrices = torch.eye(4, device=state.device, dtype=state.dtype).repeat(
        len(state), 1, 1
    )
    matrices[:, :3, :3] = quaternion_to_matrix(state[:, 4:])
    matrices[:, :3, 3] = state[:, 1:4]
    restored = torch.linalg.solve(transform.to(state), matrices)
    if transform_right is not None:
        right = torch.as_tensor(
            transform_right, device=state.device, dtype=state.dtype
        )
        restored = torch.linalg.solve(right, restored, left=False)
    return (
        torch.cat(
            [
                state[:, :1],
                restored[:, :3, 3],
                matrix_to_quaternion(restored[:, :3, :3]),
            ],
            dim=-1,
        )
        .reshape(robot_state.shape)
        .to(robot_state.dtype)
    )


def mobile_traj_to_pose(traj: np.ndarray) -> np.ndarray:
    """Convert planar ``[x, y, yaw]`` trajectories to xyz + wxyz pose.

    Existing datasets store planar base trajectories. New decoder inputs use
    seven dimensional poses; already-converted poses pass through unchanged.
    Two dimensional xy trajectories have zero height and identity rotation.
    """
    traj = np.asarray(traj)
    if traj.shape[-1] == 7:
        return traj.astype(np.float32, copy=False)
    if traj.shape[-1] not in (2, 3):
        raise ValueError(
            f"mobile trajectory must have 2, 3 or 7 dims, got {traj.shape}"
        )
    out = np.zeros((*traj.shape[:-1], 7), dtype=np.float32)
    out[..., :2] = traj[..., :2]
    yaw = traj[..., 2] * 0.5 if traj.shape[-1] == 3 else 0.0
    out[..., 3] = np.cos(yaw)
    out[..., 6] = np.sin(yaw)
    return out


def mobile_pose_to_planar(pose: np.ndarray) -> np.ndarray:
    """Convert xyz + wxyz poses to deployment ``[x, y, yaw]`` format.

    The yaw formula is homogeneous in the quaternion, so it tolerates the
    unnormalized quaternions a decoder head can emit.
    """
    pose = np.asarray(pose)
    if pose.shape[-1] != 7:
        raise ValueError(f"mobile pose must have 7 dims, got {pose.shape}")
    w, x, y, z = [pose[..., i] for i in range(3, 7)]
    yaw = np.arctan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)
    return np.stack([pose[..., 0], pose[..., 1], yaw], axis=-1)


def poses_to_local_frame(
    pose: np.ndarray, reference_index: int = 0
) -> np.ndarray:
    """Re-express a world pose sequence relative to one of its own steps.

    Args:
        pose (np.ndarray): World poses with shape [T, 7], xyz + wxyz.
        reference_index (int): Step whose frame the output is expressed in.

    Returns:
        np.ndarray: Poses in the reference step's frame, shape and dtype kept.
    """
    if pose.ndim != 2 or pose.shape[-1] != 7:
        raise ValueError(f"Expected poses [T, 7], got {pose.shape}")
    rotations = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    origin = rotations[reference_index].inv()
    local = np.empty_like(pose)
    local[:, :3] = origin.apply(pose[:, :3] - pose[reference_index, :3])
    local[:, 3:] = (origin * rotations).as_quat()[:, [3, 0, 1, 2]]
    # Chain the double cover: q and -q are the same rotation, so keep the sign
    # that stays nearest the previous step. A per-component rule such as
    # w >= 0 instead flips the target where a turn crosses 180 degrees, which
    # a mobile base does reach.
    quaternion = local[:, 3:]
    step_sign = np.where(
        (quaternion[:-1] * quaternion[1:]).sum(-1) < 0, -1, 1
    ).astype(local.dtype)
    quaternion[1:] *= np.cumprod(step_sign)[:, None]
    # Anchor the chain on the reference step, whose local rotation is identity.
    if quaternion[reference_index, 0] < 0:
        quaternion *= -1
    return local


def transform_relative_pose(
    pose: torch.Tensor, transform: torch.Tensor
) -> torch.Tensor:
    """Change a relative pose's frame by conjugation ``C @ pose @ inv(C)``.

    Args:
        pose (torch.Tensor): Relative poses with shape [..., 7], xyz + wxyz.
        transform (torch.Tensor): Current source-to-target frame matrix C,
            shape [4, 4], held fixed over the prediction horizon.

    Returns:
        torch.Tensor: Relative target-frame motion, preserving shape and dtype.
    """
    if pose.shape[-1] != 7 or transform.shape != (4, 4):
        raise ValueError("Expected poses [..., 7] and transform [4, 4]")
    transform = transform.to(pose)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    relative_rotation = (
        rotation @ quaternion_to_matrix(pose[..., 3:]) @ rotation.T
    )
    position = (
        pose[..., :3] @ rotation.T
        + translation
        - (relative_rotation @ translation[..., None]).squeeze(-1)
    )
    return torch.cat(
        [position, matrix_to_quaternion(relative_rotation)], dim=-1
    )
