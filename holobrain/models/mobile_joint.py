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

"""Shared model-side mobile pose and graph operations.

Mobile poses are raw ego-relative xyz + wxyz. Only model tensors gain a
mobile row; dataset states, normalization metadata and FK remain physical.
All graph operations allocate new tensors and preserve existing distances.
"""

from typing import Optional

import torch
from torch.nn.functional import pad


def mobile_enabled(inputs: dict) -> bool:
    """Read a homogeneous boolean flag; absent means disabled."""
    flag = torch.as_tensor(inputs.get("if_mobile", False))
    if flag.dtype != torch.bool or flag.numel() == 0:
        raise ValueError("if_mobile must be a boolean or boolean batch")
    if flag.ndim > 1:
        raise ValueError("if_mobile must be a scalar or one-dimensional")
    if not torch.all(flag == flag.flatten()[0]):
        raise ValueError("if_mobile must be identical across the batch")
    return bool(flag.flatten()[0])


def validate_mobile_pose(
    pose: Optional[torch.Tensor],
    batch_size: int,
    steps: int,
    pose_dims: int = 7,
) -> None:
    """Require a full ego pose for every prediction step."""
    expected = (batch_size, steps, pose_dims)
    if not isinstance(pose, torch.Tensor) or pose.shape != expected:
        raise ValueError(f"mobile_traj must have shape {expected}")


def append_mobile_pose(
    state: torch.Tensor, pose: torch.Tensor
) -> torch.Tensor:
    """Append a mobile row with a dummy angle, without changing its pose."""
    validate_mobile_pose(pose, *state.shape[:2], pose_dims=state.shape[-1] - 1)
    return torch.cat([state, pad(pose, (1, 0)).unsqueeze(2)], dim=2)


def split_mobile_pose(
    state: torch.Tensor, enabled: bool
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Split immediately after the shared head, discarding the mobile angle."""
    if enabled:
        return state[:, :, :-1], state[:, :, -1, 1:]
    return state, None


def pad_mobile_features(
    features: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Append zero history features after encoding physical history."""
    if features is None:
        return None
    return torch.cat([features, torch.zeros_like(features[:, :1])], dim=1)


def mobile_joint_graph(
    joint_distance: torch.Tensor,
    virtual_distance: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build [physical, mobile, virtual, mobile virtual] in fresh tensors.

    Every mobile-to-nonmobile distance is one. The two mobile nodes have
    distance zero. Existing blocks retain their supplied distances, even
    when the new edges would shorten a path through the original graph.
    """
    batch_size, joints, width = joint_distance.shape
    if width != joints:
        raise ValueError("joint_relative_pos must be square")
    source = pad(joint_distance, (0, 1, 0, 1), value=1)
    source[:, -1, -1] = 0
    if virtual_distance is None:
        return source, None

    size = virtual_distance.shape[-1]
    if virtual_distance.shape != (batch_size, size, size) or size <= joints:
        raise ValueError(
            "virtual_joint_relative_pos must include virtual rows"
        )
    # Layout: [physical, M, virtual, Vm]. New edges default to distance 1.
    graph = virtual_distance.new_ones(batch_size, size + 2, size + 2)
    # Preserve the original blocks.
    original_rows = torch.cat(
        [torch.arange(joints), torch.arange(joints + 1, size + 1)]
    ).to(graph.device)
    graph[:, original_rows[:, None], original_rows[None, :]] = virtual_distance
    # M and Vm are the same mobile joint in source and token space.
    graph[:, joints, joints] = 0
    graph[:, -1, -1] = 0
    graph[:, joints, -1] = 0
    graph[:, -1, joints] = 0
    return source, graph


def mobile_model_geometry(inputs: dict) -> dict:
    """Augment only model geometry, leaving physical batch metadata intact.

    Call once per operation on physical geometry. Repeated forwards start
    from the same unmodified batch rather than a previously augmented graph.
    """
    source, graph = mobile_joint_graph(
        inputs["joint_relative_pos"], inputs.get("virtual_joint_relative_pos")
    )
    geometry = {"joint_relative_pos": source}
    if graph is not None:
        geometry["virtual_joint_relative_pos"] = graph
    chain_index = inputs.get("virtual_joint_chain_index")
    chain_offset = inputs.get("virtual_joint_chain_offset")
    if (chain_index is None) != (chain_offset is None):
        raise ValueError(
            "mobile chain metadata requires both index and offset"
        )
    if chain_index is not None:
        virtual_count = (
            0 if graph is None else graph.shape[-1] - source.shape[-1] - 1
        )
        if (
            chain_index.shape[-1] != virtual_count
            or chain_offset.shape != chain_index.shape
        ):
            raise ValueError(
                "virtual chain metadata must match physical graph"
            )
        geometry["virtual_joint_chain_index"] = torch.cat(
            [chain_index, chain_index.amax(dim=-1, keepdim=True) + 1], dim=-1
        )
        geometry["virtual_joint_chain_offset"] = torch.cat(
            [chain_offset, torch.zeros_like(chain_offset[..., :1])], dim=-1
        )
    return geometry
