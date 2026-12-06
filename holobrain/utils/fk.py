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

"""Fast forward-kinematics backend."""

import warnings
from typing import Any

import torch


class FastFK:
    """Run selected-frame FK without knowing the caller's robot layout.

    The caller provides a chain and the link names it needs. Joint packing,
    gripper aggregation, and robot-state assembly stay outside this backend.
    """

    def __init__(
        self,
        chain: Any,
        chain_gpu: Any,
        link_keys: tuple[str, ...],
    ) -> None:
        self.chain = chain
        self.chain_gpu = chain_gpu
        self.link_keys = link_keys
        self._initialized = False
        self._compile_attempted = False
        self._compiled_forward = None

    def __call__(
        self,
        joint_state: torch.Tensor,
        *,
        compile_enabled: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Return selected link matrices for packed chain joint values."""
        self._ensure_initialized()
        if joint_state.device.type != "cpu" and compile_enabled:
            self._enable_torch_compile()
        if self._supports_static_fk:
            matrices = self._run_selected_link_matrices(joint_state)
            return dict(
                zip(self.link_keys, matrices.unbind(dim=1), strict=True)
            )
        poses = self._run_selected_frame_fk(joint_state)
        return {key: poses[key].get_matrix() for key in self.link_keys}

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self._initialize_static_fk_topology()
            self._initialized = True

    def _initialize_static_fk_topology(self) -> None:
        """Cache chain topology so TorchDynamo can unroll FK loops."""
        required_attributes = (
            "axes",
            "link_offsets",
            "joint_offsets",
            "joint_indices",
            "joint_type_indices",
            "parents_indices",
        )
        self._supports_static_fk = all(
            hasattr(self.chain, attribute) for attribute in required_attributes
        )
        if not self._supports_static_fk:
            return
        frame_indices = self.chain.get_frame_indices(*self.link_keys)
        self._frame_indices = tuple(
            int(index) for index in frame_indices.tolist()
        )
        self._parent_indices = {
            frame_index: tuple(
                int(parent_index)
                for parent_index in self.chain.parents_indices[frame_index]
            )
            for frame_index in self._frame_indices
        }
        self._joint_indices = tuple(
            int(index) for index in self.chain.joint_indices.tolist()
        )
        self._joint_types = tuple(
            int(index) for index in self.chain.joint_type_indices.tolist()
        )

    def _run_selected_frame_fk(self, joint_state: torch.Tensor) -> dict:
        chain = self._chain_for(joint_state)
        frame_indices = chain.get_frame_indices(*self.link_keys)
        return chain.forward_kinematics(
            joint_state.reshape(-1, joint_state.shape[-1]),
            frame_indices=frame_indices,
        )

    def _run_selected_link_matrices(
        self, joint_state: torch.Tensor
    ) -> torch.Tensor:
        if joint_state.device.type == "cpu":
            return self._forward_selected_link_matrices(
                joint_state, self.chain
            )
        self._chain_for(joint_state)
        forward = (
            self._compiled_forward or self._forward_selected_link_matrices_cuda
        )
        return forward(joint_state)

    def _forward_selected_link_matrices_cuda(
        self, joint_state: torch.Tensor
    ) -> torch.Tensor:
        return self._forward_selected_link_matrices(
            joint_state, self.chain_gpu
        )

    def _forward_selected_link_matrices(
        self, joint_state: torch.Tensor, chain: Any
    ) -> torch.Tensor:
        from pytorch_kinematics.transforms.rotation_conversions import (
            axis_and_angle_to_matrix_44,
            axis_and_d_to_pris_matrix,
        )

        joint_state = joint_state.reshape(-1, joint_state.shape[-1])
        batch_size = joint_state.shape[0]
        axes = chain.axes.unsqueeze(0).expand(batch_size, -1, -1)
        revolute_transforms = axis_and_angle_to_matrix_44(axes, joint_state)
        prismatic_transforms = axis_and_d_to_pris_matrix(axes, joint_state)
        identity = (
            torch.eye(4, dtype=joint_state.dtype, device=joint_state.device)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )

        frame_transforms = {}
        selected_transforms = []
        for frame_index in self._frame_indices:
            frame_transform = identity
            for chain_index in self._parent_indices[frame_index]:
                cached_transform = frame_transforms.get(chain_index)
                if cached_transform is not None:
                    frame_transform = cached_transform
                    continue
                link_offset = chain.link_offsets[chain_index]
                if link_offset is not None:
                    frame_transform = frame_transform @ link_offset
                joint_offset = chain.joint_offsets[chain_index]
                if joint_offset is not None:
                    frame_transform = frame_transform @ joint_offset
                joint_index = self._joint_indices[chain_index]
                joint_type = self._joint_types[chain_index]
                if joint_type == 1:
                    frame_transform = (
                        frame_transform @ revolute_transforms[:, joint_index]
                    )
                elif joint_type == 2:
                    frame_transform = (
                        frame_transform @ prismatic_transforms[:, joint_index]
                    )
            frame_transforms[frame_index] = frame_transform
            selected_transforms.append(frame_transform)
        return torch.stack(selected_transforms, dim=1)

    def _chain_for(self, joint_state: torch.Tensor) -> Any:
        if joint_state.device.type == "cpu":
            return self.chain
        if self.chain_gpu.device != joint_state.device:
            self.chain_gpu.to(device=joint_state.device)
        return self.chain_gpu

    def _enable_torch_compile(self) -> None:
        """Lazily compile the static CUDA FK kernel."""
        if self._compile_attempted:
            return
        if not self._supports_static_fk:
            self._compile_attempted = True
            warnings.warn(
                "Fast FK compilation is enabled, but static FK is "
                "unavailable; "
                "using eager selected-frame FK instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        self._compiled_forward = torch.compile(
            self._forward_selected_link_matrices_cuda,
            fullgraph=True,
            mode="default",
        )
        self._compile_attempted = True
