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

"""Normalization and coordinate transforms for the action tokenizer.

This module provides a mixin class with methods for:

- State normalization/denormalization (joint angles, positions, rotations)
- Pose transforms (centering, scaling, rotation augmentation)
- Relative/absolute coordinate conversions
"""

import math
from typing import Literal, Optional, get_args

import torch
from pytorch3d.transforms import (
    euler_angles_to_matrix,
    matrix_to_quaternion,
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    standardize_quaternion,
)

JointNormSpace = Literal["joint", "gripper", "both", "none"]
JOINT_NORM_SPACES = get_args(JointNormSpace)


class ActionTokenizerTransformsMixin:
    """Mixin class providing normalization and coordinate transforms.

    This mixin is designed to be used with HoloBrainActionTokenizer and
    provides all the transform-related methods. The host class must expose
    the following attributes, which are populated from
    ``HoloBrainTokenizerTransformConfig`` during ``__init__``:

    - ``use_position_centering`` (bool)
    - ``use_position_scaling`` (bool)
    - ``use_rotation_aug`` (Optional[str])
    - ``eval_rotation_axis_flip`` (bool)
    - ``ensure_quaternion_hemisphere`` (bool)
    - ``relative_quat_mode`` (str)
    """

    # ============== Main Normalization Methods ==============

    def normalize(
        self,
        robot_state: torch.Tensor,
        joint_scale_shift: Optional[torch.Tensor] = None,
        joint_mask: Optional[torch.Tensor] = None,
        pose_center: Optional[torch.Tensor] = None,
        pose_scale: Optional[torch.Tensor] = None,
        rotation_aug: Optional[torch.Tensor] = None,
        joint_norm: str = "both",
    ) -> torch.Tensor:
        """Normalization: hemisphere → center → rotation aug → scale → joint.

        Processing order:

        1. Normalize the quaternion, and standardize it to w >= 0 when
           ``ensure_quaternion_hemisphere``
        2. Position centering (if pose_center provided)
        3. Rotation augmentation (if rotation_aug provided)
        4. Position scaling (if pose_scale provided)
        5. Joint angle normalization (based on mode)

        - Rotation augmentation is applied AFTER centering to ensure all
          transformations compose correctly
        - Position centering uses ORIGINAL (unrotated) center coordinate
        - Quaternions are normalized after operation to prevent numerical drift

        Args:
            robot_state: Robot state tensor (B, T, num_joint, state_dims)
                state_dims = 8: [joint_angle, x, y, z, qw, qx, qy, qz]
            joint_scale_shift: Scale and shift (B, num_joint, 2)
            joint_mask: Mask for joints vs grippers (B, num_joint)
            pose_center: xyz centering offset (B, 1, 1, 3)
                NOTE: Pass ORIGINAL unrotated center. Rotation augmentation
                is applied AFTER centering.
            pose_scale: xyz scaling factor (B, 1, 1, 1)
            rotation_aug: Quaternion for rotation augmentation (B, 1, 1, 4)
            joint_norm: Which joint classes to normalize; one of
                ``JOINT_NORM_SPACES``.

        Returns:
            Normalized robot state (same shape)
        """
        # Split state into components
        joint_angle, xyz, quat = self._split_state(robot_state)

        # Step 1: Normalize to prevent drift and ensure hemisphere
        quat = self._quat_normalize(quat)
        if self.ensure_quaternion_hemisphere:
            quat = standardize_quaternion(quat)

        # Step 2: Position centering (BEFORE rotation augmentation)
        xyz = self._apply_position_centering(xyz, pose_center, inverse=False)

        # Step 3: Rotation augmentation
        xyz, quat = self._apply_rotation_augmentation(
            xyz, quat, rotation_aug, inverse=False
        )

        # Step 4: Position scaling
        xyz = self._apply_position_scaling(xyz, pose_scale, inverse=False)

        # Step 5: Joint angle normalization
        norm_joint, norm_gripper = self._joint_norm_flags(joint_norm)
        joint_angle = self._apply_joint_scale_shift(
            joint_angle,
            joint_scale_shift,
            joint_mask,
            normalize_joint=norm_joint,
            normalize_gripper=norm_gripper,
            inverse=False,
        )

        # Merge components back
        return self._merge_state(joint_angle, xyz, quat)

    def denormalize(
        self,
        robot_state: torch.Tensor,
        joint_scale_shift: Optional[torch.Tensor] = None,
        joint_mask: Optional[torch.Tensor] = None,
        pose_center: Optional[torch.Tensor] = None,
        pose_scale: Optional[torch.Tensor] = None,
        rotation_aug: Optional[torch.Tensor] = None,
        joint_norm: str = "both",
    ) -> torch.Tensor:
        """Denormalization: unscale → undo rotation → uncenter → joint denorm.

        Processing order (reverse of normalize):

        1. Position unscaling (if pose_scale provided)
        2. Undo rotation augmentation (if rotation_aug provided)
        3. Position uncentering (if pose_center provided)
        4. Joint angle denormalization (based on mode)

        The quaternion is renormalized and standardized to w >= 0 only
        when ``rotation_aug`` is given; without it the input quaternion is
        returned untouched, at whatever norm and sign it arrived with.

        - Rotation is undone BEFORE uncentering, mirroring the order in
          ``normalize``
        - Rotation undo uses the inverse quaternion (quaternion_invert)
        - Position center is the same ORIGINAL (unrotated) value from normalize

        Args:
            robot_state: Normalized robot state (B, T, num_joint, state_dims)
            joint_scale_shift: Scale and shift (B, num_joint, 2)
            joint_mask: Mask for joints vs grippers (B, num_joint)
            pose_center: xyz centering offset (B, 1, 1, 3)
                NOTE: Pass ORIGINAL unrotated center (same as passed to
                normalize). Rotation augmentation is undone BEFORE uncentering.
            pose_scale: xyz scaling factor (B, 1, 1, 1)
            rotation_aug: Quaternion for rotation augmentation (B, 1, 1, 4)
                If provided, will undo the rotation augmentation applied
                during normalize.
            joint_norm: Which joint classes to denormalize; one of
                ``JOINT_NORM_SPACES``. Pass the space the state is in.

        Returns:
            Denormalized robot state (same shape)
        """
        # Split state into components
        joint_angle, xyz, quat = self._split_state(robot_state)

        # Step 1: Position unscaling
        xyz = self._apply_position_scaling(xyz, pose_scale, inverse=True)

        # Step 2: Undo rotation augmentation (BEFORE uncentering)
        xyz, quat = self._apply_rotation_augmentation(
            xyz, quat, rotation_aug, inverse=True
        )

        # Step 3: Position uncentering
        xyz = self._apply_position_centering(xyz, pose_center, inverse=True)

        # Step 4: Joint angle denormalization (based on mode)
        norm_joint, norm_gripper = self._joint_norm_flags(joint_norm)
        joint_angle = self._apply_joint_scale_shift(
            joint_angle,
            joint_scale_shift,
            joint_mask,
            normalize_joint=norm_joint,
            normalize_gripper=norm_gripper,
            inverse=True,
        )

        # Merge components back
        return self._merge_state(joint_angle, xyz, quat)

    def _reproject_joint_norm(
        self,
        robot_state: torch.Tensor,
        from_norm: str,
        to_norm: str,
        joint_scale_shift: Optional[torch.Tensor] = None,
        joint_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Move joint angles between two joint-norm spaces.

        Denormalizes the classes leaving the space and normalizes the ones
        entering it, so any pair of ``JOINT_NORM_SPACES`` composes. Only the
        joint-angle channel moves; xyz and quaternion pass through.

        Args:
            robot_state: Robot state in ``from_norm`` space
                Shape: (B, T, num_joint, state_dims)
            from_norm: Space the state is currently in.
            to_norm: Space to move it to.
            joint_scale_shift: Scale and shift parameters
                Shape: (B, num_joint, 2). Without it no space is reachable
                from another, so the state is returned unchanged.
            joint_mask: Mask for joints vs grippers
                Shape: (B, num_joint) - True=joint, False=gripper

        Returns:
            Robot state with joint angles in ``to_norm`` space
        """
        if joint_scale_shift is None or from_norm == to_norm:
            return robot_state

        from_joint, from_gripper = self._joint_norm_flags(from_norm)
        to_joint, to_gripper = self._joint_norm_flags(to_norm)

        drop_joint = from_joint and not to_joint
        drop_gripper = from_gripper and not to_gripper
        add_joint = to_joint and not from_joint
        add_gripper = to_gripper and not from_gripper

        joint_angle, xyz, quat = self._split_state(robot_state)
        if drop_joint or drop_gripper:
            joint_angle = self._apply_joint_scale_shift(
                joint_angle,
                joint_scale_shift,
                joint_mask,
                normalize_joint=drop_joint,
                normalize_gripper=drop_gripper,
                inverse=True,
            )
        if add_joint or add_gripper:
            joint_angle = self._apply_joint_scale_shift(
                joint_angle,
                joint_scale_shift,
                joint_mask,
                normalize_joint=add_joint,
                normalize_gripper=add_gripper,
                inverse=False,
            )
        return self._merge_state(joint_angle, xyz, quat)

    # ============== State Component Helper Functions ==============

    def _split_state(
        self, robot_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split robot state into components.

        Args:
            robot_state: Robot state tensor
                Shape: (..., state_dims) where state_dims=8

        Returns:
            joint_angle: Joint angle component (..., 1)
            xyz: Position component (..., 3)
            quat: Quaternion component (..., 4) in (w, x, y, z) format
        """
        joint_angle = robot_state[..., :1]
        xyz = robot_state[..., 1:4]
        quat = robot_state[..., 4:8]
        return joint_angle, xyz, quat

    def _merge_state(
        self,
        joint_angle: torch.Tensor,
        xyz: torch.Tensor,
        quat: torch.Tensor,
    ) -> torch.Tensor:
        """Merge components back into robot state.

        Args:
            joint_angle: Joint angle component (..., 1)
            xyz: Position component (..., 3)
            quat: Quaternion component (..., 4) in (w, x, y, z) format

        Returns:
            robot_state: Merged robot state (..., 8)
        """
        return torch.cat([joint_angle, xyz, quat], dim=-1)

    # ============== Pose Transform Helper Functions ==============

    def _apply_position_centering(
        self,
        xyz: torch.Tensor,
        pose_center: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply or undo position centering.

        Args:
            xyz: Position tensor (..., 3)
            pose_center: Center offset (..., 3) or broadcastable
            inverse: If False, center (subtract). If True, uncenter (add).

        Returns:
            Transformed xyz (..., 3)
        """
        if pose_center is None:
            return xyz

        if inverse:
            return xyz + pose_center  # Uncenter
        else:
            return xyz - pose_center  # Center

    def _apply_position_scaling(
        self,
        xyz: torch.Tensor,
        pose_scale: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply or undo position scaling.

        Args:
            xyz: Position tensor (..., 3)
            pose_scale: Scale factor (..., 1) or broadcastable
            inverse: If False, scale (divide). If True, unscale (multiply).

        Returns:
            Transformed xyz (..., 3)
        """
        if pose_scale is None:
            return xyz

        if inverse:
            return xyz * pose_scale  # Unscale
        else:
            return xyz / pose_scale  # Scale

    def _apply_rotation_augmentation(
        self,
        xyz: torch.Tensor,
        quat: torch.Tensor,
        rotation_aug: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply or undo rotation augmentation to position and orientation.

        Args:
            xyz: Position tensor (..., 3)
            quat: Quaternion tensor (..., 4) in (w, x, y, z) format
            rotation_aug: Rotation augmentation quaternion (..., 4)
            inverse: If False, apply rotation. If True, undo rotation.

        Returns:
            xyz_transformed: Rotated position (..., 3)
            quat_transformed: Rotated quaternion (..., 4), normalized
                with w >= 0. Returned untouched when ``rotation_aug`` is
                None.
        """
        if rotation_aug is None:
            return xyz, quat

        if inverse:
            # Undo rotation using inverse quaternion
            q_transform = quaternion_invert(rotation_aug)
        else:
            # Apply rotation directly
            q_transform = rotation_aug

        # Rotate xyz position
        xyz_rotated = quaternion_apply(q_transform, xyz)

        # Rotate quaternion: Q' = q_transform ⊗ Q
        quat_rotated = quaternion_multiply(q_transform, quat)

        # Normalize to prevent drift and ensure hemisphere
        quat_rotated = self._quat_normalize(quat_rotated)
        if self.ensure_quaternion_hemisphere:
            quat_rotated = standardize_quaternion(quat_rotated)

        return xyz_rotated, quat_rotated

    def _joint_norm_flags(self, joint_norm: str) -> tuple[bool, bool]:
        """Split a joint-norm space into per-class normalization flags.

        A space names which joint classes carry scale/shift normalization:
        "joint" the mask=True entries, "gripper" the mask=False ones,
        "both" all of them, "none" neither.

        Args:
            joint_norm: One of ``JOINT_NORM_SPACES``.

        Returns:
            (normalize_joint, normalize_gripper), as
            :meth:`_apply_joint_scale_shift` takes them.
        """
        if joint_norm not in JOINT_NORM_SPACES:
            raise ValueError(
                f"Unknown joint norm space {joint_norm!r}; expected one of "
                f"{JOINT_NORM_SPACES}"
            )
        return (
            joint_norm in ("joint", "both"),
            joint_norm in ("gripper", "both"),
        )

    def _apply_joint_scale_shift(
        self,
        joint_angle: torch.Tensor,
        joint_scale_shift: Optional[torch.Tensor] = None,
        joint_mask: Optional[torch.Tensor] = None,
        normalize_joint: bool = True,
        normalize_gripper: bool = True,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply scale/shift normalization to joint angles.

        Supports selective normalization based on joint_mask:

        - Joint (mask=True): normalize if normalize_joint=True
        - Gripper (mask=False): normalize if normalize_gripper=True

        Forward: normalized = (joint - shift) / scale
        Inverse: original = joint * scale + shift

        Args:
            joint_angle: Joint angle tensor
                Shape: (B, T, num_joint, 1)
            joint_scale_shift: Scale and shift parameters
                Shape: (B, num_joint, 2) where [..., 0]=scale, [..., 1]=shift
            joint_mask: Mask for joints vs grippers
                Shape: (B, num_joint) - True=joint, False=gripper
                If None, every joint is transformed when either flag is
                set
            normalize_joint: Whether to normalize joints (mask=True)
            normalize_gripper: Whether to normalize grippers (mask=False)
            inverse: If True, apply inverse transform (denormalize)

        Returns:
            Transformed joint angles with same shape as input
        """
        if joint_scale_shift is None:
            return joint_angle

        # If neither should be normalized, return as-is
        if not normalize_joint and not normalize_gripper:
            return joint_angle

        if joint_angle.shape[0] != joint_scale_shift.shape[0]:
            num_parallel = joint_angle.shape[0] // joint_scale_shift.shape[0]
            joint_scale_shift = joint_scale_shift.repeat_interleave(
                num_parallel, dim=0
            )

        # Extract scale and shift: (B, 1, num_joint, 1)
        scale = joint_scale_shift[:, None, :, 0:1]
        shift = joint_scale_shift[:, None, :, 1:2]

        # Compute normalized/denormalized joint angles
        if not inverse:
            transformed = (joint_angle - shift) / scale
        else:
            transformed = joint_angle * scale + shift

        # Apply selective normalization based on joint_mask
        if joint_mask is not None and (normalize_joint != normalize_gripper):
            # Create mask for which joints to apply normalization
            # Shape: (B, 1, num_joint, 1)
            apply_mask = joint_mask[:, None, :, None]
            if normalize_joint and not normalize_gripper:
                # Only normalize joints (mask=True)
                result = torch.where(apply_mask, transformed, joint_angle)
            else:
                # Only normalize grippers (mask=False)
                result = torch.where(apply_mask, joint_angle, transformed)
        else:
            # Normalize all (or none, handled above)
            result = transformed

        return result

    # ============== Pose Normalization Methods ==============

    def get_pose_params(
        self,
        hist_robot_state: torch.Tensor,
        arm_length: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Get the pose center and scale, each independently switchable.

        Args:
            hist_robot_state: (B, hist_steps, num_joint, 8). Its last frame
                is what centering averages over, and both returned tensors
                take their device and dtype from it.
            arm_length: (B,) or (B, 1, 1, 1) per-sample scale. Required
                when ``use_position_scaling`` is set, unused otherwise.

        Returns:
            pose_center: (B, 1, 1, 3) mean joint xyz of the last history
                frame, or None when centering is off.
            pose_scale: (B, 1, 1, 1) per-sample divisor, or None when
                scaling is off.

        Raises:
            ValueError: If scaling is on and ``arm_length`` is absent or not
                strictly positive.
        """
        pose_center = None
        if self.use_position_centering:
            # Mean xyz over all joints of the last history frame. joint_mask
            # is deliberately ignored so the center does not move when a
            # different number of joints is active.
            xyz = hist_robot_state[:, -1, :, 1:4]
            pose_center = xyz.mean(dim=1)[:, None, None, :]

        pose_scale = None
        if self.use_position_scaling:
            if arm_length is None:
                raise ValueError(
                    "use_position_scaling requires an `arm_length` batch key"
                )
            pose_scale = arm_length
            if pose_scale.dim() == 1:  # (B,)
                pose_scale = pose_scale[:, None, None, None]
            # Matching the state's dtype matters as much as its device: a
            # scale left in another dtype divides silently and promotes the
            # whole position branch.
            pose_scale = pose_scale.to(hist_robot_state)
            # The scale divides, so a zero produces infinities and a
            # negative one mirrors every position. Neither is a shape error.
            if not bool((pose_scale > 0).all()):
                raise ValueError(
                    "`arm_length` must be strictly positive, got a minimum "
                    f"of {float(pose_scale.min())}"
                )

        return pose_center, pose_scale

    def generate_rotation_augmentation(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        """Generate random rotation quaternion for augmentation.

        This method controls rotation augmentation behavior during training and
        evaluation (inference). The goal is to evaluate the model's ability to
        handle robot states defined in different coordinate systems.

        Behavior:

        - Training + use_rotation_aug=None: No augmentation (return None)
        - Training + use_rotation_aug="axis_flip": Apply axis_flip + noise
        - Training + use_rotation_aug="full_so3": Apply uniform SO(3) rotation
        - Training + use_rotation_aug="small_angle": Apply ±15° perturbation
        - Evaluation (not self.training): apply axis_flip + noise when
          ``eval_rotation_axis_flip`` is set, for robustness across
          different robot coordinate frames

        Args:
            batch_size: Number of samples in batch
            device: Device for tensors
            dtype: Data type for tensors

        Returns:
            q_aug: (B, 1, 1, 4) quaternion for rotation augmentation, or None
        """
        if (self.training and self.use_rotation_aug == "axis_flip") or (
            not self.training and self.eval_rotation_axis_flip
        ):
            # Training: use axis_flip if explicitly configured
            # Evaluation: use axis_flip if eval_rotation_axis_flip is enabled

            # 1. Random Permutation
            # Generate random indices for shuffling rows (0,1,2)
            perm_indices = torch.argsort(
                torch.rand(batch_size, 3, device=device, dtype=dtype), dim=-1
            )
            # Create batch of identity matrices
            eye = (
                torch.eye(3, device=device, dtype=dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )
            # Apply permutation to create Permutation Matrix P
            # Gather rows of Identity based on random indices
            perm = torch.gather(
                eye, 1, perm_indices.unsqueeze(-1).expand(-1, -1, 3)
            )

            # 2. Random Signs
            # Generate random +1/-1 signs
            signs = (
                torch.randint(0, 2, (batch_size, 3), device=device) * 2 - 1
            ).to(dtype)
            # Apply signs to the columns of the matrix
            perm = perm * signs.unsqueeze(1)

            # 3. Ensure Right-Handedness (Determinant = +1)
            det = torch.linalg.det(perm)
            # If det is -1, flip the sign of the last column (Z-axis)
            correction = torch.ones_like(signs)
            correction[:, 2] = det
            perm = perm * correction.unsqueeze(1)

            # 4. Add small angle noise (within ±5 degrees for each axis)
            # Generate random Euler angles in radians: (B, 3)
            max_angle_rad = 5.0 * math.pi / 180.0
            euler_angles = (
                torch.rand(batch_size, 3, device=device, dtype=dtype) * 2 - 1
            ) * max_angle_rad

            # Convert Euler angles to rotation matrix
            rot_noise = euler_angles_to_matrix(
                euler_angles, convention="ZYX"
            )  # (B, 3, 3)

            # Combine: R_combined = R_noise @ R_axis_flip
            perm = rot_noise @ perm

            # 5. Convert to Quaternion
            q = matrix_to_quaternion(perm)

        elif self.training and self.use_rotation_aug == "full_so3":
            # Uniform random rotation on SO(3)
            # Using quaternion from 4 Gaussian samples, normalized
            q = torch.randn(batch_size, 4, device=device, dtype=dtype)
            q = q / q.norm(dim=-1, keepdim=True)

        elif self.training and self.use_rotation_aug == "small_angle":
            # Small random rotation (±15 degrees)
            max_angle = 15.0 * math.pi / 180.0
            axis = torch.randn(batch_size, 3, device=device, dtype=dtype)
            axis = axis / axis.norm(dim=-1, keepdim=True)
            angle = (
                torch.rand(batch_size, device=device, dtype=dtype) * 2 - 1
            ) * max_angle
            half_angle = angle / 2
            q = torch.cat(
                [
                    torch.cos(half_angle).unsqueeze(-1),
                    axis * torch.sin(half_angle).unsqueeze(-1),
                ],
                dim=-1,
            )
        else:
            return None

        # Ensure positive hemisphere
        q = standardize_quaternion(q)

        # Reshape for broadcasting: (B, 4) -> (B, 1, 1, 4)
        return q[:, None, None, :]

    def to_relative(
        self,
        robot_state: torch.Tensor,
        ref_state: torch.Tensor,
        type_str: str,
        joint_mask: Optional[torch.Tensor] = None,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Convert between absolute and relative values with proper SO(3) math.

        For position (xyz): Simple addition/subtraction
        For rotation (quaternion), under ``relative_quat_mode``:

        - ``"so3-mult"``: forward Q_rel = Q_ref^(-1) ⊗ Q, inverse
          Q_abs = Q_ref ⊗ Q_rel
        - ``"add-sub"``: elementwise Q ∓ Q_ref

        Args:
            robot_state: Robot state tensor
                Shape: (B, T, num_joint, state_dims)
                state_dims = 8: [joint_angle, x, y, z, qw, qx, qy, qz]
            ref_state: Reference state (usually hist_robot_state[:, -1:])
                Shape: (B, 1, num_joint, state_dims)
            type_str: Type string controlling which components to convert.
                Options:
                absolute_joint_absolute_pose, absolute_joint_relative_pose,
                relative_joint_absolute_pose, relative_joint_relative_pose
            joint_mask: Mask for joints vs grippers
                Shape: (B, num_joint) - True=joint, False=gripper
                Grippers are always kept absolute (not converted)
            inverse: If True, convert relative→absolute
                     If False, convert absolute→relative

        Returns:
            Transformed robot state. The quaternion is normalized and
            standardized to w >= 0 only on the ``"so3-mult"`` path; the
            ``"add-sub"`` path leaves it as the arithmetic produced it.
        """
        # Extract components
        joint_angle, xyz, quat = self._split_state(robot_state)
        ref_joint, ref_xyz, ref_quat = self._split_state(ref_state)

        # Process based on type_str and inverse
        if "relative_pose" in type_str:
            if self.relative_quat_mode == "so3-mult":
                # Proper SO(3) math with quaternion multiplication
                quat_normalized = self._quat_normalize(quat)
                ref_quat_normalized = self._quat_normalize(ref_quat)

                if inverse:  # Relative → Absolute
                    # xyz: add reference
                    xyz_result = xyz + ref_xyz
                    # quat: Q_abs = Q_ref ⊗ Q_rel
                    quat_result = quaternion_multiply(
                        ref_quat_normalized, quat_normalized
                    )
                else:  # Absolute → Relative
                    # xyz: subtract reference
                    xyz_result = xyz - ref_xyz
                    # quat: Q_rel = Q_ref^(-1) ⊗ Q
                    quat_result = quaternion_multiply(
                        quaternion_invert(ref_quat_normalized), quat_normalized
                    )
                # Normalize to prevent drift and ensure hemisphere
                quat_result = self._quat_normalize(quat_result)
                if self.ensure_quaternion_hemisphere:
                    quat_result = standardize_quaternion(quat_result)
            else:
                # "add-sub" mode: simple addition/subtraction for quaternion
                if inverse:  # Relative → Absolute
                    xyz_result = xyz + ref_xyz
                    quat_result = quat + ref_quat
                    # Normalize sum to ensure valid unit quaternion
                    quat_result = self._quat_normalize(quat_result)
                    if self.ensure_quaternion_hemisphere:
                        quat_result = standardize_quaternion(quat_result)
                else:  # Absolute → Relative
                    xyz_result = xyz - ref_xyz
                    quat_result = quat - ref_quat
        else:
            # absolute_pose: keep as-is
            xyz_result = xyz
            if self.ensure_quaternion_hemisphere:
                quat_result = standardize_quaternion(quat)
            else:
                quat_result = quat

        # Process joint angle based on type_str
        if "relative_joint" in type_str:
            if inverse:
                joint_result = joint_angle + ref_joint
            else:
                joint_result = joint_angle - ref_joint
        else:
            # absolute_joint: keep as-is
            joint_result = joint_angle

        # Handle joint mask for grippers (mask=False)
        # Grippers are always kept as absolute, not converted
        if joint_mask is not None and "relative_joint" in type_str:
            # For grippers (mask=False), keep original joint angle
            joint_result = torch.where(
                joint_mask[:, None, :, None],  # (B, 1, num_joint, 1)
                joint_result,  # joints: use converted
                robot_state[..., :1],  # grippers: keep original
            )

        return self._merge_state(joint_result, xyz_result, quat_result)

    # ============== Quaternion Helper Functions ==============

    @staticmethod
    def _quat_normalize(q: torch.Tensor) -> torch.Tensor:
        """Normalize quaternion to unit length.

        Args:
            q: Quaternion (w, x, y, z) shape (..., 4)

        Returns:
            Unit quaternion (..., 4). The divisor is clamped at 1e-8,
            so a quaternion with a smaller norm does not come back unit
            length; a zero quaternion stays zero.
        """
        return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
