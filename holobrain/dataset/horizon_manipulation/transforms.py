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

import copy
import logging
from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
import pytorch_kinematics as pk
import torch
from scipy.spatial.transform import Rotation

from holobrain.dataset.horizon_manipulation.virtual_joints import (
    place_virtual_joints,
)
from holobrain.utils.fk import FastFK
from holobrain.utils.misc import env_enabled

logger = logging.getLogger(__file__)

__all__ = [
    "AddItems",
    "AddScaleShift",
    "AddVirtualJoints",
    "ColorJitter",
    "ConvertDataType",
    "IdentityTransform",
    "ImageChannelFlip",
    "ItemSelection",
    "SimpleStateSampling",
    "Resize",
    "ToTensor",
    "MultiArmKinematics",
    "GetProjectionMat",
    "UnsqueezeBatch",
    "ExtrinsicNoise",
    "PresetActionGenerator",
    "RandomCropPaddingResize",
]


class TruncatedTrajectoryBySubtask:
    def __init__(
        self,
        keys=("joint_state", "ee_state", "master_joint_state"),
    ):
        self.keys = keys

    def __call__(self, data):
        subtask_end_index = data.get("subtask_end_index")
        if subtask_end_index is None:
            return data
        for key in self.keys:
            self._truncate(data, key, subtask_end_index)
        data["text"] = data.pop("subtask")
        data["subtask"] = ""
        return data

    def _truncate(self, data, key, subtask_end_index):
        if data.get(key) is None:
            return
        if len(data[key]) - 1 <= subtask_end_index:
            return
        data[key][subtask_end_index:] = data[key][subtask_end_index]


class MoveEgoToCam:
    def __init__(self, cam_idx=-1):
        self.cam_idx = cam_idx

    def __call__(self, data):
        if isinstance(self.cam_idx, str):
            cam_idx = data["cam_names"].index(self.cam_idx)
        else:
            cam_idx = self.cam_idx
        if "T_world2cam" in data:
            data["T_base2ego"] = data["T_world2cam"][cam_idx] @ data.get(
                "T_base2world", np.eye(4)
            )
        else:
            data["T_base2ego"] = data["T_base2cam"][cam_idx]
        return data


class IdentityTransform:
    def __call__(self, data):
        return data


class ImageChannelFlip:
    def __init__(self, output_channel=None, strict_image=True):
        if output_channel is None:
            output_channel = [2, 1, 0]
        self.output_channel = output_channel
        self.strict_image = strict_image

    def __call__(self, data):
        if "imgs" not in data:
            if self.strict_image:
                raise KeyError(
                    "'imgs' is missing; pass strict_image=False when the "
                    "dataset is built with load_image=False."
                )
            return data
        if isinstance(data["imgs"], (list, tuple)):
            data["imgs"] = [
                np.ascontiguousarray(x[..., self.output_channel])
                for x in data["imgs"]
            ]
        else:
            data["imgs"] = np.ascontiguousarray(
                data["imgs"][..., self.output_channel]
            )
        return data


class AddItems:
    def __init__(self, to_numpy=True, **kwargs):
        self.items = copy.deepcopy(kwargs)
        for k, v in self.items.items():
            if to_numpy and not isinstance(v, np.ndarray):
                self.items[k] = self._to_numpy(v)

    def _to_numpy(self, x):
        if isinstance(x, dict):
            return {k: self._to_numpy(v) for k, v in x.items()}
        if isinstance(x, str):
            return x
        return np.array(x)

    def __call__(self, data):
        for k, v in self.items.items():
            data[k] = copy.deepcopy(v)
        return data


class AddScaleShift:
    def __init__(self, scale_shift):
        if isinstance(scale_shift, (list, tuple)):
            scale_shift = torch.Tensor(scale_shift)
        elif isinstance(scale_shift, np.ndarray):
            scale_shift = torch.from_numpy(scale_shift)
        self.scale_shift = scale_shift

    def __call__(self, data):
        data["joint_scale_shift"] = copy.deepcopy(self.scale_shift)
        return data


class JointStateNoise:
    def __init__(self, noise_range, add_to_pred=False):
        self.range = np.array(noise_range)
        self.add_to_pred = add_to_pred

    def __call__(self, data):
        assert "hist_robot_state" not in data
        num_steps, num_joints = data["hist_joint_state"].shape
        if self.add_to_pred:
            num_steps = 1
        noise = np.random.uniform(
            self.range[..., 0],
            self.range[..., 1],
            size=[num_steps, num_joints],
        )
        noise = torch.from_numpy(noise).to(data["hist_joint_state"])
        data["hist_joint_state"] = data["hist_joint_state"] + noise
        if self.add_to_pred:
            data["pred_joint_state"] = data["pred_joint_state"] + noise
        return data


class SimpleStateSampling:
    def __init__(
        self,
        hist_steps,
        pred_steps,
        use_master_gripper=True,
        use_master_joint=False,
        gripper_indices=None,
        limitation=3.14,
        static_threshold=1e-3,
        only_hist=False,
        tail_padding_mode: Literal["ignore", "hold"] = "ignore",
    ):
        if tail_padding_mode not in {"ignore", "hold"}:
            raise ValueError(
                "tail_padding_mode must be either ignore or hold, "
                f"got {tail_padding_mode!r}."
            )
        self.hist_steps = hist_steps
        self.pred_steps = pred_steps
        self.use_master_gripper = use_master_gripper
        self.use_master_joint = use_master_joint
        if use_master_joint ^ use_master_gripper:
            assert gripper_indices is not None
        self.gripper_indices = gripper_indices
        self.limitation = limitation
        self.static_threshold = static_threshold
        self.only_hist = only_hist
        self.tail_padding_mode = tail_padding_mode

    def __call__(self, data):
        if "joint_state" not in data and "hist_joint_state" in data:
            data["hist_joint_state"] = np.clip(
                data["hist_joint_state"], -self.limitation, self.limitation
            )
            return data

        joint_state = copy.deepcopy(data["joint_state"])  # N x num_joint
        mask = np.all(
            (joint_state > -self.limitation) & (joint_state < self.limitation),
            axis=-1,
        )
        joint_state = np.clip(joint_state, -self.limitation, self.limitation)

        if "step_index_in_shard" in data:
            step_index = data["step_index_in_shard"]
        elif "step_index_in_chunk" in data:
            step_index = data["step_index_in_chunk"]
        else:
            step_index = data["step_index"]
        hist_steps = self.hist_steps
        pred_steps = self.pred_steps

        if "ee_state" in data:
            ee_state = data["ee_state"]  # N x [num_gripper*[xyzqxqyqzqw]]
            state = np.concatenate(
                [joint_state, ee_state.reshape(joint_state.shape[0], -1)],
                axis=1,
            )
        else:
            state = joint_state
        num_joint = joint_state.shape[1]

        if mask[step_index]:
            hist_state = state[
                max(0, step_index + 1 - hist_steps) : step_index + 1
            ]
        else:
            idx = step_index
            while idx > 0 and not mask[idx]:
                idx -= 1
            if idx < 0:
                idx = step_index + 1
                while idx < len(mask) and not mask[idx]:
                    idx += 1
            hist_state = state[max(0, idx - hist_steps) : idx]
        if hist_state.shape[0] != hist_steps:
            padding = np.tile(state[:1], (hist_steps - hist_state.shape[0], 1))
            hist_state = np.concatenate([padding, hist_state], axis=0)
        hist_state = np.copy(hist_state)
        hist_joint_state = hist_state[:, :num_joint]
        data["hist_joint_state"] = hist_joint_state
        if "ee_state" in data:
            hist_ee_state = hist_state[:, num_joint:]
            data["hist_ee_state"] = hist_ee_state
        if self.only_hist:
            return data

        if "master_joint_state" in data:
            master_joint_state = data["master_joint_state"]
            if self.use_master_gripper and self.use_master_joint:
                joint_state = master_joint_state
            elif self.use_master_gripper:
                joint_state[:, self.gripper_indices] = data[
                    "master_joint_state"
                ][:, self.gripper_indices]
            elif self.use_master_joint:
                master_joint_state = copy.deepcopy(master_joint_state)
                master_joint_state[:, self.gripper_indices] = joint_state[
                    :, self.gripper_indices
                ]
                joint_state = master_joint_state
            state[:, : joint_state.shape[1]] = joint_state

        idx = step_index + 1
        if idx < len(joint_state) - 1 and self.static_threshold > 0:
            static_mask = np.any(
                np.abs(joint_state[idx:] - hist_joint_state[-1])
                > self.static_threshold,
                axis=-1,
            )
            idx += np.argmax(static_mask)

        pred_state = state[idx : idx + pred_steps]
        pred_mask = mask[idx : idx + pred_steps]
        if pred_state.shape[0] != pred_steps:
            padding = np.tile(
                state[-1:], (pred_steps - pred_state.shape[0], 1)
            )
            padding_mask = (
                mask[-1] if self.tail_padding_mode == "hold" else False
            )
            pred_mask = np.concatenate(
                [
                    pred_mask,
                    np.full(padding.shape[0], padding_mask, dtype=bool),
                ],
                axis=0,
            )
            pred_state = np.concatenate([pred_state, padding], axis=0)
        pred_joint_state = pred_state[:, :num_joint]
        if "ee_state" in data:
            pred_ee_state = pred_state[:, num_joint:]

        data.update(
            pred_joint_state=pred_joint_state,
            pred_mask=pred_mask,
        )
        if "ee_state" in data:
            data.update(
                pred_ee_state=pred_ee_state,
            )
        return data


class UpSampleJointState:
    def __init__(self, pred_steps, hist_steps=None):
        self.pred_steps = pred_steps
        self.hist_steps = hist_steps

    def __call__(self, data):
        joint_state = torch.cat(
            [data["hist_joint_state"][-1:], data["pred_joint_state"]]
        )  # steps x num_joint
        pred_mask = torch.cat([data["pred_mask"][:1], data["pred_mask"]])[
            :, None
        ]
        joint_state = torch.cat(
            [joint_state, pred_mask.to(joint_state)], dim=-1
        )
        joint_state = joint_state.T[None]  # 1 x num_joint x steps

        joint_state = torch.nn.functional.interpolate(
            joint_state, self.pred_steps + 1, mode="linear", align_corners=True
        )
        data["pred_joint_state"] = joint_state[0].T[1:, :-1]
        data["pred_mask"] = joint_state[0].T[1:, -1].to(dtype=torch.bool)
        if (
            self.hist_steps is not None
            and data["hist_joint_state"].shape[0] != self.hist_steps
        ):
            data["hist_joint_state"] = torch.nn.functional.interpolate(
                data["hist_joint_state"].T[None],
                self.hist_steps,
                mode="linear",
                align_corners=True,
            )[0].T
        return data


class SimpleResize:
    def __init__(self, keys, dst_wh):
        if isinstance(keys, str):
            keys = [keys]
        assert ("imgs" not in keys) and ("depths" not in keys), (
            "Use `Resize` transform for imgs and depths because of intrinsic"
        )
        self.keys = keys
        self.dst_wh = dst_wh

    def __call__(self, data):
        for key in self.keys:
            if key not in data:
                continue
            data[key] = self._resize(data[key])
        return data

    def _resize(self, inputs):
        if isinstance(inputs, torch.Tensor):
            inputs = inputs.cpu().numpy()
        if isinstance(inputs, np.ndarray) and inputs.ndim <= 3:
            return cv2.resize(inputs, self.dst_wh)
        if isinstance(inputs, (tuple, list)):
            return [cv2.resize(x, self.dst_wh) for x in inputs]
        return np.stack([inputs[i] for i in range(inputs.shape[0])])


class Resize:
    def __init__(
        self, dst_wh, dst_intrinsic=None, strict_image=True, strict_depth=True
    ):
        self.dst_wh = dst_wh
        self.strict_image = strict_image
        self.strict_depth = strict_depth
        if isinstance(dst_intrinsic, (list, tuple)):
            dst_intrinsic = np.array(dst_intrinsic)

        if dst_intrinsic is not None:
            _tmp = np.eye(4)
            _tmp[:3, :3] = dst_intrinsic[:3, :3]
            self.dst_intrinsic = _tmp
            u, v = np.arange(dst_wh[0]), np.arange(dst_wh[1])
            u = np.repeat(u[None], dst_wh[1], 0)
            v = np.repeat(v[:, None], dst_wh[0], 1)
            uv = np.stack([u, v, np.ones_like(u)], axis=-1)
            self.dst_pts = uv @ np.linalg.inv(self.dst_intrinsic[:3, :3]).T
        else:
            self.dst_intrinsic = None

    def __call__(self, data):
        if "imgs" in data:
            imgs = data["imgs"]
            resized_imgs = []
        elif self.strict_image:
            raise KeyError(
                "'imgs' is missing; pass strict_image=False when the "
                "dataset is built with load_image=False."
            )
        else:
            imgs = None
        if "depths" in data:
            depths = data["depths"]
            resized_depths = []
        elif self.strict_depth:
            raise KeyError(
                "'depths' is missing; pass strict_depth=False when the "
                "dataset is built with load_depth=False."
            )
        else:
            depths = None

        if imgs is None and depths is None:
            return data

        for i in range(data["intrinsic"].shape[0]):
            intrinsic = data["intrinsic"][i]
            inputs = []
            if imgs is not None:
                inputs.append(imgs[i])
            if depths is not None:
                inputs.append(depths[i])
            results, intrinsic = self.resize(inputs, intrinsic)
            data["intrinsic"][i] = intrinsic
            if imgs is not None:
                resized_imgs.append(results[0])
            if depths is not None:
                resized_depths.append(results[-1])
        if imgs is not None:
            data["imgs"] = np.stack(resized_imgs)
            data["image_wh"] = np.array(data["imgs"].shape[1:3][::-1])
        if depths is not None:
            data["depths"] = np.stack(resized_depths)
        return data

    def resize(self, inputs, intrinsic=None):
        if self.dst_intrinsic is not None:
            src_intrinsic = intrinsic[:3, :3]
            src_uv = self.dst_pts @ src_intrinsic.T
            src_uv = src_uv.astype(np.float32)
            for i, x in enumerate(inputs):
                inputs[i] = cv2.remap(
                    x,
                    src_uv[..., 0],
                    src_uv[..., 1],
                    cv2.INTER_LINEAR,
                )
            intrinsic = self.dst_intrinsic
        elif self.dst_wh is not None:
            origin_wh = inputs[0].shape[:2][::-1]
            trans_mat = np.eye(4)
            trans_mat[0, 0] = self.dst_wh[0] / origin_wh[0]
            trans_mat[1, 1] = self.dst_wh[1] / origin_wh[1]
            intrinsic = trans_mat @ intrinsic
            for i, x in enumerate(inputs):
                inputs[i] = cv2.resize(x, self.dst_wh)
        return inputs, intrinsic


class ToTensor:
    def __call__(self, data):
        for k, v in data.items():
            if isinstance(v, dict):
                data[k] = self.__call__(v)
            elif isinstance(v, np.ndarray):
                data[k] = torch.from_numpy(v)
            elif isinstance(v, (list, tuple)) and all(
                [isinstance(x, np.ndarray) for x in v]
            ):
                data[k] = type(v)([torch.from_numpy(x) for x in v])
        return data


class ConvertDataType:
    def __init__(self, convert_map, strict=False):
        self.convert_map = convert_map
        self.strict = strict

    def __call__(self, data):
        for data_name, dtype in self.convert_map.items():
            if data_name not in data and not self.strict:
                continue
            if isinstance(data[data_name], list):
                data[data_name] = torch.tensor(data[data_name])
            if isinstance(data[data_name], np.ndarray):
                data[data_name] = data[data_name].astype(dtype)
            elif isinstance(data[data_name], torch.Tensor):
                if isinstance(dtype, str):
                    dtype = getattr(torch, dtype)
                data[data_name] = data[data_name].to(dtype)
            else:
                raise TypeError(
                    f"Unsupport convert {data_name}'s "
                    f"type {type(data[data_name])} to {dtype}"
                )
        return data


class ItemSelection:
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, data):
        for k in list(data.keys()):
            if k not in self.keys:
                data.pop(k)
        return data


class MultiArmKinematics:
    """Computes multi-chain robot forward kinematics and joint distances.

    This transform converts joint-space trajectories into per-joint robot
    states. Each "arm" in this class is a serial chain segment described by
    its actuated URDF joint indices and output link keys. Despite the name,
    the segments do not have to be physical arms: callers may also model
    head, torso, body, or other serial chains as additional arms when they
    should participate in the same robot-state tensor.

    Output ordering follows the input configuration exactly. For each arm,
    robot states are emitted for all `arm_link_keys`, followed by one gripper
    state when either `finger_keys[i]` is non-empty or `ee_to_gripper[i]` is
    provided. If multiple finger links are configured for one arm, their
    poses are averaged into a single gripper state to keep one gripper slot
    per arm.

    The `joint_relative_pos` matrix is computed as shortest-path distances on
    a joint graph. Consecutive joints within each arm are connected by unit
    edges. Connections between arms are controlled by
    `arm_connection_joint_indices`. By default, all arms are connected at
    their first joint, preserving the historical dual-arm behavior.
    """

    FAST_FK_ENV = "HOLOBRAIN_USE_FAST_FK"
    COMPILE_FAST_FK_ENV = "HOLOBRAIN_COMPILE_FAST_FK"

    def __init__(
        self,
        urdf,
        arm_link_keys,
        arm_joint_id=None,
        finger_keys=None,
        ee_to_gripper=None,
        arm_connection_joint_indices=None,
        arm_joint_names=None,
    ):
        """Initialize the multi-arm kinematics transform.

        Args:
            urdf (str): Path to the URDF file used to build the kinematic
                chain.
            arm_link_keys (list[list[str]]): Output link names for each arm.
                The order defines the robot-state joint order for the arm.
            arm_joint_id (list[list[int]], optional): URDF joint indices for
                each arm. The joint values from the input state are scattered
                into these indices before running forward kinematics.
            finger_keys (list[list[str]], optional): Finger or gripper link
                names for each arm. All finger poses for one arm are averaged
                into one gripper state. Default is one empty list per arm.
            ee_to_gripper (list[list[list[float]] | None], optional): Optional
                homogeneous transforms from the last configured end-effector
                link to a synthetic gripper frame. It is mutually exclusive
                with `finger_keys[i]` for the same arm. Default is `None` for
                every arm.
            arm_connection_joint_indices (list[int] | list[list[int | None]],
                optional): Joint graph connections between arms used only for
                `joint_relative_pos`.

                When `None`, all arms are connected at joint index 0. A 1D
                list gives one shared connection joint per arm and connects
                every arm pair through those joints. A 2D matrix gives the
                per-pair connection point: `matrix[i][j]` is the joint index
                on arm `i` that connects to arm `j`, and `None` means no edge
                for that direction. For each connected pair, both directions
                must be defined.
            arm_joint_names (list[list[str]], optional): URDF joint names for
                each arm, resolved using the loaded chain. Mutually exclusive
                with arm_joint_id. Default is None.

        Fast FK is selected at runtime with the ``HOLOBRAIN_USE_FAST_FK``
        environment variable. Set ``HOLOBRAIN_COMPILE_FAST_FK`` as well to
        compile the static CUDA kernel lazily.
        """
        super().__init__()
        self.urdf = urdf
        self.chain = pk.build_chain_from_urdf(open(urdf, "rb").read())
        self.chain_gpu = pk.build_chain_from_urdf(open(urdf, "rb").read())
        self.chain.to(dtype=torch.float32)
        self.chain_gpu.to(dtype=torch.float32)

        self.arm_link_keys = arm_link_keys
        if arm_joint_names is not None:
            if arm_joint_id is not None:
                raise ValueError(
                    "Only one of arm_joint_id and arm_joint_names may be set."
                )
            parameter_names = self.chain.get_joint_parameter_names()
            try:
                arm_joint_id = [
                    [parameter_names.index(name) for name in names]
                    for names in arm_joint_names
                ]
            except ValueError as exc:
                raise ValueError(
                    f"Kinematics URDF does not contain joint {exc.args[0]}"
                ) from exc
        if arm_joint_id is None:
            raise ValueError(
                "One of arm_joint_id and arm_joint_names must be provided."
            )
        self.arm_joint_id = arm_joint_id
        for keys, ids in zip(
            self.arm_link_keys, self.arm_joint_id, strict=False
        ):
            assert len(keys) == len(ids)
        self.num_arms = len(self.arm_link_keys)
        if finger_keys is None:
            finger_keys = [[]] * len(arm_link_keys)
        else:
            assert len(finger_keys) == self.num_arms, (
                "Number of gripper should equal to number of arms"
            )
        self.finger_keys = finger_keys
        if ee_to_gripper is not None:
            assert len(ee_to_gripper) == self.num_arms
            for i in range(len(ee_to_gripper)):
                if ee_to_gripper[i] is not None:
                    assert len(self.finger_keys[i]) == 0
            self.ee_to_gripper = ee_to_gripper
        else:
            self.ee_to_gripper = [None] * self.num_arms
        self.arm_connection_joint_indices = arm_connection_joint_indices

        self.num_joints = 0
        self.num_keys = 0
        self.arm_num_joints = []
        for i, single_arm_link_keys in enumerate(self.arm_link_keys):
            num_joints = len(single_arm_link_keys) + (
                len(self.finger_keys[i]) > 0
                or self.ee_to_gripper[i] is not None
            )  # One extra robot-state slot is reserved for the gripper.
            self.arm_num_joints.append(num_joints)
            self.num_joints += num_joints
            self.num_keys += len(single_arm_link_keys)
            self.num_keys += len(self.finger_keys[i])
            self.num_keys += self.ee_to_gripper[i] is not None
        self._fast_fk_link_keys = tuple(
            key
            for arm_keys, fingers in zip(
                self.arm_link_keys, self.finger_keys, strict=False
            )
            for key in arm_keys + fingers
        )
        self._fast_fk = FastFK(
            chain=self.chain,
            chain_gpu=self.chain_gpu,
            link_keys=self._fast_fk_link_keys,
        )
        self.get_joint_relative_pos()

    def get_joint_relative_pos(self):
        """Build the pairwise shortest-path distance matrix between joints.

        The matrix indexes the flattened robot-state joint order. For each
        arm, adjacent joints are connected with distance 1. Inter-arm edges
        are added from `arm_connection_joint_indices`, then Floyd-Warshall is
        used to compute shortest-path distances between all joints.

        The result is stored in `self._joint_relative_pos` and returned via
        the `joint_relative_pos` property as a clone.
        """
        connection_matrix = self._get_arm_connection_matrix()
        graph = torch.full(
            (self.num_joints, self.num_joints),
            fill_value=self.num_joints + 1,
            dtype=torch.long,
        )
        graph.fill_diagonal_(0)

        arm_start_indices = []
        start_idx = 0
        for num_joints in self.arm_num_joints:
            arm_start_indices.append(start_idx)
            if num_joints > 1:
                # Serial joints in one arm are adjacent in robot-state order.
                joint_ids = torch.arange(start_idx, start_idx + num_joints)
                graph[joint_ids[:-1], joint_ids[1:]] = 1
                graph[joint_ids[1:], joint_ids[:-1]] = 1
            start_idx += num_joints

        for i in range(self.num_arms):
            for j in range(i + 1, self.num_arms):
                idx_i = connection_matrix[i][j]
                idx_j = connection_matrix[j][i]
                if idx_i is None and idx_j is None:
                    continue
                if idx_i is None or idx_j is None:
                    raise ValueError(
                        "arm_connection_joint_indices must define both "
                        f"sides for arm pair ({i}, {j}) or neither side."
                    )
                joint_i = arm_start_indices[i] + idx_i
                joint_j = arm_start_indices[j] + idx_j
                graph[joint_i, joint_j] = 1
                graph[joint_j, joint_i] = 1

        # Floyd-Warshall on a tiny dense graph keeps the logic simple and
        # supports arbitrary arm connection matrices.
        for k in range(self.num_joints):
            graph = torch.minimum(
                graph,
                graph[:, k : k + 1] + graph[k : k + 1],
            )

        self._joint_relative_pos = graph
        assert self._joint_relative_pos.shape[0] == self.num_joints
        assert self._joint_relative_pos.shape[1] == self.num_joints

    def _get_arm_connection_matrix(self):
        """Normalize arm connection input into a square matrix.

        Returns:
            list[list[int | None]]: A `num_arms x num_arms` matrix. Diagonal
            entries are always `None`; off-diagonal entries are local joint
            indices or `None` when the arm pair is not connected.
        """
        indices = self.arm_connection_joint_indices
        if indices is None:
            indices = [0] * self.num_arms

        if not isinstance(indices, (list, tuple)):
            raise TypeError(
                "arm_connection_joint_indices must be None, a 1D list, "
                "or a 2D list."
            )
        if len(indices) != self.num_arms:
            raise ValueError(
                "arm_connection_joint_indices length must equal "
                f"num_arms={self.num_arms}, got {len(indices)}."
            )

        if all(not isinstance(x, (list, tuple)) for x in indices):
            self._validate_connection_indices(indices)
            return [
                [None if i == j else indices[i] for j in range(self.num_arms)]
                for i in range(self.num_arms)
            ]

        if not all(isinstance(x, (list, tuple)) for x in indices):
            raise TypeError(
                "arm_connection_joint_indices must be either a 1D list "
                "or a 2D list, not a mixed structure."
            )
        if any(len(row) != self.num_arms for row in indices):
            raise ValueError(
                "2D arm_connection_joint_indices must have shape "
                f"({self.num_arms}, {self.num_arms})."
            )

        matrix = []
        for i, row in enumerate(indices):
            matrix_row = []
            for j, idx in enumerate(row):
                if j == i:
                    matrix_row.append(None)
                    continue
                if idx is not None:
                    self._validate_connection_index(i, idx)
                matrix_row.append(idx)
            matrix.append(matrix_row)
        return matrix

    def _validate_connection_indices(self, indices):
        """Validate a 1D connection-index list."""
        for arm_idx, joint_idx in enumerate(indices):
            self._validate_connection_index(arm_idx, joint_idx)

    def _validate_connection_index(self, arm_idx, joint_idx):
        """Validate one local connection joint index for an arm.

        Args:
            arm_idx (int): Arm index in `self.arm_link_keys`.
            joint_idx (int): Local robot-state joint index within that arm.
        """
        if not isinstance(joint_idx, int):
            raise TypeError(
                "arm_connection_joint_indices values must be int or None, "
                f"got {type(joint_idx)} for arm {arm_idx}."
            )
        if not 0 <= joint_idx < self.arm_num_joints[arm_idx]:
            raise ValueError(
                "arm_connection_joint_indices contains out-of-range "
                f"index {joint_idx} for arm {arm_idx}; valid range is "
                f"[0, {self.arm_num_joints[arm_idx] - 1}]."
            )

    def __eq__(self, other):
        """Compare configurations that can share one batched FK execution."""
        if not isinstance(other, MultiArmKinematics):
            return False
        return (
            self.urdf == other.urdf
            and self.arm_link_keys == other.arm_link_keys
            and self.arm_joint_id == other.arm_joint_id
            and self.finger_keys == other.finger_keys
            and self.ee_to_gripper == other.ee_to_gripper
        )

    @property
    def joint_relative_pos(self):
        """Return a clone of the cached joint-relative-position matrix."""
        return torch.clone(self._joint_relative_pos)

    def __call__(self, data):
        """Apply the transform to a sample dictionary.

        Args:
            data (dict): Sample containing `pred_joint_state` and/or
                `hist_joint_state`. If neither exists, `joint_state` is used.
                Each joint-state tensor is expected to have shape
                `(..., num_joints)`.

        Returns:
            dict: The input dictionary updated with `pred_robot_state`,
            `hist_robot_state`, or `robot_state`, plus `joint_relative_pos`
            and `kinematics`.
        """
        joint_states = []
        valid_keys = []
        for key in ["pred_joint_state", "hist_joint_state"]:
            if key in data:
                joint_states.append(data[key])
                valid_keys.append(key)
        if len(joint_states) == 0 and "joint_state" in data:
            joint_states.append(data["joint_state"])
            valid_keys.append("joint_state")
        joint_states = torch.cat(joint_states, dim=0)
        robot_states = self.joint_state_to_robot_state(
            joint_states, data.get("embodiment_mat")
        )
        start_idx = 0
        for key in valid_keys:
            steps = data[key].shape[0]
            data[key.replace("joint", "robot")] = robot_states[
                start_idx : start_idx + steps
            ]
            start_idx += steps

        data["joint_relative_pos"] = self.joint_relative_pos
        data["kinematics"] = self
        return data

    def joint_state_to_robot_state(
        self,
        joint_state: torch.Tensor,
        embodiment_mat: torch.Tensor | None = None,
        return_matrix: bool = False,
    ) -> torch.Tensor:
        """Convert joint states to robot states through forward kinematics.

        Args:
            joint_state (torch.Tensor): Joint-state tensor with shape
                `(..., num_joints)`. Values are ordered by arm, with one
                gripper value slot after each arm when that arm has a gripper.
                Gripper value slots are carried into the output state but are
                not scattered into the URDF chain.
            embodiment_mat (torch.Tensor, optional): Optional homogeneous
                transform(s) applied to every output link pose. It may be a
                single `[4, 4]` matrix or batched matrices broadcastable after
                flattening the leading dimensions.
            return_matrix (bool, optional): If True, return pose matrices with
                shape `(..., num_keys, 4, 4)` instead of robot-state vectors.
                Default is False.

        Returns:
            torch.Tensor: If `return_matrix` is False, returns a tensor of
            shape `(..., num_joints, 8)`. The last dimension is
            `[joint_value, x, y, z, qw, qx, qy, qz]`. If `return_matrix` is
            True, returns homogeneous matrices with shape
            `(..., num_keys, 4, 4)`.
        """
        from pytorch3d.transforms import matrix_to_quaternion

        input_shape = joint_state.shape
        packed_joint_state = self._pack_joint_state(joint_state)
        if env_enabled(self.FAST_FK_ENV):
            link_poses_dict = self._run_fast_fk(packed_joint_state)
        else:
            link_poses_dict = self._run_forward_kinematics(packed_joint_state)
        link_poses_dict = {
            key: pose if isinstance(pose, torch.Tensor) else pose.get_matrix()
            for key, pose in link_poses_dict.items()
        }

        link_poses = []
        split_size = []
        for arm_index, (single_arm_link_keys, single_finger_keys) in enumerate(
            zip(self.arm_link_keys, self.finger_keys, strict=False)
        ):
            for key in single_arm_link_keys + single_finger_keys:
                link_poses.append(link_poses_dict[key])
            num_finger_keys = len(single_finger_keys)
            if self.ee_to_gripper[arm_index] is not None:
                ee_pose = link_poses[-1]
                gripper_pose = ee_pose @ ee_pose.new_tensor(
                    self.ee_to_gripper[arm_index]
                )
                link_poses.append(gripper_pose)
                num_finger_keys += 1

            split_size.extend([len(single_arm_link_keys), num_finger_keys])
        link_poses = torch.cat(link_poses)

        if embodiment_mat is not None:
            embodiment_mat = self._flatten_embodiment_mat(
                embodiment_mat, input_shape
            )
            if embodiment_mat.ndim != 2:
                embodiment_mat = embodiment_mat.repeat(self.num_keys, 1, 1)
            link_poses = embodiment_mat @ link_poses

        if return_matrix:
            link_poses = link_poses.unflatten(0, (self.num_keys, -1))
            link_poses = link_poses.transpose(0, 1)
            link_poses = link_poses.unflatten(0, input_shape[:-1])
            return link_poses

        robot_states = torch.cat(
            [
                link_poses[..., :3, 3],
                matrix_to_quaternion(link_poses[..., :3, :3]),
            ],
            dim=-1,
        )
        robot_states = robot_states.reshape(self.num_keys, -1, 7)

        results = list(robot_states.split(split_size))
        for arm_index in range(self.num_arms):
            if results[arm_index * 2 + 1].shape[0] > 1:
                results[arm_index * 2 + 1] = results[arm_index * 2 + 1].mean(
                    dim=0, keepdim=True
                )

        robot_states = torch.cat(results, dim=0)
        robot_states = robot_states.permute(1, 0, 2)
        robot_states = robot_states.reshape(*input_shape[:-1], -1, 7)
        robot_states = torch.cat(
            [joint_state[..., None].to(torch.float32), robot_states], dim=-1
        )
        return robot_states

    def _pack_joint_state(self, joint_state: torch.Tensor) -> torch.Tensor:
        """Scatter policy-ordered joints into the URDF chain order."""
        joint_state = joint_state.to(torch.float32)
        if joint_state.device.type == "cpu":
            chain = self.chain
        else:
            if self.chain_gpu.device != joint_state.device:
                self.chain_gpu.to(device=joint_state.device)
            chain = self.chain_gpu

        all_joint_state = joint_state.new_zeros(
            [*joint_state.shape[:-1], len(chain.get_joints())]
        )
        start = 0
        for arm_index, single_arm_joint_id in enumerate(self.arm_joint_id):
            num_joint = len(single_arm_joint_id)
            all_joint_state[..., single_arm_joint_id] = joint_state[
                ..., start : start + num_joint
            ]
            start += num_joint + (
                len(self.finger_keys[arm_index]) > 0
                or self.ee_to_gripper[arm_index] is not None
            )
        return all_joint_state

    def _run_forward_kinematics(
        self, packed_joint_state: torch.Tensor
    ) -> dict:
        """Run pytorch-kinematics FK for the packed chain state."""
        if packed_joint_state.device.type == "cpu":
            chain = self.chain
        else:
            if self.chain_gpu.device != packed_joint_state.device:
                self.chain_gpu.to(device=packed_joint_state.device)
            chain = self.chain_gpu
        return chain.forward_kinematics(
            packed_joint_state.reshape(-1, packed_joint_state.shape[-1]),
        )

    def _flatten_embodiment_mat(
        self,
        embodiment_mat: torch.Tensor,
        input_shape: torch.Size,
    ) -> torch.Tensor:
        """Broadcast embodiment matrices to one matrix per input sample."""
        if embodiment_mat.ndim == 2:
            return embodiment_mat
        sample_shape = tuple(input_shape[:-1])
        matrix_shape = tuple(embodiment_mat.shape[:-2])
        if len(matrix_shape) > len(sample_shape):
            raise ValueError(
                "embodiment_mat has more batch dimensions than joint_state"
            )
        matrix_shape += (1,) * (len(sample_shape) - len(matrix_shape))
        try:
            return (
                embodiment_mat.reshape(*matrix_shape, 4, 4)
                .expand(*sample_shape, 4, 4)
                .reshape(-1, 4, 4)
            )
        except RuntimeError as error:
            raise ValueError(
                "embodiment_mat batch shape must broadcast to joint_state"
            ) from error

    def _run_fast_fk(self, packed_joint_state: torch.Tensor) -> dict:
        """Run selected-frame FK through the shared fast FK backend."""
        return self._fast_fk(
            packed_joint_state,
            compile_enabled=env_enabled(self.COMPILE_FAST_FK_ENV),
        )

    def _forward_kinematics_from_packed_joint_state(
        self, joint_state: torch.Tensor
    ) -> dict:
        """Run all-frame FK from policy-ordered joint state."""
        return self._run_forward_kinematics(
            self._pack_joint_state(joint_state)
        )


class CalibrationToExtrinsic(MultiArmKinematics):
    """Combine camera-to-reference calibration with measured joint FK.

    Calibration follows the shared camera pose convention: T_ref_camera,
    supplied by ``data["calibration"]`` or the constructor default.
    All cameras use the latest measured ``hist_joint_state`` in policy
    joint order.
    """

    def __init__(
        self,
        urdf,
        calibration=None,
        cam_ee_joint_indices: dict = None,
        cam_ref_links: dict | None = None,
        cam_names=None,
        **kwargs,
    ):
        super().__init__(urdf, **kwargs)
        if calibration is not None:
            self.calibration = self.calibration_handler(calibration)
        else:
            self.calibration = None

        if cam_ee_joint_indices is not None:
            logger.warning(
                "`cam_ee_joint_indices` is deprecated;"
                "use `cam_ref_links` instead."
            )
            assert cam_ref_links is None
            cam_ref_links = dict()
            all_links = []
            for i, single_arm_link_keys in enumerate(self.arm_link_keys):
                all_links.extend(single_arm_link_keys)
                if len(self.finger_keys[i]) > 0:
                    all_links.append(self.finger_keys[i][0])
            for arm, index in cam_ee_joint_indices.items():
                cam_ref_links[arm] = all_links[index]

        if cam_ref_links is None:
            cam_ref_links = dict(left="left_link6", right="right_link6")

        self.cam_ref_links = cam_ref_links
        self.cam_names = cam_names

    def calibration_handler(self, calibration):
        calibration = copy.deepcopy(calibration)
        for k, v in calibration.items():
            if isinstance(v, dict):
                v = torch.from_numpy(self._pose_to_mat(v))
            elif isinstance(v, (list, tuple)):
                v = torch.Tensor(v)
            elif isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            calibration[k] = torch.linalg.inv(v)
        return calibration

    def __call__(self, data):
        if "calibration" in data:
            calibrations = self.calibration_handler(data["calibration"])
        else:
            calibrations = self.calibration
        if calibrations is None:
            return data
        cam_names = data.get("cam_names", self.cam_names)
        if cam_names is None:
            cam_names = list(calibrations.keys())
        ref_links = tuple(
            dict.fromkeys(
                link
                for cam in cam_names
                for link in (self.cam_ref_links.get(cam),)
                if link is not None
            )
        )
        ref_poses = {}
        if ref_links:
            link_poses_dict = self._forward_kinematics_from_packed_joint_state(
                data["hist_joint_state"][-1][None]
            )
            missing_links = [
                link for link in ref_links if link not in link_poses_dict
            ]
            if missing_links:
                raise KeyError(
                    "URDF link(s) not reachable from FK chain: "
                    + ", ".join(missing_links)
                )
            ref_poses = {
                link: link_poses_dict[link].get_matrix()[0]
                for link in ref_links
            }
        t_base2cam_list = []
        for cam in cam_names:
            calibration = torch.clone(calibrations[cam])
            ref_link = self.cam_ref_links.get(cam)
            if ref_link is None:
                t_base2cam = calibration
            else:
                t_ee2cam = calibration
                t_ee2base = ref_poses[ref_link]
                t_base2cam = t_ee2cam @ torch.linalg.inv(t_ee2base).to(
                    t_ee2cam
                )
            t_base2cam_list.append(t_base2cam)
        t_base2cam = torch.stack(t_base2cam_list)
        if "T_base2world" in data:
            t_world2cam = torch.linalg.solve(
                data["T_base2world"].to(t_base2cam), t_base2cam, left=False
            )
        else:
            t_world2cam = t_base2cam
        data["T_world2cam"] = t_world2cam
        return data

    def _pose_to_mat(self, pose):
        if "position" in pose:
            x, y, z = pose["position"]
        else:
            x, y, z = pose["translation"]

        if "orientation" in pose:
            qx, qy, qz, w = pose["orientation"]
        else:
            qx, qy, qz, w = pose["rotation_xyzw"]
        trans = np.array([x, y, z])
        rot = Rotation.from_quat(
            [qx, qy, qz, w], scalar_first=False
        ).as_matrix()
        ret = np.eye(4)
        ret[:3, 3] = trans
        ret[:3, :3] = rot
        return ret


class AddVirtualJoints:
    """Add virtual-joint tensors to a sample.

    Virtual joints are extra nodes on the kinematic graph that carry no
    actuator. This transform writes `virtual_joint_relative_pos`, the
    `(J + V, J + V)` hop-count matrix over real and virtual joints. Its
    real-to-real block is the sample's own `joint_relative_pos`; the
    remaining entries are graph shortest-path distances, which may be
    fractional. It also writes each virtual joint's chain membership:
    `virtual_joint_chain_index` `(V,)` int64 and
    `virtual_joint_chain_offset` `(V,)` float32, in link-index units
    along the owning chain. In `at_real_joints` mode every joint is its
    own chain, so the index is the row and the offset is zero.

    Nothing is written when `virtual_joint_ratio` is 0.

    Graph placement and constant tensors are prepared at construction,
    before DataLoader workers fork or receive the transform via pickle.
    Each sample receives independent output tensors, with its own physical
    distance block copied into the cached graph geometry.

    The sample must already carry `joint_relative_pos`, so this transform is
    ordered after whichever transform writes that key.

    Args:
        mode (str): Where the virtual joints go.

            - `"spread_on_graph"`: spread `V` of them over the robot's
              kinematic graph. Requires `arm_link_keys` and `finger_keys`.
            - `"at_real_joints"`: put one at each real joint's own position,
              so `V = J` and no virtual joint sits anywhere a real one does
              not. For embodiments that declare no URDF, and so offer no
              graph to spread over. Rejects `arm_link_keys` and
              `finger_keys`.

        virtual_joint_ratio (int): Sets each arm's virtual-joint count
            to ``(len(arm_link_keys[i]) + len(finger_keys[i])) // ratio + 1``,
            so every arm gets at least one however large the ratio. 0
            disables the transform.
        arm_link_keys (list[list[str]], optional): As `MultiArmKinematics`.
        finger_keys (list[list[str]], optional): As `MultiArmKinematics`.
        arm_connection_joint_indices (optional): As `MultiArmKinematics`.
        symmetric_groups (list[list[int]], optional): Indices of chains that
            mirror one another, whose virtual joints are placed
            symmetrically.
        placement_subdivisions (int, optional): Segments per physical edge
            for graph placement. Must be a positive even integer.
            Defaults to 2 (endpoints and midpoints); larger values give
            a finer search grid.
    """

    def __init__(
        self,
        mode,
        virtual_joint_ratio=0,
        arm_link_keys=None,
        finger_keys=None,
        arm_connection_joint_indices=None,
        symmetric_groups=(),
        placement_subdivisions=2,
    ):
        """Initialize the virtual-joint transform."""
        if mode not in ("spread_on_graph", "at_real_joints"):
            raise ValueError(
                "mode must be 'spread_on_graph' or 'at_real_joints', "
                f"got {mode!r}."
            )
        self.mode = mode
        self.virtual_joint_ratio = virtual_joint_ratio
        self.arm_link_keys = arm_link_keys
        self.finger_keys = finger_keys
        self.arm_connection_joint_indices = arm_connection_joint_indices
        self.symmetric_groups = symmetric_groups
        self.placement_subdivisions = placement_subdivisions
        self._plan = None

        graph_args = ("arm_link_keys", "finger_keys")
        if mode == "spread_on_graph":
            missing = [n for n in graph_args if getattr(self, n) is None]
            if missing:
                raise ValueError(
                    f"mode='spread_on_graph' requires {', '.join(missing)}."
                )
        else:
            supplied = [n for n in graph_args if getattr(self, n) is not None]
            if supplied:
                raise ValueError(
                    f"mode='at_real_joints' spreads over no graph and so "
                    f"rejects {', '.join(supplied)}."
                )

        if mode == "spread_on_graph" and virtual_joint_ratio > 0:
            plan = self._placement_plan()
            self._num_physical_joints = plan.num_physical
            physical = np.zeros((plan.num_physical, plan.num_physical))
            self._graph_tensors = (
                torch.as_tensor(
                    plan.relative_pos(physical), dtype=torch.float32
                ),
                torch.tensor(plan.chain_index(), dtype=torch.int64),
                torch.tensor(plan.chain_offset(), dtype=torch.float32),
            )

    @property
    def num_virtual_joints(self):
        """Number of virtual joints `V` spread over the kinematic graph."""
        return sum(
            (len(links) + len(fingers)) // self.virtual_joint_ratio + 1
            for links, fingers in zip(
                self.arm_link_keys, self.finger_keys, strict=True
            )
        )

    def _placement_plan(self):
        """Return the deterministic placement plan prepared at construction.

        The plan depends only on constructor arguments and is deterministic,
        so it is computed once per instance rather than per sample.
        """
        if self._plan is None:
            self._plan = place_virtual_joints(
                self.arm_link_keys,
                self.finger_keys,
                self.arm_connection_joint_indices,
                num_virtual=self.num_virtual_joints,
                symmetric_groups=self.symmetric_groups,
                subdivisions=self.placement_subdivisions,
            )
        return self._plan

    def __call__(self, data):
        """Apply the transform to a sample dictionary.

        Args:
            data (dict): Sample carrying `joint_relative_pos`.

        Returns:
            dict: The input dictionary. When `virtual_joint_ratio` is
            greater than 0, `virtual_joint_relative_pos` is added as a
            `torch.float32` `(J + V, J + V)` tensor, along with the
            per-joint chain membership `virtual_joint_chain_index`
            `(V,)` int64 and `virtual_joint_chain_offset` `(V,)`
            float32.

        Raises:
            KeyError: If `joint_relative_pos` is absent while the feature is
                enabled.
        """
        if self.virtual_joint_ratio <= 0:
            return data
        if "joint_relative_pos" not in data:
            raise KeyError(
                "AddVirtualJoints requires `joint_relative_pos` in the "
                "sample; order it after the transform that writes that key."
            )
        physical = data["joint_relative_pos"]
        if isinstance(physical, torch.Tensor):
            physical = physical.detach().cpu().numpy()
        else:
            physical = np.asarray(physical)
        if self.mode == "spread_on_graph":
            n = self._num_physical_joints
            if physical.shape != (n, n):
                raise ValueError(
                    f"joint_relative_pos must have shape ({n}, {n}), "
                    f"got {physical.shape}."
                )
            combined, chain_index, chain_offset = self._graph_tensors
            combined = combined.clone()
            # Match relative_pos's float64 input conversion, including
            # noncontiguous / negative-stride NumPy inputs. Never expose
            # a writable cache tensor to downstream transforms.
            physical_tensor = torch.from_numpy(np.array(physical, dtype=float))
            combined[:n, :n].copy_(physical_tensor)
            data["virtual_joint_relative_pos"] = combined
            data["virtual_joint_chain_index"] = chain_index.clone()
            data["virtual_joint_chain_offset"] = chain_offset.clone()
            return data
        else:
            # A virtual joint on top of each real one is zero hops from
            # it, so every block of the matrix repeats the physical one.
            combined = np.tile(physical, (2, 2))
            # Every joint is its own chain
            v = physical.shape[0]
            chain_index = range(v)
            chain_offset = [0.0] * v
        data["virtual_joint_relative_pos"] = torch.as_tensor(
            combined, dtype=torch.float32
        )
        data["virtual_joint_chain_index"] = torch.as_tensor(
            chain_index, dtype=torch.int64
        )
        data["virtual_joint_chain_offset"] = torch.as_tensor(
            chain_offset, dtype=torch.float32
        )
        return data


class GetProjectionMat:
    def __init__(self, target_coordinate="ego"):
        assert target_coordinate in ["base", "world", "ego"]
        self.target_coordinate = target_coordinate

    def __call__(self, data):
        intrinsic = data["intrinsic"]
        if self.target_coordinate == "world":
            projection_mat = intrinsic @ data["T_world2cam"]
            embodiment_mat = data["T_base2world"]
        elif self.target_coordinate == "base":
            if "T_world2cam" in data:
                projection_mat = (
                    intrinsic @ data["T_world2cam"] @ data["T_base2world"]
                )
            else:
                projection_mat = intrinsic @ data["T_base2cam"]
            embodiment_mat = torch.eye(4).to(projection_mat)
        elif self.target_coordinate == "ego":
            if "T_world2cam" in data:
                projection_mat = (
                    intrinsic
                    @ data["T_world2cam"]
                    @ data["T_base2world"]
                    @ torch.linalg.inv(data["T_base2ego"])
                )
            else:
                projection_mat = (
                    intrinsic
                    @ data["T_base2cam"]
                    @ torch.linalg.inv(data["T_base2ego"])
                )
            embodiment_mat = data["T_base2ego"]
        data["projection_mat"] = projection_mat
        data["embodiment_mat"] = embodiment_mat
        return data


class UnsqueezeBatch:
    def __call__(self, data):
        for k, v in data.items():
            if isinstance(v, (torch.Tensor, np.ndarray)):
                data[k] = v[None]
            else:
                data[k] = [v]
        return data


class DepthRestoration:
    def __init__(self, kernel_size=3):
        self.kernel_size = kernel_size
        self.kernel = np.ones((self.kernel_size, kernel_size), np.uint8)

    def __call__(self, data):
        for i, depth in enumerate(data["depths"]):
            mask = depth > 0
            dilated_mask = cv2.dilate(
                mask.astype(np.uint8), self.kernel, iterations=1
            )
            new_areas = dilated_mask.astype(bool) & ~mask
            sum_matrix = np.where(mask, depth, 0).astype(np.float32)
            count_matrix = mask.astype(np.float32)
            kernel_ = self.kernel.astype(np.float32)
            sum_conv = cv2.filter2D(
                sum_matrix, -1, kernel_, borderType=cv2.BORDER_CONSTANT
            )
            count_conv = cv2.filter2D(
                count_matrix, -1, kernel_, borderType=cv2.BORDER_CONSTANT
            )
            avg_matrix = np.divide(
                sum_conv, count_conv, where=count_conv > 1e-6
            )
            data["depths"][i][new_areas] = avg_matrix[new_areas]
        return data


class ColorJitter:
    """Randomly jitter the brightness, contrast and saturation of images.

    Factors are sampled independently for every image, and applied in the
    order brightness, contrast, saturation. Images are expected to be
    8-bit-style `HxWx3` arrays with values in `[0, 255]`; the output keeps the
    input dtype.

    Args:
        brightness (float | tuple[float, float], optional): A float `b`
            samples the factor from `[max(0, 1 - b), 1 + b]`; a tuple is
            used as the sampling range directly. 0 disables the jitter.
            Default is 0.3.
        contrast (float | tuple[float, float], optional): Same convention as
            `brightness`. Default is 0.4.
        saturation (float | tuple[float, float], optional): Same convention
            as `brightness`. Default is 0.5.
        keys (str | Sequence[str]): Sample keys to jitter. Each may hold a
            stacked NumPy array or CPU tensor of images, or a sequence of
            NumPy images. Missing keys are skipped. The container type and
            image dtype are preserved.
        strict (bool): Whether a sample carrying none of `keys` is an error.
    """

    def __init__(
        self,
        brightness: float | tuple[float, float] = 0.3,
        contrast: float | tuple[float, float] = 0.4,
        saturation: float | tuple[float, float] = 0.5,
        keys: str | Sequence[str] = "imgs",
        strict: bool = False,
    ) -> None:
        self.brightness = self._to_range(brightness, "brightness")
        self.contrast = self._to_range(contrast, "contrast")
        self.saturation = self._to_range(saturation, "saturation")
        self.keys = [keys] if isinstance(keys, str) else list(keys)
        self.strict = strict

    @staticmethod
    def _to_range(value, name):
        if isinstance(value, (int, float)):
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
            return (max(0.0, 1.0 - value), 1.0 + value)
        low, high = value
        if not 0 <= low <= high:
            raise ValueError(
                f"{name} range must satisfy 0 <= min <= max, got {value}."
            )
        return (float(low), float(high))

    def __call__(self, data):
        found = False
        for key in self.keys:
            imgs = data.get(key)
            if imgs is None:
                continue
            found = True
            if isinstance(imgs, (list, tuple)):
                data[key] = type(imgs)(self._jitter(x) for x in imgs)
            elif isinstance(imgs, torch.Tensor):
                data[key] = torch.from_numpy(
                    np.stack([self._jitter(x) for x in imgs.numpy()])
                )
            else:
                data[key] = np.stack([self._jitter(x) for x in imgs])
        if not found and self.strict:
            raise KeyError(
                f"none of {tuple(self.keys)} is present; pass strict=False "
                "when the dataset is built without images."
            )
        return data

    def _jitter(self, img):
        brightness = np.random.uniform(*self.brightness)
        contrast = np.random.uniform(*self.contrast)
        saturation = np.random.uniform(*self.saturation)

        # Brightness and contrast collapse into one affine map on pixel
        # values, and saturation only mixes in the channel mean, so the whole
        # jitter is a single affine color transform over the channel axis.
        mean = float(np.mean(cv2.mean(img)[:3])) * brightness
        scale = brightness * contrast
        offset = mean * (1.0 - contrast)
        # Channel mean instead of luma weights, because upstream transforms
        # feed either BGR or RGB depending on the dataset config.
        matrix = np.full((3, 4), scale * (1.0 - saturation) / 3.0, np.float32)
        matrix[:, 3] = offset
        matrix[np.diag_indices(3)] += scale * saturation
        return cv2.transform(img, matrix)


class RandomCropPaddingResize:
    def __init__(
        self,
        range_w=(-10, 10),
        range_h=(-10, 10),
        range_scale=None,
        strict_image=True,
        strict_depth=True,
    ):
        self.range_w = range_w
        self.range_h = range_h
        self.range_scale = range_scale
        self.strict_image = strict_image
        self.strict_depth = strict_depth

    def __call__(self, data):
        if "imgs" in data:
            imgs = data["imgs"]
            aug_imgs = []
        elif self.strict_image:
            raise KeyError(
                "'imgs' is missing; pass strict_image=False when the "
                "dataset is built with load_image=False."
            )
        else:
            imgs = None
        if "depths" in data:
            depths = data["depths"]
            aug_depths = []
        elif self.strict_depth:
            raise KeyError(
                "'depths' is missing; pass strict_depth=False when the "
                "dataset is built with load_depth=False."
            )
        else:
            depths = None

        if imgs is None and depths is None:
            return data

        for i in range(data["intrinsic"].shape[0]):
            crop_w = int(np.random.uniform(self.range_w[0], self.range_w[1]))
            crop_h = int(np.random.uniform(self.range_h[0], self.range_h[1]))

            pad_w = int(np.random.uniform(self.range_w[0], self.range_w[1]))
            pad_h = int(np.random.uniform(self.range_h[0], self.range_h[1]))

            pad = (
                (
                    abs(pad_h) if pad_h > 0 else 0,
                    abs(pad_h) if pad_h < 0 else 0,
                ),
                (
                    abs(pad_w) if pad_w > 0 else 0,
                    abs(pad_w) if pad_w < 0 else 0,
                ),
                (0, 0),
            )

            trans_mat_crop_pad = np.eye(4)
            trans_mat_crop_pad[0, 2] = -max(crop_w, 0) + pad[1][0]
            trans_mat_crop_pad[1, 2] = -max(crop_h, 0) + pad[0][0]
            data["intrinsic"][i] = trans_mat_crop_pad @ data["intrinsic"][i]

            if self.range_scale is not None:
                scale = np.random.uniform(*self.range_scale)
                trans_mat_resize = np.eye(4)
                trans_mat_resize[0, 0] = scale
                trans_mat_resize[1, 1] = scale
                data["intrinsic"][i] = trans_mat_resize @ data["intrinsic"][i]

            if imgs is not None:
                aug_img = imgs[i][
                    max(crop_h, 0) : crop_h + imgs[i].shape[0],
                    max(crop_w, 0) : crop_w + imgs[i].shape[1],
                ]
                aug_img = np.pad(aug_img, pad)
                if self.range_scale is not None:
                    aug_img = cv2.resize(
                        aug_img,
                        (
                            int(aug_img.shape[1] * scale),
                            int(aug_img.shape[0] * scale),
                        ),
                    )
                aug_imgs.append(aug_img)

            if depths is not None:
                aug_depth = depths[i][
                    max(crop_h, 0) : crop_h + depths[i].shape[0],
                    max(crop_w, 0) : crop_w + depths[i].shape[1],
                ]
                aug_depth = np.pad(aug_depth, pad[: aug_depth.ndim])
                if self.range_scale is not None:
                    aug_depth = cv2.resize(
                        aug_depth,
                        (
                            int(aug_depth.shape[1] * scale),
                            int(aug_depth.shape[0] * scale),
                        ),
                        interpolation=cv2.INTER_NEAREST,
                    )
                aug_depths.append(aug_depth)

        if imgs is not None:
            data["imgs"] = aug_imgs
        if depths is not None:
            data["depths"] = aug_depths
        return data


class ExtrinsicNoise:
    def __init__(self, noise_range: tuple):
        assert len(noise_range) == 6
        self.noise_range = np.array(noise_range)

    def __call__(self, data):
        from pytorch3d.transforms import euler_angles_to_matrix

        num_cams = len(data["T_world2cam"])
        noise = np.random.uniform(
            -self.noise_range,
            self.noise_range,
            size=(num_cams, 6),
        )
        noise = torch.from_numpy(noise)
        noise_matrix = torch.eye(4)[None].repeat(num_cams, 1, 1)
        noise_matrix[:, :3, :3] = euler_angles_to_matrix(noise[:, :3], "XYZ")
        noise_matrix[:, :3, 3] = noise[:, 3:]
        noise_matrix = noise_matrix.to(data["T_world2cam"])
        data["T_world2cam"] = noise_matrix @ data["T_world2cam"]
        return data


class PresetActionGenerator:
    """Augment a prediction chunk with a randomly selected preset action.

    With probability ``prob``, the transform uniformly samples one entry from
    ``preset_actions`` and one of that entry's instructions. It uses the last
    history state as the current joint state and replaces the prediction chunk
    with a trajectory toward the configured targets. Each targeted joint moves
    independently by at most ``velocity`` per prediction step, never
    overshoots, and remains at its target after arriving. A ``None`` target
    keeps that joint at its current position for the entire chunk. When the
    transform is not selected, it returns the input row unchanged.

    The input row must contain ``hist_joint_state`` with shape
    ``(history_steps, num_joints)`` and ``pred_joint_state`` with shape
    ``(prediction_steps, num_joints)``. Both may be NumPy arrays or Torch
    tensors. The transform mutates and returns the row: ``text`` is replaced
    by the sampled instruction, ``pred_joint_state`` by the generated
    trajectory, and an existing ``pred_mask`` by an all-true boolean mask.

    Each ``preset_actions`` value contains:

    - ``instructions``: A non-empty sequence of equivalent language commands.
    - ``action``: One numeric target or ``None`` per joint, in joint-state
      order.

    Example:
        >>> preset_actions = {
        ...     "open_gripper": {
        ...         "instructions": [
        ...             "Keep the arm still and open the gripper.",
        ...             "Open the gripper.",
        ...         ],
        ...         "action": [None, None, None, 0.1],
        ...     },
        ...     "return_to_zero": {
        ...         "instructions": ["Return all joints to zero."],
        ...         "action": [0.0, 0.0, 0.0, 0.0],
        ...     },
        ... }
        >>> transform = PresetActionGenerator(
        ...     preset_actions=preset_actions,
        ...     prob=0.001,
        ...     velocity=0.05,
        ... )

    Args:
        preset_actions (dict[str, dict]): Named instruction and joint-target
            definitions. Each action sequence must follow the input
            joint-state order and have ``num_joints`` entries.
        prob (float, optional): Per-row probability of replacing the original
            instruction and prediction chunk. Default is ``0.001``.
        velocity (float, optional): Maximum absolute movement of each joint
            per prediction step, in the same units as the joint state. Default
            is ``0.05``.
    """

    def __init__(
        self,
        preset_actions: dict[str, dict],
        prob: float = 0.001,
        velocity: float = 0.05,
    ) -> None:
        self.preset_actions = preset_actions
        self.prob = prob
        self.velocity = velocity

    def __call__(self, data: dict) -> dict:
        if np.random.random() >= self.prob:
            return data

        preset_action_names = tuple(self.preset_actions)
        preset_action_name = preset_action_names[
            np.random.randint(len(preset_action_names))
        ]
        preset_action = self.preset_actions[preset_action_name]
        instructions = preset_action["instructions"]
        instruction = instructions[np.random.randint(len(instructions))]
        action = preset_action["action"]

        hist_joint_state = data["hist_joint_state"]
        pred_joint_state = data["pred_joint_state"]

        if isinstance(pred_joint_state, np.ndarray):
            current_state = np.asarray(
                hist_joint_state[-1], dtype=pred_joint_state.dtype
            )
            target_state = current_state.copy()
            for index, target in enumerate(action):
                if target is not None:
                    target_state[index] = target
            step_distance = np.arange(
                1,
                pred_joint_state.shape[0] + 1,
                dtype=pred_joint_state.dtype,
            )[:, None]
            step_distance *= self.velocity
            target_delta = target_state - current_state
            generated_joint_state = current_state + np.sign(
                target_delta
            ) * np.minimum(np.abs(target_delta), step_distance)
        else:
            current_state = hist_joint_state[-1].to(pred_joint_state)
            target_state = current_state.clone()
            for index, target in enumerate(action):
                if target is not None:
                    target_state[index] = target
            step_distance = torch.arange(
                1,
                pred_joint_state.shape[0] + 1,
                dtype=pred_joint_state.dtype,
                device=pred_joint_state.device,
            )[:, None]
            step_distance *= self.velocity
            target_delta = target_state - current_state
            generated_joint_state = current_state + torch.sign(
                target_delta
            ) * torch.minimum(torch.abs(target_delta), step_distance)

        data["text"] = instruction
        data["pred_joint_state"] = generated_joint_state
        if "pred_mask" in data:
            pred_mask = data["pred_mask"]
            if isinstance(pred_mask, np.ndarray):
                data["pred_mask"] = np.ones_like(pred_mask, dtype=bool)
            else:
                data["pred_mask"] = torch.ones_like(
                    pred_mask, dtype=torch.bool
                )
        return data
