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


"""Robot descriptions keyed by a short robot name.

A robot's serial chains, joint count, gripper slots and joint mask are
properties of its URDF, not of the dataset that recorded it, so several
datasets describing one robot must describe it the same way. Declaring
each robot once here is what makes that agreement structural instead of a
coincidence maintained by hand.

A data config names a robot through its ``robot_type`` and reads
everything else from this table, including the URDF path. Set
``HOLOBRAIN_URDF_BASE`` before loading configs to replace the default
``./urdf`` resource directory. Provide compatible RoboTwin URDF files
at these paths before training.

``kinematics`` mirrors the keyword arguments of ``MultiArmKinematics``.
Each of ``arm_joint_id``, ``arm_link_keys`` and ``finger_keys`` carries
one element per chain, in the same order; ``finger_keys`` is empty for a
chain that carries no gripper, such as a head or torso.

Read an entry through ``get_robot_spec``, which hands back a fresh deep
copy so a caller may override what it takes without reaching any other
caller::

    spec = get_robot_spec(profile["robot_type"])
"""

import copy
import os

URDF_BASE = os.environ.get("HOLOBRAIN_URDF_BASE", "./urdf")

_ROBOT_SPECS = {
    "robotwin_aloha": dict(
        urdf=f"{URDF_BASE}/aloha.urdf",
        kinematics=dict(
            arm_joint_id=[list(range(10, 16)), list(range(18, 24))],
            arm_link_keys=[
                [
                    "fl_link1",
                    "fl_link2",
                    "fl_link3",
                    "fl_link4",
                    "fl_link5",
                    "fl_link6_ee",
                ],
                [
                    "fr_link1",
                    "fr_link2",
                    "fr_link3",
                    "fr_link4",
                    "fr_link5",
                    "fr_link6_ee",
                ],
            ],
            finger_keys=[["fl_link6_gripper_end"], ["fr_link6_gripper_end"]],
            arm_connection_joint_indices=[6, 6],
        ),
        num_joint=14,
        arm_length=0.921,
        symmetric_groups=[[0, 1]],
        gripper_indices=[6, 13],
        joint_mask=([True] * 6 + [False]) * 2,
    ),
    "robotwin_arx_x5a": dict(
        urdf=f"{URDF_BASE}/robotwin/arx_x5a/robotwin2_dual_arm_arx_x5a.pruned.urdf",
        kinematics=dict(
            arm_joint_id=[list(range(6)), list(range(8, 14))],
            arm_link_keys=[
                [
                    "left_link1",
                    "left_link2",
                    "left_link3",
                    "left_link4",
                    "left_link5",
                    "left_link6",
                ],
                [
                    "right_link1",
                    "right_link2",
                    "right_link3",
                    "right_link4",
                    "right_link5",
                    "right_link6",
                ],
            ],
            finger_keys=[["left_link6_tcp"], ["right_link6_tcp"]],
            arm_connection_joint_indices=[6, 6],
        ),
        num_joint=14,
        arm_length=0.919,
        symmetric_groups=[[0, 1]],
        gripper_indices=[6, 13],
        joint_mask=([True] * 6 + [False]) * 2,
    ),
    "robotwin_franka_panda": dict(
        urdf=(
            f"{URDF_BASE}/robotwin/franka_panda/robotwin2_dual_arm_panda.pruned.urdf"
        ),
        kinematics=dict(
            arm_joint_id=[list(range(7)), list(range(9, 16))],
            arm_link_keys=[
                [
                    "panda_left_link1",
                    "panda_left_link2",
                    "panda_left_link3",
                    "panda_left_link4",
                    "panda_left_link5",
                    "panda_left_link6",
                    "panda_left_link7",
                ],
                [
                    "panda_right_link1",
                    "panda_right_link2",
                    "panda_right_link3",
                    "panda_right_link4",
                    "panda_right_link5",
                    "panda_right_link6",
                    "panda_right_link7",
                ],
            ],
            finger_keys=[["panda_left_link7_tcp"], ["panda_right_link7_tcp"]],
            arm_connection_joint_indices=[7, 7],
        ),
        num_joint=16,
        arm_length=1.099,
        symmetric_groups=[[0, 1]],
        gripper_indices=[7, 15],
        joint_mask=([True] * 7 + [False]) * 2,
    ),
    "robotwin_piper": dict(
        urdf=f"{URDF_BASE}/robotwin/piper/robotwin2_dual_arm_piper.pruned.urdf",
        kinematics=dict(
            arm_joint_id=[list(range(6)), list(range(8, 14))],
            arm_link_keys=[
                [
                    "left_link1",
                    "left_link2",
                    "left_link3",
                    "left_link4",
                    "left_link5",
                    "left_link6",
                ],
                [
                    "right_link1",
                    "right_link2",
                    "right_link3",
                    "right_link4",
                    "right_link5",
                    "right_link6",
                ],
            ],
            finger_keys=[["left_link6_tcp"], ["right_link6_tcp"]],
            arm_connection_joint_indices=[6, 6],
        ),
        num_joint=14,
        arm_length=0.768,
        symmetric_groups=[[0, 1]],
        gripper_indices=[6, 13],
        joint_mask=([True] * 6 + [False]) * 2,
    ),
    "robotwin_ur5_wsg": dict(
        urdf=f"{URDF_BASE}/robotwin2_dual_arm_ur5_wsg.urdf",
        kinematics=dict(
            arm_joint_id=[list(range(6)), list(range(8, 14))],
            arm_link_keys=[
                [
                    "left_shoulder_link",
                    "left_upper_arm_link",
                    "left_forearm_link",
                    "left_wrist_1_link",
                    "left_wrist_2_link",
                    "left_wrist_3_link",
                ],
                [
                    "right_shoulder_link",
                    "right_upper_arm_link",
                    "right_forearm_link",
                    "right_wrist_1_link",
                    "right_wrist_2_link",
                    "right_wrist_3_link",
                ],
            ],
            finger_keys=[
                ["left_wrist_3_link_gripper_end"],
                ["right_wrist_3_link_gripper_end"],
            ],
            arm_connection_joint_indices=[6, 6],
        ),
        num_joint=14,
        arm_length=1.393,
        symmetric_groups=[[0, 1]],
        gripper_indices=[6, 13],
        joint_mask=([True] * 6 + [False]) * 2,
    ),
}


def get_robot_spec(robot_type: str) -> dict:
    """Return the spec registered for ``robot_type``.

    Args:
        robot_type (str): Name of a registered robot.

    Returns:
        dict: ``urdf``, ``kinematics``, ``num_joint``, ``gripper_indices``
            and ``joint_mask``. It is a fresh deep copy, so callers may
            override entries on it without affecting later calls.

    Raises:
        KeyError: If no robot is registered under that name.
    """
    if robot_type not in _ROBOT_SPECS:
        raise KeyError(
            f"No robot is registered as {robot_type!r}. Every robot a data "
            "config names needs an entry in _ROBOT_SPECS."
        )
    return copy.deepcopy(_ROBOT_SPECS[robot_type])
