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

"""Options shared by the unit and project regression suites."""

import sys
from xml.etree import ElementTree

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--cpu-only",
        action="store_true",
        help="Skip parametrized cases whose device is CUDA.",
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--cpu-only"):
        return
    skip_cuda = pytest.mark.skip(
        reason="CUDA device case excluded by --cpu-only"
    )
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        device = str(callspec.params.get("device", ""))
        if device == "cuda" or device.startswith("cuda:"):
            item.add_marker(skip_cuda)


@pytest.fixture
def he_g1_urdf(tmp_path):
    """Synthetic external +Z body29, camera and palm TCPs for HE tests."""
    from xml.etree import ElementTree as ET

    from holobrain.dataset.he_g1.schema import BODY_JOINT_NAMES

    robot = ET.Element("robot", name="he_g1_test")
    ET.SubElement(robot, "link", name="pelvis")
    for start, end, parent in (
        (0, 6, "pelvis"),
        (6, 12, "pelvis"),
        (12, 15, "pelvis"),
        (15, 22, "torso_link"),
        (22, 29, "torso_link"),
    ):
        for i in range(start, end):
            name = BODY_JOINT_NAMES[i]
            child = (
                "torso_link" if i == 14 else name.replace("_joint", "_link")
            )
            ET.SubElement(robot, "link", name=child)
            joint = ET.SubElement(robot, "joint", name=name, type="revolute")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "axis", xyz="0 0 1")
            ET.SubElement(joint, "origin", xyz="0.03 0.02 0.1")
            ET.SubElement(
                joint, "limit", lower="-2", upper="1", effort="1", velocity="1"
            )
            parent = child
    for parent, child, xyz, rpy in (
        ("torso_link", "d435_link", "0.06 0 0.4", "0 0.8 0"),
        *(
            (
                f"{s}_wrist_yaw_link",
                f"{s}_wrist_yaw_link_tcp",
                "0.1 0 0",
                "-1.57079632679 0 -1.57079632679",
            )
            for s in ("left", "right")
        ),
    ):
        ET.SubElement(robot, "link", name=child)
        joint = ET.SubElement(
            robot, "joint", name=child + "_fixed", type="fixed"
        )
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
    path = tmp_path / "he_g1.urdf"
    ET.ElementTree(robot).write(path)
    return path


@pytest.fixture()
def training_urdf(tmp_path):
    """A small branched body29 asset for pipeline contract tests."""
    from holobrain.dataset.horizon_loco_manipulation.packing import (
        g1_revo2_lmdb,
    )

    robot = ElementTree.Element("robot", name="training_g1")
    ElementTree.SubElement(robot, "link", name="pelvis")
    for start, end, parent in (
        (0, 6, "pelvis"),
        (6, 12, "pelvis"),
        (12, 15, "pelvis"),
        (15, 22, "torso_link"),
        (22, 29, "torso_link"),
    ):
        for index in range(start, end):
            name = g1_revo2_lmdb.BODY_JOINT_NAMES[index]
            child = name.removesuffix("_joint") + "_link"
            if index == 14:
                child = "torso_link"
            ElementTree.SubElement(robot, "link", name=child)
            joint = ElementTree.SubElement(
                robot, "joint", name=name, type="revolute"
            )
            ElementTree.SubElement(joint, "parent", link=parent)
            ElementTree.SubElement(joint, "child", link=child)
            ElementTree.SubElement(
                joint, "axis", xyz=("1 0 0", "0 1 0", "0 0 1")[index % 3]
            )
            ElementTree.SubElement(joint, "origin", xyz="0.03 -0.02 0.1")
            ElementTree.SubElement(
                joint, "limit", lower="-2", upper="2", effort="1", velocity="1"
            )
            parent = child
    # Fixed palm TCPs keep scalar closure independent of the frame pose.
    for side, pitch in (("left", -1.4), ("right", 1.4)):
        wrist = f"{side}_wrist_yaw_link"
        ElementTree.SubElement(robot, "link", name=f"{wrist}_tcp")
        joint = ElementTree.SubElement(
            robot, "joint", name=f"{wrist}_tcp_joint", type="fixed"
        )
        ElementTree.SubElement(joint, "parent", link=wrist)
        ElementTree.SubElement(joint, "child", link=f"{wrist}_tcp")
        ElementTree.SubElement(
            joint, "origin", xyz="0.1 0 0", rpy=f"0.2 {pitch} 0.3"
        )
    path = tmp_path / "training_g1.urdf"
    ElementTree.ElementTree(robot).write(path)
    return str(path)


@pytest.fixture
def humanoidarena_urdf(training_urdf, tmp_path, monkeypatch):
    """Use a synthetic external G1 resource; CI does not mount the bucket."""
    robot = ElementTree.parse(training_urdf).getroot()
    for side in ("left", "right"):
        robot.find(
            f"joint[@name='{side}_wrist_yaw_link_tcp_joint']/origin"
        ).set("rpy", "-1.5707963267948966 0 -1.5707963267948966")
    for joint in robot.findall("joint"):
        if joint.get("type") == "revolute":
            joint.find("axis").set("xyz", "0 0 1")
    # A finite torso limit exercises clipping independently of camera FK.
    robot.find("joint[@name='waist_pitch_joint']/limit").set("upper", "0.5")
    ElementTree.SubElement(robot, "link", name="d435_link")
    joint = ElementTree.SubElement(
        robot, "joint", name="d435_joint", type="fixed"
    )
    ElementTree.SubElement(joint, "parent", link="torso_link")
    ElementTree.SubElement(joint, "child", link="d435_link")
    ElementTree.SubElement(
        joint, "origin", xyz="0.06 0.02 0.43", rpy="0 0.8 0"
    )
    root = tmp_path / "external_urdf"
    path = root / "g1/humanoidarena_uniurdf/g1_29dof_rev_1_0.pruned.urdf"
    path.parent.mkdir(parents=True)
    ElementTree.ElementTree(robot).write(path)
    monkeypatch.setenv("HOLOBRAIN_URDF_BASE", str(root))
    # Config modules resolve their resource root on import, as in production.
    monkeypatch.delitem(sys.modules, "robot_specs", raising=False)
    return path
