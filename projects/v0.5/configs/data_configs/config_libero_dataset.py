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

from dataset_factory import (
    processor_register,
    train_dataset_register,
    validation_dataset_register,
)

DATA_TYPE = "libero"

dataset_config = dict(
    libero=dict(
        # LIBERO records EE pose and gripper only, so no robot is named.
        robot_type=None,
        cam_names=["eye_in_hand", "agentview"],
        joint_scale_shift=((0.5, 0.5),),
    ),
)


def build_transforms(config, mode, setting_type):
    import numpy as np

    from holobrain.dataset.horizon_manipulation.transforms import (
        AddItems,
        AddVirtualJoints,
        ColorJitter,
        ConvertDataType,
        GetProjectionMat,
        ImageChannelFlip,
        ItemSelection,
        Resize,
        ToTensor,
        UnsqueezeBatch,
    )
    from holobrain.dataset.libero.transforms import (
        SimpleStateSampling,
        TransformRobotState,
    )

    # Mean base->ego camera extrinsic across all training environments.
    t_base2ego = np.array(
        [
            [-7.26818450e-08, 1.00000000e00, -1.52115266e-07, 2.92828043e-07],
            [6.28266450e-01, -7.26818450e-08, -7.77998244e-01, 8.39064929e-01],
            [-7.77998244e-01, -1.52115266e-07, -6.28266450e-01, 1.52412879e00],
            [0.00000000e00, 0.00000000e00, 0.00000000e00, 1.00000000e00],
        ]
    ).tolist()
    t_base2world = np.eye(4).tolist()
    # 180 degree around z axis, right-multiplied on action/state frames.
    ee_frame_alignment = [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    joint_mask = (False,)
    joint_scale_shift = dataset_config[setting_type]["joint_scale_shift"]
    joint_relative_pos = (0,)
    loss_weights = np.array([[1, 1, 1, 1, 0.1, 0.1, 0.1, 0.1]])
    # loss_weights = np.ones([1, 8])
    temporal_weights = (
        np.concatenate(
            [
                np.ones(config["pred_steps"] // 4),
                np.linspace(
                    1.0,
                    0.1,
                    config["pred_steps"] // 2 - config["pred_steps"] // 4,
                ),
                np.zeros(config["pred_steps"] // 2),
            ]
        )[:, None, None]
        * 4
    )
    loss_weights = loss_weights * temporal_weights
    loss_weights = loss_weights.tolist()

    add_data_relative_items = dict(
        type=AddItems,
        T_base2ego=t_base2ego,
        T_base2world=t_base2world,
        ee_frame_alignment=ee_frame_alignment,
        joint_mask=joint_mask,
        arm_length=1.05,
        joint_relative_pos=joint_relative_pos,
        joint_scale_shift=joint_scale_shift,
    )
    if mode == "training":
        add_data_relative_items.update(
            state_loss_weights=loss_weights,
            fk_loss_weight=loss_weights,
        )

    add_non_array_items = dict(
        type=AddItems, noise_type="local_joint_local_pose", to_numpy=False
    )

    transform_robot_state = dict(type=TransformRobotState)
    state_sampling = dict(
        type=SimpleStateSampling,
        hist_steps=config["hist_steps"],
        pred_steps=config["pred_steps"],
    )
    if mode == "deploy":
        load_image = True
        load_depth = config["with_depth"]
    else:
        load_image = config.get("load_image", True)
        load_depth = config.get("load_depth", True)
    resize = dict(
        type=Resize,
        dst_wh=config.get("dst_wh", (308, 252)),
        strict_image=load_image,
        strict_depth=load_depth,
    )
    img_channel_flip = dict(
        type=ImageChannelFlip,
        output_channel=[2, 1, 0],
        strict_image=load_image,
    )

    to_tensor = dict(type=ToTensor)
    projection_mat = dict(type=GetProjectionMat, target_coordinate="ego")
    convert_dtype = dict(
        type=ConvertDataType,
        convert_map=dict(
            arm_length="float32",
            imgs="float32",
            depths="float32",
            image_wh="float32",
            projection_mat="float32",
            embodiment_mat="float32",
            ee_frame_alignment="float32",
            hist_robot_state="float32",
            pred_robot_state="float32",
            joint_scale_shift="float32",
        ),
    )

    virtual_joints = None
    if config.get("virtual_joint_ratio", 0) > 0:
        virtual_joints = dict(
            type=AddVirtualJoints,
            mode="at_real_joints",
            virtual_joint_ratio=config["virtual_joint_ratio"],
        )

    if mode == "training":
        item_selection = dict(
            type=ItemSelection,
            keys=[
                "imgs",
                "depths",
                "image_wh",
                "projection_mat",
                "embodiment_mat",
                "ee_frame_alignment",
                "hist_robot_state",
                "pred_robot_state",
                "joint_scale_shift",
                "joint_relative_pos",
                "virtual_joint_relative_pos",
                "virtual_joint_chain_index",
                "virtual_joint_chain_offset",
                "arm_length",
                "text",
                "uuid",
                "subtask",
                "joint_mask",
                "noise_type",
                "state_loss_weights",
                "fk_loss_weight",
                "pred_mask",
            ],
        )
        color_jitter = None
        if config.get("with_color_jitter", False):
            color_jitter = dict(type=ColorJitter)
        transforms = [
            add_data_relative_items,
            add_non_array_items,
            state_sampling,
            color_jitter,
            resize,
            img_channel_flip,
            to_tensor,
            projection_mat,
            transform_robot_state,
            convert_dtype,
            virtual_joints,
            item_selection,
        ]
    elif mode == "validation":
        item_selection = dict(
            type=ItemSelection,
            keys=[
                "imgs",
                "depths",
                "image_wh",
                "projection_mat",
                "embodiment_mat",
                "ee_frame_alignment",
                "hist_robot_state",
                "pred_robot_state",
                "joint_scale_shift",
                "joint_relative_pos",
                "virtual_joint_relative_pos",
                "virtual_joint_chain_index",
                "virtual_joint_chain_offset",
                "arm_length",
                "kinematics",
                "text",
                "uuid",
                "subtask",
                "joint_mask",
                "noise_type",
            ],
        )
        transforms = [
            add_data_relative_items,
            add_non_array_items,
            state_sampling,
            resize,
            img_channel_flip,
            to_tensor,
            projection_mat,
            transform_robot_state,
            convert_dtype,
            virtual_joints,
            item_selection,
        ]
    elif mode == "deploy":
        item_selection = dict(
            type=ItemSelection,
            keys=[
                "imgs",
                "depths",
                "image_wh",
                "projection_mat",
                "embodiment_mat",
                "ee_frame_alignment",
                "hist_robot_state",
                "joint_scale_shift",
                "joint_relative_pos",
                "virtual_joint_relative_pos",
                "virtual_joint_chain_index",
                "virtual_joint_chain_offset",
                "arm_length",
                "kinematics",
                "text",
                "uuid",
                "subtask",
                "joint_mask",
                "noise_type",
            ],
        )
        unsqueeze_batch = dict(type=UnsqueezeBatch)
        transforms = [
            add_data_relative_items,
            add_non_array_items,
            state_sampling,
            resize,
            img_channel_flip,
            to_tensor,
            projection_mat,
            convert_dtype,
            transform_robot_state,
            virtual_joints,
            item_selection,
            unsqueeze_batch,
        ]

    return [x for x in transforms if x is not None]


def _build_dataset(
    config,
    dataset_name,
    data_path,
    mode,
    setting_type,
    lazy_init=True,
    interval=None,
):
    import uuid

    from holobrain.dataset.libero.libero_lmdb_dataset import (
        LiberoLmdbDataset,
    )

    transforms = build_transforms(config, mode, setting_type)
    return LiberoLmdbDataset(
        paths=data_path,
        lazy_init=lazy_init or mode != "training",
        transforms=transforms,
        interval=interval,
        cam_names=dataset_config[setting_type]["cam_names"],
        dataset_name=dataset_name,
        load_image=config.get("load_image", True),
        load_depth=config.get("load_depth", True),
        flag=int(uuid.uuid5(uuid.NAMESPACE_DNS, "libero").hex[:4], 16),
    )


@train_dataset_register(DATA_TYPE)
@validation_dataset_register(DATA_TYPE)
def build_datasets(
    config,
    dataset_name,
    data_paths,
    setting_type,
    mode="training",
    lazy_init=True,
    interval=None,
):
    return _build_dataset(
        config,
        dataset_name=dataset_name,
        data_path=data_paths,
        mode=mode,
        setting_type=setting_type,
        lazy_init=lazy_init,
        interval=interval,
    )


def _build_processor(config, setting_type):
    from holobrain.models.processor import (
        HoloBrainProcessor,
        HoloBrainProcessorCfg,
    )

    transforms = build_transforms(config, "deploy", setting_type)
    return HoloBrainProcessor(
        HoloBrainProcessorCfg(
            load_image=True,
            load_depth=config["with_depth"],
            transforms=transforms,
            cam_names=dataset_config[setting_type]["cam_names"],
        )
    )


@processor_register(DATA_TYPE)
def build_processors(config, dataset_name, setting_type, **kwargs):
    return _build_processor(config, setting_type)
